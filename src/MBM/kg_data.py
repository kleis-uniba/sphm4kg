"""
University of Bari Aldo Moro
@authors: Ivan Diliso, Nicola Fanizzi

Scalable loading and Boolean encoding of (materialised) knowledge graphs.
NEW in the journal version; it replaces `MBM/ontology.py` for the new
experiments (`ontology.py` is kept untouched for the legacy scripts).

WHY A NEW LOADER
----------------
The conference pipeline (`MBM/ontology.py`) does not scale to JDSet:

1. It runs Pellet (`sync_reasoner_pellet`) on the whole KG. JDSet files are up to
   ~570 MB and are ALREADY materialised with a standard OWL reasoner, so running
   a reasoner again is both unnecessary and infeasible.
2. It accesses memberships through Owlready2 Python objects (`cls.instances()`),
   which instantiates one Python object per entity and is very slow.
3. `features_to_matrix` calls `self.individuals.index(ind)` inside a loop, i.e.
   O(N) per assertion -> O(N^2) overall (hours for ~200k individuals).
4. It builds a DENSE int64 matrix N x D over *all* classes (YAGO3-10 has ~92k
   classes and ~123k individuals -> > 80 GB).

WHAT THIS MODULE DOES
---------------------
* The OWL file is parsed ONCE with the Owlready2 native parser into an on-disk
  SQLite quadstore (no reasoner, and `owl:imports` are NOT followed, so the
  server never tries to download anything).
* Memberships are read with plain SQL from the quadstore tables:
    - class assertions        a rdf:type C          -> feature  C
    - object prop. assertions  p(a, b)               -> feature  ∃p.⊤   (kind "some")
    - (optional) inverse       p(b, a)               -> feature  ∃p⁻.⊤  (kind "some_inv")
    - (optional) data props    d(a, v)               -> feature  ∃d.⊤   (kind "some_data")
  Because the KG is materialised, an asserted triple is exactly an entailed
  fact, so the bit a_i = I(K |= F_i(a)) of the paper (Sect. 2) is obtained
  without reasoning. (Caveat, also valid for the old code: memberships in ∃p.⊤
  entailed only by TBox axioms without an explicit filler are not materialised
  as triples by reasoners; see doc/REFACTORING_NOTES.md.)
* The result is a SPARSE boolean CSR matrix (N x D) + the list of individuals
  and features, cached in `data/cache/<dataset>/` so that the expensive parsing
  is done only once per dataset (see `src/preprocess.py`).
* Non-materialised (legacy) ontologies are still supported: with
  `reasoner="pellet"` the old feature construction (defined classes
  `Some_<p>_range ≡ ∃p.⊤`) and Pellet reasoning are applied before extraction,
  reproducing the conference setting.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from .datasets import CACHE_DIR, DatasetSpec

log = logging.getLogger(__name__)

CACHE_FORMAT_VERSION = 3  # v2: TBox existential completion; v3: implications

# Feature kinds -------------------------------------------------------------------
CLASS = "class"          # named class C
SOME = "some"            # ∃p.⊤  (individual is the subject of some p assertion)
SOME_INV = "some_inv"    # ∃p⁻.⊤ (individual is the object of some p assertion)
SOME_DATA = "some_data"  # ∃d.⊤  (individual has some value for data property d)
FEATURE_KINDS = (CLASS, SOME, SOME_INV, SOME_DATA)


def local_name(iri: str) -> str:
    """Local name of an IRI (part after the last '#' or '/')."""
    for sep in ("#", "/"):
        if sep in iri:
            tail = iri.rsplit(sep, 1)[1]
            if tail:
                return tail
    return iri


@dataclass
class Feature:
    """A Boolean feature F_i of the encoding (paper, Sect. 2).

    `name` keeps the naming convention of the conference code
    (`ClassName`, `Some_<prop>_range`) so that axioms remain readable and
    comparable with the published ones.
    """

    name: str
    kind: str
    iri: str  # IRI of the class (kind=class) or of the property (other kinds)

    def dl(self) -> str:
        """Description Logic rendering used in logs and axioms."""
        p = local_name(self.iri)
        if self.kind == CLASS:
            return self.name
        if self.kind == SOME:
            return f"∃{p}.⊤"
        if self.kind == SOME_INV:
            return f"∃{p}⁻.⊤"
        if self.kind == SOME_DATA:
            return f"∃{p}.Literal"
        raise ValueError(self.kind)

    def ofn(self) -> str:
        """OWL 2 Functional Syntax rendering (used to export target classes)."""
        if self.kind == CLASS:
            return f"<{self.iri}>"
        if self.kind == SOME:
            return f"ObjectSomeValuesFrom(<{self.iri}> owl:Thing)"
        if self.kind == SOME_INV:
            return f"ObjectSomeValuesFrom(ObjectInverseOf(<{self.iri}>) owl:Thing)"
        if self.kind == SOME_DATA:
            return f"DataSomeValuesFrom(<{self.iri}> rdfs:Literal)"
        raise ValueError(self.kind)


@dataclass
class ExtractionOptions:
    """Which feature families are extracted from the KG."""

    object_props: bool = True     # ∃p.⊤ (as in the paper)
    inverse_props: bool = False   # ∃p⁻.⊤ (new, optional)
    data_props: bool = False      # ∃d.⊤ (the old train_evaluate.py used them,
                                  # the old target_generator.py did not)


@dataclass
class KGDataset:
    """Boolean encoding of the individuals of a KG.

    Attributes:
        name: dataset name.
        individuals: IRIs, sorted (row order of X).
        features: list of Feature (column order of X).
        X: scipy.sparse.csr_matrix (N x D), dtype bool.
        subclass_of: list of (sub_idx, super_idx) pairs between CLASS features
            (asserted rdfs:subClassOf between named classes; informative only).
        provenance: how/when the cache was built.
    """

    name: str
    individuals: list[str]
    features: list[Feature]
    X: sp.csr_matrix
    subclass_of: list[tuple[int, int]] = field(default_factory=list)
    provenance: dict = field(default_factory=dict)
    # (a, b) feature indices such that the TBox entails F_a ⊑ F_b: class
    # hierarchy, property hierarchy (∃p.⊤ ⊑ ∃q.⊤ for p ⊑ q, also for p⁻ and data
    # properties) and axioms C ⊑ ∃p.X (C ⊑ ∃p.⊤). Used to re-close memberships in
    # the incompleteness experiments (see implication_closure).
    implications: list[tuple[int, int]] = field(default_factory=list)

    # ------------------------------------------------------------------ utils
    @property
    def n_individuals(self) -> int:
        return self.X.shape[0]

    @property
    def n_features(self) -> int:
        return self.X.shape[1]

    def supports(self) -> np.ndarray:
        """Number of individuals belonging to each feature."""
        return np.asarray(self.X.sum(axis=0)).ravel().astype(np.int64)

    def individuals_fingerprint(self) -> str:
        """Hash of the ordered list of individuals: it is stored together with
        the targets and checked by train_evaluate.py, so that target labels can
        never be silently mis-aligned with the rows of X."""
        import hashlib

        h = hashlib.sha256()
        for iri in self.individuals:
            h.update(iri.encode("utf-8"))
            h.update(b"\n")
        return h.hexdigest()

    def summary(self) -> str:
        sup = self.supports()
        kinds = {k: sum(f.kind == k for f in self.features) for k in FEATURE_KINDS}
        return (
            f"KG '{self.name}': {self.n_individuals} individuals, "
            f"{self.n_features} features {kinds}, "
            f"{self.X.nnz} memberships, "
            f"non-empty features: {(sup > 0).sum()}"
        )

    # ------------------------------------------------------------------ cache
    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        sp.save_npz(directory / "X.npz", self.X.tocsr(), compressed=True)
        meta = {
            "format_version": CACHE_FORMAT_VERSION,
            "name": self.name,
            "individuals": self.individuals,
            "features": [asdict(f) for f in self.features],
            "subclass_of": self.subclass_of,
            "implications": self.implications,
            "provenance": self.provenance,
        }
        with gzip.open(directory / "meta.json.gz", "wt", encoding="utf-8") as fh:
            json.dump(meta, fh)

    @classmethod
    def load(cls, directory: Path) -> "KGDataset":
        X = sp.load_npz(directory / "X.npz").tocsr().astype(bool)
        with gzip.open(directory / "meta.json.gz", "rt", encoding="utf-8") as fh:
            meta = json.load(fh)
        return cls(
            name=meta["name"],
            individuals=meta["individuals"],
            features=[Feature(**f) for f in meta["features"]],
            X=X,
            subclass_of=[tuple(p) for p in meta["subclass_of"]],
            implications=[tuple(p) for p in meta.get("implications", [])],
            provenance=meta["provenance"],
        )


# =============================================================================
# Public entry point
# =============================================================================


def load_kg(
    spec: DatasetSpec,
    options: ExtractionOptions | None = None,
    cache_dir: Path | None = None,
    rebuild: bool = False,
    keep_quadstore: bool = False,
) -> KGDataset:
    """Load the Boolean encoding of a dataset, building the cache if needed.

    The cache is rebuilt automatically if the source file changed (size/mtime)
    or the extraction options are different.
    """
    options = options or ExtractionOptions()
    cache_dir = Path(cache_dir or CACHE_DIR) / spec.name
    wanted = _source_signature(spec, options)

    if not rebuild and (cache_dir / "meta.json.gz").exists():
        ds = KGDataset.load(cache_dir)
        if ds.provenance.get("signature") == wanted:
            log.info("Loaded cached encoding from %s", cache_dir)
            return ds
        log.warning("Cache in %s is stale (source or options changed): rebuilding", cache_dir)

    t0 = time.time()
    ds = _build_from_owl(spec, options, cache_dir, keep_quadstore)
    ds.provenance.update(
        {
            "signature": wanted,
            "build_seconds": round(time.time() - t0, 1),
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    ds.save(cache_dir)
    log.info("Saved encoding to %s (%.1fs)", cache_dir, time.time() - t0)
    return ds


def _source_signature(spec: DatasetSpec, options: ExtractionOptions) -> dict:
    st = spec.path.stat()
    return {
        "file": spec.path.name,
        "size": st.st_size,
        "mtime": int(st.st_mtime),
        "materialized": spec.materialized,
        "reasoner": spec.reasoner,
        "options": asdict(options),
        "format_version": CACHE_FORMAT_VERSION,
    }


# =============================================================================
# Building the encoding
# =============================================================================


def _build_from_owl(
    spec: DatasetSpec, options: ExtractionOptions, cache_dir: Path, keep_quadstore: bool
) -> KGDataset:
    import owlready2

    if not spec.path.exists():
        raise FileNotFoundError(spec.path)

    cache_dir.mkdir(parents=True, exist_ok=True)
    quadstore = cache_dir / "quadstore.sqlite3"
    if quadstore.exists():
        quadstore.unlink()

    # A dedicated World backed by an on-disk SQLite file: parsing a 500 MB file
    # in an in-memory quadstore could exhaust the RAM.
    world = owlready2.World(filename=str(quadstore))
    base_iri = spec.path.resolve().as_uri() + "#"
    t0 = time.time()

    generated: dict[str, tuple[str, str]] = {}
    if spec.materialized:
        log.info("Parsing %s (%.0f MB) into %s ...", spec.path.name,
                 spec.path.stat().st_size / 2**20, quadstore)
        onto = world.get_ontology(base_iri)
        # We call the low level parser of the ontology's sub-graph instead of
        # `onto.load()`: `load()` also follows owl:imports, downloading them from
        # the Web (and hanging on a firewalled server). JDSet files are merged
        # (TBox + RBox + ABox) and materialised, so imports are not needed.
        # The format (RDF/XML, OWL/XML, N-Triples) is auto-detected by Owlready2.
        world.graph.acquire_write_lock()
        try:
            with open(spec.path, "rb") as fh:
                onto.graph.parse(fh, default_base=base_iri)
        finally:
            world.graph.release_write_lock()
    else:
        generated = _legacy_reasoning(world, spec, options)

    world.save()
    log.info("Quadstore ready in %.1fs", time.time() - t0)

    ds = _extract(world, spec, options, generated)

    world.close()
    if not keep_quadstore:
        quadstore.unlink(missing_ok=True)
    return ds


def _legacy_reasoning(world, spec: DatasetSpec, options: ExtractionOptions) -> dict:
    """Reproduce the conference pipeline on NON-materialised ontologies:
    define `Some_<p>_range ≡ ∃p.⊤` classes and run Pellet, so that the inferred
    memberships are written in the quadstore as rdf:type triples.

    Returns {generated class IRI: (feature kind, property IRI)} so that these
    classes are exported as proper restrictions and not as named classes.
    """
    import types

    import owlready2
    from owlready2 import Thing

    _set_java()
    onto_path_dir = str(spec.path.parent)
    if onto_path_dir not in owlready2.onto_path:
        owlready2.onto_path.append(onto_path_dir)

    onto = world.get_ontology(spec.path.resolve().as_uri()).load(only_local=True)
    generated: dict[str, tuple[str, str]] = {}
    with onto:
        if options.object_props:
            for p in list(world.object_properties()):
                c = types.new_class(f"Some_{p.name}_range", (Thing,))
                c.equivalent_to = [p.some(Thing)]
                generated[c.iri] = (SOME, p.iri)
        if options.data_props:
            for d in list(world.data_properties()):
                rng = d.range[0] if d.range else Thing
                c = types.new_class(f"Some_{d.name}_range", (Thing,))
                c.equivalent_to = [d.some(rng)]
                generated[c.iri] = (SOME_DATA, d.iri)
    log.info("Running Pellet on %s (legacy, non-materialised ontology)", spec.name)
    with onto:
        owlready2.sync_reasoner_pellet(world, infer_property_values=True, debug=0)
    return generated


def _set_java() -> None:
    """Locate the Java executable for Pellet (generalises Ontology._set_java)."""
    import owlready2

    candidates = [
        os.environ.get("JAVA_HOME") and os.path.join(os.environ["JAVA_HOME"], "bin", "java"),
        shutil.which("java"),
        "/usr/lib/jvm/default-java/bin/java",
    ]
    if sys.platform == "darwin":
        home = os.popen("/usr/libexec/java_home").read().strip()
        candidates.insert(0, os.path.join(home, "bin", "java") if home else None)
    for c in candidates:
        if c and os.path.exists(c):
            owlready2.JAVA_EXE = c
            break
    owlready2.reasoning.JAVA_MEMORY = int(os.environ.get("SPHM_JAVA_MEMORY", "8000"))


def _extract(world, spec: DatasetSpec, options: ExtractionOptions,
             generated: dict[str, tuple[str, str]]) -> KGDataset:
    """Read memberships from the quadstore with SQL (no Python entities)."""
    from owlready2 import base as B

    db = world.graph.db
    cur = db.cursor()
    excluded_classes = (B.owl_thing, B.owl_nothing)
    excluded_props = tuple(
        getattr(B, n) for n in ("owl_topobjectproperty", "owl_bottomobjectproperty",
                                "owl_topdataproperty", "owl_bottomdataproperty")
        if hasattr(B, n)
    ) or (-1,)

    t0 = time.time()
    cur.executescript(
        "DROP TABLE IF EXISTS temp.t_cls; DROP TABLE IF EXISTS temp.t_op;"
        "DROP TABLE IF EXISTS temp.t_dp; DROP TABLE IF EXISTS temp.t_ind;"
    )
    # Named classes / properties declared in the KG (blank nodes have storid < 0).
    cur.execute("CREATE TEMP TABLE t_cls(id INTEGER PRIMARY KEY)")
    cur.execute(
        f"INSERT OR IGNORE INTO t_cls SELECT s FROM objs WHERE p=? AND o=? AND s>0 "
        f"AND s NOT IN ({','.join('?' * len(excluded_classes))})",
        (B.rdf_type, B.owl_class, *excluded_classes),
    )
    cur.execute("CREATE TEMP TABLE t_op(id INTEGER PRIMARY KEY)")
    cur.execute(
        f"INSERT OR IGNORE INTO t_op SELECT s FROM objs WHERE p=? AND o=? AND s>0 "
        f"AND s NOT IN ({','.join('?' * len(excluded_props))})",
        (B.rdf_type, B.owl_object_property, *excluded_props),
    )
    cur.execute("CREATE TEMP TABLE t_dp(id INTEGER PRIMARY KEY)")
    cur.execute(
        f"INSERT OR IGNORE INTO t_dp SELECT s FROM objs WHERE p=? AND o=? AND s>0 "
        f"AND s NOT IN ({','.join('?' * len(excluded_props))})",
        (B.rdf_type, B.owl_data_property, *excluded_props),
    )
    # Individuals = same notion as Owlready2's `onto.individuals()`: entities
    # typed owl:NamedIndividual or asserted to belong to some named class.
    cur.execute("CREATE TEMP TABLE t_ind(id INTEGER PRIMARY KEY)")
    cur.execute(
        "INSERT OR IGNORE INTO t_ind SELECT s FROM objs WHERE p=? AND o=? AND s>0",
        (B.rdf_type, B.owl_named_individual),
    )
    cur.execute(
        "INSERT OR IGNORE INTO t_ind SELECT q.s FROM objs q JOIN t_cls c ON q.o=c.id "
        "WHERE q.p=? AND q.s>0",
        (B.rdf_type,),
    )

    def _iris(table: str) -> tuple[np.ndarray, list[str]]:
        rows = cur.execute(
            f"SELECT r.storid, r.iri FROM {table} t JOIN resources r ON r.storid=t.id"
        ).fetchall()
        rows.sort(key=lambda r: r[1])  # deterministic order: by IRI
        return np.array([r[0] for r in rows], dtype=np.int64), [r[1] for r in rows]

    ind_ids, ind_iris = _iris("t_ind")
    cls_ids, cls_iris = _iris("t_cls")
    op_ids, op_iris = _iris("t_op")
    dp_ids, dp_iris = _iris("t_dp")
    log.info("Found %d individuals, %d classes, %d object props, %d data props",
             len(ind_ids), len(cls_ids), len(op_ids), len(dp_ids))
    n_punned = len(np.intersect1d(ind_ids, cls_ids))
    if n_punned:
        log.warning("%d entities are both classes and individuals (punning); "
                    "they are kept as individuals", n_punned)

    # ------------------------------------------------------------ hierarchies
    # (sub, super) pairs between named classes / properties: asserted or inferred
    # rdfs:subClassOf / rdfs:subPropertyOf, and owl:equivalentClass/Property in
    # both directions. Used to close memberships (see _close below).
    def _pairs(ids, sub_p, eq_p):
        a, b = _fetch_pairs(cur, "SELECT DISTINCT s, o FROM objs WHERE p=? AND s>0 AND o>0",
                            (sub_p,), ids, ids)
        c, d = _fetch_pairs(cur, "SELECT DISTINCT s, o FROM objs WHERE p=? AND s>0 AND o>0",
                            (eq_p,), ids, ids)
        return np.concatenate([a, c, d]), np.concatenate([b, d, c])

    cls_h = _pairs(cls_ids, B.rdfs_subclassof, B.owl_equivalentclass)
    op_h = _pairs(op_ids, B.rdfs_subpropertyof, B.owl_equivalentproperty)
    dp_h = _pairs(dp_ids, B.rdfs_subpropertyof, B.owl_equivalentproperty)
    added = {}
    tbox_added = {}
    # TBox axioms C ⊑ ∃p.X (or ≥n p, or p hasValue a): memberships in ∃p.⊤ that a
    # reasoner entails WITHOUT materialising any p-triple (see _tbox_existentials).
    tbox_edges = _tbox_existentials(cur, world, cls_ids, op_ids, dp_ids)

    # ------------------------------------------------------------ features
    features: list[Feature] = []
    blocks: list[sp.csr_matrix] = []
    implications: list[tuple[int, int]] = []

    def _add_block(ids: np.ndarray, iris: list[str], kind: str, sql: str, params=(),
                   hierarchy=None):
        """Build the membership matrix of one feature family (N x len(ids))."""
        offset = len(features)
        for iri in iris:
            if kind == CLASS and iri in generated:  # legacy Some_ classes
                g_kind, p_iri = generated[iri]
                features.append(Feature(name=local_name(iri), kind=g_kind, iri=p_iri))
            elif kind == CLASS:
                features.append(Feature(name=local_name(iri), kind=CLASS, iri=iri))
            elif kind == SOME:
                features.append(Feature(f"Some_{local_name(iri)}_range", SOME, iri))
            elif kind == SOME_INV:
                features.append(Feature(f"Some_inv_{local_name(iri)}", SOME_INV, iri))
            elif kind == SOME_DATA:
                features.append(Feature(f"Some_{local_name(iri)}_range", SOME_DATA, iri))
        rows, cols = _fetch_pairs(cur, sql, params, ind_ids, ids)
        M = sp.csr_matrix((np.ones(len(rows), dtype=bool), (rows, cols)),
                          shape=(len(ind_ids), len(ids)), dtype=bool)
        M.sum_duplicates()
        # (1) closure of the ASSERTED memberships under the hierarchy: on a
        # materialised KG this must add nothing (sanity check, warning below)
        if hierarchy is not None:
            M, n_new = _close(M, *hierarchy, len(ids))
            added[kind] = n_new
        # (2) ∃p.⊤ entailed by the class memberships through TBox axioms
        # C ⊑ ∃p.X (blocks[0] = class block, already closed under the class
        # hierarchy), then propagated along the property hierarchy (p ⊑ q).
        edges = tbox_edges.get(kind)
        if hierarchy is not None:  # record F_sub ⊑ F_sup in feature indices
            implications.extend((int(a) + offset, int(b) + offset)
                                for a, b in zip(*hierarchy) if a != b)
        if edges is not None and len(edges[0]):  # C ⊑ ∃p.⊤ (class block at offset 0)
            implications.extend((int(c), int(q) + offset) for c, q in zip(*edges))
        if edges is not None and len(edges[0]) and blocks:
            E = sp.csr_matrix((np.ones(len(edges[0]), dtype=np.int32), edges),
                              shape=(blocks[0].shape[1], len(ids)))
            before = M.nnz
            M = ((M.astype(np.int32) + blocks[0].astype(np.int32) @ E) > 0).tocsr()
            if hierarchy is not None:
                M, _ = _close(M, *hierarchy, len(ids))
            tbox_added[kind] = int(M.nnz - before)
        blocks.append(M)

    _add_block(
        cls_ids, cls_iris, CLASS,
        "SELECT DISTINCT q.s, q.o FROM objs q JOIN t_ind i ON q.s=i.id "
        "JOIN t_cls c ON q.o=c.id WHERE q.p=?",
        (B.rdf_type,), cls_h,
    )
    # In the legacy (reasoner) setting ∃p.⊤ comes from the defined Some_ classes.
    if options.object_props and spec.materialized:
        _add_block(
            op_ids, op_iris, SOME,
            "SELECT DISTINCT q.s, q.p FROM objs q JOIN t_op p ON q.p=p.id "
            "JOIN t_ind i ON q.s=i.id", (), op_h,
        )
    if options.inverse_props:
        _add_block(
            op_ids, op_iris, SOME_INV,
            "SELECT DISTINCT q.o, q.p FROM objs q JOIN t_op p ON q.p=p.id "
            "JOIN t_ind i ON q.o=i.id", (), op_h,
        )
    if options.data_props and spec.materialized:
        _add_block(
            dp_ids, dp_iris, SOME_DATA,
            "SELECT DISTINCT q.s, q.p FROM datas q JOIN t_dp p ON q.p=p.id "
            "JOIN t_ind i ON q.s=i.id", (), dp_h,
        )

    X = sp.hstack(blocks, format="csr", dtype=bool) if blocks else \
        sp.csr_matrix((len(ind_ids), 0), dtype=bool)

    n_axioms = {k: len(v[0]) for k, v in tbox_edges.items()}
    log.info("TBox existential axioms C ⊑ ∃p.X used: %s; memberships added: %s",
             n_axioms, tbox_added or {})
    if any(added.values()):
        level = logging.WARNING if spec.materialized else logging.INFO
        log.log(level, "Memberships added by closing under the class/property hierarchy: %s%s",
                added, " -- the KG is NOT fully materialised!" if spec.materialized else "")

    subclass_of = [(int(a), int(b)) for a, b in zip(*cls_h) if a != b]

    _disambiguate_names(features)
    log.info("Extraction done in %.1fs", time.time() - t0)

    import owlready2

    return KGDataset(
        name=spec.name,
        individuals=ind_iris,
        features=features,
        X=X,
        subclass_of=subclass_of,
        implications=sorted(set(implications)),
        provenance={
            "source": str(spec.path),
            "materialized": spec.materialized,
            "reasoner": spec.reasoner,
            "owlready2": getattr(owlready2, "VERSION", "?"),
            "n_classes": len(cls_ids),
            "n_object_props": len(op_ids),
            "n_data_props": len(dp_ids),
            "n_punned": int(n_punned),
            "tbox_existential_axioms": n_axioms,
            "tbox_existential_memberships_added": tbox_added,
        },
    )


def _tbox_existentials(cur, world, cls_ids, op_ids, dp_ids) -> dict:
    """Edges (class index, property index) for every TBox axiom implying that all
    instances of a named class C belong to ∃p.⊤.

    WHY: a reasoner entails (∃p.⊤)(a) from C(a) and C ⊑ ∃p.X, but materialisation
    only writes ASSERTIONS between named entities: the filler is anonymous, so
    no p-triple is produced, and the ∃p.⊤ feature, if read only from triples,
    would be 0 for a. The conference pipeline captured these memberships because
    Pellet classified the defined classes Some_<p>_range ≡ ∃p.⊤. Here they are
    recovered from the TBox.

    Axioms considered (C named class, R a restriction blank node):
      C ⊑ R,  C ≡ R,  C ⊑/≡ (… ⊓ R ⊓ …)  (nested intersections included)
    with R one of
      ∃p.X  (X ≠ ⊥),  p hasValue a,  ≥n p[.X] / =n p[.X] with n ≥ 1,
    on an object property p (kind "some"), an inverse ObjectInverseOf(p)
    (kind "some_inv") or a data property d (kind "some_data").
    The edges are then propagated by the class hierarchy (the class block is
    already closed) and by the property hierarchy (closure applied afterwards).
    """
    from owlready2 import base as B

    ab = world._abbreviate
    OWL = "http://www.w3.org/2002/07/owl#"
    svf = ab(OWL + "someValuesFrom")
    hv = ab(OWL + "hasValue")
    inverse_of = ab(OWL + "inverseOf")
    card_preds = {B.owl_min_cardinality, B.owl_cardinality,
                  ab(OWL + "minQualifiedCardinality"), ab(OWL + "qualifiedCardinality")}

    # all triples whose subject is a blank node (TBox structure: restrictions, lists)
    on_prop, fillers, has_value, first, rest, inter, inv, is_restr = {}, {}, set(), {}, {}, {}, {}, set()
    for s_, p_, o_ in cur.execute("SELECT s, p, o FROM objs WHERE s < 0"):
        if p_ == B.rdf_type and o_ == B.owl_restriction:
            is_restr.add(s_)
        elif p_ == B.owl_onproperty:
            on_prop[s_] = o_
        elif p_ == svf:
            fillers[s_] = o_
        elif p_ == hv:
            has_value.add(s_)
        elif p_ == B.rdf_first:
            first[s_] = o_
        elif p_ == B.rdf_rest:
            rest[s_] = o_
        elif p_ == B.owl_intersectionof:
            inter[s_] = o_
        elif p_ == inverse_of:
            inv[s_] = o_
    min_one = set()
    for s_, p_, o_ in cur.execute("SELECT s, p, o FROM datas WHERE s < 0"):
        if p_ == hv:
            has_value.add(s_)
        elif p_ in card_preds:
            try:
                if int(o_) >= 1:
                    min_one.add(s_)
            except (TypeError, ValueError):
                pass

    def existential(r):
        """(kind, property storid) if blank node r implies ∃p.⊤, else None."""
        if r not in on_prop:
            return None
        ok = (r in fillers and fillers[r] != B.owl_nothing) or r in has_value or r in min_one
        if not ok:
            return None
        prop = on_prop[r]
        if prop < 0:  # ObjectInverseOf(p)
            return ("some_inv", inv[prop]) if prop in inv else None
        return ("prop", prop)

    def conjuncts(x, depth=0):
        """Members of a (nested) intersection, or x itself."""
        if x not in inter or depth > 20:
            return [x]
        out, node = [], inter[x]
        while node in first and depth < 10_000:
            out.extend(conjuncts(first[node], depth + 1))
            node = rest.get(node, B.rdf_nil)
            depth += 1
        return out

    sup_rows = cur.execute(
        "SELECT s, o FROM objs WHERE p IN (?, ?) AND s > 0 AND o < 0 "
        "UNION SELECT o, s FROM objs WHERE p = ? AND s < 0 AND o > 0",
        (B.rdfs_subclassof, B.owl_equivalentclass, B.owl_equivalentclass),
    ).fetchall()

    op_set, dp_set = set(op_ids.tolist()), set(dp_ids.tolist())
    pairs = {"some": set(), "some_inv": set(), "some_data": set()}
    for c, expr in sup_rows:
        for r in conjuncts(expr):
            e = existential(r)
            if e is None:
                continue
            kind, prop = e
            if kind == "some_inv":
                if prop in op_set:
                    pairs["some_inv"].add((c, prop))
            elif prop in op_set:
                pairs["some"].add((c, prop))
            elif prop in dp_set:
                pairs["some_data"].add((c, prop))

    def to_idx(pp, prop_ids):
        if not pp or len(cls_ids) == 0 or len(prop_ids) == 0:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        a = np.array(sorted(pp), dtype=np.int64)
        cs = np.argsort(cls_ids)
        ps = np.argsort(prop_ids)
        ci = cs[np.searchsorted(cls_ids, a[:, 0], sorter=cs).clip(0, len(cls_ids) - 1)]
        pi = ps[np.searchsorted(prop_ids, a[:, 1], sorter=ps).clip(0, len(prop_ids) - 1)]
        ok = (cls_ids[ci] == a[:, 0]) & (prop_ids[pi] == a[:, 1])
        return ci[ok], pi[ok]

    return {
        SOME: to_idx(pairs["some"], op_ids),
        SOME_INV: to_idx(pairs["some_inv"], op_ids),
        SOME_DATA: to_idx(pairs["some_data"], dp_ids),
    }


def _close(M: sp.csr_matrix, sub: np.ndarray, sup: np.ndarray, n: int):
    """Close memberships under a (sub ⊑ super) hierarchy: if a ∈ C and C ⊑ D then
    a ∈ D (RDFS entailment, rules rdfs9 / rdfs7 applied to ∃p.⊤).

    * legacy ontologies: REQUIRED. Pellet (through Owlready2) writes only the
      most specific inferred types; the old code got the super-class memberships
      from Owlready2's `instances()`, which follows the hierarchy.
    * materialised KGs (JDSet): it should add nothing; the number of added
      memberships is logged as a sanity check of the materialisation.
    Returns (closed matrix, number of added memberships)."""
    if len(sub) == 0 or M.nnz == 0:
        return M, 0
    S = sp.csr_matrix((np.ones(len(sub), dtype=np.int32), (sub, sup)), shape=(n, n))
    cur = M.astype(np.int32)
    start = cur.nnz
    for _ in range(n):  # at most the depth of the hierarchy
        nxt = ((cur + cur @ S) > 0).astype(np.int32)
        if nxt.nnz == cur.nnz:
            break
        cur = nxt
    return cur.astype(bool).tocsr(), int(cur.nnz - start)


def _fetch_pairs(cur, sql, params, row_ids: np.ndarray, col_ids: np.ndarray,
                 chunk: int = 1_000_000) -> tuple[np.ndarray, np.ndarray]:
    """Run a query returning (row storid, col storid) pairs and map storids to
    matrix indices with a vectorised binary search (instead of list.index)."""
    if len(row_ids) == 0 or len(col_ids) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    row_sorter = np.argsort(row_ids)
    col_sorter = np.argsort(col_ids)
    rows_out, cols_out = [], []
    cur.execute(sql, params)
    while True:
        batch = cur.fetchmany(chunk)
        if not batch:
            break
        arr = np.asarray(batch, dtype=np.int64)
        # BUG FIX: searchsorted returns len(ids) for a storid larger than all the
        # ids (e.g. an rdfs:subPropertyOf pointing to an undeclared property):
        # clip before indexing; the equality check below discards such rows.
        rp = np.minimum(np.searchsorted(row_ids, arr[:, 0], sorter=row_sorter), len(row_ids) - 1)
        cp = np.minimum(np.searchsorted(col_ids, arr[:, 1], sorter=col_sorter), len(col_ids) - 1)
        r = row_sorter[rp]
        c = col_sorter[cp]
        ok = (row_ids[r] == arr[:, 0]) & (col_ids[c] == arr[:, 1])
        rows_out.append(r[ok])
        cols_out.append(c[ok])
    if not rows_out:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(rows_out), np.concatenate(cols_out)


def _disambiguate_names(features: list[Feature]) -> None:
    """Make feature names unique (two classes with the same local name in
    different namespaces, e.g. dbo:Person and foaf:Person)."""
    seen: dict[str, int] = {}
    for f in features:
        seen[f.name] = seen.get(f.name, 0) + 1
    dup = {n for n, c in seen.items() if c > 1}
    for f in features:
        if f.name in dup:
            ns = f.iri.rsplit(local_name(f.iri), 1)[0].rstrip("#/")
            f.name = f"{local_name(ns)}:{f.name}"


def implication_closure(ds: KGDataset, indices: np.ndarray | None = None) -> sp.csr_matrix:
    """Transitive closure of the TBox implications between features, optionally
    restricted to the columns `indices` (e.g. the selected features).

    Returns a boolean matrix S with S[i, j] = 1 iff F_i ⊑ F_j is entailed (i != j),
    following chains through features that are NOT in `indices`, too. Hence,
    for any membership matrix M over those columns, (M + M @ S) > 0 adds every
    membership entailed by the hierarchy, in one step."""
    D = ds.n_features
    if ds.implications:
        a, b = np.array(ds.implications, dtype=np.int64).T
        S = sp.csr_matrix((np.ones(len(a), dtype=np.int32), (a, b)), shape=(D, D))
    else:
        S = sp.csr_matrix((D, D), dtype=np.int32)
    closure = S.copy()
    for _ in range(D):  # at most the depth of the hierarchy
        nxt = ((closure + closure @ S) > 0).astype(np.int32)
        if nxt.nnz == closure.nnz:
            break
        closure = nxt
    closure.setdiag(0)
    closure.eliminate_zeros()
    closure = closure.astype(bool).tocsr()
    if indices is not None:
        closure = closure[indices][:, indices].tocsr()
    return closure
