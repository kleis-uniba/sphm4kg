"""
Audit of the CONFERENCE (v1) targets in data/onto_target/<onto>-t.nt against the
criteria of the new generator (MBM/targets.py, doc/TARGET_GENERATION.md).

For every v1 target it reports: prevalence, number of disjuncts, disjuncts that
are redundant (they uniquely cover < 5% of the positives), literals that are
redundant (removing them changes the target by < 5%), the maximum Jaccard
similarity with a single feature, and how many literals are NOT in the feature
vocabulary actually given to the models (VarianceThreshold(0.1)).

    cd src && python3 legacy/audit_v1_targets.py --dataset lubm

On LUBM this shows, e.g., that every hard target has 3-4 redundant literals
(conjuncts subsumed by the others) and that 16/45 literals are outside the
13-feature vocabulary of the models.
"""

import argparse
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from MBM.datasets import DATA_DIR  # noqa: E402
from MBM.dnf import dnf_extension, jaccard  # noqa: E402
from MBM.kg_data import ExtractionOptions, local_name  # noqa: E402
from MBM.pipeline import prepare, selection_config, setup_logging  # noqa: E402

RDF = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}"
OWL = "{http://www.w3.org/2002/07/owl#}"
TARGET_FILES = {"lubm": "lubm-t.nt", "financial": "financial-abbrev-t.nt",
                "krkzeroone": "KRKZEROONE-t.nt", "ntnames": "NTNames-t.nt",
                "dbpedia": "dbpedia_parsed.xml-t.nt", "yago": "yago_parsed.xml-t.nt"}


def parse_expr(el):
    if el.get(RDF + "about"):
        return ("atom", local_name(el.get(RDF + "about")))
    for tag, op in (("unionOf", "or"), ("intersectionOf", "and")):
        c = el.find(OWL + tag)
        if c is not None:
            return (op, [parse_expr(m) for m in c])
    raise ValueError("unsupported class expression")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=sorted(TARGET_FILES))
    ap.add_argument("--delta", type=float, default=0.05)
    args = ap.parse_args()
    setup_logging("WARNING")

    root = ET.parse(DATA_DIR / "onto_target" / TARGET_FILES[args.dataset]).getroot()
    targets = {}
    for cl in root.findall(OWL + "Class"):
        eq = cl.find(OWL + "equivalentClass")
        if eq is not None:
            targets[local_name(cl.get(RDF + "about", ""))] = parse_expr(eq[0])

    # same features as the conference train_evaluate.py (data properties included)
    d = prepare(args.dataset, ExtractionOptions(data_props=True), selection_config("legacy"))
    kg, X = d.kg, d.kg.X.tocsc()
    col = {f.name: j for j, f in enumerate(kg.features)}
    vocab = {f.name for f in d.vocabulary}

    def to_dnf(e):
        if e[0] == "atom":
            return [[col[e[1]]]]
        if e[0] == "and":
            return [[col[a[1]] for a in e[1]]]
        return [c for m in e[1] for c in to_dnf(m)]

    N = X.shape[0]
    cols = [X[:, j].toarray().ravel().astype(bool) for j in range(X.shape[1])]
    print(f"{'target':16s} {'prev':>5s} {'#disj':>5s} {'redund.disj':>11s} "
          f"{'redund.lit':>10s} {'maxJacc(feat)':>13s} {'lits∉vocab':>10s}")
    for n in sorted(targets):
        dnf = to_dnf(targets[n])
        T = dnf_extension(X, dnf)
        nT = T.sum()
        exts = [dnf_extension(X, [c]) for c in dnf]
        cnt = np.sum(exts, 0)
        red_d = sum(np.count_nonzero(e & (cnt == 1)) < args.delta * nT for e in exts)
        red_l = sum(
            np.count_nonzero(dnf_extension(X, [[x for x in c if x != l]]) & ~T) < args.delta * nT
            for c in dnf if len(c) > 1 for l in c)
        jac = max(jaccard(T, c) for c in cols)
        out = sum(kg.features[l].name not in vocab for c in dnf for l in c)
        nl = sum(len(c) for c in dnf)
        print(f"{n:16s} {nT / N:5.2f} {len(dnf):5d} {red_d:11d} {red_l:10d} {jac:13.3f} {out:>4d}/{nl}")


if __name__ == "__main__":
    main()
