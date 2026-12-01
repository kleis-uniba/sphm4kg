"""
University of Bari Aldo Moro
@authors: Ivan Diliso, Nicola Fanizzi

Export the generated learning problems as LaTeX tables for the paper appendix
(NEW, journal version). Reads only data/targets/<dataset>/targets.json.

Output: one summary table over all the KGs + one longtable per KG with, for
every target, its definition, |P_C|, prevalence and the Jaccard similarity with
the closest single feature.

Usage
    python3 src/export_targets_latex.py --out paper/appendix_learning_problems.tex
    python3 src/export_targets_latex.py --datasets arco_20 yago4_20 --n-features arco_20=124 ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from MBM.datasets import TARGETS_DIR  # noqa: E402

# order and display names used in the paper
DISPLAY = {
    "arco_5": "ArCo-5", "arco_10": "ArCo-10", "arco_20": "ArCo-20",
    "yago3_10": "YAGO3-10", "yago3_39k": "YAGO3-39k", "yago4_20": "YAGO4-20",
    "dbpedia_50k": "DBpedia-50k", "dbpedia_100k": "DBpedia-100k",
    "era_90": "ERA-90", "era_95": "ERA-95",
}
# |F| after feature selection (from the train_evaluate.py logs, "X = (N, |F|)")
N_FEATURES = {"arco_5": 256, "arco_10": 206, "arco_20": 124, "dbpedia_50k": 256,
              "dbpedia_100k": 256, "era_90": 53, "era_95": 48, "yago3_10": 256,
              "yago3_39k": 256, "yago4_20": 256}
# namespace -> prefix, used only for local names that occur in more than one namespace
PREFIXES = [("xmlns.com/foaf/0.1/", "foaf"), ("data.europa.eu/949/", "era"),
            ("dbpedia.org/ontology/", "dbo"), ("schema.org/", "schema"),
            ("w3id.org/arco/ontology/core/", "core"), ("w3id.org/italia/onto/l0/", "l0"),
            ("w3id.org/italia/onto/CLV/", "clv")]


def _local(iri: str) -> str:
    return iri.rstrip("/").rsplit("#", 1)[-1].rsplit("/", 1)[-1]


def _prefix(iri: str) -> str:
    for ns, p in PREFIXES:
        if ns in iri:
            return p
    return iri.rstrip("/#").rsplit("/", 2)[-2]


def _tex(s: str) -> str:
    return s.replace("\\", "").replace("_", r"\_").replace("&", r"\&").replace("%", r"\%") \
            .replace("#", r"\#").replace("$", r"\$")


def _literal(lit: dict, clash: set[str]) -> str:
    name = _local(lit["iri"])
    shown = f"{_prefix(lit['iri'])}{{:}}{name}" if name in clash else name
    shown = r"\mathsf{" + _tex(shown) + "}"
    if lit["kind"] == "class":
        return shown
    if lit["kind"] == "some":
        return r"\exists " + shown + r".\top"
    if lit["kind"] == "some_inv":
        return r"\exists " + shown + r"^{-}.\top"
    return r"\exists " + shown + r".\top"  # some_data


def _definition(t: dict, clash: set[str]) -> str:
    parts = []
    for conj in t["dnf_iri"]:
        lits = [_literal(l, clash) for l in conj]
        parts.append(lits[0] if len(lits) == 1 else "(" + r" \sqcap ".join(lits) + ")")
    return "$" + r" \sqcup ".join(parts) + "$"


def _clashes(meta: dict) -> set[str]:
    seen: dict[str, set[str]] = {}
    for f in meta["features_used"]:
        seen.setdefault(_local(f["iri"]), set()).add(f["iri"])
    return {n for n, iris in seen.items() if len(iris) > 1}


def _num(n: int) -> str:
    return f"{n:,}".replace(",", r"\,")


def summary_table(metas: dict[str, dict]) -> str:
    rows = []
    for ds, m in metas.items():
        T = m["targets"]
        s = [t for t in T if t["kind"] == "simple"]
        h = [t for t in T if t["kind"] == "hard"]
        prev = [100 * t["stats"]["prevalence"] for t in T]
        lit = lambda L: f"{sum(t['stats']['n_literals'] for t in L) / len(L):.1f}" if L else "--"
        jm = max(t["stats"]["max_jaccard_single_feature"] for t in T)
        rows.append(f"\\ds{{{DISPLAY.get(ds, ds)}}} & {N_FEATURES.get(ds, '--')} & "
                    f"{len(s)} & {len(h)} & {min(prev):.1f}--{max(prev):.1f} & {lit(s)} & {lit(h)} & "
                    f"{jm:.2f} \\\\")
    return r"""\begin{table}[ht]
\centering
\caption{Overview of the learning problems per KG: number of selected features $|\F|$, number of simple (S) and hard (H) targets, range of prevalence $|P_C|/|\Ind|$, mean number of literals per definition, and maximum Jaccard similarity between a target and a single feature in $\B$.}
\label{tab:lp-overview}
\small
\begin{tabular}{lrrrcrrr}
\toprule
\textbf{KG} & $\bm{|\F|}$ & \textbf{S} & \textbf{H} & \textbf{Prev.\ (\%)} & \textbf{Lit.\ S} & \textbf{Lit.\ H} & $\bm{\max J}$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""


def dataset_table(ds: str, m: dict) -> str:
    clash = _clashes(m)
    name = DISPLAY.get(ds, ds)
    lines = []
    for kind, tag in (("simple", "S"), ("hard", "H")):
        T = [t for t in m["targets"] if t["kind"] == kind]
        if not T:
            continue
        lines.append(r"\multicolumn{5}{l}{\emph{" + ("Simple" if kind == "simple" else "Hard")
                     + r" targets}} \\")
        for k, t in enumerate(T, 1):
            st = t["stats"]
            lines.append(f"{tag}{k} & {_definition(t, clash)} & {_num(st['n_positives'])} & "
                         f"{100 * st['prevalence']:.1f} & {st['max_jaccard_single_feature']:.2f} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    return rf"""{{\footnotesize
\begin{{longtable}}{{@{{}}l>{{\raggedright\arraybackslash}}p{{0.66\textwidth}}rrr@{{}}}}
\caption{{Learning problems for \ds{{{name}}} ($|\Ind| = {_num(m['n_individuals'])}$). $|P_C|$: number of positive examples; $\max J$: Jaccard similarity with the closest feature in $\B$.}}
\label{{tab:lp-{ds.replace('_', '-')}}} \\
\toprule
& Definition & $|P_C|$ & Prev.\ (\%) & $\max J$ \\
\midrule
\endfirsthead
\toprule
& Definition & $|P_C|$ & Prev.\ (\%) & $\max J$ \\
\midrule
\endhead
""" + "\n".join(lines) + "\n\\end{longtable}}\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(DISPLAY))
    ap.add_argument("--targets-dir", type=Path, default=TARGETS_DIR)
    ap.add_argument("--out", type=Path, default=Path("appendix_learning_problems.tex"))
    args = ap.parse_args()
    metas = {}
    for ds in args.datasets:
        p = args.targets_dir / ds / "targets.json"
        if p.exists():
            metas[ds] = json.loads(p.read_text(encoding="utf-8"))
    intro = r"""\section{Learning Problems}\label{app:learning-problems}
This appendix details the learning problems generated with the procedure of Sect.~\ref{sec:targets}.
Tab.~\ref{tab:lp-overview} summarizes them per KG; Tables~\ref{tab:lp-arco-5}--\ref{tab:lp-era-95} report, for each target, the defining axiom $C \equiv \bigsqcup_j \bigsqcap_{i \in I_j} F_i$, the number of positive examples $|P_C|$, the prevalence $|P_C|/|\Ind|$ and the maximum Jaccard similarity between $P_C$ and the extension of a single feature in $\B$.
Simple and hard targets are denoted by S$k$ and H$k$, respectively. Local names occurring in more than one namespace are prefixed with the namespace (e.g., $\mathsf{foaf{:}Person}$).
"""
    body = [intro, summary_table(metas)] + [dataset_table(ds, m) for ds, m in metas.items()]
    args.out.write_text("\n".join(body), encoding="utf-8")
    print(f"written {args.out} ({len(metas)} KGs)")


if __name__ == "__main__":
    main()
