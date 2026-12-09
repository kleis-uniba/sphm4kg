from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from MBM.datasets import CACHE_DIR, OUT_DIR, TARGETS_DIR  # noqa: E402
from MBM.kg_data import KGDataset, implication_closure  # noqa: E402
from export_results_latex import DATASETS  # noqa: E402
from export_incompleteness_latex import ABLATION_DATASETS, SETTINGS  # noqa: E402

# (model, mode, column with the DNF, display)
MODELS = [("MBNB", "axiom", "axiom", "MBNB"), ("HB_EM", "axiom", "axiom", "HB-EM"),
          ("HB_VB", "axiom", "axiom", "HB-VB"), ("HB_GD", "axiom", "axiom", "HB-SGD"),
          ("RIPPER", "prob", "rule", "RIPPER")]
TABLE3_MODELS = ["HB-EM", "HB-VB", "RIPPER"]  # structure table (sizes, P_D, R_D)
SETTING_TITLES = {"complete": "Complete", "facts": "Facts", "labels": "Labels", "both": "Both"}


# ---------------------------------------------------------------- parsing
def parse(s) -> list[tuple[list[str], list[str]]]:
    """'(A ⊓ ¬B) ⊔ C' -> [(['A'], ['B']), (['C'], [])]; '⊥' / NaN -> []; empty
    conjunctions ('⊤', evaluated as ⊥ in MBM/dnf.py) are dropped."""
    if not isinstance(s, str) or s.strip() in ("", "⊥"):
        return []
    out = []
    for d in s.split(" ⊔ "):
        d = d.strip()
        if d.startswith("(") and d.endswith(")"):
            d = d[1:-1]
        if d == "⊤":
            continue
        lits = [x.strip() for x in d.split(" ⊓ ")]
        out.append(([x for x in lits if not x.startswith("¬")], [x[1:] for x in lits if x.startswith("¬")]))
    return out


# ---------------------------------------------------------------- reasoning
class TBox:
    def __init__(self, kg: KGDataset, names: set[str]):
        all_names = {f.name: j for j, f in enumerate(kg.features)}
        unknown = names - all_names.keys()
        if unknown:
            raise KeyError(f"{kg.name}: unknown features {sorted(unknown)[:5]}")
        self.idx = {n: k for k, n in enumerate(sorted(names))}
        cols = np.array([all_names[n] for n in sorted(names)], dtype=np.int64)
        self.S = implication_closure(kg, cols).toarray()

    def imp(self, a: str, b: str) -> bool:  # a ⊑ b
        return a == b or bool(self.S[self.idx[a], self.idx[b]])

    def subsumed(self, d, g) -> bool:  # T |= D ⊑ G, on the positive literals of D
        return all(any(self.imp(x, y) for x in d[0]) for y in g[0])

    def shorten(self, dnf):
        """TBox-based shortening (as MBM/axioms.py), extended to negated
        conditions: ¬B is redundant next to ¬A when B ⊑ A (¬A ⊑ ¬B); disjuncts
        are pruned only when their negated parts coincide."""
        out = []
        for pos, neg in dnf:
            pos = list(dict.fromkeys(pos))
            neg = list(dict.fromkeys(neg))
            kp = [f for a, f in enumerate(pos)
                  if not any(self.imp(g, f) and (not self.imp(f, g) or b < a)
                             for b, g in enumerate(pos) if b != a)]
            kn = [f for a, f in enumerate(neg)
                  if not any(self.imp(f, g) and (not self.imp(g, f) or b < a)
                             for b, g in enumerate(neg) if b != a)]
            out.append((kp, kn))

        def sub(d1, d2):
            return set(d1[1]) == set(d2[1]) and all(any(self.imp(g, f) for g in d1[0]) for f in d2[0])

        return [d1 for a, d1 in enumerate(out)
                if not any(sub(d1, d2) and (not sub(d2, d1) or b < a) for b, d2 in enumerate(out) if b != a)]


# ---------------------------------------------------------------- measures
def categorize(tb: TBox, d, gold) -> str:
    """Category of a learnt disjunct w.r.t. the gold disjuncts (first match):
    exact (D ≡ G), specific (D ⊏ G), general (G ⊏ D), unrelated. A disjunct
    with negated conditions is never more general than a gold one (under the
    OWA a negated condition is never entailed)."""
    le = [tb.subsumed(d, g) for g in gold]
    ge = [not d[1] and tb.subsumed(g, d) for g in gold]
    if any(a and b for a, b in zip(le, ge)):
        return "exact"
    if any(le):
        return "specific"
    if any(ge):
        return "general"
    return "unrelated"


TAXONOMY = ["exact", "specific", "general", "unrelated"]


def measures(tb: TBox, learnt, gold) -> dict:
    n_disj = len(learnt)
    cats = [categorize(tb, d, gold) for d in learnt]
    tax = {f"share_{c}": (cats.count(c) / len(cats) if cats else np.nan) for c in TAXONOMY}
    rec = float(np.mean([any(tb.subsumed(d, g) for d in learnt) for g in gold])) if gold else np.nan
    prec = float(np.mean([any(tb.subsumed(d, g) for g in gold) for d in learnt])) if learnt else np.nan
    return {"n_disj": n_disj, "n_lit": sum(len(p) + len(n) for p, n in learnt),
            "n_neg": sum(len(n) for _, n in learnt), "d_prec": prec, "d_rec": rec, **tax}


def compute(out_dir: Path, cache_dir: Path, targets_dir: Path, datasets) -> pd.DataFrame:
    rows = []
    for ds in datasets:
        T = json.loads((targets_dir / ds / "targets.json").read_text(encoding="utf-8"))
        gold = {t["name"]: [(list(c), []) for c in t["dnf"]] for t in T["targets"]}
        kinds = {t["name"]: t["kind"] for t in T["targets"]}
        frames = []
        for key, _, runs in SETTINGS:
            for r in runs:
                p = out_dir / ds / r / "folds.csv"
                if p.exists():
                    f = pd.read_csv(p)
                    f["setting"] = key
                    frames.append(f)
        f = pd.concat(frames, ignore_index=True)
        sel = pd.concat([f[(f.model == m) & (f["mode"] == mode)].assign(dnf_str=f[col], disp=name)
                         for m, mode, col, name in MODELS], ignore_index=True)
        sel = sel.drop_duplicates(["setting", "target", "model", "fold"])
        parsed = [parse(s) for s in sel["dnf_str"]]
        names = {x for dnf in parsed for p, n in dnf for x in p + n}
        names |= {x for g in gold.values() for p, _ in g for x in p}
        kg = KGDataset.load(cache_dir / ds)
        tb = TBox(kg, names)
        for (_, r), dnf in zip(sel.iterrows(), parsed):
            m = measures(tb, tb.shorten(dnf), gold[r.target])
            rows.append({"dataset": ds, "setting": r.setting, "target": r.target, "kind": kinds[r.target],
                         "fold": r.fold, "model": r["disp"], **m})
        for t, g in gold.items():  # reference: the gold definitions themselves
            rows.append({"dataset": ds, "setting": "gold", "target": t, "kind": kinds[t], "fold": 0,
                         "model": "Gold", "n_disj": len(g), "n_lit": sum(len(p) for p, _ in g),
                         "n_neg": 0, "d_prec": np.nan, "d_rec": np.nan,
                         **{f"share_{c}": np.nan for c in TAXONOMY}})
        print(f"[{ds}] {len(sel)} axioms / rule sets analysed")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- LaTeX
COLS = [("n_disj", "Disj.", 1), ("n_lit", "Lit.", 1), ("n_neg", "Neg.", 1), ("d_prec", "P$_D$", 2),
        ("d_rec", "R$_D$", 2)]


TAX_COLS = [("share_exact", "Exact", 2), ("share_specific", "Spec.", 2), ("share_general", "Gen.", 2),
            ("share_unrelated", "Unrel.", 2)]
TABLE4_COLS = TAX_COLS + [("d_rec", "R$_D$", 2)]


def _agg(df: pd.DataFrame, by_kg: bool) -> pd.DataFrame:
    cols = [c for c, _, _ in COLS + TAX_COLS]
    t = df.groupby(["dataset", "setting", "model", "kind", "target"])[cols].mean()
    k = t.groupby(["dataset", "setting", "model", "kind"]).mean()
    return k if by_kg else k.groupby(["setting", "model", "kind"]).mean()


def _cell(v, d):
    return "-" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def _table(a: pd.DataFrame, caption: str, label: str, prefix: tuple = (), cols=None, gold_row=True,
           models=None) -> str:
    cols = COLS if cols is None else cols
    models = TABLE3_MODELS if models is None else models
    kinds = [("simple", "Simple targets"), ("hard", "Hard targets")]
    nc = len(cols)
    lines = [r"\begin{table}[tbp]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\footnotesize", r"\setlength{\tabcolsep}{4.5pt}",
             r"\begin{tabular}{ll" + "c" * (2 * nc) + "}", r"\toprule",
             rf" & & \multicolumn{{{nc}}}{{c}}{{\textbf{{Simple targets}}}} & "
             rf"\multicolumn{{{nc}}}{{c}}{{\textbf{{Hard targets}}}} \\",
             rf"\cmidrule(lr){{3-{2 + nc}}} \cmidrule(lr){{{3 + nc}-{2 + 2 * nc}}}",
             r"\textbf{Setting} & \textbf{Model} & "
             + " & ".join(rf"\textbf{{{h}}}" for _ in kinds for _, h, _ in cols) + r" \\", r"\midrule"]

    def row(setting, model, label_s):
        cells = [label_s, model]
        for kind, _ in kinds:
            key = (*prefix, setting, model, kind)
            for c, _, d in cols:
                v = a.loc[key, c] if key in a.index else np.nan
                if model == "Gold" and c in ("n_neg", "d_prec", "d_rec"):
                    cells.append("")
                else:
                    cells.append(_cell(v, d))
        return " & ".join(cells) + r" \\"

    if gold_row:
        lines.append(row("gold", "Gold", r"\emph{Target}"))
    for n, (key, _, _) in enumerate(SETTINGS):
        if gold_row or n > 0:
            lines.append(r"\midrule")
        for i, name in enumerate(models):
            lines.append(row(key, name, SETTING_TITLES[key] if i == 0 else ""))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


CAPTION = (r"Structure of the extracted axioms (rule sets for RIPPER) compared with the target definitions{where}: "
           r"number of disjuncts (Disj.), of literals (Lit.) and of negated conditions (Neg.), after removing the "
           r"literals and disjuncts that are redundant w.r.t.\ the TBox, and disjunct precision (P$_D$) and recall "
           r"(R$_D$), i.e.\ the share of learnt disjuncts that are subsumed by some target disjunct and the share of "
           r"target disjuncts that subsume some learnt disjunct. Settings as in Tab.~\ref{{tab:results-incompleteness}}.")


CAPTION_TAX = (r"Categories of the learnt disjuncts (after removing the literals and disjuncts that are redundant "
               r"w.r.t.\ the TBox) compared with the target disjuncts, averaged over the targets of {abl}: share of learnt disjuncts that are "
               r"equivalent to a target disjunct (Exact), strictly subsumed by one (Spec.), strictly subsuming one "
               r"(Gen.), or none of these (Unrel.); disjunct recall (R$_D$): share of target disjuncts that subsume "
               r"some learnt disjunct. Disjuncts with negated conditions (RIPPER) are never counted as more general. "
               r"Settings as in Tab.~\ref{tab:results-incompleteness}.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS),
                    help="KGs analysed (CSV); the tables use only the ablation KGs among them")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    ap.add_argument("--targets-dir", type=Path, default=TARGETS_DIR)
    ap.add_argument("--csv", type=Path, default=Path("axiom_structure.csv"))
    ap.add_argument("--out-main", type=Path, default=Path("results_axioms.tex"))
    ap.add_argument("--out-appendix", type=Path, default=Path("results_axioms_appendix.tex"))
    ap.add_argument("--out-taxonomy", type=Path, default=Path("results_axioms_taxonomy.tex"))
    args = ap.parse_args()

    df = compute(args.out_dir, args.cache_dir, args.targets_dir, args.datasets)
    df.to_csv(args.csv, index=False)

    # Table 3 (+ appendix): ablation KGs, HB-EM / HB-VB / RIPPER
    abl = [d for d in args.datasets if d in ABLATION_DATASETS]
    d3 = df[df.dataset.isin(abl)]
    names = ", ".join(rf"\ds{{{DATASETS.get(d, d)}}}" for d in abl)
    main_tab = _table(_agg(d3, by_kg=False),
                      CAPTION.replace("{where}", rf", averaged over the targets of {names}").replace("{{", "{").replace("}}", "}"),
                      "tab:results-axioms")
    args.out_main.write_text(main_tab, encoding="utf-8")
    a = _agg(d3, by_kg=True)
    parts = [_table(a, CAPTION.replace("{where}", rf" on \ds{{{DATASETS.get(d, d)}}}").replace("{{", "{").replace("}}", "}"),
                    f"tab:results-axioms-{d.replace('_', '-')}", prefix=(d,)) for d in abl]
    args.out_appendix.write_text("\n".join(parts), encoding="utf-8")

    # Table 4: all the models, ablation KGs (same KGs in every setting)
    args.out_taxonomy.write_text(
        _table(_agg(d3, by_kg=False), CAPTION_TAX.replace("{abl}", names), "tab:results-taxonomy",
               cols=TABLE4_COLS, gold_row=False, models=[m[3] for m in MODELS]), encoding="utf-8")
    print(f"written {args.csv}, {args.out_main}, {args.out_appendix}, {args.out_taxonomy}")

if __name__ == "__main__":
    main()
