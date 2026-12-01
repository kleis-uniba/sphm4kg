"""
University of Bari Aldo Moro
@authors: Ivan Diliso, Nicola Fanizzi

LaTeX tables of the full-scale evaluation (NEW, journal version).

Reads out/<dataset>/<run>/folds.csv for the main run (default full_evaluation)
and for extra runs of single models (default: ripper), and writes

  * the main-text table: F1 on the positive class, one row per KG, simple and
    hard targets in two blocks, columns grouped into probabilistic predictions
    and axioms / rules;
  * the appendix tables, one per KG: every model (rows) with P, R, F1, MCC,
    AUC, AP (columns) as mean ± std over the targets, as in the conference
    version; AUC and AP are not reported for the crisp axioms / rules.

Aggregation: folds averaged per target, then targets averaged per KG and kind
(std: over the targets, ddof = 0, as in the conference version).
Missing results (e.g. RIPPER not run yet on a KG) are printed as "-".
Best value per KG (row, over all the models) in bold, second best underlined.

RIPPER predicts with its rule set, so it appears only among the axioms / rules.

Usage
    python3 src/export_results_latex.py                       # all KGs, default runs
    python3 src/export_results_latex.py --out-main doc/results_main.tex \
        --out-appendix doc/results_appendix.tex
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from MBM.datasets import OUT_DIR  # noqa: E402

DATASETS = {  # order and display names used in the paper
    "arco_5": "ArCo-5", "arco_10": "ArCo-10", "arco_20": "ArCo-20",
    "yago3_10": "YAGO3-10", "yago3_39k": "YAGO3-39k", "yago4_20": "YAGO4-20",
    "dbpedia_50k": "DBpedia-50k", "dbpedia_100k": "DBpedia-100k",
    "era_90": "ERA-90", "era_95": "ERA-95",
}
# (model, mode in folds.csv, display name)
PROB = [("MBNB", "prob", "MBNB"), ("HB_EM", "prob", "HB-EM"), ("HB_VB", "prob", "HB-VB"),
        ("HB_GD", "prob", "HB-SGD"), ("LogReg", "prob", "LogReg"), ("HLogReg", "prob", "HLogReg"),
        ("Tree", "prob", "Tree")]
AXIOM = [("MBNB", "axiom", "MBNB"), ("HB_EM", "axiom", "HB-EM"), ("HB_VB", "axiom", "HB-VB"),
         ("HB_GD", "axiom", "HB-SGD"), ("RIPPER", "prob", "RIPPER")]
METRIC_NAMES = {"F1": r"F$_1$-measure", "P": "precision", "R": "recall", "MCC": "MCC",
                "AUC": "AUC", "AP": "average precision"}


def load(out_dir: Path, datasets, run: str, extra_runs) -> pd.DataFrame:
    frames = []
    for ds in datasets:
        for r in [run, *extra_runs]:
            p = out_dir / ds / r / "folds.csv"
            if p.exists():
                f = pd.read_csv(p)
                f["dataset"] = ds
                frames.append(f)
    if not frames:
        raise FileNotFoundError(f"no folds.csv found under {out_dir}")
    f = pd.concat(frames, ignore_index=True)
    # one row per (dataset, target, model, mode, fold): extra runs never override
    return f.drop_duplicates(["dataset", "target", "model", "mode", "fold"], keep="first")


def aggregate(f: pd.DataFrame, metric: str) -> pd.DataFrame:
    per_target = f.groupby(["dataset", "kind", "model", "mode", "target"])[metric].mean()
    return per_target.groupby(["dataset", "kind", "model", "mode"]).mean()


def _fmt(v, digits=3):
    return "-" if v is None or not np.isfinite(v) else f"{v:.{digits}f}"


def _decorate(vals: list, digits=3) -> list[str]:
    """Bold the best, underline the second best (on the printed values)."""
    shown = [None if v is None or not np.isfinite(v) else round(v, digits) for v in vals]
    distinct = sorted({v for v in shown if v is not None}, reverse=True)
    out = []
    for v in shown:
        s = _fmt(v, digits)
        if v is not None and len(distinct) >= 1:
            if v == distinct[0]:
                s = rf"\textbf{{{s}}}"
            elif len(distinct) > 1 and v == distinct[1]:
                s = rf"\underline{{{s}}}"
        out.append(s)
    return out


def _block(agg, datasets, kind, groups, digits=3):
    rows = []
    for ds in datasets:
        # best / second best over ALL the models of the row (both groups):
        # the best model for each KG
        vals = [float(agg.get((ds, kind, m, mode), np.nan))
                for models in groups for m, mode, _ in models]
        cells = [rf"\ds{{{DATASETS.get(ds, ds)}}}"] + _decorate(vals, digits)
        rows.append(" & ".join(cells) + r" \\")
    return rows


def table(agg, datasets, metric, groups, group_titles, caption, label, digits=3) -> str:
    ncols = sum(len(g) for g in groups)
    colspec = "l" + "".join("c" * len(g) for g in groups)
    head1, cmid, start = [""], [], 2
    for g, title in zip(groups, group_titles):
        head1.append(rf"\multicolumn{{{len(g)}}}{{c}}{{\textbf{{{title}}}}}")
        cmid.append(rf"\cmidrule(lr){{{start}-{start + len(g) - 1}}}")
        start += len(g)
    head2 = [r"\textbf{KG}"] + [rf"\rotatebox{{90}}{{\textbf{{{name}}}}}" for g in groups for _, _, name in g]
    lines = [r"\begin{table}[tbp]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
             rf"\begin{{tabular}}{{{colspec}}}", r"\toprule",
             " & ".join(head1) + r" \\", " ".join(cmid),
             " & ".join(head2) + r" \\", r"\midrule"]
    for kind, title in (("simple", "Simple targets"), ("hard", "Hard targets")):
        lines.append(rf"\multicolumn{{{ncols + 1}}}{{l}}{{\emph{{{title}}}}} \\")
        lines += _block(agg, datasets, kind, groups, digits)
        lines.append(r"\midrule" if kind == "simple" else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def aggregate_std(f: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Mean and std over the targets of the per-target fold means (as in the
    conference version: np.std, ddof=0)."""
    per_target = f.groupby(["dataset", "kind", "model", "mode", "target"])[metric].mean()
    g = per_target.groupby(["dataset", "kind", "model", "mode"])
    return pd.DataFrame({"mean": g.mean(), "std": g.std(ddof=0)})


DS_METRICS = [("P", "P"), ("R", "R"), ("F1", r"F$_1$"), ("MCC", "MCC"), ("AUC", "AUC"), ("AP", "AP")]
CRISP_NA = {"AUC", "AP"}  # not reported for the crisp axioms / rules


def dataset_table(f: pd.DataFrame, ds: str, digits=3) -> str:
    stats = {m: aggregate_std(f[f.dataset == ds], m) for m, _ in DS_METRICS}
    lines = [r"\begin{table}[tbp]", r"\centering",
             rf"\caption{{Results on \ds{{{DATASETS.get(ds, ds)}}}: mean $\pm$ standard deviation over the "
             r"targets (each target averaged over the 5 folds) of precision (P), recall (R) and F$_1$-measure "
             r"on the positive class, MCC, AUC and average precision (AP), for the probabilistic predictions "
             r"and for the extracted axioms (rule sets for RIPPER). For each category of targets, the best mean "
             r"per metric is in bold and the second best is underlined; ``-'': not available.}",
             rf"\label{{tab:results-{ds.replace('_', '-')}}}",
             r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{l" + "c" * len(DS_METRICS) + "}", r"\toprule",
             r"\textbf{Model} & " + " & ".join(rf"\textbf{{{h}}}" for _, h in DS_METRICS) + r" \\",
             r"\midrule"]
    groups = [("Probabilistic predictions", PROB), ("Axioms / rules", AXIOM)]
    for kind, title in (("simple", "Simple targets"), ("hard", "Hard targets")):
        lines.append(rf"\multicolumn{{{len(DS_METRICS) + 1}}}{{l}}{{\textbf{{{title}}}}} \\")
        # best / second best per metric over all the rows of this category
        cols = {}
        for m, _ in DS_METRICS:
            vals = []
            for _, models in groups:
                for mod, mode, _ in models:
                    na = m in CRISP_NA and (mode == "axiom" or mod == "RIPPER")
                    key = (ds, kind, mod, mode)
                    vals.append(np.nan if na or key not in stats[m].index else float(stats[m].loc[key, "mean"]))
            cols[m] = _decorate(vals, digits)
        i = 0
        for gtitle, models in groups:
            lines.append(rf"\multicolumn{{{len(DS_METRICS) + 1}}}{{l}}{{\emph{{{gtitle}}}}} \\")
            for mod, mode, name in models:
                cells = [rf"\quad {name}"]
                for m, _ in DS_METRICS:
                    key = (ds, kind, mod, mode)
                    na = m in CRISP_NA and (mode == "axiom" or mod == "RIPPER")
                    if na or key not in stats[m].index or not np.isfinite(stats[m].loc[key, "mean"]):
                        cells.append("-")
                    else:
                        sd = float(stats[m].loc[key, "std"])
                        cells.append(rf"{cols[m][i]} {{\scriptsize$\pm${sd:.{digits}f}}}")
                lines.append(" & ".join(cells) + r" \\")
                i += 1
        lines.append(r"\midrule" if kind == "simple" else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--run", default="full_evaluation")
    ap.add_argument("--extra-runs", nargs="*", default=["ripper"])
    ap.add_argument("--main-metric", default="F1")
    ap.add_argument("--out-main", type=Path, default=Path("results_main.tex"))
    ap.add_argument("--out-appendix", type=Path, default=Path("results_appendix.tex"))
    args = ap.parse_args()

    f = load(args.out_dir, args.datasets, args.run, args.extra_runs)
    titles = ["Probabilistic predictions", "Axioms / rules"]
    note = (r" For each KG, the best value over all the models in the table is in bold and the second best is underlined; "
            r"``-'': not available.")

    agg = aggregate(f, args.main_metric).to_dict()
    main_tab = table(agg, args.datasets, args.main_metric, [PROB, AXIOM], titles,
                     rf"{METRIC_NAMES.get(args.main_metric, args.main_metric)} on the positive class, "
                     r"averaged over the targets of each KG, for the probabilistic predictions and for the "
                     r"extracted axioms (rule sets for RIPPER)." + note,
                     f"tab:results-{args.main_metric.lower()}")
    args.out_main.write_text(main_tab, encoding="utf-8")

    parts = [dataset_table(f, ds) for ds in args.datasets if (f.dataset == ds).any()]
    args.out_appendix.write_text("\n".join(parts), encoding="utf-8")
    print(f"written {args.out_main} and {args.out_appendix}")


if __name__ == "__main__":
    main()
