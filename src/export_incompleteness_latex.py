from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from MBM.datasets import OUT_DIR  # noqa: E402
from export_results_latex import DATASETS, _decorate  # noqa: E402

ABLATION_DATASETS = ["arco_20", "yago3_39k", "yago4_20", "dbpedia_50k", "era_95"]
SETTINGS = [  # (key, title, runs)
    ("complete", "Complete", ["full_evaluation", "ripper", "pu"]),
    ("facts", "Missing facts", ["mr05", "ripper_mr05", "pu_mr05"]),
    ("labels", "Missing labels", ["lab05", "ripper_lab05", "pu_lab05"]),
    ("both", "Both", ["lab05_mr05", "ripper_mr05_lab05", "pu_mr05_lab05"]),
]
ROWS = [  # (type label, model, mode, display)
    ("Pred.", "HB_EM", "prob", "HB-EM"), ("", "HB_VB", "prob", "HB-VB"),
    ("", "LogReg", "prob", "LogReg"), ("", "LogReg_PU", "prob", "LogReg-PU"),
    ("Axiom", "HB_EM", "axiom", "HB-EM"), ("", "HB_VB", "axiom", "HB-VB"),
    ("", "RIPPER", "prob", "RIPPER"),
]
KINDS = [("simple", "S"), ("hard", "H")]


def load(out_dir: Path, datasets, metric: str) -> dict:
    """(dataset, setting, kind, model, mode) -> mean over targets of the fold means."""
    out = {}
    for ds in datasets:
        for key, _, runs in SETTINGS:
            frames = [pd.read_csv(p) for r in runs if (p := out_dir / ds / r / "folds.csv").exists()]
            if not frames:
                continue
            f = pd.concat(frames, ignore_index=True)
            f = f.drop_duplicates(["target", "model", "mode", "fold"], keep="first")
            agg = (f.groupby(["kind", "model", "mode", "target"])[metric].mean()
                    .groupby(["kind", "model", "mode"]).mean())
            for (kind, model, mode), v in agg.items():
                out[(ds, key, kind, model, mode)] = float(v)
    return out


PROB_COLS = [("HB_EM", "prob", "HB-EM"), ("HB_VB", "prob", "HB-VB"),
             ("LogReg", "prob", "LogReg"), ("LogReg_PU", "prob", "LogReg-PU")]
AXIOM_COLS = [("HB_EM", "axiom", "HB-EM"), ("HB_VB", "axiom", "HB-VB"), ("RIPPER", "prob", "RIPPER")]
PERTURBED = [s for s in SETTINGS if s[0] != "complete"]  # complete data: see the full-results table


SHORT = {"complete": "Complete", "facts": "Facts", "labels": "Labels", "both": "Both"}


def table(res: dict, datasets, metric_name: str, digits=3) -> str:
    """Single table: rows = KG x model; columns = target category (simple /
    hard) x setting, so that each row shows how one model changes across the
    settings. For each KG and column, the best model is in bold, the second
    underlined."""
    rows = [(m, mode, name) for m, mode, name in PROB_COLS] + \
           [(m, mode, name if m == "RIPPER" else f"{name} (axiom)") for m, mode, name in AXIOM_COLS]
    # complete data are in the full-results table (Tab. results-f1)
    cols = [(kind, key) for kind, _ in KINDS for key, _, _ in PERTURBED]
    ns = len(PERTURBED)
    lines = [r"\begin{table}[tbp]", r"\centering",
             rf"\caption{{{metric_name} on the positive class for the simple and hard targets in the "
             r"incompleteness settings, averaged over the targets of each KG, for the probabilistic predictions and "
             r"for the extracted axioms (rule sets for RIPPER). Facts: a fraction $\rho = 0.5$ of the input facts is "
             r"hidden; Labels: a fraction $\rho = 0.5$ of the positive training labels is hidden; Both: the two "
             r"together. Results on complete data are reported in Tab.~\ref{tab:results-f1}. For each KG and column, the best value is in bold and the second best is underlined.}",
             r"\label{tab:results-incompleteness}",
             r"\footnotesize", r"\setlength{\tabcolsep}{6pt}",
             r"\begin{tabular}{ll" + "c" * len(cols) + "}", r"\toprule",
             rf" & & \multicolumn{{{ns}}}{{c}}{{\textbf{{Simple targets}}}} & "
             rf"\multicolumn{{{ns}}}{{c}}{{\textbf{{Hard targets}}}} \\",
             rf"\cmidrule(lr){{3-{2 + ns}}} \cmidrule(lr){{{3 + ns}-{2 + 2 * ns}}}",
             r"\textbf{KG} & \textbf{Model} & " + " & ".join(rf"\textbf{{{SHORT[key]}}}" for _, key in cols) + r" \\"]
    for ds in datasets:
        lines.append(r"\midrule")
        dec = {c: _decorate([res.get((ds, c[1], c[0], m, mode), np.nan) for m, mode, _ in rows], digits)
               for c in cols}
        for i, (m, mode, name) in enumerate(rows):
            if i == len(PROB_COLS):
                lines.append(rf"\cmidrule(l){{2-{2 + len(cols)}}}")
            first = rf"\multirow{{{len(rows)}}}{{*}}{{\ds{{{DATASETS.get(ds, ds)}}}}}" if i == 0 else ""
            lines.append(" & ".join([first, name] + [dec[c][i] for c in cols]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=ABLATION_DATASETS)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--metric", default="F1")
    ap.add_argument("--out", type=Path, default=Path("results_incompleteness.tex"))
    args = ap.parse_args()
    res = load(args.out_dir, args.datasets, args.metric)
    name = {"F1": r"F$_1$-measure", "MCC": "MCC"}.get(args.metric, args.metric)
    args.out.write_text(table(res, args.datasets, name), encoding="utf-8")
    missing = [(ds, k, m) for ds in args.datasets for k, _, _ in PERTURBED
               for m, mode, _ in PROB_COLS + AXIOM_COLS
               if not any((ds, k, kd, m, mode) in res for kd, _ in KINDS)]
    for ds, k, m in missing:
        print(f"missing: {ds} / {k} / {m}")
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
