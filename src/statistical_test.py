"""
University of Bari Aldo Moro
@authors: Ivan Diliso, Nicola Fanizzi

Friedman test + Nemenyi post-hoc on the per-target results -- JOURNAL VERSION.

[journal refactoring] Changes w.r.t. the conference script:
* BUG FIX: the old script labelled the models ["MB", "H_VB", "H_EM", "H_GD",
  "T", "L", "HL"], but the pickles were written in the order MBNB, HB_VB,
  HB_EM, HB_GD, Tree, HLogReg, LogReg: the "L" and "HL" rows/columns of the
  files in doc/statistical_evaluation/ are SWAPPED (L is HLogReg, HL is LogReg).
  Names are now read from the results, never hard-coded.
* the input path is an argument (it was hard-coded to out/yago_parsed.bin);
* it works on the new folds.csv (any metric, prob and/or axiom predictions),
  and still accepts the legacy .bin/.pkl files;
* average ranks are printed as well (needed for critical-difference diagrams).

The blocks of the test are the targets (fold-averaged), as in the conference
paper (simple and hard targets are pooled unless --kinds is given).

Usage:
    python3 src/statistical_test.py out/arco_10/effective_f1_vb5_beta1/folds.csv
    python3 src/statistical_test.py out/*/effective_f1_vb5_beta1/folds.csv --metrics F1 AP --mode prob axiom
    python3 src/statistical_test.py out/lubm.bin             # legacy pickle
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import scikit_posthocs as sp
from scipy.stats import friedmanchisquare, rankdata

LEGACY_NAMES = ["MBNB", "HB_VB", "HB_EM", "HB_GD", "Tree", "HLogReg", "LogReg"]  # true order
LEGACY_METRICS = ["P_w", "R_w", "F1_w", "AUC"]


def blocks_from_csv(paths, metric, modes, kinds):
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df = df[df["kind"].isin(kinds) & df["mode"].isin(modes)]
    if "dataset" not in df:
        df["dataset"] = "?"
    df["method"] = df["model"] + np.where(df["mode"] == "axiom", "/axiom", "")
    table = (df.groupby(["dataset", "target", "method"])[metric].mean()
               .unstack("method").dropna(axis=0, how="any"))
    return table


def blocks_from_legacy(path, metric, kinds):
    with open(path, "rb") as fh:
        raw = pickle.load(fh)
    names = raw.get("models", LEGACY_NAMES)
    i = LEGACY_METRICS.index(metric)
    data = np.hstack([raw[k][0][:, i, :] for k in kinds]).T
    return pd.DataFrame(data, columns=names)


def run(table: pd.DataFrame, title: str, alpha: float):
    print("=" * 80)
    print(f"# {title}  ({table.shape[0]} targets x {table.shape[1]} methods)")
    if table.shape[0] < 2 or table.shape[1] < 3:
        print("Not enough blocks/methods for a Friedman test.\n")
        return
    stat, p = friedmanchisquare(*[table[c].values for c in table.columns])
    print(f"Friedman test statistic = {stat:.4f}, p-value = {p:.4g}")
    ranks = pd.Series(np.mean([rankdata(-r) for r in table.values], axis=0), index=table.columns)
    print("Average ranks (1 = best):")
    print(ranks.sort_values().round(3).to_string())
    if p < alpha:
        print("Significant differences detected by Friedman test.")
        nem = sp.posthoc_nemenyi_friedman(table.values)
        nem.index = nem.columns = table.columns
        print("\nNemenyi post-hoc test p-values:")
        print(nem.round(6).to_string())
    else:
        print("No significant differences detected by Friedman test.")
    print("")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+", type=Path, help="folds.csv file(s) or a legacy .bin/.pkl")
    ap.add_argument("--metrics", nargs="+", default=["F1", "BACC", "MCC", "AUC", "AP"])
    ap.add_argument("--mode", nargs="+", default=["prob"], choices=["prob", "axiom"])
    ap.add_argument("--kinds", nargs="+", default=["simple", "hard"])
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()

    legacy = len(args.results) == 1 and args.results[0].suffix in {".bin", ".pkl"}
    metrics = LEGACY_METRICS if legacy and args.metrics == ap.get_default("metrics") else args.metrics
    for m in metrics:
        table = (blocks_from_legacy(args.results[0], m, args.kinds) if legacy
                 else blocks_from_csv(args.results, m, args.mode, args.kinds))
        run(table, f"Statistical Test on {m.upper()} ({'+'.join(args.mode)})", args.alpha)


if __name__ == "__main__":
    main()
