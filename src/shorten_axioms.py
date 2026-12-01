"""
University of Bari Aldo Moro
@authors: Ivan Diliso, Nicola Fanizzi

Post-hoc TBox-based shortening of the axioms of runs ALREADY DONE (NEW).

New runs of train_evaluate.py add the columns below by themselves; this script
adds them to the folds.csv of existing runs, without re-training anything:

    axiom_short               shortened axiom (MBM/axioms.py)
    axiom_short_n_disjuncts   its number of disjuncts
    axiom_short_n_literals    its number of literals
    axiom_short_same_ext      True iff it has the same extension as `axiom` on
                              the COMPLETE encoding of the dataset (all
                              individuals); expected True everywhere

The shortening only removes literals / disjuncts that are redundant w.r.t. the
TBox, so the metrics of the `axiom` rows hold unchanged for `axiom_short`.

The original file is kept once as folds_before_shortening.csv; re-running the
script is safe (it always starts from that copy).

Usage
    python3 src/shorten_axioms.py out/arco_20/full_evaluation out/arco_20/lab05 ...
    python3 src/shorten_axioms.py out/*/full_evaluation         # every dataset
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from MBM.axioms import dnf_extension_csr, shorten_row  # noqa: E402
from MBM.datasets import TARGETS_DIR  # noqa: E402
from MBM.kg_data import ExtractionOptions, implication_closure  # noqa: E402
from MBM.pipeline import prepare_kg, setup_logging  # noqa: E402
from MBM.targets import load_targets  # noqa: E402

log = logging.getLogger("shorten_axioms")
_KG_CACHE: dict = {}


def _kg(dataset: str, targets_dir: Path):
    if dataset not in _KG_CACHE:
        targets = load_targets(targets_dir / dataset)
        extraction = ExtractionOptions(**targets.meta["encoding"]["extraction"])
        _, kg = prepare_kg(dataset, extraction)
        _KG_CACHE[dataset] = kg
    return _KG_CACHE[dataset]


def shorten_run(run_dir: Path, targets_dir: Path) -> pd.DataFrame | None:
    src = run_dir / "folds_before_shortening.csv"
    cur = run_dir / "folds.csv"
    if not cur.exists():
        log.warning("%s: no folds.csv, skipped", run_dir)
        return None
    if not src.exists():
        shutil.copy2(cur, src)
    f = pd.read_csv(src)
    ax = (f["mode"] == "axiom") if "mode" in f else pd.Series(False, index=f.index)
    if not ax.any():
        log.info("%s: no axiom rows (e.g. a RIPPER / LogReg_PU run), nothing to do", run_dir)
        return None
    dataset = str(f["dataset"].iloc[0])
    kg = _kg(dataset, targets_dir)
    names = [ft.name for ft in kg.features]
    name_to_idx = {n: j for j, n in enumerate(names)}

    # closure restricted to the features that occur in the axioms (chains
    # through other features are followed by implication_closure)
    used = set()
    for s in f.loc[ax, "axiom"].dropna():
        for d in str(s).split(" ⊔ "):
            used.update(x.strip() for x in d.strip().strip("()").split(" ⊓ ")
                        if x.strip() not in ("⊤", "⊥"))
    unknown = used - name_to_idx.keys()
    if unknown:
        raise KeyError(f"{run_dir}: features not in the encoding: {sorted(unknown)[:5]}")
    idx = np.array(sorted(name_to_idx[n] for n in used), dtype=np.int64)
    S = implication_closure(kg, idx)
    local = {names[j]: k for k, j in enumerate(idx)}
    local_names = [names[j] for j in idx]
    Xl = kg.X[:, idx].tocsr()

    out = {c: [] for c in ("axiom_short", "axiom_short_n_disjuncts",
                           "axiom_short_n_literals", "axiom_short_same_ext")}
    for s in f.loc[ax, "axiom"]:
        txt, dnf, short = shorten_row(s if isinstance(s, str) else "⊥", local, local_names, S)
        out["axiom_short"].append(txt)
        out["axiom_short_n_disjuncts"].append(len(short))
        out["axiom_short_n_literals"].append(int(sum(len(c) for c in short)))
        out["axiom_short_same_ext"].append(bool(np.array_equal(
            dnf_extension_csr(Xl, dnf), dnf_extension_csr(Xl, short))))
    for c, v in out.items():
        f[c] = pd.Series(v, index=f.index[ax]).reindex(f.index)
    f.to_csv(cur, index=False)

    g = f[ax]
    summ = (g.groupby(["model", "kind"])
             .agg(disj=("axiom_n_disjuncts", "mean"), disj_short=("axiom_short_n_disjuncts", "mean"),
                  lits=("axiom_n_literals", "mean"), lits_short=("axiom_short_n_literals", "mean"),
                  same_ext=("axiom_short_same_ext", "mean"))
             .round(2).reset_index())
    summ.insert(0, "run", f"{dataset}/{run_dir.name}")
    n_bad = int((~g["axiom_short_same_ext"].astype(bool)).sum())
    if n_bad:
        log.warning("%s: %d axioms whose shortened form has a different extension "
                    "(data not closed under the TBox?)", run_dir, n_bad)
    log.info("%s: %d axioms shortened, folds.csv updated", run_dir, int(ax.sum()))
    return summ


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="run directories out/<dataset>/<run>")
    ap.add_argument("--targets-dir", type=Path, default=TARGETS_DIR)
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()
    setup_logging(args.log_level)
    rows = [s for r in args.runs if (s := shorten_run(r, args.targets_dir)) is not None]
    if rows:
        print(pd.concat(rows, ignore_index=True).to_string(index=False))


if __name__ == "__main__":
    main()
