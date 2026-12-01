"""
University of Bari Aldo Moro
@authors: Ivan Diliso, Nicola Fanizzi

Training and evaluation of all models on all the targets of the selected
datasets -- JOURNAL VERSION. The conference script is kept verbatim in
`src/legacy/train_evaluate_v1.py`; the changes are listed in
doc/REFACTORING_NOTES.md and commented in MBM/experiment.py.

Prerequisites (once per dataset):
    python3 src/preprocess.py --datasets all         # parse + cache the KGs
    python3 src/target_generator.py --datasets all   # learning problems

Usage:
    python3 src/train_evaluate.py --datasets all --n-jobs 8
    python3 src/train_evaluate.py --datasets arco_10 era_95 --models MBNB HB_VB Tree
    python3 src/train_evaluate.py --datasets lubm --selection accuracy   # conference criterion
    python3 src/train_evaluate.py --datasets arco_20 --max-targets 2 --run-name smoke

Outputs, in out/<dataset>/<run-name>/:
    per_target/<target>.csv  checkpoint of each target (re-running resumes)
    folds.csv                one row per (target, model, mode, fold) with all metrics,
                             fit time, selected thresholds and extracted axiom
    summary.csv / summary.md mean ± std over targets (as in the paper tables)
    results_legacy.pkl       same structure as the conference out/*.bin files
    run_config.json          every setting + library versions
"""

import argparse
import json
import logging
import pickle
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from MBM.datasets import OUT_DIR, TARGETS_DIR, jdset_names
from MBM.experiment import THETA_GRID, THETA_MU_GRID, evaluate_target
from MBM.features import PRESETS, dense_matrix
from MBM.incompleteness import hide_memberships
from MBM.kg_data import implication_closure
from MBM.kg_data import ExtractionOptions
from MBM.metrics import LEGACY_METRICS, METRICS
from MBM.model_zoo import (ALL_MODELS, AXIOM_MODELS, BASELINE_C, EXTRA_MODELS, HB_PRESETS, VB_BETA_PRIOR,
                           VB_N_INIT, build_models)
from MBM.pipeline import prepare, selection_config, setup_logging
from MBM.targets import load_targets

log = logging.getLogger("train_evaluate")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["all"])
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS + EXTRA_MODELS,
                    help=f"default: {' '.join(ALL_MODELS)}; extra (only if listed): {' '.join(EXTRA_MODELS)}")
    ap.add_argument("--hb-preset", default="effective", choices=sorted(HB_PRESETS),
                    help="hyper-parameters of the hierarchical models (see MBM/model_zoo.py)")
    ap.add_argument("--vb-restarts", type=int, default=None,
                    help=f"restarts of the VB mixtures of HB_VB / HLogReg (default {VB_N_INIT})")
    ap.add_argument("--vb-prior", type=float, default=None,
                    help=f"Beta(c, d) prior, c = d, of the VB mixtures (default {VB_BETA_PRIOR})")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--selection", default="f1", choices=["f1", "accuracy", "bacc", "mcc"],
                    help="criterion to select (θ_μ, θ_p) on the training folds "
                         "(the conference code used 'accuracy')")
    ap.add_argument("--tune-baselines", action="store_true",
                    help="inner CV for C of LogReg/HLogReg (not in the conference setting)")
    ap.add_argument("--feature-preset", default="jdset", choices=sorted(PRESETS),
                    help="variable reduction applied to the full encoding before training "
                         "(MBM/features.py); the targets do not depend on it")
    ap.add_argument("--max-features", type=int, default=None,
                    help="override max_features of the preset")
    ap.add_argument("--exclude-target-features", action="store_true",
                    help="drop from X the features used in each target definition "
                         "(harder setting: the definition is not directly in the vocabulary)")
    ap.add_argument("--missing-rate", type=float, default=0.0,
                    help="incompleteness experiment: hide this share of the input memberships "
                         "(train and test folds; labels unchanged), see MBM/incompleteness.py")
    ap.add_argument("--label-hiding", type=float, default=0.0,
                    help="positive-unlabelled experiment: hide this share of the positive TRAINING "
                         "labels (test labels complete), see MBM/incompleteness.py")
    ap.add_argument("--no-reclosure", action="store_true",
                    help="with --missing-rate: do not restore the memberships entailed by the "
                         "remaining ones through the TBox (purely random removal)")
    ap.add_argument("--kinds", nargs="+", default=["simple", "hard"])
    ap.add_argument("--max-targets", type=int, help="only the first N targets per kind (smoke tests)")
    ap.add_argument("--n-jobs", type=int, default=1, help="targets evaluated in parallel")
    ap.add_argument("--torch-threads", type=int, default=1, help="torch threads per job (HB_GD)")
    ap.add_argument("--run-name", default=None,
                    help="default: <hb-preset>_<selection>_vb<restarts>_beta<prior>[_flags]")
    ap.add_argument("--targets-dir", type=Path, default=TARGETS_DIR)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--no-resume", action="store_true", help="recompute targets already checkpointed")
    ap.add_argument("--log-level", default="INFO")
    return ap.parse_args()


def run_dataset(name: str, args) -> None:
    tdir = args.targets_dir / name
    if not (tdir / "targets.json").exists():
        log.error("[%s] no targets in %s: run target_generator.py first", name, tdir)
        return
    targets = load_targets(tdir)

    # The ENCODING is rebuilt with exactly the extraction options stored with the
    # targets (same individuals, checked by fingerprint). The VARIABLE REDUCTION
    # is a step of the model pipeline chosen here (--feature-preset): the targets
    # are defined over the full set of features and do not depend on it.
    extraction = ExtractionOptions(**targets.meta["encoding"]["extraction"])
    overrides = {"max_features": args.max_features} if args.max_features else {}
    data = prepare(name, extraction, selection_config(args.feature_preset, overrides))
    if data.kg.individuals_fingerprint() != targets.meta["individuals_fingerprint"]:
        raise RuntimeError(f"[{name}] individuals differ from those used to generate the targets")
    # every feature used by a target must exist in the encoding (same kind/IRI)
    full_pos = {(f.kind, f.iri): j for j, f in enumerate(data.kg.features)}
    for fu in targets.features_used:
        if full_pos.get((fu["kind"], fu["iri"])) != fu["index"]:
            raise RuntimeError(f"[{name}] target feature {fu['name']} not found in the encoding")
    vocab = data.vocabulary
    sel_pos = {int(j): c for c, j in enumerate(data.selection.indices)}  # encoding col -> X col

    X = dense_matrix(data.kg, data.selection)
    names = [f.name for f in vocab]
    missing_stats = None
    # TBox implications between the model features (transitive, also through
    # features not selected): used to re-close the data after hiding facts and
    # to shorten the extracted axioms (MBM/axioms.py)
    S_sel = implication_closure(data.kg, data.selection.indices)
    if args.missing_rate > 0:
        S = None if args.no_reclosure else S_sel
        X, missing_stats = hide_memberships(X, args.missing_rate, seed=args.seed, implications=S)
        log.info("[%s] incompleteness: %s", name, missing_stats)
    log.info("[%s] X = %s after variable reduction (%s), %d targets", name, X.shape,
             args.feature_preset, len(targets.names))

    models = build_models(args.models, args.hb_preset, args.seed, n_rows=X.shape[0],
                          tune_baselines=args.tune_baselines, vb_restarts=args.vb_restarts,
                          vb_prior=args.vb_prior)

    vb_n = args.vb_restarts if args.vb_restarts is not None else VB_N_INIT
    vb_b = args.vb_prior if args.vb_prior is not None else VB_BETA_PRIOR
    run_name = args.run_name or "_".join(
        [args.hb_preset, args.selection, f"vb{vb_n}", f"beta{vb_b:g}"]
        + (["tuned"] if args.tune_baselines else [])
        + (["excl"] if args.exclude_target_features else [])
        + ([f"miss{args.missing_rate:g}" + ("_noclose" if args.no_reclosure else "")]
           if args.missing_rate > 0 else [])
        + ([f"lab{args.label_hiding:g}"] if args.label_hiding > 0 else []))
    run_dir = args.out / name / run_name
    ckpt = run_dir / "per_target"
    ckpt.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ jobs
    jobs, per_kind = [], {}
    for k, (tname, kind) in enumerate(zip(targets.names, targets.kinds)):
        if kind not in args.kinds:
            continue
        per_kind[kind] = per_kind.get(kind, 0) + 1
        if args.max_targets and per_kind[kind] > args.max_targets:
            continue
        if (ckpt / f"{tname}.csv").exists() and not args.no_resume:
            log.info("[%s] %s already done (checkpoint): skipped", name, tname)
            continue
        # literals of the definition that survived the variable reduction: if
        # some are missing, the exact definition is not expressible by the models
        lits = sorted({i for c in targets.definitions[k]["dnf_idx"] for i in c})
        in_input = [sel_pos[i] for i in lits if i in sel_pos]
        log.info("[%s] %s: %d/%d target literals in the model input", name, tname,
                 len(in_input), len(lits))
        Xt, nt, St = X, names, S_sel
        if args.exclude_target_features:
            keep = np.setdiff1d(np.arange(X.shape[1]), in_input)
            Xt, nt = X[:, keep], [names[i] for i in keep]
            St = S_sel[keep][:, keep].tocsr()
        jobs.append(dict(target_name=tname, target_kind=kind, y=targets.Y[:, k], X=Xt,
                         feature_names=nt, models=models, n_splits=args.folds, seed=args.seed,
                         selection_criterion=args.selection, torch_threads=args.torch_threads,
                         log_level=args.log_level, log_file=str(args.log_file),
                         label_hiding=args.label_hiding, implications=St,
                         extra={"dataset": name,
                                "missing_rate": args.missing_rate,
                                "definition": targets.definitions[k]["dl"],
                                "target_literals": len(lits),
                                "target_disjuncts": len(targets.definitions[k]["dnf_idx"]),
                                "target_literals_in_input": len(in_input)}))

    t0 = time.time()
    done = [0]
    log.info("[%s] training %d targets x %d models x %d folds (%d jobs in parallel); "
             "progress is logged per model and fold", name, len(jobs), len(models),
             args.folds, args.n_jobs)

    def _save(rows):
        df = pd.DataFrame(rows)
        df.to_csv(ckpt / f"{rows[0]['target']}.csv", index=False)
        done[0] += 1
        el = time.time() - t0
        eta = el / done[0] * (len(jobs) - done[0])
        log.info("[%s] %s saved -- %d/%d targets done, %.0f min elapsed, ~%.0f min left",
                 name, rows[0]["target"], done[0], len(jobs), el / 60, eta / 60)

    if args.n_jobs == 1:
        for j in jobs:
            _save(evaluate_target(**j))
    else:
        from joblib import Parallel, delayed

        par = Parallel(n_jobs=args.n_jobs, return_as="generator_unordered")
        for rows in par(delayed(evaluate_target)(**j) for j in jobs):
            _save(rows)

    # ------------------------------------------------------------ aggregate
    wanted = [t for t, kd in zip(targets.names, targets.kinds) if kd in args.kinds]
    files = [ckpt / f"{t}.csv" for t in wanted if (ckpt / f"{t}.csv").exists()]
    if not files:
        return
    folds = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    folds = folds[folds["model"].isin(args.models)]
    folds.to_csv(run_dir / "folds.csv", index=False)
    summary = summarise(folds)
    summary.to_csv(run_dir / "summary.csv", index=False)
    (run_dir / "summary.md").write_text(summary_markdown(summary, name), encoding="utf-8")
    with open(run_dir / "results_legacy.pkl", "wb") as fh:
        pickle.dump(legacy_results(folds, args.models), fh)
    write_run_config(run_dir, name, args, data, targets, models, missing_stats)
    log.info("[%s] results in %s", name, run_dir)


def summarise(folds: pd.DataFrame) -> pd.DataFrame:
    """Mean over folds per target, then mean ± std over targets (paper tables)."""
    per_target = folds.groupby(["kind", "model", "mode", "target"])[METRICS].mean().reset_index()
    agg = per_target.groupby(["kind", "model", "mode"])[METRICS].agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg["n_targets"] = per_target.groupby(["kind", "model", "mode"]).size()
    return agg.reset_index()


def summary_markdown(summary: pd.DataFrame, dataset: str) -> str:
    from tabulate import tabulate

    out = [f"# {dataset}\n"]
    show = ["P", "R", "F1", "BACC", "MCC", "AUC", "AP", "F1_w"]
    for kind, df in summary.groupby("kind"):
        rows = [[r["model"], r["mode"], int(r["n_targets"])]
                + [f"{r[m + '_mean']:.3f} ± {0 if np.isnan(r[m + '_std']) else r[m + '_std']:.3f}"
                   for m in show] for _, r in df.iterrows()]
        out.append(f"## {kind} targets\n")
        out.append(tabulate(rows, headers=["Model", "Type", "#T"] + show, tablefmt="github"))
        out.append("")
    return "\n".join(out)


def legacy_results(folds: pd.DataFrame, model_order) -> dict:
    """Same structure as the conference out/<onto>.bin: {"simple"|"hard":
    (averages, rule_averages)} with arrays (n_models, 4, n_targets), metrics
    in the order P_w, R_w, F1_w, AUC. For models without axioms the "rule"
    entry repeats the hard predictions, with AUC on labels, as the old code did."""
    res = {}
    models = [m for m in model_order if m in set(folds["model"])]
    for kind in ("simple", "hard"):
        f = folds[folds["kind"] == kind]
        tnames = sorted(f["target"].unique())
        avg = np.full((len(models), 4, len(tnames)), np.nan)
        rule = np.full_like(avg, np.nan)
        for i, m in enumerate(models):
            for t, tn in enumerate(tnames):
                prob = f[(f.model == m) & (f.target == tn) & (f["mode"] == "prob")]
                avg[i, :, t] = prob[LEGACY_METRICS].mean().values
                if m in AXIOM_MODELS:
                    ax = f[(f.model == m) & (f.target == tn) & (f["mode"] == "axiom")]
                    rule[i, :, t] = ax[LEGACY_METRICS].mean().values
                else:
                    rule[i, :, t] = prob[["P_w", "R_w", "F1_w", "AUC_labels"]].mean().values
        res[kind] = (avg, rule)
    res["models"] = models
    return res


def write_run_config(run_dir, name, args, data, targets, models, missing_stats=None):
    import scipy
    import sklearn

    try:
        import torch

        tv = torch.__version__
    except ImportError:
        tv = None
    try:
        import subprocess

        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                cwd=Path(__file__).parent).stdout.strip() or None
    except Exception:
        commit = None
    cfg = {
        "dataset": name,
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "hb_hyperparameters": HB_PRESETS[args.hb_preset],
        "vb_restarts": args.vb_restarts if args.vb_restarts is not None else VB_N_INIT,
        "vb_beta_prior": args.vb_prior if args.vb_prior is not None else VB_BETA_PRIOR,
        "baseline_C": BASELINE_C,
        "theta_p_grid": THETA_GRID,
        "theta_mu_grid": THETA_MU_GRID,
        "incompleteness": missing_stats,
        "label_hiding": args.label_hiding,
        "models": {k: repr(v) for k, v in models.items()},
        "n_individuals": int(data.kg.n_individuals),
        "n_features": int(len(data.selection.indices)),
        "feature_selection_preset": args.feature_preset,
        "feature_selection_config": data.selection.config,
        "feature_selection_report": data.selection.report,
        "targets_created": targets.meta["created"],
        "targets_config": targets.meta["config"],
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                     "pandas": pd.__version__, "torch": tv},
        "git_commit": commit,
        "host": platform.node(),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (run_dir / "run_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.log_file = args.out / f"train_evaluate_{time.strftime('%Y%m%d_%H%M%S')}.log"
    setup_logging(args.log_level, logfile=args.log_file)
    log.info("Command: %s", " ".join(sys.argv))
    names = jdset_names() if args.datasets == ["all"] else args.datasets
    for name in names:
        run_dataset(name, args)


if __name__ == "__main__":
    main()
