"""
University of Bari Aldo Moro
@authors: Ivan Diliso, Nicola Fanizzi

Generation of the artificial learning problems (target classes) -- v2.

The conference version of this script is kept verbatim in
`src/legacy/target_generator_v1.py`. The algorithm is implemented in
`MBM/targets.py` and explained in `doc/TARGET_GENERATION.md`.

For each dataset this script:
  1. loads the (cached) Boolean encoding of the KG (no reasoner for JDSet);
  2. takes the FULL set of features of the encoding (optionally restricted to
     some feature kinds). NO variable reduction is applied here: the reduction
     is part of the model pipeline and is applied later by train_evaluate.py,
     so it can be changed without regenerating the learning problems;
  3. generates SIMPLE (disjunctions of features) and HARD (disjunctions of
     conjunctions) targets satisfying the constraints C1-C4;
  4. writes data/targets/<dataset>/{targets.json, labels.npz, targets.ofn,
     targets_summary.csv} and prints a summary table (positives / negatives).

It does not train any model: it can be run, and its output inspected, before
the experiments (see also src/inspect_targets.py).

Usage:
    python3 src/target_generator.py --datasets all
    python3 src/target_generator.py --datasets arco_10 --n-simple 10 --n-hard 10 --seed 42
    python3 src/target_generator.py --datasets yago3_10 --kinds class some
    python3 src/target_generator.py --datasets lubm --target-preset legacy_like --data-props

Existing target folders are NOT overwritten unless --overwrite is given: the
learning problems of a paper must not change silently.
"""

import argparse
import json
import logging
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from MBM.datasets import TARGETS_DIR, jdset_names
from MBM.kg_data import FEATURE_KINDS, ExtractionOptions
from MBM.pipeline import prepare_kg, setup_logging
from MBM.targets import LEGACY_LIKE, TargetGenerationConfig, TargetGenerator, save_targets
from MBM.targets import summary_rows

TARGET_PRESETS = {"default": TargetGenerationConfig(), "legacy_like": LEGACY_LIKE}


def print_summary(dataset: str, doc: dict) -> None:
    from tabulate import tabulate

    rows = summary_rows(doc)
    table = [[r["name"], r["kind"], r["positives"], r["negatives"], f"{100 * r['prevalence']:.1f}%",
              r["n_disjuncts"], r["n_literals"], f"{r['jaccard_closest']:.2f}",
              (r["definition"][:90] + "…") if len(r["definition"]) > 90 else r["definition"]]
             for r in rows]
    print(f"\n=== {dataset}: {len(rows)} targets over {doc['n_individuals']} individuals ===")
    print(tabulate(table, headers=["Target", "Kind", "Pos", "Neg", "Prev", "#Disj", "#Lit",
                                   "J(closest)", "Definition"], tablefmt="github"))
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["all"])
    ap.add_argument("--target-preset", choices=sorted(TARGET_PRESETS), default="default")
    ap.add_argument("--config", type=Path,
                    help="JSON file overriding TargetGenerationConfig fields")
    ap.add_argument("--n-simple", type=int)
    ap.add_argument("--n-hard", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--hard-first", action="store_true",
                    help="generate the hard targets before the simple ones (they then get "
                         "first pick of the shared feature-reuse budget)")
    ap.add_argument("--kinds", nargs="+", choices=FEATURE_KINDS, default=None,
                    help="feature kinds usable in the definitions (default: all extracted)")
    ap.add_argument("--inverse-props", action="store_true", help="also extract ∃p⁻.⊤ features")
    ap.add_argument("--data-props", action="store_true", help="also extract ∃d.⊤ features")
    ap.add_argument("--out", type=Path, default=TARGETS_DIR)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()
    setup_logging(args.log_level)

    overrides = json.loads(args.config.read_text()) if args.config else {}
    cfg = TargetGenerationConfig.from_dict({**TARGET_PRESETS[args.target_preset].to_dict(), **overrides})
    for k in ("n_simple", "n_hard", "seed"):
        if getattr(args, k) is not None:
            cfg = replace(cfg, **{k: getattr(args, k)})
    if args.hard_first:
        cfg = replace(cfg, hard_first=True)

    extraction = ExtractionOptions(object_props=True, inverse_props=args.inverse_props,
                                   data_props=args.data_props)

    names = jdset_names() if args.datasets == ["all"] else args.datasets
    for name in names:
        out_dir = args.out / name
        if (out_dir / "targets.json").exists() and not args.overwrite:
            logging.warning("%s exists: skipping (use --overwrite to regenerate)", out_dir)
            continue

        spec, kg = prepare_kg(name, extraction)
        X_full = kg.X.tocsc()
        # FULL set of features: every non-empty feature of the requested kinds
        kinds = set(args.kinds or FEATURE_KINDS)
        kept = np.flatnonzero(
            np.array([f.kind in kinds for f in kg.features]) & (kg.supports() > 0))
        logging.info("[%s] generating targets over %d features x %d individuals",
                     name, len(kept), kg.n_individuals)

        gen = TargetGenerator(X_full[:, kept], [kg.features[j].name for j in kept], cfg)
        targets = gen.generate()
        for t in targets:  # indices of the kept columns -> indices of the encoding
            t.dnf = [[int(kept[j]) for j in c] for c in t.dnf]
            t.anchor = None if t.anchor is None else int(kept[t.anchor])

        save_targets(
            out_dir,
            dataset=name,
            targets=targets,
            vocabulary=kg.features,
            X=X_full,
            cfg=cfg,
            encoding_info={
                "extraction": asdict(extraction),
                "kinds_used": sorted(kinds),
                "n_features_encoding": int(kg.n_features),
                "n_features_candidates": int(len(kept)),
                "n_features_blocks": int(gen.D),
                "cache_signature": kg.provenance.get("signature"),
            },
            individuals_fingerprint=kg.individuals_fingerprint(),
            gen_log=gen.log,
        )
        with open(out_dir / "targets.json", encoding="utf-8") as fh:
            print_summary(name, json.load(fh))
        n_s = sum(t.kind == "simple" for t in targets)
        n_h = sum(t.kind == "hard" for t in targets)
        logging.info("[%s] %d simple / %d hard targets written to %s (%.1fs)",
                     name, n_s, n_h, out_dir, gen.log["seconds"])
        if n_s < cfg.n_simple or n_h < cfg.n_hard:
            logging.warning("[%s] fewer targets than requested: see generation_log in targets.json", name)


if __name__ == "__main__":
    main()
