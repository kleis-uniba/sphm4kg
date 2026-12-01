#!/usr/bin/env bash
# End-to-end smoke test of the journal pipeline on a small SYNTHETIC materialised
# KG (a few seconds per step). It never touches data/ or out/: everything is
# written under a temporary directory through SPHM_DATA_DIR / SPHM_OUT_DIR.
# Run it on the server before launching the real experiments:
#     bash tests/smoke_test.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
export SPHM_DATA_DIR="$TMP/data" SPHM_OUT_DIR="$TMP/out"
trap 'echo "artifacts left in $TMP"' EXIT

python3 "$REPO/tests/test_tbox_existentials.py"
python3 "$REPO/tests/test_incompleteness.py"
python3 "$REPO/tests/make_synthetic_kg.py" "$SPHM_DATA_DIR/jdset/SYNTH_UNI.owl" --n 3000
python3 "$REPO/src/preprocess.py" --datasets synth_uni
python3 "$REPO/src/target_generator.py" --datasets synth_uni --n-simple 3 --n-hard 3
python3 "$REPO/src/inspect_targets.py" synth_uni
python3 "$REPO/src/train_evaluate.py" --datasets synth_uni --max-targets 1 --n-jobs 2 --run-name smoke
python3 "$REPO/src/train_evaluate.py" --datasets synth_uni --max-targets 1 --missing-rate 0.3 --run-name smoke_miss
python3 "$REPO/src/train_evaluate.py" --datasets synth_uni --max-targets 1 --label-hiding 0.3 --missing-rate 0.3
# extra baselines (run only when listed), on the same folds as the default run
python3 "$REPO/src/train_evaluate.py" --datasets synth_uni --max-targets 1 --models LogReg_PU RIPPER --run-name smoke_extra
# post-hoc shortening of the axioms of an existing run (idempotent)
python3 "$REPO/src/shorten_axioms.py" "$SPHM_OUT_DIR/synth_uni/smoke" "$SPHM_OUT_DIR/synth_uni/smoke_miss"
python3 "$REPO/src/statistical_test.py" "$SPHM_OUT_DIR/synth_uni/smoke/folds.csv" --metrics F1 --mode prob axiom
cat "$SPHM_OUT_DIR/synth_uni/smoke/summary.md"
echo "SMOKE TEST OK"
