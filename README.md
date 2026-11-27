# Learning Interpretable Probabilistic Models and Schema Axioms for Knowledge Graphs

[![DOI](https://zenodo.org/badge/1005798178.svg)](https://doi.org/10.5281/zenodo.15708405)
![GitHub License](https://img.shields.io/github/license/ivandiliso/sphm4kg)
![Python Version](https://img.shields.io/badge/python-3.12.8%2B-blue)


```bash
pip install -r requirements.txt
bash tests/smoke_test.sh                                   # end-to-end test on a synthetic KG
python3 src/preprocess.py        --datasets all            # parse + cache each KG once (no reasoner)
python3 src/target_generator.py  --datasets all            # -> data/targets/<dataset>/ (prints the targets)
python3 src/inspect_targets.py                             # re-print targets, positives/negatives
python3 src/train_evaluate.py    --datasets all --n-jobs 8 # -> out/<dataset>/<run>/
python3 src/statistical_test.py  out/*/effective_f1_vb5_beta1/folds.csv --mode prob axiom
# incompleteness experiments: hide a share of the input memberships (labels unchanged)
for r in 0.1 0.2 0.3 0.5; do python3 src/train_evaluate.py --datasets all --missing-rate $r; done
```

```
📁 src/MBM
    📄 datasets.py      -> dataset registry (JDSet auto-discovery + legacy ontologies), paths
    📄 kg_data.py       -> scalable OWL -> sparse Boolean encoding (SQL on the Owlready2 quadstore), cache
    📄 features.py      -> unsupervised feature selection (presets: jdset, legacy)
    📄 targets.py       -> v2 target generator (irredundant, non-trivial DNF targets)
    📄 dnf.py           -> vectorised evaluation of DNF targets / extracted axioms
    📄 metrics.py       -> legacy (weighted) + positive-class metrics, BACC, MCC, AP
    📄 model_zoo.py     -> models and hyper-parameter presets
    📄 experiment.py    -> cross-validation of all models on one target
    📄 pipeline.py      -> shared glue (dataset name -> model input)
📁 src
    📄 preprocess.py, target_generator.py, train_evaluate.py, statistical_test.py
📁 src/legacy           -> verbatim conference scripts + audit of the v1 targets
📁 tests                -> synthetic KG generator + smoke test
📁 data/targets         -> NEW learning problems (targets.json, labels.npz, targets.ofn, targets_summary.csv)
📁 data/cache           -> cached encodings (gitignored, rebuilt by preprocess.py)
```

