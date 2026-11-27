# Learning Interpretable Probabilistic Models and Schema Axioms for Knowledge Graphs

[![DOI](https://zenodo.org/badge/1005798178.svg)](https://doi.org/10.5281/zenodo.15708405)
![GitHub License](https://img.shields.io/github/license/ivandiliso/sphm4kg)
![Python Version](https://img.shields.io/badge/python-3.12.8%2B-blue)

## Journal version (TGDK) — new experimental setup on JDSet

The journal extension evaluates the models on the 11 **JDSet** (KG-SaF) datasets
in `data/jdset/` (ArCo, DBpedia, ERA, WHOW, YAGO3, YAGO4; fully materialised
with a standard OWL reasoner). The pipeline was refactored to scale to these KGs
and the generation of the learning problems was redesigned:

* [`doc/REFACTORING_NOTES.md`](doc/REFACTORING_NOTES.md) — problems found in the
  conference code (some affect published results), every change, decisions left open;
* [`doc/TARGET_GENERATION.md`](doc/TARGET_GENERATION.md) — the new target generator.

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

---

# Conference version (legacy documentation)

The sections below describe the conference version. Its scripts are preserved
in `src/legacy/`; note the issues documented in `doc/REFACTORING_NOTES.md`
(in particular §3.1: hyper-parameters and statistical-test labels).

## Folder Structure

```
📁 data             -> Ontologies (.owl) and their targets (.nt)
    📁 onto     
    📁 onto_target
    📁 raw                      -> Ontologies raw files, metadata, intermediate caches, preprocessing pipelines                  
📁 out                          -> Pickled output of models metrics on each target    
📁 docs                         -> Documentation and additional experiment results
    📁 experimental_results     -> Additional experimental resuls on larger datasets
    📁 statistical_evaluation   -> Friedman and Nemenyi post-hoc test on all dataset, problems and models
📁 src                          -> Source code
    📁 MBM                      -> Code regarding models, rule extraction and wrappers
```

## Source Code Structure

```
📁 src/HBM/models
    📄 HB.py                -> Hierarchical Model with Variational Bayes, EM and Gradient Descent, unified abstraction.
    📄 MBNB.py              -> Multivariate Bernouelli Naive Bayes Model
    📄 rule_helpers.py      -> Model wrappers for axiom extraction

📁 src/HBM
    📄 ontology.py          -> Ontology loading utility. Feature matrix contruction. Mapping from symbolic to vectorized formats

📁 src/
    📄 target_generator.py  -> Artificial disjuctinve problem generator
    📄 train_evaluate.py    -> Train and evaluation script (all models and all targets of a selected dataset)
    📄 axiom_compare.py     -> Utility to compare target and extracted axioms
    📄 utils.py             -> Logging and printing utils
    📄 statistical_test.py  -> Execute Friedman-Nemenyi test on cached results files
    📄 utils.py             -> Logging and printing utils
```

## Project Details

### Requirements

The project has been developed using Python 3.12.8, a pip freeze of the packages used are available in the `requirements.txt` file.

### How to run experiments?

The `target_evaluate.py` Python code can be run with arguments, specifyng the dataset to be used, in order to ensure correct execution, execute the file in the src directory:

> ⚠ The dataset loading utility uses Owlready2 to automatically load the .owl files and run the Pellet reasoneer. The Owlready2 implementation requires specyfing the system JAVA_EXE path. This is handled automatically for Mac and Linux users, the system used during the experimentations (if using the standard location for the JAVA executibles) for Windows user, we suggest to check if some modification of `src/MBN/ontology.py _set_java()` is necessary

```bash
cd /path_to_project/sphm4kg/src
python3 train_evaluate.py --onto ("lubm", "financial", "ntnames", "krkrzeroone") # Choose one
```

### Target Concept Ontologies

The `onto_name.nt` in `data/onto_target` refer to the artificially created disjucntive targets created for each ontology in oder to assess the probabilistic model prediction capabilities. These files contain two types of targets:

- Simple_Class_X: Target defined as the disjuction of simple concepts
- Hard_Class_X: Target defined as the disjuction of conjunctions of simple concepts

To load them without using the provided utility, this code can be used (lubm in this example):

```python
from owlready2 import *

target_onto = get_ontology("./data/onto_target/lubm-t.nt").load()

simple_targets = set(target_onto.search(iri='*#Simple_Class*'))
hard_targets = set(target_onto.search(iri='*#Hard_Class*'))
```

### Feature Names

When working with the provided utility, you can see classes defined as:

- `namespace.ClassNaname`: These refer to a class defined in the ontology
- `namespace.Some_relationName_range`: These refer to existential restrictions on the relation range, formally defined as: 

$$ 
SomerealationNamerange \equiv \exists relationName.Range(relationName)
$$


### Hyperparameters Settings

| Model | Parameters and Ranges |
| - | - | 
| $\texttt{MBNB}$ | `{}`|
| $\texttt{HB}_{\texttt{VB}}$ | `{n_components = 5, n_init = 10, n_iter = 200}`| 
| $\texttt{HB}_{\texttt{EM}}$ | `{n_components = 5, max_iter = 200, tol=1e-3}` | 
| $\texttt{HB}_{\texttt{GD}}$ | `{n_components = 5, max_iter = 200, tol=1e-3, learning_rate=1e-4}`|
| $\texttt{Tree}$ |  `{max_depth=3, min_samples_leaf=10, criterion="log_loss"}` | 
| $\texttt{LogReg}$ | `{C=0.01, penalty='l1', solver='saga', max_iter=200}` |  
| $\texttt{HLogReg}$ | `{n_components = 5, n_init = 10, n_iter = 200, C=0.01, penalty='l1', solver='saga', max_iter=200}` |  
| $\texttt{AxiomWrapper}$ | `{theta_u : (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), theta_p : (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)}`|  


## Larger Ontologies Preprocessing

Larger ontologies required ad-hoc preprocessing to onder to generate a unique owl file adhering to Owlready2 internal structure and limitation (for example, DBpedia containes individuals that are also classes, this breaks the Owlready2 interal class inheritance scheme). For these reasons in the `data/raw` folder both raw ontolgies file and preprocessing pipelines are provided:

- **DBpedia50K**: Refined version of the triples only version of this benchmark dataset, the preprocessing file creates a unique OWL file with entities, classes, object proprieties, domain and range axioms, class membership axioms and subclass axioms.
- **YAGO4-20**: Please download the `yago-wd-facts.nt` and put it in the `data/raw/yago4-20` to properly execute all preprocessing steps. Execute `individuals_uri.py` first and then the preprocessing pipelines to generate the yago OWL file.

All the already preprocessed dataset and artificial problems are already available in the project repository.