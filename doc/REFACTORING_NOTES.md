# Refactoring notes: journal version (TGDK)

This document lists **what was found** in the conference code base, **what was
changed** and **what is left for the authors to decide**. Every modification
is also commented in the code, marked `[journal refactoring]`. The redesign of
the target generation is described separately in
[`TARGET_GENERATION.md`](TARGET_GENERATION.md).

No real experiment was run. The code was validated with equivalence tests
against the old implementation and on synthetic KGs (see §5).

---

## 1. Workflow on the server

```bash
pip install -r requirements.txt
bash tests/smoke_test.sh                                  # ~1 min, synthetic KG, writes to a temp dir

python3 src/preprocess.py --datasets all                  # parse + cache each JDSet KG (once)
python3 src/target_generator.py --datasets all            # learning problems -> data/targets/<ds>/
python3 src/inspect_targets.py                            # look at them (positives/negatives) before training
python3 src/train_evaluate.py  --datasets all --n-jobs 8  # results -> out/<ds>/<run>/
python3 src/statistical_test.py out/*/effective_f1_vb5_beta1/folds.csv --mode prob axiom
```

* Datasets are discovered from `data/jdset/*.owl`. The name is the lower-case
  file stem: `arco_5, arco_10, arco_20, dbpedia_50k, dbpedia_100k, era_90,
  era_95, whow_5, yago3_10, yago3_39k, yago4_20`. List them with
  `python3 src/preprocess.py --list`.
* Scripts can be launched from any directory: paths are resolved from the
  repository root. `SPHM_DATA_DIR` and `SPHM_OUT_DIR` relocate data and
  results.
* `train_evaluate.py` checkpoints every target in
  `out/<ds>/<run>/per_target/`. If a run is interrupted, relaunch the same
  command and it resumes.
* Indicative cost, from a synthetic KG with 120k individuals and 41 features
  on 2 cores: parsing + encoding an 83 MB OWL file took 7.6 s with 253 MB RAM;
  one target × 7 models × 5 folds took ~140 s, dominated by HB_VB (10
  restarts × 2 mixtures) and HLogReg.

---

## 2. Code structure

| File | Status | Role |
|------|--------|------|
| `src/MBM/datasets.py` | **new** | dataset registry (JDSet auto-discovery + legacy datasets), repository paths |
| `src/MBM/kg_data.py` | **new** | scalable OWL → sparse Boolean encoding (SQL on the Owlready2 quadstore, no reasoner for materialised KGs), cache |
| `src/MBM/features.py` | **new** | documented unsupervised feature selection on sparse matrices, `legacy` and `jdset` presets |
| `src/MBM/targets.py` | **new** | v2 target generator + serialisation (json / npz / ofn) |
| `src/MBM/dnf.py` | **new** | vectorised extension of DNF expressions (targets and extracted axioms) |
| `src/MBM/metrics.py` | **new** | metrics (legacy weighted + positive-class + BACC, MCC, AP) |
| `src/MBM/model_zoo.py` | **new** | models and hyper-parameter presets |
| `src/MBM/experiment.py` | **new** | CV loop for one target (parallelisable) |
| `src/MBM/pipeline.py` | **new** | dataset name → encoding + selection (shared by all scripts) |
| `src/preprocess.py` | **new** | one-off parsing/caching of the KGs |
| `src/inspect_targets.py` | **new** | prints the generated targets (positives/negatives, definitions) |
| `src/target_generator.py` | **rewritten** | CLI of the v2 generator |
| `src/train_evaluate.py` | **rewritten** | CLI of the experiments |
| `src/statistical_test.py` | **rewritten** | Friedman + Nemenyi on `folds.csv` (or legacy pickles) |
| `src/MBM/models/HB.py` | **fixed** | clone bug, seeds, numerical stability, vectorisation (identical maths) |
| `src/MBM/models/MBNB.py` | **fixed** | underflow, `extract_rule_dnf`, optional smoothing |
| `src/MBM/ontology.py`, `src/MBM/models/rule_helpers.py`, `src/axiom_compare.py` | unchanged (header note only) | used by the legacy scripts only |
| `src/legacy/target_generator_v1.py`, `src/legacy/train_evaluate_v1.py` | **verbatim copies** | conference code, kept for reproducibility (a `sys.path` shim is the only addition) |
| `src/legacy/audit_v1_targets.py` | **new** | checks the published v1 targets against the v2 criteria |
| `tests/make_synthetic_kg.py`, `tests/smoke_test.sh` | **new** | synthetic materialised KG + end-to-end smoke test |
| `tests/test_tbox_existentials.py` | **new** | unit test of the TBox completion of the `∃p.⊤` features |

---

## 3. Problems found

### 3.1 Bugs that affect the published results ⚠️

1. **The hierarchical models did not use the declared hyper-parameters.**
   `HierachicalBernoulliMixture.__init__(self, bottom_tier_model, n_components, **kwargs)`
   stored `kwargs` in `self.bottom_tier_args`. scikit-learn's `get_params()`
   ignores `**kwargs`, so `clone(model)` returns a model **without** them.
   `train_evaluate.py` clones the models for every target, so all the
   published HB results were obtained with the **class defaults** of the
   bottom tiers. Verified: `clone(m).bottom_tier_args == {}`.

   | model | declared (README / paper) | actually used |
   |-------|---------------------------|---------------|
   | HB_VB | n_init=10, n_iter=200 | n_init=10, n_iter=**100** |
   | HB_EM | max_iter=200, tol=1e-3 | max_iter=**100**, tol=**1e-4** |
   | HB_GD | max_iter=200, lr=1e-4, full batch, tol=1e-3 | max_iter=**1000**, lr=**0.1**, batch=**128**, tol=**1e-4** |
   | HLogReg | n_init=10, n_iter=200, … | VB defaults (n_iter=100) |

   *Fix:* explicit, clonable `bottom_tier_params` dict (the old `**kwargs`
   call style still works). *Preset:* `--hb-preset effective` (default)
   reproduces what was actually run. `--hb-preset documented` uses the README
   values, but with those HB_GD (Adam, lr=1e-4, 200 steps from logits ≈ 0)
   stays essentially untrained. → **decision needed**, see §6.

2. **Swapped labels in the statistical tests.** `statistical_test.py` labelled
   the models `[MB, H_VB, H_EM, H_GD, T, L, HL]`, but the pickles store them in
   the order `MBNB, HB_VB, HB_EM, HB_GD, Tree, HLogReg, LogReg`. In the files
   in `doc/statistical_evaluation/`, the **`L` and `HL` rows and columns are
   swapped**. Verified on `out/lubm.bin`: index 6 has mean F1 0.899, matching
   LogReg in Tab. 2. Recomputed with the new script, the Friedman statistic is
   identical (45.3347) and the labels are correct.

3. **Weighted metrics.** P/R/F1 use `average="weighted"` over both classes.
   Weighted recall is mathematically **identical to accuracy**, and weighted
   P/F1 are dominated by the majority class. On the synthetic smoke test, a
   LogReg predicting always "negative" on a 5 % target scores weighted
   F1 = 0.921 with positive-class F1 = 0. The legacy measures are still
   computed (`P_w, R_w, F1_w`) together with positive-class `P, R, F1`, `BACC`,
   `MCC` and `AP`. For the journal I suggest reporting positive-class F1,
   MCC/BACC and AP (§6).

4. **Threshold selection for axioms.** (θ_μ, θ_p) were chosen by *accuracy*
   on the training fold. On imbalanced targets that favours the empty axiom.
   The default is now F1 (`--selection`; `accuracy` reproduces the
   conference). Bug: the search started from `best_score = 0`, so if every
   grid point scored 0, `best_params` stayed `None` and `**None` crashed.

### 3.2 Target generation

Covered in [`TARGET_GENERATION.md`](TARGET_GENERATION.md): unbounded
rejection sampling, forced 35–65 % balance, no redundancy or triviality
checks, vocabulary mismatch, no seeding, blocking `input()`, `for…else` bug,
and `N_HARD_TARGETS = 0`. The audit of the published LUBM targets finds 3–4
redundant literals in **every** hard target, and 16/45 literals outside the
model vocabulary.

### 3.3 Inconsistencies between code, README and paper

* The **individuals differ between scripts**. The generator used
  `compute_features(data_props=False)`, the evaluation `data_props=True`, and
  `extract_individuals()` collects the instances of the features. N could
  therefore differ between the two scripts. The new `MBM/pipeline.py` is
  shared, and the individuals fingerprint is checked.
* The **features in the paper vs. the code.** The paper (§5.2, *Features*)
  speaks of "minimal classes in the subsumption hierarchy" plus `∃p` on
  object properties. The code uses **all** classes, plus `∃d` on **data**
  properties in `train_evaluate.py`. Superclasses are redundant with their
  subclasses after materialisation, and duplicated columns double-count
  evidence in Naive Bayes. The `jdset` preset removes duplicated columns; the
  `kinds` option controls which families are used.
* README: "5 simple + 5 hard"; paper: 10 targets in total; committed code:
  `N_SIMPLE_TARGETS = 10`, `N_HARD_TARGETS = 0`.
* **Weak baselines.** LogReg/HLogReg use `C=0.01` with L1, never tuned. On
  KRKZeroOne they predict a constant (AUC 0.500 ± 0.000 in Tab. 2), so a
  reviewer may object that the baselines are handicapped. Optional
  `--tune-baselines` runs an inner 3-fold CV over `C ∈ {0.01, 0.1, 1, 10}`.
  On the synthetic smoke test it lifted LogReg from F1 0.914 to 1.000.

### 3.4 Numerical and reproducibility defects

* **MBNB** `predict_proba` computed `prior · exp(loglik) / Σ`. With
  hundreds or thousands of features `exp()` underflows and gives 0/0 = NaN
  (verified: 424/2000 NaN rows with D = 1200). Now computed in log-space.
* **EM** log-likelihood: computed inside the loop over components, and as
  `log(Σ exp)`, which gives −∞ with many features. The convergence test
  became `nan < tol` and was never satisfied. Now log-sum-exp.
* VB and EM were not seeded (global `np.random`, `random_state=None`). All
  models now get `random_state`.
* **VB prior.** The code inherited from sklearn-bayes used the *random initial
  values* as priors. The Dirichlet update was `α_K = α_init_random + N_k`, and
  the ELBO compared the posteriors with the random starting point. As a result
  α₀ had no effect, and the Bayesian control of the number of components did
  not work as described in the paper. Now the priors are `Dir(α₀)` and
  `Beta(c, d)`, and only the starting point is random.

### 3.7 Number of components of the VB models (journal setting)

HB_VB and the VB mixture of HLogReg now **choose their number of components
themselves**, an unsupervised choice in the spirit of the paper.
`n_components = 10` is only an upper bound K_max, and the sparse Dirichlet
prior `α₀ = 1/K_max = 0.1` drives the weights of unnecessary components
towards 0. The number of components actually used (weight > 1%) is stored per
fold in `folds.csv`:
- `k_eff_pos` / `k_eff_neg` for the y = 1 / y = 0 mixtures of HB_VB;
- `k_eff_all` for HLogReg;
- `target_disjuncts`, the true number of disjuncts, for comparison.

On synthetic mixtures with 2, 5 and 8 true components, K_max = 10 recovered
exactly 2, 5 and 8 components. On harder mixtures the count varies by ±1–3
between seeds, so it is an approximate measure, not an exact recovery.

The VB restarts were reduced from 10 to **5** (`VB_N_INIT` in
`MBM/model_zoo.py`, `--vb-restarts` on the command line). The best ELBO is
kept, so no labels are used. On synthetic data a single start sometimes ended
in a clearly worse optimum, while 10 restarts were stable.

**Beta prior of the VB mixtures.** The value inherited from sklearn-bayes,
c = d = 0.01, is an almost improper U-shaped prior. On ArCo-20 (pilot
dataset) VB then kept ≈3 components whatever the number of disjuncts (2–5),
and lost to HB_EM. The default is now the uniform **Beta(1, 1)** (`--vb-prior`).
On synthetic mixtures with 3, 5 and 8 true components it recovered exactly 3, 5
and 8 in every seed (Beta(0.01, 0.01): 4–5, 6–8 and 8). The paper should state
that the prior was fixed on ArCo-20 and then applied unchanged to all the
datasets.

**Baselines.** LogReg and HLogReg use the sklearn default C = 1.0, with no
tuning, as for every other model (`BASELINE_C` in `MBM/model_zoo.py`). With the
conference value C = 0.01, HLogReg predicted only negatives on 9/20 ArCo-20
targets.

**θ_μ grid of the axiom extraction.** With the conference grid
{0.1, …, 0.9}, the smallest value 0.1 was selected in 88–99% of the folds for
all HB models on ArCo-20. The optimum lay below the grid: every cluster with
less than 10% of the positives was always dropped from the axiom. That cost
HB_VB, with its smaller clusters, up to 0.6 axiom F1 on three simple targets.
The grid is now θ_μ ∈ {0.01, 0.02, 0.05, 0.1, …, 0.9}, still selected on the
training folds; ties go to the highest θ_μ, i.e. fewer clusters. θ_p is
unchanged. Both grids are stored in `run_config.json`.

HB_EM and HB_GD keep K = 5 and a single start. The paper should state that
the HB variants differ in K selection and restarts, not only in the fitting
algorithm. All the other settings (iterations, baselines) are unchanged.
* `BernoulliMixtureSGD.cluster_prototype` referenced a non-existent
  `self.theta_`. `_get_classes` raised `UnboundLocalError` on sparse
  matrices without implicit zeros. Neither path was used by the experiments.
* `LogisticRegression(multi_class="multinomial")` is deprecated (1.5) and
  removed (1.7). `penalty` is deprecated from 1.8. A version-robust
  constructor is used instead.

### 3.5 Scalability (why the old pipeline could not run on JDSet)

* Pellet was run on the whole KG. JDSet is already materialised, so this is
  unnecessary, and infeasible at 0.5 GB.
* `features_to_matrix()` used `self.individuals.index(ind)` inside a loop:
  O(N²).
* It built a dense int64 N × D matrix over **all** classes (YAGO3-10:
  ~92k classes × ~123k individuals ≈ 90 GB).
* Axioms were evaluated with Owlready2 `instances()` and Python sets, for each
  of 81 grid points × folds × models × targets.
* VB/EM used Python loops over components with integer mat-vecs (no BLAS).
  `np.unique` sorted the whole matrix at every `fit`/`predict`. These are now
  vectorised with identical maths.
* Two blocking `input()` calls in `train_evaluate.py` would hang a batch job.

### 3.6 Semantics kept on purpose (worth a sentence in the paper)

* An **empty conjunction** in an extracted axiom (no feature above θ_p) was
  treated as ⊥ (no individual), although logically ⊓∅ = ⊤. This is kept for
  comparability (`MBM/dnf.py`).
* Labels are the extension of the target definition over entailed feature
  memberships (see `TARGET_GENERATION.md`, "Remarks").
* `∃p.⊤` features are read from the property assertions, **and** completed
  from the TBox. A reasoner entails `(∃p.⊤)(a)` from `C(a)` and `C ⊑ ∃p.X`
  (also `C ≡ D ⊓ ∃p.X`, `≥n p`, `p hasValue v`, on `p`, `p⁻` or a data
  property). Materialisation, however, writes no `p`-triple for `a`, because
  the filler is anonymous. Such memberships are added from the TBox
  (`_tbox_existentials` in `MBM/kg_data.py`, test in
  `tests/test_tbox_existentials.py`), then propagated along the class and
  property hierarchies. Their number is stored in the cache provenance
  (`tbox_existential_memberships_added`).

---

### 3.8 Incompleteness experiments

**Incompleteness** (`MBM/incompleteness.py`, `train_evaluate.py --missing-rate ρ`).
The KG is already incomplete: labels and complete-data runs use the available
memberships. Here a share ρ of the input memberships is additionally hidden,
in training and test folds alike, while the labels stay unchanged. The
memberships still entailed by the remaining ones through the TBox are then
restored: class and property hierarchy, `C ⊑ ∃p.X`, using the implication
graph stored in the cache (format v3). Without this re-closure, the input
could contain `FullProfessor(a)` without `Professor(a)`, which a materialised
KG never does; it can be disabled with `--no-reclosure`. The design keeps
the comparisons paired:
- the same feature selection for every ρ;
- one seeded mask per dataset and ρ, shared by all targets, models and folds.

The effective hidden share, after re-closure, is lower than ρ. It is stored
in `run_config.json` (`incompleteness`), and each row of `folds.csv` has a
`missing_rate` column.

**Label hiding** (`--label-hiding ρ`): the positive-unlabelled setting. Under
OWA a missing class assertion does not mean "negative", so real KG labels are
incomplete too.
- Each positive *training* label is hidden (set to 0) with probability ρ,
  independently. The input and the *test* labels are untouched.
- The axiom thresholds are also selected on the hidden labels, so no model
  ever sees the complete training labels.
- The mask depends only on (seed, target, fold), so all models see the same
  hidden labels.
- It can be combined with `--missing-rate`. Run names get `_lab<ρ>` /
  `_miss<ρ>`, and rows of `folds.csv` get `label_hiding` and
  `n_pos_train_labelled`.

With both options at 0 (the default) the code path and the results are
identical to the runs made before these options existed. This was verified
on a reference run: all columns of `folds.csv` are equal except the
training times.

**LogReg_PU** (`MBM/models/pu.py`): the fair baseline for label hiding. It is
not in the default model list, so it runs only when listed in `--models`.
- It is the LogReg baseline corrected for positive-unlabelled labels
  (Elkan & Noto, 2008): P(y=1|x) = min(g(x)/c, 1).
- c, the share of labelled positives, is estimated on a stratified 20% of the
  training fold as the mean of g over its labelled positives. g is then
  refitted on the whole training fold.
- The estimate of c is saved per fold (`pu_c`). It tends to be below the true
  value when g is not perfectly calibrated: on synthetic data 0.85 with
  complete labels, 0.41 with half of them hidden.

**RIPPER** (`MBM/models/rules.py`): an interpretable rule-learning baseline
(Cohen, 1995), via `wittgenstein` with its default settings (k = 2
optimisation passes, prune set 33%), seeded with `--seed`. Like LogReg_PU it
runs only when listed in `--models`.
- Its model is a DNF for the positive class, so it is the natural
  interpretable competitor of the HB axioms.
- Its predictions ARE its rules, so it has no separate `axiom` rows: its
  `prob` rows give the results of the rule set (F1, MCC, ...). AUC and AP use
  wittgenstein's `predict_proba` (training class frequencies of the rule that
  fires), so they are coarse.
- `predict` is computed in vectorised form from the learnt rules (checked to
  be identical to wittgenstein's, which is a slow Python loop).
- The rule set is saved per fold in `folds.csv`: `rule` (DL-like notation),
  `rule_n_rules`, `rule_n_conditions`, `rule_n_negated`.
- OWA caveat: RIPPER may use conditions `F = 0`, written `¬F`. Under the
  open-world assumption they mean "F(a) is not entailed", which is not a DL
  literal (¬F would rarely be entailed). They are kept as learnt and counted
  in `rule_n_negated`, so the share of OWA-incompatible conditions can be
  reported. The HB axioms use only positive literals.
- Runtime: about 10 s per fit and 15 s per prediction pass on 50k × 256.

## 4. The new data layer in brief

* The OWL file is parsed **once** with Owlready2's native parser into an
  on-disk SQLite quadstore. The format is auto-detected. `owl:imports` are
  **not** followed, so nothing is downloaded on the server.
* Memberships are read with SQL: `a rdf:type C` → `C`; `p(a, b)` → `∃p.⊤`;
  optionally `∃p⁻.⊤` (`--inverse-props`) and `∃d.⊤` (`--data-props`).
* Memberships are **closed under `rdfs:subClassOf` / `owl:equivalentClass`**
  and sub-properties. For legacy ontologies this is required, because Pellet
  stores only the most specific types. For JDSet it should add nothing, and a
  warning is printed if it does (a check on the materialisation).
* The encoding (sparse CSR + individuals + features + taxonomy) is cached in
  `data/cache/<ds>/` and rebuilt automatically if the OWL file or the options
  change.
* Variable reduction for the models, applied by `train_evaluate.py` only
  (`jdset` preset): support ≥ 10, frequency ≤ 0.99, removal of duplicated
  columns, then the top 256 by variance. The `legacy` preset reproduces
  `VarianceThreshold(0.1)`. The target generator uses the full set of
  features.

---

## 5. Validation performed (no real experiment run)

* **Loader vs. Owlready2 object API**, synthetic materialised KG:
  0 mismatching cells over 50 features × 3225 individuals.
* **Legacy path vs. the old `Ontology` pipeline on LUBM** (Pellet): same 1156
  individuals, **0 mismatching cells** over 75 features. The `legacy` preset
  selects **13** features, as in Tab. 1.
* **Refactored models vs. the original ones**, same seeds: VB, EM and MBNB
  predictions identical up to 1e-14.
* `clone()` now preserves the hyper-parameters, and HB models are
  reproducible.
* Target generator: deterministic for a given seed, always terminates. All
  accepted targets satisfy C1–C4.
* End-to-end smoke test (`tests/smoke_test.sh`), checkpoint/resume, parallel
  run, legacy pickle readable by `statistical_test.py`.
* Scale test: synthetic KG with 120k individuals (83 MB RDF/XML).

---

## 6. Decisions for the authors

1. **HB hyper-parameters** — *decided*: all the conference results are
   discarded. The VB models choose K themselves (§3.7); everything else keeps
   the `effective` values. The paper table must match `run_config.json`. A
   footnote should say that the conference runs used library defaults because
   of the clone bug.
2. **Main metrics**: positive-class F1, MCC/BACC and AP instead of the
   weighted ones (both are in `folds.csv`).
3. **Axiom threshold criterion**: F1 (default) or accuracy (conference).
4. **Baselines**: keep `C = 0.01` or use `--tune-baselines`.
5. **Variable reduction for the models** (`train_evaluate.py --feature-preset`):
   `max_features = 256` by variance after de-duplication (default), or the
   legacy `VarianceThreshold(0.1)`. The targets are built over the full set of
   features and do not depend on this choice; check `target_literals_in_input`
   to see how much of each definition the models can express. Also decide
   whether to extract the `∃p⁻.⊤` and `∃d.⊤` features.
6. **Target distribution**: the default prevalence bands, and whether to also
   run the harder `--exclude-target-features` setting.
7. The `doc/statistical_evaluation/*.txt` files of the conference version have
   L/HL swapped. They can be regenerated with
   `python3 src/statistical_test.py out/<onto>.bin`.

## Axiom shortening (TBox-based, post-hoc)

`MBM/axioms.py`. The HB axioms list every feature with p > θ_p; on a
materialised KG a cluster of A-individuals has p ≈ 1 also for every superclass
of A (and for every ∃p.⊤ entailed by A), so each disjunct repeats the whole
chain of superclasses. Two rewritings, using only the TBox implications already
extracted with the encoding (`implication_closure`):

1. in each conjunction, drop F if another literal G of it has G ⊑ F (for
   equivalent literals the first one is kept);
2. drop a disjunct subsumed by another (D1 ⊑ D2, hence D1 ⊔ D2 ≡ D2).

Both are equivalences modulo the TBox, so on data closed under it the shortened
axiom has exactly the same extension and the same metrics. Regularities of the
data that are not TBox axioms are not used. Extraction and threshold selection
are unchanged; the result is stored in extra columns of the `axiom` rows:
`axiom_short`, `axiom_short_n_disjuncts`, `axiom_short_n_literals`,
`axiom_short_same_ext` (extension check: on the test fold in new runs, on all
individuals of the complete encoding in the post-hoc script).

- New runs of `train_evaluate.py` add the columns automatically. The previous
  columns are unchanged (verified on the reference run).
- Existing runs: `python3 src/shorten_axioms.py out/<ds>/<run> ...` adds the
  columns to `folds.csv`. The original is kept once as
  `folds_before_shortening.csv`, so re-running the script is safe.

ArCo_20, complete data: HB_EM 40.7 → 9.8 literals (simple) and 49.6 → 16.9
(hard); HB_VB 31.3 → 9.6 and 32.9 → 11.4. Same extension in 100% of the axioms.

Note on comparisons with the gold definitions: a syntactic match is not
meaningful after shortening, nor for RIPPER (equivalent features). Compare
modulo the TBox: a learnt disjunct D "covers" a gold disjunct G iff D ⊑ G,
i.e. every literal of G is implied by some literal of D.
