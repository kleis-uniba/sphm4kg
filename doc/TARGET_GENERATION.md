# Target generation: from v1 (conference) to v2 (journal)

This note explains why the generator of the artificial learning problems was
rewritten, how the new one works, and how to use it. The code is in
`src/MBM/targets.py` (algorithm) and `src/target_generator.py` (command line).
The conference generator is kept **verbatim** in
`src/legacy/target_generator_v1.py`.

---

## 1. The v1 generator and its problems

### What v1 does

For each ontology, v1 draws a random set of 2–6 features (classes and
`∃p.⊤` restrictions with at least one instance). It accepts their union as a
*simple* target only if it covers between `(1 − 0.30)·N/2` and `(1 + 0.30)·N/2`
individuals (35–65 % of them). On top of that, a global "uniqueness score"
allows at most 3 re-used feature ids across all the targets. *Hard* targets
are unions of 2–6 random conjunctions of 2–3 features, under the same
balance condition. Targets are written as `EquivalentClasses` axioms in
`data/onto_target/<onto>-t.nt`.

### Problems

| # | Problem | Consequence |
|---|---------|-------------|
| 1 | **Blind rejection sampling, no budget.** The `while` loop runs until 10 targets are accepted. | On large KGs (thousands of classes with small extensions, e.g. YAGO3-10 has ~92k classes) almost no random union lands in 35–65 %. The loop has no termination guarantee. |
| 2 | **Artificial balance.** Every problem is forced to be a ≈50/50 partition. | This is unrealistic: KG classes are rare by nature. It also hides how models behave on imbalanced problems, and it made the *weighted* metrics of the paper look better than they would on realistic targets. |
| 3 | **No redundancy check.** `A ⊔ B` with `A ⊑ B` is accepted although it is just `B`. `A ⊓ B` with `A ⊑ B` is just `A`. | "Disjunctive" and "hard" targets can degenerate into simpler ones. The audit below shows that on LUBM **every** hard target has 3–4 redundant literals. |
| 4 | **No triviality check.** A union may coincide, or almost, with an existing feature (e.g. `Professor ⊔ Lecturer ≈ Faculty`). | The problem is trivial: one feature solves it. |
| 5 | **Unmeasured vocabulary mismatch.** Building blocks come from *all* non-empty features, but the models only see the features surviving `VarianceThreshold(0.1)`, and this was never measured. (v2 also uses the full set for the definitions, but it reports how many literals reach the models.) | Target definitions may not be expressible in the model vocabulary (16/45 literals on LUBM). The comparison "extracted axiom vs. target definition" is then ill-posed. |
| 6 | **Not reproducible.** `SEED = 42` is defined but `np.random` is never seeded. | The problems cannot be regenerated. |
| 7 | Other defects | A blocking `input()` call. A `for … else` that always increments `counter`. `N_HARD_TARGETS = 0` in the committed version, so the hard phase was disabled and the hard targets in the repository came from a different version of the code. The generator used `data_props=False` but `train_evaluate.py` used `data_props=True`, so the population of individuals (and N) differed between the two scripts. |

### Audit of the published targets

`src/legacy/audit_v1_targets.py` checks the v1 targets against the v2
criteria. On LUBM:

```
target            prev #disj redund.disj redund.lit maxJacc(feat) lits∉vocab
Hard_Class_1      0.42     2           0          3         0.582    0/4
Hard_Class_2      0.41     3           1          4         0.832    2/6
Hard_Class_3      0.40     3           1          3         0.868    3/6
Hard_Class_4      0.52     3           1          4         0.666    1/6
Hard_Class_5      0.44     2           0          3         0.794    2/4
Simple_Class_1    0.55     3           0          0         0.683    1/3
Simple_Class_2    0.45     3           1          0         0.759    2/3
Simple_Class_3    0.55     3           0          0         0.684    1/3
Simple_Class_4    0.47     2           0          0         0.808    1/2
Simple_Class_5    0.47     3           1          0         0.808    2/3
```

(`redund.disj`: disjuncts that uniquely cover < 5 % of the positives.
`redund.lit`: literals whose removal changes the target by < 5 %.
`lits∉vocab`: literals not among the 13 features given to the models.)

---

## 2. The v2 generator

### Principle

A target is a class expression in disjunctive normal form over the features
of the encoding,

    T ≡ ⊔_k ⊓_{i ∈ F_k} F_i

Everything is computed **extensionally** on the Boolean encoding of the
materialised KG. A column of the encoding is exactly the set of individuals
entailed to belong to a feature, so the extension of `T` is obtained with
Boolean operations on columns.

**Vocabulary: the FULL set of features.** The definitions are built over all
the non-empty features of the encoding: named classes and `∃p.⊤`, plus `∃p⁻.⊤`
and `∃d.⊤` if they were extracted. `--kinds` can restrict this. No variable
reduction is applied. The reduction is a step of the *model pipeline*, applied
later by `train_evaluate.py` (`--feature-preset`), so it can be changed
without regenerating the problems.

The consequence is that a literal of a definition may be removed by the
reduction, and then the models cannot express the exact definition. This is
measured rather than hidden: for each target `train_evaluate.py` logs and
stores in `folds.csv` the columns `target_literals` and
`target_literals_in_input`. Internally, only features with support ≥
`min_block_support` are used as building blocks (rarer ones could not satisfy
C2). The non-triviality checks (C3) compare against every feature.

### Acceptance criteria

A candidate `T` is accepted only if all of these hold:

* **C1 – prevalence.** `|T|/N` lies in an assigned *prevalence band*
  `[lo, hi]`, and `|T| ≥ min_positives` (50). The default bands are 5–15 %,
  15–30 % and 30–50 %, assigned round-robin to the targets. The benchmark thus
  covers imbalanced to balanced problems instead of forcing 50/50 partitions.
* **C2 – irredundancy.** Every part of the definition is needed:
  * every **disjunct** uniquely covers at least `δ·|T|` positives (δ = 5 %).
    Removing it would lose them.
  * every **literal** of a conjunction is needed. Removing it adds at least
    `δ·|T|` new individuals to `T`. Inside each conjunction, every literal must
    also restrict the others by at least `γ` = 10 %. This excludes `A ⊓ B`
    with `A ⊑ B` in the data.
* **C3 – non-triviality.** `Jaccard(T, F_j) ≤ τ` (0.9) for **every single
  feature** `F_j`. For hard targets, every conjunction must also satisfy
  `Jaccard(conj, F_j) ≤ τ`. Otherwise `Student ⊓ ∃degreeFrom.⊤`, which is
  `GraduateStudent` in the data, would make a "hard" target secretly simple.
* **C4 – diversity.** `Jaccard(T, T') ≤ τ_div` (0.8) for every previously
  generated target `T'`, no duplicate definitions, and each feature appears in
  at most `max_feature_reuse` (3) targets. This replaces the v1 "uniqueness
  score", which was a global budget of 3 re-used ids.

### Construction: randomised greedy coverage, not rejection sampling

For each target slot:

1. **Band and size.** The slot gets a prevalence band (round-robin) and a
   number of disjuncts `k`, sampled in `simple_disjuncts = (2, 5)` or
   `hard_disjuncts = (2, 4)`.
2. **Building blocks.**
   * *Simple* targets use atomic features with support ≥ 0.5 % of N.
   * *Hard* targets use a pool of up to 1000 candidate **conjunctions**, built
     once per dataset. The first literal is uniform; each further literal is
     drawn **proportionally to its co-occurrence** with the current
     conjunction, among the features that keep it populated and restrict it by
     at least γ in both directions. So conjunctions are non-empty and
     non-degenerate by construction. Conjunctions ≈ a single feature are
     discarded (C3).
3. **Anchoring (simple targets, probability 0.5).** A parent feature `P` is
   chosen, and the candidate disjuncts are restricted to its *extensional
   sub-concepts* (`|F ∩ P| ≥ 0.99 |F|` and `|F| ≤ 0.9 |P|`). This yields
   realistic targets such as `Lecturer ⊔ AssistantProfessor ⊔ …`, a proper
   sub-concept of `Faculty`. C3 guarantees that the target is not just `P`.
   The anchor is recorded in `targets.json`.
4. **Greedy growth.** Starting from a random admissible block, the disjunction
   grows one block at a time. At each step, a block is admissible if it
   * adds at least `δ·lo` new positives,
   * brings at least 30 % new individuals of its own (*novelty*: no block
     mostly covered by the current union), and
   * does not push `|T|` above `hi`.

   One admissible block is sampled **with probability proportional to its
   marginal coverage** (a randomised greedy set cover). Growth stops when
   `k` blocks are chosen and `|T| ≥ lo`, or when nothing is admissible.
5. **Pruning and checks.** Disjuncts that became redundant are removed, the
   smallest unique contribution first. Then C1–C4 are checked.
6. **Budget and fallback.** Each band gets at most `max_attempts` (2000)
   attempts with a seeded RNG, so the procedure **always terminates** and is
   **reproducible**. If the assigned band admits no valid target, the other
   bands are tried, nearest first, and `stats.band_fallback = true` is set.
   This is typical for hard targets in the 30–50 % band, because genuine
   conjunctions are small. Unfilled slots are reported in `generation_log`,
   together with the counts of each rejection reason.

Every step uses one sparse matrix–vector product (`Xᵀ v`) to get the
intersections of all blocks with the current union. Generation takes seconds
on JDSet-sized KGs. On a synthetic KG with 120k individuals, the whole set of
targets took about 40 s, mostly to build the hard pool.

### Outputs (`data/targets/<dataset>/`)

| File | Content |
|------|---------|
| `targets.json` | For each target: name (`Simple_Class_01`, `Hard_Class_01`, …), kind, DL rendering, DNF by feature name, index and IRI, prevalence band, anchor, statistics (positives, prevalence, per-disjunct support and unique coverage, closest single feature and its Jaccard, similarity to previous targets, attempts, fallback). It also stores the features used by the definitions (index in the encoding, kind, IRI, support), the encoding info (extraction options, feature counts), the generator config, the seed, the individuals fingerprint and the generation log. |
| `labels.npz` | `Y` (N × T, uint8), target names and kinds, individuals fingerprint. |
| `targets_summary.csv` | One row per target: positives, negatives, prevalence, band (and fallback), #disjuncts, #literals, closest feature and its Jaccard, anchor, definition. |
| `targets.ofn` | OWL 2 Functional Syntax ontology with one `EquivalentClasses` axiom per target, for OWL reasoners and Protégé (the same role as the old `-t.nt` files). |

`train_evaluate.py` refuses to run if the individuals of the cached KG differ
from those stored with the targets, or if a feature used by a definition is
missing from the encoding. Labels can therefore never be silently
mis-aligned.

### Inspecting the targets before running the models

The generator trains nothing. It takes seconds to minutes per dataset (after
the one-off `preprocess.py`) and prints a table at the end:

```
| Target          | Kind   |   Pos |   Neg | Prev   |   #Disj |   #Lit |   J(closest) | Definition              |
|-----------------|--------|-------|-------|--------|---------|--------|--------------|-------------------------|
| Simple_Class_01 | simple |   477 |  2748 | 14.8%  |       3 |      3 |         0.84 | TeachingAssistant ⊔ …   |
| Hard_Class_01   | hard   |   214 |  3011 | 6.6%   |       4 |      9 |         0.30 | (Faculty ⊓ Topic3) ⊔ …  |
```

The same table can be printed again at any time, without loading the KG:

```bash
python3 src/inspect_targets.py                 # every dataset with targets
python3 src/inspect_targets.py arco_10 --full  # full definitions + slots that failed / fell back
```

If a dataset yields fewer targets than requested (warnings, `generation_log`),
the constraints can be relaxed with `--config`, e.g. `min_restriction` or
`max_feature_jaccard`. LUBM is an example: its properties are almost fully
determined by the classes, so it admits only one genuinely conjunctive block
and no valid hard target.

### Usage

```bash
python3 src/target_generator.py --datasets all                    # all JDSet datasets
python3 src/target_generator.py --datasets arco_10 --n-simple 10 --n-hard 10 --seed 42
python3 src/target_generator.py --datasets yago3_10 --config my_targets.json
# v1-like distribution (35-65 %, no anchoring) but with the v2 guarantees:
python3 src/target_generator.py --datasets lubm --target-preset legacy_like --data-props
# definitions only with classes and ∃p.⊤:
python3 src/target_generator.py --datasets yago3_10 --kinds class some
```

Existing target folders are never overwritten without `--overwrite`.
`--config` takes a JSON object with any field of `TargetGenerationConfig`, for
example:

```json
{"prevalence_bins": [[0.02, 0.10], [0.10, 0.25], [0.25, 0.50]],
 "max_feature_jaccard": 0.85}
```

### Parameters (defaults)

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `n_simple`, `n_hard` | 10, 10 | targets per kind |
| `prevalence_bins` | (5–15 %), (15–30 %), (30–50 %) | C1, round-robin |
| `min_positives` | 50 | C1 |
| `simple_disjuncts` | (2, 5) | number of disjuncts |
| `hard_disjuncts` | (2, 4) | number of conjunctions |
| `conjunct_size` | (2, 3) | literals per conjunction |
| `min_block_support` | 0.5 % of N | smallest building block |
| `min_novelty` | 0.3 | share of new individuals a new disjunct must bring |
| `min_restriction` (γ) | 0.10 | C2, literals inside a conjunction |
| `min_unique_coverage` (δ) | 0.05 | C2 |
| `max_feature_jaccard` (τ) | 0.90 | C3 |
| `max_target_jaccard` (τ_div) | 0.80 | C4 |
| `max_feature_reuse` | 3 | C4 |
| `anchor_probability` | 0.5 | anchoring of simple targets |
| `hard_pool_size` | 1000 | candidate conjunctions |
| `max_attempts` | 2000 | per target and band |
| `hard_first` | false (`--hard-first`) | generate hard targets before simple ones; both kinds share the reuse budget, so the first kind gets first pick of the features. On ERA, simple-first left 1 hard target; hard-first gives about 5 |
| `seed` | 42 | |

### Remarks for the paper

* All the criteria are *extensional* (measured on the data), consistent with
  the OWA encoding of the paper, where only entailed memberships are positive.
* The label of an individual is the extension of the definition over the
  entailed feature memberships, as in v1. Under OWA a reasoner could, in
  principle, entail `(A ⊔ B)(a)` without entailing `A(a)` or `B(a)` (e.g. from
  `C ⊑ A ⊔ B`). Such cases are not captured, by v1 or by v2.
* Option `train_evaluate.py --exclude-target-features` gives a harder setting.
  The features of each definition are removed from the model input, so the
  models must recover the concept from correlated evidence only.
