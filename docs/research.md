# Research: quantum, randomness and the controls

This page covers the research layer around the prediction rows: the quantum-assisted meta-learners and their classical control, the experiment that tries to tell real draws from fair simulated ones, the daily randomness watch, the negative controls (synthetic, shuffled, irrelevant-feature and tuning controls, the per-row chance test), the lockbox period, and the rules for what a result may and may not be read as. The models themselves are on [models](models.md), the tuners and their gates on [tuning](tuning.md), the ranking on [scoring](scoring.md), the schedule and the worker machines on [operations](operations.md).

## Research hypothesis

Quantum models are one more research layer next to the statistical, deep-learning, boosting and stacking models. The purpose is not to assume that a quantum model can predict an inherently random draw, but to test whether quantum feature maps or hybrid quantum-classical models detect reproducible structure that the classical models do not.

> A correctly operated lottery-style game should not contain stable, exploitable temporal information. If a model appears to outperform suitable random and classical baselines, the result must remain reproducible under walk-forward validation, synthetic-random controls, shuffled-history controls, and an untouched holdout period.

A quantum model is treated as another adversarial test of the sequence-generating process. Failure to find predictive structure is evidence consistent with the modelled randomness assumptions, not proof of perfect randomness. Apparent predictive structure is a signal for further investigation, not proof that a game is predictable or biased.

The research phases are named Q0 to Q4:

| Phase | Subject | State |
|---|---|---|
| Q0 | Classical controls: null histories, per-row chance test, tuning control, feature control, lockbox | built |
| Q1 | Quantum meta-learning | built |
| Q2 | Randomness discrimination | built |
| Q3 | Direct quantum scoring of candidate numbers | not built |
| Q4 | Candidate search (Grover) | not built |

## Quantum meta-learners (Q1)

Three rows belong to the quantum track. Each is an independently tracked prediction row; none replaces a classical meta-learner.

| Row | Classifier | Artifact in `data/models/<game>/` | Switch in `bestParams_<game>.json` |
|---|---|---|---|
| `QuantumMetaLearner Model` | quantum-kernel SVC | `quantum_meta_learner.joblib` | `useQuantumMetaLearner` |
| `QuantumVQC Model` | variational quantum classifier | `quantum_vqc_meta_learner.joblib` | `useQuantumVqcMetaLearner` |
| `ClassicalSVM Model` | RBF-kernel SVC, the classical control | `classical_svm_meta_learner.joblib` | `useClassicalSvmMetaLearner` |

The three switches default to on; a game's file sets one to `false` to stop training that row.

Everything is simulated: `src/QuantumModels.py` holds a pure-numpy batched statevector engine, the feature map, the three classifiers and their fit functions. Four qubits is a 16-amplitude state, so there is no quantum SDK dependency. Simulated circuits run on classical hardware and demonstrate no quantum computational advantage.

### Training data

The quantum rows train on the same per-number table as `MetaLearner Model` and `MetaLearnerV2 Model`. For every backtested day and candidate number the table holds the scores of the game's base models (`BASE_MODEL_NAMES` in `src/ModelFactory.py`):

- `Markov Model`, `MarkovMonteCarlo Model`, `MarkovBayesian Model`, `MarkovBayesianEnhanched Model`
- `PoissonMonteCarlo Model`, `PoissonMarkov Model`, `LaplaceMonteCarlo Model`
- `XGBoost Model`
- `Chronos Model` when `useChronosFeature` is on (the default) and the library is installed
- `TimesFM Model` when `useTimesFmFeature` is on (off by default)
- the market rows, for the market games only

The positional games (pick3, Joker+) leave out the base models that have no per-position modelling. The label is:

```text
1 = the candidate number occurred in the next real draw
0 = the candidate number did not occur in the next real draw
```

`TrainMetaLearner.py` collects the backtest once and fits all five meta-learner variants from it (`meta_learner_variants`: logistic, gradient boosting, quantum kernel, VQC, classical SVM), so every variant sees the same days, candidate rows, feature values, labels, chronological window and main/special separation:

```text
Base-model score vectors
          |
          +--> Scaler + LogisticRegression   MetaLearner Model
          +--> GradientBoostingClassifier    MetaLearnerV2 Model
          +--> Quantum kernel + SVC          QuantumMetaLearner Model
          +--> Variational quantum circuit   QuantumVQC Model
          +--> RBF kernel + SVC              ClassicalSVM Model
```

The research question this answers: can a quantum feature map find useful nonlinear relationships among the base-model scores that the logistic-regression and gradient-boosting meta-learners miss?

Special columns stay separate, as for the classical meta-learners: a main-number model and a special-column model per variant, so Euromillions stars, the EuroDreams dream number and the VikingLotto super viking number are never mixed with the main range. Pick3 and Joker+ use the positional formulation: one classifier per digit position, served as a ticket in drawn order.

### Feature encoding

The encoding is fitted inside each classifier's `fit()`, on the training rows only, so nothing leaks from the held-out period:

```text
Base-model scores
          |
          v
StandardScaler (training rows only)
          |
          v
PCA to n_qubits components (training rows only)
          |
          v
RY angle encoding, scaled by encodingScale, with a CZ entangling ring,
re-uploaded encodingLayers times (QuantumFeatureMap)
```

The encoding uses four qubits. `encodingScale` is the bandwidth of the kernel: at a high value two training rows hardly overlap, every row is only like itself, and nothing learned carries over to a new day. It is the one setting the tuner searches for the two quantum rows, at 0.1, 0.2, 0.4 and 0.75 on every game.

**The width is a decided value: 0.2 on every game, and a gamma of 0.05 for the classical control** (28 December 2026). Draws without a signal cannot tell one width from another, so no tuning on real draws can find it. It was measured with a planted signal: the score tables of all eleven games as they are, with the winning numbers redrawn from known scores. The share of the signal's AUC above 0.5 that each row recovers:

| Row | At the decided width | At an earlier one |
|---|---|---|
| Quantum kernel | 0.82 at 0.2 | 0.41 at 1.0 |
| VQC | 0.79 at 0.2 | 0.39 at 1.0 |
| Classical SVM | 0.82 at gamma 0.05 | 0.79 at `scale`, 0.55 at 1.54 |

- The two quantum rows were served at 0.25 to 2.0 until that date, mostly at 1.0 or more. At those widths they lose more than half of a signal. **Their results from before the retrain of 29 December 2026, which trained all eleven games at the decided widths, are no evidence that a game or a market is random**, and neither is a comparison in which they did no better than their classical control. Pick3 is the exception in part: its rows ran at 0.45 and 0.25.
- On tables without a plant all three rows read 0.50 on average.
- The strength planted was high (0.8). What the rows see of a weaker signal was not measured.
- The reduction to four components still costs something: a signal carried by one of some columns is recovered at about 0.7 instead of 0.9.

### The three classifiers

All three are picklable sklearn-style classifiers (`fit` / `predict_proba` / `rank_scores`).

- **`QuantumKernelClassifier`**: the fidelity kernel |<phi(x)|phi(y)>|^2 into an `SVC(kernel='precomputed', class_weight='balanced')`, on a class-balanced subsample capped at `maxTrainSamples`.
- **`VariationalQuantumClassifier`**: trainable RZ+RY layers with a CNOT entangling ring, a Z readout on the last qubit (the ring's final control, whose Z depends on all four qubits) through a trainable affine and sigmoid, class-weighted cross-entropy, numpy Adam with exact parameter-shift gradients.
- **`RbfKernelClassifier`**: the quantum-kernel classifier with the state-overlap kernel replaced by exp(-gamma |x - y|^2), on the same pipeline: same scaler, same PCA width, same class-balanced subsampling, same class-balanced SVC ranked by its decision function and calibrated by the same sigmoid. `ClassicalSVM Model` and `QuantumMetaLearner Model` therefore differ in the kernel and in the settings each is tuned to, not in features, reduction or evaluation.

The rows rank, tune and gate on `rank_scores`: the SVM decision function for the two kernel rows, the readout logit for the VQC.

- The kernel rows' `predict_proba` is a sigmoid of the decision value. It is fitted on the newest 20% of the training rows, using a twin of the model fitted on the older 80% (chronological, not shuffled).
- A fitted slope that is not positive is recorded in the model's `calibration_` (`inverted` or `flat`) and replaced by a floor slope at the base rate. The probabilities then carry no information but keep the decision order, so every reader of `predict_proba` ranks as the SVM does.
- Artifacts trained before 21 December 2026 apply their stored libsvm sigmoid to the decision values in the same way, without libsvm's pairwise coupling, floored where it is inverted.
- The VQC's probability is its own trained readout sigmoid, so its order equals its logit's.

`python3 -m src.QuantumModels` (part of `npm test`) checks the parameter-shift gradient of every RZ and RY angle and both readout parameters against central finite differences of the training loss, and asserts that every angle has a live gradient. It also plants a signal in one column of a table shaped as Lotto's: at its default width each of the three rows has to recover at least 0.70 of it, at the old widths less than 0.60, and on fair outcomes it has to read 0.5 within 0.04.

### Parameters and artifacts

Hyperparameters are read from `bestParams_<game>.json`, with the module's defaults when a key is missing:

| Row | Keys (default) |
|---|---|
| Quantum kernel | `quantumKernel_nQubits` (4), `quantumKernel_encodingLayers` (2), `quantumKernel_encodingScale` (0.2), `quantumKernel_C` (1.0), `quantumKernel_maxTrainSamples` (2000) |
| VQC | `quantumVqc_nQubits` (4), `quantumVqc_numLayers` (2), `quantumVqc_encodingScale` (0.2), `quantumVqc_learningRate` (0.05), `quantumVqc_epochs` (80), `quantumVqc_batchSize` (128) |
| Classical SVM | `classicalSvm_nFeatures` (4), `classicalSvm_gamma` (0.05), `classicalSvm_C` (1.0), `classicalSvm_maxTrainSamples` (2000) |

A manual override set on the Parameters page replaces a tuned value; the artifact and the metrics file then record it under `manualOverrides` (see [tuning](tuning.md)).

An artifact carries the classical artifacts' key layout (feature-name order, the fitted model with its scaler and PCA, the main and the optional special-column model, range and draw size, the `positional` flag and per-position models for pick3 and Joker+) plus `trained_at`, the resolved `params` and the package `versions`. `Predictor.py`'s `runMetaLearnerVariant` serves all five variants through the same code, including special columns, the positional branch and the Keno subsets. An artifact stores its own feature names and readout, so one trained under an earlier table keeps serving as trained until the next retrain.

### Tuning

`HyperoptQuantum.py` tunes the three rows, one study per row and game, each through the champion/challenger gate and the variety rule. The control row is tuned by the same objective on the same day split as the quantum rows, with the same number of trials (four values of `classicalSvm_gamma`), so it is not handicapped against them. Every trial and every gate reference is the mean of three seeds; the other settings are fixed. The tuner runs every four weeks in the Saturday chain, before the meta-learner retrain, and can be started from the Hyperopts page. Scores, gate margins, flags and the chain are documented on [tuning](tuning.md).

## Randomness discrimination (Q2)

`RandomnessDiscrimination.py` asks whether any classifier can tell real draw windows from correctly simulated fair ones.

```text
Class 0 = synthetic draws generated according to the game rules
Class 1 = real historical draws
```

```
python3 RandomnessDiscrimination.py -g lotto,pick3,euromillions -w 10 -n 20 --histories 39 --reorderings 20 --draws 1000
```

### Features, suite and split

- Windows of `-w` draws (default 10), one starting at every draw, become per-number relative counts; for pick3 and Joker+ the counts are kept per slot, so digit order survives.
- A window also carries its repeats from the draw one, two and three back, which the counts cannot see: on the set games the share of a draw's numbers that were in that earlier draw, on the positional and market games per slot the share of draws with the same value.
- The suite: logistic regression, RBF support-vector machine, random forest, gradient boosting, a small neural network, the quantum-kernel classifier and the variational quantum classifier. The quantum variants run on their defaults, except the encoding scale, which the pipeline fixes at 0.2 so that a change of the served default cannot move the experiment. `--skip-quantum` leaves them out.
- The RBF support-vector machine is scored on its decision function (AUC) and on its own predictions at decision > 0 (balanced accuracy), not on libsvm's probability, whose internal cross-validated fit can flatten or invert the ranking. The others are scored on `predict_proba` with a 0.5 threshold.
- The split is chronological: the newest 25% of the windows are the test set, for both classes. The newest `window - 1` training windows of each class are left out of the fit, so no fitted window shares a draw with a scored one.
- `--draws` (default 1000) keeps only the most recent draws, where the rules have not changed. The window is cut before a history is shuffled, so the shuffled control keeps exactly the marginals of the draws it is compared on.
- On the market games the returns are reordered in two parts, before and after the first held-out draw, never across it. A market's mix of bins drifts; that drift between the two parts then counts as a frequency, not as order. One shuffle over the whole window took it out of the control only and set a bar that a planted order could not pass.

### Three comparisons

One AUC cannot be read on its own, so every run measures three comparisons through the identical pipeline. The other side of each is the fair history of a seed, one per seed (`-n`, 20 in the Sunday run):

| Comparison | Role |
|---|---|
| real vs synthetic | the question: the real history against the fair history of every seed |
| synthetic vs synthetic | the null band: 39 other fair histories (`--histories`), each against the fair history of every seed. The true answer is 0.5 |
| shuffled vs synthetic | the marginals control: 20 reorderings of the real draws (`--reorderings`), each against the fair history of every seed. Frequencies survive, time order does not |

The number of a comparison is the suite's best 0.5 + |AUC - 0.5|: a classifier that ranks the held-out windows the wrong way round has told the two sources apart as well. The best of seven classifiers is biased upwards even when all seven are worthless, so the real comparison is held against the null comparison's own best-of-suite, never against the mean of its individual classifiers.

A history is read on the mean of that number over the seeds. This holds for the real history, for every fair history of the null band and for every reordering alike.

A game is 1,200 comparisons at 20 seeds, 39 fair histories and 20 reorderings. They run side by side, one process per core less two (`--jobs`), one thread each. The record does not depend on the number of processes.

### The verdict

`compute_verdict` gives one of six statuses. All games are on pipeline 5 and verdict version 8:

| Status | Meaning |
|---|---|
| `too few draws` | fewer held-out test windows (both classes together) than `q2.few_windows` |
| `failed` | fewer than two seeds of the real history, 39 fair histories or two reorderings scored; no number is shown, and the run ends with an error code |
| `above` | the real mean is above every fair history's and clears the reorderings' bound |
| `above band, not shuffled` | the real mean is above every fair history's but does not clear the reorderings' bound. The real draws differ from fair ones; whether their order adds to it, Q2 cannot tell |
| `within` | at least one fair history reads as high as the real one or higher |
| `cannot be decided` | a bound the real mean is held against is not under the highest score there is, so no data could have passed it |

The reorderings' bound carries a margin: the bound from their means plus two of that bound's standard errors (`SHUFFLED_MARGIN_SE`). The bound moves by about one standard error from one block of seeds to the next, so without the margin a real mean that sits on it changes label from week to week. The record keeps both figures (`shuffled_threshold`, what the real mean is held against, and `shuffled_threshold_plain`). Because of the margin an order pattern that only just clears the null bound reads *above band, not shuffled* as well.

- **The power rule**: 250 held-out windows, both classes together. Neighbouring windows share all but one draw, so at window 10 these are 25 windows that share no draw, about 12 per class (`independent_windows_test`, `few_independent_windows`). The rule lives in `controlRules.json` at the repository root (`{"q2": {"few_windows": 250}}`), read by both `RandomnessDiscrimination.py` and `controls.js`. It is a property of the history's length, `--draws` and `--window`, fixed before any classifier runs. Games under the line keep running, so their numbers stay on the admin pages. Every record stores the `few_windows` it was judged by; a version 1 record, which stores none, is read by the current value.
- **The rank.** *Above* needs the real history's mean over the seeds to be above the mean of every one of the 39 fair histories, each read over the same seeds. A fair history that reads exactly as high counts against the real one. If the real history is one more draw of the fair generator, the 40 means can stand in any order with the same chance, so it is the highest of them 1 time in 40, whatever their spread or skew. `null_threshold` is the highest fair mean, `null_histories_above` the number of fair histories at or above the real one, `null_rank_p` that number plus one over the histories plus one (0.025 at best with 39).
- **More fair histories.** `--histories` takes 39 to 999 (default 39); under 39 the rank cannot decide at 1 in 40. With m fair histories scored, (m + 1) // 40 - 1 of them may read at or above the real one: none up to 78, one from 79 to 118.
- **The same seeds.** Both controls are read over the seeds on which the real history scored, and no other, and the real history's scores are read at the four decimals the controls are stored at. A fair history that lost a seed the real one has is a mean over fewer comparisons; that errs to the safe side.
- **The reorderings' bound** is the mean of the reorderings' means + k sd: the one-sided 97.725% prediction bound for one more reordering read over the same seeds, with k = t(R-1) x sqrt(1 + 1/R) from the number of reorderings R (2.19 at 20), plus the margin above. `--reorderings` sets R (default 20, allowed 2 to 999).
- **Why histories.** A mean over the seeds moves far less than a single comparison: over fair histories a single comparison has a standard deviation of 0.040 to 0.046, the mean over 20 seeds one of 0.011 to 0.015. A bound made from single comparisons is therefore far too high for a mean. Under that rule, in use until 30 December 2026, none of 200 fair histories passed the bound and 35% of the planted histories at the 39 strengths around today's limits were found.
- **Why a rank.** The means of fair histories are skewed to the right (+0.3 to +1.0 over 120 fair histories per game shape). A bound from their mean and standard deviation, the rule of 30 December 2026, covers that tail too thinly: 3.9% of 600 fair histories pass it (3.4% to 4.9% by game shape) where 2.3% is aimed at. The rank assumes no shape. It finds 69% of the planted histories at the same 39 strengths, the bound it replaces 72%.
- **What the 1 in 40 covers.** It is exact against the generator of the fair histories: the drawing rule for a lottery game, a matched random walk for a market game. A market that differs from that walk in its frequencies passes the first tick for that reason; the reorderings' bound is there for it. *Above* needs both ticks, so at most 1 fair history in 40 reads *above*. The level holds per game and per run: over the eleven games of a Sunday run a fair history passes the first tick about once in four Sundays (11 in 40), before the rule for too few draws.
- **A run of weeks is not independent evidence.** The seeds change every week, the history does not: consecutive weeks read the same draws plus a few new ones, so a history that is high by luck stays high.
- **The markets' scale** (version 5). A score stops at 1, so a mean plus standard deviations can end above it: on crypto the shuffled bound stood at 1.009. For the market games means, the rank and the reorderings' bound are worked out on the logit of the scores, clipped at 0.999, and given back as AUCs.
- **Seeds.** `-n` defaults to 20 (allowed 2 to 999); `--market-repetitions` overrides it for the market games when set.

The record stores `version`, `pipeline`, `scale`, `status`, `undecidable`, `few_windows`, `windows_test`, `independent_windows_test`, `smallest_detected`, `seeds_inverted` (the seeds whose best AUC was under 0.5), `band_coverage`, `shuffled_k`, `null_threshold`, `rank_one_in`, `rank_allowed`, `null_rank_p`, `shuffled_threshold`, `seeds_scored`, `histories_scored`, the real history's value per seed, each control history's mean (`per_history_null`, `per_history_shuffled`), the count of fair histories and of reorderings at or above the real one, `rule` and `power_rule`, and never a NaN. `null_threshold_normal` keeps the bound of 30 December 2026 over the same fair histories as context; it decides nothing. `band_k` and `null_threshold_se` are empty: a rank has neither. The two controls are stored as grids of AUCs, one row per history and one cell per seed. The record is written whole or not at all, so a stopped run leaves the record of the week before. `--reanalyze` recomputes the verdicts of saved records under the current rule without rerunning anything; such a record keeps its own pipeline number and is read by the version that belongs to it. Self-check: `RandomnessDiscrimination._self_check()` (in `npm test`).

**Series break.** Verdict version 4 and pipeline 2 (built 22 December 2026) apply from the first Sunday run on that code, for all eleven games. No mean, bound or threshold of a version 4 record is comparable with an earlier one, and a run of weeks in the readings starts again. All games break once more at pipeline 3, where the quantum models run at 0.2 instead of 1.0: the market games at version 5 (built 28 December 2026), the lottery games at version 6 (built 29 December 2026). All games break a third time at pipeline 4 and verdict version 7 (built 30 December 2026), where the bounds come from histories, and a fourth time at pipeline 5 and verdict version 8 (built 31 December 2026), where the null bound is a rank. An older record keeps its version, and the pages end a run of weeks where the version changes. A stored record or reading of an earlier week that read *above band, not shuffled* against a shuffled bound of 1 or more is shown as *cannot be decided*.

### The direct test on the size of moves (markets)

Beside Q2 a market record holds one direct test (`direct_tests`, `size_cluster_test`): do large moves follow large ones from one day or week to the next?

- The size of a move is its bin's distance from the middle. The statistic is the correlation of that size with the size a step earlier. The null reorders whole days inside blocks of 50, 4,000 times, so what the instruments do together on a day and a slow drift over the months do not count.
- It rings at 1%. On made-up histories without clustering it rang in 0.7% to 1.3%, and in 2.3% in the worst case, 400 days with a strong drift.
- On 28 December 2026: crypto clusters (0.09, p 0.0003). On shares, the crypto week game and the shares week game no clustering is shown (p 0.07, 0.07 and 0.33). At 1,000 days the test finds a size of 0.04 to 0.10 in 80% of histories, so a weaker clustering can pass unseen.
- This is known volatility clustering, which the GARCH row models. It says nothing about up or down, is no signal and raises no notification.

### What *within* rules out

*Within* means that no bias of the size this experiment can see was found. That size is measured with a planted control (`planted_record`, `power_table`): a fair history with a known bias goes through the same features, split, suite and verdict. The record carries the result for its own design (`smallest_detected`), and the Controls drawer prints it.

The smallest planted bias found in 80% of the planted histories, with the full suite, 20 seeds and 39 fair histories as the Sunday run uses them (window 10, newest 1,000 draws, read on 31 December 2026 from comparisons run on 30 December):

| Game | Frequency: five numbers (Pick3 and Joker+: one value per slot) this many times as likely | Serial: this share of the draws keeps two numbers of the draw before (Pick3 and Joker+: repeats it in one slot) |
|---|---|---|
| Lotto | 1.5 | 0.2 |
| EuroMillions | 1.5 | 0.15 |
| Keno | 1.35 | 0.75 |
| Pick3 | 1.5 | 0.2 |
| Joker+ | 1.5 | 0.35 |

- A weaker bias reads *within* too. *Within* is therefore no proof of randomness.
- Each strength was tried on ten planted histories, against the highest of 39 fair histories drawn from 120, so a figure is one step of the ladder wide. Pick3's frequency plant at 1.5 stands on the line itself (80%). These edges are flat: Pick3's serial plant at 0.15 is found in 77%, Keno's at 0.5 in 75%, and Joker+'s in 73% at 0.25 and 77% at 0.2.
- A Lotto history in which one draw in ten keeps two numbers of the draw before is found in 7% of the cases, one in which five numbers are 1.35 times as likely in 48%.
- The bound of 30 December 2026 gave the same table. Under the rule in use until then the figures were 1.75 and 0.35 for Lotto, 2 and 0.25 for EuroMillions, 1.5 and 0.75 for Keno, 1.75 and 0.2 for Pick3, 1.75 and 0.35 for Joker+.
- The reorderings were tried on 14 histories, at 10 seeds and 20 reorderings (measured 30 December 2026, against the null bound of then). A serial plant at 0.25 (Lotto, Joker+) or 0.2 (EuroMillions) reads `above` in two of two histories. A frequency plant of 1.75 reads `above band, not shuffled` (Lotto and Pick3, one history each). A fair history reads `within` (Lotto and Pick3, one each). Below the figure the label is not reliable: Keno's serial plant at 0.5 reads `within` twice, and Pick3's at 0.15 reads `within` once and `above band, not shuffled` once.
- The quantum models add no power to the verdict (measured 29 December 2026, under the rule of then): on their own they see weaker plants at 0.2 than at 1.0, but the classical models see more. The classical suite alone is not measured under the current rule, so a record of a run with `--skip-quantum` carries no figure.
- Keno's serial figure is large partly because of its unit: keeping 2 of 20 numbers moves the expected repeats only from 5.7 to 6.8.
- EuroDreams, Vikinglotto and the market games are not measured in this way, and neither is any other window or number of draws; their records say so. On the markets a smaller trial planted an order (one slot repeated on 40% of the days; measured 28 December 2026, under the rule of then): shares read `above` in 4 of 4 histories, crypto in 1 of 4. Q2's silence about the order of crypto's days is therefore no evidence.
- The figures hold for this pipeline only. A change to the features, the split, the suite or the verdict needs a new measurement.

Q2 is a broad check with little power. Exact tests on the same draws see far smaller effects: a Lotto history in which one draw in ten keeps two numbers of the draw before is found here in 7% of the cases, while counting those repeats gives z = 6.5. They are the next research build ([roadmap](roadmap.md#next-research-build-exact-randomness-tests-and-a-forward-ledger)); a lottery record holds an empty place for them (`direct_tests`).

### What a Q2 result may be read as

Balanced accuracy and ROC AUC near 50% on held-out windows indicate that a model cannot reliably distinguish the two sources. Performance above chance does not imply manipulation or next-draw predictability. A classifier may instead detect:

- historical game-rule changes
- changes in number or special-number ranges
- sorted versus drawn-order differences
- missing or duplicated records
- API or preprocessing artefacts
- equipment or draw-schedule changes
- an incorrect synthetic generator

A synthetic history reproduces the current rules over the whole calendar, so any discrimination result has to be checked against the rule-change dates before it is called evidence of anything.

## The daily randomness watch (`src/WatchNulls.py`)

The daily performance report tests each lottery game's own draws against a fair draw. Every test has a stated false-alarm rate: it rings when its p is under 0.01, on 1% of fair looks (`FALSE_ALARM`).

| Test | Question |
|---|---|
| `window_vs_fair` | are the number counts of the newest 60 stored draws those of a fair draw: a new, sharp bias |
| `history_vs_fair` | are the counts of the whole training history of today's rules those of a fair draw: a bias that is always there |
| `window_vs_before` | do the newest 60 draws differ from the draws before them: a change, whatever the long-run frequencies are |

- **Set games**: one chi-square over the main numbers, scaled by (N - 1) / (N - k) because numbers drawn without replacement spread less than independent ones. The special columns are not tested.
- **Pick3 and Joker+**: one chi-square per digit position, the smallest p corrected for the number of positions.
- **Fewer than 60 stored draws**: only the history test. Vikinglotto is the one game there (59 stored draws on 31 December 2026) and gets the two window tests from its 60th.
- **Market games**: no test, because a market has no fair draw. The page gives that reason with the figures.

Each fair-draw test states its power (`sees`): the smallest bias of one number it finds in half of its looks, in times the fair chance. On the histories up to 21 December 2026:

| Game | Draws of today's rules | Newest 60 draws | Whole history |
|---|---|---|---|
| Lotto | 1,589 | 3.1 | 1.36 |
| EuroMillions | 2,008 | 3.5 | 1.38 |
| EuroDreams | 327 | 3.0 | 1.77 |
| Vikinglotto | 317 | no test | 1.88 |
| Keno | 6,279 | 2.9 | 1.14 |
| Pick3 (one digit in one position) | 7,958 | 3.1 | 1.15 |
| Joker+ (one digit in one position) | 5,162 | 3.3 | 1.20 |

How to read it:

- A silent test excludes only biases above its `sees` figure, and that at even odds. It says nothing about pairs, gaps or the order of the draws.
- Consecutive windows share 59 of 60 draws, so a ring by chance stays for days. The rate is not corrected for the seven games and three tests: a chance ring somewhere on the page is ordinary.
- Entropy and the KL divergences are figures without a threshold. The KL against the history is measured against the draws before the window, never against a base that contains it.
- The autoencoder's watch ranks the newest draw's reconstruction error among the scored draws (usually 200) and rings when it is the lowest or the highest: 2 chances in the number of draws, 1% on 200. On EuroDreams, Vikinglotto and the crypto week game it is 1.3 to 1.7% (40 trainings each on fair draws, build of 28 December 2026), nearly all of it as the highest. Under 100 scored draws nothing is judged. A ring belongs to its draw, and the report counts the rings next to the number expected by chance. See [models](models.md).
- Market days hang together, so on the market games the autoencoder rings more often than stated: 11 rings where 4.3 were expected in a replay of stored values (23 December 2026, on the scores of the network before 28 December 2026).

Self-check: `python3 -m src.WatchNulls` (in `npm test`).

## Control histories

`src/ControlHistories.py` builds the histories behind every control, so the experiments cannot disagree about what a fair draw is. All are on the real calendar.

- **Synthetic**: draws generated uniformly at random under the game's own rules. The main range and draw size come from `HyperoptStatistics.GAME_CONFIG`. The special columns use today's range (`Helpers.special_rule_labels`: stars 1-12, dream number 1-5, viking 1-5, zodiac sign 0-11); Lotto's bonus takes the range the history shows (`ControlHistories.trailing_ranges`). No structure of any kind exists to be found.
- **Shuffled**: the real draws reordered as whole rows. Where a game's special column changed its rule (EuroMillions stars, the VikingLotto viking), the rows are reordered inside each rule period and never across the date, so the special numbers keep their frequencies too. Every marginal survives (number frequencies, co-occurrence) and only time order dies. If performance stays similar after shuffling, a model is using marginal frequencies, range characteristics or sorted-position distributions, not next-draw dependence.
- **Market games**: there is no drawing rule to simulate, so the fair history is a geometric random walk with each instrument's real mean and volatility, cut into bins by the game's own causal rule. The shuffled history reorders the real game days' returns and re-cuts the bins by the same rule, so the returns' marginal survives and the bin frequencies move a little. Q2 reorders them in two parts (above); the other controls in one. Details are on [markets](markets.md).

Draws of an earlier version of a game are dropped from every control history (`current_era`): a draw dated before the game's era start (`Helpers.GAME_ERA_START`: keno 9 March 2008, lotto 1 October 2011) or with main numbers outside the configured range. The same table limits what the models load.

The special columns have their own era start (`Helpers.SPECIAL_ERA_START`): EuroMillions stars 1-12 since 27 September 2016 (1-9 until 10 May 2011, 1-11 until 23 September 2016), the VikingLotto viking 1-5 since 9 June 2021 (1-8 until 2 June 2021). The draws before a special era start keep their main numbers in every control; the special-only fits read the current special era (see [models](models.md)).

### Seeds

`NullControls.py`, `RandomnessDiscrimination.py` and `IrrelevantFeatureControl.py` take `--seed` as a number or as `weekly`; `TuningControls.py` takes a number only. A number gives a reproducible run (default 1). `weekly` gives a fresh block of seeds every week: (ISO year x 100 + ISO week of the weekend's Saturday) x 10000 + 1 onwards (`ControlHistories.control_seed`). The week is the weekend's, so a catch-up run on Monday keeps its block, and a block is 10,000 seeds wide, so Q2's +1000 null side and the feature control's +1000 noise offsets stay inside it. The scheduled runs use `weekly`, so each week uses new control histories and is not a rerun of the last one. The seeds used are in every record.

## Null histories: the Q0 band (`NullControls.py`)

The best row of a ranking is a maximum over rows, and the maximum of N noisy estimates sits above their mean even when every row is worthless. `NullControls.py` measures how good the best row looks on a history with nothing in it.

```
python3 NullControls.py -g lotto -m both -n 3 -d 120
```

- It builds the control histories (`-m synthetic`, `shuffled` or `both`; `-n` histories per mode, default 3; `--market-repetitions` for the market games) and scores them through the production path: the same models from `src/ModelFactory.py`, the same `src/Backtester.py`, the same random, global-frequency and column-frequency baselines, over `-d` days (default 120).
- The models run on their untuned defaults. The Chronos row is included only with `--foundation`, because each control history needs its own forecast pass.
- A boosting row is fitted once per block of 7 consecutive days (`--refit-every`, default 7), the cadence the boosting tuner uses: a fit never sees a draw that a fit for that day would not have seen. The morning run fits every day; `--refit-every 1` does the same here. The record stores `refit_every`.
- `--recent N` builds the control from the newest N draws only (default: the whole current-era history).
- Per game and mode it writes `data/controls/results/<game>-<mode>.json`: the average row, the best row, the selection gain (best minus average), the best-to-worst spread and the random baseline, with the per-seed scores. Special-number rows and baselines are not counted as leaderboard rows. A game's control folders of earlier seeds are removed.

For pick3 the rows' tickets are counted on digits in their own place (the record's `metric`), as in the report. A pick3 record from before 22 December 2026 counts digits shared in any place; it is not read, and the band returns with the next monthly run.

The **band** shown on the admin pages is the mean over the control histories of the best row's score plus two standard deviations across them, taken over the higher of the two controls (`controls.js`). The shuffled control is usually the higher one: it keeps the real history's number frequencies, which the frequency-shaped models exploit.

The band is context only. It knows neither a row's record length nor a row's own fair level, so no row is labelled, greyed or counted against it; rows are judged by the per-row chance test below. The figures are a lower bound on the selection effect, because the rows are untuned: the tuning control measures the layer on top.

## Q0: the per-row chance test (`src/RowChance.py`)

The daily performance report tests every ranked row on its **live** draws (the live record, see [scoring](scoring.md)), on the report's hits per draw: would the row's hits be this good by chance?

### The test

- **Lottery games**: the exact fair-draw null. Given each draw's ticket, a fair draw's hit count has a known distribution: hypergeometric for the set games and keno (the ticket's distinct in-range numbers against the numbers drawn), Binomial(3, 1/10) for pick3, where a digit counts in its own place only, the L + R run rule for Joker+. The record's total is their convolution, and p is the chance of at least the row's hits. Ranges are held to `HyperoptStatistics.GAME_CONFIG`.
- **Market games**: a block permutation null. The row's own tickets are shuffled among its own live days within blocks of 7 consecutive live days (live weeks for the week games), the outcomes fixed, 20,000 permutations seeded by the record. This removes a stretch's bin mix and the drift of its volatility regime. It does not remove a row that times the regime within a block, which carries no direction; the Market rows card against GARCH stays the reference for that. The test is conservative for a row that follows recent outcomes: its ticket is made from the days before, and the shuffle pairs it with days it has already seen, so p leans towards 1 (production, 20 December 2026, 30 rows: mean p 0.71 on crypto and 0.64 on shares).
- **Market games, recorded beside it**: the forward difference, a ticket's hits on its own day minus its mean hits on the next six live days, with a one-sided sign-flip p. It cannot be flattered by days the row has seen, but it is weaker on short records. With it stand the ticket's hits on the six days before and after, and the row against yesterday's outcome played today. Flags and verdicts use the block p only; each market flag and verdict keeps both p values.

### The family

Holm's correction at 5% runs over the rows with at least 30 live draws (`RowChance.MIN_DRAWS`; the ranking's own minimum where that is larger). A row with fewer is not tested and cannot be flagged: on 13 to 15 draws one lucky ticket decides the p value. The page shows two figures, both of the current week and never a colour:

- **under 5%**: the rows with raw p < 0.05, always next to what chance puts there (the sum of the rows' own discrete levels for the exact test, rows x 0.05 for the markets)
- **holds**: the rows still under 5% after the correction

The payout games (keno, pick3, Joker+) are tested on hits too, as information only.

### Fresh evidence

Only new draws count as confirmation:

- From the first Sunday on which a row's live record reads p < 0.05, the row is **followed**.
- It is judged on new live draws only, at a length fixed when it is flagged: **confirmed** at p < 0.01, otherwise **not confirmed**.
- Until then it reads **running**, with the figures so far and no p. After 28 days without a new live draw it reads **stopped**.
- After *not confirmed* the row can be flagged again, on at least 30 draws after that verdict, and is judged on new draws at 0.005, and a last time at 0.0025. That is 0.0175 in all. The attempt, its level and the earlier verdicts are shown. *Confirmed* is not reopened.

**Length and power.** The length is the fewest draws that give 50% power when the row hits 20% more than the fair level, at least 52 and at most a year of the game's draws or 156. Only Keno reaches the 50%; the power a verdict had stands beside every *not confirmed*, because without it that reads as *random*.

| Game | Draws for a first verdict | Power at 20% more hits |
|---|---|---|
| Keno (20-number ticket) | 52 | 99% |
| EuroDreams | 104 | 44% |
| Lotto | 104 | 37% |
| EuroMillions | 104 | 19% |
| Pick3 | 156 | 18% |
| Vikinglotto | 52 | 17% |
| Joker+ | 156 | 10% |
| Market games | 52 days, weeks or months | from the row's own shuffled spread |

A verdict taken on fewer than 30 draws is no verdict: the row runs again from the same Sunday to the new length.

**Method breaks.** A follow-up never runs across a change of the row's method. It starts again on the draws from the break; the flag stays, and the draws in between are counted as set aside.

- A code change is a line in `RowChance.METHOD_CHANGES` with the rows it changed. Its date is read from the day files: the day after the first file whose ticket the new code made before the draw closed, recognised by the time it was made or by the marks the new code leaves. The line of a build that changes many rows is met by either of two marks, the date on the vote rows or the method of one network, because Joker+ has no vote rows and the month games lack that network. A rebuilt day says nothing.
- A boosting row breaks when the parameters it is served change. The other rows' parameter changes are not detected; `RowChance.set_series_break` sets a break by hand. A change that reaches a row only with the meta-learner retrain, such as the width of the quantum, VQC and SVM rows, has the right date only when the retrain is done before the first run on the new code.
- The latest date counts, and a break never moves back. The p over the row's whole live record still reads every live draw and names the break.
- The total of 0.0175 holds for a row whose method stands. In a simulated worst case, values replaced after every month under the fair level for three years, the first attempt confirms 1.8% of worthless Keno rows instead of 1.0%.

Flags and verdicts are kept in `data/database/rowChance.json` (tracked, written only when it changes). The first run for a game replays every Sunday once, flagging only on or after the `since.json` freeze; later runs test only new Sundays, and a decided verdict is read back, never recomputed. Two things reset entries: a later `since.json` freeze drops the rows flagged before it, and a changed hit scale (`SERIES`: pick3, 22 December 2026) empties the game's entry and replays its Sundays once. Per game the file also keeps the breaks found (`methods`, `served`, `seriesBreaks`), per row the attempt, its level, the power and the earlier verdicts (`past`). A lottery game judged without git is tested but stores nothing; one whose liveness could not be judged is not tested and says why.

Each p stands with its row's live mean, live draw count and null on the same line. Self-check: `python3 -m src.RowChance` (in `npm test`).

## The selection effect of tuning (`TuningControls.py`)

`TuningControls.py` measures the layer above the rows: what the hyperopt itself gains on a history with nothing in it.

```
python3 TuningControls.py -g lotto -m both -n 10
```

- It runs the statistical tuner's own objectives (`HyperoptStatistics.STRATEGIES`, the robust score, the served Keno sizes) on a control history, with the points of the tuner's own fixed design, and compares the best trial with the untuned defaults scored on the same history. This is the comparison the champion/challenger gate makes on the real history.
- On a fair synthetic history nothing can be found, so whatever the best of those trials gains there is what choosing alone gives. The gate's real-history gain (`tuningGate[row].challenger - default`) is put next to it. A real gain inside the control band is the effect of choosing, not of finding. The band is the mean plus k standard deviations of the control gains, with k from their number as in Q2 (5.23 at 3 histories, 2.43 at 10). Under two histories there is no band and no verdict.
- Like with like: the maximum of n trials grows with n, so without `-t` and `-d` each row runs the tuner's own number of trials and scored draws (`HyperoptStatistics.ROW_TRIALS`, `SCORED_DAYS`). The control withholds the lockbox days the tuner withholds. A gate record made with other trials, another window or another number of withheld lockbox days gets no verdict and says why.
- The control scores the same fixed points as the tuner. Against a gate record from before the fixed designs (a study guided by the trials of earlier weeks) the band is a floor on the selection effect.
- Defaults: `-g lotto -m both -n 10`. `--recent N` builds the control from the newest N draws. Records go to `data/controls/tuning/<game>-<mode>.json`.
- The control scores through the tuner's own objective, so Pick3 is read on slot hits and Joker+ on its runs on both sides, as in the gate record it stands beside.

It is run by hand only and is not part of the schedule. Self-check: `TuningControls._self_check()` (in `npm test`).

## Irrelevant-feature control (`IrrelevantFeatureControl.py`)

A random column appended to the meta-learner table must not gain stable importance. If a model gives weight to a column that is provably unrelated to the draw, its weights on the real columns are not evidence of anything either.

```
python3 IrrelevantFeatureControl.py -g lotto,pick3 -r 3 -k 3
```

- Every meta-learner variant `TrainMetaLearner.py` serves (`meta_learner_variants`, the same list with the same parameters) is refitted on the table the tuning chain cached, with the lockbox days removed first, exactly as the trainer removes them.
- `-k` noise columns (default 3) are appended: shuffled copies of real base-model columns, so each has exactly a base model's marginal distribution and no relation to the label or the day.
- `-r` repeats (default 3) with fresh noise, on the trainer's own chronological 80/20 day split.
- Importance is **permutation importance** on both sides of the split: the ranking power lost when one column is scrambled, measured as the drop in |AUC - 0.5|. The unsigned form is used because a model fitted on noise can rank the wrong way round, where a signed drop would read a column the model leans on as ignored.
- The table is never recollected. A cache up to `--tolerate-rows` draws (default 7) behind the data file is accepted and the shortfall recorded; a game without a cached table is skipped and says so.
- A table stores the date of every draw of the history it was collected on. Its rows are placed in the data file by date before the lockbox days leave, so a draw inserted in the middle of the history does not move the lockbox. Inserted draws count in the tolerance like appended ones, and the log line gives both counts and the inserted dates. A table whose history holds a date the file no longer has (a removed or re-dated draw) is refused. A table also stores a digest of every draw it was collected on; a table collected on other draws, or one without digests (written before the build of 2 January 2027), is refused. A table of another format (`META_TABLE_FORMAT`, 6) is refused: the game is skipped until the next Saturday retrain has written a new one. So is a table collected under other label ranges than the game has now (`label_ranges`, see [tuning](tuning.md)): a EuroDreams table from before 22 December 2026, collected under main labels 1-50, is refused with one line that says so.
- The record's table carries `behind_file_by` (what the pages print as *N draws behind the data file*: the draws in the file after the table's newest row left outside the lockbox, plus, for a table placed by date, the draws inserted before that row since it was collected), `inserted_before` (that last count; null for a table dated by position) and `rows_dated_by` (`date` or `position`).

### Verdicts

On the **training rows** the question is whether the model leans on noise:

| Verdict | Rule |
|---|---|
| `fits noise` | a noise column matters at least a tenth as much as an average real column, and the pooled noise importance is more than two standard errors above zero |
| `inconclusive` | the ratio is exceeded but the pooled importance is not more than two standard errors above zero |
| `noise ignored` | otherwise |

The rule uses a ratio and not a share of the total, so one strongly informative base model cannot dilute it; the share is reported too.

On the **held-out days** the noise columns' importance is the feature-level null band (mean + 2 sd). The card lists the base models whose held-out importance clears it: the columns that carry more than noise does. With several real columns tested against a two-sigma band, one can clear it by chance in any week, so a column counts when it stays above the band week after week, not when it appears once. The held-out AUC of the fit without noise, next to the mean with noise, shows what the extra columns cost.

Records go to `data/controls/features/<game>.json`. The rules live in `src/FeatureControl.py`; its self-check (`python3 -m src.FeatureControl`, in `npm test`) shows a logistic regression on plenty of rows ignoring the noise and an unpruned tree on 300 rows fitting it.

## Lockbox period

The lockbox is a chronological period that model selection never sees. Repeatedly inspecting the same holdout and changing the design afterwards turns the holdout into development data; the lockbox is the period that does not get that treatment.

It is declared by hand in `lockbox.json` at the repository root. No file means no lockbox. Dates are inclusive:

```json
{
  "from": "2025-12-01",
  "to": "2026-02-28",
  "declared": "2026-09-27",
  "note": "..."
}
```

The daily predictor is never subject to it. Who honours it, and how:

| Script | Treatment |
|---|---|
| `TrainMetaLearner.py` | drops the period from its table before splitting and fitting; `--lockbox-report` scores the freshly fitted artifacts once on the lockbox days and writes `data/models/<game>/lockbox_report.json` |
| `HyperoptQuantum.py` | drops the period from its score table before its day split, so its holdout holds none of it |
| `IrrelevantFeatureControl.py` | drops the period from its table, as the trainer does; the rows are placed in the data file by date first |
| `MarketRows.py` | withholds the period's days from every score |
| `HyperoptStatistics.py`, `HyperoptBoost.py`, `HyperoptEnsemble.py`, `HyperoptRLTicket.py` (ticket and position studies) | withhold the days from selection (below) |
| `TuningControls.py` | withholds the same days as the statistical tuner |
| `RunBacktest.py` (front-end backtests) | a statistical or boosting backtest scores through the tuner's objective with the lockbox loaded, so the same days are withheld; a deep-learning backtest retrains on the lockbox draws and leaves them out of its score, totals and day lines; each retrain's validation split still contains the period, as in its tuner |
| `BacktestRecord.py` | backtests the ten newest complete calendar months outside the period; lockbox days are never scored (see [scoring](scoring.md)) |
| `HyperoptDeepLearning.py` | does **not** withhold it: its score is the validation loss on the last 20% of each retrain's history, which contains the period; its gate records say so |

### Withheld from selection, not from fitting

In the four row tuners the lockbox days are withheld from everything that decides what is served: the trials, the gate's re-scores of the served parameters and the defaults, the standard error behind any margin, `modelScores`, the Keno subset day table and the boosting pruner's steps.

Fitting on a history that contains the days stays allowed, as in the daily predictor. The statistical and boosting tuners still backtest those days and leave them out of the score. The RL studies train on them as history and make no ticket or size for them. The ensemble tuner, which fits nothing, drops their day files on loading.

The window is not lengthened to make up for withheld days, so while the window overlaps the lockbox fewer days are scored and the standard error is wider.

### Messages and records

- Each game logs `<game>: lockbox ... - N day(s) withheld from tuning, M scored`; a game with nothing left to score is skipped.
- The gate records of the statistical, boosting, RL, ensemble and quantum tuners carry `lockbox_days_withheld` next to `window_days` (the ensemble's `subsetEnsembleTunedOn` carries `lockboxDaysWithheld`); the deep-learning tuner's record carries a `lockbox` note instead. The quantum tuner's records count the score-table days taken out before its split and say so with `lockbox_withheld_from: "table"`.
- A malformed `lockbox.json` is one `LOCKBOX WARNING` in the four row tuners, `TuningControls.py` and `RunBacktest.py`: the run says it is not lockbox-safe and goes on withholding nothing. `TrainMetaLearner.py`, `HyperoptQuantum.py`, `IrrelevantFeatureControl.py` and `MarketRows.py` stop with `LOCKBOX ERROR`.

Self-check: `python3 -m src.Lockbox` (in `npm test`).

## How the controls run

The scheduler's Sunday plan (*Weekly control experiments*) starts when Sunday's lottery predictor finishes and runs, in order:

| Job | Script and arguments | Cadence |
|---|---|---|
| Null histories (Q0 band, context) | `NullControls.py`, all eleven games, `-m both -n 3 --market-repetitions 5 --seed weekly -d 120` | first Sunday of the month |
| Randomness discrimination (Q2) | `RandomnessDiscrimination.py`, all eleven games, `-w 10 -n 20 --histories 39 --reorderings 20 --seed weekly` | weekly |
| Feature control | `IrrelevantFeatureControl.py`, all eleven games, `-r 3 -k 3 --seed weekly` | weekly |
| Market rows | `MarketRows.py -g crypto,shares,cryptoweek,sharesweek -d 250` (see [markets](markets.md)) | weekly |

Between two first Sundays the pages show the latest band with its date.

When a CPU worker is configured (`config/workers.json`), the plan's jobs run on that machine in their own queue: the code and the data a control reads are copied there once per occurrence, the control runs over ssh, and its records are copied back into `data/controls/`. These runs take no `process.lock` on the server. When the worker does not come up, the control and the ones behind it run in the server's own queue instead. A control run by hand, or in the server's queue, takes `process.lock` like every other entry point, so a hand-run predictor waits for it. The schedule, the catch-up window and the worker are documented on [operations](operations.md).

### Records

| Control | Record |
|---|---|
| Q0 per-row test | `modelPerformance.json` (per row, `chance`), `data/database/rowChance.json` |
| Q0 band | `data/controls/results/<game>-<mode>.json` |
| Q2 | `data/controls/discrimination/<game>-w<N>.json` |
| Feature control | `data/controls/features/<game>.json` |
| Tuning control | `data/controls/tuning/<game>-<mode>.json` |
| Market rows | `data/controls/markets/<market>-rows.json` |
| The week's reading | `data/readings/<sunday>.json` |

`data/controls/` is overwritten by every control run and not tracked. `controls.js` reads the records for the admin pages; a missing or broken record never fails a page.

### The week's reading

When the Sunday plan's last job finishes, `readings.js` writes `data/readings/<sunday>.json`: one summary per weekend of the controls for every game (the Q0 row tests as the report ran them, the band as context, Q2's real, shuffled and threshold AUC with seeds and test windows, each feature-control variant's verdict, every market row against uniform and against GARCH), each part with its own record's time. Readings are tracked, so the admin pages can count weeks ("2nd week above"). A reading stores the Q2 rule it was read under; a run of weeks restarts at a change of rule.

A week can be rebuilt from a copy of that week's records:

```
node readings.js --controls <dir> --sunday YYYY-MM-DD [--database <dir>] [--out <dir>] [--note <text>]
```

For a backfill, `--database` must point at the ranking as it stood that Sunday, never the current one.

### Admin pages

- **Admin > Controls**: the *Signals* card (below), four cards (*Q0 chance per row*, *Q2 randomness*, *Feature control*, *Market rows*) and a drawer per game, which also shows the Q0 band as context, a row's earlier verdicts and method break, the forward figures of the market rows, and what Q2's *within* rules out.
- **Admin > Randomness**: per game the three fair-count tests with their p, the autoencoder's watch with its dated rings, the Q2 verdict, and entropy and KL as figures with their trend and the per-model KL. A game's status reads *watch* when a test or the autoencoder rings or Q2 reads `above`, and the page names which; *quiet* when nothing rings; *untested* when nothing can.

## Signals

The *Signals* card on Admin > Controls says per game whether a check found something chance does not easily explain. It runs no test of its own; `signals.js` reads the checks that exist, each by its own rule.

| State | Check | When |
|---|---|---|
| Confirmed | Q0's follow-up | a row's hits above chance held on new live draws, and its method has not changed since |
| To be confirmed | learning check | a deep-learning row's loss on draws it was not trained on is below that of the plain frequencies by more than an output that ignores its input can reach |
| To be confirmed | learning check | on a set game, a deep-learning row's numbers follow the last draws (its second reading, z above 3) although its loss does not show it |
| To be confirmed | learning check | the same for the special numbers alone, read apart: the stars, the dream number, the Viking number, the zodiac sign of Joker+ |
| To be confirmed | Q0 | a row stays under 5% after the correction for the rows compared, or was confirmed before its method changed |
| To be confirmed | Randomness watch | a fair-count test rings |
| To be confirmed | Q2 | the verdict is `above` |
| To be confirmed | autoencoder | its watch rings on the newest draw |

- Only *confirmed* counts as found. With this many rows, tests and games, chance gives a possible signal now and then.
- All seven lottery games are in it, also those that rank on profit, which the Q0 tile leaves out of its count.
- On a market a signal can come from calm and wild stretches; it says no direction.
- A second reading never becomes *confirmed* by repeating: two days in a row share nearly all their draws. New draws confirm a row, through Q0. The memorise rows are read too, about 75 readings over the five set games, so a false one now and then is expected.
- The special numbers add about 60 readings: 15 rows on each of four games. With z above 3 about 0.08 of them pass by chance in one round if they are independent, so a false one now and then is expected here too.
- A row whose main numbers and special numbers both follow the last draws gives two signals. A row whose loss says that it learns is named once, and that line also names its special numbers when they follow the last draws. Only when its main numbers are read as following them too do the special numbers get a signal of their own.
- Each game with special numbers says under *Checked* or *Not checked* whether they were read. A day file from before 29 December 2026 has no such reading.
- Not signals, because chance alone fills them every week: rows under 5% before the correction, followed rows, and market rows against GARCH. They stay on their own cards. Each market game names its market rows under *Not checked*, with the card to look at. The month games are not on the card.
- A row whose hits did not hold on new draws is no signal, whatever its whole record reads: that record is the one that failed.
- A learning check more than 14 days behind the game's newest draw belongs to a row that no longer runs and is left out. A check on training draws never counts.
- When Q2 tells the real draws from fair ones, but not clearly more than the same draws in another order, the card says so in a line. Whether their order adds to it, Q2 cannot tell. The same line says it when Q2 could not be decided.
- On a market whose moves cluster in size, the card says so as a note: known volatility clustering, which says nothing about up or down.

*Nothing found* covers only what the checks can see, so each game also shows what was checked and what could not be, the weakest made-up pattern a row was shown to see at its served settings ([planted control](models.md#planted-control-srcplantedcontrolpy)), and how much likelier than the others one number has to be picked before the count test over all draws notices in half of its looks. A game on which nothing could be checked reads *not checked yet*.

A deep-learning row that learns carries the chip *sees a pattern, to be confirmed* on Admin > Best model & rankings. A new signal raises a notification ([operations](operations.md#notifications)).

`GET /api/admin/signals`; `node test/signals.test.js`.

## Within-draw structure versus temporal predictability

Sorted lottery numbers contain predictable positional structure even when the draw is fair: the first sorted number tends to be lower than the last. A position-based model can learn this order-statistic structure without learning any dependence between successive draws. Two concepts are therefore kept apart:

```text
Within-draw distributional structure
    versus
Between-draw temporal predictive value
```

A model that generates plausible sorted tickets or achieves low positional error is not necessarily producing more next-draw hits than a fair baseline. This is why a per-position model's score for a number is its inclusion probability summed over the positions, and why the shuffled control exists. How each row turns its scores into tickets and Keno subsets is on [models](models.md); the fair value of a Keno ticket per size is on [scoring](scoring.md) and [tuning](tuning.md).

For non-positional games the randomness experiments use a multi-hot representation (one element per possible number). Pick3 and Joker+ keep their positional representation because digit order is part of the result.

## Search versus prediction

Grover search amplifies candidates that match a known condition. It is not a prediction model and creates no information about the next draw: in a ticket search the predictive information would still come from the scoring model behind the oracle. If previous draws contain no useful signal about the next independent draw, Grover search cannot create one.

## Reporting requirements

Every quantum result should include:

- game and historical date range, game rules and any rule-change boundaries
- training, validation and lockbox periods
- feature list and preprocessing steps
- number of qubits, feature map and circuit ansatz, circuit depth and operation counts
- simulator or backend, shot count, noise model if used
- optimizer and optimization budget, hyperparameter search budget
- the classical models given an equivalent tuning budget
- random seeds
- per-number metrics, ranking metrics and the ticket-level hit distribution
- synthetic and shuffled-control results
- runtime and computational cost

A quantum model should not be described as better on the strength of one favourable backtest, one game or one metric. Improvements should be stable across repeated seeds, chronological periods and the appropriate null controls.

## Research interpretation

The quantum extension is an adversarial randomness and model-capability benchmark. A defensible conclusion can state:

```text
Under the tested data representation, model family, optimization budget,
and chronological evaluation period, the quantum-assisted model did or
did not detect reproducible structure beyond the selected classical baselines.
```

It should not state that failure to detect structure proves perfect randomness, or that a small retrospective uplift proves future lottery predictability.

Rules that apply to every number on this page:

- A best-of-N figure (best row, best trial, best classifier) is only read against the same best-of-N on a history with nothing in it.
- A real-history result that the shuffled control reproduces is about marginals or rules, not about time order.
- *Within* and *not confirmed* exclude only effects of the size the test can see. Read them with the smallest planted bias or the power that stands beside them, never as *random*.
- A band from few seeds is itself luck; bounds widen with fewer seeds, and a record under the power rule reads *too few draws*, not *within*.
- A single week above a band is not a finding. A row, column or game counts when it holds on fresh draws or week after week.
- A row is confirmed only on draws that came after it was flagged, at a fixed length and level decided in advance.
- The untuned controls are lower bounds on the selection effect.

All quantum experiments remain subject to the repository's education and research disclaimer.

## Candidate method: a neural network of Transformers (NNT)

**Status (25 December 2026).** Not built. The source is a preprint of 24 December 2026, [Neural Network of Transformers](https://www.alphaxiv.org/abs/2612.nnt) (Hamdi and Sasano, Nagoya University). It is not peer reviewed, names no code release, and no independent replication is known here.

**What it is.** Many small cells instead of one stack. Every cell keeps its own state for every token and updates it with a Transformer block. After each pass the cells exchange scaled copies of their states through learned weights that do not depend on the content, and the input is fed in again. The main model has 64 cells in an 8 x 8 grid, all sharing one block of width 16, and makes 9 to 12 passes in training.

**How far the `Transformer Model` row is from it.** Completely different in what carries the computation:

| | `Transformer Model` | NNT |
|---|---|---|
| States | one per draw in the window | 64 per token, one for each cell |
| Passes over the input | one | 9 to 12, with the input fed in again each time |
| Blocks | one to a few, each with its own weights | one block shared by all cells |
| Between the states | nothing | learned links between all cells |
| Attention | over the whole window, both directions | within a cell, to earlier tokens only |
| Position | fixed sine and cosine codes added to the input | rotary positions inside the attention |
| Read-out | the state of the newest draw | the average over the top cells, per token |

**Which structure it could find that the other rows may miss.** A sequence made by a rule with a memory of its own, such as a running total or a parity: the next value depends on a state built up over many draws, and tables of one draw against an earlier one look fair. The paper reports longer reach than a looped Transformer on sorting, addition and reversal, and parity solved up to length 1,000 after training on lengths up to 40.

**What the paper does not show.**

- Anything on time series, noisy sequences or small data. Its tasks have an exact rule without noise and about 2.5 million fresh training examples; Pick3 has about 2,900 training windows in ten years. A rule hidden under noise is a much harder problem than the same rule without it.
- An advantage over a looped Transformer on parity: no difference was detected there. A single looped cell is therefore a required comparison.
- An advantage without cost: it needs more computation per example than the loop it is compared with. In language modelling it is 5 to 13 times slower to train, and at the larger scale no better than a Transformer.

**The test it has to pass**, in this order. Each step stops the work when it fails:

1. *Planted rules with a memory*: the next digit is the sum of the last n digits modulo 10, and a parity over longer lags, each at several strengths, without noise first.
2. *Fair histories*: it reads *learns* no more often than the rows in use.
3. *Matched comparisons* on the same histories, seeds and training time: the direct count test for the same rule, the LSTM row, the Transformer row and a single looped cell. It has to find a strength that none of them finds.
4. Only then a tracked row on the real draws, judged on draws made after its settings are fixed.

A fair reading of the real draws by a model that passes these steps would say: no rule of the planted kind and strength. It would not say that the draws are random.

## Independent research programme (22 December 2026)

**Charter.** We are not trying to convince ourselves that sequences are predictable. We are building a system that searches for reproducible predictive structure, tests whether it exists, and detects when its own evidence is unreliable. Two permanent questions govern this work: **How perfect is the randomness? Measure it, do not assume it.** And **which methods or technologies can challenge it? Keep proposing falsifiable experiments.** Statistical distinguishability, future prediction skill, and net economic utility are different claims.

### December audit: verification, not a new bug list

Claude's multi-agent audit reported 22 problems. Several corrections are **already documented as implemented** above: quantum/SVM `rank_scores` and calibration, logistic scaling, era-aware special numbers, and fair-draw controls. Do not implement these again blindly. The following are **independent verification targets** until the latest source and regression tests are inspected. Preserve pre/post commit SHAs and mark affected historical metrics invalid or non-comparable.

| Priority | Reported issues grouped by subsystem | Required evidence |
|---|---|---|
| P0 | Keno meta-learner fitted-day scoring; quantum holdout/tuning overlap; RL future data during rebuild; RL self-voting | Time-travel replay with a strict `as_of` boundary, per-fold fit isolation, explicit holdout dates and leave-self-out features. |
| P0 | Duplicate DL tickets in Lotto/Keno and other set games; VikingLotto 1–8 versus 1–5 after June 2021; EuroMillions star-era contamination | Legal ticket cardinality/range fixtures and period-specific rule-boundary tests in training, controls, serving and scoring. |
| P1 | Quantum/SVM Keno probabilities flattened to 0.5000; MarkovBayesian previous-draw/low-number bias; MarkovBayesianEnhanced thresholds discarding transitions | Compare native decision scores with calibrated probabilities; hand-computed transition posteriors; accepted-transition counts. |
| P1 | Logistic meta-learner unscaled inputs; Hybrid lowest-number vote ties; Laplace spread factor 2; PoissonMarkov weight not reflected in scores | Fold-local scaler test with independent planted signals (reported 0.53 to 0.62 needs replication); deterministic score-to-ticket fixtures. |
| P1 | GNN Pick3 positions lost; Markov Pick3 contexts pruned; Keno DL subset uses only argmax ticket; pruned trial weights reused | Positional permutation tests, context-retention statistics, raw-score/decoded-ticket comparison and forced-prune state-isolation test. |
| P2 | Combination shuffled null misses frequency advantages; sparse learning verdicts based on 1–2 windows; shares frequency baseline worse than random; market intervals too narrow | Separate fair synthetic and marginal-preserving shuffle nulls; `insufficient evidence` with sample size; market no-change/uniform controls and blocked uncertainty. |

Track each of the 22 findings as **reported → reproduced → fixed → regression-tested → independently reviewed**, even if fixed together. An LLM's agreement is not independent verification. UI claims must include their null, denominator, sample size, uncertainty, data era and provenance.

### R001: Does champion/challenger selection improve *future* performance?

Replay historical weekly decisions with identical information available at each origin, the same search budget and rule era. Compare the accepted challenger, retained incumbent, untuned defaults and a simple online selector on **subsequent unseen draws**, not their tuning window. Apply the entire search-and-selection procedure to synthetic-null histories to measure selection bias. Report forward proper scores, positional hits, net profit where meaningful, turnover, uncertainty, regret and runtime. A better same-window score is not success.

### R002: Pick3 UnifiedLstmTcn prediction collapse

Observations: chronological 80/20 validation produced high losses and repetitive predictions; a smaller model improved then settled near `6 0 4`; full-data training without validation lowered training loss and memorized examples. First log per-position ten-class logits/probabilities, entropy, top-two margins, empirical positional priors, final ticket, random seed, train cutoff, epochs and checkpoint monitor. Determine whether probabilities collapse or only argmax decoding does. With validation share 0, test whether early stopping monitors a meaningful quantity.

Then compare (A) chronological 80/20, (B) 100% training/no validation, (C) 100% training with overlapping **in-sample diagnostic only**, and (D) rolling-origin selection followed by refitting on all history available before the target. Match target dates, seeds, architecture, budget and decoder. Report held-out positional log loss, Brier score, calibration, diversity, hits and profit. Overlapping validation is never independent evidence. Chronological validation does not create gaps in the training history.

### R003: Can sequencePredictor learn to learn?

Use reproducible synthetic positive controls with weak Markov dependence, longer memory, noisy periodicity, positional dependence, regime changes and disappearing signal, plus fair-null controls. Pre-register strengths, seeds, chronological folds and criteria. Compare the **adaptive model selector** with fixed models, random/frequency baselines, a simple online selector and a generator-aware oracle. Measure detection power, false discoveries, adaptation delay, forward skill, regret and compute cost. This is a prerequisite for credible transfer to sensor and process-timing data.

### R004: Continuous discovery of methods

Maintain a hypothesis queue for conditional mutual information, entropy-rate estimators, hidden/semi-Markov models, change-point detection, spectral/wavelet features, online Bayesian updating, contextual bandits, calibrated probability forecasts and domain-specific sensor features. Every method must specify what new structure it could detect, a planted positive control, a null control, a matched classical baseline and prospective acceptance criteria. Preserve item 18's Chronos-3/Timestral exploration and the quantum programme.

### Quantum continuity and independent research protocol

**Q0/Q1/Q2 remain built as documented**, subject to verification of recent ranking, calibration, leakage and rule-era repairs. **Q3 remains not built:** history-conditioned direct quantum per-candidate scoring, not merely quantum stacking of base-model scores; evaluate calibration and ranking before tickets. **Q4 remains not built and lower priority:** a toy Grover ticket-score oracle with classical exhaustive comparison including state preparation, circuit depth, two-qubit gates, noise and wall-clock cost. Search cannot create predictive information.

Claude implements bounded coding tasks; the independent research partner challenges hypotheses and contradictions; a deterministic evaluator judges tests and future results. Keep an experiment ledger with hypothesis, alternative explanation, baseline, SHA, data hash, train cutoff, seeds, acceptance criteria, result and decision. Retain failures. The existing Council can keep its nightly work without adding a time-critical workload to the DL360 Gen7.

## Not built

- **Exact randomness tests and a forward ledger**: the next research build, described on the [roadmap](roadmap.md#next-research-build-exact-randomness-tests-and-a-forward-ledger). `RandomnessDiscrimination.direct_tests` returns nothing for the lottery games until then; for the market games it holds one test, on the size of moves ([above](#the-direct-test-on-the-size-of-moves-markets)).
- **A neural network of Transformers**: the comparison and its test are [above](#candidate-method-a-neural-network-of-transformers-nnt), the work on the [roadmap](roadmap.md#19-a-neural-network-of-transformers-nnt-with-smaller-steps-first).
- **Q3, direct quantum scoring**: a quantum-assisted score for every candidate number, reusing ticket construction, special-column handling, Keno subsets, the Backtester and the tracking.
- **Q4, candidate search**: a ticket-level score and threshold with a toy Grover oracle on a deliberately small candidate space, compared with direct classical ranking on cost (circuit depth, two-qubit gate count, noise sensitivity, data loading).
- **Period-specific synthetic rules**: a synthetic history uses the current rules over the whole calendar, special columns included; earlier eras are dropped or windowed out instead of simulated.
- **A full hyperopt on every control history** for all tuners: the tuning control covers the statistical tuner only and is run by hand.
- **A wider quantum circuit** than four qubits, and a split of `src/QuantumModels.py` into a package with separate experiment scripts.

See [roadmap](roadmap.md) for the open items.
