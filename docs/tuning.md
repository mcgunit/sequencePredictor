# Tuning: hyperopt, backtesting and the meta-learner

Six Optuna tuners search each model's parameters per game and write them to `bestParams_<game>.json` only through a champion/challenger gate. This page describes the tuners and their scores, the gate and its margins, the variety rule, the weekly tuning chain, the admin pages that start tuning runs and backtests by hand (Hyperopts, Parameters, Backtests), manual overrides, and the meta-learner trainer. The models themselves are in [models](models.md), the scores users see in [scoring](scoring.md), the lockbox and the controls in [research](research.md), the machines the runs use in [operations](operations.md).

## Overview

| Tuner | Tunes | Evaluates on | Default window | Default trials |
|---|---|---|---|---|
| `HyperoptStatistics.py` | the statistical rows, GARCH and Regime HMM, the keno sub-selection keys | `src/Backtester.py` walk-forward | per game: 360 to 100 draws; 90 for the keno step | per row: 1 to 10 |
| `HyperoptBoost.py` | the six boosting rows | `src/Backtester.py` walk-forward | 90 draws | 8 |
| `HyperoptRLTicket.py` | RL Ticket (lotteries), RL Position (markets) | the stored day files | 40 days; 80 on keno and Pick3 | 4 and 3 |
| `HyperoptEnsemble.py` | the members of the `SubsetEnsemble Model` | the stored day files | 120 days | the plain vote and the plain vote minus one row |
| `HyperoptQuantum.py` | the two quantum meta-learners and their classical control | a holdout of the backtest score table | 300 days | 4 |
| `HyperoptDeepLearning.py` | the seven deep-learning model types | retrains per rebuilt draw | 5 draws (variety aim), 3 (skill aim) | 12 |

Common to all six:

- One Optuna study per game and row, stored in `db.sqlite3` in the working directory. Most tuners start it fresh on every run (see *What a rerun continues*).
- The trials are a fixed design: the same settings on every run, not new random ones (see *The default search*).
- A run's best trial is the challenger of the gate (`src/TuningGate.py`); nothing writes a study's all-time best.
- Every decision is recorded under `bestParams_<game>.json["tuningGate"][<row>]`.
- The lockbox days are never scored by the statistical, boosting, RL, ensemble and quantum tuners (see [research](research.md)); their gate records carry `lockbox_days_withheld` next to `window_days`. The deep-learning tuner does not withhold them, and its record says so in a `lockbox` note (see *The deep-learning tuner*).
- Every tuner holds `process.lock` while it runs.
- `--result-file <path>` also writes each study's progress and verdict as JSON (`src/TuningResult.py`); the Hyperopts page runs the tuners this way.
- `--variety-line <share>` sets the variety rule's line for the run (0.5-1.0 or 50-100; default the setting in `config/tuning.json`, else 0.95).

## The objective (`src/TuningScore.py`)

A trial's value is a lower confidence bound over the scored days: mean − 1 × std/√days. A single lucky payout inside the window therefore cannot decide a study. What is bounded depends on the game:

- **Keno:** the per-day profit per bet, every bet's profit capped at the lucky-strike threshold (20 EUR net) and measured against the fair capped value of a ticket of its size, so a fair ticket scores 0 in the mean. Trials and references bet the sub-selection sizes the game serves (the global `use_<n>` flags).
- **Pick3 and Joker+:** the per-day slot hits (Pick3's digits in the right slot, Joker+'s leading and trailing runs) plus 0.001 × the capped-profit bound as a tie-breaker.
- **Games without a payout table:** the hits bound.
- **GARCH and Regime HMM:** the bound of the per-day mean log-score of the probability the row gave the bin that happened (`score_rows(..., proper=True)`), floored at `1e-4`; a uniform forecast scores log(1/10) = −2.303. A hit rate is not a proper score, a near-one-hot forecast would game it.

The score's standard error over the days (`score_se`) travels with every trial as part of the user attribute `tuning`, with the raw profit per bet, the number of lucky strikes and the days. The attribute also holds the day-by-day values (`day_keys`, `day_values`, `day_dates`), which the gate pairs; the gate's record in `bestParams_<game>.json` leaves them out. The pruning callbacks score the finished days with the same function, so partial and final values agree.

A robust objective ranks candidates; it does not make them good. A negative bound on keno or Pick3 is what a fair ticket scores.

## The default search

What a tuner searches when nothing else is asked for. It rests on a review of 61,788 past trials: for almost every lottery row the scores of one run spread less than one trial's own standard error, so a search over many random points returned the maximum of the noise. The default is therefore few settings, few trials and the same points every run.

- **Fixed design.** Each row has a small set of points spread evenly over its ranges (a Latin hypercube, or a short list of values). They are queued, so the sampler is not asked. A setting is then scored on new draws run after run, which is the only way a weak difference between two settings can add up. The points are the same on every machine.
- **Fixed settings.** A setting that is not searched is asked for with one value (`FIXED_PARAMS` in each tuner). The gate still scores another value that is served, as it is. A changed range (`--ranges`, `--choices`) opens it for one run.
- **Trials and scored days per row.** Each tuner holds its own table; `-t` and `-d` override it for a whole run. A higher `-t` makes a larger design (statistical, boosting, deep learning) or adds sampled trials behind the fixed points (RL, quantum).
- **A point stopped for memory** (boosting, quantum, RL): the runner stops the youngest of several trials when memory runs short. That design point is queued again as the next trial, at most twice, instead of being replaced by a sampled one. A trial that ran out of time, was skipped or was pruned on its score is not repeated. The statistical tuner runs one trial at a time, so none of its trials is stopped this way.

The design makes runs comparable; it does not make a tuned row better than its default. A gate on real draws also cannot tell that a setting leaves a row blind: on draws without a signal a blind row scores like any other. What settings can see is measured with planted signals ([models](models.md#planted-control-srcplantedcontrolpy), [research](research.md#feature-encoding)).

### Resetting served values to the fixed ones

`src/ResetServedParams.py` sets the served values of the settings that are no longer searched to their fixed values, once. Without it a value chosen under the old ranges stays served until a challenger wins. It also does two other things:

- **A highest value.** A served value above the highest one its game searches is lowered to it (`SERVED_MAXIMA` in the statistical tuner: the chain order of `Markov` and `MarkovMonteCarlo`).
- **One-time values.** The values a build changes together with the code that reads them (`ONE_TIME`), each with its game and its reason. They are listed apart and written whichever tuner is named, the deep-learning ones too, for 28 days after the build's date. A second `--write` within those days puts them back over whatever a tuner chose in between: one `--write` a build.

```bash
python3 -m src.ResetServedParams            # dry run: lists every change
python3 -m src.ResetServedParams --write    # apply
```

- It covers the five tuners of the weekly chain. The deep-learning rows are left out unless named (`--tuner HyperoptDeepLearning`): their fixed sizes would discard the trained weights and be mixed with learning rates and windows chosen for other sizes, a combination nothing has tested. The default is recommended.
- Of the fixed settings it changes only the keys of `FIXED_PARAMS` whose value differs. A key the file does not hold is left alone unless `--add-missing`, which is meant for `--tuner HyperoptStatistics` only. `--game` limits the games.
- A deep-learning row goes on from its stored weights, and a new learning rate or L2 penalty alone does not start it anew. The tool says so for a game with such values (`DEEP LEARNING: ...`) and how to ask for fresh weights.
- Gate records and manual overrides stay as they are. A manual value that hides a reset one is named (`MANUAL VALUE: ...`): the row keeps running on it. The gate's out-of-sample count of a changed row starts again.
- `--write` is refused while a job holds `process.lock` (status 3). Status 2: a tuner's table could not be read or one setting is given two values, and nothing is written.

## The gate (`src/TuningGate.py`)

`challenge()` compares three parameter sets on this run's window with this run's objective:

- **the challenger:** this run's best completed trial with a finite score that is not input-blind;
- **the incumbent:** the parameters in `bestParams_<game>.json`, re-scored;
- **the default:** what `Predictor.py` serves when the keys are missing, re-scored.

The references are scored by the tuner's own objective driven by an `optuna.trial.FixedTrial`, each in a forked child (`HyperoptRunner.run_isolated`), so they go through exactly the code that scored the trials.

Decisions:

- **replaced:** the challenger beats the incumbent and the default, each by its own margin (*The margin*, below).
- **reverted:** the default is written back. This happens when the challenger is not written, the row has tuned values, the default could be scored and is not input-blind, and one of these holds: the incumbent cannot be scored or is input-blind; the default beats the incumbent by the revert margin; or the challenger beats the incumbent by its margin while the default scores above the incumbent too. A default that only ties the incumbent does not revert it.
- **kept:** everything else.

Rules that hold in every tuner:

- A row without tuned keys has the default as its incumbent.
- A reference that cannot be scored (timeout, error) cannot block, and the record says so.
- Fail closed: with k > 0 and nothing to measure the margin with, the challenger is never written (`no standard error - kept`). The default can still be served back; that comparison does not involve the challenger.
- `--no-gate` (`--gate false` on the deep-learning tuner) writes the run's best trial without the comparison.
- `modelScores[<row>]` holds the score of what is served after the decision (the challenger on a replace, the re-scored incumbent on a keep). A row the gate could not score this run loses its entry. `Predictor.py` maps these scores to vote weights.

### The margin

The margin against a reference is a number of standard errors: the selection term plus k (`--gate-se-margin`). `--gate-margin` (default 0) sets a floor under it.

- **Best of N.** The challenger is the best of N scored trials, and the best of N worthless trials beats its reference by luck. The selection term is what that luck is worth, the expected maximum of N standard normal values. N counts this run's finitely scored trials that are not input-blind, or the design's points when that is more.

| N | 1 | 2 | 4 | 8 | 15 | 30 |
|---|---|---|---|---|---|---|
| Selection term | 0 | 0.56 | 1.03 | 1.42 | 1.74 | 2.04 |

- **Paired days.** The standard error is that of the day-by-day difference between the challenger and that reference, so what the draws have in common cancels. It needs at least two common days and 80% of the shorter series. Without them the two scores' own standard errors are added in squares (`unpaired`), or the challenger's own is used when the reference has none (`own`).
- **Few days.** A standard error from few days is itself uncertain. On the paired basis the factor is widened to the matching Student-t value: 2.03 standard errors become 2.06 at 84 days, 2.30 at 12 and 4.70 at 3.
- With k = 0 there is no selection term: any gain above `--gate-margin` replaces.

Measured on 83 simulated draws with k = 1: worthless trials replace what is served in 1.1, 0.7 and 0.2% of runs at N = 4, 8 and 15. Under the rule of before 22 December 2026, k standard errors of the challenger's own score, that was 29, 43 and 55%. The price is power: a true gain of two paired standard errors passes in 24, 14 and 7% of runs, one of four in 83, 75 and 60%. A row that is kept is therefore not shown to have nothing better.

Decisions from before 22 December 2026 were taken under the old rule and are not comparable with later ones.

### In-sample and out-of-sample

The three scores of a decision are **in-sample** (`sample`): they are taken on the window the decision is made on, and the incumbent was itself chosen on nearly the same draws. An incumbent above its default is no evidence that it is better.

The gate also keeps the figure that can judge a served set: its score on the draws that came after it was installed.

- Each record carries `installed` (the date, the newest draw that run scored, and whether the gate wrote the values then or first saw them served) and `served_params`.
- At a later run the incumbent is scored on the draws dated after both that day and that draw: `incumbent_oos`. `servedScoreOos` holds the score, mean − 1 SE, once 20 such draws are scored; until then it is empty.
- That takes about three weeks on a daily game, ten weeks with two draws a week and twenty weeks with one. It is read only when the tuner runs.
- The count starts again when the served values change, by the gate, by hand or by the reset tool.
- It is not free of selection: a set that is still served is one that survived the decisions in between.

### Margins per tuner

| Tuner | Challenger margin k (`--gate-se-margin`) | Revert margin |
|---|---|---|
| Statistical (all strategies, GARCH, Regime HMM, `KenoSubsetTuning`) | 1 | 0 (`--gate-revert-margin`) |
| Boosting | 1 | k standard errors |
| RL Ticket, RL Position | 1 | 0 (`--gate-revert-margin`) |
| Ensemble | 1 | 0 (`--gate-revert-margin`) |
| Quantum | 2.5 | k standard errors |
| Deep learning | 1 | 0 |

k comes on top of the selection term. The ensemble tuner has a second bar, the selection null (*The ensemble tuner*).

A margin-free revert is used where the default is a fixed, unselected reference. For boosting and quantum the default must beat the incumbent by k standard errors of their paired difference, without a selection term: neither side was picked from trials in this run.

### The gate record

`tuningGate[<row>]` holds:

- the decision: `date`, `tuner`, `decision`, `reason`, `trial`, `study_best` (the best of the study, for context), `run_trials`, `study_trials`;
- the window: `window_days`, `lockbox_days_withheld`;
- the margin: `margin_se` (k), `n_trials`, `selection_se`, `margin_total_se` (their sum), `margins` (per reference the margin, basis, standard error, days, mean difference and the widened factor), `margin` (the larger of the two) and `revert_margin`;
- the scores: `challenger`, `incumbent` and `default`, each with its diagnostics (`*_tuning`), and `sample`;
- the served set: `installed`, `served_params`, `incumbent_oos`, `servedScoreOos`;
- `variety`: the rule, the number of input-blind trials and references.

Tuners add their own keys (below).

### The Tuning gates page

*Tuning gates* (`gates.js`) shows the decisions of the newest weekend the tuners ran, per tuner, and the day of the next tuning. A game opens the drawer, one line per tuned row:

- the challenger, the incumbent and the default on one axis, labelled in-sample, with the bar the challenger had to clear: the higher of incumbent and default, each plus its own margin. An input-blind reference sets no bar;
- the margin in words: the selection term for the best of N trials, k, the basis, and the widening on a short window;
- the served set's out-of-sample score with its number of draws, or how many of the 20 draws there are, or why there is none. A record from before 22 December 2026 does not say when its values were installed: the count starts at the row's next decision. The figure is empty when a run's best was applied by hand against the gate;
- a margin-free revert on its own line, and the *sits out* chip of the RL Position row with its reason.

## The variety rule

A usable parameter set predicts new sequences when its input changes; recurring numbers are fine. A candidate that gives the same ticket at or above the line is *input-blind*:

- it is never the challenger;
- it is never served back as incumbent or default;
- it is not a score the challenger must beat.

When every trial of a run is input-blind, the served values stay.

Two measures:

- **Draws** (statistical, boosting, ensemble, quantum, RL Ticket): the share of the scored draws that got the row's most common ticket (`TuningScore.score_rows(variety_line=)`, `TuningResult.variety_of_tickets`). Fewer than two draws are not judged.
- **Windows** (deep learning): per rebuilt draw, the share of validation windows that got the most common ticket; the candidate is input-blind when that share is at the line on at least half of its draws, or when it gives the same ticket on the line's share of its rebuilt draws.

The market rows are not judged: GARCH, Regime HMM, RL Position and every strategy on the market games. A market call may rightly repeat, and RL Position sizes positions.

Every candidate's record carries the share, the number of different tickets and the flag; the gate record states the rule with its line. Variety is not skill.

### The setting

The line is a setting, `varietyLine` in `config/tuning.json` (0.95 when missing, allowed 0.5-1.0), read by every tuner through `TuningResult.load_variety_line`. The *Variety rule* card on the Hyperopts page writes it (`POST /api/admin/hyperopts/settings`, audit `hyperopt.settings`). The weekly chain uses the setting; a run from the Hyperopts page passes its own value (`--variety-line`, the setting by default).

## The statistical tuner (`HyperoptStatistics.py`)

Tunes each statistical row per game through `src/Backtester.py`: for every draw of the window the model is fitted only on the draws before it and compared with the real result.

```bash
python3 HyperoptStatistics.py -g lotto,keno -s Markov,MarkovBayesian
```

- Flags: `-g` games, `-s` strategies, `-d` window and `-t` trials (both default to the tables below), `--trial-timeout` (1200 s), `--gate-margin`, `--gate-se-margin` (1), `--gate-revert-margin` (0), `--no-gate`, `--save` (commit and push the result), `--result-file`, `--variety-line`, `--ranges`, `--choices`, `--study-tag`, `--fresh`, `--history-from`, `--continue-history` (see *What a rerun continues*).
- Strategies: `Markov`, `MarkovMonteCarlo`, `MarkovBayesian`, `MarkovBayesianEnhanced`, `PoissonMonteCarlo`, `PoissonMarkov`, `LaPlaceMonteCarlo`, `HybridStatistical`, `Garch`, `RegimeHmm`, `KenoSubsetTuning`.
- Studies are named `<game>_<strategy>`.
- The positional games (Pick3, Joker+, the market games) skip `MarkovBayesian`, `MarkovBayesianEnhanced`, `PoissonMarkov` and `HybridStatistical`: these pool number frequencies over all positions.
- One trial runs at a time; the Backtester spreads a trial's days over the cores. A trial over `--trial-timeout` is recorded as pruned.
- The defaults the gate compares with are `HyperoptStatistics.served_defaults(game)`: `SERVED_DEFAULTS` with the game's own fixed values over them.
- A row is skipped on a game whose whole window falls inside the lockbox.

### Trials and scored days

| Row | Trials | Searched |
|---|---|---|
| `Markov` | 8 | order, smoothing, recency mode, transition mode (set games), alpha; on the positional games also temperature, pair decay and pair weight |
| `MarkovMonteCarlo` | 8 | order, smoothing, recency mode, alpha, temperature |
| `MarkovBayesian`, `MarkovBayesianEnhanced` | 6 | temperature, alpha |
| `PoissonMarkov` | 2 | the Poisson weight: 0.25 or 0.75 |
| `PoissonMonteCarlo`, `LaPlaceMonteCarlo`, `HybridStatistical` | 1 | nothing: the one configuration is scored for the vote weight and the gate's record |
| `Garch` | 4 | the history window, 1250 to 3000 draws |
| `RegimeHmm` | 10 | the largest number of states, the penalty, the shrinkage |
| `KenoSubsetTuning` | 8 | the mode of each row's slicing |

| Games | Scored window (draws) |
|---|---|
| keno, Pick3, Joker+, crypto, shares | 360 |
| Lotto, EuroMillions | 300 |
| EuroDreams, Vikinglotto | 150 |
| shares week, crypto week | 200, 100 |
| the keno step, the month games | 90 |

- The lockbox draws inside a window are backtested, not scored: about 296 of 360 are scored on the daily games while the lockbox lies inside it.
- A one-trial row whose range is opened without `-t` gets 4 trials.
- The order goes to 3 on Pick3, to 2 on keno, Joker+, crypto and shares, and is 1 elsewhere. The recency weight is fixed at 1, the minimum number of occurrences at 1 (0 for the two Bayesian rows). `MarkovMonteCarlo` simulates 1,000 tickets, on EuroMillions 64,000.
- GARCH keeps Student-t errors and a constant mean. The Regime HMM keeps the returns as its only feature, a window of 1500 and 250 validation draws.
- The fixed values are `HyperoptStatistics.FIXED_PARAMS`, per game where they differ. A key the file does not hold is served from `src/ModelFactory.py`.

### The Markov transition mode

`markovTransitionMode` is a tuned knob of the `Markov Model`: `column` (the default: one table per column, from the number in a column to the number in the same column of the next draw) or `within` (the pairs of neighbouring numbers inside the same sorted draw, read upward from a start state, `WITHIN_START`, and downward from an end state, `WITHIN_END`). The tuner offers both for the set games and scores them on the same days; the positional games have only `column`. How each mode builds a ticket is in [models](models.md).

After a Markov study the tuner also writes `markovSortedPrediction`, `markovUsePairScoring` and, for the set games, `markovPairScoringWeight` 0.

A setting a row does not read on a game is not searched there: the Markov row's temperature and pair decay on the set games, and `markovMcPairDecayFactor` everywhere. In `within` mode `markovAlpha` is not read and holds one value; the blend mode is held to `linear`.

### The market rows

`Garch` and `RegimeHmm` tune `src/MarketModels.py`'s rows (`garch*` / `regimeHmm*` keys) on the day and week market games (`crypto`, `shares`, `cryptoweek`, `sharesweek`), and on a month game when it is named (see *The month games*), with the log-score objective above.

- The three Regime HMM rows share the `regimeHmm*` keys; the defaults are `MarketModels.MARKET_DEFAULTS`.
- The Regime HMM gate record adds `features`, the feature set the rows run on after the decision.
- The served score stays out of `modelScores`: a log-score is not a vote weight.
- The models and the search space are in [markets](markets.md).

### The month games

`cryptomonth` and `sharesmonth` are tuned by hand only (`BY_HAND_GAME_CONFIG`): a run that names one with `-g` tunes it, which is what the Hyperopts page does, and a backtest can walk it. A run without `-g`, so the weekly chain, leaves them out, as do the controls, the meta-learners and the other tuners.

- The rows are the ones a market game runs: the four statistical rows, `Garch` and `RegimeHmm`.
- A month game has few draws (about 50 crypto months, about 110 share months). A backtest keeps 24 of them as history before the first draw it walks (`window_draws`): asked for 90 draws, the crypto month game walks 28. The lockbox months among them are not scored.
- The month games have no `bestParams_<game>.json` until a run is applied; until then every row runs on its code defaults, and *Try other values* has no stored value to start from.

### The keno sub-selection step

`KenoSubsetTuning` tunes how the weighted vote and the meta-learner rows (the quantum ones included) slice their keno sub-selections: per row the mode, `top` (the first numbers of the ranking) or `softmax` (sampled by score). The softmax temperature is fixed at 0.5. The step is keno-only and not part of a plain run (`DEFAULT_STRATEGIES`); `-s KenoSubsetTuning` names it:

```bash
python3 HyperoptStatistics.py -g keno -s KenoSubsetTuning
```

- It is the last step of the tuning chain, after the meta-learner retrain: its day table scores the weighted vote and the five meta-learner rows on 90 draws, 8 fixed points.
- **The vote it slices** is formed as the served one (`src/VoteRows.py`): every row's scores over the whole number range, normalised by rank, with the rows' out-of-sample weights, or equal weights while there are none, and without the OrderStatistics Baseline. It is cast by the base rows the table can rebuild: not the boosting rows beyond XGBoost, the deep-learning rows or the meta-learners. A softmax cut of this vote is therefore less peaked than on the served one.
- The two modes are compared day by day by the gate, as any other setting.
- The meta rows are ranked with out-of-sample copies that `TrainMetaLearner.py` writes to `data/models/keno/subset_tuning/` (same file names). Each copy is fitted only on the table days before the newest 90 draws, with the lockbox withheld, and records the days it was fitted on (`train_dates`, `trained_through`). The served artifacts stay fitted on the whole table.
- A copy ranks only the days after its newest training day. A row without a usable copy is left out of the step: its keys are not suggested, scored, gated or written, and the log says so. A run on a worker without `data/models` tunes the weighted vote only.
- The day table ranks each meta row as `Predictor.py` serves it: by the model's ranking score (the kernel rows' decision function, the VQC's logit), the ticket most-probable-first.
- The day table is built once in the parent process and inherited by the trial processes.
- Its boosting row refits once per block of 7 days (`KENO_DAY_TABLE_REFIT_EVERY`).
- The build is bounded at three trial budgets; when it does not finish, the step is skipped for the run and nothing is written.
- The tuners prune stale per-model keno flags (`lightgbm_use_5`, ...) from the file; nothing reads them.

## The boosting tuner (`HyperoptBoost.py`)

The same structure as the statistical tuner, for six strategies: `XGBoost`, `XGBoostMultiLabel`, `LightGBM`, `LightGBMMultiLabel`, `CatBoost`, `CatBoostMultiLabel`, on the seven lottery games. The MultiLabel strategies skip Pick3 and Joker+ (set membership cannot express digit order or repeats).

- Flags: `-g`, `-s`, `-d` (90), `-t` (8), `--trial-timeout` (1200 s), `--refit-every`, `--prune-percentile` (0 = off), `--catboost-border-count` (254), `--parallel-trials` (0 = auto), `--memory-reserve-gb` (2), `--gate-margin`, `--gate-se-margin` (1), `--no-gate`, `--save`, `--result-file`, `--variety-line`, `--ranges`, `--choices`, `--study-tag`, `--fresh`, `--history-from`, `--continue-history`.
- Studies are named `<game>_<strategy>`; the gate's defaults come from `src/BoostingBase.py`.
- The keys are prefixed (`xgBoost*`, `xgBoostMl*`, `lightGbm*`, `lightGbmMl*`, `catBoost*`, `catBoostMl*`). The eight points take the same places in the ranges for the six rows, so the libraries are compared on equal terms wherever their ranges coincide. A range leaves out what a row cannot use: a corner in which that row keeps clearly less of a planted rule is out for that row only.

| Setting | Set games | Pick3, Joker+ | Keno |
|---|---|---|---|
| Estimators | 100-300 | 100-300 | 50-150; CatBoostMultiLabel 100-150 |
| Learning rate (log scale) | 0.01-0.1; both CatBoost rows from 0.03; XGBoostMultiLabel and LightGBMMultiLabel to 0.05 | 0.01-0.1 | as on the other set games |
| Depth | 2-6 | 3-10; CatBoost 3-7 | 2-4; the MultiLabel rows 1-4 |
| Previous draws | 1-30 | 1-30 | 1-20 |
| Sub-selection mode, softmax temperature | - | - | `top` or `softmax`; 0.02-0.3 |

- Fixed: subsample, column sample, minimum child weight and L2 penalty at 1.0, and on keno `ForceNested` at false.
- A setting a row does not read on a game is not searched there, and the run removes it from `bestParams_<game>.json` when it writes the file: `TopK` on every row, the sub-selection settings outside keno, the minimum child weight on CatBoost. No ticket changes with it.
- Every trial and gate record of a per-position row on a set game says which kind of ticket it scored (`ticket`: `inclusion` since 28 December 2026). With `--continue-history` a study that holds trials of the earlier ticket starts fresh as well.
- CatBoost's depth stops at 7 because its symmetric trees cost 2^depth.

### Time and memory guards

- **Trial budget:** a trial over `--trial-timeout` is stopped by the Backtester and recorded as pruned with `timeout`.
- **Cost gate:** every trial is stamped with a fit-cost proxy (estimators × window, × 2^depth for CatBoost, × (1 + 0.1 × depth) otherwise). A configuration at least as expensive as one that already hit the budget under the same budget tag (machine, window, cadence, budget) is skipped as a predicted timeout. A skipped design point counts toward the run's trials. With a study that starts fresh every run, only this run's timeouts are known. The gate's references are never skipped.
- **Refit cadence** (`--refit-every`): one fit per block of N consecutive days, fitted on the data before the block's oldest day, so never leaky. Default: the window over five blocks, never below 7 (18 at 90 days). The cadence is the same for every trial and reference, so the ranking is unaffected; production refits daily. `1` refits every day. The gate record holds it as `refit_every`. The tuner and a backtest from the admin pages count the blocks from the newest day (`refit_block`, one rule for both); the backtest record counts them from the oldest draw of the history.
- **Pruning** (`--prune-percentile`) is off: a fixed design needs every point scored. Set to 75, the tuner's `CheckpointPruner` judges a trial at half and at three quarters of the scored days, on its partial score at that day, against the completed trials of this run, once five of them exist, and stops the bottom quartile. Pruned trials are recorded as pruned, never as bad scores.
- **Threads:** XGBoost and LightGBM fit single-threaded; CatBoost gets the cores its workers leave free, at most 8. BLAS and OpenMP pools are pinned to one thread per process.
- **Parallel trials:** XGBoost and LightGBM studies run several trials at a time (auto: cores divided by the workers per trial); CatBoost runs one trial at a time. A further trial launches only while `--memory-reserve-gb` stays available after it; under 1 GB available the youngest trial is stopped, recorded as pruned and queued again (*The default search*).

`--catboost-border-count` is a run-level setting, written as `catBoostBorderCount` / `catBoostMlBorderCount` so `Predictor.py` serves the same value.

## The RL tuner (`HyperoptRLTicket.py`)

The game decides the row: RL Ticket on the lottery games (euromillions, lotto, eurodreams, keno, pick3, vikinglotto), RL Position on the four market games. Both walk forward over the game's stored day files (`data/database/<game>`): each evaluated day is re-predicted with training limited to strictly earlier days. A game needs at least 10 scoreable days.

- Flags: `-g`, `-d` (80 on keno and Pick3, 40 elsewhere), `-t` (4 for RL Ticket, 3 for RL Position), `--parallel-trials` (0 = auto, one per core within the memory gate), `-s` (save), `--gate-margin`, `--gate-se-margin` (1), `--gate-revert-margin` (0), `--no-gate`, `--result-file`, `--variety-line`, `--ranges`, `--choices`, `--study-tag`, `--fresh`, `--history-from`, `--continue-history`.
- One setting is searched, the learning rate. A higher `-t` adds sampled trials behind the fixed points.
- The policy files of the live rows (`data/models/rl_model`, `data/models/rl_position`) are never touched.
- No ticket or size is made for a lockbox day. It stays in the history that a later day trains on, as in production.
- A trial reads each walked day from the rows the pipeline hands the RL step live: no RL, variant or Council rows. Every walked day trains from zeros on the days before it, by the row's own rule (see [models](models.md)), so a trial scores what is served.
- Studies from before 28 December 2026 scored another training rule and start fresh, also with `--continue-history` (`RULE_STAMP`).

### RL Ticket

- Searched: `rlTicketLearningRate` at 0.01, 0.03, 0.08 and 0.2. Fixed: 30 epochs, 32 samples per day, 120 training days. Defaults `RL_TICKET_DEFAULTS`.
- **One seed.** The served row runs on a fixed seed (42), so every trial and every gate reference is one walk on that seed. The standard error holds the days only: it does not say how another seed would have done.
- Score: the shared lower bound. Keno's served sub-selections as capped bets against a fair ticket of their size, Pick3 by slot hits with the capped profit as tie-breaker, main-ticket hits elsewhere.
- Studies `<game>-rl_ticket_gated`; record `tuningGate["RL Ticket Model"]`.
- The variety rule applies (draws measure).

### RL Position

- Searched: `rlPositionLearningRate` at 0.02, 0.05 and 0.1, on one seed. Fixed: 30 epochs, 16 samples per day, 120 training days, risk aversion 0.1 (in units of the game's own spread, see [models](models.md)). Defaults `RL_POSITION_DEFAULTS`.
- Studies `<game>-rl_position`; record `tuningGate["RL Position Model"]`, with `plain_rule` (size 1 wherever the vote is up) for comparison.
- **Sit-out:** a policy that never bets scores exactly 0, a fourth reference the gate does not know. The sizing the gate serves is used only when its score (mean − 1 SE) is above max(`--gate-margin`, one standard error of its own), i.e. its mean money per position is more than two standard errors above 0 (`position_sit_out`, `SIT_OUT_SE_MARGIN`). A sizing without a standard error sits out. Otherwise `rlPositionSitOut` is written true; the tuned knobs are still written.
- The record adds `sit_out`, `sit_out_reason`, `sit_out_floor`, `sit_out_se_margin`, `served_mean_size` and `served_mean_nonzero_size`. There is no floor on the exposure.
- The score never enters `modelScores`.
- The model and its books are in [markets](markets.md).

## The ensemble tuner (`HyperoptEnsemble.py`)

Selects the member rows of the `SubsetEnsemble Model` on the stored day files, the only place where every tracked row exists side by side for the same draws. Games: the seven lottery games and the four market games. Joker+ is tuned only when `bestParams_jokerplus.json` sets `useJokerplusEnsemble`.

- Flags: `-g`, `-d` (120), `--search` (`drop-one` or `all`), `-t` / `--max-evaluations` (16384), `--null-copies` (200, at least 20), `--record` (20), `--confidence-penalty` (1), `-s`, `--gate-margin`, `--gate-se-margin` (1), `--gate-revert-margin` (0), `--no-gate`, `--result-file`, `--variety-line`, `--fresh`, `--history-from`. The study starts fresh on every run.
- **Candidates:** rows present on at least 80% of the window's scoreable days and on at least three of the last five. Never the two vote rows, the OrderStatistics Baseline, the RL rows, the Council rows or a variant row.
- **The vote** is the one `Predictor.py` serves, from one implementation (`src/VoteRows.py`): on the set games every member's scores over the whole range, normalised by rank; on the positional games a vote per slot. How the vote is formed is in [models](models.md).
- **Search:** the plain vote of all candidates, and that vote minus one row, each weighted and flat: 2 × (rows + 1) combinations. `--search all` tries every subset: exhaustive when 2^candidates × 2 fits the evaluation budget (twelve candidates at the default), else a deterministic hill-climb over single flag toggles. Every combination is evaluated once, in-process.
- **Missing members:** on a day a member did not run, a selection of five rows or more votes with the members that did, as long as they are at least half and at least two. A smaller selection needs all its members. Serving follows the same rule.
- **Feasible:** at least two rows and two voters, a vote on at least 60% of the window (at least 10 days), and not a weighted vote that one member outweighs. Every scored combination then sits on nearly the same draws.
- **Score:** the lower bound of the per-day score (`--confidence-penalty` 0 gives the plain mean): the capped profit per bet above a fair ticket on keno, the slot hits plus 0.001 × the capped-profit bound on Pick3 and Joker+, the main-ticket hits on the other games, the fixed rule in bin space plus 0.01 × the share of slots called right on the markets (`Helpers.market_ticket_profit`).
- **Study:** the evaluated combinations are written to `<game>-subset_ensemble` as completed trials, best first (`--record`), tagged with the run.

### Which days count

The way the rows and the vote make their tickets changed on 22 December 2026 and again on 28 December 2026, so tickets stored before that day are those of other methods. Every vote row carries a methods stamp (`src/VoteRows.METHODS_SINCE`), and only days with the newest stamp are scored: the count started again with the build of 28 December. No selection was lost by it, because the plain vote was served on every game.

A selection needs stamped days for at least 80% of the window's scoreable days, and at least ten. Until then the tuner writes the plain vote, weighted, and the record says why (`methods`: `since`, `days`, `of`, `needed`). With the 120-day window that takes about three months on a daily game and about a year on a game drawn twice a week, unless the days are rebuilt.

### Gate

The default reference is the plain vote: every candidate row, weighted. A served selection that cannot be served (a member no longer emitted, nothing written yet, a weighted vote one member outweighs) is scored as nothing, so the run writes the challenger or the plain vote.

A challenger has two bars to clear:

- **The margin:** as in every tuner, with N the number of different usable votes in the search.
- **The selection null:** the same search is run on 200 fair copies of the window. The stored tickets stay; the results are drawn by the game's own rule, and on the markets each day's bins are kept or mirrored as a whole. The challenger must gain more over the plain vote than the 95th percentile of the best gain on those copies. The gate uses that percentile as the least margin over the served selection too. A null that cannot be built writes no selection.

The null is needed because rows share numbers and the search picks the best of many overlapping votes. The record's `selectionNull` holds the copies, the percentile, the gain on fair results, the real gain and the verdict.

Written to `bestParams_<game>.json`: `subsetEnsembleModels`, `subsetEnsembleWeighted`, `subsetEnsembleObjective`, `subsetEnsembleMean`, `subsetEnsembleTunedOn` (window, candidates, combinations, search kind, objective, methods, lockbox days withheld, decision). Never the include flags, never the row's own score into `modelScores`.

The record `tuningGate["SubsetEnsemble Model"]` also adds the run's candidates, `effectiveMembers` (the members that can still change the served ticket under the run's weights) and `weightedEqualsFlat`.

### Keno and the markets

- **Keno slicing:** the row's sub-selections are scored with its own `subsetEnsembleSubsetMode` / `subsetEnsembleSubsetTemperature`, else the weighted vote's keys. The tuner writes what it scored with as the row's own keys and records it as `kenoSlicing`, so the row is served with the slicing it was gated with. That pin is read past on the next run; keys set by hand are kept.
- **Weights:** a weighted vote uses, on the set games, each row's out-of-sample score (`servedScoreOos`) of the game's own objective; every row counts the same until such scores exist. Pick3 and Joker+ use `modelScores`.
- **Markets:** XGBoost and LightGBM count as one voter. The weighted vote uses each candidate's own score on this window (`member_scores`, mapped to [1, 2] by `subset_weights`), written as `subsetEnsembleWeights` with the raw values in the record's `memberScores`. While the plain vote stands for want of stamped days there are no such weights.

The selection is made on the rows' stored history, so on the day it is written it is in-sample; its tracked results accrue out of sample from then on.

## The quantum tuner (`HyperoptQuantum.py`)

Tunes the two quantum meta-learners and their classical control (`quantumKernel_*`, `quantumVqc_*`, `classicalSvm_*` keys). The rows themselves are described in [research](research.md).

- Flags: `-g` (default: the lottery games, crypto and shares; the week games only when named, the month games never), `-v` / `--variants` (`quantum_kernel`, `quantum_vqc`, `classical_svm`; default all three), `-d` (300), `-t` (4), `--parallel-trials`, `--trial-timeout` (1800 s for one fit), `-s`, `--gate-margin`, `--gate-se-margin` (2.5), `--no-gate`, `--result-file`, `--variety-line`, `--ranges`, `--choices`, `--study-tag`, `--fresh`, `--history-from`, `--continue-history`.
- **One searched setting per row, four values, the same on every game.** The encoding scale of the kernel and the VQC: 0.1, 0.2, 0.4 and 0.75 (range 0.1-0.75). The gamma of the classical SVM: 0.01, 0.05, 0.2 and 0.5 (range 0.01-1). The defaults, a scale of 0.2 and a gamma of 0.05, are decided values: they were measured with planted signals, because draws without one cannot tell one width from another ([research](research.md#feature-encoding)). The gate protects them only as the default it compares with; what guards the width is the self-check of `src/QuantumModels.py`. Fixed: C at 1.0, two layers, 2000 training samples, and for the VQC learning rate 0.05, 60 epochs and batch 128.
- **Three seeds.** Every trial and every gate reference is the mean of three fits (seeds 0, 1, 2), because a score moves with the seed of the fit alone. The standard error holds that spread. A trial may take three times `--trial-timeout`.
- Per game the backtest score table is collected once and cached in `data/hyperOptCache/meta_score_table_<game>.joblib` (positional games: `meta_position_table_<game>.joblib`). `TrainMetaLearner.py` reuses it when no draw and no base-model parameter changed. The table stores the dates of the history it was collected on (`history_dates`): the trainer and the quantum tuner recollect it when the number of draws differs, and also when the number is equal but the dates are not. A table written by the build of 2 January 2027 or later also stores one digest per draw of that history, special columns included (`history_draws`). The trainer, the quantum tuner and the Sunday feature control hand in the digests of the data file as it is now, and a table collected on other draws, or one that stores no digests (an older table, with or without dates), is refused and collected again: two histories on the same dates do not share a table. A table of another format (`TrainMetaLearner.META_TABLE_FORMAT`, 6 since 28 December 2026, raised when a base model's scores change) is refused and collected again. A table also carries the label ranges it was collected under (`label_ranges`: the main range and the special range): a reader refuses a table whose ranges differ from the game's current ones and says so in one line.
- After the lockbox days leave, the table's days are split chronologically. Each trial fits the variant (scaler and PCA included) on the first 55% of the days and is scored on the days from 55% to 80%. The newest 20% are neither fitted nor scored: they are the days `TrainMetaLearner.py` reports the three rows on, so that report is never read on days their parameters were selected on (`HyperoptQuantum._self_check_split` holds the two splits against each other). At least 10 collected days are needed.
- The rows rank, and are scored, on their ranking score (`rank_scores`): the SVM decision function for the kernel and SVM rows, the readout logit for the VQC.
- **Set games:** mean per-day hits of the top-`draw_size` ranked numbers, the ticket that is played, plus 0.01 × AUC of the ranking score as a tie-breaker; the margin unit is the standard error of the per-day hits.
- **Pick3 and Joker+:** one classifier per slot; the argmax ticket is scored by the positional objective above (slot-hit bound plus 0.001 × capped-profit bound). Joker+ is scored on its digits only.
- **Market games:** the mean per day of the fixed rule's P&L in bin space plus 0.01 × top-1 accuracy.
- Studies: `<game>-quantum_kernel`, `<game>-quantum_vqc`, `<game>-classical_svm`; with the suffix `_slot_bound` for Pick3 and Joker+.
- Defaults: `QUANTUM_DEFAULTS`, the values an untuned row is trained with. The VQC's 80 epochs there are held at 60 in the search.
- `--continue-history` keeps no trial from before 28 December 2026 (`QUANTUM_DESIGN_STAMP`): those were made at the earlier widths.
- Records: `tuningGate["QuantumMetaLearner Model" | "QuantumVQC Model" | "ClassicalSVM Model"]`.
- The rows' keno sub-selection keys are tuned by the keno sub-selection step, not here.
- A malformed `lockbox.json` stops this tuner before any backtest; the lockbox days leave the table before the split.

## The deep-learning tuner (`HyperoptDeepLearning.py`)

Tunes seven model types per lottery game, each in its own study writing prefixed keys: `lstm_model`, `tcn_model`, `unified_lstm_tcn_model`, `unified_lstm_gru_tcn_model`, `transformer_model`, `gnn_model`, `autoencoder_model`. It is not part of the weekly chain; it is started by hand or from the Hyperopts page.

```bash
python3 HyperoptDeepLearning.py -g pick3 --models transformer_model,gnn_model,autoencoder_model
```

- Flags: `-g` (default the seven lottery games), `-m` / `--models` (default all), `-d` rebuilt draws per trial (5 under the variety aim, 3 under skill), `-t` trials per run (12), `--trial-timeout` (7200 s), `--train-seconds` (240; 0 = unlimited), `--prune-after-days` (2; 0 = off), `--gate` (true), `--gate-se-margin` (1), `--aim` (`variety` or `skill`), `--loss-tolerance` (0.025), `--planted-control` (`off`, `strongest`, `ladder`, `full`; default `ladder`), `--ranges`, `--choices`, `--study-tag`, `--fresh`, `--history-from`, `-s` / `--save`, `--result-file`, `--variety-line`.
- Every rebuilt draw is a retrain capped at `--train-seconds`, the daily predictor's budget per model (see [models](models.md)), so parameters are chosen for the way production trains them.
- Trials run one at a time on the GPU, each in a spawned child with the `--trial-timeout` budget.
- A `MedianPruner` stops a trial whose running score after `--prune-after-days` draws is below the median of the study's earlier trials at that draw; the first 5 trials are never pruned.
- Every trial and every gate reference starts with an empty model folder and leaves it empty, also when it is pruned or times out, so no trial warm-starts from another's weights.
- Tickets are decoded as served: a set game's main numbers once each, keno sub-selections by inclusion over the whole range (see [models](models.md)).
- Each study's decision is written to `bestParams_<game>.json` (and committed with `--save`) when the study ends, not at the end of the run.
- `autoencoder_labelSmoothing` is pinned to 0 by its search space: the reconstruction loss doubles as the anomaly signal.

### What it searches

Twelve fixed points per study.

| Setting | Searched |
|---|---|
| Learning rate, L2 penalty | 0.0001-0.003 and 0.00001-0.01, both on a log scale; no L2 on the LSTM, which has no such penalty |
| Dropout | 0.1, 0.3, 0.5 |
| Window (draws) | 4, 12, 20; Transformer 10, 20, 30, 40; TCN 2, 4, 6, 8 |
| Batch size | 16, 32, 64 on Pick3, keno and Joker+; 4, 8, 16 elsewhere (the LSTM 4 only) |
| Early-stopping patience, learning-rate patience | 10-40 by 10; 5-20 by 5 |
| One size per row | 16, 32, 64 units; Transformer width 32, 64, 128 |
| Label smoothing | 0.01-0.1 under the variety aim; fixed under skill, and always on the LSTM and the Autoencoder |
| Graph decay (GNN) | 0.99-0.9999 |

The other sizes, the learning-rate factor (0.5), the epochs (1000) and the years of history (10) are fixed. The TCN's windows are short because its form before 26 December 2026 averaged over its window: on a planted dependency it was blind at 12 draws and saw it at 2 to 8. The present form is not blind at 12; the range has not been widened.

A study from before this search (`DeepLearningTuning.SPACE_STAMP`) is archived and started fresh once, whatever the run asks for. After that a study continues.

### The planted control

A row that reads *counts-only* on real draws may have found nothing, or may be unable to see anything at its settings. The planted control tells the two apart. After the gate, the settings are trained on made-up histories in which each position's next value follows the previous one with probability rho; on a set game's own shape every number of a draw comes back one higher with that probability. The control itself is described in [models](models.md) (*Planted control*).

- **What is trained:** the values the gate writes; when it keeps what is served, this run's best trial.
- **How:** rho 0.5 first, then 0.2 and 0.1 while the control passes (`ladder`). Each strength takes three seeds with a fresh day and a warm-started one, at most 60 epochs a day, and passes when two of three seeds learn (on a set game's own shape a seed also counts when the learning check's second reading passes). `strongest` stops after rho 0.5; `full` adds a fair history, on the positional shapes a cross-position plant and one from five draws back, and on the games with special numbers a plant in those alone. At most 18 trainings with `ladder`.
- **Verdict:** `passed` with the weakest strength seen, or *blind at these settings* when rho 0.5 is not learned. When failed runs could have decided it, the control says it could not be run and gives no verdict.
- **On the record:** `planted_control` describes what is served, `planted_challenger` a best trial that was not written. A control is shown for a row only while the row is served with the settings it ran at.
- It blocks nothing: the gate's decision stands.
- **The shape:** on a set game every row but the LSTM is checked on the game's own number range and history length, main numbers only; Joker+ on its own six digits. The LSTM on a set game is checked on the Pick3 shape, so its pass says nothing about that game. The plant in the special numbers runs on the game's own shape for every row.

By hand, for the served values with their manual overrides:

```bash
python3 -m src.PlantedControl --game pick3 --model unified_lstm_tcn_model --record
```

The result goes to `config/plantedControls.json`. A shortened schedule is not recorded.

### Resuming a run

A run keeps a marker in `data/hyperOptCache/deeplearning-run.json`. The same command after an interruption skips the studies it finished and runs only the trials a study still lacks. A run is defined by its games, models, trials, days, training seconds, gate, aim, loss tolerance, search ranges, study tag and the stamps its studies are started fresh for; other settings start a new run.

- The same `--history-from` stamp resumes a stopped run. A later stamp, or `--fresh`, is a new run: it starts the studies fresh (see *What a rerun continues*).
- A marker whose study was removed since the run began (by the hand tool) forgets the trial numbers it held: that study's trials count from then.

### The aim

The tuner has two scores (`--aim`, the *Aim* field on the Hyperopts page). Both use the learning check's excess loss (`src/LearningCheck.py`): the row's plain cross-entropy on its validation windows minus that of the training frequencies, without label smoothing or L2 on either side.

- **`variety`** (the default): per rebuilt draw, the share of validation windows whose ticket differs from the most common one, minus a penalty once the excess loss passes the tolerance: `(1 − same-ticket share) − max(0, excess − tolerance) / tolerance`. Each tolerance's worth above the tolerance costs one full point. 1 is a different ticket on every window within the tolerance; a fixed ticket scores about 0.
- **`skill`**: minus the mean excess loss. 0 is as good as serving the counts, above 0 better.

Notes:

- `--loss-tolerance` is in absolute nats (0.001-1.0); a game with more numbers may need another value.
- Each aim has its own studies: `<game>-<model_type>-variety` and `<game>-<model_type>-skill`.
- The gate scores the served values and the defaults with the same aim, and the variety rule applies under both.
- The variety aim rewards tickets that follow the input; it does not measure hits.
- Under `skill`, an output that only shrinks the counts toward uniform can score above 0 without reading its input where frequencies drift; `learns_days` on the record is the test for that.
- A rebuilt draw whose learning check has fewer than 20 validation windows is no evidence: it gets no value in the score, and its same-ticket share is left out of the input-blind rule. The rule on repeated tickets across the rebuilt draws still counts it.
- When every scored draw of a trial has fewer than 20 windows (a history as short as cryptomonth's, where nothing is held back), the trial scores minus infinity with the reason *too few validation windows on every day: 0 windows, need 20*, printed per trial. When every trial of the run has it, the gate keeps the served parameters with the same reason. A deep-learning backtest on such a history records it as `result.tuning.reason`.

### Gate

The default reference is `Predictor.py`'s own defaults (`DeepLearningTuning.predictor_defaults`), trained and scored on the same draws with the same budget. The references cost one or two extra full trials per study.

The record `tuningGate["<row> Model"]` adds `aim`, `loss_tolerance`, `train_seconds`, a `lockbox` note, the planted control, and per candidate `variety_mean`, `loss_penalty_mean`, `within_tolerance`, `learns_days`, `hits` (the total of the trial's tickets, each on the draw it was made for when `hits_pairing` is `same draw`), `val_loss_mean` and `excess_mean`. On a set game it also holds the learning check's second reading, `reading_z_mean` and `reading_days` (the days above 3); on a game with special numbers `special_reading_z_mean` and `special_reading_days` say the same of those. Neither the score nor the gate reads them.

Two limits of the score:

- Its standard error is taken over the rebuilt draws, which are warm-started retrains on almost the same history, so the margin is a floor rather than a test. The Student-t widening makes it strict: a paired factor is several times larger at 3 draws than at 80.
- The validation split of each retrain contains the lockbox period; this tuner does not withhold it, and the record says so.

## Shared run machinery (`src/HyperoptRunner.py`)

Every tuner except the ensemble tuner (in-process evaluation) and the deep-learning tuner (its own GPU-serial child) runs its trials through `optimize_study()`:

- Each trial runs in its own forked process; the objective's loaded data is inherited through the fork.
- Trials run in parallel where the tuner allows, each launch gated on measured memory.
- A trial process that dies marks its trial failed; three failures in a row give up on the study, not the run.
- Ctrl+C or `kill` of the coordinator tears down every trial process with its workers.
- Trials left `RUNNING` by a killed run are marked failed at the next start (`fail_stale_running_trials`).
- Design points a stopped run left waiting are marked failed at the next start.
- Where trials are sampled (more trials than the design has points), the sampler runs with `constant_liar` when trials run concurrently.
- Attempts are capped at four times the requested trials.
- An optional deadline per trial (`trial_timeout_seconds`) kills the trial tree and records it as pruned with `timeout`.

## What a rerun continues

Whether a study keeps its earlier trials depends on the row:

| Rows | On a new run |
|---|---|
| Statistical rows, keno step, boosting, RL, quantum | the study starts fresh: its trials are archived and removed first |
| Ensemble | always fresh |
| GARCH, Regime HMM | continues |
| Deep learning | continues; per aim its own study |

A fixed design needs no earlier trial: nothing reads them, and they were scored on another window. The same point's scores on earlier runs stay in the archives. `--continue-history` keeps the trials of the rows that start fresh by themselves; the ensemble tuner has no such flag.

A study that would continue starts fresh by itself when its trials do not fit the run: a setting's scale or list changed, or the study dates from before the fixed design. The gate only lets a trial of the current run be the challenger, whatever the study holds.

The studies live in `db.sqlite3` of the folder a run works in. Each machine has its own: this server's checkout (the weekly chain), the GPU worker, the DL360 and this server's fallback folder. A worker's file is copied once from this server's and never synced afterwards, so the runs of the Hyperopts page and the weekly chain do not see each other's trials (see [operations](operations.md), *Where the studies are*).

Changed search ranges get a study of their own (see *Search ranges* under the Hyperopts page).

### History: continue or start fresh

Every start on the Hyperopts page has one *History* switch, and every tuner takes the same choice on the command line.

- **Continue** (`--continue-history` where the row starts fresh by itself): the study keeps its trials.
- **Start fresh** (`--fresh`): the study's trials are archived and removed before its first trial.
- The page opens on what the row's tuner does by itself.
- What is served (`bestParams_<game>.json`) and the gate's records are never touched.

**The archive** (`src/StudyArchive.py`):

- One file per study, `data/hyperoptArchive/<study>-<UTC stamp>.json.gz`, beside the `db.sqlite3` the run works in. It holds the study's attributes and directions, and per trial its number, state, value, parameters, distributions, times, attributes and intermediate values.
- The file is written under a temporary name, read back, compared and moved into place. Only then is the study deleted.
- The study is looked at again right before the delete: when a trial was added or finished while the file was written, the file is discarded and nothing is deleted.
- A fresh start whose archive fails stops that study and removes nothing; a run asked to start fresh never continues on the old trials. In the tuning chain that row is not tuned that time.
- Every run of a row that starts fresh leaves an archive. Nothing removes old ones; the estimate is about 3 MB per tuning weekend, after a first one of about 50 MB.
- A study without trials is removed without a file.
- The folder carries its own `.gitignore`: the archives stay on the machine and out of git.
- An archive can be read (`StudyArchive.read_archive`). No command loads one back into a study.

**A stamp per row.** Each machine has its own studies, so a fresh start from the page is a stamp on the row: `config/hyperoptFresh.json` on this server, key `<tuner>/<row>/<game>/<aim>/<tag>`, with `at` (a UTC stamp such as `20261222T101500Z`), `by`, `hyperopt` and `before` (the entry it replaced).

- The run receives the stamp as `--history-from <stamp>`, and every later run of the row receives it again.
- The weekly chain's tuners read the file themselves; the chain's commands carry no flag.
- A study started fresh carries its stamp as the user attribute `historyFrom`. A tuner that opens a study of a stamped row archives and removes it when the study lacks the stamp or carries an older one; a study with the stamp or a later one continues. The row's study is therefore started fresh once on each machine, the first time it is opened there after the stamp.
- A fresh start of all three quantum rows is one stamp for the three; a row started fresh on its own afterwards has its own (`--history-from <stamp>,<row>,<stamp>`).
- A fresh start that still waits in the queue does not count for the weekly chain: until the run has started, the chain acts on the stamp it replaced.
- Cancelling a queued fresh start withdraws its stamp and puts the replaced one back. When a run queued behind it already carries the stamp, the stamp stays and the answer names that run; the stamp is withdrawn when that run is cancelled too.
- A fresh start that stopped or failed before its tuner opened the study keeps its stamp: the next run of the row starts the study fresh.
- The audit entry `hyperopt.started` records `history fresh <stamp>` or `history continue`. A run's drawer shows per study *Started fresh: N earlier trials archived and removed*.

**After a fresh start:**

- the trials are the same design points as before, so nothing is searched blindly;
- the boosting tuner no longer knows which configurations ran out of time;
- the deep-learning pruner waits for its startup trials again;
- the gate is unaffected: it compares the run's own trials with re-scored references.

The hand tool that archives and removes studies outside a run is in [operations](operations.md) (*Archiving studies by hand*).

## The weekly tuning chain

The server's scheduler (`jobs.js`) starts the chain when Saturday's lottery run finishes, as seven jobs in order. The retrain (`trainMetaLearner`) runs every Saturday. The six tuning jobs run **every four weeks**, on the Saturdays of the ISO weeks divisible by four (`TUNING_EVERY`):

| Tuning Saturday | Weeks since the one before |
|---|---|
| 26 December 2026 | the first |
| 30 January 2027 | 5 (2026 has 53 ISO weeks) |
| 27 February 2027 | 4 |

A longer rhythm gives each decision more new draws to stand on. *Run now* on the Jobs page starts a tuner in any week.

| Job | Command | Log |
|---|---|---|
| `hyperoptStatistics` | `HyperoptStatistics.py` | `log/hyperoptStatistics.log` |
| `hyperoptBoost` | `HyperoptBoost.py` | `log/hyperoptBoost.log` |
| `hyperoptRLTicket` | `HyperoptRLTicket.py` | `log/hyperoptRLTicket.log` |
| `hyperoptEnsemble` | `HyperoptEnsemble.py` | `log/hyperoptEnsemble.log` |
| `hyperoptQuantum` | `HyperoptQuantum.py` | `log/hyperoptQuantum.log` |
| `trainMetaLearner` | `TrainMetaLearner.py` | `log/TrainMetaLearner.log` |
| `kenoSubsetTuning` | `HyperoptStatistics.py -g keno -s KenoSubsetTuning` | `log/kenoSubsetTuning.log` |

- The quantum tuner runs before the retrain, so the quantum artifacts are trained on freshly tuned parameters and the score table is collected once.
- The retrain stays weekly: Sunday's feature control reads the table it caches and accepts it at most seven draws behind the data.
- The keno step runs after the retrain, so it scores the artifacts that are served.
- Every job uses the same gate and the variety line from `config/tuning.json`.
- The deep-learning tuner is not in the chain.
- `runHyperopt.sh` runs the same order by hand, as a fallback; it first waits up to 6 hours for `process.lock`. It leaves the tuners out by the same week rule; `TUNERS=1` runs them in any week, `TUNERS=0` never.
- A tuner started by hand from a terminal logs to that terminal.

The schedule, the queue and the Jobs page are in [operations](operations.md).

## The Hyperopts page

**Admin › Models › Hyperopts** (`/app/admin/hyperopts`, `hyperopts.js`, administrators only) starts any of the six tuners for one game by hand.

| Tuner | Choice | Games | Form defaults |
|---|---|---|---|
| Deep learning | one model type | lottery | 12 trials, 5 draws (variety) or 3 (skill), 240 s training, prune after 2, trial limit 7200 s, gate margin 1 SE, aim, loss tolerance |
| Statistics | one strategy | lottery, markets and the two month games | the row's trials and the game's window, trial limit 1200 s, margin 1 SE |
| Boosting | one strategy | lottery | 8 trials, 90 draws, trial limit 1200 s, margin 1 SE |
| Ensemble | the row | lottery | 16384 evaluations, 120 days, margin 1 SE |
| Quantum | one row or all three | lottery, crypto, shares | 4 trials, 300 days, limit 1800 s a fit, margin 2.5 SE |
| RL | the game decides the row | lottery except Joker+, and markets | 4 trials (RL Ticket) or 3 (RL Position), 40 days (80 on keno and Pick3), margin 1 SE |

Trials and draws are the tuner's own numbers for the row, game and aim until another number is typed; a number left alone is not passed to the tuner. Every form also has the variety line (50-100%, the setting by default) and *History* (*Continue* or *Start fresh*, open on what the row's tuner does by itself: see *What a rerun continues*). *Run again* repeats a run's settings with *History* on the tuner's own choice. The page offers a strategy only on the games it applies to.

### Search ranges

Every form but the ensemble tuner's has a folded *Search ranges* block: every number the chosen row searches on the chosen game, with the tuner's own minimum and maximum filled in, and every list it picks from. The ensemble tuner searches which rows to include, not numbers, and the keno sub-selection step has no block either. The quantum form on *all three rows* lists the three rows' numbers together; the RL form lists the RL Ticket numbers on a lottery game and the RL Position numbers on a market game.

- A changed minimum or maximum holds for that run only (`--ranges key,minimum,maximum,...`, `src/SearchRanges.py`). The kind of number, its step and a log scale stay the tuner's own.
- A setting the tuner picks from a list, such as `lstm_units` from 16, 32 and 64, shows its values with a tick each. Unticking values holds the run to the ticked ones (`--choices key,how many,values,...`); a value outside the tuner's list cannot be added. A list of one value is not shown.
- A setting the default search holds at one value is listed as *fixed at* that value. *Open* gives a number a minimum and a maximum for this run. A fixed list is opened on the command line: `python3 <tuner>.py -g <game> --save false --study-tag mine --choices name,2,first,second`. A statistical row with one trial gets 4 when a range is opened.
- *Remember for this row* keeps the run's changed ranges for that tuner, row and game (`config/searchRanges.json`). A new run of that row opens with them; *Run again* opens with the ranges of the run it repeats. A run started with the tick on and nothing changed removes them, and *Reset to the tuner's own* clears the form. A run uses only the ranges on its own form.
- The weekly chain keeps the tuner's own ranges, remembered ranges or not.
- The gate scores the served values and the defaults as they are, also when they lie outside the changed range or the ticked values.
- A value outside the tuner's own range is untested: a trial may fail or run into its time limit.

**Study.** Trials found in one box would steer the search in another, so changed ranges never share a study with the tuner's own:

| The run | Study on the worker |
|---|---|
| ranges unchanged | the row's own study on that worker |
| ranges changed | the row's study name with `-r<hash>`: one study per set of ranges, kept or started fresh by the same rule as the row's own (*What a rerun continues*) |
| *Run again* on a run that started a study of its own before 22 December 2026 | that study (`-n<start time>`), by the same rule |

- A fresh start with changed ranges empties the study of those ranges only. The row's own study, the one the weekly chain uses, keeps its trials. The same holds for *Run again* on a `-n<start time>` run.
- A list held to other values cannot share a study: Optuna refuses a list whose choices changed inside one study.
- For the deep-learning tuner the ranges and the study are also part of what makes two runs the same run: a stopped run resumes only with the same ones.

`hyperoptSpaces.json` is the list the form is built from: per tuner, row and game the settings with their kind, minimum, maximum, step and log scale. It is read from the tuners' objectives (`python3 -m src.SearchRanges --write`, nothing is fitted) and a test fails when it no longer matches them, so it is regenerated after a range changes in a tuner.

### Where a run goes

- Deep learning runs on the GPU worker; without one the start is refused (503).
- The other tuners run on the DL360 when it is configured, and move to this server when it cannot be reached; without a DL360 entry they run on this server directly.
- The budget is every trial plus the gate's two references at the trial limit (three times that for the quantum tuner's three fits), plus an hour, plus half an hour on the DL360. A deep-learning run adds the planted control: 18 trainings of the training limit plus a minute. The ensemble and RL tuners have six hours; two weeks is the most.
- The tuner runs with `-s false` (no commit, no push) and `--result-file`.

The machines, lanes, copies and power handling are in [operations](operations.md).

### Files and statuses

- `config/hyperopts/<id>.json`: the run's record.
- `config/hyperopts/<id>.result.json`: the tuner's result file, refreshed while it runs.
- `config/hyperopts/<id>.served.json`: the served `bestParams_<game>.json` as it was at the start.
- `log/hyperopts/<id>.log`: the tuner's output.

Statuses: queued, running, done, failed, out of time, stopped, lost, cancelled, ended. The list shows the newest 100 runs; its last column, *Requested*, is the time of the request.

The result file (`src/TuningResult.py`) holds per study: `tuner`, `game`, `row`, `status`, `wanted`, `days`, `progress` (trials done), `current` (what is scored now), `decision`, `reason`, `summary`, `params` (the values the decision would write, with the keys the tuner derives from them), `remove` (keys it would remove), `modelScores`, `rows`, `record` (the gate record), `challengerParams` and, when the run started the study fresh, `history` (`from`, `archivedTrials`, `archive`). A game a tuner cannot tune is recorded as *skipped* with its reason. A run with several studies shows and applies each on its own.

### Record only, and Apply

Nothing a run finds is served by itself. The page shows each study's progress, the gate's verdict and the values it would write next to the served ones. *Apply* writes them into `bestParams_<game>.json` on this server; the next pipeline run serves them.

- **Apply the gate's result:** the values, removed keys, `modelScores` and gate records of the decision.
- **Apply this run's best:** the challenger trial against the gate; its record then reads *applied by hand against the gate's verdict* with decision `replaced`. Not offered when the gate already replaced.
- A deep-learning row whose served settings change trains once from new weights on the next run, as after a manual value; that run takes longer. The LSTM study covers both LSTM rows (`labelSmoothing` only `LSTM Smoothed Model`). A value that stays the same, or that a manual value hides, retrains nothing.
- Every applied record is stamped `applied` (by, at, what, hyperopt).
- The planted control of a deep-learning study is applied with the values only when it ran at exactly those settings; otherwise the record says it was not run.
- Apply is refused when the study is not done, has nothing to write, was already applied, or a job holds `process.lock`.
- When a value it would replace changed since the run started, Apply asks first (`anyway`).

### Routes

| Route | Does | Audit |
|---|---|---|
| `GET /api/admin/hyperopts` | the list, forms and setting; with `?view=planted` the planted controls of every game | |
| `GET /api/admin/hyperopts/space` | the settings a row searches on a game (`tuner`, `game`, `model`), with the row's remembered ranges | |
| `GET /api/admin/hyperopts/:id` | one run with its studies | |
| `GET /api/admin/hyperopts/:id/log` | the last 64 KB of the log | |
| `POST /api/admin/hyperopts/start` | start a run | `hyperopt.started` |
| `POST /api/admin/hyperopts/:id/cancel` | cancel a queued run or stop a running one | `hyperopt.cancelled` |
| `POST /api/admin/hyperopts/:id/apply` | apply (`what`: `gate` or `challenger`, `study`, `anyway`) | `hyperopt.applied` |
| `POST /api/admin/hyperopts/:id/delete` | delete a run | `hyperopt.deleted` |
| `POST /api/admin/hyperopts/settings` | the variety line | `hyperopt.settings` |

A stopped run's finished trials stay in the study. A deep-learning run resumes with the same settings and *History* on *Continue*. The other tuners score their whole design again on every run, so the trials of a stopped run stay only until the row's next run. A start that still sends the fields of before 22 December 2026 removes nothing: `fresh: true` is ignored and `newStudy` is refused with a pointer to *History*.

### Deleting a run

*Delete* removes a run's record, result, served snapshot and log. It is refused while the run is queued or running (stop or cancel it first). It does not remove the run's trials from the study on the worker (a run that starts the study fresh, or `src/StudyArchive.py`, does), and values applied from it stay in `bestParams_<game>.json`.

Tests: `node test/hyperopts.test.js`, `python3 -m src.TuningResult`, `python3 -m src.StudyArchive --self-check`.

## Parameters page and manual overrides

**Admin › Models › Parameters** (`/app/admin/parameters?game=`, `params.js`, administrators only) shows every setting in a game's `bestParams_<game>.json`, one folding card per model.

- Each key goes to the card of the model whose code reads it (`FAMILIES`; an exact key first, then the longest matching prefix).
- A key no family claims is shown under *Not assigned*; keys nothing reads on that game under *Stored but not read* (the list is on [models](models.md#defaults)). Such a key takes no manual value.
- Each card shows its switch, the last tuning-gate decision, its variant rows and its settings, each setting with a "?" help text (`web/src/pages/admin/paramHelp.ts`).
- A key missing from the file is *not set*: the model uses the default in its code, which the page does not repeat.
- Every deep-learning row reads its own `<prefix>_yearsOfHistory` (`Predictor.rowYearsOfHistory`); the LSTM rows read the bare `yearsOfHistory`, which is also the fallback of a row without its own key.

### Manual overrides

From a card, an administrator can set a manual value for a setting in the file, a model's switch, a shared setting (`yearsOfHistory`, `memoriseWindowDraws`, `useMemoriseRows`) or a row's sample temperature.

- A manual value wins over the tuners from the game's next predictor run until it is removed there (*Remove*).
- The values are kept in `config/paramOverrides.json` (gitignored, written only by the server), never in `bestParams_<game>.json`. The tuners keep writing their file underneath; removing a manual value puts the tuned value back.
- A value must be of the setting's kind (whole number, number, true/false or word), not below 0. For a number the kind is what the tuners' search ranges say (`hyperoptSpaces.json`, any game), and what the stored value looks like only for a setting they do not list: a fraction stored as 1.0 takes 0.85. A temperature must be above 0. Lists and objects are not editable.
- Routes: `GET /api/admin/parameters/:game`, `POST /api/admin/parameters/:game/override` (audit `params.override`), `POST /api/admin/parameters/:game/release` (audit `params.released`).

Where overrides apply:

- `Predictor.py` applies them wherever it reads the file (`src/ParamOverrides.py`) and labels each row that runs on a manual value, and its sampled and memorise twins, with `"manual": [keys]` in the day file.
- `TrainMetaLearner.py` applies them too: the meta-learners are trained on the base rows the daily run serves. Each artifact and `meta_learner_metrics.json` record the manual values under `manualOverrides`, and a manual value of a base row changes the cached score table's key, so the table is recollected.
- The tuners and the controls read the tuned file. A manual value is an experiment on the served rows, not a new tuned value.
- `HyperoptQuantum.py` shares the cached table but scores the tuned values, so while a base row has a manual value the trainer and the quantum tuner each recollect the table.

### Fresh retrain

Setting or removing a manual value of a deep-learning row (or the shared `yearsOfHistory`, for the rows that read it) asks that row to train once from new weights (`fresh` in the overrides file). The predictor honours the request on the row's next successful training and records it in `data/models/fresh-<game>.json`; that run takes longer than usual. Statistical and boosting rows refit every run anyway.

Tests: `node test/params.test.js`, `python3 -m src.ParamOverrides`.

## Backtests from the admin pages

**Admin › Models › Backtests** (`/app/admin/backtests`, `backtests.js`), and the *Backtest* link on a model's card on Parameters, start a backtest of one model on one game over the newest N draws, with the served values (the tuned file plus the manual values) or the tuned values alone.

The backtest is the tuner's own evaluation: `RunBacktest.py` drives the row's tuner objective with a fixed trial that answers every setting with the chosen values, and the gate's default where the file has none. Its score is therefore the gate's score, comparable with the gate record when the window has the same size. A boosting row shares its fits as the gate does (one for every 18 draws over 90, never fewer than 7), while the served row is fitted every day; a backtest from before 28 December 2026 was fitted every 7 draws whatever its window. The record holds `refitEvery` and `ticket`. The lockbox draws are backtested but never scored or shown.

| Rows | Games | Draws (default / max) | Runs on |
|---|---|---|---|
| Statistical | lottery; the four that run there also on the markets and the month games | 90 / 1000 | DL360 when configured, else this server |
| GARCH, Regime HMM | the four market games and the two month games | 90 / 1000 | DL360 when configured, else this server |
| Six boosting rows | lottery | 90 / 1000 | DL360 when configured, else this server |
| Seven deep-learning rows | lottery | 3 / 1000 | GPU worker |

Not covered: the quantum rows, the ensembles, the meta-learners, the RL rows and the deep-learning rows on the markets. The rows excluded on the positional games are the tuners' own.

```bash
python3 RunBacktest.py --rows        # the rows and games covered, as JSON
python3 RunBacktest.py --gpu-rows    # the rows that run on the GPU worker, as JSON
```

`RunBacktest.py --id <id> [--budget SECONDS]` is what the server runs; it is not started by hand.

### How it runs

- The server writes the request to `config/backtests/<id>.json` (gitignored) with status `queued`; the script rewrites it with its progress and result: `running`, then `done`, `failed`, `out of time` or `stopped`.
- **On this server:** the request queues the scheduler's `backtest` job. That job is never scheduled and cannot be *Run now*; several can wait, and every scheduled job goes before a queued backtest (`pickNext`). A backtest starts only with at least 15 minutes before the next scheduled run and gets a `--budget` that ends it 10 minutes before that run, at most 3 hours (`backtestBudget`). It holds `process.lock` and shows under Jobs & services.
- **On a worker:** the request goes to the worker's own queue, beside the schedule and without this server's `process.lock`. Without a GPU worker a deep-learning backtest is refused (503).
- A backtest that runs out of time keeps no score: try fewer draws.
- The Backtests page reads the record every 5 seconds; *Stop* ends the run and the record says *stopped*.
- The finished record holds the score (mean over the scored draws minus one standard error), every scored draw's hits (and profit where the game pays; a deep-learning record also keeps each draw's ticket and drawn numbers, below), the values it ran with, the manual ones among them, and the gate's own scores for the row.

### Trying other values

*Try other values* on a model's card on Parameters opens the same form with the model's settings as fields. A changed field is sent as a tried value and is used for that one backtest only, laid over the served values. Nothing that is served changes.

- Only the model's own settings can be tried, each checked as a manual value is: of the setting's kind, a number not below 0. A setting the file does not hold cannot be tried.
- The record keeps the tried values with what was served in their place. A tried setting the model never read is marked: it changed nothing.
- *Serve these values* on a finished try turns every tried value into a manual value (`config/paramOverrides.json`): used from the game's next run, and winning over the tuners until removed on Parameters. All values are checked before the first is set.
- A try is one evaluation on past draws that were also used to pick it. Compare its score with the served values' score on the same number of draws. A small difference is not shown: that is no proof of a difference, and no proof that there is none.

### The deep-learning rows

LSTM, TCN, the two Unified rows, Transformer, GNN and Autoencoder are backtested with the deep-learning tuner's evaluation: every backtested draw is a retrain on the history before it with the 240 s training budget, in a spawned child. The score is the tuner's *skill* score: minus the mean excess loss over the counts (`DeepLearningTuning.day_score`), with its standard error over the draws and the learning check's verdict per draw. The settings come from the tuner's search space (`HyperoptDeepLearning.suggest_model_params`), answered with the served or tuned values and `Predictor.py`'s default where the file has none. Each retrain's history, and its validation split where it has one, still contains the lockbox period, and the result says so.

A backtest starts from fresh weights: the first draw trains from a new initialisation and each later draw continues from the one before. The served row continues from its stored weights day after day, so it has had more training, above all at a validation share of 0. The record says so (`result.tuning.weights`).

**The tickets.** Beside the score the record keeps what each retrain's ticket did on the draw it was made for (`src/BacktestBook.py`), per draw and in total. None of it is in the score:

- **Profit** in euro on keno, pick3 and Joker+, as the tuner books a ticket (`BacktestBook.unit_total`, on the payout tables in `Helpers`): keno's subsets of 5 to 10 numbers are the bets, pick3 plays its four bet types on one ticket.
- **Numbers matched** of the numbers played, main numbers only: the numbers in common (pick3: a digit counts whichever its place, unlike the digits in place of the pages and the report), and for Joker+ the leading plus the trailing run. A number played twice counts once, and a number that cannot be drawn is not a number played. On keno these are the 20-number row's; the profit is that of its subsets.
- **What fair draws give the same tickets:** the expected count, and the exact chance of matching at least as many (`src/RowChance.py`). It is one run among many: no proof on its own.
- The ticket and the drawn numbers of every draw.

The retrain of a draw is fitted on the draws before it, so its ticket is set against that draw: as many tickets as draws. The tuner totals a trial's tickets the same way (`BacktestBook.unit_total`), and a record or trial on this pairing says so (`hits_pairing`: `same draw`). One without it holds an older total, each ticket against the draw after its own; the two kinds are not compared. Lockbox draws are left out of the lines and of the totals.

A backtest trains with the row's own validation share ([models](models.md), Validation share), served or tried. At 0 no draw is held back, so no draw has an excess loss and the backtest has no loss score: the page shows the tickets' profit, or the numbers matched on a game without payouts, in its place. Each draw's line still carries the row's verdict on its training draws, marked `(training draws)`, and that verdict is never part of the score. A run at another share than 0.2 reads its loss on other draws, so its loss does not compare with a run at another share.

A deep-learning backtest has no draw limit of its own (the limit of every row, 1000). A draw takes about four minutes, and the GPU worker runs one backtest at a time.

#### The reference of a try

A try on a deep-learning row is read against a backtest of the served values over the same draws:

- Starting a try looks for such a run: the same row, game and number of draws, waiting, running, or finished on today's data with the values that are served now. When there is none, one is queued in front of the try, so the first try of a day takes about twice the time and the next ones share its reference.
- A finished reference no longer counts once a draw came in (the newest file of `data/trainingData/<game>`) or a served value of the row changed.
- A repeat ([Run again](#run-again)) is never taken as the reference of a new try: it walks the draws of its first run and belongs to that run's group.
- Nothing is reused in part. Within a run each draw's retrain starts from the weights of the draw before it, so a run of another length, or one ending on another draw, is not the same draws.
- The page compares the two only when both ran the same draws and differ in the tried values alone; otherwise it says why not.
- Two things are compared, each as the try's figure minus the reference's per draw, with its standard error: the loss score where both runs have one, and the tickets (the profit where the game pays, else the numbers matched). A try without a loss score is read on its tickets alone. Records that hold only a total are set side by side without a difference per draw.
- Each side is one run. The difference per draw cancels what the draws have in common, not the chance in a retrain: a small difference is not proof. On a game that pays, one prize can decide the profit of a short run.

#### Run again

A deep-learning retrain starts from a random initialisation and trains against the clock, so two runs of the same values on the same draws differ. *Run again* repeats a finished deep-learning backtest, 1 to 5 times in one request, to show that spread. The statistical, market and boosting rows are seeded: a repeat on the same draws gives the same number, so it is refused for them.

- **The same draws.** A repeat is pinned: its record carries `through`, the newest draw the first run walked. That is the first run's `result.through`. An older record has no such field: its newest draw is known only when it holds a day line for every draw it walked, so not when lockbox draws were left out of the lines. *Run again* is then refused: start a new backtest. `RunBacktest.py` runs a pinned record on a copy of the game's training data cut at that date (`src/BacktestPin.py`: `data/hyperOptCache/pinned/<game>`, made where the run runs and removed when it ends), so the run walks the same draws whatever came in since. A run that cannot walk exactly those draws fails with the reason.
- **The same data.** The cut guards against draws that came in since, not against a row below the pin that was rewritten: a draw's numbers corrected in place, a row removed from or added to the history the retrains learn from. So every deep-learning result carries `result.dataSha256`, the fingerprint of the training data up to its newest draw: the sha256 over the name and bytes of every file as the cut copy holds them, taken before training. A repeat carries its group's fingerprint (`replay.dataSha256`: that of the oldest counted run that holds one) and compares it with that of its own cut copy before the first retrain. Other data fails with the reason instead of counting as the same draws: start a new backtest. Rows dated after the pin do not change the fingerprint; a file rewritten with the same numbers in other bytes (line endings, the header) does.
- **A first run without a fingerprint.** A first run written before 18 December 2026 holds none. *Run again* then queues one repeat, unchecked, and takes no other request on that side until it has finished: more than one run, or a request while it waits or runs, is refused with the reason (*The first run has no data fingerprint: it is repeated once first, and that repeat's data becomes the reference. Ask again for more once it has finished.*). The same holds for the served values when their first run holds none; the words then begin *The served values' first run*. The unchecked repeat says so in its result (`result.dataChecked` false) and carries the fingerprint of its own cut copy. From then on that fingerprint is the group's: later repeats are checked against it, their record names where it was taken (`replay.dataSha256From`), and a mismatch fails with words that name that repeat and its day. A finished run whose own fingerprint differs from its group's read another history and is left out of the figures as `other data`. The page says *The first run has no data fingerprint: the history may have changed since.* in the Repeats section and when a group's values are served (for the served values' side: *The served values' first run has no data fingerprint: …*), and shows a grey chip *no data fingerprint* on the group's line. The backtest guide marks such a group's line `dataNotChecked`, with one sentence saying that its spread and differences are not retrain chance alone.
- **The same values.** The record carries `replay`: the values the repeated run ran with and which of them came from the code default, copied by the server from that run's record, never from the request. They are laid over what is served on the day of the repeat; the tried values are inside them and are not laid over again. A value taken from a code default is left out, so the default applies again, as long as today's default still gives the recorded value. When the default moved since (the code table was edited, or the served value it is derived from changed), the recorded value is set instead: a moved default is replayed, not refused, and the repeat's own `fromDefault` no longer lists that setting. The record keeps the first run's tried values, so *Serve these values* works from any run of the group. A repeat that would train with other values fails before its first retrain and names them: a setting the row reads now and did not then, one it no longer reads, other keno subset sizes.
- **The reference.** The reference of a try is a random retrain as well, so by default every repeat of a try queues a repeat of the reference in front of it: reference 1, try 1, reference 2, try 2. The two alternate, so a batch stopped halfway leaves the reference at most one run ahead, and both sides train at the same hours (training is against the clock, so a busy GPU hour counts). The reference that is repeated is the group's, not that of the run *Run again* was pressed on: the oldest finished run of the served values that the group's comparison counts (the same draws, values that differ in the tried ones alone). The outcome is the same from every run of a group. The reference runs are those of the reference's own group: the first reference run and its repeats. When the first reference run is deleted, its remaining repeats still count and are still repeated. Tries that share a reference also share its repeats, so the reference side can hold more runs than the try. A try can stand on other draws than its reference: a draw came in between the two runs, as happens to the later tries of a batch that share one reference. No reference run is then on the try's draws, and *Run again* runs the reference's values on them: the oldest finished reference run whose values differ from the try's in the tried ones alone is replayed on the try's pin, with the try group's fingerprint of the data, in front of each repeat. These runs join the reference's group, where they are listed as `other draws` and stay out of its own figures; the try's comparison counts them, because it takes every finished run of the reference's group on the try's draws. The answer says that this was queued. With `withReference: false`, or when no reference run can be repeated, no reference is queued: the new runs name the oldest finished reference run on their draws when there is one, and the answer says what they are read against. When the reference's group holds no finished run whose values fit and none waits, the answer says that a reference needs a new backtest. A run that is itself left out of its group's figures keeps its own reference. A repeat of a served-values run has no reference.
- **The group.** Every repeat names the group's first run (`rerunOf`); a repeat of a repeat names the same one. The list shows the newest 100 backtests; a run and its repeats count as one and stand where the newest of them stands, the runs under the group's head (`groupHead`): the first run, or the oldest remaining run when the first is deleted. A run counts in the figures when it is done on the same draw dates and with the same values as the oldest finished run; any other is listed with the reason: its status when it is not done (`queued`, `running`, `failed`, `stopped`, `cancelled`, `out of time`, `ended`), `no result`, `other draws`, `other values` or `other data` (its own fingerprint is not the group's).
- **The figures.** Over the runs that count, for the score, the tickets' result (profit, or numbers matched) and the numbers matched: the number of runs, the mean, the standard error between runs, the lowest and the highest. A record that does not hold a figure is left out of that figure only: a run at validation share 0 has no score, and a total that sets each ticket a draw late is not on the footing of the others.
- **Against the served values.** Pooled, not paired: the mean of the try's runs minus the mean of the reference group's runs on the same draws that differ in the tried values alone. Above 0, the try is higher. With two runs or more on both sides the difference has a standard error, `se = sqrt(se_try² + se_ref²)`; the two sides are not assumed to spread alike.
- **The bar.** What the difference has to exceed: `t × se`, with Student's two-sided 95% value `t` at the Welch-Satterthwaite degrees of freedom, `se⁴ / (se_try⁴ / (n_try − 1) + se_ref⁴ / (n_ref − 1))`, rounded down to a whole number of at least 1. Rounding down is the safe side: a higher bar. Three runs a side give at most 4 degrees of freedom, `t` 2.78, when both sides spread alike; fewer runs on a side, or sides that differ in spread, give fewer, so a higher bar. When one side has more than twice the runs of the other, the degrees of freedom are the smaller side's own, its runs minus 1 (3 runs against 11: 2, `t` 4.30): the Welch-Satterthwaite value is too low a bar there, cleared in 6.2% of simulated cases without a true difference at 3 runs against 11 with the same spread on both sides. There is no bar with one run on a side, nor when neither side shows any spread between its runs (`se` is 0: any difference would clear it); the answer names the case (`kind`, `note`). The bar assumes a figure that is roughly bell-shaped between runs; a profit that hangs on single prizes is not.
- **The reading.** A difference with a bar gets one word from the server (`verdict`), which the pages show as it is: *above its bar*, the only coloured chip; *below its bar: not shown*; or *too few runs to tell* with fewer than three counted runs on a side, whatever the bar says (`clears` stays the plain arithmetic). Below its bar means that these runs on these draws do not show a difference. It is not proof that there is none: a verdict of no difference needs as much proof as a difference, and a handful of runs gives neither. Without a bar the note stands in the verdict's place: *one run a side*, *one reference run*, *one try run*, *no spread between the runs*. Simulated without a true difference, on bell-shaped figures whose spread is the same on both sides or up to ten times apart, *above its bar* shows in 2.5 to 5.6% of cases with 3 runs against 3, 3 against 5 and 5 against 5, and in 0.1 to 4.8% with 3 against 11; with two runs on one side the bar alone is cleared in up to about 8%, which is why the verdict waits for three.
- **What the spread measures.** The spread between runs is the chance in a retrain on these draws: the random initialisation and the training against the clock. It does not measure the chance in the draws: every run walks the same draws, so the figures say nothing about other draws, and the standard error over the draws and the caution about single prizes stay. The first run counts in the mean, and it is the run that made the try worth repeating: after a pick among several tries the mean leans its way, and the repeats alone are the clean check. More tries on the same draws remain more selection on chance: a repeat checks one candidate, it does not rescue the best of many.
- A repeat takes as long as the first run, and the GPU worker runs them one after the other; the answer gives the total.

### Proposals from a language model

*Ask a language model* on the Backtests page (`backtestGuide.js`) helps to choose the next tries of a deep-learning row. A search by Optuna needs many trials before it steers, and each trial is hours of retrains; a language model starts from what is known about small networks on little data and reads every figure of the runs so far. Two ways to get the answer, chosen under *Who answers*:

- **A model of the administrator's choice.** No model is called from the server: the administrator copies the prompt to a model and pastes its answer back.
- **A local model.** One of the models the llama.cpp server on the DL360 serves answers the same prompt. Nothing leaves the network.

1. **The prompt.** Built for one row on one game: how a test runs and is scored, the row's settings as served with the tuner's own range for each, and the finished backtests of the row (the newest 30; a run and its repeats are one line, with the number of runs, the means and the standard error between runs; a figure that rests on fewer runs than the line says so, `figuresOnFewerRuns`). Each run is described by the settings it ran with that differ from what is served now, with its score, its tickets and what they did on the draws, whether it was input-blind, and its differences against the served values on the same draws; a pooled difference carries its reading in the server's words (`reading`: the verdict, else the note). The prompt calls a difference under about twice its standard error not shown, never proof that there is none. The prompt states that the draws test as fair and that the aim is variety within the loss tolerance, not skill.
2. **The answer.** Pasted back and checked before anything is queued. Only `{"proposals": [{"reason", "values"}]}` is read from it, at most 8 proposals; the rest of the text is ignored.
3. **The proposals.** Each is checked as a try is. A value that is already served is left out. A proposal cannot be queued when a value is the wrong kind, is not a setting of the row, changes nothing, or repeats an earlier proposal of the same answer. A value outside the tuner's range and a repeat of a finished backtest are said, not refused.

**A local model** is asked in the background, one question at a time. The DL360 is switched on first (5 to 10 minutes), then the model is loaded, reads the prompt and thinks: a quarter of an hour or more on that machine. The dialog shows the wait and can be closed; the answer is kept and shown when the dialog is opened again. Its proposals arrive checked as a pasted answer's are, and nothing is queued before the administrator ticks them.

- While the model answers, the server tells the DL360 every 4 minutes that work goes on (`worker/power.sh busy`): a long answer writes nothing the machine's idle-off looks at.
- A question is refused while the Council rows run or wait: they use the same llama.cpp server.
- The wait ends after an hour without an answer, or with *Stop waiting*.
- A restart of the server during a question ends it: ask again.

The ticked proposals are queued as tries on the same number of draws, so they share one reference. Each keeps the proposal's reason on its record and is marked as proposed by a language model. Nothing is served: a result is served from its own line, as any try.

The limits are those of every try: each is one run on draws that were also used to pick it, and more tries on the same draws means more selection on chance. Repeat a result before serving it (*Run again*).

### The Backtests page

The page shows figures, states and what an action costs. Every explanation sits behind a *?*: beside the page title, a dialog's title, a field's name and a drawer section's title, most with a link to this page.

The list:

- **Under the title:** where a backtest can run, as chips. The GPU worker and the DL360 each show what runs and waits there, or *not set up* with what follows: without a GPU worker the deep-learning rows and *Ask a language model* cannot start; without a DL360 its rows run on this server. This server shows how long a backtest starting now may take, or that it waits for the next scheduled run; it is named only without a DL360, or while a backtest still runs or waits in its queue.
- **A row:** the model, which opens the drawer, with one line of grey chips: a try and its number of values, *values served* once they are (on a group's head: once the values of any run of the group are), *tuned only* or the number of manual values, *reference*, *repeat*, *LLM* for a proposal of a language model, and the worker. Then the status, the result in one line, and *Requested*, the time of the request.
- **The result:** the headline figure with its kind, the difference with the served values as one chip, and *input-blind* when the gate's rule calls the row so (`DeepLearningTuning.variety`). The headline is, on a deep-learning row, the skill (above 0 is better than the counts), or without a loss score the profit or the numbers matched; on the other rows the gate's bound (hits, slot hits, log score, capped profit per bet).
- **The chip of one run:** the difference a draw with its standard error over the draws and its unit: *vs served +0.0012 ± 0.0004* on the score, *vs served +3.00 ± 3.10 EUR a draw* or *… matched a draw* without a loss score, *vs served +84 EUR in total* for a record without a figure per draw.
- **A group:** the repeats of a run are folded under its head. A button on the head's line (*3 runs*, *3 runs, 1 left out*, or *2 of 3 done* while some wait or run) unfolds them; a group of one run has no button. Once two runs count, the head's line leads with the mean, the standard error between runs and the number of runs.
- **The chip of a group:** the pooled difference with its standard error, both numbers of runs and the server's verdict: *vs served +0.0010 ± 0.0004 · 3 against 3 runs · below its bar: not shown*. Only *above its bar* is coloured; *below its bar: not shown* and *too few runs to tell* are grey. Without a bar the chip has no ± and names the case (*vs served +0.0010 · one reference run*). When the two sides do not both hold the leading figure, the chip is on the first figure they do, with its word (*profit*, *matched*). Without a comparison a dashed chip gives the reason (*vs served: waiting for a reference run*).
- **Buttons:** *Run again* on a finished deep-learning backtest, *Stop* or *Cancel*, *Delete*.

*Run again* asks for the number of runs (1 to 5) and whether the served values are repeated as often (ticked by default). The tick is offered when the group has a finished reference run that counts, the same from every run of the group; for a run without a group, when its own reference is done on the same draws. It is also offered when the served values ran on other draws (a draw came in between the two runs): ticked, they are run on these draws. Unticked, every repeat is read against the oldest finished run of the served values on these draws, when there is one. When a try's served values cannot be repeated, the dialog says why in place of the tick: *The served values are not repeated (…): the repeats have no reference run to be read against.* It states the draws, the time from the record's own duration (twice that with the tick), and that the Council rows run without their GPU members meanwhile. A verdict needs three runs a side, the first run counted.

The drawer reads its record again every 5 seconds while that run, a run of its group or a run of the served values' group waits or runs, and once more when the last has ended. It is read in place: an open explanation and what was unfolded stay. A reading that fails keeps the last figures under the error, with *Try again*. Its sections:

- **Run:** who started it, when and where it ran, the whole error, and *Run again*.
- **Score:** labelled figures. The score with its standard error over the draws; the tickets' result (the profit, or the numbers matched), which stands in the score's place when there is no loss score; what fair draws give the same tickets; how many different tickets the retrains gave, with the share of draws on the most common one. Then the draws scored and the lockbox draws withheld. *input-blind* and *no validation* are chips beside the title: a row can equal the counts and still give one ticket for every draw, and the score alone does not show it.
- **Gate:** the gate's scores appear only when they are on the backtest's scale: the same window size, not a gate that scored variety, and for a boosting row the same number of draws to a fit and the same kind of ticket.
- **Against the served values:** a try's score minus the reference's per draw, and the same for the tickets' result, each with its standard error and its number of draws; above 0 when the try is better. Under them each side's own score, tickets' result and different tickets, with the share of draws on its most common ticket.
- **Repeats**, in the drawer of every run of a group: one line a run, a run that is left out in grey with the reason; per figure the mean, the standard error between runs, the number of runs, the lowest and the highest; the pooled difference with its standard error, both numbers of runs, the bar (one digit more than the difference, with `t × SE` under it) and the reading: the verdict as a chip, or the server's note where there is no bar. One line names the case that holds: the spread between retrains on these draws only, or one run on a side. When the group cannot be read, the error shows with *Try again* and *Serve* is off.
- **Per draw:** the ticket with its matched numbers marked, the drawn numbers (not on keno, where twenty do not fit), the numbers matched and the profit, with the served values' figures under the try's.
- **Values tried:** with *Serve*, whose confirmation shows the group's means, numbers of runs and readings when the run has repeats that count, else the run's own figures, each difference with what it is over (a draw, or in total). Once the values of any run of a group are served, every run of the group shows since when and by whom in place of the button.
- **Manual values:** only the row's own. The game's manual values of other rows are in the file the backtest starts from, but they change nothing in it.

### LLM manager

*LLM manager* in the sidebar (`llmManager.js`, `/app/admin/llm`) is about the language models, not the prediction models.

- **Models that answer.** The served models, each with its file: the row council's (`llmUrl`) and the ones served from this page on the guide's own llama.cpp server (`guideUrl`), a newer build for the models the council's build cannot load. A model is asked on the server that lists it. *Stop serving* takes a model of this page off the list; its file stays. The DL360 is off unless there is work, so the last list read is kept (`config/llm-models.json`) and shown with its time. These are the models *Who answers* offers.
- **Files on the share.** Every GGUF file in the models folder of the share, with the room left, read on the GPU worker, which is always on. *Serve* makes a file a model that can be asked; *Delete* removes it.
- **Download from Hugging Face.** Search the public list of GGUF models for llama.cpp, or type a repository by its full name (`unsloth/Qwen4-35B-A3B-GGUF`), tick files and download. The parts of a split file are one line.

A download:

- runs on the GPU worker as the systemd unit `sp-llm-download`, straight to the share, in a folder named after the repository;
- is limited to 950 kB/s, and only one runs at a time: the line to the outside carries 1 MB/s in total. A download started by hand on the GPU worker counts too;
- is refused when it would leave less than 10 GB free on the share;
- resumes a partial file when the same download is started again. A whole file gets a `.done` marker beside it and is skipped;
- can be stopped from the page. What it fetched stays.

A file is deleted with *Delete* on its line in *Files on the share*, behind a confirmation. A delete:

- takes only files the list shows, and the parts of a split file together;
- removes the file's `.done` marker too, and its folder when that is left empty;
- is refused while a download runs, and when a program on the GPU worker has the file open;
- cannot be undone: the share keeps no copy.

A download only puts a file on the share. *Serve* makes it a model that *Who answers* offers:

- the list of served models is a file on the share (`llama-guide.ini` in the models folder), written by this server through the GPU worker, so a model is served or stopped while the DL360 is off;
- the guide's server on the DL360 reads the list when it starts. When the DL360 is on, the server is restarted at once;
- a model gets a name (proposed from the file's), is served once, and a split file by its first part;
- a model is loaded on the DL360 only when it is asked, one at a time, with thinking off;
- nothing changes while a question waits for an answer, since the restart would lose it;
- a served file is not deleted: stop serving it first.

| Route | Does | Audit |
|---|---|---|
| `GET /api/admin/llm` | the models that answer, the files on the share, the download | |
| `GET /api/admin/llm/search` | Hugging Face's list (`q`) | |
| `GET /api/admin/llm/repo` | the GGUF files of one repository (`repo`) | |
| `POST /api/admin/llm/download` | start a download (`repo`, `paths`) | `llm.download` |
| `POST /api/admin/llm/download/stop` | stop it | `llm.download.stopped` |
| `POST /api/admin/llm/serve` | serve a file as a model (`path`, `name`) | `llm.served` |
| `POST /api/admin/llm/unserve` | stop serving a model (`name`) | `llm.unserved` |
| `POST /api/admin/llm/delete` | delete files from the share (`paths`) | `llm.file.deleted` |

The addresses come from `config/workers.json` ([operations](operations.md)): `llmUrl`, `guideUrl` and `modelDir` of the `cpu` entry and `modelDir` of the `gpu` entry.

### Routes and deleting

| Route | Does | Audit |
|---|---|---|
| `GET /api/admin/backtests` | the list, the rows table, the lanes | |
| `GET /api/admin/backtests/:id` | one backtest | |
| `GET /api/admin/backtests/guide` | the prompt for a language model (`game`, `row`, `count`) | |
| `POST /api/admin/backtests/guide/check` | read the proposals in a pasted answer; queues nothing | |
| `POST /api/admin/backtests/guide/start` | queue the picked proposals as tries (`game`, `row`, `days`, `sets`) | `backtest.guided` |
| `GET /api/admin/backtests/guide/ask` | the last question to a local model with its state and checked proposals, and the local models | |
| `POST /api/admin/backtests/guide/ask` | ask a local model (`game`, `row`, `count`, `model`) | `backtest.guide.asked` |
| `POST /api/admin/backtests/guide/ask/stop` | stop waiting for the answer | |
| `POST /api/admin/backtests/start` | start (`game`, `row`, `days`, `values`: `served` or `tuned`, optional `tried`: the values to try); or run a finished deep-learning backtest again (`rerunOf`: its id, `repeats`: 1 to 5, optional `withReference`) | `backtest.started` |
| `POST /api/admin/backtests/:id/cancel` | cancel a queued backtest or stop the running one | `backtest.cancelled` |
| `POST /api/admin/backtests/:id/serve` | serve a finished backtest's tried values as manual values | `backtest.served` |
| `POST /api/admin/backtests/:id/delete` | delete the record | `backtest.deleted` |

*Delete* removes the backtest's record; it is refused while the backtest is queued or running. The lane's log keeps its lines. Deleting the first run of a group leaves its repeats grouped, under the oldest of them; the confirmation says how many runs stay.

*Run again* answers with `ids` (the new runs), `references` (the reference runs queued with them), `rerunOf`, `through` and `estimateSeconds`. It queues all of them or none: when an id exists or the queue refuses one, the records written so far are removed and taken out of the queue. A run that had already started keeps its record. It is asked to stop; when the worker cannot stop it yet (a run that has not reported its process), it runs on and the answer says to stop it on the Backtests page. The answer names such a run (`kept`), and the audit log gets a `backtest.started` line for it.

| Record field | Holds |
|---|---|
| `rerunOf` | the id of the group's first run, on a repeat |
| `through` | the newest draw a repeat may see (`YYYY-MM-DD`) |
| `replay` | `values` and `fromDefault` of the run that is repeated (and `kenoSubsets` on keno): what the repeat trains with; `dataSha256`: the fingerprint its data has to carry; `dataSha256From`: `{run, at}`, the repeat that fingerprint was taken at, when the group's first run holds none |
| `result.through` | the newest draw the run walked, on every deep-learning record |
| `result.dataSha256` | the fingerprint of the training data up to that draw, on a deep-learning record (an older one holds none) |
| `result.dataChecked` | `false` on a repeat that had no fingerprint to be checked against; absent on every other record |
| `result.kenoSubsets` | keno: the subset sizes the tickets were bet on |

The list and the single view add `groupHead` to every record and, on a group's head, `group`: `first`, `head`, `draws`, `through`, `counts` (`runs`, `done`, `counted`, `queued`, `running`, `leftOut`), `unit`, `figures` and `comparison`; the single view also holds one line a run (`runs`). A figure of `comparison.figures` holds `difference`, `se`, `nTry`, `nRef`, `df`, `t`, `bar`, `clears`, `verdict`, `kind` and `note`. Without a comparison, `comparison.why` says why and `figures` is `null`: no reference run that can be used (yet), or runs on both sides that hold no figure in common.

Tests: `node test/backtests.test.js` (the row table against `RunBacktest.py --rows`, the record of a deep-learning backtest, a try against its reference, Run again and the group's figures), `python3 -m src.BacktestBook` (the tickets per draw), `python3 -m src.BacktestPin` (the cut copy of a pinned run and its fingerprint), `node test/backtestGuide.test.js` (the prompt, the check of an answer, the queue, a question to a local model), `node test/llmManager.test.js` (the models that answer, the files on the share, a download, serving, a delete), the budget and queue rules in `node test/jobs.test.js`.

## The backtest record (`BacktestRecord.py`)

Home and the Lottery page show, beside the best model, the best combination and each of today's top 5, in how many past calendar months the row's ticket ended in profit, over the months its settings were not chosen on: "profit in 1 of 3 months", with the average of random tickets in the tooltip. A row without a record reads "not done yet", a row the record does not cover "not backtested for this type of model", a row without such a month "no month outside the tuning window yet", with the first month that will count.

| Part | What it is |
| --- | --- |
| The backtest | The row's tuner evaluation with the served settings, as in a backtest from the admin pages, walked over whole calendar months. Each draw's ticket is made from the history before it. A boosting row is fitted once for every 7 draws there, and every day when it is served, so its tickets can differ from the served ones: up to 6 of the newest draws are not in the fit. A fit for every draw does not fit in the job's time (about 14 hours on the DL360 for Keno's XGBoost alone, by estimate). The blocks of 7 are counted from the oldest draw, so a past month keeps its tickets when new draws come in. |
| The months | The ten newest complete calendar months that hold no lockbox day. A month that touches the lockbox is left out and an older month takes its place. |
| A draw's money | Keno: every playable sub-selection the row serves is a 1 EUR bet. Pick3: the ticket on all bet types. Joker+: one ticket. Lotto, EuroMillions, EuroDreams and Vikinglotto: one grid at the draw's price against the draw's own prize table; a draw without a table is not played. |
| Random tickets | 400 random players per kind of play (per ticket size for Keno) over the same draws. Keno's six sizes are drawn apart, while a row's are parts of one ranking. This is deliberate: it was measured, and it moves the reference by less than 0.1 of a month in ten. The reference is the average number of months they end in profit. One random ticket's own count would be luck. They pick their specials from today's rules (`BacktestMonths.special_rule_range`): EuroMillions stars 1-12, EuroDreams 1-5, VikingLotto 1-5, the Joker+ sign 0-11. The record keeps that range in its random section; random months simulated with another range are simulated again, and the rows' months stay. |
| A combination | Every member played on every draw: the members' months added up, over the months all of them played. Its random reference uses as many random players as it has members. One member without a record and the combination reads "not done yet"; one member the record does not cover and it reads "not backtested for every model in it". |
| What counts | A month in which a row's settings were chosen says how well they fit, not what the row would have earned. Every month is marked `clean`, `tuned` (the window of the gate decision that installed the settings holds one of its days) or `unknown` (something was chosen up to a known day, on days not on record), and only clean months count, against random tickets over the same months (`tunedOn` on the entry, `BacktestMonths.tuned_on`). The marks are renewed on every run, without a backtest. The values the default search fixes were settled on 22 December 2026 from past trials, so for a row that runs on one of them January 2027 is the first month that can count, later while the row is tuned again. The months left out are shown in grey. A combination's month is clean when it is clean for every member. |
| Kept | A month backtested with the settings a row still runs on is not backtested again. A row whose settings changed is backtested anew, all ten months; until then its line says "settings changed since". The same holds when the way a row plays changes without a setting changing: the entry carries a method number (`BacktestRecord.METHOD`), and one of an older method is backtested anew. |
| Too slow | The job has two hours (`--budget 7200`), and a row gets what is left of them for all its months together. A row cut off after nearly all of them (110 minutes or more of its own) is marked `slow` with the settings it ran on, reads "too slow" on the pages, and is not started again until those settings change. A row cut off with less is left for the next run. A row that failed before is taken behind the others, so it cannot hold them up. |
| The weekly run on the DL360 | `BacktestRecord.py --workers 20` (job `backtestRecordWorker`, Sundays): every row that is not up to date, each of its months in a process of its own, twenty side by side. A row's backtest keeps one processor busy, and the DL360 has 24. The CatBoost months go last and share the processors: each gets as many threads as the twenty divided by their number allow, eight at most (ten months: two threads each), because CatBoost is the one library here that gets faster with threads. A month backtested alone gives the same result as in a longer stretch (checked by the self-check). No `slow` mark; no new month after twelve hours, and the months done stand. Its files come back as `data/backtestRecord/worker/<game>.json`; per row the job and the pages read the entry with months that was backtested last, and a `slow` mark given after it stands. |

Covered: the statistical and the boosting rows of the seven lottery games. Not covered, and "not backtested for this type of model" on the pages: the deep-learning rows (a retrain per backtested draw, to run on the workers later), the quantum rows, the ensembles, the meta-learners, the RL rows, the Council rows and the sampled variants.

The limits, said in the line's tooltip: a clean month is still one of few, and later tunings that kept the same settings did so partly on these draws. It is a count, not proof.

- Files: `data/backtestRecord/<game>.json`, one per game: the months, the random players' totals per month, and per row the settings backtested and each month's draws, bets, stake and profit.
- Code: `BacktestRecord.py` (the job), `src/BacktestMonths.py` (the months, a draw's money, the random players), `backtestRecord.js` (what the pages read).
- The job runs every morning behind the Council rows (see [operations](operations.md)); `--budget` ends a long first pass and the next morning goes on.
- Tests: `python3 -m src.BacktestMonths`, `python3 BacktestRecord.py --self-check`, `node test/backtestRecord.test.js`.

## Training the meta-learner (`TrainMetaLearner.py`)

Trains five stacking variants per game on the base models' backtest scores: `MetaLearner Model` (logistic regression), `MetaLearnerV2 Model` (gradient boosting), the two quantum rows and the quantum kernel's classical control (see [research](research.md)).

```bash
python3 TrainMetaLearner.py --games lotto,keno --days 300
```

Flags: `-g` / `--games` (default every game but the two month games, which it does not train), `-d` / `--days` (300), `--lockbox-report`.

### The training table

- The base models are built from the game's served parameters (`src/ModelFactory.py`, the tuned file with the manual overrides): the seven statistical rows `Markov`, `MarkovMonteCarlo`, `MarkovBayesian`, `MarkovBayesianEnhanched`, `PoissonMonteCarlo`, `PoissonMarkov`, `LaplaceMonteCarlo`, plus `XGBoost Model`.
- `Chronos Model` and `TimesFM Model` join only when switched on and installed.
- The positional games leave out the three rows without per-position modelling; the market games add the market rows.
- The models are backtested once with `collect_scores=True` over the last `--days` draws, giving a (day, number) → [each model's score, drawn label] table over the game's number range. The table is reused for every variant and cached (see *The quantum tuner*).
- Every artifact stores its own `feature_names`; `Predictor.py` builds its vectors from that list.

### Fitting and metrics

- `MetaLearner Model`: a `StandardScaler` and `LogisticRegression(class_weight="balanced")` pipeline, the scaler fitted on the training days only. The base-model columns differ in scale; standardising lets the L2 penalty treat every column alike. The scaler is stored inside the artifact, so serving is unchanged; an artifact written before 21 December 2026 is a bare `LogisticRegression` and serves as it is until the weekly retrain replaces it. `MetaLearnerV2 Model`: `GradientBoostingClassifier` with class balance through `sample_weight`.
- Each variant is evaluated on a walk-forward holdout (the last 20% of days), then refitted on the full window before saving. For the quantum, VQC and SVM rows these days lie outside the days the quantum tuner fits and scores.
- On keno each variant also gets an out-of-sample copy for the keno sub-selection step, fitted only on the days before the newest 90 draws (`data/models/keno/subset_tuning/`). With fewer than 30 such days, or a single class, no copy is written and last week's is removed.
- Reported per variant (`src/Calibration.py`): Brier and log-loss against their base-rate values, AUC, ten reliability bins with the expected calibration error, and the top-`draw_size` hits per day against chance. For the positional games: per-slot top-1 accuracy and the argmax ticket's profit.
- Artifacts in `data/models/<game>/`: `meta_learner.joblib`, `meta_learner_v2.joblib`, `quantum_meta_learner.joblib`, `quantum_vqc_meta_learner.joblib`, `classical_svm_meta_learner.joblib`.
- Each artifact holds `metrics`, `trained_at`, the resolved `params`, `versions` (Python, numpy, scikit-learn, joblib) and `manualOverrides`.
- `data/models/<game>/meta_learner_metrics.json` holds the same metrics and versions for every variant, so one week reads against the last. Each kernel SVM variant (QuantumMetaLearner, ClassicalSVM) also records its calibration under `calibration`: the sigmoid's source, its slice's rows and positives, the fitted slope, and whether that slope came out `inverted` or `flat` (then replaced by a floor slope, see [research](research.md)). Per position for Pick3 and Joker+, plus the special column's model.

### Special columns

For the games with special columns (Euromillions, EuroDreams, VikingLotto, Joker+) a second model per variant is trained the same way on the special column's own scores (`_special_scores`) and its own range, determined from the data (`determine_special_range`); where a game has a special era only the draws of that era count, so VikingLotto's range is 1-5. Both models of a variant are stored in one artifact; the special column's report is nested as `metrics.special` and duplicated as `special_metrics`. The Backtester collects main and special scores in two separate calls, so the ranges are never mixed.

### The positional formulation

A per-number ranking cannot express digit order or repeated digits. For the positional games (Pick3, Joker+ and the market games) the candidates are the (position, digit) pairs of a day:

- Every capable base model exposes `score_positions()`, one `{digit: score}` dict per slot, normalised per slot at training and serving time (`Helpers.normalize_position_scores`).
- The Backtester records them as `<model>_position_scores` next to `actual_ordered` (the drawn order).
- One classifier is trained per position, for all five variants; the artifact carries `"positional": True` with `position_models`.
- `Predictor.py` serves the argmax digit per slot in drawn order, duplicates allowed, never sorted.

### The lockbox

The lockbox (`lockbox.json`, `src/Lockbox.py`, see [research](research.md)) is enforced here: the declared period's days leave the table before any split or fit. `--lockbox-report` scores the freshly fitted artifacts on those days once and writes `data/models/<game>/lockbox_report.json`; it is not meant to run every week. A malformed `lockbox.json` stops the trainer before any backtest; the row tuners go on after one warning that the run is not lockbox-safe.
