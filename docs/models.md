# Models: how the predictions are made

This page describes every prediction row `Predictor.py` writes: the statistical models, the deep-learning and gradient-boosting rows, the foundation models, the rows that combine other rows (vote rows, meta-learner rows, reinforcement-learning rows), the variant rows, and how a day of predictions is built, time-boxed and rebuilt after a gap. How rows are scored and ranked is on [scoring](scoring.md), how their parameters are tuned on [tuning](tuning.md), the market games on [markets](markets.md), and how runs are started and scheduled on [operations](operations.md).

## The main idea

The project compares many independent prediction methods on lottery-style draws and on market games built in the same shape.

- Lottery games: `euromillions`, `lotto`, `eurodreams`, `jokerplus`, `keno`, `pick3`, `vikinglotto`.
- Market games: `crypto`, `shares`, `cryptoweek`, `sharesweek` (see [markets](markets.md)).

The research goal is **not** to predict jackpots. It is to test whether any game can be made profitable for the players over time and, if a model ever shows a reproducible edge, to understand why the process is predictable so countermeasures can be designed. Profit against the real payout or prize tables is the primary metric where one exists; hit averages are diagnostics (see [scoring](scoring.md)). Nothing on this page is a recommendation to play or to trade.

Every enabled method runs every time and stores its raw output as its own row in the day file (`data/database/<game>/<Y-M-D>.json`), so each method builds its own tracked history. Parameters and on/off flags are read from `bestParams_<game>.json`; a tuner changes a model's parameters, it does not switch models off.

### Two kinds of game

- **Set games** (lotto, euromillions, eurodreams, vikinglotto, keno): a draw is a set of distinct numbers, stored sorted.
- **Positional games** (`Helpers.POSITIONAL_GAMES`: pick3, jokerplus, crypto, shares and their week games): a draw is an ordered sequence. Tickets keep drawn order and may repeat a value (`[4,4,7]` is a real pick3 outcome).

Special columns are modelled apart from the main numbers through `Helpers.run_model_with_special_column` (`SPECIAL_COLUMN_COUNTS`): two stars for euromillions, one dream number for eurodreams, one viking number for vikinglotto, the sign for jokerplus. Lotto's bonus number is dropped before modelling.

The main numbers' range of every lottery game is one table, `Helpers.MAIN_NUMBER_RANGES`: Lotto 1-45, EuroMillions 1-50, EuroDreams 1-40, Vikinglotto 1-48, Keno 1-70, Pick3 and Joker+ digits 0-9.

- `Helpers.get_unique_labels` reads it, so it sets the classes of every deep-learning main head and the label range of the statistical rows. The boosting rows read it through `main_number_labels`. A market game's labels are its ten return bins.
- `Helpers.game_of` names the game behind a path by its folder name, then by the game name that ends last in the text. `load_data` reads the labels and the special-column count by that game, so a history keeps its strict range check wherever its copy lies: a main number outside the range fails the load.
- The self-check of `src/Helpers.py` holds the tuners' `GAME_CONFIG`, `RowChance.GAMES`, `CouncilTicket.GAMES` and the web number grid to this table, and the table to the draws of the current era in `data/trainingData`.

Two special columns changed their range while the main numbers did not: EuroMillions stars are 1-12 since 27 September 2016 (1-9 until May 2011, then 1-11), the VikingLotto viking 1-5 since 9 June 2021 (1-8 before). `Helpers.SPECIAL_ERA_START` holds these dates.

- A special-only fit reads the draws since the special era start whenever its newest draw lies inside that era, and is scored over today's special range (`Helpers.special_rule_labels`; VikingLotto 1-5). Inside the era it also leaves out a draw whose special value today's rules cannot draw: a shuffled control history moves VikingLotto's old vikings of 6-8 onto later dates; the real history holds none.
- The main-number fits keep every draw. A history rebuild whose newest draw predates the era reads the whole history.
- The deep-learning rows read whole rows. Their special head's classes are today's special range. When the newest draw lies inside the special era, a window whose target draw lies before the era start carries no special target: an all-zero target with zero special loss (`src/SpecialEraTargets.py`). The same holds for a special value outside the head's classes. The main head trains on every window.

On the five games in `MultiPick.PROBABILITY_ORDER` (vikinglotto, euromillions, eurodreams, keno, lotto) tickets are stored most-probable-first; see [scoring](scoring.md).

## Row overview

| Family | Rows |
|---|---|
| Statistical | `Markov Model`, `MarkovMonteCarlo Model`, `MarkovBayesian Model`, `MarkovBayesianEnhanched Model`, `PoissonMonteCarlo Model`, `PoissonMarkov Model`, `LaplaceMonteCarlo Model`, `HybridStatisticalModel` |
| Deep learning, heavy | `LSTM Base Model`, `LSTM Smoothed Model`, `TCN Base Model`, `UnifiedLstmTcn Model`, `UnifiedLstmGruTcn Model` |
| Deep learning, light | `Transformer Model`, `GNN Model`, `Autoencoder Model` |
| Gradient boosting | `XGBoost Model`, `XGBoostMultiLabel Model`, `LightGBM Model`, `LightGBMMultiLabel Model`, `CatBoost Model`, `CatBoostMultiLabel Model` |
| Foundation | `Chronos Model`, `TimesFM Model`, and their yardstick `OrderStatistics Baseline` |
| Market rows | `GARCH Model`, `Regime HMM Model`, `Regime HMM ZeroMean Model`, `Regime HMM Single Model` (see [markets](markets.md)) |
| Meta-learner | `MetaLearner Model`, `MetaLearnerV2 Model`, `QuantumMetaLearner Model`, `QuantumVQC Model`, `ClassicalSVM Model` |
| Vote | `WeightedEnsemble Model`, `SubsetEnsemble Model` |
| Reinforcement learning | `RL Ticket Model` (lottery), `RL Position Model` (markets) |
| Variants | `<row> · Memorise`, `<row> · Sampled` |
| Council | `Council (record): <member>`, `Council (draws): <member>`, and `Council (record): combined`, `Council (draws): combined` (lottery games) |

## Statistical models (`src/`)

Each model reads the historical draws under a different statistical interpretation.

- **Markov** builds a transition chain of configurable order over the draws, with recency weighting and smoothing. `markovTransitionMode` selects the chain: `column` (default; the same sorted position from one draw to the next) or `within` (number to neighbouring number inside the sorted draw, set games only). The fallback number range is derived from the data the model is built on.
  - A context (the previous `markovOrder` values of a column) is kept when it was seen at least `markovMinOccurences` times in total. A less-seen context falls back to the column's frequencies.
  - Inside a kept context every value the column has drawn gets probability (count + a × values × f) / (context count + a × values): a = `markovSmoothingFactor`, values is the number of values the column has drawn, f is the value's frequency share in that column. The prior is the column's own frequency, so smoothing never pulls a sorted column toward the middle of the range.
  - **Set games: a score per number.** The row scores every number of the range and serves the n best-scored numbers, most-probable-first. `score_numbers` returns the same score, and the Keno sub-selections are the ticket's first numbers. Nothing is sampled: `markovSoftMaxTemperature` does not change a set-game ticket, and variety is the `· Sampled` row's. Equal scores follow a random order drawn once per fit. A special column of a set game takes the same path: the served values are the best-scored ones.
  - **Column mode.** Per number, the chain's inclusion probability is the sum over the sorted positions of the position's transition row (the position's frequency share where the context is not kept). It is blended with the number's frequency, the same sum over the positions' frequency shares, by `markovBlendMode` (`linear` uses `markovAlpha`). The scores are scaled to sum to the draw size. The blend is taken per number, so a chain that says nothing beyond the frequencies ranks the numbers by frequency in every blend mode.
  - **Within mode.** The pairs of neighbouring numbers inside a sorted draw are counted in two tables: upward (number to the next number above it, from a start state) and downward (number to the next number below it, from an end state). Each table is smoothed evenly over the numbers it can reach: above the state, or below it. For the next draw the row reads the upward rows of the start state and of every number of the last draw except its largest, and the downward rows of the end state and of every number except its smallest. The score is the mean of the two sums. A state without a kept table adds the game's frequency shares. `markovAlpha` and `markovBlendMode` are not read in this mode.
  - **No lean.** Mirroring a history (n to max + min − n) mirrors every score in both modes, so the ticket of the mirrored history is the mirrored ticket, and on draws without structure the ticket mean is the middle of the range. The numbers are still not held equally often. Column mode holds the lowest and highest numbers a little less often (Lotto settings, the three lowest and three highest: 10% of tickets against 13.3%). Within mode holds the numbers near the ends of the range more often and the middle less (EuroMillions settings: 16-19% and 5-7% of tickets, against 10%).
  - Set-game rows are read in ascending order, whatever order the file stores them in.
  - **Positional games** keep per-slot sampling from each column's blended, tempered distribution, or the pair-scored joint where pair scoring is on (Pick3). The pair term scores a digit pair by (w + a) / (W + a × pairs): w is its recency-decayed weight, smoothed over every unordered pair of the range. The pair table (`markovPairDecayFactor`, `markovPairScoringWeight`) is counted and read on positional games only.
  - On the served day the run logs how many of the next draw's columns found a kept context: `Markov: transition table found for X of Y columns, Z% fall back to the frequencies`. In within mode the line says `states` and counts those of both directions, twice the draw size.
- **MarkovMonteCarlo** wraps a `Markov` instance in column mode and votes over `markovMcNumSimulations` simulated tickets.
  - On set games each simulated ticket is drawn from the chain's per-number scores without repeats: a number's chance is proportional to its score share raised to 1 / `markovMcSoftMaxTemperature` (1 is the shares, below 1 sharper). The ticket is the most-voted numbers, most-voted first; equal votes go by the chain's score.
  - The votes are drawn once per history and settings, so `score_numbers` returns the votes the ticket was served on, and the Keno sub-selections are the ticket's first numbers.
  - On positional games its ticket is the per-slot mode of the simulated tickets, in drawn order.
- **MarkovBayesian** blends two parts into one per-number score.
  - The Markov part is a between-draw transition table: every number of a draw transitions to every number of the next draw, recency-weighted, rare transitions pruned at the minimum-occurrence threshold, each row renormalised. From the last draw each number's row is tempered on its log-probabilities (`markovBayesianSoftMaxTemperature`; 1 leaves it as it is, below 1 sharpens) and the rows are averaged.
  - The Bayesian part is a Dirichlet posterior over the game's number range: a uniform prior of one pseudo-count per number, updated with every draw in the window.
  - The score is alpha × the chain mass + (1 − alpha) × the posterior mean. On set games the ticket is the n best-scored numbers of the whole range, most-probable-first, and `score_numbers` returns the same score. Equal scores follow a random order drawn once per fit, never the smaller number.
- **MarkovBayesianEnhanced** uses the same between-draw table, weighted by 0.98 per draw of age (the weight of the later draw of each transition). It prunes a transition when its undecayed count is below the minimum-occurrence threshold (a count of draws) and normalises the decayed weights that remain. Its score is 1.5 × the Markov part's probability (tempered chain mass blended with the decayed frequencies) + 1.0 × the posterior mean; the ticket is the n best-scored numbers of the range, most-probable-first. Variety for both rows comes from their `· Sampled` rows.
- **PoissonMonteCarlo** estimates which numbers recur under historical position-based count rates, sampled by Monte Carlo simulation.
- **PoissonMarkov** blends a PoissonMonteCarlo part and a Markov part with a tunable weight. `poissonMarkovWeight` is the Poisson share.
  - The Markov part is a `Markov` of its own, in column mode on the code's default settings; the tuned `markov*` values do not reach it. On set games it serves the n best-scored numbers and scores per number, as the Markov row does.
  - The ticket: every number of the Poisson ticket counts the Poisson weight, every number of the Markov ticket the Markov weight, and the highest totals are served. The ticket therefore holds the numbers of the part with the larger weight, those both parts hold first.
  - `score_numbers` divides each part's scores by their sum before the weight applies. The ticket is not cut from these scores, so it is not always their top.
- **LaplaceMonteCarlo** fits each position with a Laplace distribution (centre the median, scale the mean absolute deviation from it, at least 0.1) over the recent draws, samples it, rounds each sample to the nearest number and redraws samples outside the history's range. `score_positions` is the exact probability of that sampling.
- **HybridStatisticalModel** votes across Markov, MarkovBayesian, PoissonMonteCarlo, LaplaceMonteCarlo and PoissonMarkov: a frequency vote on set games, a per-position vote when the game is unsorted. On set games the ticket is the most-voted numbers, most-voted first. Places inside a vote tie go to the voters' own per-number scores, each divided by that voter's largest score and summed; the number only decides a full tie. The run records how many places the tie decided (`last_tie_decided_places`).

All models share one interface (`setDataPath`, `run(...)`), so `Predictor.py` and the Backtester drive them interchangeably.

- `score_numbers()` returns a `{number: score}` dict instead of a ticket. Every statistical model except `HybridStatisticalModel` has it, and so do the boosting rows, the foundation models and the baseline. The meta-learner rows and `Backtester.collect_scores` use it.
- `score_positions()` returns one score dict per slot. Markov, MarkovMonteCarlo, PoissonMonteCarlo, LaplaceMonteCarlo, the per-position boosting rows, the foundation models and the baseline have it; the positional meta-learner uses it.

### Flags

| Flag | Default when the key is absent |
|---|---|
| `useMarkov` | off |
| `useMarkovMonteCarlo` | off |
| `useMarkovBayesian` | on |
| `usevMarkovBayesianEnhanced` | on (the key is spelled this way) |
| `usePoissonMonteCarlo` | off |
| `usePoissonMarkov` | on |
| `useLaplaceMonteCarlo` | off |
| `useHybridStatisticalModel` | on |

On positional games MarkovBayesian, MarkovBayesianEnhanced, PoissonMarkov and HybridStatisticalModel are skipped (they have no per-position model), and `useMarkov`, `useMarkovMonteCarlo`, `usePoissonMonteCarlo` and `useLaplaceMonteCarlo` are on when their key is absent.

## Deep learning & boosting

All deep-learning rows frame the prediction the same way: a sliding window of `windowSize` past draws feeds the network, and the output is one independent softmax per slot (`Dense` then `Reshape((slots, classes))` then softmax on the last axis). That is "which value is most likely at this position", not a joint distribution over the draw. Special columns get their own output head with their own class range.

Common behaviour of every deep-learning row:

- Training uses `EarlyStopping(restore_best_weights=True)`, `ReduceLROnPlateau`, `ModelCheckpoint`, `TerminateOnNaN` and a wall-clock budget (see *The daily deep-learning time budget*).
- Weights are saved with a fingerprint of the architecture-shaping parameters (`<model>.weights.h5` and `<model>.fingerprint.json`). The next run loads them only when the fingerprint matches, so a tuned change of units, layers or window trains fresh instead of loading stale weights. The fingerprint also carries the class count (`num_classes`), so a change of a game's label range trains fresh once.
- A row's history depth is `<prefix>_yearsOfHistory`, falling back to the bare `yearsOfHistory` (default 20); the LSTM rows use the bare key. The window starts on the calendar day of the newest draw, that many years earlier; for a newest draw of 29 February in a year that has none it starts on 28 February, the rule `src/MarketData.years_back` uses for the market history.
- On keno every row plays the subset sizes `getKenoSubsetSizes` returns: the sizes whose `use_5` .. `use_10` flag is true in `bestParams_keno.json`.
- The ticket is the most likely value per position. On the set games (Lotto, EuroMillions, EuroDreams, Vikinglotto, Keno) each main number is played once: where two positions give the same number, the free place goes to the best unused number by the row's inclusion probability (its probability summed over the main positions), as the boosting rows refill theirs. Stars, the dream number, the viking and Lotto's bonus stay as decoded. Positional games keep the per-position value, repeats included. Serving, the deep-learning tuner and the deep-learning backtests use the same decode (`src/DeepLearningDecode.py`).
- Keno sub-selections of a deep-learning row are its top 5 to 10 numbers by inclusion probability over the whole range, not only over its 20-number ticket.

### LSTM (`src/LSTM.py`)

`Reshape` (the window flattened to one symbol sequence) → `Embedding` → one `Bidirectional(LSTM)` layer → `Dropout` → `Dense` → per-position softmax heads. Metrics: accuracy, `digit_accuracy`, `any_digit_hit`.

- The network always has one recurrent layer: the `num_lstm_layers` / `num_bidirectional_layers` setters do not change the built architecture, and the `SelfAttentionBlock` class in the file is not used by `create_model`.
- Two rows run on it (`Predictor.py` `LSTM_ROWS`):

| Row | Flag | Loss | Weights |
|---|---|---|---|
| `LSTM Base Model` | `useLstm` | plain categorical cross-entropy; the tuned `labelSmoothing` is stored but not applied | `data/models/lstm_model` |
| `LSTM Smoothed Model` | `useLstmSmoothed` | the same network on the same tuned keys, with `labelSmoothing` in the loss of both heads | `data/models/lstm_smoothed_model` |

- The LSTM keys in `bestParams_<game>.json` are unprefixed: `batchSize`, `epochs`, `num_lstm_layers`, `lstm_units`, `num_bidirectional_layers`, `bidirectional_lstm_units`, `optimizer_type`, `learningRate`, `dropout`, `l2Regularization`, `useFinalLSTMLayer`, `earlyStopPatience`, `reduceLearningRatePatience`, `reduceLearningRateFactor`, `windowSize`, `labelSmoothing`.
- A missing key falls back to `LSTMModel`'s own default and the run logs how many keys are untuned.
- The day file's `newPredictionRaw` and `labels` are those of `LSTM Base Model`.

### TCN (`src/TCN.py`)

Stacked dilated-convolution `TCN` layers (the `keras-tcn` package) → two `SelfAttentionBlock`s (`MultiHeadAttention` + feed-forward + `LayerNorm`) → `GlobalAveragePooling1D` → per-position softmax heads. Loss: categorical cross-entropy with label smoothing. Metrics: accuracy, top-3 accuracy, `digit_accuracy`, `any_digit_hit`, `full_draw_accuracy`. Row `TCN Base Model`, keys `tcn_*`.

### UnifiedLstmTcn / UnifiedLstmGruTcn (`src/UnifiedLstmTcn.py`, `src/UnifiedLstmGruTcn.py`)

Architectural fusion rather than an ensemble. One `Embedding` step keeps the window as the time dimension, then a `Bidirectional(LSTM)` branch and a stacked `TCN` branch (plus a `GRU` branch in the three-branch model) are **concatenated** before the shared attention, pooling and output head, so the branches' representations mix before the prediction is made. Rows `UnifiedLstmTcn Model` and `UnifiedLstmGruTcn Model`, keys `unifiedLstmTcn_*` and `unifiedLstmGruTcn_*`. Loss and metrics as the TCN.

### Light rows

`Transformer Model`, `GNN Model` and `Autoencoder Model` share the same `run()` interface and per-position softmax head. They are research probes (long-range attention, co-occurrence structure, anomaly detection) and run without `--ai`. They are described under *Advanced Architectural & Security Research*.

### Parameters of the prefixed rows

`Predictor.py` `UNIFIED_DL_MODELS` lists the six prefixed rows; `configureUnifiedModel` reads `<prefix>_<key>` with these defaults:

| Key | Default | Key | Default |
|---|---|---|---|
| `batchSize` | 16 | `epochs` | 1000 |
| `lstmUnits` | 64 | `gruUnits` | 64 |
| `tcnUnits` | 64 | `numTcnLayers` | 2 |
| `dModel` | 64 | `numLayers` | 2 |
| `ffnFactor` | 4 | `numHeads` | 4 |
| `keyDim` | 32 | `gcnUnits` | 32 |
| `numGcnLayers` | 2 | `embeddingDim` | 16 |
| `decay` | 0.999 | `latentDim` | 16 |
| `encoderUnits` | 64 | `numEncoderLayers` | 2 |
| `dropout` | 0.3 | `l2Regularization` | 0.0005 |
| `learningRate` | 0.001 | `labelSmoothing` | 0.05 |
| `earlyStopPatience` | 20 | `reduceLearningRatePatience` | 5 |
| `reduceLearningRateFactor` | 0.5 | `windowSize` | 20 |

Row-specific defaults: the Transformer's `windowSize` is 30; the Autoencoder's `labelSmoothing` is 0.0 and its `dropout` 0.2.

| Row | Prefix | Flag | Needs `--ai` | Weights folder |
|---|---|---|---|---|
| `TCN Base Model` | `tcn` | `useTcn` | yes | `data/models/tcn_model` |
| `UnifiedLstmTcn Model` | `unifiedLstmTcn` | `useUnifiedLstmTcn` | yes | `data/models/unified_lstm_tcn_model` |
| `UnifiedLstmGruTcn Model` | `unifiedLstmGruTcn` | `useUnifiedLstmGruTcn` | yes | `data/models/unified_lstm_gru_tcn_model` |
| `Transformer Model` | `transformer` | `useTransformer` | no | `data/models/transformer_model` |
| `GNN Model` | `gnn` | `useGnn` | no | `data/models/gnn_model` |
| `Autoencoder Model` | `autoencoder` | `useAutoencoder` | no | `data/models/autoencoder_model` |

All `use…` flags of the deep-learning rows default to on. The seven network types are tuned by `HyperoptDeepLearning.py`, which dispatches through `MODEL_REGISTRY` (`lstm_model`, `tcn_model`, `unified_lstm_tcn_model`, `unified_lstm_gru_tcn_model`, `transformer_model`, `gnn_model`, `autoencoder_model`); see [tuning](tuning.md).

### Validation share (`src/ValidationSplit.py`)

Each deep-learning row holds the newest part of its draws back from training: the validation draws. On them training is stopped, the learning rate is stepped down, the best epoch is chosen, the loaded weights are guarded and the row is checked against the plain frequencies.

The share is a setting of the row: `<prefix>_validationShare` (`validationShare` for the two LSTM rows), from 0 to 0.5, and 0.2 when it is not set. No tuner writes it; it is set as a manual value on Parameters, or tried in a backtest.

With a share of 0 the row trains on every draw up to the newest one. Nothing is held back, so:

- training follows the loss on the training draws. That loss keeps falling while the row fits those draws more closely, so training usually ends at the time budget or the epochs rather than at the patience rules;
- the warm-start guard is off, since there is nothing to score the loaded weights on;
- the learning check cannot be made on held-out draws. The row is read on its training draws instead (see Learning check). That can show it is no better than the frequencies on the draws it was fitted on, never that it learns, and the Models page says on which draws the verdict was made;
- the row fits the past more closely than a row with validation draws (overfitting). Its tickets on later draws are the only measure of it.

A share too small to give one validation window counts as 0.

Strict validation windows (inputs and targets both after the split, every deep-learning row but the LSTM) need at least 20 of them to be read:

- With fewer, the row switches to the LSTM's windows (inputs reaching back into the training draws, one per held draw) when those give 20 or more. On sharesmonth about 4 strict windows become 24, and the run log says so.
- When even those give fewer than 20, the strict split stays. With no strict window the row trains on every draw and is checked on its training draws (cryptomonth, about 57 draws). With 1 to 19 strict windows it keeps them, and the learning check reads `unchecked` (too few validation windows). Switching there would hold the newest draws back from training for a check that reads nothing.
- The switch is never made when the split leaves no training window (the split index at or under the window size). There the strict split trains on every draw.

The memorise rows follow the share of their row. The deep-learning tuner always holds 0.2 back, because its score is read on the validation windows.

The other trained rows have no such setting: the boosting and statistical rows train on all their history, and the meta-learner and quantum rows are refitted on the full window after their holdout is scored.

### Warm-start guard

Each row trains on from its loaded weights. `Helpers.fit_with_warm_start_guard`, which every deep-learning row class trains through, scores the loaded weights on the validation split before `fit` and puts them back when no epoch's `val_loss` beats that score, so a daily run cannot drift away from the held-out draws.

- Both numbers include the L2 term, so they compare.
- A run that ends on NaN gets the loaded weights back; a freshly initialised model is not guarded.
- One log line per row says which way it went: `Warm-start guard (<row> <game>): ...`.
- `last_val_loss`, which the tuner reads, is the `val_loss` of the weights actually served.
- The fingerprint carries `weightsVersion` (`Helpers.WEIGHTS_VERSION`, 2). Weights saved under another version train fresh once.

### NaN containment

- Training stops at the first NaN batch (`TerminateOnNaN`).
- If an earlier epoch was healthy, its best-`val_loss` checkpoint is restored; a NaN epoch never ranks as best.
- If the very first batch is NaN the model raises and that day's row is skipped, so a ticket from NaN weights is never recorded or voted on. Corrupted weights are never saved.

### Learning check (`src/LearningCheck.py`)

Each deep-learning row carries a label that says whether it does better than counting. It is a label only: nothing ranks, filters, hides or reweights on it.

After training, the row is read on its validation windows:

- `valLoss`: its cross-entropy without the L2 term.
- `baselineLoss`: the cross-entropy of the training split's per-position class frequencies, smoothed the way the row's own loss smooths.
- `margin`: how far below the baseline the validation windows' own frequencies get, the lowest loss any input-blind output can reach there.
- `verdict`: `learns` when `valLoss < baselineLoss - margin`, otherwise `counts-only` (a row worse than the frequencies included).
- `sameTicket` / `inputBlind`: the share of validation windows that give the most common argmax ticket; `inputBlind` is true at 95% or more.

With fewer than 20 validation windows nothing is read: the verdict is `unchecked` with reason `too few validation windows`, `inputBlind` is false, and the losses and `sameTicket` are kept. On one or two windows the margin is out of reach for any row, and one repeated ticket would read as input-blind. The Models drawer tags such a row *not checked: too few validation windows*.

On a game with a special era (VikingLotto; EuroMillions with more than about ten years of history) the special head's training frequencies are those of the windows it trained on, and validation windows whose target predates the era are not read.

A row with a validation share of 0 has no validation windows. It is read on all its training windows instead (`check_training`), with `basis: "training"` on the label and its numbers under `training`. A network can fit or memorise the draws it was trained on, so this evidence can never show that a row learns. The verdict comes from the loss alone:

- `counts-only` (on its training draws): its loss on its training windows is not below that of the training frequencies on them, with a float tolerance of 10⁻⁹ nats. On all the windows those frequencies are the lowest loss an output that ignores its input can reach there, so `margin` is 0;
- `unchecked`: its loss is below them. The row reads its input, by a signal or by memorising those draws, and its training draws cannot tell the two apart. Under 20 windows nothing is read, and the row is `unchecked` as well.

A `counts-only` here does not mean that the row is no better than counting on new draws. The frequencies are fitted to the draws they are scored on, which puts their loss there about (K − 1)/2n nats per position below that of the true frequencies (K values, n training windows). A row with a weak real signal that it does not fit to those draws, such as a regularised row, has to gain more than that to get below them. A simulation of 20 December 2026 gave the row the true probabilities of a signal "next = previous + 1" of strength ρ. In every case below, a plain test on the same draws found the signal in every run. The label still read `counts-only` this often:

| Sizes | Floor (K − 1)/2n | Signal | Gain per position | Read `counts-only` |
|---|---|---|---|---|
| Pick3: 10 values, 3 positions, 3,547 windows | 0.0013 nats | ρ 0.02 | 0.0017 nats | 15 of 60 |
| | | ρ 0.03 | 0.0038 nats | 1 of 60 |
| EuroDreams-like: 50 values, 6 positions, 320 windows | 0.077 nats | ρ 0.05 | 0.038 nats | 60 of 60 |
| | | ρ 0.08 | 0.082 nats | 22 of 60 |
| Keno-like: 70 values, 20 positions, 3,600 windows | 0.0096 nats | ρ 0.02 | 0.010 nats | 9 of 20 |
| | | ρ 0.03 | 0.020 nats | 0 of 20 |

The counts are of one set of seeds; another set gave 10 of 60, 26 of 60 and 8 of 20 in the first, fourth and fifth rows.

Two facts stand beside the verdict and never decide it:

- `inputBlind`: the same argmax ticket on 95% of the windows or more, so the row serves one ticket whatever its input. Its probabilities can still read the input: on a skewed game the argmax need not move;
- `near`: on every window and value, its output stays within two standard errors of the training frequencies (the counts' own sampling error). An output that close can still be below them.

The label also gives:

- the counts ticket (each position's most frequent value) and the per-position argmax of the served output;
- whether the two are equal and, per position, by how many draws the served value trails the counts value (`servedGap`). On Lotto, EuroMillions, EuroDreams, Vikinglotto and Keno the ticket is decoded from the output (its numbers in the row's score order), so there the page calls this the *per-position argmax* rather than the served ticket;
- per position, the share of windows whose argmax is the counts value;
- the gap in draws between the two most frequent values per position;
- the mean KL divergence of the output from the frequencies, and the largest probability difference, also in standard errors.

When two values are only a few draws apart, an output that is the frequencies plus noise can serve either of them. The windows are read in blocks of 1,024, so the check adds about 25 to 50 MB on Keno's whole history (about 6,300 windows). The Models page tags such a row *no better than the frequencies on its training draws* and marks it *(training draws)* in the compact top-5 line. The deep-learning tuner never reads these numbers. In a backtest at share 0, each draw's line carries the verdict as `counts-only (training draws)` or `unchecked (training draws)`, outside the score. Before 20 December 2026 such a row carried a bare `unchecked`.

The check is stored on the row as `learningCheck` and carried into `modelPerformance.json` as `learning_check`, dated by the day file it was checked on. Past days cannot be labelled, because the day files do not keep the probabilities.

## Gradient boosting (`src/BoostingBase.py`)

Three libraries in two formulations give six independently tracked rows. All share one implementation in `src/BoostingBase.py`, so a difference between rows is attributable to the library or the formulation. Each backend supplies only its classifier; window features, label encoding, ticket construction, subset generation, fit cache and persistence are common code.

| Row | Library | Formulation | Key prefix | Flag |
|---|---|---|---|---|
| `XGBoost Model` | XGBoost | per-position multiclass | `xgBoost` | `useBoost` |
| `XGBoostMultiLabel Model` | XGBoost | multi-label | `xgBoostMl` | `useXgBoostMultiLabel` |
| `LightGBM Model` | LightGBM | per-position multiclass | `lightGbm` | `useLightGbm` |
| `LightGBMMultiLabel Model` | LightGBM | multi-label | `lightGbmMl` | `useLightGbmMultiLabel` |
| `CatBoost Model` | CatBoost | per-position multiclass | `catBoost` | `useCatBoost` |
| `CatBoostMultiLabel Model` | CatBoost | multi-label | `catBoostMl` | `useCatBoostMultiLabel` |

All six flags default to on. `-b false` on the command line disables boosting for a run. Each row trains on one thread and keeps its models in `data/models/<prefix in lower case>_<game>_models`.

### The two formulations

- **Per-position multiclass** (`PerPositionBoostingPredictor`): one classifier per draw slot, over a flattened window of the `<prefix>PreviousDraws` preceding draws as raw values. It fits positional games, where slot identity is real and values repeat. On a set game it imposes slot structure the game does not have, so several positions can pick the same number and the ticket is refilled to full size.
- **Multi-label** (`MultiLabelBoostingPredictor`): one binary "is this number in the next draw" classifier per number in the range, over a multi-hot encoding of the window. It matches a set game directly, its `score_numbers()` is a `P(drawn)` per number, and it is cheaper (keno: 80 binary fits instead of 20 multiclass fits over 80 classes). It is **skipped on positional games**, where set membership can represent neither order nor repeated values.

### Parameters

`BOOSTING_PARAM_SUFFIXES` and `apply_boosting_params` in `BoostingBase` are shared by `Predictor.py` (reading tuned values) and `HyperoptBoost.py` (writing them), so the two cannot drift on a key name. A key is `<prefix><Suffix>`:

| Suffix | Default | Suffix | Default |
|---|---|---|---|
| `Estimators` | 200 | `LearningRate` | 0.1 |
| `Maxdepth` | 3 | `PreviousDraws` | 11 |
| `TopK` | 16 | `ForceNested` | true |
| `Subsample` | 1.0 | `ColsampleByTree` | 1.0 |
| `MinChildWeight` | 1.0 | `RegLambda` | 1.0 |
| `SubsetMode` | `softmax` | `SubsetTemperature` | 0.5 |

One further suffix applies to CatBoost only: `BorderCount` (the number of split candidates per feature, default 254).

### Per-library notes

- LightGBM grows leaf-wise, so `num_leaves` is capped at `2**max_depth` and `subsample_freq=1` is set (without it `subsample` is ignored).
- CatBoost's symmetric trees make depth more expensive; its `min_child_weight` maps to `min_data_in_leaf`, and `subsample` switches the bootstrap to Bernoulli.

## Foundation models (`src/FoundationModel.py`)

Two pretrained time-series models are asked, zero-shot and without fine-tuning, for the next value of every drawn position.

| Row | Class | Checkpoint | Flag (default) |
|---|---|---|---|
| `Chronos Model` | `src/ChronosModel.py` | `amazon/chronos-2` | `useChronos` (on) |
| `TimesFM Model` | `src/TimesFmModel.py` | `google/timesfm-3.0-pytorch` | `useTimesFm` (on) |
| `OrderStatistics Baseline` | `Baselines.ColumnFrequencyBaseline` | none | `useOrderStatisticsBaseline` (on) |

`Predictor.py` reads the three flags on every game, lottery and market. Admin › Parameters shows the two foundation rows under *Foundation models* on every game's page, where their switch is set by hand; the number games also give each row a sampled twin with its own temperature.

### How a forecast is made

- Every drawn position is one univariate series (position 1 of lotto over time, position 2, ...). The model returns a quantile curve for the next value; `src/foundation/quantile_labels.py` turns it into a probability per label of the game.
- The curve is anchored at the bounds of the game's own support (first label − 0.5, last label + 0.5) before interpolating, so tail mass is spread over the stretch it occupies and not folded onto the first and last label.
- `foundationContext` (default 512) is the number of past draws either model is shown.
- Both are thin subclasses of `FoundationModel`, which owns the worker, the cache and the ticket construction. They expose `run()`, `score_positions()` and `score_numbers()` like any other model, including the main/special split.
- Positional games: the most likely value per slot, in drawn order, duplicates allowed.
- Set games: one distinct number per position, each slot's best value that is not used yet and lies above the previous pick.
- Exact ties within a slot go to the value closest to the slot's own mean, then the lower value.

### Where the model runs

The foundation libraries need a newer numpy than the pipeline's TensorFlow, so they live in their own directory and never in the pipeline's interpreter.

- Library directory: `/root/.foundation-libs`, or the path in the `FOUNDATION_LIBS` environment variable.
- A small worker process (`src/foundation/chronos_forecast.py`, `src/foundation/timesfm_forecast.py`) puts that directory on its path and exchanges JSON lines over stdin/stdout.
- The worker stays warm for the life of the model object. It is launched with `PR_SET_PDEATHSIG` and closed at interpreter exit, so no worker outlives its parent.
- The first call waits up to 300 s for the model to load; a later request up to 120 s.
- Missing libraries, missing weights, a worker crash or a timeout produce no ticket and one log line; the row is absent that day and nothing else is affected. `close()` re-arms the model, so a transient failure on one game does not drop the row for the next.
- `Predictor.py` closes the worker after each game's row.

### Where the weights come from

The worker loads the weights from the machine's local Hugging Face cache and never from the network: the line to the outside carries 1 MB/s in total, and a download inside a nightly run would take all of it and outlast the 300 s start.

- **Offline.** `FoundationModel` starts the worker with `HF_HUB_OFFLINE=1`, whatever the pipeline's environment holds, and each worker script sets it again itself, so a direct call is offline too. The worker reads a snapshot folder of the cache (`~/.cache/huggingface/hub/models--<organisation>--<name>/snapshots/<revision>/`, or under `HF_HOME` / `HF_HUB_CACHE` when set) and opens no network connection.
- **Pinned revision.** Each worker script names the revision it loads (`PINNED_REVISION`):

  | Model | Pinned revision | Files | Override |
  |---|---|---|---|
  | `amazon/chronos-2` | `915ec4364a8c2ad819c5cbfaf17fb092943969b0` | `config.json`, `model.safetensors` (478 MB) | `CHRONOS_REVISION` |
  | `google/timesfm-3.0-pytorch` | `297aa8f81ab7e152fa70c00de64e2da596d50572` | `config.json`, `model.safetensors` (1.32 GB) | `TIMESFM_REVISION` |

- **Fallback.** When the cache does not hold the pinned revision, the worker loads the revision the cache's `refs/main` names and says so in one line, so a machine with another snapshot keeps working. On the main server the older snapshots (`29ec3766…` of Chronos-2, `43046b85…` of TimesFM-3) link to the same weight file as the pinned ones.
- **One line per start.** The worker's first reply names the revision it loaded and `FoundationModel` logs it: `Chronos Model: amazon/chronos-2 revision 915ec436… loaded from the local cache`, or the fallback line with both revisions. Every forecast reply carries the revision too.
- **Weights absent.** A cache without the model gives one line that names the model, the cache folder and this page, and no download attempt; the row is dropped for that game, as with missing libraries.
- **The one switch.** `FOUNDATION_ALLOW_DOWNLOAD=1` in the environment of the process that starts the worker lets a worker fetch a revision its cache lacks, through `huggingface_hub`, with no rate limit. No scheduled job sets it; the documented way to get weights is the rate-limited fetch below.

Install, once per machine:

```
python3 -m pip install --target /root/.foundation-libs --index-url https://download.pytorch.org/whl/cpu torch
python3 -m pip install --target /root/.foundation-libs chronos-forecasting
python3 -m pip install --target /root/.foundation-libs --no-deps timesfm==3.0.2
```

The second command pulls the CUDA build's dependencies although torch is the CPU wheel; `rm -rf /root/.foundation-libs/nvidia /root/.foundation-libs/triton` reclaims that space without affecting forecasting.

### Fetching the weights

The weights are fetched once per machine, beforehand and by hand, at 950 kB/s like the language models ([tuning](tuning.md), LLM manager), and while no other download runs: the limit is on the line, not per download. The installed `huggingface_hub` (1.32.0) has no speed limit of its own, so `curl` writes the two files of the pinned revision into the cache layout:

```
fetch() {  # fetch <repository> <revision>
  dir="${HF_HOME:-$HOME/.cache/huggingface}/hub/models--$(echo "$1" | sed 's#/#--#g')"
  mkdir -p "$dir/snapshots/$2" "$dir/refs"
  for f in config.json model.safetensors; do
    curl -fL --retry 20 --retry-delay 30 --limit-rate 950k -C - -sS -o "$dir/snapshots/$2/$f.part" "https://huggingface.co/$1/resolve/$2/$f" || return 1
    mv "$dir/snapshots/$2/$f.part" "$dir/snapshots/$2/$f"
  done
  printf %s "$2" > "$dir/refs/main"
}
fetch amazon/chronos-2 915ec4364a8c2ad819c5cbfaf17fb092943969b0             # 478 MB, about 8 minutes
fetch google/timesfm-3.0-pytorch 297aa8f81ab7e152fa70c00de64e2da596d50572   # 1.32 GB, about 23 minutes
```

`-C -` resumes an interrupted file. A file gets its name only when it is complete (`.part` until then): a worker takes a snapshot that holds both file names, so a half-fetched weight file under its final name would be loaded and fail instead of falling back to the snapshot the cache already has. A machine on the local network takes a snapshot from a machine that holds it instead, with no traffic to the outside; `-L` copies the files the snapshot's links point at:

```
ssh <host> mkdir -p .cache/huggingface/hub/models--amazon--chronos-2/snapshots
rsync -aL ~/.cache/huggingface/hub/models--amazon--chronos-2/snapshots/915ec4364a8c2ad819c5cbfaf17fb092943969b0/ \
  <host>:.cache/huggingface/hub/models--amazon--chronos-2/snapshots/915ec4364a8c2ad819c5cbfaf17fb092943969b0/
```

The pip commands above are downloads too (about 630 MB installed) and fall under the same rule.

### Live day only

The two foundation rows are built for the live day only, never inside a history rebuild: the rebuild runs its statistical step in a pool of spawned processes and a worker in each would multiply the memory use. A rebuilt day therefore has no `Chronos Model` or `TimesFM Model` row. The baseline row is built on rebuilt days too.

### The baseline

On a sorted set game the per-position series are order statistics: position 1 is the minimum of the draw, so its distribution is predictable without the draw being predictable. `OrderStatistics Baseline` is therefore the row both foundation models have to beat.

- Set games: the historical mode of each position.
- Positional games: each column's own mode with repeats kept in their slots, ties to the lowest value (`Baselines.positional_column_frequency_ticket`).

### As a meta-learner feature

- `ModelFactory.BASE_MODEL_NAMES` includes `Chronos Model` and `TimesFM Model`. The Chronos column is on by default (`useChronosFeature`), the TimesFM column off (`useTimesFmFeature`); either exists only when the libraries are installed.
- The two column switches are not the rows' switches. They are read on every game where a score table is collected (`ModelFactory.build_models` and `expected_model_names`: the meta-learner training, the quantum tuner, the keno sub-selection table, the Sunday market report, the feature control), and not by `Predictor.py`, which serves the columns the trained meta-learner names. Admin › Parameters shows them and `foundationContext` on the shared card, not to be set by hand.
- A machine with the libraries and without a model's weights still expects the column: every forecast fails, the log says so once, and the column is all zeros.
- The Backtester forks its worker pool, and a forked child must neither use the parent's worker nor start its own. `ModelFactory.prepare_foundation_scores` forecasts every day a backtest will ask for up front in the parent, closes the worker and switches the model to cache-only; a day nobody precomputed returns no signal.
- A foundation model is recognised by its `IS_FOUNDATION_MODEL` attribute, and `_start_worker` refuses when the model is used in a process other than the one that built it.
- `foundationContext` is part of the score-table cache fingerprint.
- Self-check: `python3 src/FoundationModel.py <game>` precomputes, forks children and asserts they served from the cache and started no worker.

## Council rows (`CouncilRows.py`, `src/CouncilTicket.py`)

Rows whose ticket comes from local LLMs, on the seven lottery games. They are scored and ranked like every other row.

The row models are a set of their own (`src/llmCouncil/rows.json`), larger than the models the Council pages ask (`src/llmCouncil/config.json`): three 8B models on the GPU worker, two larger ones and the head on the CPU worker, each from a different lab. They answer with thinking switched off, which is set in their services' presets.

Two kinds:

- **`Council (record): …`** One row, from the member the config names as `record_member`. The LLM reads the last 8 draws (5 for Keno), and for the ten best-ranked rows that play today: how many numbers each had right on those draws and what it plays for the next draw. It is a meta-learner done by an LLM; its comparison is `WeightedEnsemble Model` and `RL Ticket Model`. The risk to read for is that it follows whichever row did well lately: every model given this question answers with the leading row's ticket or close to it, which is why one member answers it and not all.
- **`Council (draws): …`** One row per member and one row named `combined`. The LLM reads only the last 30 draws (10 for Keno). On draws that test fair this is a biased random generator: it serves as a control, and its favourite numbers show as repetition.

The `combined` row is the head model choosing one ticket from a tally of what the members chose (which numbers, by how many members). It is made when at least two members gave a ticket. Without a `record_member` in the config every member answers the record question too and it gets a `combined` row as well.

### A valid ticket or none

The answer is one line, `TICKET:` followed by the numbers, the special numbers after a plus sign. `CouncilTicket.read_answer` accepts it only as a ticket of the game: the count, the range, no number twice in a set game. The ranges are today's rules (`CouncilTicket.GAMES`: the main ranges of `Helpers.MAIN_NUMBER_RANGES`, the Viking number 1-5). An answer that is not a ticket is asked again, at most three tries in all; the next try names what was wrong with the last and is asked at a temperature of at least 0.5. After three tries the row is absent that day, as a foundation row is.

One leniency: in a set game an answer that lists more main numbers than asked is cut to the first ones, since the question asks for the most likely first. Special numbers and the digits of a positional game are never cut.

Lotto is asked for nine numbers: the first six are the ticket, the other three its multi-pick. Keno is asked for twenty numbers in order; their first 5 to 10 are the tickets, in the sizes the day's other rows play.

### What is recorded

Each row carries `council`: the kind, the member, the model the endpoint reports, the temperature, the seed, the number of tries and a hash of the prompt. A member without a seed in the config gets one fixed by game, day, row and try. The prompts and every answer, refused ones included, are kept in `data/council/<game>/<day>.json`.

### Where they do not count

The Council rows are no input of another row: `SubsetEnsemble Model`'s member selection (`HyperoptEnsemble.py`), `RL Ticket Model` and its tuner, and the combination search leave them out. They are made after the day's other rows, so `WeightedEnsemble Model` never sees them.

### Forward only

They are made for the live day by a job of its own (see [operations](operations.md)) and never inside a history rebuild. A rebuild of a day that holds Council rows, `-r` included, puts them back unchanged.

## How predictions are combined

After the individual rows, several rows are built from other rows. They are additive: none of them changes the rows it reads.

### Order of a day

1. The deep-learning child process (light rows, the two LSTM rows, the heavy rows, the deep-learning memorise rows).
2. The statistical step: statistical models and their memorise rows, the foundation rows, the baseline, the market rows, the meta-learner rows.
3. The boosting rows, each followed by its memorise row.
4. The variant rows are taken aside (`holdVariantRows`).
5. `numberFrequency`, then `WeightedEnsemble Model`, `SubsetEnsemble Model`, and `RL Ticket Model` (or `RL Position Model`).
6. The variant rows are put back and the sampled rows are added.
7. Rows that ran on a manual override are labelled, and the day file is written with a `madeAt` UTC stamp.

### WeightedEnsemble Model

A weighted vote over the day's rows.

- **Weights**: each row's score in `bestParams_<game>.json["modelScores"]`, min-max scaled to `[1, 2]`, so a poorly scoring row is outweighed and never zeroed. A row without a score gets weight 1.
- **Set games**: `Helpers.count_number_frequencies_from_new_prediction` counts every number suggested by any row or subset, weighted; `addWeightedEnsemblePrediction` turns the vote into a ticket. Main numbers and special columns are voted on separately and concatenated, so a special slot cannot be crowded out by the main range.
- **Keno**: the row also produces the `use_5` .. `use_10` sub-selections, drawn from the vote's scores (`weightedEnsembleSubsetMode`, default `softmax`; `weightedEnsembleSubsetTemperature`, default 0.5).
- The weighted frequency is stored as the day's `numberFrequency`.

On **positional games** the row is a vote per slot (`Helpers.build_positional_vote_predictions`, `VoteRows.positional_vote`):

- The voters are the rows that own a per-position model, `POSITIONAL_VOTE_DEFAULT_ROWS` in `src/VoteRows.py`: `Markov Model`, `MarkovMonteCarlo Model`, `PoissonMonteCarlo Model`, `LaplaceMonteCarlo Model`, `XGBoost Model`, `LightGBM Model`, `CatBoost Model`. Aggregate rows and the deep-learning rows do not vote, so no signal is counted twice.
- Each voter votes for the value it put in each slot, weighted as above. The slot's value is the argmax; duplicates across slots and drawn order are kept.
- Ties on a lottery game go to the lowest digit.
- The row carries `positionConfidence` (the winning vote share per slot) and the day file a `positionFrequency` (one histogram per slot).
- Joker+ gets the vote rows only with `"useJokerplusEnsemble": true` in its parameters (see [scoring](scoring.md)).

The **market games** use the same per-slot vote over bins, with two rules of their own wherever a market vote is taken or scored:

- A tied slot goes to the tied bin nearest the middle of the bins, then the lower one, so a tie does not lean towards the most bearish call.
- `XGBoost Model` and `LightGBM Model` count as one voter, half the weight each when both vote (`MARKET_SHARED_VOTE_ROWS`).

Self-check: `python3 -m src.VoteRows`.

### SubsetEnsemble Model

The same vote, restricted to a searched subset of rows. `HyperoptEnsemble.py` selects the rows (see [tuning](tuning.md)) and writes `subsetEnsembleModels` and `subsetEnsembleWeighted` (default true) to `bestParams_<game>.json`; `addSubsetEnsemblePrediction` serves it through the same recipe (`Helpers.build_vote_ensemble_predictions`), so the served ticket is what the tuner scored.

- Not served until a selection of at least two rows exists.
- Skipped on a day one of the selected rows did not run: a vote among the rest would be a different ensemble under this row's name.
- A weighted selection is skipped on a day one member outweighs the others together (`VoteRows.effective_members`: its weight strictly above the sum of theirs), because the vote would then be that member's ticket. Exact equality is not a copy, and a flat vote cannot collapse. Keno is exempt: the sub-selections that are played are drawn from the vote's own scores.
- On positional games the per-slot vote runs over the selected rows, whichever rows the tuner selected.
- On the market games the vote is weighted by `subsetEnsembleWeights` once the tuner has written them (`modelScores` until then), and a selection of only XGBoost and LightGBM is one voter and skipped.
- Keno sub-selections use `subsetEnsembleSubsetMode` / `subsetEnsembleSubsetTemperature`, falling back to the weighted-ensemble keys.

### Meta-learner rows

A stacking meta-learner predicts `P(number is drawn)` from each base model's own per-number score instead of a hand-weighted vote. Training is described on [tuning](tuning.md); the quantum rows on [research](research.md). `Predictor.py` serves a row when its artifact exists under `data/models/<game>/`, and skips the row otherwise.

| Row | Artifact |
|---|---|
| `MetaLearner Model` | `meta_learner.joblib` |
| `MetaLearnerV2 Model` | `meta_learner_v2.joblib` |
| `QuantumMetaLearner Model` | `quantum_meta_learner.joblib` |
| `QuantumVQC Model` | `quantum_vqc_meta_learner.joblib` |
| `ClassicalSVM Model` | `classical_svm_meta_learner.joblib` |

- **Base models** (`ModelFactory.BASE_MODEL_NAMES`): Markov, MarkovMonteCarlo, MarkovBayesian, MarkovBayesianEnhanced, PoissonMonteCarlo, PoissonMarkov, LaplaceMonteCarlo, XGBoost, Chronos, TimesFM (opt-in) and, on the market games, the four market rows. `HybridStatisticalModel` is excluded because it is itself a vote over several of these. On positional games MarkovBayesian, MarkovBayesianEnhanced and PoissonMarkov are left out as well.
- **Features** come from the artifact's own `feature_names`, so an artifact never asks for a column it was not trained with. A feature with no model instance is served as 0.0.
- Base-model scores are computed once per distinct feature set and shared by the rows that use it.
- **Set games**: the top numbers by the model's ranking score (`QuantumModels.rank_numbers`: the SVM decision function for the quantum-kernel and classical SVM rows, the readout logit for the VQC, the predicted probability for the others), stored most-probable-first. A second, separately trained model in the same artifact ranks the special column(s); the specials are stored in its rank order too.
- **Keno**: sub-selections from the predicted scores, with `<row>SubsetMode` / `<row>SubsetTemperature` keys (`metaLearner…`, `metaLearnerV2…`, `quantumMetaLearner…`, `quantumVqc…`, `classicalSvm…`; defaults `softmax` and 0.5).
- **Positional games**: a positional artifact holds one model per slot and serves the per-slot argmax in drawn order, ties to the lowest value, duplicates kept; on Joker+ the sign comes from the artifact's special model. A non-positional artifact on a positional game is refused and the row skipped.

### Manual overrides

`Predictor.py` reads its parameters through `readServedParams`, which applies the manual overrides of `src/ParamOverrides.py` on top of `bestParams_<game>.json` and logs each one. A row that ran on an overridden key is marked `"manual": [keys]` in the day file. The Parameters page that sets overrides is on [tuning](tuning.md).

## Variant rows: settle, memorise, sampled

Every model is tracked in up to three forms (`src/RowVariants.py`). The name separator is ` · `.

- **settle**: the row under its own name, the ticket of its highest scores.
- **`<row> · Memorise`**: the model made to fit the recent draws as closely as it can.
- **`<row> · Sampled`**: a ticket drawn from the row's own scores instead of their top.

Variant rows carry `variant` and `parent` fields. A variant never gets a sampled twin.

### Memorise rows

`useMemoriseRows` (default true) switches them off for a game. They are never built on the market games.

- **Deep learning**: `LSTM Base Model` and the six prefixed rows (not `LSTM Smoothed Model`). A fresh shallow network (64 units, one layer; the LSTM with one LSTM and one bidirectional layer) with no dropout, L2 or label smoothing, new weights every day in `data/models/<folder>_memorise`, trained without early stopping or the learning-rate schedule until `DL_MEMORISE_SECONDS` (120 s) run out. They train after every settle row, so a deadline kill costs a memorise row first.
- **Statistical**: Markov, MarkovMonteCarlo, MarkovBayesian, MarkovBayesianEnhanced, PoissonMonteCarlo, PoissonMarkov and LaplaceMonteCarlo, when the settle row exists. The same model on the last `memoriseWindowDraws` draws only (default 30, `Helpers.recent_window`), alpha 1, minimum occurrences 1, no smoothing.
- **Boosting**: a fresh model with deep unregularised trees (depth 8, 300 rounds, learning rate 0.3, no minimum child weight, no L2, no subsampling); nothing is saved. CatBoost's memorise rows are built only with `memoriseCatBoost` true (default false).

### Sampled rows

Built on the five probability-order games only (vikinglotto, euromillions, eurodreams, keno, lotto), for every row that stored scores; a row without scores, such as `HybridStatisticalModel`, gets none. For Markov, MarkovBayesian and MarkovBayesianEnhanced, whose settle ticket is their top n, the sampled row is the source of variety.

- The scores are shifted to be non-negative and a ticket is drawn without replacement with `p_i ∝ s_i^(1/T)`.
- `T` is the row's temperature in `sampleTemperatures` (a map of row name to temperature), default 1. `T` at or below 0.01 gives the settle ticket; a high `T` approaches uniform.
- The draw is seeded by game, draw date and row name, so a saved ticket is reproducible.
- Keno sub-selections are the first numbers of the sampled ticket; lotto's extra numbers are drawn from the remaining numbers.
- The row stores `sampleTemperature` and the `scores` it was drawn from.

Self-check: `python3 -m src.RowVariants`.

### Where variants do not count

`Predictor.holdVariantRows` takes the variant rows aside while the vote chart (`numberFrequency`), the vote rows, `SubsetEnsemble Model` and the RL row read the day; the RL row's training history skips them too. In `modelPerformance.json` they are ranked after every other row and marked `variant`, and they stay out of the per-row chance test's family and the combination search (see [scoring](scoring.md)).

## History rebuild & model-weight reuse (operational behavior)

### Command-line flags of `Predictor.py`

| Flag | Default | Meaning |
|---|---|---|
| `-g/--games` | all eleven games | comma-separated games to run |
| `-d/--days` | 31 | how many recent draws the gap check and a rebuild cover |
| `-r/--rebuild_history` | false | overwrite the last `-d` draws |
| `-a/--ai` | false | run the heavy deep-learning rows |
| `-b/--boost` | true | run the boosting rows |
| `--dl-model-seconds` | 240 | training budget per deep-learning model; 0 = no budget |
| `--dl-timeout` | 0 | hard deadline of the deep-learning child in seconds; 0 = automatic |
| `-s/--save` | true | push the results to git |

How runs are started and scheduled, and the process lock, are on [operations](operations.md).

### Gap recovery

Gap recovery is automatic and does not overwrite complete files.

- The run anchors on the newest complete day file (complete = it has `labels`) and builds every draw after it, however large the gap. It scans the game's actual draw dates, so games with a few draws a week are handled.
- It also fills holes within the last `-d` draws. A half-built file counts as a hole and is repaired.
- A game without any day file gets the last `-d` draws; a new market game gets deep-learning rows on its newest day only.
- `update_matching_numbers` re-links the prediction-versus-result chain across old and new files afterwards.
- `-r/--rebuild_history` regenerates and overwrites the last `-d` draws, existing files included.

A rebuild runs in two steps: the statistical step for all days in a pool of up to eight spawned processes, then deep learning, boosting and the combining rows day by day in one process.

A rebuilt day is fitted as a live run of that day (`src/RebuildWindow.py`):

- Its rows see the draws up to and including its own, the draws a live run of that day had. The newest rebuilt day sees every draw.
- The rows that learn from stored days (the RL rows) read the day files up to and including the rebuilt day's own, whose played tickets are linked from the day before first; the files of later days are hidden. A day that follows a rebuilt one is linked to it as soon as that one is finished. Their stored policy has seen later days, so every rebuilt day but the newest trains its policy from zeros and leaves the stored one untouched (see `RL Ticket Model`).
- Every day file records `fittedThrough`, the date of the newest draw its rows were fitted on: the file's own date. A file without the field is older than the field; a rebuilt one among those was fitted through the draw before its own.

What a rebuild cannot give back: the values, weights and artifacts of the day itself (it runs with today's), the foundation rows, and for a day that is not the newest the history window of the deep-learning rows, which is counted back from the newest draw.

### The daily deep-learning time budget

Deep learning is opt-in per run, time-boxed and crash-isolated.

- `-a true` enables the heavy rows (the two LSTM rows, TCN and the two unified rows). The three light rows and their memorise rows run without it.
- **Per-model budget** (`--dl-model-seconds`, `src/TimeBudget.py`): at the budget, training stops the way an early stop does. Keras still runs the epoch's validation, `EarlyStopping` puts the best epoch's weights back and `ModelCheckpoint` has saved the best epoch, so the model still predicts; only training quality degrades. The check runs after every batch, so a model can overrun by one batch, and the first batch of a freshly compiled graph is the expensive one.
- **One child process per day**: all deep-learning training of a day runs in a one-shot spawned child. Its memory is released when it exits, and a crash of the child (an out-of-memory kill, for instance) costs that day only the deep-learning rows it had not finished.
- **Order in the child**: light rows, then the two LSTM rows, then TCN and the unified rows, then the memorise rows.
- **Checkpoints**: the child writes its finished rows after every model to `data/hyperOptCache/dl_partial_<game>_<pid>_<ns>.json`. A marker ties the file to its game and day, so a leftover from a crashed run is never served; stale files are removed at the start.
- **Hard deadline** (`--dl-timeout`): at the deadline the child is killed and the rows it had finished are kept (`Recovered N deep learning row(s)` in the log).

The automatic deadline is

```
settle models x (--dl-model-seconds + 60) + memorise models x (120 + 60) + 120
```

The 60 s per model cover data load, graph compilation, prediction and save, which run outside the training budget; the last 120 s are the child's start-up. At the defaults a lottery game with `-a true` has eight settle and seven memorise models: 8 x 300 + 7 x 180 + 120 = 3780 s (63 minutes). `--dl-model-seconds 0` disables the automatic deadline as well.

Each model's total time for the day is logged (`LSTM Base Model: 187s`: load, training, prediction and save together); that is the number to tune the budget on.

## Advanced Architectural & Security Research

These rows run in the daily pipeline as tracked prediction rows or monitoring layers, and are scored and ranked like every other row.

### Structural & graph-based analysis: `GNN Model` (`src/GNN.py`)

Numbers are nodes in a co-occurrence graph built from the training history with exponential recency weighting (`gnn_decay`). Stacked graph-convolution layers (a GCN written in Keras, no extra dependency) learn per-number embeddings, and a window-conditioned readout turns them into the per-position softmax prediction. Keys `gnn_*`.

On the positional games (pick3, Joker+, the market games) the readout keeps each value's slot: the slots' embeddings are placed side by side for each draw in the window, so a dependency on one position reaches the GRU. On the set games (lotto, EuroMillions, EuroDreams, Viking Lotto, keno) the draw is mean-pooled, because its order carries nothing. The positional readout has its own weights fingerprint (`positional_readout`), so weights of the pooled readout are not warm-started into it.

### Long-range temporal context: `Transformer Model` (`src/TransformerModel.py`)

Sinusoidal positional encoding and pre-LN self-attention encoder blocks over a longer window (default 30 draws). Attention can weight any draw in the window regardless of distance. Same output head, NaN and checkpoint handling and fingerprinted weights as the other deep-learning rows. Keys `transformer_*`.

### Ticket construction: `RL Ticket Model` (`src/RLTicketModel.py`)

The row does not predict numbers; it learns how to assemble a ticket from the day's other rows.

- **Policy**: a linear score per candidate number, tickets sampled without replacement (Plackett-Luce), trained with REINFORCE and a mean-reward baseline in pure numpy. Pick3 gets one softmax per position, so digits may repeat.
- **Features** per number: `voteShare` and `meanRank` over the day's other rows, `drawFrequency`, `drawsSinceSeen`, and a bias; z-scored within the day. The other rows of a stored day are read without the variant rows, the Council rows and the RL rows themselves (`RLTicketModel.feature_rows`): the RL row joins a day only after the RL step, so it is never a feature when the policy serves.
- **Reward**: the real payout on pick3 and keno (`Helpers.pick3_ticket_profit`, `keno_ticket_profit`), the main-ticket hit count elsewhere.
- **Training data**: the stored day files (`currentPrediction` rows and the real draw). During a rebuild the days after the rebuilt day are hidden; its own file is read, as on a live day.
- It runs after the vote rows, warm-starts from the policy in `data/models/rl_model`, and its training is wall-clock capped.
- **Policy stamp**: each saved policy records `trainedThrough`, the newest history day it has seen. A run with a cutoff (a history rebuild, a hole fill, a tuner walk) warm-starts from a stored policy, and saves over it, only when that day is before the cutoff. Otherwise it starts from zeros and leaves the stored policy as it is; a policy without the stamp counts as not earlier. The daily run always warm-starts from the stored policy and stamps it. So in a rebuild each day before the newest trains from zeros on the days before it, unlike a live row; the newest day of a rebuild warm-starts. The same rule holds for `RL Position Model`.
- The main ticket and the keno sub-selections are stored highest policy score first; each sub-selection is the head of the ticket. Without a trainable history the row falls back to the vote share, most-voted first.
- The policy builds the main numbers only. The special column(s) are the values the day's other rows put there most often (`RLTicketModel.voted_specials`, one vote per row, ties to the smaller value). A ticket without its full special column is scored on hits only (see [scoring](scoring.md)).
- Not built for Joker+. On the market games `RL Position Model` takes its place.

| Key | Default |
|---|---|
| `useRlTicket` | true |
| `rlTicketLearningRate` | 0.05 |
| `rlTicketEpochs` | 30 |
| `rlTicketSamplesPerDay` | 32 |
| `rlTicketTrainDays` | 120 |
| `rlTicketMaxTrainSeconds` | 60 |

The keys are tuned by `HyperoptRLTicket.py`; see [tuning](tuning.md).

### Position sizing: `RL Position Model` (`src/RLPositionModel.py`)

The market games' RL row learns how much to put on a call, not which bin to call.

- Its ticket is the `WeightedEnsemble Model`'s ticket (the same voters and vote rules). Its own contribution is `positions`: a size per instrument, from 0 (sit out) through 1 (the paper stake) up to 2.
- **Features**, in bin space: `upShare`, `consensus`, `garch`, `regime`, `vote`, `yesterday`, `recentAbs`, bias.
- **Policy**: a linear softmax over the sizes, trained with REINFORCE on the stored day files. The reward is a concave utility of the paper money, `money − riskAversion × money²`, so an intermediate size can be the right answer for an uncertain call.
- Without a trainable history and without a stored policy it falls back to size 1 where the vote is up and 0 where it is not.
- Weights in `data/models/rl_position`, stamped with `trainedThrough` as the RL Ticket policy; a run with a cutoff uses a stored policy only when it was trained before the cutoff. Self-check: `python3 -m src.RLPositionModel`.

| Key | Default |
|---|---|
| `useRlPosition` | true |
| `rlPositionLearningRate` | 0.05 |
| `rlPositionEpochs` | 30 |
| `rlPositionSamplesPerDay` | 16 |
| `rlPositionTrainDays` | 120 |
| `rlPositionRiskAversion` | 0.1 |
| `rlPositionMaxTrainSeconds` | 60 |
| `rlPositionSitOut` | false (true serves the row at size 0) |

How positions are settled and booked is on [markets](markets.md).

### Anomaly detection: `Autoencoder Model` (`src/AutoencoderAnomaly.py`)

A narrow-bottleneck conditional autoencoder that is both a tracked prediction row and an integrity monitor.

- After each training run it computes the reconstruction negative log-likelihood of every recent real draw and a rolling z-score.
- A strongly negative z means the real draw became easy to reconstruct (a predictability spike). That is the alert condition: the lowest z of the last 30 draws below −3.
- The day file stores it as `anomalyWatch`: `model`, `latest_z`, `min_z_recent`, `alert` and the last 120 `scores`.
- Its label smoothing defaults to 0, so the likelihood is not biased. Keys `autoencoder_*`.

### Entropy & divergence analysis

`Helpers.generate_model_performance_report` computes, per game over the last 60 scored draws: KL(recent ‖ full history) for drift, KL(recent ‖ uniform) and normalised entropy for the distance from a fair draw, and per model the KL between predicted and real numbers. Entropy near 1 and KL near 0 mean the process looks fair and stationary. Sustained movement is a signal for investigation, **not** proof of manipulation: rule changes, data artefacts and small windows all move these numbers. How the figures are shown and read is on [research](research.md).
