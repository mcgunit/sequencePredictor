# Models: how the predictions are made

This page describes every prediction row `Predictor.py` writes: the statistical models, the deep-learning and gradient-boosting rows, the foundation models, the rows that combine other rows (vote rows, meta-learner rows, reinforcement-learning rows), the variant rows, and how a day of predictions is built, time-boxed and rebuilt after a gap. How rows are scored and ranked is on [scoring](scoring.md), how their parameters are tuned on [tuning](tuning.md), the market games on [markets](markets.md), and how runs are started and scheduled on [operations](operations.md).

## The main idea

The project compares many independent prediction methods on lottery-style draws and on market games built in the same shape.

- Lottery games: `euromillions`, `lotto`, `eurodreams`, `jokerplus`, `keno`, `pick3`, `vikinglotto`.
- Market games: `crypto`, `shares`, `cryptoweek`, `sharesweek`, `cryptomonth`, `sharesmonth` (see [markets](markets.md)).

The research goal is **not** to predict jackpots. It is to test whether any game can be made profitable for the players over time and, if a model ever shows a reproducible edge, to understand why the process is predictable so countermeasures can be designed. Profit against the real payout or prize tables is the primary metric where one exists; hit averages are diagnostics (see [scoring](scoring.md)). Nothing on this page is a recommendation to play or to trade.

Every enabled method runs every time and stores its raw output as its own row in the day file (`data/database/<game>/<Y-M-D>.json`), so each method builds its own tracked history. Parameters and on/off flags are read from `bestParams_<game>.json`; a tuner changes a model's parameters, it does not switch models off.

### Two kinds of game

- **Set games** (lotto, euromillions, eurodreams, vikinglotto, keno): a draw is a set of distinct numbers, stored sorted.
- **Positional games** (`Helpers.POSITIONAL_GAMES`: pick3, jokerplus, crypto, shares and their week and month games): a draw is an ordered sequence. Tickets keep drawn order and may repeat a value (`[4,4,7]` is a real pick3 outcome).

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
| Council | `Council (record): <member>` (one member), `Council (draws): <member>` and `Council (draws): combined` (lottery games) |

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
  - **Positional games** keep per-slot sampling from each column's blended, tempered distribution, or the pair-scored joint where a pair weight is served (Joker+, crypto and the crypto week game). The pair term scores an ordered pair of digits by (w + m × a) / (W + a × span²) / m: w is the recency-decayed weight of the pair in either order, W the weight of all pairs, a = `markovSmoothingFactor`, span the number of digits in the range, and m is 1 for two equal digits and 2 otherwise. A ticket with equal digits or bins is therefore not marked down; until 28 December 2026 an equal pair was scored at half its chance. The pair table (`markovPairDecayFactor`, `markovPairScoringWeight`) is counted and read on positional games only.
  - On the served day the run logs how many of the next draw's columns found a kept context: `Markov: transition table found for X of Y columns, Z% fall back to the frequencies`. In within mode the line says `states` and counts those of both directions, twice the draw size.
- **MarkovMonteCarlo** wraps a `Markov` instance in column mode and votes over `markovMcNumSimulations` simulated tickets: 1,000, and 64,000 on EuroMillions, where the chain's scores are nearly flat and 1,000 tickets left the vote largely to chance (two runs of one day correlated at 0.72, at 0.99 with 64,000).
  - On set games each simulated ticket is drawn from the chain's per-number scores without repeats: a number's chance is proportional to its score share raised to 1 / `markovMcSoftMaxTemperature` (1 is the shares, below 1 sharper). The ticket is the most-voted numbers, most-voted first; equal votes go by the chain's score.
  - The votes are drawn once per history and settings, so `score_numbers` returns the votes the ticket was served on, and the Keno sub-selections are the ticket's first numbers. The score is given in votes per 1,000 tickets, whatever the number simulated.
  - On positional games its ticket is the per-slot mode of the simulated tickets, in drawn order.
- **MarkovBayesian** blends two parts into one per-number score.
  - The Markov part is a between-draw transition table: every number of a draw transitions to every number of the next draw, recency-weighted, rare transitions pruned at the minimum-occurrence threshold, each row renormalised. From the last draw each number's row is tempered on its log-probabilities (`markovBayesianSoftMaxTemperature`; 1 leaves it as it is, below 1 sharpens) and the rows are averaged.
  - The Bayesian part is a Dirichlet posterior over the game's number range: a uniform prior of one pseudo-count per number, updated with every draw in the window.
  - The score is alpha × the chain mass + (1 − alpha) × the posterior mean. On set games the ticket is the n best-scored numbers of the whole range, most-probable-first, and `score_numbers` returns the same score. Equal scores follow a random order drawn once per fit, never the smaller number.
- **MarkovBayesianEnhanced** uses the same between-draw table, weighted by 0.98 per draw of age (the weight of the later draw of each transition). It prunes a transition when its undecayed count is below the minimum-occurrence threshold (a count of draws) and normalises the decayed weights that remain. Its score is 1.5 × the Markov part's probability (tempered chain mass blended with the decayed frequencies) + 1.0 × the posterior mean; the ticket is the n best-scored numbers of the range, most-probable-first. Variety for both rows comes from their `· Sampled` rows.
- **PoissonMonteCarlo** counts, per position, how often each number was drawn over the newest `poissonMonteCarloNumberOfRecentDraws` draws (default 100) and serves the numbers with the highest rates. Nothing is sampled: the same history gives the same ticket, and variety is the `· Sampled` row's.
  - Set games: each position takes its best number the ticket does not hold yet. The ticket is stored most-probable-first by the number's rate summed over the positions, its share of the window's draws. `score_numbers` is that share; `poissonMonteCarloWeightFactor` is not read here. The Keno sub-selections are the ticket's first numbers.
  - Positional games: the highest rate per slot, in drawn order, repeats allowed. `score_positions` is the chance of at least one count, 1 − exp(−rate).
  - Equal rates go to the number seen more often in the whole window, then follow a random order seeded by the window, never the highest number.
  - `poissonMonteCarloNumberOfSimulations` is accepted and not read. Until 22 December 2026 the ticket was sampled.
- **PoissonMarkov** blends a PoissonMonteCarlo part and a Markov part with a tunable weight. `poissonMarkovWeight` is the Poisson share.
  - The Markov part is a `Markov` of its own, in column mode on the code's default settings; the tuned `markov*` values do not reach it. On set games it serves the n best-scored numbers and scores per number, as the Markov row does.
  - The score: each part's per-number scores are divided by their sum, then blended as `poissonMarkovWeight` × Poisson + (1 − `poissonMarkovWeight`) × Markov.
  - The ticket is the n best numbers of that blend, most-probable-first, so it is the top of `score_numbers`; the Keno sub-selections are its first numbers. `poissonMarkovNumberOfSimulations` is not read. Until 22 December 2026 the ticket was a vote between the two parts' tickets.
- **LaplaceMonteCarlo** fits each position with a Laplace distribution (centre the median, scale the mean absolute deviation from it, at least 0.1) over the recent draws, samples it, rounds each sample to the nearest number and redraws samples outside the history's range. `score_positions` is the exact probability of that sampling. `score_numbers` is the exact expectation of the simulated counts, summed over the positions, so it is the same on every run; the Keno sub-selections and the tie-break of `HybridStatisticalModel` read it. The ticket itself is still drawn at random from each position's three best values.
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

No set game's file holds `useMarkovMonteCarlo`, so `MarkovMonteCarlo Model` is not a served row on Lotto, EuroMillions, EuroDreams, Vikinglotto and Keno. There it is tuned and is a base-model column for the trained rows only; Pick3, Joker+ and the market games serve it.

### Defaults

A setting that `bestParams_<game>.json` does not hold is served at `src/ModelFactory.STATISTICAL_DEFAULTS`. The tuner scores the same values as the default, and a self-check holds the two together. The main ones:

| Setting | Default |
|---|---|
| Minimum occurrences | 1 (Markov, MarkovMonteCarlo, Hybrid), 0 (MarkovBayesian, MarkovBayesianEnhanced) |
| Markov: recency weight, blend, order, mode | 1.0, `linear`, 1, `column` |
| Markov: pair-scoring weight | 0 |
| Simulations | 1000 (MarkovMonteCarlo; the tuner and the reset set 64,000 on EuroMillions), 900 (LaplaceMonteCarlo, Hybrid) |
| PoissonMonteCarlo: window, weight factor | 100 draws, 1.0 |

**Stored but not read.** Older files hold settings that change no ticket and no score. Parameters lists them apart and refuses a manual value on them:

- on every game: `markovSubsetSelectionMode`, `markovMcPairDecayFactor`, `poissonMonteCarloNumberOfSimulations`, `poissonMarkovNumberOfSimulations`, `markovBayesianDecayRate`, `markovBayesianLambdaDecay`, `markovBayesianNgramOrder`, and the `TopK` of the six boosting rows;
- on the five set games: `markovSoftMaxTemperature`, `markovPairDecayFactor`, `markovPairScoringWeight`, `poissonMonteCarloWeightFactor`. Pick3, Joker+ and the markets read them.

The market rows' settings that no tuner searches (`regimeHmmFeatures` `returns`, `regimeHmmWindow` 1500) are in `ModelFactory.MARKET_FIXED_DEFAULTS`.

## Deep learning & boosting

All deep-learning rows frame the prediction the same way: a sliding window of `windowSize` past draws feeds the network, and the output is one independent softmax per slot (`Dense` then `Reshape((slots, classes))` then softmax on the last axis). That is "which value is most likely at this position", not a joint distribution over the draw. Special columns get their own output head with their own class range.

Common behaviour of every deep-learning row:

- Training uses `EarlyStopping(restore_best_weights=True)`, `ReduceLROnPlateau`, `ModelCheckpoint`, `TerminateOnNaN` and a wall-clock budget (see *The daily deep-learning time budget*).
- Weights are saved with a fingerprint of the architecture-shaping parameters (`<model>.weights.h5` and `<model>.fingerprint.json`). The next run loads them only when the fingerprint matches, so a tuned change of units, layers or window trains fresh instead of loading stale weights. The fingerprint also carries the class count (`num_classes`), so a change of a game's label range trains fresh once. Keys the LSTM network does not read are not part of it; an older file that names them is rewritten and the row keeps its weights.
- A row's history depth is `<prefix>_yearsOfHistory`, falling back to the bare `yearsOfHistory` (default 20); the LSTM rows use the bare key. The window starts on the calendar day of the newest draw, that many years earlier; for a newest draw of 29 February in a year that has none it starts on 28 February, the rule `src/MarketData.years_back` uses for the market history.
- On keno every row plays the subset sizes `getKenoSubsetSizes` returns: the sizes whose `use_5` .. `use_10` flag is true in `bestParams_keno.json`.
- **The ticket on the set games** (Lotto, EuroMillions, EuroDreams, Vikinglotto, Keno) is the top numbers by inclusion probability: each number's probability summed over the main positions, most probable first. Lotto's 7th to 9th numbers are the next three of the same ranking.
  - A single special (dream number, viking) is its position's most probable value. EuroMillions' two stars are the top two by probability summed over the two star positions, so a star is never played twice.
  - Positional games and the markets keep the most likely value per position, repeats included.
  - Serving, the deep-learning tuner and the deep-learning backtests use the same decode (`src/DeepLearningDecode.py`). Until 22 December 2026 the ticket was the most likely value per position with repeats refilled, so the hits of these rows, and of the vote rows that read them, break there.
  - The decode adds no lean of its own: its self-check runs it on 400 fair Lotto and 400 fair Keno histories. It does pass on a miscalibrated output. In a simulation on Keno, distributions 5% too flat held 0.03 edge numbers per ticket and 5% too sharp ones 1.56, where a fair ticket holds 0.57.
- Keno sub-selections of a deep-learning row are the first 5 to 10 numbers of its ticket.

### LSTM (`src/LSTM.py`)

`Reshape` (the window flattened to one symbol sequence) → `Embedding` → one `Bidirectional(LSTM)` layer → `Dropout` → `Dense` → per-position softmax heads. Metrics: accuracy, `digit_accuracy`, `any_digit_hit`.

- The network always has one recurrent layer and the Adam optimiser, without a regulariser. Six keys are stored and not read: `num_lstm_layers`, `num_bidirectional_layers`, `bidirectional_lstm_units`, `optimizer_type`, `l2Regularization` and `useFinalLSTMLayer`. Parameters lists them as *Stored but not read*, and a manual value on one is logged as without effect and does not mark the row manual. `lstm_units` and `windowSize` shape the network. The `SelfAttentionBlock` class in the file is not used by `create_model`.
- Two rows run on it (`Predictor.py` `LSTM_ROWS`):

| Row | Flag | Loss | Weights |
|---|---|---|---|
| `LSTM Base Model` | `useLstm` | plain categorical cross-entropy; the tuned `labelSmoothing` is stored but not applied | `data/models/lstm_model` |
| `LSTM Smoothed Model` | `useLstmSmoothed` | the same network on the same tuned keys, with `labelSmoothing` in the loss of both heads | `data/models/lstm_smoothed_model` |

- The LSTM keys in `bestParams_<game>.json` are unprefixed: `batchSize`, `epochs`, `num_lstm_layers`, `lstm_units`, `num_bidirectional_layers`, `bidirectional_lstm_units`, `optimizer_type`, `learningRate`, `dropout`, `l2Regularization`, `useFinalLSTMLayer`, `earlyStopPatience`, `reduceLearningRatePatience`, `reduceLearningRateFactor`, `windowSize`, `labelSmoothing`.
- A missing key falls back to `LSTMModel`'s own default and the run logs how many keys are untuned.
- The day file's `newPredictionRaw` and `labels` are those of `LSTM Base Model`.

### TCN (`src/TCN.py`)

A learned vector per drawn value, summed over the draw → stacked dilated-convolution `TCN` layers (the `keras-tcn` package) → two `SelfAttentionBlock`s (`MultiHeadAttention` + feed-forward + `LayerNorm`) → the state of the newest draw → per-position softmax heads. Loss: categorical cross-entropy with label smoothing. Metrics: accuracy, top-3 accuracy, `digit_accuracy`, `any_digit_hit`, `full_draw_accuracy`. Row `TCN Base Model`, keys `tcn_*`.

What goes in and what is read out are those of the [Transformer Model](#long-range-temporal-context-transformer-model-srctransformermodelpy) (`src/DrawEmbedding.py`): one table of vectors per position on the positional games; on the set games one table for all main numbers, one for each special column, and a score per number that all places share. On the set games it is another network, so a planted control on Pick3-shaped draws does not speak for it there; it is checked on the game's own shape ([planted control](#planted-control-srcplantedcontrolpy)).

**What it was shown to see** (26 December 2026, made-up draws, the default settings, three seeds that were not used in choosing the network; nine for the present form on the 28% pattern; the share of what there is to gain in brackets):

| Made-up draws | Form before 26 December | Present form |
|---|---|---|
| Pick3 shape, a digit is the previous one plus 1 on 55% of the draws | 3 of 3 (46%) | 3 of 3 (80%) |
| the same on 28% | 0 of 3 | 9 of 9 (28%) |
| the same on 19% | 0 of 3 | 0 of 3 |
| the same rule from the next position, 55% | 3 of 3 (48%) | 3 of 3 (78%) |
| Joker+ shape, 55% | 3 of 3 (20%) | 3 of 3 (59%) |
| Keno shape, every number drawn comes back one higher with probability 0.5 | 0 of 3 | 3 of 3 |
| the same with probability 0.3 | 0 of 3 | 0 of 3 |
| Fair draws, Pick3, Joker+ and Keno shape | 0 of 9 false alarms | 0 of 12 false alarms |

The Keno lines count the loss alone. With the learning check's second reading the row sees probability 0.3 in 3 of 3, 0.2 in 1 of 3 and 0.1 in none ([planted control](#planted-control-srcplantedcontrolpy)).

The default window is 4 draws, so a rule from five draws back is out of reach. At a window of 12 the present form sees it in 3 of 3 (29%, measured at a dropout of 0.1); the form before was blind there. On fair Keno-shaped draws its loss is 0.030 nats per position above that of the frequencies, against 0.025 for the form before. Self-check: `python3 -m src.TCN`.

### UnifiedLstmTcn / UnifiedLstmGruTcn (`src/UnifiedLstmTcn.py`, `src/UnifiedLstmGruTcn.py`)

Architectural fusion rather than an ensemble. A draw goes in as the sum of one learned vector per drawn value (`src/DrawEmbedding.py`, as in the TCN and Transformer rows). A `Bidirectional(LSTM)` branch and a stacked `TCN` branch (plus a `GRU` branch in the three-branch model) read the window side by side and are **concatenated** before the shared attention, so the branches' representations mix before the prediction is made. The ticket comes from the state of the newest draw, after it has looked at the whole window. Rows `UnifiedLstmTcn Model` and `UnifiedLstmGruTcn Model`, keys `unifiedLstmTcn_*` and `unifiedLstmGruTcn_*`. Loss and metrics as the TCN.

- On the set games all main numbers share one table of vectors, and each number also gets one score for the whole ticket. This is another network than on the positional games.
- On a fresh start the learning rate rises to its own value over the first five epochs (`LearningRateWarmUp`). At full rate from the start the network can fall into one output for every window and stay there. A run that goes on from stored weights trains at the row's own rate from its first batch; the fresh challenger rises again.
- This form dates from 28 December 2026 (`READER_METHOD`). Until then the row answered from the average state of the window, and on Keno-shaped draws with a strong planted rule it gave the most frequent numbers. Its *counts-only* readings on Keno up to that date say nothing about the draws.

**What they were shown to see** (28 December 2026, made-up draws, the 240 s budget on the GPU worker, two seeds each and three on Pick3). *Hits* is the share of the drawn numbers in the row's top numbers. z is the learning check's second reading, which passes above 3; on Pick3, where the check does not make that reading, it was worked out for the test.

| Made-up draws, settings | UnifiedLstmTcn | UnifiedLstmGruTcn |
|---|---|---|
| Keno shape, every number comes back one higher with probability 0.5, defaults (most frequent numbers 29%, knowing the rule 59%) | learns 2 of 2, hits 41-42% | learns 2 of 2, hits 43% |
| Lotto shape, the same, defaults | z 18 and 18 | z 21 and 17 |
| EuroMillions shape, the same, defaults | z 2 and 16 | z 20 and 16 |
| Vikinglotto range on 520 draws, more than the game has, the same, defaults | z 3 and 5 | z 7 and 7 |
| EuroDreams shape, the same, defaults | z 1 and -1 | z 2 and 1 |
| Pick3 shape, a digit is the previous one plus 1 on 28% of the draws, served settings | learns 2 of 3 | learns 0 of 3, z 9 to 14 |
| Fair draws, Keno, Lotto and Pick3 shape | no false alarm in 15 | no false alarm in 15 |

- Four warm-started days in a row on fair Pick3, Lotto and EuroDreams draws, three seeds of both rows: no false alarm either (no `learns`, highest second reading 1.9).
- On EuroDreams (about 325 draws) `UnifiedLstmTcn Model` saw nothing at the two settings tried, so its *counts-only* there says nothing about the draws.
- At Vikinglotto's own length (318 draws) the planted control calls `UnifiedLstmTcn Model` blind at the defaults too: 2 of 6 seeds saw the strongest rule. `UnifiedLstmGruTcn Model` passes in 5 of 6 (z 3.7 to 5.4). At the settings served until 28 December neither saw anything (0 of 6 and 0 of 3). All on this server's CPU, two days each.
- The slow start costs epochs. On the Lotto shape `UnifiedLstmTcn Model` stands at z 4 to 7 after 60 epochs, against 12 to 18 without it and 7 to 19 when it may run on (73 to 96 epochs). A control that stops at 60 epochs therefore understates the row.
- `UnifiedLstmGruTcn Model` on Pick3 reads the 28% rule, but it gets only 7 to 8 epochs in its budget at the served batch size of 4, and its loss stays above that of the frequencies.
- Joker+ and the market games were not tried with a planted rule in this form.

Self-checks: `python3 -m src.UnifiedLstmTcn`, `python3 -m src.UnifiedLstmGruTcn`.

### Light rows

`Transformer Model`, `GNN Model` and `Autoencoder Model` share the same `run()` interface and per-position softmax head, with a score per number added in every place on the set games. They are research probes (long-range attention, co-occurrence structure, anomaly detection) and run without `--ai`. They are described under *Advanced Architectural & Security Research*.

### Parameters of the prefixed rows

`Predictor.py` `UNIFIED_DL_MODELS` lists the six prefixed rows; `configureUnifiedModel` reads `<prefix>_<key>` with these defaults:

| Key | Default | Key | Default |
|---|---|---|---|
| `batchSize` | 32 | `epochs` | 1000 |
| `lstmUnits` | 32 | `gruUnits` | 32 |
| `tcnUnits` | 32 | `numTcnLayers` | 2 |
| `dModel` | 64 | `numLayers` | 2 |
| `ffnFactor` | 4 | `numHeads` | 2 |
| `keyDim` | 16 | `gcnUnits` | 32 |
| `numGcnLayers` | 1 | `embeddingDim` | 16 |
| `decay` | 0.999 | `latentDim` | 16 |
| `encoderUnits` | 64 | `numEncoderLayers` | 2 |
| `dropout` | 0.3 | `l2Regularization` | 0.0001 |
| `learningRate` | 0.0003 | `labelSmoothing` | 0.05 |
| `earlyStopPatience` | 20 | `reduceLearningRatePatience` | 5 |
| `reduceLearningRateFactor` | 0.5 | `windowSize` | 12 |

Three rows have defaults of their own over this table:

| Row | `windowSize` | `learningRate` | `dropout` | `l2Regularization` | Other |
|---|---|---|---|---|---|
| TCN | 4 | 0.001 | 0.3 | 0.00001 | |
| Transformer | 30 | 0.001 | 0.3 | 0.0005 | `batchSize` 16, `numHeads` 4, `keyDim` 32 |
| Autoencoder | 4 | 0.001 | 0.1 | 0.00001 | `labelSmoothing` 0.0 |

These defaults (23 December 2026) are settings at which each row passes the planted control below. Those of the TCN, the Transformer, the two unified rows and the Autoencoder were chosen on their earlier forms, except the dropout of the TCN (26 December 2026). The present forms were tried at them; what each sees there is under the row and under [planted control](#planted-control-srcplantedcontrolpy). At the defaults before them the TCN, both unified rows, the GNN and the Autoencoder could not learn a strong planted dependency. A row without tuned keys trains from fresh weights once when a default that shapes its network changes. `src/DeepLearningTuning.py` holds the same table for the tuner, and a self-check compares the two.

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
- the row fits the past more closely than a row with validation draws (overfitting). Its tickets on later draws are the only measure of it;
- the amount of training is set by the budget alone: each daily run trains on from the day before. The row's training record says how much there has been (see Weights stamp). A backtest or a tuner trial starts from fresh weights, so it does not measure a row that has trained on for weeks, and its record says which weights it used.

**One rule for the windows.** Every deep-learning row reads its validation the same way, served, tuned and backtested: one window per held-back draw. The draw is the target; the input before it reaches back into the training draws. No target is ever trained on.

**Too few draws to hold any back.** When the share gives fewer than 20 validation windows, or leaves no training window, nothing is held back. The row then trains on every draw, as with a share of 0, and is checked on its training draws. That is the case on cryptomonth (about 50 draws): a check on about ten draws reads nothing, and the newest draws would be missing from the training.

Until 28 December 2026 the rows other than the LSTM were served on windows whose input also lay after the split, while the tuner and the backtest read the present ones. The training draws were the same, except on cryptomonth.

The memorise rows follow the share of their row. The deep-learning tuner always asks for 0.2, because its score is read on the validation windows.

The other trained rows have no such setting: the boosting and statistical rows train on all their history, and the meta-learner and quantum rows are refitted on the full window after their holdout is scored.

### Warm-start guard

Each row trains on from its loaded weights. `Helpers.fit_with_warm_start_guard`, which every deep-learning row class trains through, scores the loaded weights on the validation split before `fit` and puts them back when no epoch's `val_loss` beats that score, so a daily run cannot drift away from the held-out draws.

- Both numbers include the L2 term, so they compare. The term slightly favours newly trained weights over long-trained ones: it decided 4 of 20 cases in the audit of 28 December 2026, by 0.0003 to 0.0014 nats, and blocked no better epoch.
- The guard does not ask how good the loaded weights are. That is what the fresh challenger is for (next section).
- A run that ends on NaN gets the loaded weights back; a freshly initialised model is not guarded.
- One log line per row says which way it went: `Warm-start guard (<row> <game>): ...`.
- `last_val_loss`, which the tuner reads, is the `val_loss` of the weights actually served.
- The fingerprint carries `weightsVersion` (`Helpers.WEIGHTS_VERSION`, 2). Weights saved under another version train fresh once.

### Weights stamp (`src/WeightsStamp.py`)

Saved weights have seen every draw they were trained on. A stamp beside the model file (`model_<game>.keras.stamp.json`) records through which draw that is, so a run for a past day never starts from weights that have seen later draws.

- **The stamp** holds `fittedThrough` (the newest draw trained on), `freshStart`, `cumulativeEpochs`, `runs`, `epochs`, `aboveCounts`, `challenged` and `savedAt`. Weights older than the stamp carry `countedFrom` in place of `freshStart`: their epochs are counted from the first stamp only.
- **A past run** is one whose newest draw is at or before `fittedThrough`: a rebuild, a hole fill, or a day made again. It trains from fresh weights in a temporary folder. The stored weights, stamp and model file are left as they are, and the folder is removed afterwards. Folders left by a killed child are swept after 24 hours.
- **Weights without a stamp**: a run that hides draws leaves them alone; a live run trains on from them and writes the first stamp.
- A run whose training the warm-start guard put back adds no epochs.
- **The fresh challenger.** A row can stay for weeks on weights that are worse than the plain frequencies, because no epoch of a day beats them. `aboveCounts` counts the runs in a row whose validation cross-entropy without the L2 term stood more than 0.01 nats above that of the frequencies; a better run, or one without such a reading, sets it to 0. After seven, the next run also trains once from fresh weights on the same budget and keeps whichever has the lower cross-entropy without the L2 term (`Helpers.challenge_with_fresh_weights`). `challenged` is the draw of the last try; the next one comes 30 days later at the earliest. It is also written just before the second training starts, so a run that is killed during the try does not try again the next morning. A row that lands as high from a fresh start is therefore not restarted every day. A past run never tries.
- **The training record** (`trainingRecord` on the row in the day file, `training_record` in `modelPerformance.json`, one line in the Models drawer) carries these figures, whether the run warm-started, whether it saved over the live weights, and the validation share (0 when too few draws were held back to check on, whatever the setting says). On a run that tried a fresh start `challenge` says which weights stayed and both losses. Nothing ranks on it.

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
- `spread`: the largest and the mean difference of one probability between two validation windows. One ticket on every window says only that the most likely value does not change; the probabilities can still follow the input.
- `bestCase`: the smallest pattern these windows could show at all. When the next value is the previous one plus 1 on `chance` of the draws, at every position, a reader that knows the rule reads `learns` half of the time. At Pick3's size `chance` is about 13.5% instead of 10%. Null on the set games.
- `inputReading`: a second reading, on the set games only (below).
- `specialReading`: the same reading of the special numbers alone, on the four games that have them (below).

Neither `counts-only` nor one constant ticket is evidence that the draws are random. They say that this row showed no pattern; what it could have shown is the planted control's subject.

**The second reading** (28 December 2026). The loss charges a row for every probability it moves without need, so a row that clearly reads its input can still read `counts-only` on a set game: nine trainings on made-up Keno and Lotto draws with a strong rule all did. `inputReading` asks something else: are the numbers the row leans towards after a draw the ones that are drawn next?

- Per validation window from the second on: each drawn number's inclusion probability minus the row's own average for that number over the earlier windows, summed over the drawn numbers. `z` is the mean over the windows divided by its standard error.
- The average covers earlier windows only. An average over all of them holds later outputs that have already read the scored draw. On fair draws of the small games it gave a row that leans away from the numbers of the last 30 draws a z of about +4, and one that leans towards them about -4.
- The row is compared with itself, so an output that ignores its input gives 0, whatever the frequencies do.
- `reads` is true when `z` is above 3. On 166 trainings on fair Keno- and Lotto-shaped draws none passed and 4 were above 2; the rate of false passes is therefore at most about 2% (95% bound). On the nine trainings above all passed.
- `rowHit` and `countsHit` are the shares of the drawn numbers in the row's own top numbers and in the most frequent ones: the size of the effect, not the test. `draws` is the number of windows.
- Main numbers only, and null on Pick3, Joker+ and the markets, where the loss has the power.

It leaves the verdict as it is and decides nothing; the tuner only records it. The pages tag such a row *reacts to the last draws, to be confirmed*. A pass says that the row reads its input, not that its tickets win. The same z the next day confirms nothing, because the two days share nearly all their windows.

**The special numbers** (29 December 2026). The stars, the dream number, the viking and the sign have an output head of their own. On the set games a rule in them alone reached the networks, but neither the loss nor `inputReading` reported it: with the stars following the previous stars half of the time, six of six trainings on the EuroMillions shape read `counts-only`. `specialReading` asks the question of the second reading for that head, on EuroMillions, EuroDreams, Vikinglotto and Joker+. It has the same fields, and it stands beside the verdict without deciding it.

- The sum over the windows is the same. The `z` is another one: it comes from the exact law of fair special numbers, in which every value (every pair of stars) is equally likely. It is the z of a normal law with the same chance.
- The mean over its standard error does not hold on heads this small. The check on that: 20,000 simulated fair histories for each of 14 kinds of output, among them outputs that lean to or away from recent values, copy or avoid the last one, drift, or jump at random.

| Game | Windows | Above 3, mean over standard error | Above 3, `specialReading` |
|---|---|---|---|
| EuroMillions, 2 of 12 | 208 | up to 0.31% | up to 0.20% |
| EuroDreams, 1 of 5 | 66 | up to 0.85% | up to 0.25% |
| Vikinglotto, 1 of 5 | 64 | up to 0.97% | up to 0.20% |
| Joker+, 1 of 12 | 700 | up to 0.43% | up to 0.20% |
| the fewest that are read, 1 of 5 | 20 | up to 1.99% | up to 0.18% |

- The worst cases of the plain z are outputs that avoid the last value. A normal law gives 0.13%.
- The law assumes that every value is equally likely. With one value drawn 1.2 times as often, an output that follows the recent frequencies still passes in at most 0.3% of simulated histories. An output that moves steadily towards that value over the windows passes in up to 5% (Joker+'s size). Such a pass points at uneven special numbers, not at a rule from one draw to the next.
- `rowHit` is the share of the drawn special numbers in the row's own top one (top two for the stars), `countsHit` that of the most frequent ones.
- Trained rows on fair draws: of 320 single-day trainings on the EuroDreams and Vikinglotto shapes (Transformer, TCN, GNN, Autoencoder, LSTM) one passed, at 3.07, and nine were above 2. The rate of false passes is therefore at most about 1.5% (95% bound). Of 52 trainings of two days on the three set games one passed, at 3.42.
- A row keeps the weights that do best on the very windows this reading uses, so a warm-started row can drift up a little. On 76 fair histories of ten days in a row the mean z rose by 0.27 (standard error 0.09) from the first day to the tenth, and none passed on any day.
- Null without special numbers and under 20 windows. A row without validation windows has no reading.

With fewer than 20 validation windows nothing is read: the verdict is `unchecked` with reason `too few validation windows`, `inputBlind` is false, and the losses and `sameTicket` are kept. On one or two windows the margin is out of reach for any row, and one repeated ticket would read as input-blind. The Models drawer tags such a row *not checked: too few validation windows*. Since 28 December 2026 a row that would hold back so few draws holds none back, so the tag is that of older day files.

On a game with a special era (VikingLotto; EuroMillions with more than about ten years of history) the special head's training frequencies are those of the windows it trained on, and validation windows whose target predates the era are not read. `specialReading` therefore never scores such a window.

A row with a validation share of 0, or with too few draws to hold any back, has no validation windows. It is read on all its training windows instead (`check_training`), with `basis: "training"` on the label and its numbers under `training`. A network can fit or memorise the draws it was trained on, so this evidence can never show that a row learns. The verdict comes from the loss alone:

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
- whether the two are equal and, per position, by how many draws the served value trails the counts value (`servedGap`). On Lotto, EuroMillions, EuroDreams, Vikinglotto and Keno the ticket is the top numbers by inclusion probability, so there the page calls this the *per-position argmax* rather than the served ticket;
- per position, the share of windows whose argmax is the counts value;
- the gap in draws between the two most frequent values per position;
- the mean KL divergence of the output from the frequencies, and the largest probability difference, also in standard errors.

When two values are only a few draws apart, an output that is the frequencies plus noise can serve either of them. The windows are read in blocks of 1,024, so the check adds about 25 to 50 MB on Keno's whole history (about 6,300 windows). The Models page tags such a row *no better than the frequencies on its training draws* and marks it *(training draws)* in the compact top-5 line. The deep-learning tuner never reads these numbers. In a backtest at share 0, each draw's line carries the verdict as `counts-only (training draws)` or `unchecked (training draws)`, outside the score. Before 20 December 2026 such a row carried a bare `unchecked`.

The check is stored on the row as `learningCheck` and carried into `modelPerformance.json` as `learning_check`, dated by the day file it was checked on. Past days cannot be labelled, because the day files do not keep the probabilities.

### Planted control (`src/PlantedControl.py`)

A `counts-only` label cannot tell "there is nothing to learn" from "this row cannot learn at these settings". The planted control separates the two: it trains the row at given settings on made-up histories that hold a known dependency.

- **The plant**: the next value at a position is the previous one plus one with probability ρ, and uniform otherwise. On ten values the most a row can gain is 0.626, 0.128 and 0.037 nats per position at ρ 0.5, 0.2 and 0.1. Two further histories exist: `cross` (the dependency runs through the neighbouring column) and `null` (fair draws).
- **On a set game**: every number of a draw comes back one higher in the next with probability ρ. In the pages' words that is how often a number follows one of the previous draw: at ρ 0.5, 0.2 and 0.1 59%, 40% and 34% of the time on Keno instead of 29%, and at 0.5 and 0.2 54% and 29% on Lotto instead of 13%.
- **From further back**: `lag5` plants the same rule from five draws back, on the positional shapes only. Mode `full` runs it and reports it on its own; it never decides *blind*.
- **In the special numbers** (29 December 2026): `special` keeps the main numbers fair and lets each special number come back one higher in the next draw with probability ρ. It runs on the game's own shape with its own special numbers, for every row, the LSTM rows included. At ρ 0.5 a star follows one of the previous draw 56.4% of the time instead of 16.7%, a dream number or a viking 60% instead of 20%, a sign 54.2% instead of 8.3%. A seed sees it when `specialReading` passes or the verdict is `learns`. Mode `full` runs it last, on the games with special numbers, and reports it on its own; it never decides *blind*.
- **The words**: for a digit the Models page gives the strength as how often the planted one comes: 55%, 28% and 19% of the time instead of 10% at ρ 0.5, 0.2 and 0.1.
- **The rule**: a strength passes when at least 2 of 3 seeds see the plant: the learning check reads `learns`, or on a set game its second reading passes (`byReading` counts the seeds seen by that reading alone). The ladder goes ρ 0.5, 0.2, 0.1 and stops at the first strength that fails.
- **The training**: two days, the first from fresh weights and the second warm-started, at most 60 epochs a day, 20% held back.
- **The label**: *sees a planted signal down to ρ x* or *blind at these settings*. The Models page shows the blind label in place of the counts-only words, and only while the control's settings are the ones served. When the last control ran at other settings, the label's tooltip says the row is not checked at the served settings. A control whose failed runs could have changed the outcome gives an error and no label.

It runs at the end of every deep-learning tuner study (`--planted-control off|strongest|ladder|full`, default `ladder`), on the settings the gate writes or, when the gate keeps what is served, on the run's best trial. It blocks nothing. By hand, with the record kept in `config/plantedControls.json`:

```
python3 -m src.PlantedControl --game pick3 --model unified_lstm_tcn_model --record
python3 -m src.PlantedControl --game keno --row "TCN Base Model" --record
python3 -m src.PlantedControl --game pick3 --record --mode full --jobs 3 --budget 7200
python3 -m src.PlantedControl --game eurodreams --plant special --record
```

`--plant special` runs the plant in the special numbers alone, six trainings per row. With `--record` it is added to the row's hand-run control when that one is current; without such a control nothing is recorded, because this plant gives no verdict on the row. A full control from before 29 December 2026 stays current on the pages without it. Another run with `--mode full --record` makes that control again.

`--row` takes the row's name as the pages show it.

Without `--model` it goes through every deep-learning row the game serves, skips those whose control is still current and starts no new row after `--budget` seconds. The rows with a recurrent layer come last (`RUN_LAST`): on the CPU, LSTM Base alone takes about two hours on Pick3. For those rows the command is better run without a budget, overnight. A control is current while the served settings and the version of the row's code (`ROW_CODE`) are the ones it ran at.

**What a pass says**: a dependency of this kind and size would be seen at these settings. It says nothing about a dependency of another kind, and nothing about the draws.

**What a pass does not cover**:

- *The game's shape.* A row that reads a set game's draw as a set of numbers (its module carries a `READER_METHOD` or `GRAPH_METHOD` mark: TCN, the two unified rows, Transformer, GNN, Autoencoder) is checked on that game's own shape: Keno 3,600 draws, Lotto and EuroMillions 1,040, EuroDreams 328, Vikinglotto 318, main numbers only. Joker+ has its own six-digit shape. The LSTM rows on the set games and every row on the markets are checked on the Pick3 shape (three digits), so a pass there says nothing about the row's power on that game.
- *The special numbers.* The ladder says nothing about stars, dream number, viking and sign. Only the plant `special` does, and it is not part of the ladder.
- *The validation share.* The control always asks for 20%, also for a row served at a share of 0.
- *The length of the history.* The control uses the shape's own number of draws, whatever `yearsOfHistory` is served. A change of the share or of the history length does not mark the control as outdated.

**What `blind` says**: the row's `counts-only` label is no evidence about the draws.

**On the set games** (28 December 2026, the code defaults, one day from fresh weights, three seeds): the seeds of three that saw the plant.

| Shape, ρ | TCN | Transformer | GNN | Autoencoder | UnifiedLstmTcn | UnifiedLstmGruTcn |
|---|---|---|---|---|---|---|
| Keno, 0.5 | 3 | 3 | 3 | - | - | - |
| Keno, 0.3 | 3 | 3 | 3 | - | - | - |
| Keno, 0.2 | 1 | 3 | 2 | - | - | - |
| Keno, 0.1 | 0 | 3 | 0 | - | - | - |
| Lotto, 0.5 | 3 | 3 | 3 | 3 | 3 | 3 |
| Lotto, 0.3 | 2 | 3 | 2 | 1 | 0 | 3 |
| Lotto, 0.2 | 0 | 3 | 1 | 0 | 0 | 0 |
| EuroMillions, 0.5 | 3 | 3 | 3 | - | - | - |
| EuroDreams, 0.5 | 1 | 3 | 3 | - | - | - |
| Vikinglotto, 0.5 | 1 | 3 | 2 | - | - | - |

- A dash was not run here; what the last three rows see on Keno is under the rows themselves.
- On Keno at ρ 0.3 and below only the second reading saw the plant.
- EuroDreams and Vikinglotto leave about 65 validation windows. A control there will call the TCN blind.
- These are single days; the recorded control trains two.

**In the special numbers alone** (29 December 2026, the code defaults, ρ 0.5, two days, three seeds): the seeds of three that saw the plant.

| Shape | TCN | Transformer | GNN | Autoencoder | UnifiedLstmTcn | UnifiedLstmGruTcn | LSTM Base | LSTM Smoothed |
|---|---|---|---|---|---|---|---|---|
| EuroMillions | 3 | 3 | 2 | 3 | 3 | 3 | 3 | - |
| EuroDreams | 1 | 3 | 1 | 3 | 2 | 3 | 3 | 3 |
| Vikinglotto | 2 | 3 | 0 | 2 | 0 | 1 | 3 | 2 |
| Joker+ | 3 | 3 | 3 | 3 | 3 | 3 | 1 of 1 | - |

- On Joker+ the loss shows the rule as well: every training there read `learns`. On the other three games only the reading of the special numbers saw it, but for two trainings of the Transformer on EuroMillions.
- EuroDreams and Vikinglotto leave about 65 windows for one number of five. At the code defaults the GNN is blind there on both games, the TCN on EuroDreams, and the two unified rows on Vikinglotto. A row that is silent there says little about a rule in the dream number or the viking.
- A dash was not run.

**On the positional shapes**, measured on 22-23 December 2026, on the CPU, three seeds each, as the share of the achievable gain at ρ 0.5. The LSTM rows are not in the table, and every row in it has changed its network since:

| Row at its defaults | Pick3 shape | Joker+ shape |
|---|---|---|
| UnifiedLstmTcn, in its form before 28 December | 26% | 24% |
| UnifiedLstmGruTcn, in its form before 28 December | 8% | 2% |
| TCN, in its form before 26 December | 50% | 23% |
| GNN, in its form before 25 December | 66% | 33% |
| Autoencoder, in its form before 28 December | 63% | 19% |
| Transformer, in its form before 25 December | 53% | 30% |

- Every row passes at ρ 0.5 on both shapes. On the Pick3 shape only the GNN also passed at ρ 0.2, and none at 0.1 (what the present forms see is under each row); the weaker plants were not tried on the Joker+ shape.
- By the loss alone no row in its form of that time passed on a Lotto-shaped history (1,040 draws, about 200 validation windows): the learning check's margin there is 0.09 to 0.16 nats and the rows gained 0.07 at most. Of the present forms the Transformer passes there by its loss at ρ 0.5; the others need the second reading. A `counts-only` on a Lotto-type game without a second reading is therefore weak evidence.
- On 30 fair histories the learning check read `learns` 0 times (one row, the Autoencoder), which bounds its false passes at about 10% per seed.
- Not checked: the recorded control on the GPU under the real 240 s budget.

**The boosting rows** have a control of their own (`BoostingBase.boosting_row_control`), run by the row's name:

```
python3 -m src.PlantedControl --game eurodreams --row "CatBoost Model" --mode full --record
```

- It uses the game's own number range and history length, main numbers only: one fit, then the row's tickets on the next 300 draws, three seeds. It covers the seven lottery games.
- The plants: the lag rule above, down the same ladder; and, with `--mode full`, a tilt (as many numbers as are drawn are twice as likely) and fair draws.
- **The edge** is the row's hits above chance as a share of what a player who knows the rule gets: 1 is all of it, 0 a random ticket. A strength passes at an edge of 0.10 or more that is at least three standard errors above chance. The 0.10 is a chosen bar.
- *Blind* means that the row does not see the order at ρ 0.5. It can still see frequencies: the tilt is reported beside it.
- At the settings served on 28 December 2026 three of the 36 rows were blind: `CatBoost Model` on EuroDreams (0.059), Vikinglotto (0.066) and Keno (0.046). On the other 33 the edge ran from 0.106 (`LightGBM Model` on Vikinglotto) to 1.0. None of the 36 rang on fair draws. The reset of that build gives the three other settings ([changelog](changelog.md)).
- The Models page shows the line of a recorded control under the row; a later change of the served settings marks it as outdated.

Self-check: `python3 -m src.PlantedControl`.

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

- **Per-position multiclass** (`PerPositionBoostingPredictor`): one classifier per draw slot, over a flattened window of the `<prefix>PreviousDraws` preceding draws as raw values. It fits positional games, where slot identity is real and values repeat. On a set game the slots are only the places in a sorted draw, so the ticket is read across them: the numbers with the highest probability summed over the positions, most probable first, as on the deep-learning rows. Stars are ranked the same way in their own range, so never the same star twice; a single special is its position's most probable value. The Keno sub-selections are the head of that ticket in mode `top`. Pick3, Joker+ and the markets keep each position's own pick. Until 28 December 2026 a set game's ticket was each position's own pick with repeats refilled, so the hits of these rows break there.
- **Multi-label** (`MultiLabelBoostingPredictor`): one binary "is this number in the next draw" classifier per number in the range, over a multi-hot encoding of the window. It matches a set game directly, its `score_numbers()` is a `P(drawn)` per number, and it is cheaper (keno: 70 binary fits instead of 20 multiclass fits over 70 classes). It is **skipped on positional games**, where set membership can represent neither order nor repeated values.

### Parameters

`BOOSTING_PARAM_SUFFIXES` and `apply_boosting_params` in `BoostingBase` are shared by `Predictor.py` (reading tuned values) and `HyperoptBoost.py` (writing them), so the two cannot drift on a key name. A key is `<prefix><Suffix>`:

| Suffix | Default | Suffix | Default |
|---|---|---|---|
| `Estimators` | 200 | `LearningRate` | 0.1 |
| `Maxdepth` | 3 | `PreviousDraws` | 11 |
| `TopK` (not read) | 16 | `ForceNested` | true |
| `Subsample` | 1.0 | `ColsampleByTree` | 1.0 |
| `MinChildWeight` | 1.0 | `RegLambda` | 1.0 |
| `SubsetMode` | `softmax` | `SubsetTemperature` | 0.5 |

One further suffix applies to CatBoost only: `BorderCount` (the number of split candidates per feature, default 254).

Not every row reads every suffix (`BoostingBase.unread_suffixes`), and the tuner neither searches nor stores one that is not read:

| Suffix | Read by |
|---|---|
| `TopK` | no row, since 28 December 2026 |
| `ForceNested`, `SubsetMode`, `SubsetTemperature` | keno |
| `MinChildWeight` | XGBoost and LightGBM |
| `BorderCount` | CatBoost |

### Per-library notes

- LightGBM grows leaf-wise, so `num_leaves` is capped at `2**max_depth` and `subsample_freq=1` is set (without it `subsample` is ignored).
- CatBoost's symmetric trees make depth more expensive and ignore a minimum leaf size, so `MinChildWeight` has no effect there. `subsample` switches the bootstrap to Bernoulli.
- XGBoost's `min_child_weight` is a sum of second derivatives, not a count of draws, and is capped so that a split on one indicator stays possible on a short history: at half the sum at the root for the multiclass rows, and for the binary rows at a bound that follows from each number's own base rate.

## Foundation models (`src/FoundationModel.py`)

Two pretrained time-series models are asked, zero-shot and without fine-tuning, for the next draw.

| Row | Class | Checkpoint | Flag (default) |
|---|---|---|---|
| `Chronos Model` | `src/ChronosModel.py` | `amazon/chronos-2` | `useChronos` (on) |
| `TimesFM Model` | `src/TimesFmModel.py` | `google/timesfm-3.0-pytorch` | `useTimesFm` (on) |
| `OrderStatistics Baseline` | `Baselines.ColumnFrequencyBaseline` | none | `useOrderStatisticsBaseline` (on) |

`Predictor.py` reads the three flags on every game, lottery and market. Admin › Parameters shows the two foundation rows under *Foundation models* on every game's page, where their switch is set by hand; the number games also give each row a sampled twin with its own temperature.

### How a forecast is made

A game is read in one of two ways, by what its columns are.

| What is read | Series | Probability of a label |
|---|---|---|
| Main numbers of a set game; EuroMillions' stars | one ordered series per sorted position | the quantile curve of the next value, cut into labels (`src/foundation/quantile_labels.py`) |
| Categories: Pick3 and Joker+ digits, the zodiac sign, the market bins, a single special number (dream number, viking) | one 0/1 series per label and slot: was it this label | the mean of the forecast, scaled to sum to 1 over the slot |
| The number scores of a set game (`score_numbers`) | one 0/1 series per number: was it drawn | the mean of the forecast, scaled |

- **Why two ways.** A digit, a sign or a bin has no order a quantile curve could use: read as an ordered series, the curve's middle was served whatever the frequencies said. Categories are read as 0/1 series since 22 December 2026, a series break for both rows.
- The quantile curve is anchored at the bounds of the game's own support (first label − 0.5, last label + 0.5) before interpolating, so tail mass is spread over the stretch it occupies and not folded onto the first and last label. The forecast of a 0/1 series is anchored at 0 and 1.
- A label the window never held gets a small floor.
- `foundationContext` (default 512) is the number of past draws either model is shown. Changing it closes the worker.
- Both are thin subclasses of `FoundationModel`, which owns the worker, the cache and the ticket construction. They expose `run()`, `score_positions()` and `score_numbers()` like any other model, including the main/special split. A forecast is cached by data path, context, slice and the content of the data folder, so one game never answers for another and one history never for another on the same path.
- Categories: the most likely value per slot, in drawn order, duplicates allowed.
- Set games: one distinct number per position, each slot's best value that is not used yet and lies above the previous pick. The number scores order the ticket and give the keno sub-selections, Lotto's extra numbers and the meta-learner's column.
- Exact ties within a slot go to the value closest to the slot's own mean, then the lower value.
- A day is read whole or not at all: when one of its requests fails, the row is absent.

On the positional games and the markets both rows lean on recent frequencies and serve as a negative control. What Chronos sees there is limited: how often a label comes, a label that repeats itself, and a rule that holds every time. It does not see a noisy rule from one label to another: with the next digit equal to the last one plus 1 on 75% of the draws, it picked the right digit in 3 of 40 series (chance 4), where a simple count of transitions found it in 40 of 40. Each label is a series of its own, so a rule between slots is out of its sight too. Its silence there is no evidence about the order of the draws. TimesFM reads the same series and was not tested. On fair digits their log score was −2.36 per position, against −2.32 for the plain frequencies and −2.30 for uniform chances.

**Cost.** The 0/1 series multiply the number of series: 30 for Pick3, 72 for Joker+, 50 for a market with five instruments, and one more per number on a set game. Measured on 22-23 December 2026 on the main server's CPU under other load, with the worker already warm, in seconds per day read:

| Game | Chronos | TimesFM |
|---|---|---|
| Pick3 | 0.94 | 2.07 |
| Joker+ | 2.00 | 4.56 |
| Keno | 2.33 | 5.65 |
| Lotto | 1.31 | 3.41 |
| EuroMillions | 1.83 | 4.59 |
| EuroDreams | 0.86 | 2.94 |
| Vikinglotto | 0.90 | 3.02 |
| Shares | 1.19 | 3.06 |
| Crypto, month game | 0.23 | 1.84 |

That is two to six times the earlier reading. A live day does not notice it. A backtest does: the Chronos forecasts for one rebuilt day of all seven lottery games take about 10 s instead of 3 s, so about 12 minutes more per 100 days. The worker holds about 1 GB of memory for Chronos and 2.8 GB for TimesFM.

The worker scripts and `src/FoundationModel.py` belong together: an older worker cannot answer the request for the mean, and the row is then absent.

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
- Self-checks: `python3 src/FoundationModel.py --self-check` (with a stand-in worker, part of `npm test`), `--worker-check [chronos|timesfm|both] [--quick]` (the real worker, offline, by hand; several minutes a model), and `python3 src/FoundationModel.py <game>`, which precomputes, forks children and asserts they served from the cache and started no worker.

## Council rows (`CouncilRows.py`, `src/CouncilTicket.py`)

Rows whose ticket comes from local LLMs, on the seven lottery games. They are scored and ranked like every other row.

The row models are a set of their own (`src/llmCouncil/rows.json`), larger than the models the Council pages ask (`src/llmCouncil/config.json`): three 8B models on the GPU worker, two larger ones and the head on the CPU worker, each from a different lab. They answer with thinking switched off, which is set in their services' presets.

Two kinds:

- **`Council (record): …`** One row, from the member the config names as `record_member`. The LLM reads the last 8 draws (5 for Keno), and for the ten best-ranked rows that play today: how many numbers each had right on those draws and what it plays for the next draw. It is a meta-learner done by an LLM; its comparison is `WeightedEnsemble Model` and `RL Ticket Model`. The risk to read for is that it follows whichever row did well lately: every model given this question answers with the leading row's ticket or close to it, which is why one member answers it and not all.
- **`Council (draws): …`** One row per member and one row named `combined`. The LLM reads only the last 30 draws (10 for Keno). On draws that test fair this is a biased random generator: it serves as a control, and its favourite numbers show as repetition.

The `combined` row is the head model choosing one ticket from a tally of what the members chose (which numbers, by how many members). It is made when at least two members gave a ticket. Without a `record_member` in the config every member answers the record question too and it gets a `combined` row as well.

### A valid ticket or none

The answer is one line, `TICKET:` followed by the numbers, the special numbers after a plus sign. `CouncilTicket.read_answer` accepts it only as a ticket of the game: the count, the range, no number twice in a set game. The ranges are today's rules (`CouncilTicket.GAMES`: the main ranges of `Helpers.MAIN_NUMBER_RANGES`, the Viking number 1-5). An answer that is not a ticket is asked again, at most three tries in all; the next try names what was wrong with the last and is asked at a temperature of at least 0.5. After three tries the row is absent that day, as a foundation row is.

Two leniencies. On Pick3 and Joker+ the digits may be written as one run (`934`, `123456 + 7`) when that run has exactly the digits asked for; `93 4` is refused. In a set game an answer that lists more main numbers than asked is cut to the first ones, since the question asks for the most likely first. Special numbers and the digits of a positional game are never cut.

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

- **Set games: a vote on ranked scores.** Every row of the day but `OrderStatistics Baseline` votes with its own scores over the whole main range, turned into ranks: 0 for its lowest number, 1 for its highest, ties sharing the mean rank (`VoteRows.vote_ranks`, `Helpers.count_vote_scores`). Only a row's order counts, not the scale of its scores. A row without scores (`HybridStatisticalModel`, and day files before 8 November 2026) votes with the numbers on its ticket.
  - The baseline is left out because it holds each position's mode: it is the yardstick the other rows are read against, not an opinion about the next draw.
  - The special columns are voted on separately, by the specials on the tickets, so a special slot cannot be crowded out by the main range.
- **Weights on set games**: every row counts the same (1.0), unless its gate record holds an out-of-sample score for the settings it is served at (`servedScoreOos`, see [tuning](tuning.md)). Those scores are min-max scaled to `[1, 2]`, and only scores of one kind are compared. A tuner's own best score (`modelScores`) gives no weight on a set game: it is the best of a search, on the window that was searched. Deep-learning and quantum rows therefore weigh 1.0.
- **Weights on the positional games**: `modelScores`, min-max scaled to `[1, 2]`. A row without a score gets weight 1.
- **Keno**: the row also produces the `use_5` .. `use_10` sub-selections, drawn from the vote's scores (`weightedEnsembleSubsetMode`, default `softmax`; `weightedEnsembleSubsetTemperature`, default 0.5).
- **`numberFrequency`** in the day file is the weighted count of the numbers on the tickets. It is a chart: the ticket is not taken from it.
- Both vote rows carry a `methods` stamp on every game, `2026-12-28`: the date the rows they read last changed as a group. The record of a vote row breaks there on the games where one of its voters changed (*Method breaks* on [research](research.md)). On the set games it also breaks at 22 December 2026: until then the vote counted the numbers on each row's ticket and sub-selections, weighted by `modelScores`, baseline included.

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

- Not served until a selection of at least two rows exists. Until enough of the tuner's window was made under the current methods (80% of its days carry the `methods` stamp), the selection is the plain vote of all candidate rows.
- **Missing members** (`VoteRows.present_members`, the same rule in serving and in the tuner). A selection of fewer than five rows needs every member: a vote among the rest would be a different ensemble under this row's name. A selection of five or more is a broad vote, such as the plain vote of all candidate rows, and votes with the members that ran, as long as that is at least half of them and at least two voters.
- `OrderStatistics Baseline` is dropped from a selection that still names it.
- A weighted selection is skipped on a day one member outweighs the others together (`VoteRows.effective_members`: its weight strictly above the sum of theirs), because the vote would then be that member's ticket. Exact equality is not a copy, and a flat vote cannot collapse. Keno is exempt: the sub-selections that are played are drawn from the vote's own scores.
- On positional games the per-slot vote runs over the selected rows, whichever rows the tuner selected.
- On the market games the vote is weighted by `subsetEnsembleWeights` once the tuner has written them (`modelScores` until then), and a selection of only XGBoost and LightGBM is one voter and skipped.
- On the lottery games the weights follow the rule of `WeightedEnsemble Model`: equal or out-of-sample on the set games, `modelScores` on Pick3 and Joker+.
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

- **Deep learning**: `LSTM Base Model` and the six prefixed rows (not `LSTM Smoothed Model`). A fresh shallow network (64 units, one layer) with no dropout, L2 or label smoothing, a learning rate of 0.001 and a batch of 64 whatever the row is served with, new weights every day in `data/models/<folder>_memorise`, trained without early stopping or the learning-rate schedule until `DL_MEMORISE_SECONDS` (120 s) run out. They train after every settle row, so a deadline kill costs a memorise row first.
- **Statistical**: Markov, MarkovMonteCarlo, MarkovBayesian, MarkovBayesianEnhanced, PoissonMonteCarlo, PoissonMarkov and LaplaceMonteCarlo, when the settle row exists. The same model on the last `memoriseWindowDraws` draws only (default 30, `Helpers.recent_window`), alpha 1, minimum occurrences 1, no smoothing. `PoissonMarkov Model · Memorise` is half a memoriser: its Markov part gets these settings, its Poisson part (0.48 of the blend by default) is the plain count of the same draws.
- **Boosting**: a fresh model with deep unregularised trees (depth 8, 300 rounds, learning rate 0.3, no minimum child weight, no L2, no subsampling); nothing is saved. `LightGBM Model · Memorise` uses L2 1 on Lotto, EuroMillions and Keno (`MEMORISE_BOOSTING_REPAIRS`), where its fit diverges without it. The XGBoost and LightGBM fits run side by side in threads (`setParallelFits`; two cores left free, at most half the free memory, never inside a worker process) and give the same models as one after the other. CatBoost's memorise rows are built only with `memoriseCatBoost` true (default false).

### Sampled rows

Built on the five probability-order games only (vikinglotto, euromillions, eurodreams, keno, lotto), for every row that stored scores; a row without scores, such as `HybridStatisticalModel`, gets none. For the rows whose settle ticket is the top of their scores (Markov, MarkovBayesian, MarkovBayesianEnhanced, PoissonMonteCarlo, PoissonMarkov and the deep-learning rows), the sampled row is the source of variety.

- The scores are shifted to be non-negative and a ticket is drawn without replacement with `p_i ∝ s_i^(1/T)`.
- `T` is the row's temperature in `sampleTemperatures` (a map of row name to temperature), default 1. `T` at or below 0.01 gives the settle ticket; a high `T` approaches uniform.
- The draw is seeded by game, draw date and row name, so a saved ticket is reproducible.
- Keno sub-selections are the first numbers of the sampled ticket; lotto's extra numbers are drawn from the remaining numbers.
- The row stores `sampleTemperature` and the `scores` it was drawn from.

Self-check: `python3 -m src.RowVariants`.

### Whether a memorise row memorised

A boosting memorise row reads 256 of its training draws back and stores `memorised`: `accuracy` (the share of the drawn numbers it gives back), `lowest` (its worst position or number), `rounds` of the rounds `asked`, and `ok` (the worst at 90% or more). The run prints *memorised* or *DID NOT MEMORISE*. With a look-back of one to three draws the same input can occur with different outcomes; a row can then read not ok without a failed fit. On a set game a number counts as given back when it is anywhere on the row's ticket.

A deep-learning memorise row stores `memorised` too: `accuracy` and `lowest` over 256 of its training windows, `counts` (what playing each position's most frequent value gives back), `epochs`, and `ok` by the same 90%. Not every one gets there. In trials on the CPU the LSTM, GNN and `UnifiedLstmTcn` twins gave back all of Lotto's draws, and three of Pick3's twins all of Pick3's, but Keno's LSTM gave back 14% after 100 epochs, where the most frequent values give 10%. The Autoencoder's bottleneck holds it back: 48% on Keno, 72% on Lotto and 81% on Pick3. The statistical memorise rows have no such check. No page shows `memorised`; the run log and the day file do.

### Where variants do not count

`Predictor.holdVariantRows` takes the variant rows aside while the vote chart (`numberFrequency`), the vote rows, `SubsetEnsemble Model` and the RL row read the day; the RL row's training history skips them too. In `modelPerformance.json` they are ranked after every other row and marked `variant`, and they stay out of the per-row chance test's family and the combination search (see [scoring](scoring.md)).

## History rebuild & model-weight reuse (operational behavior)

### Command-line flags of `Predictor.py`

| Flag | Default | Meaning |
|---|---|---|
| `-g/--games` | all thirteen games | comma-separated games to run |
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
- The rows that learn from stored days (the RL rows) read the day files up to and including the rebuilt day's own, whose played tickets are linked from the day before first; the files of later days are hidden. A day that follows a rebuilt one is linked to it as soon as that one is finished. They train from zeros on those days, as a live run does, and leave the stored policy file untouched (see `RL Ticket Model`).
- The deep-learning rows of a rebuilt day train from fresh weights. They neither start from the stored weights nor save over them (see Weights stamp).
- Every day file records `fittedThrough`, the date of the newest draw its rows were fitted on: the file's own date. A file without the field is older than the field; a rebuilt one among those was fitted through the draw before its own.

What a rebuild cannot give back: the parameter values and the meta-learner artifacts of the day itself (it runs with today's), the warm-started weights a deep-learning row had on that day, the foundation rows, and for a day that is not the newest the history window of the deep-learning rows, which is counted back from the newest draw.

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

A row that tries a fresh start that day (see Weights stamp) counts as two settle models.

The 60 s per model cover data load, graph compilation, prediction and save, which run outside the training budget; the last 120 s are the child's start-up. At the defaults a lottery game with `-a true` has eight settle and seven memorise models: 8 x 300 + 7 x 180 + 120 = 3780 s (63 minutes). `--dl-model-seconds 0` disables the automatic deadline as well.

Each model's total time for the day is logged (`LSTM Base Model: 187s`: load, training, prediction and save together); that is the number to tune the budget on.

## Advanced Architectural & Security Research

These rows run in the daily pipeline as tracked prediction rows or monitoring layers, and are scored and ranked like every other row.

### Structural & graph-based analysis: `GNN Model` (`src/GNN.py`)

Numbers are nodes in a graph built from the training history. An edge says how much more, or less, often two numbers came in the same draw than their own frequencies give, recent draws counting more (`gnn_decay`). A graph layer mixes each number with its neighbours and keeps the number's own vector beside the mix, so that a drawn number stays recognisable with one, two or three layers. A GRU then reads the window draw by draw. Keys `gnn_*`; one layer by default, no extra dependency.

- **Positional games** (Pick3, Joker+, the market games): the vectors of a draw's slots stand side by side, so a rule on one position reaches the GRU.
- **Set games** (Lotto, EuroMillions, EuroDreams, Vikinglotto, Keno): a draw is read as its difference from the average number, and the output also scores the numbers themselves. This is another network than on the positional games, so a planted control on Pick3-shaped draws does not speak for it; it is checked on the game's own shape ([planted control](#planted-control-srcplantedcontrolpy)).

**What it was shown to see** (25 December 2026, three seeds each, made-up draws, by the loss alone):

| Made-up draws | Seen | Missed |
|---|---|---|
| Pick3 shape, a digit is the previous one plus 1 | 55% and 28% of the time instead of 10% | 19% (1 of 3) |
| Pick3 shape, the same rule from five draws back | 55% of the time, using 2% of what there is to gain | not tried weaker |
| Keno shape, every number drawn comes back one higher | with probability 0.5 | 0.3 and 0.2 |
| Keno shape, every number has its own arbitrary successor | with probability 0.5, in 4 of 6 | not tried weaker |
| Fair draws, four shapes | no false alarm in 20 | |

With the learning check's second reading the row also sees Keno's rule at 0.3 (3 of 3) and 0.2 (2 of 3), and on a Lotto shape 0.5 (3 of 3) and 0.3 (2 of 3). The graph itself helped only on a set game whose favoured groups of numbers last over several draws; on every other pattern the row did as well without it.

Weights of an earlier form of the network are not loaded (`_weights_fingerprint`), and the row's training record carries the date of its form (`method`). Self-check: `python3 -m src.GNN`.

### Long-range temporal context: `Transformer Model` (`src/TransformerModel.py`)

Self-attention over a longer window (default 30 draws): every draw can look at every other draw, whatever the distance. Fixed sine and cosine codes tell the draws' places apart, followed by one or more pre-LN encoder blocks. Keys `transformer_*`.

- **What goes in**: every drawn value has a learned vector of its own, and a draw is the sum of its values' vectors. A digit is a name here, not a quantity: 9 is as close to 0 as to 8.
- **What is read out**: the state of the newest draw, after it has looked at the others.
- **Positional games** (Pick3, Joker+, the market games): one table of vectors per position, so a 7 in the first place is not a 7 in the third.
- **Set games** (Lotto, EuroMillions, EuroDreams, Vikinglotto, Keno): one table for all main numbers, one for each special column, and in the output a score per number that all places share. This is another network than on the positional games, so a planted control on Pick3-shaped draws does not speak for it; it is checked on the game's own shape ([planted control](#planted-control-srcplantedcontrolpy)).

**What it was shown to see** (25 December 2026, made-up draws, three seeds that were not used in choosing the design; the share of what there is to gain in brackets):

| Made-up draws | Form before 25 December | Present form |
|---|---|---|
| Pick3 shape and settings, a digit is the previous one plus 1 on 55% of the draws | 3 of 3 (46%) | 3 of 3 (86%) |
| the same on 28% | 0 of 3 | 3 of 3 (58%) |
| the same on 19% | 0 of 3 | 1 of 3 |
| the same rule from five draws back, 55% | 3 of 3 (41%) | 3 of 3 (81%) |
| the same rule from the next position, 55% | 3 of 3 (44%) | 3 of 3 (86%) |
| Joker+ shape, default settings, 55% | 3 of 3 (27%) | 3 of 3 (81%) |
| Keno shape, every number drawn comes back one higher with probability 0.5 | 0 of 6 (other seeds) | 3 of 3 |
| the same with probability 0.3 | 0 of 3 | 0 of 3 |
| Fair draws, Pick3 at two settings, Joker+ and Keno shape | 0 of 9 false alarms (Pick3 at one setting) | 0 of 12 false alarms |

The Keno lines count the loss alone. With the learning check's second reading the row sees Keno's rule at 0.3, 0.2 and 0.1 in 3 of 3 each. At the default settings the 19% pattern was seen in 2 of 3. On fair Keno-shaped draws the row fits more noise than its earlier form: its loss is 0.045 nats per position above that of the frequencies, against 0.023. A digit favoured for 60 draws in a row was seen in 1 of 3 at the stronger of two strengths, in none at the weaker.

Weights of an earlier form of the network are not loaded (`_weights_fingerprint`), and the row's training record carries the date of its form (`method`). Self-check: `python3 -m src.TransformerModel`.

### Ticket construction: `RL Ticket Model` (`src/RLTicketModel.py`)

The row does not predict numbers; it learns how to assemble a ticket from the day's other rows.

- **Policy**: a linear score per candidate number, tickets sampled without replacement (Plackett-Luce), trained with REINFORCE and a mean-reward baseline in pure numpy. Pick3 gets one softmax per position, so digits may repeat.
- **Features** per number: `voteShare` and `meanRank` over the day's other rows, `drawFrequency`, `drawsSinceSeen`, and a bias; z-scored within the day. The other rows of a stored day are read without the variant rows, the Council rows and the RL rows themselves (`RLTicketModel.feature_rows`): the RL row joins a day only after the RL step, so it is never a feature when the policy serves.
- **Reward**: the real payout on pick3 and keno (`Helpers.pick3_ticket_profit`, `keno_ticket_profit`), the main-ticket hit count elsewhere.
- **Training data**: the stored day files (`currentPrediction` rows and the real draw). During a rebuild the days after the rebuilt day are hidden; its own file is read, as on a live day.
- **Training**: from zeros on every run, on the last `rlTicketTrainDays` days. Five policies train side by side with a small pull to zero, and the ticket is that of their mean. The seed is fixed (42), so the same data give the same ticket. With another seed the ticket would share only part of its numbers: 47% (Vikinglotto) to 91% (Keno) on the newest day. It runs after the vote rows and is wall-clock capped; a run cut short by the cap is marked in its record.
- **The policy file** in `data/models/rl_model` is a record of the newest daily run (rule, seed, `trainedThrough`). No run reads it, and a rebuild or a tuner walk does not write it. A live day, a rebuilt day and a tuner's day therefore follow the same rule.
- Until 28 December 2026 the daily run trained on from the stored policy, which never forgot. On Pick3 it had come to sample one ticket only and could learn nothing more: with a signal planted in the other rows' tickets it hit 16% of its digits over 40 days, the present rule 42.5% (one seed; chance 10%). The row's record breaks there.
- What it can see is limited to the other rows' tickets and the plain frequencies.
- The main ticket and the keno sub-selections are stored highest policy score first; each sub-selection is the head of the ticket. Without a trainable history, or when no epoch finishes inside the cap, the row falls back to the vote share, most-voted first.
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
- **The money's unit**: the money is multiplied by 3.1 divided by its standard deviation over the training window (`money_unit`; crypto keeps 1). One risk aversion then means the same on a game with small daily moves and on one with large monthly ones. Until 28 December 2026 the aversion worked on plain money: on cryptomonth it forbade every size, however good the calls. The row's zeros on cryptomonth up to that date are therefore no evidence that there was nothing to find, and its zeros on cryptoweek say little.
- **Training**: from zeros on every run, on a fixed seed, for 20 times `rlPositionEpochs` steps.
- **No gate on the month games.** On crypto, shares and their week games a tuning gate compares the sizes with never betting. On cryptomonth and sharesmonth nothing does, and a size above 0 there is no sign of skill: with calls that carry nothing, cryptomonth still gets a mean size of about 0.3, because the coins rose over the training months. The row in the day file then carries `positionsNote`, which says so. No page shows the month games' sizes.
- Without a trainable history and without a stored policy it falls back to size 1 where the vote is up and 0 where it is not.
- The policy file in `data/models/rl_position` (`featureVersion` 3, `trainedThrough`) is written by the daily run only. It decides only when there is nothing to train on, and with a cutoff only when it was trained before it. Self-check: `python3 -m src.RLPositionModel`.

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

- **What goes in**: a draw is the sum of one learned vector per drawn value (`src/DrawEmbedding.py`). The bottleneck gets the newest draw's state whole and a short code (`latentDim` values) of every draw of the window.
- **What comes out**: a softmax per position; on the set games also a score per number, added in every place.
- This form dates from 28 December 2026 (`READER_METHOD`); until then the bottleneck got the window's average. On Keno-shaped draws with a strong planted rule (probability 0.5) the earlier form showed only a trace. The present one holds 34-35% of the drawn numbers, against 28-29% for the most frequent numbers and 59% for knowing the rule (three seeds; by the loss alone it reads `counts-only`, by the second reading it passes with z 25 to 26). It sees Pick3's 28% pattern in 2 of 3 seeds at the served settings, against 0 of 3 before. No false alarm in 32 trainings on fair draws.
- After each training run it computes the reconstruction negative log-likelihood of the recent real draws (up to 200) and a rolling z-score. A strongly negative z means the real draw became easy to reconstruct; a strongly positive one that it became hard.
- **The alert** judges the newest draw alone, by its rank among the scored draws. It rings when the newest draw is the easiest (`low`) or the hardest (`high`) of all of them. On fair draws that happens on 2 in 200 looks, so a single alert is expected now and then. On EuroDreams, Vikinglotto and the crypto week game the newest draw is ranked among draws the network trained on, and it scores harder than those by about half a standard deviation. There 1.3 to 1.7% of fair draws ring (40 trainings each), nearly always as the hardest; the shares week game was not measured. A ring as the easiest, the predictability spike, comes at about a tenth of its stated rate there, so its absence says little on those games. Under 100 scored draws nothing is judged.
- The report keeps a dated count of the alerts beside the number chance gives; that count, not one alert, is what to read. Until 22 December 2026 the alert was the lowest z of the last 30 draws below −3.
- The day file stores it as `anomalyWatch`: `model`, `rule`, `latest_z`, `min_z_recent`, `judged`, `pool`, `rank`, `false_alarm`, `crossing`, `alert`, `tail` and the last 120 `scores`.
- Its label smoothing defaults to 0, so the likelihood is not biased. Keys `autoencoder_*`. Self-check: `python3 -m src.AutoencoderAnomaly`.

### Entropy & divergence analysis

`Helpers.generate_model_performance_report` computes, per game over the last 60 scored draws: KL(recent ‖ history before the window) for drift, KL(recent ‖ uniform) and normalised entropy for the distance from a fair draw, and per model the KL between predicted and real numbers. These figures describe and do not ring: on 60 draws a fair game does not give exactly 0 and 1 either, and how far off it is depends on the game.

For the lottery games the question "is this fair" is answered by three count tests (`src/WatchNulls.py`): the window against a fair draw, the whole history against a fair draw, and the window against the draws before it. Each rings on 1% of fair looks. The market games have the figures only.

A ring is a signal for investigation, **not** proof of manipulation: rule changes, data artefacts and small windows all move these numbers. How they are shown and read is on [research](research.md).
