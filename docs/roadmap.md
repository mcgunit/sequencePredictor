# Roadmap: open items

This page lists what is open or partly open in the project: for each item, what is built (with a link to the page that documents it) and what remains. Completed items are named in one line each at the end; their decisions, measurements and findings are in the changelog. Item numbers are kept, because code comments cite them ("roadmap item 8").

## Overview

| Area | Open items |
|---|---|
| Lottery | best-combination search on profit; tuners and meta-learners on profit; lotto multi-pick (item 10); positional soft vote (item 7); Council rows on the market games (item 12); the backtest record for the rows it does not cover yet (item 13) |
| Markets | item 11: the paper trader's record, a tuner for its rules, the month games in the tuning and the controls; item 4: Bolero tiers, the order-book review, sentiment feeds, the first shares tuning reading, the RL Position Model's objective, the month games' sizes, the market rows report's run time on the DL360 |
| Users' side | a beginners' page |
| Research | the next research build: exact randomness tests and a forward ledger; item 6: one qubit per base-model column (Q1), Q2 extensions, Q3, Q4; dead deep-learning settings; the deep-learning tuner's lockbox; what the planted controls do not cover yet; the trained rows' inputs; the control readings; an experiment: tuning the Council's row models (item 14); two newer foundation rows, Chronos-3 and Timestral (item 18); a neural network of Transformers (item 19) |
| Platform | item 8: notifications to a chat app (Telegram or similar), low priority; item 9: day files to SQLite; cleanup |

## Research-first execution order (22 December 2026)

This priority overlay **does not renumber, remove or replace any existing roadmap item**. The detailed lottery, market, user, research and platform work below remains valid. December fixes described in the documentation are treated as **implemented claims awaiting independent source/test review**, not automatically as unfinished coding work.

| Priority | Milestone | Exit condition |
|---|---|---|
| **P0** | Trust measurements: leakage, game rules, legal tickets, nulls and scoring | Time-travel and rule-boundary fixtures pass; UI, API and backtest agree; invalid old metrics are flagged. |
| **P1** | Preserve model information and diagnose Pick3 collapse | Named methods pass deterministic fixtures; raw scores and ticket decoders agree; UnifiedLstmTcn cause is identified. |
| **P2** | Calibrate conclusions | Null, effective sample size, uncertainty, rule era and limitations accompany every verdict. |
| **P3** | Prove self-learning | Adaptive selector beats appropriate fixed baselines on planted future signals without false discovery on null histories. |
| **P4** | Explore new methods | Q2 extensions, Q3 and Q4 retained; each new method has positive/null controls. |
| **P5** | Research-agent orchestration | Read-only audit and experiment ledger first; human-approved PRs before autonomous changes. |

### P0: Verification and trustworthy history

- [ ] Freeze pre/post Claude-fix Git SHAs, data snapshots, seeds and metric definitions. For each of the 22 audit findings record `reported → reproduced → fixed → regression-tested → independently reviewed`.
- [ ] Verify Keno meta-learner fitted-day leakage, quantum holdout overlap, RL future-data rebuild and RL self-voting using `as_of` replay.
- [ ] Verify legal DL tickets, Pick3 positional scoring, VikingLotto and EuroMillions rule-era boundaries and fair/null generators.
- [ ] Check score consistency across Predictor, Backtester, profit calculations, controls, API and UI; distinguish fair synthetic from marginal-preserving shuffled controls.
- [ ] Mark historical results affected by leakage, wrong rules or invalid tickets as invalid/non-comparable rather than quietly using them as a baseline.

### P1: Method fidelity and Pick3 experiment

- [ ] Independently test quantum/SVM `rank_scores` and calibration on the reported Keno 0.5000 case; inspect MarkovBayesian and Enhanced transition semantics and low-number bias.
- [ ] Verify fold-local logistic scaling on new planted-signal seeds, Hybrid tie-breaking, Laplace spread, PoissonMarkov score weights, GNN Pick3 positions, Markov context pruning, Keno DL subset decoding and pruned-trial state isolation.
- [ ] Instrument UnifiedLstmTcn raw positional probabilities, entropy, empirical priors and epoch/checkpoint monitoring. Compare 80/20, 100% no validation, overlapping diagnostic and rolling-origin refit on the same future targets (R002 in [research](research.md)).

### P2: Evidence and UI

- [ ] Replace unsupported `counts-only` conclusions on 1–2 windows with `insufficient evidence`; show sample sizes and uncertainty.
- [ ] Verify market no-change/uniform baselines, blocked uncertainty and net trading costs (item 4 and item 11).
- [ ] Audit UI labels, hit denominators, p-values, profit and null wording for contradictions; separate positional matches from distinct-digit counts.
- [ ] Replay champion/challenger decisions prospectively (R001), controlling for repeated model and trial selection.

### P3: Learning the learning mechanism

- [ ] Build R003 synthetic known-signal suite: pure null, weak Markov, long memory, noisy periodicity, positional dependence, regime switch and disappearing signal.
- [ ] Benchmark the adaptive selector against fixed, random/frequency, simple online and generator-aware oracle controls. Report false discoveries, detection power, adaptation delay, regret, future proper scores and runtime.

### P4: Research frontier, preserved

- [ ] **Q0/Q1:** preserve existing controls and quantum meta-learners; independently verify December fixes.
- [ ] **Q2:** extend window lengths, feature families, chronological splits and period-specific synthetic rules.
- [ ] **Q3:** **not built, retained**. Direct quantum candidate scores from draw history, with classical calibration/ranking comparisons.
- [ ] **Q4:** **not built, retained, lower priority**. Toy Grover oracle, classical search baseline, data loading, circuit cost and noise sensitivity.
- [ ] Keep item 14 Council tuning, item 18 Chronos-3/Timestral, the foundation fine-tuning possibility, and new information-theoretic, regime-switching, spectral and online-learning hypotheses.

### P5: Later orchestration

- [ ] Keep Claude as coding executor, independent research review as challenger, deterministic tests as judge. Preserve failed experiments and contradictory evidence.
- [ ] Start with read-only GitHub audit and an experiment ledger; only later add human-approved branch/PR actions. Do not place time-critical orchestration on the DL360 Gen7 nightly Council worker.

**All existing items remain below:** profit-based combination search and tuners; items 4, 7–14 and 18; the beginners' page; items 8–9 platform work; cleanup; and completed history. Their original details and decisions are preserved.

## Lottery

### Best-combination search on profit for the prize-table games

**Built.** The combination report (`Helpers._build_combination_report`) ranks portfolios of rows per game, with a fair-draw control (shuffled days for the markets); it is shown under Admin > Models. Keno, Pick3 and Joker+ are ranked on money. See [scoring](scoring.md).

**Remains.** Lotto, EuroMillions, EuroDreams and Vikinglotto are scored in euro per row from each draw's prize table, but the combination search still ranks them on hits (the best line held per draw). Moving it to profit also needs the fair-draw control to score each fair draw against that day's prize table.

### Tuners and meta-learners on profit for the prize-table games

**Built.** Prize tables are fetched with the draws and used by the daily scoring and the performance report (`src/PrizeTables.py`). See [scoring](scoring.md).

**Remains.** No tuner and no meta-learner training reads the prize tables: for Lotto, EuroMillions, EuroDreams and Vikinglotto they still optimise hits. See [tuning](tuning.md).

### 10. Lotto multi-pick: from three extra numbers to a rethought first six

**Built (step 1).** Every lotto row carries three extra numbers for a 7-, 8- or 9-number system play, the numbers are stored most probable first, and the extra numbers are scored against the exact chance levels (`src/MultiPick.py`). See [scoring](scoring.md).

**Remains.**

- Step 2: read the 7th to 9th numbers after about fifty draws against chance: 13.3% per extra number, 8.39% for three of six among nine. The reading belongs with the control readings: a hit rate above chance over a few weeks is what the best of some thirty rows shows by luck, unless it stays.
- Step 3, done ahead of the reading for part of the rows: with the build of 23 December 2026 the deep-learning rows and with the build of 28 December 2026 the per-position boosting rows take their first six from the top of the same ranking as the extras ([models](models.md)). Rows that still pick per position on the set games, among them PoissonMonteCarlo and the foundation rows, are open; whether they follow depends on the reading of step 2.
- Step 4: the euro value of a 7- to 9-number system play. The prize per rank per draw it needs is available from the prize tables; the system-play value itself is not built.

### 7. Vote per position for the positional games: phase 2

**Built (phase 1).** `WeightedEnsemble Model` and `SubsetEnsemble Model` vote per slot on the models' final tickets for Pick3 (Joker+ is covered but off behind `useJokerplusEnsemble`). See [models](models.md) and [tuning](tuning.md).

**Remains.**

- Phase 2, the soft vote: blend each model's normalised `score_positions()` distribution into the slot vote with a tuned mixing weight. It first needs a `positionScores` sidecar in the day file, because the history rebuild's second step runs in a separate process and only sees the day file. No such sidecar is written.
- Leaving the ensemble row out of the RL Ticket row's Pick3 vote features, so an aggregate is not counted next to its own members. Deferred: the RL row treats Pick3 like every other game.

### 12. Council rows: tickets from the LLMs

**Built.** The Council (`/app/council`, `src/llmCouncil/`): local LLMs answer questions, one model combining the others' answers. The Council rows on the seven lottery games: from the draws alone a ticket from each member and from the head's combination, from the other rows' record a ticket from one member, made by a job of its own after the morning's predictors with a set of larger models. See [models](models.md) and [operations](operations.md).

**Remains.**

- The first readings: whether the record row follows whichever row did well lately, whether combining helps, how much the draws rows repeat themselves, and how often a row is absent.
- The market games, after those readings.
- A mark on the pages that a row's ticket comes from an LLM, with its prompt and answers a click away (they are kept in `data/council/`).

### 13. A backtest record beside the best model, the best combination and the top 5

**Built.** Home and the Lottery page show, beside the best model, the best combination and each of the top 5, in how many of ten past calendar months the row's ticket ended in profit, with the same count for random tickets; a covered row without a record reads "not done yet", and a row of a type the record does not cover reads "not backtested for this type of model". Only months outside the draws a row's settings were chosen on count; the Lottery page shows the others greyed. The statistical and boosting rows of the seven lottery games are covered; Lotto, EuroMillions, EuroDreams and Vikinglotto are counted in euro from each draw's prize table. See [tuning](tuning.md), *The backtest record*.

**Remains.**

- The first months that count. In the rehearsal of 23 December 2026 no covered row had a month outside its tuning window; the first is January 2027, which enters the record on 1 February 2027. A row whose settings are replaced at every tuning may never have one: counting days instead of whole months is the alternative.
- The deep-learning rows: a retrain for every backtested draw, up to four minutes each, so ten months of a daily game is days of GPU time per row. They are to run on the workers, a few months at a time.
- The quantum rows, the ensembles, the meta-learners, the RL rows and the Council rows: no backtest replays them yet.
- The market games.

**Decided.** Keno's random reference draws its six ticket sizes apart, while a row's are parts of one ranking. It stays so: measured, it moves the reference by less than 0.1 of a month in ten.

## Markets

### 4. Same models for crypto and shares

**Built.** The whole phase plan: the data layer and the markets store (M1), the quantile-bin games with settlement and paper books (M2), the market rows, the proper-score report and the market controls (M3), tuning for the market rows, the RL Position Model, the meta-learners and the ensemble tuner (M4), the week games (M5), shorts, the guarded week, the crypto order book, and the five Euronext shares with whole-share positions at Bolero's costs. See [markets](markets.md).

**Remains.**

- **First shares tuning reading.** Read the tuning of the five Euronext shares under the fixed designs (from 26 December 2026, every four weeks): which rows the gates replaced, and whether the tuned rows differ from their defaults.
- **The RL Position Model's objective.** The scale is done (28 December 2026): the risk aversion counts in units of the game's own spread, so the month games can get a size at all. What stays: the tuner's score rises when the model bets less, whatever the seed. The objective needs another form, for example money against the same exposure.
- **The month games' sizes.** They are in the day files only. No tuning gate compares them with never betting and no page shows them; a page that does has to print the row's `positionsNote`.
- **The market rows report takes long on the DL360** since Chronos reads one series per label. More threads (`CHRONOS_THREADS`, 4 by default) may shorten it; not measured.
- **Bolero costs above 1,000 EUR a trade.** `BOLERO_TIERS` in `src/MarketSettle.py` holds tiers up to 2,500 EUR and a rate per started 10,000 EUR above that, but the tiers above 1,000 EUR are not checked against Bolero's tariff sheet. They only matter for a sale after a large rise.
- **Order-book review.** One review of the crypto order-book variant after 60 live day orders or on 31 Jan 2027, whichever is later (`REVIEW_RULE` in `src/MarketOrders.py`). A day on which the plan waits has no order, so the count may grow slowly.
- **Sentiment feeds.** Sentiment signals (CryptoPanic, LunarCrush, QuantMuse) as meta-learner features, not as predictors. Not built.

### 11. Instructions from a paper trader, not from fixed intervals

**Built.** Day, week and month games per instrument. The day and week plan cards, whose instructions end at the game's close, are on the admin workbench; the user pages show the trader's card only. The paper trader's rules on the day, week and month calls (buy when all three are up, sell when the week and month calls are both down, a stop that follows the price, a take limit that is off), booked at 09:00 (crypto) and 10:00 (shares) Brussels time, its money, the two comparisons, a read-only replay, and its decisions stored by every daily run (`src/MarketTrader.py`). From 28 December 2026 a day, week or month plan follows a row only when its money per position is ahead of the market's by three standard errors; otherwise the plan waits and the trader opens nothing. The trader's card on the Crypto and Stocks pages: one row per instrument with "if you do not have it" and "if you have it", the morning's stop, and the long positions' record with both comparisons; the tiles, charts and tables under it count that record too, and `GET /api/markets/:market` sends nothing else. The month games `cryptomonth` and `sharesmonth`, one draw per calendar month, predicted in the daily runs ([markets](markets.md)).

**Decided (15 November 2026).** Tying the holding period to the prediction interval was the wrong choice. The models keep predicting a day, a week and a month ahead; the instructions come from a paper trader that holds a position for as long as its rules say, and the card translates that trader's state and results into the same plain wording as today ("if you have it", "if you do not have it").

**Remains.**

- **A record long enough to read.** The trader buys only when all three plans follow a row that calls up, and at three standard errors the plans mostly wait. Its record against chance is shown from 60 game days and 20 positions, which may take long. Skill is read in the rows' own books, rates and log-scores meanwhile.
- **A tuner for the trader.** The rules can be replayed under other values and served by hand from the market workbench ([markets](markets.md), *Changing the rules*). A hyperopt over them waits until the record is long enough to choose from; a sell limit waits for an instruction on the users' card.
- **The month games elsewhere.** They are backtested and tuned by hand only (the statistics tuner); they are in no control, no scheduled tuning and no other tuner.
- **Shares: long term, long only.** No shorts (the costs), and never a buy and a sale of the same position on one day. The month prediction weighs most, and later the sentiment feeds (item 4).
- **Crypto: both directions.** Shorts are allowed, and in an extreme case a buy and a sale on the same day.
- **The crypto follower's book** (a book that buys on an up ticket and sells at 00:00 UTC, once listed under item 4) is not built: this item replaces it.

## Users' side

### A beginners' page

**Built.** The research notice: a sticky footer on every page of the app (`web/src/components/Disclaimer.tsx`), in step with the README's disclaimer.

**Remains.** A beginners' page that explains the pages to a reader with no experience of the games or the markets. Its text is outward-facing and is proofread before it goes live.

## Research

### Next research build: exact randomness tests and a forward ledger

**Built.** What it starts from: the daily fair-count tests, the exact null of the row test, the synthetic and shuffled histories, and a planted control that says what Q2 can see ([research](research.md)). The weekly Q2 record has a place for the results (`RandomnessDiscrimination.direct_tests`), empty for the lottery games; for the market games it holds one direct test, on the clustering of the size of moves.

**Why.** Q2 is a broad check with little power: a Lotto history in which one draw in ten keeps two numbers of the draw before is found in 7% of the cases, while counting those repeats gives z = 6.5. Exact tests use every stored draw against a known law, so they give the most evidence a draw can give. The answer wanted is not *random* or *not random*, but **how perfect the draw is: an upper bound on any bias**.

**Part 1, the battery.** Tests on the draws themselves, with exact or simulated nulls (synthetic histories):

- set games: number counts, pair counts, gaps between a number's appearances, repeats from the draws 1 to k back, and differences between years and weekdays;
- Pick3 and Joker+: counts per position, joint counts, doubles and triples, exact repeats, and tables of a position against earlier draws.

Each test reports three figures: its p, the smallest effect it finds in 80% of planted histories, and the 95% upper bound on the effect. A prototype on the draws up to 22 December 2026 gave, for the spread of the numbers' probabilities (relative standard deviation, 5% level):

| | Lotto | EuroMillions | Vikinglotto | EuroDreams | Keno |
|---|---|---|---|---|---|
| Found with 80% power | 5.2% | 5.2% | 11.8% | 11.0% | 1.4% |
| 95% upper bound today | 5.9% | 5.6% | 7.9% | 10.8% | 0.74% |

**Part 2, the forward ledger.** An e-value is the capital of a bettor who starts with 1 and, before each draw, stakes part of it at fair odds against the claim that the draw is fair. On fair draws it ever reaches 20 with a chance of at most 5%, however often it is read. The ledger keeps:

- one per row, on the hits of its live tickets; a new setting of the row does not break it, because every ticket is made before its draw;
- one for the mean over the rows, which stays valid although the rows share their draws, and replaces a correction for their number;
- one per pre-registered hypothesis. An entry states the statistic, the direction, the staking rule, the level, the code commit and the first draw that counts. It is never re-tuned: a change is a new entry that starts at 1, and a failed one stays in the ledger.

The first two hypotheses come from the prototype, the smallest p values of about 75 tests and no findings after correction: Lotto's repeats from the draw three back (0.853 against 0.800, p 0.008), and Pick3's first position against its second within a draw (p 0.012). Only draws after registration count.

A third is fixed here on 25 December 2026, before its first draw. *Pick3's table of each digit against the digit before it, at the same position, is more even than fair draws give.*

- **Where it comes from.** Looking at the data, so the past draws are no evidence for it: chi-square 182.9 on 243 degrees of freedom over 7,960 draws, which fair draws undercut about 0.15% of the time. It sits mostly in the years 2002 to 2011 and is not seen in the last ten years, which speaks against it.
- **The test.** The three 10 x 10 tables added up, on the 365 consecutive pairs that start with the first draw of 1 January 2027. One look, at the end. It holds when the chi-square is 209.3 or lower, the 5% line of 20,000 simulated fair histories of that length.
- **What it can see.** If new draws are as even as the full record, the test finds it in 94% of cases; an effect less than half that size in about 30%.

**What it serves.** R001: the accepted challenger against the retained settings on the draws after the decision. R002: a row's stored probabilities per position against the uniform draw, once they are stored. R003: the planted histories and the detection limits. R004: the entry every new method needs, with its planted control, its null and its criterion.

**Order.** The battery with its planted failures (weighted balls, extra repeats, a digit that never comes, no repeated digit, a sequence that returns, a change halfway); then the bounds on the pages; then the ledger with the two hypotheses; then detection limits for the controls that have none. Later: a comparison of the rows' full probabilities with a set of rows not told apart from uniform, selection-corrected tests for the market rows and trader rules, and an online test for change points.

**Done when.**

- On 1,000 synthetic histories per game every test's p values are uniform, and at most 5% of them ever take a ledger to 20.
- Every planted failure is found in 80% of histories at the strength the page states.
- Every *within* on the pages stands beside a bound, and the hypotheses are registered in a tracked file before their first draw.

**What it cannot show.**

- That a draw is perfectly random. A bias under the bound stays possible, and the bound shrinks only with the square root of the number of draws.
- Where a bias comes from. The histories name no machine or ball set, and the set games are stored sorted, so the order of drawing is lost.
- Skill quickly. Confirming 10% more hits for one row (5% level, 80% power) takes about 5 months on Keno, 5 to 6 years on EuroDreams and Lotto, and 10 to 12 on EuroMillions and Vikinglotto; the ledger allows a look at any time, not a shorter wait.
- Profit, or anything about the markets, which have no fair draw to test against.

### 6. Quantum research: what phases Q0 to Q4 still need

The design of the track, the controls and how to read them are in [research](research.md). Suggested order: the exact tests above, Q2's extensions, then Q3, with Q4 only if the earlier phases leave a reason.

| Phase | State | Remains |
|---|---|---|
| Q0 classical controls | built | the dead LSTM settings (below) |
| Q1 quantum meta-learning | built | one qubit per base-model column (below); the comparison of the quantum rows with their classical control is read from the ranking over time, from the retrain of the build of 28 December 2026 on: before it the kernel width hid most of a signal |
| Q2 randomness discrimination | built with a planted control, runs weekly | other window lengths and feature families; a rule-change map; the planted control for the designs not measured |
| Q3 direct quantum scoring | not built | all of it |
| Q4 candidate search | not built | all of it |
| Negative-control suite | built | reading the results |

**Q1: one qubit per column.** The rows reduce nine or so base-model columns to four components. A planted signal carried by one of some columns is then recovered at about 0.7 instead of 0.9 ([research](research.md#feature-encoding)). A qubit per column would keep all of it, at a larger state and a new width to decide.

**Q2: randomness discrimination, extensions.** `RandomnessDiscrimination.py` compares windows of real draws with synthetic fair histories. Open:

- Other window lengths (the `-w` flag exists; the scheduled run uses 10 draws) and other feature families than the counts and the repeats from the last three draws.
- The planted control for other windows, and for a history near the line of 250 test windows (25 that share no draw), where nothing is measured. For Keno a serial plant that scales with its 20 numbers.
- A rule-change map: synthetic histories with the exact rules of each period. A synthetic history reproduces today's rules over the whole calendar, so a longer window over a rule change differs for that reason alone. Only the era start per game (`Helpers.GAME_ERA_START`) is applied.
- The special numbers: the features read the main numbers only, so a rule in the stars, the dream number, the Viking number or the zodiac sign alone cannot show in Q2.
- Crypto's order: a planted order was found in 1 of 4 histories only.
- Repeating the experiment across several chronological splits, next to the several synthetic seeds it already uses.
- The reorderings' bound: its own false alarms are not measured, and it is still a mean plus standard deviations. A rank among 39 reorderings would be exact for the order alone, at 380 more comparisons a game.
- The planted control under the rule of 31 December 2026 for the market games and the two short games, and a serial plant weaker than the ladder's last step.

**Q3: direct quantum scoring.** The quantum meta-learner rows already emit a per-number probability and reuse ticket construction, special columns, Keno subsets, the Backtester and the pages. Q3 adds:

- a quantum model that scores every candidate number from draw-history features rather than from the base models' scores;
- routed through `Backtester(collect_scores=True)` like a base model;
- compared on calibration and ranking before final ticket hits.

**Q4: candidate search.** A cost study, not a predictability study, and last in order:

- a ticket-level score and threshold;
- a toy Grover oracle for a deliberately small candidate space, in the NumPy simulator;
- quantum search cost against direct classical ranking;
- reporting of circuit depth, native two-qubit gate count, noise sensitivity and data-loading cost.

**Fuller layout.** A `src/quantum/` package and `experiments/quantum/` scripts only when Q3 or Q4 code arrives; the quantum code lives in `src/QuantumModels.py`.

### Dead deep-learning settings

- Six settings of the LSTM rows are not read when the network is built: `num_lstm_layers`, `num_bidirectional_layers`, `bidirectional_lstm_units`, `useFinalLSTMLayer`, `optimizer_type` and `l2Regularization`. The tuner offers one value for each, the Parameters page lists them as stored but not read, and they no longer count in the check that decides whether stored weights still fit. Wire them or remove them.
- `SelfAttentionBlock` in `src/LSTM.py` is defined and never instantiated (the classes of the same name in `src/TCN.py`, `src/UnifiedLstmTcn.py` and `src/UnifiedLstmGruTcn.py` are used). Wire it or remove it.

### The deep-learning tuner's score outside the lockbox

**Built.** `HyperoptDeepLearning.py` runs a fixed design behind a gate, with resume, pruning, the production training budget and a planted control on the result. See [tuning](tuning.md).

**Remains.** Its validation split is the last 20% of each retrain's history, which contains the lockbox period; the gate records say so. Open: score on validation windows that leave the lockbox out, like the other tuners.

### What the planted controls do not cover yet

**Built.** `src/PlantedControl.py` trains a deep-learning row on a history with a known dependency and says whether the row can see it at its settings ([models](models.md#planted-control-srcplantedcontrolpy)). Since 28 December 2026 the set games have their own shapes, a second reading of the learning check shows what the loss hides there, and the boosting rows have a control of their own. The special numbers have a reading and a plant of their own since 29 December 2026.

**Remains.**

- Recording a control for every served row, on the server and overnight. Only Pick3 has records, seven made by hand from 25 to 27 December 2026; those of `UnifiedLstmTcn Model` and `Autoencoder Model` are of the networks before 28 December 2026 and no longer count. For a row without a current record the pages say that what it can see is not known.
- The special numbers at the served settings, and at weaker strengths than 0.5. At the code defaults some rows miss even that strong a rule on EuroDreams (`GNN Model`, `TCN Base Model`) and Vikinglotto (`GNN Model` and the two unified rows).
- The boosting and statistical rows' special numbers: in no control.
- The LSTM rows on the set games: checked on the Pick3 shape only.
- The market games: no shape of their own, so what the deep-learning rows see there is not known.
- `UnifiedLstmTcn Model` on EuroDreams saw nothing at the two settings tried, and on Vikinglotto it is blind at the defaults the reset gives it (2 of 6 seeds). Its *counts-only* on both says nothing.
- A page that shows whether a memorise row memorised, and the kernel width of an artifact (`bandwidth()`). Both are stored or can be read; no page has them.

### The trained rows' inputs

- **RL Ticket's rank feature.** `meanRank` is a number's place in the ticket sorted by size, so in practice its size. A policy that finds weight on it leans to small or large numbers: in one trial run its 20 Keno numbers were all 34 or lower. It has to become the place in the other row's own ranking, or go.
- **MarkovMonteCarlo's vote on Lotto.** 1,000 simulated tickets leave some chance in the column that the trained rows read: two seeds share 79% to 100% of their tickets, and 93% to 100% with 16,000. Raising it breaks the series of those rows on Lotto once more.

### Control readings

**Built.** The Sunday control jobs and the reading the scheduler writes to `data/readings` when the last of them finishes. See [research](research.md) and [operations](operations.md).

**Remains.** Reading them, week after week: with this many rows, columns and games tested, one passes by chance in many weeks, so only a result that stays counts. Two decisions wait for them:

- Which market test counts, the block shuffle or the forward difference, after both have run side by side ([research](research.md)).
- Whether a tuner's replacement of a boosting row's settings should restart its follow-up. It does now, so a row that is replaced often may never reach a verdict.

### 14. Experiment: tuning the Council's row models

**Built.** The Council rows and their models' settings file. See [roadmap item 12](#12-council-rows-tickets-from-the-llms).

**Decided (22 November 2026).** The aim is twofold: rows that arrive every morning and differ from day to day, and more profit per game. Local machines only.

**Remains.**

- A tuner for the row models on the GPU worker, where a ticket takes seconds: sampling settings (temperature, top-p, top-k), the prompt (how many draws are shown, how the tally is laid out) and which model answers. The models on the DL360 take minutes a ticket and stay out of it.
- Two scores, kept apart. Arrival and variety are measured directly and can be tuned. Profit goes through the same gate as every other tuner; the expectation written down beforehand is "no better than a random ticket", because the controls find no structure in the draws for a setting to exploit.
- Later, only if the first part shows something: fine-tuning a small model on the draws (LoRA, models up to about 4B on the 11 GB card).

### 18. Two newer foundation rows: Chronos-3 and Timestral

**Built.** Nothing of the two new rows. `Chronos Model` (Chronos-2) and `TimesFM Model`, and the class they share, are on [models](models.md), *Foundation models*.

**What.** Two more zero-shot rows beside those two: a subclass of `src/FoundationModel.py` and a worker script in `src/foundation/` each, on the same input (the last `foundationContext` draws, one step ahead): one series per drawn position on the sorted set games, and one 0/1 series per label where the numbers are categories (Pick3, Joker+, the market games, a single special number). Local open weights only, no outside API: Chronos-3's steering by text is documented only through a paid cloud service, so only its numeric forecasts are in scope.

| Fact | Amazon Chronos-3 | Mistral Timestral |
|---|---|---|
| Released | 4 December 2026 | 15 October 2026 ([arXiv:2610.37585](https://arxiv.org/abs/2610.37585)) |
| Checkpoints: parameters, download | `amazon/chronos-3-tiny` 25M, 50 MB; `-mini` 46M, 93 MB; `-small` 156M, 311 MB; `-base` 473M, 947 MB; `-large` 1.5B, 3.0 GB | `mistralai/Timestral-5M` 21 MB; `-28M` 111 MB; `-123M` 490 MB; `-209M` 837 MB |
| Licence | Apache-2.0, code and weights | code Apache-2.0; weights under a modified MIT licence with a revenue clause, to be read before use |
| Package | `chronos-forecasting` 3.0 from PyPI | from its Git repository only; no PyPI package |
| Minimum versions | Python 3.10, torch 2.7, transformers 5.0, numpy 2.0, pandas 2.2.2, accelerate 1.3.0 | Python 3.10, torch 2.4 |
| Output | 103 quantile levels, 0.001 to 0.999 | 21 quantile levels, 0.01 to 0.99, not evenly spaced |
| On a CPU | the publisher names tiny, mini and small for CPUs and says base and large require a GPU; no timings published | the publisher reports CPU operation (17 to 113 ms a forecast on 8 threads, its own measurement on another task) |

- The library directory on the main server meets every minimum (Python 3.10.12, torch 2.14, transformers 5.17, numpy 2.2.6, pandas 2.3.3, accelerate 1.15). The installed `chronos-forecasting` is 2.3.2. Installing 3.0 replaces it, and the Chronos-2 row loads through the same package.
- `src/foundation/quantile_labels.py` needs no new mapping: `label_probabilities` and `quantile_mean` read any increasing list of levels. A worker answers both requests, the label read and the mean read (`"read": "mean"`). `levels_within` gives evenly spaced levels only, so the Timestral worker passes its 21 levels as published and the Chronos-3 worker asks within 0.001 to 0.999.

**Decided (18 December 2026).**

- Checkpoints: `amazon/chronos-3-small` or `amazon/chronos-3-base`, and `mistralai/Timestral-209M`. On the main server the foundation workers run on the CPU (the library directory holds a CPU build of torch; the card is used by the deep-learning rows), with 16 GB of memory; the first timing there settles the Chronos-3 size.
- The rows are on by default, as the existing two. The meta-learner feature columns are off by default: a default-on column changes the base-model set, so every cached score table is recollected, and a machine without the model's package gives an all-zero column.
- Weights and wheels are fetched beforehand under the 1 MB/s limit of the line ([tuning](tuning.md)), on the main server and on the CPU worker, never by a nightly run: a worker process loads from the local cache only ([models](models.md), *Fetching the weights*), so a model whose weights are not there gives no row.
- Revisions are pinned as for the two existing rows: the checkpoint revisions, and the Timestral commit.

**Why the expectation is modest.** The benchmark figures of both models are the publishers' own; no independent replication is found. Published tests of earlier models of this kind (the Chronos family, TimesFM, Moirai) on financial returns do not find them reliably better than no-change: none of 160 tested cases beat it on intraday index futures ([arXiv:2611.12141](https://arxiv.org/abs/2611.12141)), gains over a random walk on daily share returns are "small and sparse" ([arXiv:2606.27100](https://arxiv.org/abs/2606.27100)), and off-the-shelf models "generally perform poorly" on daily excess returns ([arXiv:2511.18578](https://arxiv.org/abs/2511.18578)); neither new model is in those tests. This project's record since September 2026 has two readings of the existing rows. Both were made with the earlier way of reading a forecast, which distorted the tickets and probabilities on Pick3, Joker+ and the market games; on those games the new rows are to be compared with later readings only:

- **Performance report** (hits, 18 December 2026): the Chronos-2 and TimesFM rows are not told apart from chance on any game (smallest one-sided p 0.17 before correction), and neither is in a top 5.
- **Sunday market report** (proper score, eight readings from 18 October to 13 December 2026): Chronos-2 is above uniform on crypto every week (+0.065 to +0.076 nats), no different from the column frequency and below GARCH: it follows how often each bin comes up, not when. On shares and the crypto week game it is no different from uniform; on the shares week game it is below uniform since 8 November. TimesFM has no proper-score reading: its feature column is off.

The item tests newer technology against the same controls and is not an expected improvement. A reading that does not tell the new rows apart from chance would be a result for these models on this record, not a verdict on the games.

**Remains.**

- A subclass and a worker script per model, on the JSON-lines contract of the two existing workers.
- The five places in `Predictor.py` (import, instance, row loop, meta-learner feature loop, instance map) and `src/ModelFactory.py` (`BASE_MODEL_NAMES`, `FOUNDATION_MODELS`, the self-check cases), with the worker-script list in the self-check of `src/FoundationModel.py`.
- A row switch and a feature switch per model, each with its Parameters card and help text.
- Docs: [models](models.md), [research](research.md), [tuning](tuning.md), [operations](operations.md) and the README.
- Installs on both machines, the main server and the CPU worker: libraries and weights, with a check that package 3.0 still loads `amazon/chronos-2`.
- The reading on the lottery games: the rows against `OrderStatistics Baseline` and the chance level in the performance report ([scoring](scoring.md)), counted only when a result stays week after week.
- The reading on the market games: the proper score against GARCH and the column frequency in the Sunday market report ([markets](markets.md)). That report scores a foundation model only when its feature column is on, so how the two rows get into it is settled before the first reading.
- Open: whether `Chronos Model` (Chronos-2) stays beside the Chronos-3 row for a period, so the two are compared on the same days.

### 19. A neural network of Transformers (NNT), with smaller steps first

**Built.** Step 1, the better `Transformer Model` row: [models](models.md#long-range-temporal-context-transformer-model-srctransformermodelpy), and the same change in the `TCN Base Model` row ([models](models.md#tcn-srctcnpy)), the two unified rows and the Autoencoder. No deep-learning row reads the drawn values as quantities any more. Of the NNT itself nothing. What it is, how far the row is from it and what the paper does not show: [research](research.md#candidate-method-a-neural-network-of-transformers-nnt).

**What.** Find out whether a grid of small Transformer cells that share one block and exchange their states can see a rule with a memory (a running total, a parity) that no row in use can see. The smaller step came first, because it is cheaper, and because an NNT compared with a weak Transformer would look better than it is.

**Step 2, the NNT.**

- A research script, not a row: a small grid (4 x 2 first, 8 x 8 only if that learns), one shared block, on planted rules with a memory.
- The comparisons, stop rules and fair histories that [research](research.md#candidate-method-a-neural-network-of-transformers-nnt) names, with a single looped cell at the same training time.
- The training time on the 11 GB card is measured before anything is planned nightly.

**Other methods in the same queue.** Each needs its own planted pattern that the present rows miss before it is built:

- *A tensor network* (weights kept as a chain of small tensors): for links between many positions of one draw. It runs on a classical machine and is a fair classical comparison for the quantum rows.
- *A Toeplitz network* (a learned weight per distance between draws, no attention): for rules of the kind "so many draws ago", where the planted controls find the present GNN weak.
- *A network with links that change over time*: the smallest step, as the TCN and LSTM rows cover most of it.

**Done when.** The NNT has either found a planted rule that none of its comparisons finds, or is recorded as not doing so.

### Later, only if the tracked results justify it

- Fine-tuning a foundation model instead of using it zero-shot.

## Platform

### 8. Pipeline scheduling inside the server

**Built.** The server's scheduler (`jobs.js`) owns the daily predictor runs, the Saturday tuning chain, the Sunday controls and the on-demand jobs. Each lottery game has a predictor job of its own, so one game's failure cannot cost the others their run; crypto and the stocks are one job each, because a base game and its week and month games share their data. A failed job, a run without data and a worker that misbehaves raise a notification for the administrator in the app. See [operations](operations.md).

**Remains.**

- Notifications to a chat app (Telegram or similar) when one is raised, if the app's own notifications prove not enough. Low priority. The server has no mail code.

### 9. Day-file storage: from one JSON per game and day to SQLite

**Built.** Nothing; the store is one JSON file per game and scored day under `data/database/<game>/`.

**The cheap first step.** Every day file carries two raw probability arrays, `currentPredictionRaw` and `newPredictionRaw`: the predictor copies the previous file's array into the new file and nothing reads them afterwards (the two helpers that did, `extractFeaturesFromJsonForRefinement` and `extractFeaturesFromJsonForDetermineTopPrediction`, have no caller). Dropping them shrinks every new day file without a migration; the model rows, with up to three variant rows per model, are the larger part of a file. The arrays are kept for now.

**What a migration has to carry.** The day files are written by:

- `Predictor.py`: the fresh day, both steps of the history rebuild, `update_matching_numbers`;
- `HyperoptDeepLearning.py`'s rebuild;
- `src/MarketSettle.py`, which settles the market days;
- `CouncilRows.py`, which adds the Council rows to each lottery game's newest day file.

They are read by:

- the app's JSON: `workbench.js` and `lottery.js` (a game's draws, one draw and the coming one, scored by `draws.js`), and `standing.js` and `phasewhatif.js` through `workbench.js`'s `dayFilesOf` and `readDay`;
- `src/RowChance.py` (the method changes) and `src/MarketOrders.py` (when a ticket was made), which read the folders themselves;
- `Helpers.generate_model_performance_report`, which scans every file of every game in each run and feeds the ranking, the null band, the since ranking and the combination search with its fair-draw control;
- `HyperoptRLTicket.py` and `HyperoptEnsemble.py`, which learn from the stored days.

**The natural shape.** One SQLite file next to `db.sqlite3` and `data/markets.sqlite3`, with tables `days` (game, date, real result), `rows` (day, model, ticket, hits, profit) and `raw` (the arrays, if kept). The daily commit of that data becomes a text export per game and year, the way the markets keep `data/markets/<market>/results-<year>.csv`, so the repository keeps a diff-friendly record and the binary store stays out of it. The predictions and results of a day are then one query instead of a file per game, and the page reads stop scaling with the number of days.

**Trigger.** Not size on disk. Do it when the pages need queries the files cannot give cheaply (a model's history over years, a per-instrument view across markets), or when the report's scan over every file starts to cost seconds in the daily run. Until then, dropping the raw arrays is the lever.

### Cleanup

- Remove the old `Council_Integration.md` at the repository root.
- Remove stale shares control files left in the controls folder on the production machine.

## Completed

- **1. Settings dropdown removed.** The global model filter and the unused Keno form are gone; every page shows every row.
- **2. Best combination of models.** The portfolio report with its fair-draw control, and the tuned `SubsetEnsemble Model` row ([scoring](scoring.md), [tuning](tuning.md)).
- **3. Login.** A login form with roles, sessions and user management ([operations](operations.md)).
- **5. Foundation models.** `Chronos Model` and `TimesFM Model` as zero-shot rows beside the `OrderStatistics Baseline` ([models](models.md)).
- **6, Q0 and Q1.** The null, shuffled, synthetic and irrelevant-feature controls, the lockbox, calibration metrics, and the quantum meta-learner rows with their classical SVM control ([research](research.md)).
- **6, Q2 first build.** The randomness-discrimination experiment and its weekly run ([research](research.md)).
- **7, phase 1.** The per-slot vote for Pick3 ([models](models.md)).
- **8, the scheduler.** The server owns the schedule; the crontab entries are gone ([operations](operations.md)).
- **10, step 1.** Three extra lotto numbers per row, scored against chance ([scoring](scoring.md)).
- **Gates for every tuner**, the deep-learning tuner included ([tuning](tuning.md)).
- **Prize-table scoring** for Lotto, EuroMillions, EuroDreams and Vikinglotto ([scoring](scoring.md)).
- **Fixed designs in the tuners**, run every four weeks: the same points per row on every run, and a gate margin that allows for the number of trials ([tuning](tuning.md)).
- **Watches with a stated false-alarm rate**, and a planted control behind Q2's *within* ([research](research.md)).
- **Worker machines.** A GPU lane and a CPU lane, with the Sunday controls on the CPU worker ([operations](operations.md)).
- **Hyperopts, backtests and parameter overrides from the admin pages**, and variant rows per model ([tuning](tuning.md), [models](models.md)).
- **15. Experiment: a Pick3 network with hand-written weights.** Closed: neither the written nor the trained network beats the plain counts ([changelog](changelog.md), 22 November 2026).
- **16. How long a place is held.** Beside the best model, the best combination and each of the top 5: the draws in a row and a score, with a table of who held the top ([scoring](scoring.md)).
- **17. The phase-shift page as a "what if".** Each lottery row played at its peak lag, in euro, beside the row as played and a lag picked at random; on the Phase-shift page only ([scoring](scoring.md)).
