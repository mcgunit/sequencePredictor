# Changelog

What was decided, built, fixed, measured and found in this project, by date, newest first. The other pages describe how the software works now; this page records how it came to be that way. Each entry names the page that documents its subject. Figures in an entry are the figures of that day.

## 2 January 2027

Built in the development checkout on this date; not live. No page changed.

### The research programme: P0 to P2 in full before the self-learning benchmark

*Pages: [roadmap](roadmap.md), [research](research.md)*

**Decided.** The priorities P0 (trust the measurements), P1 (method fidelity) and P2 (calibrated conclusions) are finished in full before anything of P3 (the self-learning benchmark) is built, a small Pick3-only version included. A benchmark that rests on scoring and controls that are not yet verified can show learning that is not there.

**Found.** The state on 31 December 2026, read line by line against the code by four readers and four checkers: the exit conditions of P0, P1 and P2 are met in part, P3 is not started. A second reading on this date asked one question: what in the code as it stands could make a replay of the selecting pipeline over planted and fair histories report learning, or a discovery on a fair history, that is not there. Four readers, a checker for each and one reader for what all of them missed: 60 findings, 46 confirmed as stated, 14 narrowed, none refuted, and 19 more from the checkers and the last reader. Every reader and checker belongs to the build itself; none of this is an independent review. The kinds:

- **Stored state without the identity of its history.** The cached score table of the meta-learners, the boosting rows' fit cache, the foundation rows' forecast cache, the Keno sub-selection's day table, the stored deep-learning weights and the day files are found by game name, path or date. Two synthetic histories of one game share one calendar, so the second is handed what was made on the first.
- **The wall clock.** The gate dates its records, and the daily run stamps its tickets, with the time of the run. In a replay of dated history every ticket is late, no ticket is live, the row test has nothing to read and the forward score of a served set never appears: a fair history would pass because nothing could be found at all.
- **Scoring that differs between arms.** See the scoring fixture below.
- **The gate.** A reference that cannot be scored blocks nothing. The false-replacement level of an untuned row is 0 to 3.5% a run at eight design points and 5 to 12% at two in stand-in runs, not one figure. The RL and quantum tuners do not hand the gate the number of design points, so lost trials lower the margin: about 14% false replacements with one scored trial left, in a stand-in run at a margin of one standard error. The tuning control on fair histories runs the search and never the gate.
- **The synthetic history writer.** See below.

About two fifths of the findings (32 of 79) are conditions for the benchmark itself (seeds, folders, what is registered beforehand) and not defects of today's code.

### First round of P0: pins and guards

*Pages: [scoring](scoring.md#the-scoring-fixture), [tuning](tuning.md), [research](research.md), [models](models.md), [operations](operations.md#testing)*

Nothing in this round changes a served ticket or a published figure.

**Built.**

- **No row reads a later draw** (`src/NoFutureCheck.py`, new). On made-up histories (400 Pick3 draws, 230 Lotto draws, four days each), for every statistical and boosting row of `ModelFactory.build_models`, the Backtester's three baselines and the loader: the ticket, the raw scores and the draws read for a day are the same from the full folder with `skipRows`, from a folder cut before that day and from a folder whose later draws are rewritten. Four toy rows that leak in four ways must be caught. Two recorded exceptions are held to their measured counts: the loader with a window in years shows a day read through `skipRows` fewer draws than the cut folder does, and the boosting tuner's fit per seven draws, counted from the newest draw, is not the cut folder's fit. Neither reads a later draw. The deep-learning, quantum, foundation, Council, meta-learner, vote, RL and market rows are named as not covered.
- **The synthetic history writer** (`PlantedControl.write_history`). It removes the game's own year files before it writes: until now a history cut at an origin kept the later years' files and the loader read them (855 draws loaded where 500 were written). It writes every column of the game: until now the main numbers only, so that the game's own column cut took the last main number on Lotto and Joker+. `upto` cuts a history on the dates it has in the whole history. The planted control's own files are byte for byte as before (`control_folder`).
- **Rule pins of the fair generators** (`src/ControlHistories.py`): two different stars, Lotto's bonus outside the six, Keno 20 different numbers of 1 to 70, repeats on Pick3 and Joker+ at the fair rate, and the counts of 4,000 synthetic draws per game. No rule is broken; the generators give the same draws seed for seed.
- **Caches know their draws.** The score table stores one digest per draw (`history_draws`); the trainer, the quantum tuner and the Sunday feature control refuse a table of other draws or without digests. The boosting and foundation caches and the Keno day table carry a digest of the data folder's files in their key; the daily run's artifact cache is keyed on path, time and size.
- **The scoring fixture** (`test/fixtures/scoring.json`, `src/ScoringFixture.py`, `test/scoring.test.js`): 85 hand-computed cases, twelve Python scorers and four functions of `draws.js`. The Backtester reads Pick3 and Keno from a folder name too (`Helpers.game_of`).

**Found by the fixture.** Every legal ticket is scored alike by all sixteen scorers, prize tables, stakes, Joker+ runs, Keno sizes and Lotto's nine included, except for the recorded entries: three Pick3 counts that are shared digits (the Backtester's `_hits`, the *matched* of a deep-learning backtest, the day files' `match_count`) and the pages' *membership* that counts cells; Joker+ in the ensemble tuner; a draw without a ticket; tickets that are not legal or of another era; a ticket without its special numbers. Also recorded: the game's name in the month count and the ensemble tuner, and two properties (the Pick3 triple's stake, the Joker+ baselines without a sign). No scorer's answer on a production game name was changed: these are definitions to decide.

**Found on the side.** 33 EuroMillions draws of 2004 (13 February to 1 October) stand in the year file in drawn order, not ascending, stars included; every other year looked at is sorted.

**Checked.** Each lane by a second reader who undid the fix in a copy and ran the new checks: the pins that passed on the old behaviour were repaired, four regression pins excepted (among them the ticket comparison of the no-future check, which did not see a frequency row reading one draw too far; it now compares the draws read). `npm test` steps: 119, none failed.

**After deploy.** The eleven cached score tables carry no digests and are collected again at the first trainer or quantum-tuner run, which a new draw forces anyway. A retrain that collects every table takes about 6.4 hours (Keno's table 4.0). A deploy between the quantum tuner and the trainer of one night costs that a second time. The Sunday feature control skips a game until its table is rewritten: a deploy between a Saturday retrain and the end of that Sunday's controls leaves the feature control without a game, and the job ends with status 1 (NOTHING WRITTEN). The tables a quantum hyperopt left on a worker are collected again at the first run there.

**Open.** The definitions the fixture lists; the loader's window and the boosting tuner's fit cadence; the gate (unscorable reference, level per number of design points, design count from the RL and quantum tuners); a clock that a replay can set; the deep-learning weights and the day files, still found by game name and date; the readers of stored tickets without a bound at the newest draw; the Keno profit of a history named by its folder in the statistical and boosting tuners and the null control; the special numbers' range per era in the synthetic histories; the 2004 rows; the records of findings and the replay on the real record that P0 asks for.

## 31 December 2026

The build of this date went live at 00:37. No changed page has been seen in a browser.

### Q2: the null bound is a rank

*Pages: [research](research.md#randomness-discrimination-q2), [operations](operations.md), [roadmap](roadmap.md#6-quantum-research-what-phases-q0-to-q4-still-need)*

**Found.** The null bound of 30 December, the mean of the fair histories' means + k sd, lets more fair histories pass than the 2.3% it aims at, because those means are skewed to the right. Measured again on 600 fair histories (120 per game shape, 80 more than the day before): 3.9% pass with a bound from 20 histories, 3.4% to 4.9% by game shape, and 21 of 600 (3.5%) when all the other 119 of a game shape make the bound. The 4.7% of the entry of 30 December came from 200 fair histories and was too high; the excess over 2.3% stands.

**Decided.** The real history is held against the fair histories by its rank. It reads above the null band when its mean over the seeds is above the mean of every one of 39 fair histories, each read over the same seeds; a fair history that reads exactly as high counts against it. If the real history is one more draw of the fair generator, the 40 means can stand in any order with the same chance, so this happens 1 time in 40, whatever their spread or skew. The reorderings' bound, its margin, the seeds (20) and the logit scale of the market games are kept. This is pipeline 5 and verdict version 8, for every game.

**Measured.** 8,000 new comparisons, run on the evening of 30 December with the seven models of the Sunday run (80 more fair histories per game shape against the fair histories of seeds 1 to 20), read together with those of 30 December. The rank's bound, the highest of 39, was drawn 20,000 times from the 120 fair histories of a game shape.

| | Bound of 30 December (20 fair histories) | Rank (39 fair histories) |
|---|---|---|
| Fair histories that pass the null bound | 3.9% of 600, aim 2.3% | 1 in 40 by construction |
| Planted histories found at the 39 strengths around the limits | 71.7% | 69.1% |
| Detection limits | Lotto 1.5 and 0.2, EuroMillions 1.5 and 0.15, Keno 1.35 and 0.75, Pick3 1.5 and 0.2, Joker+ 1.5 and 0.35 | the same ten figures |

The rank costs power just under the limits, most on Lotto, whose fair means are the most skewed (+1.0): a frequency plant of 1.35 is found in 48% of the cases where the bound of 30 December finds 72%, a serial plant of 0.15 in 58% against 73%, and one draw in ten keeping two numbers in 7% against 24%. Pick3's frequency plant at 1.5 stands on the 80% line itself.

**What the 1 in 40 covers.** It is exact against the generator of the fair histories: the drawing rule for a lottery game, a matched random walk for a market game. It holds per game and per run, so over the eleven games of a Sunday run a fair history passes the first tick about once in four Sundays (11 in 40), before the rule for too few draws. *Above* needs the reorderings' bound as well, so at most 1 fair history in 40 reads *above*; how many pass both is not measured.

**Built.**

- A game is 1,200 comparisons (20 seeds x 39 fair histories, 20 reorderings and the real history) where it was 820. The Sunday run is estimated at about 9 hours on the DL360 and two hours on the main server, by scaling the estimates of 30 December; no run at full size has been made.
- `--histories` now counts the fair histories only (39 to 999, default 39) and `--reorderings` the reorderings (2 to 999, default 20). From 79 fair histories on, one may read at or above the real one.
- Both controls are read over the seeds on which the real history scored. A real history that alone lost seeds was otherwise ranked among histories read over other comparisons, and passed more often than 1 in 40: by estimate from the measured fair histories 2.5 to 2.7% with 19 of 20 seeds and 3.1 to 5.7% with 10.
- The real history's scores are read at four decimals, as the controls are stored, so a fair history in the real one's place has exactly the mean it has among the controls.
- A run with fewer than 39 fair histories scored reads *failed*. The record keeps the bound of 30 December beside the rank as context (`null_threshold_normal`).
- The Controls drawer, the Randomness drawer and the weekly reading say how many of the 39 fair histories read at or above the real one. The Controls and This week pages and the signal name the fair histories behind the threshold.

**Reviewed.** Three independent reviews found no defect in the rule. On 40,000 made-up records per case the rank passed 2.53% to 2.57% at 39 histories (2.50% expected, give or take 0.08), never more than 1 in 40 with ties, and exactly 1 in 40 when every history took the real one's place in turn. Verdicts of older records are unchanged: 30,000 made-up records of the older pipelines and the stored ones read the same before and after. The reviews found that a real history which alone lost seeds no longer had the level; that is the repair above. Not seen: a run at full size, a run on the DL360, and any page in a browser.

**Series break.** No bound or label of a version 8 record is comparable with an older one, and the runs of weeks start again for every game. On this date production holds no record under versions 5 to 7.

**Still open.** The classical suite alone, EuroDreams, Vikinglotto and the market games have no detection limit under this rule. The reorderings' bound is still a mean plus standard deviations, and its own false alarms are not measured. Q2 reads the main numbers only.

## 30 December 2026

The entries of 29 December reached production on this date at 18:05, pulled by the evening stocks run, so the pipeline ran them from then on. Their pages, the Signals card line and the notification went live with this date's entry, at the server restart of 20:14. No changed page has been seen in a browser.

### Q2: both bounds from histories read as the real one is

*Pages: [research](research.md#randomness-discrimination-q2), [operations](operations.md), [roadmap](roadmap.md#6-quantum-research-what-phases-q0-to-q4-still-need)*

**Found.** Q2 held the real history's mean over 20 seeds against a bound made for one single comparison. A mean over 20 seeds moves far less than one comparison (a standard deviation of 0.011 to 0.015 against 0.039 to 0.048), so the bar stood far too high. None of 200 fair histories passed it, where 2.3% should. The detection limits of 22 and 29 December were measured behind that bar. The bar was too high, so no *above* was made easier by it; a *within* ruled out less than a like-with-like bar would.

**Decided.** Both bounds come from histories that are read exactly as the real one is. The null band is made from 20 fair histories and the shuffled bound from 20 reorderings of the real draws, each compared with the fair history of every seed and read on its mean over the seeds. The bound stays the 97.7% prediction bound, now for one more history, with k from the number of histories. The margin on the shuffled bound and the logit scale of the market games are kept. This is pipeline 4 and verdict version 7, for every game.

**Measured.** 12,760 new comparisons with the seven models of the Sunday run, read together with 2,140 earlier ones of the same code: 40 fair histories per game shape, ten planted histories per strength, and reorderings of fair and planted histories.

| | Rule until today | Rule of today |
|---|---|---|
| Planted histories found at the 39 strengths around the new limits, read over 20 seeds | 35% | 72% |
| Fair histories that pass the null bound (aim 2.3%) | 0 of 200 | 4.7%, give or take 0.7 |
| Fair histories that pass both bounds | not measured | not measured; about 1% with fair histories in the place of the reorderings |

The 39 strengths lie one step lower than those of the 29 December entry, where the rule until today found 65%. Seven of the ten detection limits move, four by one step and three by two: Lotto 1.5 and 0.2 (was 1.75 and 0.35), EuroMillions 1.5 and 0.15 (2 and 0.25), Keno 1.35 and 0.75 (1.5 and 0.75), Pick3 1.5 and 0.2 (1.75 and 0.2), Joker+ 1.5 and 0.35 (1.75 and 0.35). The first figure is the frequency plant, the second the serial one. The limits of before were read over 4 seeds; one of the two steps of Lotto's serial plant comes from reading over 20. A Lotto history in which one draw in ten keeps two numbers of the draw before is found in about a quarter of ten planted histories.

**The bound lets too many fair histories pass.** 4.7% against an aim of 2.3% at 20 seeds, give or take 0.7 (200 fair histories, one block of seeds per game shape; 10 of 200 when the other 39 of a game shape make the bound). At 10 seeds it is 3.2%, which is within the noise of 2.3%. The means of fair histories are skewed to the right, which a bound from a mean and a standard deviation does not cover. A bound from ranks is exact by construction: the real history above every one of 39 fair histories passes in 1 of 40 and finds 68% of the same planted histories. It is on the roadmap and not built.

**Seeds.** The run keeps 20 seeds. With 10 the table is the same within one step and 68% is found instead of 72%, at half the comparisons.

**A run of weeks is not independent evidence.** The seeds change every week and the history does not. A history that is high by luck stays high the week after. The Controls help says so.

**Built.**

- A game is 820 comparisons where it was 60. They run side by side, one process per core less two, and the record does not depend on the number of processes. From timing trials the Sunday run is estimated at about 6 hours on the DL360 (4.5 before) and about an hour and a half on the main server.
- A record holds the two controls as grids, each control history's mean, and the real history's place among them. Older records are read as before: 396 of 396 verdict fields of eleven production records are unchanged.
- A record is written whole or not at all. A game without a result ends the run with exit code 1 after every game has run, so the Jobs page no longer shows such a run as clean. The log warns when part of the controls did not score.
- The Controls, This week and Randomness pages name the fair histories beside the seeds, and the drawer shows each history's mean and the rank.
- `power_table` reads a planted history through the verdict's own code.

**Reviewed.** Three independent reviews found no defect in the rule. What they found in the run was repaired afterwards: on Python before 3.11.5 a pool process that died kept the run from ending, although its records were written; a run with a failed game ended with 0; the record was not written whole; `--reanalyze` stopped on a damaged record; a rebuilt pool left no line in the log. A second round checked those repairs and every figure of this entry against the raw comparisons. Not seen: a full run at 20 seeds and 20 histories, a run on the DL360 beyond a timing trial, and any page in a browser.

**Series break.** No bound, mean or label of a version 7 record is comparable with an older one, and the runs of weeks start again for every game. Production holds no record under versions 5 and 6: its first Sunday run on this code goes from pipeline 2 straight to pipeline 4.

**Still open.** The classical suite alone, EuroDreams, Vikinglotto and the market games have no detection limit under this rule. Q2 reads the main numbers only.

## 29 December 2026

The build of 28 December went live on this date at 00:35, with its reset of 110 served values; the meta-learner retrain that follows it ended at about 17:45, for all eleven games. The entries of this date are not live on it. No changed page has been seen in a browser.

### A learning check for the special numbers

*Pages: [models](models.md), [research](research.md#signals), [tuning](tuning.md)*

**Found.** A rule in the special numbers alone reached the deep-learning rows, but on the set games no check reported it. With the stars following the previous stars half of the time, six of six trainings read *counts-only*.

**Built.** `specialReading`: the second reading of 28 December, for the stars, the dream number, the Viking number and the zodiac sign. It stands beside the verdict and decides nothing. A row that passes gets a tag on the Models page, its own line on the Signals card and a notification, always *to be confirmed*. The card also says when a game's special numbers were not read.

**A different z.** These heads have 5 or 12 values and as few as 64 windows. There the mean over its standard error passes 3 on fair draws in up to 1.0% of the cases, for an output that avoids the last value. The reading takes its z from the exact law of fair special numbers instead: at most 0.25% in the same 56 cases of 20,000 histories each. The bar stays 3, and the reading of the main numbers is unchanged. The first version of the formula could read a wrong guess as a pass, when an output moved on one or a few windows only (up to 0.7% of fair histories, for one kind of output). It is now held to a bound that such a guess cannot pass.

**A planted control.** The plant `special` puts a rule in the special numbers and leaves the main numbers fair. Seeds that saw a rule at strength 0.5, code defaults:

| Row | EuroMillions | EuroDreams | Vikinglotto | Joker+ |
|---|---|---|---|---|
| Transformer | 3 of 3 | 3 of 3 | 3 of 3 | 3 of 3 |
| LSTM Base | 3 of 3 | 3 of 3 | 3 of 3 | 1 of 1 |
| LSTM Smoothed | not run | 3 of 3 | 2 of 3 | not run |
| Autoencoder | 3 of 3 | 3 of 3 | 2 of 3 | 3 of 3 |
| TCN Base | 3 of 3 | **1 of 3** | 2 of 3 | 3 of 3 |
| UnifiedLstmGruTcn | 3 of 3 | 3 of 3 | **1 of 3** | 3 of 3 |
| UnifiedLstmTcn | 3 of 3 | 2 of 3 | **0 of 3** | 3 of 3 |
| GNN | 2 of 3 | **1 of 3** | **0 of 3** | 3 of 3 |

Strength 0.5 means a dream number that follows the previous one on 60% of the draws instead of 20%. That is a very strong rule, so a silent check of a row in bold says little about these games, and no row was tried on a weaker rule. The settings the rows are served with were not tested either.

On fair draws 1 of 320 trainings of one day passed (z 3.07).

### Q2: the quantum models at the width of the served rows

*Page: [research](research.md#randomness-discrimination-q2)*

**Built.** On the lottery games the two quantum models of Q2 run at an encoding scale of 0.2 instead of 1.0, as they do on the markets. The detection limits were measured again.

**Measured.** On their own the quantum models see weaker biases: the kernel a frequency bias of 1.75 instead of 2.5 on Lotto and Pick3. **The verdict gains nothing.** The classical models see more than either, and at 0.2 the quantum models vary more on fair draws, which raises the bound for the whole suite. At the edge of the ladders the full suite finds 65% of the planted histories at 0.2 and 67% at 1.0; the classical suite alone finds 67%. That is the height of the bound, not a loss that is shown: at an equal rate of false alarms the three find the same share within the noise. In the table of limits three games lose one step: Lotto's serial plant (0.25 to 0.35), and the frequency plants of EuroMillions (1.75 to 2) and Joker+ (1.5 to 1.75). With the bound from 60 fair seeds instead of 20 only Lotto's step remains. The classical suite came out exactly as on 22 December.

**Series break.** A lottery record made since is on pipeline 3 and verdict version 6, which is version 4's rule under its own number. It is not compared with an older one, and the runs of weeks start again.

**Still open.** Q2 and the fair-count tests read the main numbers only.

## 28 December 2026

Not live on this date: see [Deploying the build of 28 December](#deploying-the-build-of-28-december). No changed page has been seen in a browser.

### A third code audit: what the instruments could not see

*Pages: [models](models.md), [tuning](tuning.md), [research](research.md), [markets](markets.md), [operations](operations.md), [roadmap](roadmap.md)*

**Found.** 28 findings, each reproduced by a second, sceptical pass: 24 stood in whole or in part, one was refuted, three were known or deliberate. A second round on the open points added causes, given below, and found two defects in the backtests. Most are of one kind: a row or a check that could not have shown a signal, so its silence said nothing.

**What must not be read as evidence any more:**

- the quantum rows' results up to the retrain that follows this build, on any game;
- the zeros of `RL Position Model` on cryptomonth, and to a large part on cryptoweek;
- *counts-only* of the two unified rows on Keno, and of any deep-learning row on a set game where only the loss was read;
- the RL ticket's results on Pick3;
- the three CatBoost rows below, for anything but frequencies.

None of the measurements below says that the real draws hold a signal. They say what a row would have noticed. All of them are on made-up signals.

### The kernel width hid most of a signal from the quantum rows

*Page: [research](research.md#feature-encoding)*

**Found.** The encoding scale was served at 0.25 to 2.0, mostly at 1.0 or more. With a signal planted in the real score tables of all eleven games the kernel recovers 0.41 of it at 1.0 and 0.82 at 0.2, the VQC 0.39 and 0.79. The classical control had the same fault in a milder form (0.55 at gamma 1.54, 0.82 at 0.05). The entry of 28 September 2026 already noted that this setting matters more than any other. The tuner could not find it: without a signal every width scores the same, the best region was no design point, and the gate's fallback was itself 1.0.

**Decided.** The width is a decided value, not a tuning result: 0.2 on every game, gamma 0.05. The search is 0.1, 0.2, 0.4 and 0.75, and 0.01, 0.05, 0.2 and 0.5. The self-check plants a signal and fails when a default no longer sees it.

**Not a defect.** Pick3's second slot came out with an inverted calibration. The slope is -0.003 with a standard error of 0.196, and on re-dealt days 18% to 47% of fits come out inverted. Nothing changed.

### The per-position boosting rows threw part of a rule away at the ticket

*Pages: [models](models.md#gradient-boosting-srcboostingbasepy), [tuning](tuning.md), [scoring](scoring.md)*

**Built.** On the five set games `XGBoost Model`, `LightGBM Model` and `CatBoost Model` play the numbers with the highest probability summed over the positions, as the deep-learning rows do. Until now each position played its own pick and repeats were refilled.

**Measured** (share of what knowing a planted rule gives, two seeds, old to new ticket on the same fits):

| | XGBoost | LightGBM | CatBoost |
|---|---|---|---|
| Lotto | 0.63 to 0.76 | 0.58 to 0.72 | 0.27 to 0.37 |
| EuroMillions | 0.72 to 0.83 | 0.68 to 0.79 | 0.34 to 0.39 |
| EuroDreams | 0.25 to 0.31 | 0.24 to 0.28 | 0.16 to 0.25 |
| Vikinglotto | 0.20 to 0.24 | 0.17 to 0.20 | 0.11 to 0.17 |
| Keno | 0.54 to 0.75 | 0.55 to 0.75 | 0.14 to 0.32 |

On fair draws 14 of 15 pairs are within 1.6 standard errors of no difference. One, EuroDreams XGBoost, is 0.08 hits a draw lower (z -3.2); a pair that far off comes up in about 2% of such tables by chance. Run again on 18,000 other fair draws the new ticket was 0.01 hits a draw higher: chance.

**A planted control for the boosting rows.** 3 of the 36 served rows were blind to order while they still saw frequencies: `CatBoost Model` on EuroDreams, Vikinglotto and Keno. The reset gives them settings that see it (0.20, 0.16 and 0.34). Keno's CatBoost goes to 100 trees at a look-back of 4: that kept more of the planted rule than 50 trees at the old look-back of 43 (0.34 against 0.26, three seeds each), and a fit takes 146 s against 529 s, where the settings served before took 165 s. Search corners in which a row keeps the least of a rule are out of its range. `TopK` is read by no row any more.

**Backtests.** A backtest now shares its fits as the gate does. The backtest record counts its blocks from the oldest draw: until now a past month could change when new draws came in (Pick3 CatBoost, November 2026: -120 EUR on the data to 23 December, +41 EUR on that to 26 December). Its months are all made anew once.

### Three more networks read a draw as numbers, not as the average of a window

*Page: [models](models.md#unifiedlstmtcn--unifiedlstmgrutcn-srcunifiedlstmtcnpy-srcunifiedlstmgrutcnpy)*

**Found.** On Keno-shaped draws with a strong planted rule the two unified rows answered with the most frequent numbers (0 of 2 seeds each), and the Autoencoder showed a trace.

**Built.** The way of reading that the Transformer and the TCN got on 25 and 26 December, and, in the two unified rows, a learning rate that rises over the first five epochs of a fresh start. A run that goes on from stored weights does not rise: with 8 epochs a day the slow start every morning held the row back (Pick3's 28% rule, four days in a row: the reading was higher without it in 8 of 9 pairs). The Autoencoder keeps a short code of every draw besides the newest one: its layers reach only a draw or two back.

**Measured.** At the code defaults the top 20 numbers hold 41-42% (UnifiedLstmTcn), 43% (UnifiedLstmGruTcn) and 34-35% (Autoencoder) of the drawn Keno numbers, against 28-29% for the most frequent ones and 59% for knowing the rule. Pick3's 28% pattern, as served: UnifiedLstmTcn and the Autoencoder learn it in 2 of 3 seeds each (0 of 3 before); UnifiedLstmGruTcn reads it in 3 of 3, but its loss stays above the counts. No false alarm in 62 trainings on fair draws.

**Limits.** With the served settings several of these rows stay blind on Keno, Lotto, EuroMillions and Vikinglotto, so the reset gives those rows settings at which more of the rule was seen, mostly the code defaults. One of them stays blind there: UnifiedLstmTcn on Vikinglotto's own length (318 draws, 2 of 6 seeds; 0 of 6 at the settings served before). On EuroDreams UnifiedLstmTcn saw nothing at the two settings tried. Joker+ and the markets were not tried.

**Rejected.** Normalising before the attention: it cured the collapse, but the rows heard much less at normal rates. For the Autoencoder, the newest draw alone (deaf to a rule from five draws back) and every draw's whole state side by side (learned the 28% pattern in 0 of 3).

### A second reading for the set games

*Pages: [models](models.md#learning-check-srclearningcheckpy), [research](research.md#signals)*

**Found.** Nine trainings on made-up Keno and Lotto draws with a strong rule all read *counts-only*: the loss charges a row for every probability it moves without need.

**Built.** The learning check also asks whether the numbers a row leans towards are the ones drawn next. All nine now pass; of 166 trainings on fair draws none does. Each window is compared with the row's earlier outputs only: the first form averaged over all windows and gave rows that lean away from recent numbers a false pass in most fair histories of EuroDreams and Vikinglotto. Such a row carries *reacts to the last draws, to be confirmed*, also on the Signals card. The planted control uses the reading and has the set games' own shapes. On the Keno shape, TCN, Transformer and GNN see probability 0.3 in 3 of 3 seeds, where the loss alone saw it in none.

### The deep-learning rows' daily training

*Page: [models](models.md)*

- **One rule for the validation windows.** Six rows were served on other windows than the tuner and the backtest read. Now all read one window per held-back draw. **Decided:** when that gives fewer than 20 windows, nothing is held back and the row trains on every draw (cryptomonth).
- **A fresh challenger.** A few rows stood 0.01 to 0.05 nats above the plain frequencies for weeks, because the warm-start guard never compares with a fresh start. After seven such runs in a row a row now tries one, at most once in 30 days. The guard's own rule stands: it blocked no better epoch in 20 of 20 decisions. In a rehearsal on crypto four rows tried one: one kept the fresh weights (2.26 against 2.81), three the stored ones. It has not been run on the production weights. A run killed during the try does not try again the next morning.
- **Memorise rows that did not memorise.** They ran on their row's own learning rate and batch. They now train at 0.001 and 64 and store the share of their training draws they give back. Keno's LSTM still does not memorise (14%, the most frequent values 10%), nor does the Autoencoder fully.
- **Apply asks for fresh weights** when a hyperopt changes a deep-learning row's settings. Until now such settings might never reach the served row.

### Both RL rows train from zeros every day

*Pages: [models](models.md#ticket-construction-rl-ticket-model-srcrlticketmodelpy), [markets](markets.md#rl-position-model), [tuning](tuning.md)*

**Found.** The RL ticket trained on from a stored policy that never forgot. On Pick3 it had saturated: with a signal planted in the other rows' tickets it hit 0.158 of its digits over 40 days, against 0.425 for a policy that starts blank (chance 0.10). `RL Position Model` could take no position on cryptomonth whatever the calls were worth, because its risk aversion worked on plain money.

**Built.** Both train from zeros on a fixed seed. The RL ticket is the mean of five policies, the position's money counts in units of the game's own spread. On crypto the reward is as it was. On cryptomonth a planted call of correlation 0.1 to 1.0 now gets a size of 0.36 to 0.58, where it got 0.

**Read with care.** With calls that carry nothing cryptomonth still gets a mean size of about 0.3: the coins rose over the training months. No gate covers the month games, so the row carries that warning.

**Tried and dropped.** For the position row, zeros with one retrain's 30 steps: worse than the warm start. For the ticket, a fixed seed alone: repeatable, but mostly the seed.

### The statistical rows

*Pages: [models](models.md#statistical-models-src), [tuning](tuning.md)*

- **Equal digits and bins.** Markov's pair term scored them at half their chance. On the crypto week game the ticket now holds 3.15 equal pairs of bins instead of 2.16, where the weeks hold 3.20. The hits do not measurably change (0.608 against 0.607 a draw, standard error 0.07). Only Joker+, crypto and the crypto week game serve a pair weight.
- **Joker+ Markov** goes from order 3 to 1. On a planted rule (probability 0.3) order 1 gains 0.206 nats and order 3 0.114.
- **Steadier inputs for the trained rows.** Laplace's scores are now exact, and MarkovMonteCarlo votes over 64,000 tickets on EuroMillions. Two seeds of one day shared 39% to 64% of a trained row's EuroMillions ticket; now 80% to 100%. That is reproducibility, not a gain in hits.
- **PoissonMarkov · Memorise** never got the memorise settings for its Markov part.
- **Council rows** may write their digits as one run (`934`). On Pick3 and Joker+ a first answer in that form is now kept, where it was refused and asked again: 38 of 1,288 stored answers.
- **Parameters** takes a fraction for a setting stored as 1.0 again, and lists the settings no row reads apart.

### Markets

*Pages: [research](research.md#the-verdict), [markets](markets.md)*

- **Q2 could not read *above* on crypto.** Its bound stood at 1.009 and a score stops at 1. The bounds are now worked out on a logit scale, the shuffled control is reordered in two parts, and a bound out of reach reads *cannot be decided*. On the data of this date, 20 seeds: crypto *above band, not shuffled*, shares *within*, the two week games *too few draws*. A planted order was found in 4 of 4 histories on shares and 1 of 4 on crypto.
- **"Not to their order" was wrong.** Q2 cannot tell, and a direct test shows that the size of crypto's moves clusters (p 0.0003). That is known volatility clustering, no signal, and says nothing about up or down.
- **The market rows' intervals were too narrow.** A worthless row read *better* in 3.0% to 4.6% of cases instead of 2.5%. With Student's t on blocks it is 2.2% to 3.0%. On the report of 27 December four verdicts become *no difference* on crypto and one on cryptoweek, among them GARCH against the column frequencies on crypto (+0.024 [-0.002, +0.050]). Chronos and XGBoost were not recomputed.
- **The crypto trader's stop** was read overnight at a level the reader had not been told yet. The replay on the production record is unchanged.
- **A missing share session** is named in the log and in `--check`; Easter is no gap any more. The production store misses none.
- **Chronos** does not see a noisy rule from one label to another. No change that was tried helps; the limit is now on [models](models.md#how-a-forecast-is-made).

### What was left as it is

- Keno's random reference with six separate tickets: deliberate, under 0.1 of a month in ten.
- One qubit per base column: not built, on the [roadmap](roadmap.md).
- Chronos' run time in the market report: inherent to one series per label.
- RL Position's warm start as the cause of its zeros: refuted. The cause is the scale above.

### Series breaks and settings

**Series break.** The row test restarts the rows below on the day after the first file made by the new code. Hits before and after are not one series.

| Games | Rows |
|---|---|
| Every game | the two unified rows, Autoencoder, TCN, Transformer, GNN, SubsetEnsemble, the two quantum rows, ClassicalSVM |
| Set games, also | XGBoost, LightGBM, CatBoost, Hybrid, MetaLearner, MetaLearnerV2, RL Ticket, WeightedEnsemble |
| Pick3, also | RL Ticket |
| Joker+, also | Markov, MetaLearner, MetaLearnerV2 |
| Crypto and the crypto week game, also | Markov, WeightedEnsemble, RL Position, MetaLearner, MetaLearnerV2 |
| Crypto month game, also | the two LSTM rows |

- Each only where the game runs the row. The Memorise rows changed too; they have no row test.
- The Q2 records of the markets and the intervals of the market rows report break as well.
- The tuned vote counts its days anew from this build (`METHODS_SINCE`). It had five at most, and the plain vote is served everywhere.

**Reset.** 110 served values in 9 files, each listed with its reason by `src/ResetServedParams.py`. The learning rates of the RL rows on Pick3, Lotto, crypto and shares go back to the default because they were chosen under the old rule: a clean start, not a measured gain.

**Rehearsed** on copies of the production data for all thirteen games, with 8 to 12 s a training: every row was made. For part of the games also with the old settings, weights and artifacts in place, and on artifacts of a short retrain. On the production card with the real budgets Keno and Pick3 trained all their deep-learning rows, and Lotto, Joker+, EuroMillions and crypto the three new networks, with at most 2.2 GB in use. It shows that the code runs, not how well the rows predict. The full retrain and a whole morning in one run were not rehearsed.

### Deploying the build of 28 December

*Page: [operations](operations.md#order-of-a-deploy)*

1. After the evening shares run: `touch config/scheduler.disabled`, wait until `process.lock` is free.
2. Back up `bestParams_*.json`, `db.sqlite3`, `data/models` and `data/database/rowChance.json`.
3. Bring the code in; `npm run build:web`.
4. `python3 -m src.ResetServedParams`: 110 values in 9 files expected, fewer when a tuner wrote in the meantime. Then `--write`, then the dry run again: 0 values. Commit the files. This comes before the first run, because the three networks start from fresh weights in it.
5. Push, remove `config/scheduler.disabled`, restart the server.
6. Start *Weekly retrain: meta-learner* with *Run now*. Every score table is collected again: 5.5 to 6 hours by estimate, Keno about 4 of them. Start it early in the evening: the retrain holds `process.lock`, so the crypto run of 00:05 UTC and the lottery runs of 06:00 wait for it instead of starting on time. A game whose retrain failed or was stopped keeps serving its old artifacts, and the break of its quantum, VQC and SVM rows is then set by hand (`RowChance.set_series_break`).
7. The next morning: every game has all its rows, the three networks show the method 2026-12-28, and `rowChance.json` names *build of 28 Dec 2026*. By measured parts Keno takes about 54 minutes instead of 52 (52 again from the second day on) and Joker+ about 38 instead of 33 (35 from the second day on). The daily backtest record makes its months anew and uses up to its 2 hours on the first mornings; until a row is done its months are those of the earlier ticket.
8. When convenient, on the server: the [planted controls](operations.md#the-planted-control-by-hand) with `--record`, so that the pages show what each row can see.

No study needs archiving, and no old policy or weights file needs deleting.

**Open after this build:** see [roadmap](roadmap.md#what-the-planted-controls-do-not-cover-yet).

## 27 December 2026

The TCN Base build of 26 December went live on this date at 11:52, the Signals card at 13:02, *Home says what runs* at 19:53.

### Home says what runs on every machine

*Page: [operations](operations.md#what-is-running)*

**Found.** Home showed only the job that holds `process.lock` on this server. It did not show the Sunday controls and the weekly backtest record on the DL360, backtests and hyperopts on the workers, or programs started by hand. A restart of the machines cut off Q2 while Home showed nothing. Ten of its eleven games were already done; only Stocks week kept the record of 20 December.

**Built.** One line for the administrator that names every run with its machine, and says *safe to shut down or restart* only when every source has answered and nothing runs or waits.

### One place that says whether a signal was found

*Pages: [research](research.md#signals), [operations](operations.md#notifications)*

**Found.** A deep-learning row that learned something was shown by the absence of a tag. The Q0 tile leaves the seven lottery games out of its count, because they rank on profit. Nothing told the administrator about a find.

**Built.** A *Signals* card at the top of Admin > Controls, with what was found per game, what could not be checked, and how weak a pattern the checks can see. A row that learns now carries the chip *sees a pattern, to be confirmed*. A new signal raises one notification per game.

**Decided.** Only a row whose hits held on new draws reads *confirmed*; everything else reads *to be confirmed*. The autoencoder's ring raises no notification: it comes by chance on one draw in a hundred of every lottery game, and more often on a market. A row confirmed before its method changed has to show it again.

**First reading** (the ranking of 27 December, production's records): nothing found on any of the eleven games. On Pick3 five rows see a digit that follows the previous one 28% of the time instead of 10%, not 19%; on the other games what the rows can see is not known yet. The count test over all draws notices one number that is picked 1.14 times as readily as the others on Keno, and 1.88 times on Vikinglotto. On Crypto, Q2 tells the real days from fair ones, but not clearly more than the same days in another order.

## 26 December 2026

Not live on this date. No changed page has been seen in a browser.

### TCN Base read digits as quantities too, and the average of its window

*Pages: [models](models.md), [tuning](tuning.md), [roadmap](roadmap.md)*

**Found.** The row had the two weaknesses of the Transformer of 25 December: a drawn digit was a quantity, and the answer came from the average state of the window.

**Tried apart**, at the served settings (the defaults, window 4), three seeds each, as the share of what there is to gain:

| | 55% pattern | 28% pattern |
|---|---|---|
| Row as it was | 49% | 4%, seen in 1 of 3 |
| A learned vector per value | 64% | none, 0 of 3 |
| The state of the newest draw | 41% | 4%, 1 of 3 |
| Both | 80% | 13%, 2 of 3 |

On Keno-shaped draws both changes together missed the strong rule in 3 of 3. With a score per number that all places share, 3 of 3 saw it.

**Built.** The same as in the `Transformer Model`, on every game; the two rows share the code that reads a draw (`src/DrawEmbedding.py`). On three new seeds: the 28% pattern is seen in 3 of 3 (0 of 3 before), the Keno rule in 3 of 3 (0 of 3 before), and of the 55% pattern the row gets 74% on Pick3 draws (46% before) and 55% on Joker+ draws (20% before). The 19% pattern is still missed in 3 of 3. No false alarm on 12 fair histories, three of them at a window of 12.

**At a window of 12 draws** the old form saw nothing of the 55% pattern. The new form gets 79% of it, and sees the rule from five draws back in 3 of 3 (29%). The default stays at 4, where the 28% pattern is seen better.

**The default dropout goes from 0.1 to 0.3.** 0.1 was chosen on the old form, and the figures above are at 0.1. On the new form, each pattern at both values:

| | Dropout 0.1 | Dropout 0.3 |
|---|---|---|
| Pick3 draws, 28% pattern, nine seeds | 7 of 9 (16%) | 9 of 9 (28%) |
| of which the three seeds not used in the choice | 2 of 3 (10%) | 3 of 3 (24%) |
| Pick3 draws, 55% pattern | 3 of 3 (74%) | 3 of 3 (80%) |
| the same from the next position | 3 of 3 (74%) | 3 of 3 (78%) |
| Pick3 draws, 19% pattern | 0 of 3 | 0 of 3 |
| Joker+ draws, 55% pattern | 3 of 3 (55%) | 3 of 3 (59%) |
| Keno draws, strong rule | 3 of 3 | 3 of 3 |
| Keno draws, weaker rule | 0 of 3 | 0 of 3 |
| Fair draws, false alarms | 0 of 9 | 0 of 12 |

The dropout does not shape the network, so this change alone asks for no fresh weights.

**On the real draws** the new form reads *no better than the frequencies* on all seven games tried (Pick3, Joker+, Keno, Lotto, EuroMillions, crypto, shares; two seeds each), at both values, as the old form did. For Pick3 this now covers a rule of the 28% kind; weaker rules and other kinds stay open. On Lotto and EuroMillions the check has too few windows to say much. At 0.1 the new form fitted more noise than the old one on most games; at 0.3 less of that is left.

**Series break.** The row trains from fresh weights once on every game. The row test restarts it and the rows that take its ticket in, the same ones as for the Transformer.

**The set games.** After a tuner run the planted control is no longer trained for the GNN, the Transformer and TCN Base on Lotto, EuroMillions, EuroDreams, Vikinglotto and Keno. They are other networks there, and the pages did not show the verdict. *Apply* now says the same.

## 25 December 2026

The GNN, the words beside the label and the memorise rows went live on this date at 18:11, the Transformer at 23:55. No changed page has been seen in a browser.

### The Transformer read digits as quantities, and the average of the window

*Pages: [models](models.md), [roadmap](roadmap.md)*

**Found.** The row took a drawn digit as a quantity, so 9 and 0 were the two furthest apart, and it answered from the average state of all 30 draws, in which the newest is one of 30. On made-up Pick3 draws it missed a digit that follows the previous one on 28% of the draws instead of 10%. On Keno-shaped draws it missed a strong rule in 6 of 6.

**Tried apart**, at Pick3's served settings, three seeds each:

| | 28% pattern seen | Share of the gain, rule from five draws back |
|---|---|---|
| Row as it was | 0 of 3 | 44% |
| A learned vector per value | 0 of 3 | 77% |
| The state of the newest draw | 2 of 3 | 38% |
| Both | 3 of 3 | 80% |

**Built.** Both, on every game. On the set games all main numbers share one table of vectors and the output scores the numbers themselves. On three new seeds the 28% pattern is seen in 3 of 3 at the served and at the default settings, the 19% pattern in 1 of 3 and 2 of 3, the Keno rule in 3 of 3, and fair draws gave no false alarm in 12.

**On the real draws** the new form reads *no better than the frequencies* on all seven games tried (Pick3, Joker+, Keno, Lotto, EuroMillions, crypto, shares; two seeds each, default settings). For the patterns above this says more than it did before: on Pick3 a rule of the 28% kind would have shown. It says nothing about weaker rules or other kinds. On Lotto and EuroMillions the check has too few windows to say much.

**Rejected.** Keeping the average beside the newest state: no gain, not even on a digit favoured for 60 draws in a row. Larger starting vectors: weaker at 28%. The raw value beside the vectors, meant for the ordered values of the markets: no gain on crypto and shares.

**Series break.** The row trains from fresh weights once on every game. The row test restarts it, and the rows that take its ticket in: both vote rows and the RL ticket on the set games, SubsetEnsemble and the RL ticket on Pick3, SubsetEnsemble on Joker+ and the market games. Its tuned values on Pick3 and Lotto were chosen on the earlier form.

**The planted control of a whole game** starts with the quick rows. LSTM Base ran first and used up a budget of two hours on its own. A run without a time cap may now take four hours instead of 40 minutes before it is stopped as hung.

### The GNN could hardly tell which number was drawn

*Pages: [models](models.md)*

**Found.** A drawn number reached the row only after the graph layer had averaged it with its neighbours. Its own weight there was 1 against hundreds to thousands for them, and in a lottery nearly every pair of numbers is connected. Of what distinguishes one number from another, one layer left 11% on Pick3, 5% on Lotto and 2% on Keno; two layers left under 3% on the lottery games. On the set games the average over a draw removed most of the rest. On Keno-shaped draws with a strong planted rule the row gave one and the same ticket on every window, in 3 of 3 seeds. Its *counts-only* readings on the set games up to this date are those of a blind instrument and say nothing about the draws.

**Built.**

- Each number keeps its own vector beside the mix of its neighbours.
- The graph holds how far two numbers come together more or less often than their own frequencies give, instead of raw counts.
- On the set games a draw is read as its difference from the average number, and the output also scores the numbers themselves.
- Four fixed inputs per number are gone: they were the same on every window.

**Measured**, on made-up draws, three seeds each, before and after:

| Pattern | Before | After |
|---|---|---|
| Pick3 shape, a digit is the previous one plus 1 on 55% of the draws | 64% of the possible gain | 87% |
| the same on 28% | 17% | 51% |
| the same on 19% | seen in 0 of 3 | seen in 1 of 3 |
| Keno shape, every number comes back one higher with probability 0.5 | 0 of 3, one ticket | 3 of 3 |
| Keno shape, the same with probability 0.3 | not tried | 0 of 3 |
| Fair draws, four shapes | | no false alarm in 20 |

A separate review with its own seeds found the same, and one limit: when every Keno number gets an arbitrary successor instead of the next one, the row sees it in 4 of 6. The graph itself helped only where favoured groups of numbers last over several draws. A pattern from five draws back is seen, but hardly used.

**Series break.** The row trains from fresh weights once on every game. The row test restarts it, and the rows that take its ticket in: both vote rows and the RL ticket on the set games, SubsetEnsemble and the RL ticket on Pick3, SubsetEnsemble on the market games. Earlier planted controls of the row count as outdated.

### What a deep-learning row could have seen, beside its label

*Pages: [models](models.md)*

**Found.** Pick3's served rows were tried on planted patterns. With a digit that follows the previous one 55% of the time instead of 10%, all three rows tried saw it. At 28% the GNN saw it, UnifiedLstmTcn and the Autoencoder did not. At 19% the GNN did not. A constant ticket also came out with strong rules from 5 or 12 draws back present. A direct chi-square test on all 7,960 draws reaches further than any of these rows (about 11.5% instead of 10%) and finds no link between consecutive draws after correction.

**Decided.** Neither *no better than the frequencies* nor a constant ticket is read as evidence of randomness. The page says what the row could have seen.

**Built.** The Models drawer names, under each deep-learning row, the weakest pattern it was shown to see and the strongest it missed, or says that this is not checked at the served settings. The learning check stores whether the probabilities move with the input, and the smallest pattern its windows could show at all. One command checks every row of a game and skips those already checked. For the GNN on the set games the page says *not known*: it is another network there than on the control's draws.

### Boosting memorise rows: side by side, and one that did not memorise

*Pages: [models](models.md)*

**Found.**

- `XGBoost Model · Memorise` took 37 minutes of Keno's 92: 420,000 trees, 20 positions one after the other on one thread. The time grows with the tuned look-back (17 draws; about 45 minutes at the maximum of 20).
- `LightGBM Model · Memorise` did not memorise on Lotto, EuroMillions and Keno. Without L2 its fit diverged, and it gave back 2 to 16% of its own training draws. The other games and rows did memorise. Its results on these three games up to this date say nothing about whether memorising helps.

**Built.**

- The XGBoost and LightGBM memorise rows fit their positions side by side, in the daily run only. The models are the same to the byte. A full run of the Keno XGBoost row on this date took 5.2 minutes and gave the ticket production had made that morning, in the same order.
- L2 1 for `LightGBM Model · Memorise` on the three games; it now gives back 100%. Its tickets there change from this build on. No page marks this: memorise rows are not in the row test, and rows from before the build lack the field below.
- Every boosting memorise row stores whether it memorised.

**Rejected.** Fewer rounds: at 100 instead of 300, 4 of the 20 Keno numbers change.

### A neural network of Transformers, and a test fixed in advance

*Pages: [research](research.md), [roadmap](roadmap.md)*

- A preprint of 24 December on a grid of communicating Transformer cells was read and compared with the `Transformer Model` row: a different design. It is roadmap item 19, behind the better `Transformer Model` above.
- Pick3's table of each digit against the one before it is more even than fair draws give (p 0.0015, found by looking). The test on draws from 1 January 2027 is fixed on the roadmap.

## 23 December 2026

### Rows without a backtest say why

*Pages: [tuning](tuning.md), [scoring](scoring.md)*

**Found.** Home and the Lottery page said *Backtest: not done yet* for every row without a record. The record covers the statistical and the boosting rows only, so for a deep-learning, meta-learner, quantum, vote, RL, Council or variant row it was never going to be done.

**Built.** Such a row reads *not backtested for this type of model*, and a combination with one of them *not backtested for every model in it*, with the uncovered members in the tooltip. *Not done yet* stays for a covered row whose backtest is still to come.

### A second code audit: 39 findings, all addressed in one build

*Pages: [models](models.md), [tuning](tuning.md), [research](research.md), [markets](markets.md), [scoring](scoring.md)*

**Found.** The audit of 22 December reported 40 findings. A second, sceptical pass reproduced each one: 39 were confirmed in whole or in part, 3 of them high. The one refuted (feature-control names appear at the chance rate) is already stated on the page. Most of the 39 are one of two kinds:

- a figure that looks like skill and comes from choosing, unequal exposure or a wrong chance level;
- an instrument or row that could not have shown a signal, so its "random" said nothing.

**Built.** The sections below give each finding and what the code does now. One is addressed in part: the market row test keeps its shuffle, with a second figure recorded beside it. The same build adds new default searches for the tuners. It was reviewed on this date. The full test chain passes: 107 steps, 0 failed.

**Live on this date at 15:22**, together with the three first entries of 22 December (the Markov set-game tickets, the EuroDreams range, *History*): see [Deploy of this build](#deploy-of-this-build). No changed page has been seen in a browser.

### The tuning gate counts the choosing

*Pages: [tuning](tuning.md)*

**Found.**

- *The margin.* One standard error of the challenger's own score took no account of the challenger being the best of 7 to 15 trials. On the same fair draws the best of 7 / 10 / 15 worthless trials replaced the served values in 39% / 47% / 56% of runs. Production's lottery boosting rows were replaced in 39.2% of 324 decisions, which is the noise rate, and the replaced values lost 1.28 standard errors at the next record.
- *The incumbent.* It is scored again on a window that is 92-98% the one it was picked on, so it keeps its luck. Statistical incumbents stood 1.46 standard errors above their defaults on average, and above them in 98% of 325 records, on rows whose live record is at chance. The vote rows were weighted with the same in-sample score.
- *TuningControls.* It gave a verdict from a single control history, and used mean + 2 sd at three, where a further fair gain exceeds the band with probability 0.113.

**Built.**

- The margin against each reference is (the expected maximum of N standard normals + the tuner's own number) × the standard error of the paired day-by-day difference. N is the number of scored trials. The first term is 1.03 for 4 trials, 1.42 for 8, 1.74 for 15. The tuners' own numbers are unchanged (1; quantum 2.5).
- On a short window the margin is widened to the Student-t value. Without a shared day series it falls back to the unpaired error, then to the challenger's own; the record names the basis.
- Every gate record says its scores are in-sample. `servedScoreOos` is the served set's score on draws dated after its install. It is null until 20 such draws are scored, and after every replacement, revert or hand change. It describes a set that survived, so it is not free of survivorship.
- `TuningControls.py`: no band and no verdict under 2 histories, the band factor of Q2 (`band_factor`), 10 histories by default, and each row's own fixed design, trials and draws. It stays a script run by hand.

**Measured.** Worthless trials now replace in 1.1% / 0.7% / 0.2% of runs for 4 / 8 / 15 trials on 83 draws, against 29% / 43% / 55% with the old rule. The price is power: a real improvement of 2 paired standard errors passes in 24% / 14% / 7% of runs, one of 4 in 83% / 75% / 60%.

### Fixed search designs, every four weeks

*Pages: [tuning](tuning.md), [operations](operations.md)*

**Found.** A review of 61,788 past trials: within a run, the spread of the scores was smaller than one trial's standard error for nearly every row, so the search could not tell two settings apart. The statistical gate replaced 20 of 584 row-weeks, at a rate that followed the trial count as the maximum of noise does.

**Decided.** Fewer searched settings, fewer trials, more scored draws where a backtest is cheap, and the same points in every run, so that a weak difference can add up over runs.

| Tuner | Trials per study | Window in draws (lockbox days in it are not scored) | Still searched |
|---|---|---|---|
| Statistical | Markov, MarkovMonteCarlo 8; the Bayesian pair 6; PoissonMarkov 2; GARCH 4; Regime HMM 10; keno sub-selections 8; the other rows 1 (scored, not searched) | 360 on the daily games, 300 Lotto and EuroMillions, 150 EuroDreams and Vikinglotto, 200 sharesweek, 100 cryptoweek, 90 for the keno step | temperatures, alpha, smoothing, recency mode, chain order where the history carries it; windows and regimes on the markets |
| Boosting | 8 | 90 | trees, learning rate, depth, look-back; on Keno also the sub-selection mode and temperature |
| RL Ticket | 4, each the mean of 3 seeds | 40; 80 on Keno and Pick3 | learning rate |
| RL Position | 3, one seed | 40 | learning rate |
| Quantum rows | 4, each the mean of 3 seeds | table of 300 | encoding scale; gamma for ClassicalSVM |
| Ensemble | 2 × (rows + 1) votes, 20 recorded | 120 | which one row to leave out |
| Deep learning (by hand) | 12 | 3 rebuilt draws for skill, 5 for variety | learning rate, L2, dropout, window, batch, patiences, one size |

**Built.**

- Design points are queued, never sampled. A setting no longer searched is a one-value range, listed in each tuner's `FIXED_PARAMS`; a served value outside the new ranges is still scored as it is.
- Every study starts fresh in each run, its earlier trials archived. GARCH, Regime HMM and the deep-learning studies continue, after one fresh start because the old trials do not fit the new search. `--continue-history` keeps the trials on the statistical, boosting, RL and quantum tuners.
- The six tuning steps of the Saturday chain run in ISO weeks divisible by four. The Sunday controls stay weekly, and so does the retrain, because the feature control needs a table at most 7 draws old. *Run now* starts a tuner in any week. This week, Tuning gates and Jobs name the next tuning Saturday.
- The Hyperopts form shows each tuner's own trials, draws and *History*, and lists fixed settings as *fixed at X*. A number left alone is not passed on. RL no longer offers Joker+, which that tuner does not know.
- **One table of served defaults** (`src/ModelFactory.STATISTICAL_DEFAULTS`). Predictor, the trainer and the backtests each had their own fallback for a setting missing from `bestParams_<game>.json`. Next to the new fixed values, such a setting would have been served at another value than the gate scores (minimum occurrences 9 / 9 / 14 / 19 / 19 against 1 / 1 / 0 / 0 / 1). All now read one table, and a self-check holds it to the values the gate scores.
- **`src/ResetServedParams.py`** sets the served values of settings no longer searched to the fixed value, once: a dry run by default, refused while a job runs. The deep-learning rows are left out unless named with `--tuner HyperoptDeepLearning`: their sizes were chosen together with a learning rate and window that stay served.
- `META_TABLE_FORMAT` 5: the foundation and Poisson columns changed after format 4, so every cached score table is collected again.

### PoissonMonteCarlo, PoissonMarkov and the boosting rows

*Pages: [models](models.md), [tuning](tuning.md)*

- **PoissonMonteCarlo served simulation noise.** Two runs on the same data with other seeds shared 1.21 of 6 Lotto numbers (two random tickets: 0.8), its two tuned settings only dialled that noise, and ties went to the highest number. The ticket is now the closed form: per position the highest rate, ties by the window's pooled count, then by an order seeded by the window. Sampling is left to the `· Sampled` row. All callers read one window setting, fixed at 100 draws; until then Predictor always used 100 and the backtester the stored value (300, on Pick3 10) or 500.
- **PoissonMarkov served one part, not a blend.** Its ticket was that of whichever part weighed more (proposed under 22 December). It is now the top of the normalised blend its scores already used, with weights 0.25 and 0.75 searched.
- **XGBoostMultiLabel could not split on short histories.** The served `min_child_weight` left 25 of 48 classifiers constant on Vikinglotto and 5 of 40 on EuroDreams. It is now capped at half the Hessian sum a split on one indicator can reach, per number. On a planted "last draw + 1" history the row finds 3.81 hits a draw with the cap against 0.84 without, at `MinChildWeight` 10.
- **The boosting search held settings a row does not read** (4 of 12 for Lotto's XGBoostMultiLabel, 5 for Pick3's CatBoost) and wrote them back as tuned. The space is now built per row and game (`BoostingBase.unread_suffixes`), and a run that writes the file drops the unread keys.

### The vote rows vote on scores, without the baseline

*Pages: [models](models.md), [tuning](tuning.md)*

**Found.**

- *The vote was the order statistics.* On the set games every row that picks per position carries the same modes, and the `OrderStatistics Baseline`, the yardstick itself, voted too. On 60 Keno days the WeightedEnsemble ticket held 1 and 70 every day (fair: 17), its 5-number selection held one of them every day (fair: 8.3), and it shared 13.3 of 20 numbers with the baseline (unrelated tickets: 5.7).
- *The ensemble tuner passed noise.* It kept the best of 256 to 512 combinations against one standard error. On the real days with results dealt to other days, the best cleared that margin in 35 and 40 of 40 runs on Lotto, 35 and 32 of 40 on EuroDreams, 26 of 40 on Vikinglotto.

**Built.**

- On the set games each row votes with its own scores over the whole range, turned into ranks; a row without scores votes with its ticket. Keno sub-selections come from the same vote. The baseline no longer votes. Weights are equal until a gate record carries an out-of-sample score of the game's own objective. Pick3, Joker+ and the markets keep their vote per position and `modelScores`.
- The tuner searches the plain vote and the plain vote minus one row. A selection is written only when its gain exceeds the 95th percentile of the same search on 200 fair copies of the window, and it also clears the gate's margin. Keno is scored on capped profit, Pick3 and Joker+ on digits in place.
- Vote rows carry a `methods` stamp. Until 80% of a window's days carry it nothing is searched, and the plain vote of all candidate rows is served.
- One rule for a missing row, the same when serving and when tuning: a selection of five rows or more votes with the rows that ran, if at least half did; a smaller one needs them all.

**Measured.** On fair results the new gate replaced the plain vote in 21 of 400 runs on EuroDreams, 2 of 100 on Lotto, 2 of 60 on EuroMillions, 1 of 60 on Vikinglotto, 0 of 40 on Pick3, 0 of 24 on Keno and 0 of 24 on crypto (the last with 40 copies). On 400 fair Keno histories the old vote's 5-number selection held 1 or 70 in 370; the new one stays within the 99% range around the fair 13.9%. On production's stored scores the 20-number ticket still holds 1 on 36 of 43 days, because those scores come from the old rows.

### Deep-learning tickets by inclusion, and weights that know their last draw

*Pages: [models](models.md)*

**Found.**

- *The ticket.* On the set games it was the most likely value per sorted position. A number whose probability is spread over positions was never played, and the edges always were. A perfect row on Lotto with balls 20-25 at weight 1.5 kept 23% of its edge (0.868 hits against 1.098; fair 0.800). Stored Lotto tickets held 44 or 45 in 95% of cases (random 25%).
- *Two equal stars.* A EuroMillions ticket could hold one star twice (1 of 487 stored rows).
- *A rebuilt day started from the live weights.* At validation share 0 those had been fitted on the very draw the rebuilt day predicts.
- *Validation share 0.* No rule ends a day's training but the time budget, and training accumulates from day to day. Neither was shown.
- *LSTM settings without effect.* `optimizer_type`, `l2Regularization` and `bidirectional_lstm_units` were searched and never read.

**Built.**

- On the set games the ticket is the top n numbers by inclusion probability, summed over the positions, most probable first; the two stars follow the same rule. This does the last step of roadmap item 10 early. Pick3, Joker+ and the markets keep the most likely value per position.
- `src/WeightsStamp.py` stores with the weights the newest draw they were fitted on. A run at or before that draw trains fresh weights in a temporary folder and leaves the live ones untouched, byte for byte.
- Each row's record carries its epochs since the last fresh start, shown in the Models drawer. A deep-learning backtest states that it starts from fresh weights. The training schedule itself is unchanged.
- The unread LSTM settings (six with the layer counts) are listed as *Stored but not read*, leave the search and leave the weights fingerprint. The stored fingerprint is rewritten, so the LSTM rows do not retrain.

**Known.** The ticket adds no tilt on fair histories (400 Lotto and 400 Keno), but it passes on a miscalibrated softmax: distributions 5% too flat cut the Keno edge numbers from 0.58 to 0.03 per ticket, 5% too sharp raised them to 1.56. Stored scores show a mild form, mostly within 10%.

### A planted control for the deep-learning rows, and new defaults

*Pages: [models](models.md), [research](research.md)*

**Found.** Pick3's UnifiedLstmTcn at its served settings (window 60) and at the tuner's earlier ones read a strong planted dependency (each digit the previous one plus 1 with probability 0.5) exactly as it reads the real draws: *counts-only*, one ticket on every window. So did TCN Base, UnifiedLstmTcn and UnifiedLstmGruTcn at the code defaults. More training did not help. Earlier *counts-only* readings of these rows, the 6-0-4 of Pick3 included, are readings of a blind instrument and say nothing about the draws.

**Built.**

- `src/PlantedControl.py` trains a row through its own run on seeded histories with a known dependency (strength 0.5, 0.2, 0.1) and on a fair one: 3 seeds, 2 days, 60 epochs. A strength passes when 2 of 3 seeds read *learns*. A row that fails the strongest reads *blind at these settings* instead of *no better than the frequencies*.
- It runs after every deep-learning tuning run (`--planted-control`, default `ladder`) and by hand for the served settings (`--record`, `config/plantedControls.json`). A shortened schedule is refused. A blind verdict blocks nothing. The label shows only while the control matches the served settings.
- New code defaults, chosen because they pass:

| Row | Window | Learning rate | L2 | Dropout | Other |
|---|---|---|---|---|---|
| UnifiedLstmTcn, UnifiedLstmGruTcn | 12 | 0.0003 | 0.0001 | 0.3 | units 32, batch 32, 2 heads |
| GNN | 12 | 0.0003 | 0.0001 | 0.3 | one graph layer (blind with two) |
| TCN Base | 4 | 0.001 | 0.00001 | 0.1 | blind at window 12 |
| Autoencoder | 4 | 0.001 | 0.00001 | 0.1 | |
| Transformer, LSTM rows | unchanged | | | | |

**Measured.**

- At these defaults all six prefixed rows pass 3 of 3 seeds on the Pick3 and the Joker+ shape. UnifiedLstmGruTcn on Joker+ is thin, at 2% of the achievable gain. On the Pick3 shape the weakest dependency seen is 0.2 for the GNN and 0.5 for the others; on Joker+ only 0.5 was tried.
- Pick3's UnifiedLstmTcn at its served settings with window 10 passes on 5 of 5 seeds at 0.5 and on 0 of 3 at 0.2. Production's served Pick3 GNN and Autoencoder are blind; its LSTM Base and Transformer pass.
- False passes: 0 of 30 fair histories (Autoencoder).
- On a Lotto-shaped history no row passes at any setting tried. The learning check's margin there (0.09-0.16 nats) is wider than any gain (0.07). The set games are therefore checked on the Pick3 shape, and a pass there says nothing about the row's power on that game.

**Not checked.** The control on the GPU or under a real 240 s limit; Pick3's served UnifiedLstmGruTcn and LSTM Smoothed; other games' served settings.

### Foundation rows are read per label

*Pages: [models](models.md)*

**Found.**

- *The read-out decided the pick.* A digit or return bin was forecast as a continuous value and read off its quantiles, which puts the most mass next to the ends of the range. On fair digits Chronos chose 0, 1, 8 or 9 in 146 of 150 forecasts, and in 159 of 159 production picks on Pick3. A digit 7 planted at 30% was found in 3 of 24 forecasts. The file header's reading ("peaks on the digit over-represented lately") was wrong and is withdrawn.
- *Keno.* The scores per number leaned on 1 and 70: 0.35 and 0.33 with Chronos, 0.39 and 0.41 with TimesFM, against 0.286.
- *The cache.* Forecasts were kept without the game's name, so a second game with the same columns could be answered with the first one's scores. This had not happened in production.

**Built.** Each label is its own 0/1 series, and the row plays the label with the largest forecast mean. This covers Pick3, Joker+, the market games and a lone special number. Set-game tickets keep the old read, which suits ordered positions; their scores per number use the new one. The cache is keyed on game and context.

**Measured.** With the pinned models, a digit planted at 30% is found in 21 of 21 slots for every digit. When the digits are relabelled, the pick follows in 60 of 60 slots (before: 6). A day costs about 2 to 6 times the old read: Chronos 0.2 to 2.3 s, TimesFM 1.8 to 5.7 s, warm on this server's CPU.

### The market plan follows an edge, not the row that trades least

*Pages: [markets](markets.md)*

**Found.**

- *The pick.* The plan followed the row with the highest total. Every position pays costs, so that was the row with the fewest positions: rank correlation between positions and total −0.98 on shares, −0.94 on sharesweek, −0.75 on crypto. The paper trader takes its calls from these rows.
- *The comparison.* "The plan is X better than buying everything" set a few positions against all of them. Shares read 2,069 euro better; at equal exposure the plan was 90 euro worse, with a standard error of 48.
- *Above chance.* Rates were marked against 10% / 28% / 50%, while the real bins are not uniform. On crypto 28 of 30 rows were marked, though none beat the best constant bin.

**Built.**

- From the card of 28 December 2026 a row is ranked per position: its money minus the market's on the same instruments and days, over the last 60 settled days (at least 10 days and 10 positions; 5 for the week and month games). A row is followed only when the mean is more than three standard errors above zero. Otherwise the plan waits: no row, nothing bought.
- The plan is compared at equal exposure, with its standard error; *ahead* or *behind* only outside one. Buying everything stays as a labelled fact with its number of positions.
- A rate is marked only when it beats the most frequent bin of the days before by a one-sided binomial margin, over at least 10 days. Crypto then marks 1 / 0 / 2 rows (exact, within one, direction) instead of 28 / 29 / 18.

**Decided.** Three standard errors, not one. Among 29 rows without skill over 60 days, the best clears one standard error in 297 of 300 placebo windows, two in 156, three in 14.

**Consequence.** The plan mostly waits. On production's record of this date five of the six games would wait; only shares day follows a row (CatBoost, bound +0.09). The trader needs a day, week and month call, so its own record will hardly grow, and it can show no skill while it opens nothing. The rows' own books, rates and log-scores stay readable.

### The paper trader, the guarded week and dividends

*Pages: [markets](markets.md)*

- **Against chance was not calibrated.** The trader was compared with its own positions at random places, although their lengths depend on the outcome (a stop ends a losing one). Traders without skill, all on the same calls, read at or under 0.025 in 16-27% of cases (expected: 2.5%). The reference is now the trader's own calls shifted over its game days and traded again by the same rules, every shift run: 1.7-5.3% on the same test. The share is shown from 60 game days and 20 positions; until then the card says it is too short to read.
- **A day without its own call opened a position** when earlier up calls had persisted. It opens nothing now. A missing call closes nothing.
- **The guarded week held the day its call named flat or down** and sold at that day's close, so a correct call could not help. From the week of 28 December 2026 a share is sold at that day's open and a coin at 09:00 Brussels time; a coin's purchase is booked at that hour too. In the self-check, an always-right call no longer holds a losing day. Each week also keeps its money under the old rule.
- **Dividends were missing.** Share bars are price-only, so an ex-dividend drop counted as a loss and could trip the stop: on KBC's ex-date of 18 May 2026 the old stop sold 34 of 51 held entries. Dividends are now stored with each shares update, from Yahoo. For ex-dates from 28 December 2026 a long is credited 70% (30% tax, a simplification), a paper short pays the gross amount, and the stop is read without the drop. Bins and percentage moves stay price-only.
- **The user card says when the plan waits.** A *Waiting* line names it, and an open position says what still ends it.
- `/api/markets/<market>` sends only what the page reads: 6.7 KB instead of 37.6 KB for crypto, 7.2 KB instead of 21.9 KB for shares.

### Regime count, and rows that are no probability forecast

*Pages: [markets](markets.md)*

- **The Regime HMM chose its number of regimes on every forecast.** The setting for the cadence had no effect, because the cache key changed every day. On crypto the count read 5,5,5,5,5,5,4,5,5,4,4,5 over 12 days. It is now chosen every 20 rows of the history, counted from its first row, and is the same in a live run and a backtest: 5 on all 12 days, 39.2 s instead of 64.3 s in one process. A parallel backtest gains little time.
- **Rows with zeros were read as worse than uniform.** Markov names four bins per slot, and every miss was scored at the 1e-4 floor (−5.99 to −7.18 against −2.303 for uniform), whatever it knew. A row that puts zero on any bin is marked *not a probability forecast*. It has no log-score verdict and is read on its exact hit rate against the frequency ticket's, with a 95% interval. In a 30-day check this marked Markov on crypto and shares, and MarkovMonteCarlo on crypto only.

### Home and the lottery figures

*Pages: [scoring](scoring.md)*

- **Home's market cards showed the record the market pages dropped on 18 November.** Home gave shares as 2,069 euro ahead while the Stocks page's trader stood at −237 euro. Home now reads the trader's record, the same figures as the page.
- **Best model favoured the shortest record.** It was the highest total over records of 15 to 101 draws in games that lose money (rank correlation between draws and total −0.62 to −0.88). Rows are now compared on their newest 10 live draws, the ranking minimum; the whole record stays beside it. The name changes in six of seven games. Ten draws are few, so the name moves often.
- **Top 5 counted other rows than the pages showed**, on 59 of 119 Pick3 draws. It now counts the five shown. A draw without tickets is left out and counted in the note.
- **A repeated number counted twice in the hits** of 82 stored tickets, while the profit counted it once. It counts once.
- **"No edge over a fair draw" was said from p > 0.05**, with about 15% power on 34 Lotto draws at a 10% edge. The text is now *not distinguishable from a fair draw on N draws*, without greying. The drawer gives the smallest edge the control finds four times in five.

### The row test can be asked again

*Pages: [research](research.md), [scoring](scoring.md)*

**Found.**

- *Pick3 hits.* The report and the row test counted digits shared, not digits in place: 0.86 against 0.36 for UnifiedLstmTcn. A gain of 0.03 per position was found in 23% of cases instead of 45%.
- *A verdict was final.* One reading on 10 to 52 draws closed a row for good. On 52 Lotto draws a real +0.16 hits is confirmed 18.5% of the time. Production held 15 rows *not confirmed*, three of them on 10 draws.
- *Market rows.* The shuffle pairs a ticket with days it was fitted on, so the test is conservative, not "slightly anti-conservative" as documented. The mean p was 0.70 on crypto and 0.64 on shares.

**Built.**

- Pick3 is scored on digits in place in the report, the row test and the Q0 band; the shared count stays as its own column.
- After *not confirmed* a row can be flagged again on later draws only, and is judged at 0.01, then 0.005, then 0.0025. A verdict aims at 50% power at +20% hits, within 52 to 156 draws and at most a year of the game's draws. Most games stay under 50% at that limit (Lotto 37% on 104 draws), so the power stands beside the verdict. Verdicts on fewer than 30 draws are reopened.
- A follow-up no longer runs across a change of the row's method. The date is read from the day files, or from the served values for a boosting row, and can be set by hand.
- Market rows carry a second, forward figure (the ticket's hits on its own day minus its hits on the next six) beside the shuffled p, which stays the test for now.

**Limit.** The total level of 0.0175 holds for a row whose method stands. In a simulated worst case, values replaced after every poor month, 1.8% of worthless Keno rows were confirmed on their first attempt instead of 1.0%.

### The randomness instruments

*Pages: [research](research.md), [models](models.md), [scoring](scoring.md)*

- **The watch could not ring on the set games** (two findings). Entropy under 0.95 and KL above 0.1 were the same for every game; a fair Lotto window lies 13 standard deviations from the line, a Keno window 63. A lottery game now has three tests with their own chance level, each ringing on 1% of fair looks: the newest 60 draws against a fair draw, the whole history against it, and the newest 60 against the draws before. The page states the smallest bias each sees (Lotto: one number 3.14 times as likely over 60 draws, 1.36 times over 1,589). Entropy and KL stay as figures. *Normal* is gone.
- **The autoencoder alert was held for 30 draws** and rang on up to 6.8% of fair days. The newest draw alone is now ranked among the scored ones and rings at either end (1% on 200 draws). In a replay the market games ring about 2.5 times as often as stated, because their days are not independent.
- **The phase-shift z said "near 1 is flat"; flat is about 2** on 30 lags. The page gives the share of flat profiles below the value.
- **Q2 had little power.** Its features could not see order inside a window, the split shared draws between training and test, and a history where 35% of the draws kept two numbers of the draw before read *within*. The features now include repeats from the last three draws, the split is purged, and the score is 0.5 + |AUC − 0.5|. That history now reads *above* (0.893 over bounds of 0.678 and 0.807). The drawer says what *within* rules out (table).
- **The shuffled EuroMillions control mixed the star eras:** star 12 had about half its share after 2016. Rows are now shuffled inside each era; the same holds for Vikinglotto.

| Smallest planted bias seen in 80% of histories | Lotto | EuroMillions | Keno | Pick3 | Joker+ |
|---|---|---|---|---|---|
| five numbers (one value per slot) more likely by | 1.75× | 1.75× | 1.5× | 1.75× | 1.5× |
| share of draws keeping two numbers (one slot) | 0.25 | 0.25 | 0.75 | 0.2 | 0.35 |

From 10 histories per strength with the Sunday run's classifiers, so a figure is only as fine as the ladder of strengths. EuroDreams, Vikinglotto and the markets are not measured. A weaker bias also reads *within*.

### The backtest record counts clean months only

*Pages: [tuning](tuning.md)*

**Decided.** A month counts only when the row's settings were not chosen on its draws. The longer tuning windows cover nearly the whole record, so without this rule the count would show the tuning.

**Built.** Each month is marked clean, tuned on or unknown; unknown does not count. Months left out stay visible, greyed, with the reason. An entry also carries the version of its method: this build raises it, so all 84 rows are backtested again once.

**Consequence.** No covered row has a clean month. Home and Lottery read *no month outside the tuning window yet: the first clean month is January 2027*, and January is counted from 1 February 2027. A row replaced at every four-weekly tuning never gets one.

### What the review of the build found

*Pages: [models](models.md), [tuning](tuning.md), [markets](markets.md)*

The build was reviewed against its own claims, including a rehearsal of the deploy on a copy of production. Fixed on this date:

| Subject | Defect | Now |
|---|---|---|
| Vote rows | the plain vote was dropped on every day one of its 8 to 26 rows was missing (without the LSTM row, 106 of 115 Lotto days were left) | votes with the rows that ran, if at least half did |
| Vote weights | out-of-sample scores in hits, profit and nats were put on one scale | only scores of the game's own objective |
| Gate | a challenger that beat the default but not the incumbent blocked the return to the default, so the lowest of the three stayed served | the default is served back |
| Keno sub-selection step | tuned on a vote that is no longer served, and compared without its days | the served vote, compared day by day |
| Boosting tuner | a design point stopped for memory was replaced by a sampled trial | queued again, at most twice |
| Search ranges | a minimum of 0 was dropped from `hyperoptSpaces.json` | kept; the file is regenerated |
| Reset tool | also reset 72 deep-learning values | only when that tuner is named |
| Planted control | a run that could not start counted as blind; a short time limit made a row blind | reads *error*; always at least 240 s |
| Market rows | `--market-only` ran the HMM rows on other defaults than the full report | the served defaults |
| Paper trader | hourly prices were not adjusted for special payments (ING, 7 January 2026: 0.7%) | on the same basis as the daily bars |
| Best model | a row that stopped playing could keep the title for good | left out when its window ends before the others' begins |
| Backtest record | months of an older method would have been added to new ones (12 of 84 rows); the tuning window began one draw late | the method is part of the entry; counted from the newest scored draw |
| Stopped worker runs | the page said the same settings resume the run, for every tuner | said for the deep-learning tuner only |

One reported defect was refuted: the statistical tuner needs no such queueing, because it runs one trial at a time and the runner stops a trial for memory only when more than one runs.

**Rehearsed.** The one-time steps; a daily run for Pick3, EuroMillions and Keno; crypto and shares; 215 page views over old and new files. Every ticket was legal and no row failed. The rehearsal reset the deep-learning sizes too (395 values), which the recommended form leaves out.

**Not rehearsed.** A run with network or on the GPU, the merge, the DL360 and GPU workers, the tuners themselves, a complete retrain, and a real run of 28 December.

### Deploy of this build

*Pages: [operations](operations.md), [tuning](tuning.md)*

**The steps, in order.** About 1.5 hours without a running job; the retrain (step 10) comes after and takes much longer.

1. Test chain green, commit with the eight new files, push `development`. Not `master` yet: every predictor run pulls it, and would run the new code before the steps below.
2. Create `config/scheduler.disabled`. Check that no job runs, that `process.lock` is absent and that the GPU worker's queue is empty.
3. Copy `bestParams_*.json`, `db.sqlite3`, `data/markets.sqlite3`, `data/database/rowChance.json` and `data/backtestRecord/` to a dated backup folder (about 180 MB).
4. In the production folder: `git pull`, then `git merge origin/development`.
5. `cd web && npm run build`.
6. `python3 -m src.ResetServedParams` (dry run: 323 values expected), then with `--write`. Then `python3 -m src.ResetServedParams --tuner HyperoptStatistics --add-missing --write` (14 values in 5 files). Leaving the deep-learning rows out is the recommended form; with them it is 395 values.
7. `python3 src/StudyArchive.py --all`, then with `--write`: 172 studies, about a quarter of an hour. This is for size and time: the tuners archive their own studies on the first run otherwise.
8. Commit `bestParams_*.json` and push `master`.
9. Remove `config/scheduler.disabled` and restart the web server. Check the login, Home, a lottery page, Models and Jobs.
10. Optional: *Run now* on the meta-learner retrain. Without it, the chain of 26 December does the same. Until one of them ends, MetaLearner, MetaLearnerV2 and the three quantum rows serve models fitted on the old columns. Allow six to seven hours (an estimate). The 23 to 30 minutes of the last five runs do not apply: those runs reused the score tables of nine games, and this one has to collect them all again. In the last seven weekly quantum runs, collecting those nine tables took 5 to 6 hours, about 4 of them for Keno. The new Chronos read adds about 12 minutes per 100 rebuilt days over the seven lottery games, and a run rebuilds up to 300. The run holds `process.lock`, and a daily run that falls due waits for it: start it right after a daily run.

**Live before which moment** (Brussels time).

| Before | Why |
|---|---|
| Thu 24 Dec, 18:05 (aim for this) | the shares run makes the card of Mon 28 Dec, the first under the new plan rule. Later, that card is first shown under the old rule and then changes |
| Fri 25 Dec, 06:00 | the first lottery run meant for this code; nothing breaks when it is missed |
| Sat 26 Dec, about 10:30 | the tuning chain starts. Without this build the old search runs, and the next tuning Saturday is 30 January 2027 (five weeks on, because 2026 has 53 ISO weeks), then 27 February |
| Mon 28 Dec, 01:05 | crypto's first run under the new rules |

If the deploy slips past 28 December, move `PLAN_RULE_FROM` (in `src/MarketSettle.py` and `markets.js`) to the first card after it, and `GUARD_ENTRY_SELL_FROM` with its text to the next Monday. Otherwise cards already shown are picked again under the new rule. On a copy, the trader's KBC position of 1 to 16 December disappeared that way.

**What to expect in the first days.**

- Deep-learning rows without tuned values train from fresh weights once: TCN Base on all 13 games, GNN and Autoencoder on 11 (not Lotto and Pick3), the two unified rows on Joker+ and the six market games. Their `· Memorise` rows change with them. All EuroDreams deep-learning rows train fresh as well (22 December).
- EuroMillions' run takes about 3 minutes longer (CatBoost, until the tuner replaces its values).
- The first shares run reads the dividend history since 2016. Check its log line, and again on the evening of the first ex-date after 28 December: whether Yahoo lists an ex-date on its own evening is not known.
- The trader's open position (AB InBev, bought 19 November) is not sold because the plan waits. Its stop, the longest hold of 60 trading days, or a week and month call both turned down ends it.
- The daily backtest-record job uses its full two hours for some mornings; the DL360's Sunday run should do the rest.
- On 26 December the ensemble tuner searches nothing and writes the plain vote on every game it tunes. That replaces the served selections, the small ones of 2 to 4 rows on Lotto, EuroDreams, Vikinglotto and the markets included. The 80% rule takes about three months to pass on a daily game and about a year on one with two draws a week, unless the days are rebuilt.
- The first Sunday (27 December) reads Q2 under verdict rule 4. The Pick3 Q0 band is absent until the null controls of 3 January 2027.
- `data/hyperoptArchive/` grows by an estimated 3 MB per tuning Saturday; nothing prunes it.

**Series breaks.** From the first run on this code unless a date is given. The breaks of the 22 December entries come on top.

| What | From | Not comparable with before |
|---|---|---|
| PoissonMonteCarlo, PoissonMarkov, Hybrid | first run | tickets, scores, `· Sampled` rows |
| Markov family | first run after the reset | served settings (minimums, recency weight, blend, order) |
| Boosting rows | first run after the reset | rows whose fixed values changed; XGBoostMultiLabel on Lotto, EuroDreams and Vikinglotto also by the cap |
| Deep-learning rows on the set games | first run | main ticket and stars (Keno's sub-selections unchanged since 21 December) |
| Untuned deep-learning rows | first run | new settings, fresh weights |
| Chronos, TimesFM | first run | Pick3, Joker+, the markets, dream and viking number; on set games the scores and Keno sub-selections |
| Regime HMM rows | first run | the regime count, so probabilities and tickets |
| WeightedEnsemble, SubsetEnsemble | first run | set games: the vote; all games: every member that changed |
| Meta-learner, quantum and RL rows | first run, again after the retrain | their inputs |
| Gate decisions, tuning scores | first tuning run | margin, windows, seeds; "replaced" counts |
| Market plan, followed record | 28 Dec 2026 (month: January) | the rule of the pick |
| Guarded week | week of 28 Dec 2026 | the moment of the sale |
| Share books, benchmarks, trader's stop | ex-dates from 28 Dec 2026 | dividends |
| Trader against chance | first run per market | shifted calls instead of random places |
| Best model, top 5 and their runs of draws | at the restart, past draws recounted | the window; the five shown |
| Pick3 hits, its row test and Q0 band | first report | digits in place; follow-ups replayed once |
| Row-test verdicts | first report | length, levels, reopened short verdicts |
| Randomness status, KL against the history | first report | tests with their own chance level |
| Autoencoder watch | first run per game | rule 2; old alerts ring nothing |
| Q2 | 27 Dec 2026 | pipeline 2, verdict 4, all games |
| Shuffled controls of EuroMillions and Vikinglotto | next control run | the order of the rows |
| Market rows report | next Sunday run | marked rows leave the "worse" counts |
| Backtest record | first daily job | clean months only; method 2 |

**Rollback.** Disable the schedule, revert the merge commit, restore `bestParams_*.json`, `rowChance.json` and `db.sqlite3` from the backup, rebuild the web app and restart. The extra `dividends` table does not disturb the old code. Not rehearsed. When the retrain has already run on the new columns, the old code needs a retrain of its own.

### Open after 23 December

*Pages: [roadmap](roadmap.md)*

**Tuning.**

- Whether to reset the deep-learning rows' fixed sizes too (72 values in 7 files). It mixes new sizes with old learning rates, which nobody has tested, so a planted control per row would have to follow.
- Pick3's served settings that read blind: UnifiedLstmTcn's window 60 (10 passes), the GNN and the Autoencoder. They are served as before until changed by hand. A change needs a break date in the row test (`RowChance.set_series_break`).
- The five-week gap to 30 January 2027, or a count of four weeks from 26 December.
- Whether to rebuild 120 days so that the ensemble tuner can search at once. It overwrites those days' live tickets.
- Whether MarkovMonteCarlo is still a row of its own on the set games: on 12 Lotto days it shared 5.25 of 6 numbers with Markov.
- The revert to the default still has no margin on the statistical, RL, ensemble and deep-learning tuners, and compares two in-sample scores.
- The boosting tuner writes its file after a game's last row, so an error loses the earlier decisions of that game.
- The quantum run's time limit counts one row when all three are chosen.

**Instruments.**

- A planted control for the set games: a Keno-shaped history, or a check with more power. The control also ignores the served validation share and years of history.
- The exact direct tests beside Q2. The record has a place for them; nothing is built.
- Which market row test counts, the shuffled or the forward one. The market combination control still uses the free shuffle.
- Whether a boosting row's follow-up should restart at every replacement: a row replaced often may never reach a verdict. Value changes of the other rows do not restart it by themselves.
- Whether a confirmed row, or one with three attempts used, should start again when its method changes. No row is in either state.
- Whether the deep-learning ticket should correct for the row's calibration at the edges.

**Markets.**

- Three standard errors make the trader nearly inactive. Its threshold for reading against chance (60 days, 20 positions) is far off: 3 positions in 24 sessions on shares, none on crypto.
- One zero bin in 250 days takes a row's log-score away, so MarkovMonteCarlo can switch between two readings from week to week.
- The 30% dividend tax is one rate for all shares.

**Backtest record and pages.**

- Whether to count clean days instead of whole months, so that rows replaced often get a record.
- Whether users or only administrators see the greyed months.
- A browser check of every changed page.

## 22 December 2026

### Markov and MarkovMonteCarlo serve set-game tickets without a lean

*Pages: [models](models.md), [tuning](tuning.md), [scoring](scoring.md)*

**Found.** On uniform histories at the production settings (the fair level is the middle of the range):

- Column mode sampled column after column, each from its distribution cut to the values above the previous pick, then sharpened. A high pick forced every later column higher and a low pick pulled nothing down. Lotto-size histories (6 of 45): ticket mean 24.59 ± 0.13 against 23.0 over 400 histories, mirrored histories 24.57. Keno-size (20 of 70): 41.38 against 35.5.
- Within mode sampled one successor per number of the last draw, sharpened toward the next number up: Lotto 21.68 against 23.0, Keno 36.43 against 35.5.
- `MarkovMonteCarlo` voted over those tickets, and the votes piled up on the few high numbers the forced last columns could still take. Lotto ticket mean 38.08 against 23.0, with number 45 on 88% of tickets. EuroMillions-size histories: 46.69 against 25.5. Keno tickets held 1 and 70 every time.
- A planted dependency was missed on 7% of samples: the cut made the number unreachable.
- The ticket and `score_numbers` were two separate samples: 7 to 9 of 20 Keno numbers agreed.
- The 33 oldest EuroMillions rows are stored in drawn order, which put numbers in the wrong sorted columns.

**Built.**

- On set games the Markov ticket is the n best numbers of a per-number score, most-probable-first, and `score_numbers` returns that score. Nothing is sampled. Column mode sums each sorted position's transition row per number and blends the sum with the number's frequency. Within mode takes the mean of the upward read and a new downward read of the within-draw pairs.
- `MarkovMonteCarlo` draws its simulated tickets from those scores without repeats, sharpened by its temperature, serves most-voted-first, and draws the votes once per fit, so `score_numbers` returns the votes of the served ticket.
- Equal scores follow a random order drawn once per fit. Keno sub-selections are the ticket's first numbers. A single special column is the top-scored value, no longer a sampled one.
- Set-game rows are read in ascending order. The pair table is no longer counted on set games: a Keno fit takes 0.5 s instead of 1.3 s.
- `META_TABLE_FORMAT` 4: the Markov, MarkovMonteCarlo and PoissonMarkov score columns changed on the set games.
- `python3 -m src.MarkovMonteCarlo` is a new self-check in `npm test`.

**Decided.** The set-game Markov ticket is deterministic, as MarkovBayesian's since 21 December; variety is the `· Sampled` row's. Two alternatives were rejected on numbers: tempering each column before summing puts 1 and 45 on about 60% of uniform Lotto tickets, the exact joint over increasing tickets on about 77%. Within mode with the upward read alone still leaned high (25.5 against 23.0), so it reads both directions.

**Found in review.** The first build blended per position. Under the `log` blend (served on Lotto, EuroDreams and Keno) that scored the lowest and highest numbers lower even on a chain without information: Keno's 1 and 70 at 0.2715 against 0.2859 for the middle numbers, Lotto 0.1299 against 0.1337.

- On uniform 20-of-70 histories of 6,279 draws the ticket held 1 on 9% and 70 on 4% of the histories (chance 29%); Lotto's 1-3 and 43-45 on 7-8% (chance 13.3%). The `harmonic` blend leaned the other way: Vikinglotto's 1 and 48 on 18-20% against 12.5%.
- On the production Keno history 1 and 70 were each served on 8% of 60 days. With the blend per number: 1 on 28%, 70 on 18%.
- The blend is now taken per number, after the sum over the positions. The `linear` blend gives the same tickets either way. Per-number inclusion on uniform histories, chi²/df at production settings and history sizes, first build to now: Lotto 4.3 to 2.4, EuroDreams 2.2 to 1.3, Vikinglotto 2.9 to 1.3, Keno 3.1 to 1.6.

**Checked.**

- The acceptance checks fail on the old code and pass now. Over 100 uniform Lotto-size histories: column mean 24.77 (z 6.2) to 22.85, within mean 21.4 (z −3.4) to 23.7 ± 1.1, the ticket of the mirrored history equal to the mirrored ticket on 0 of 100 to 100 of 100, a planted number served first on 0 of 200 to 200 of 200.
- Uniform histories, first build (unchanged by the review for within mode and MarkovMonteCarlo): Lotto column 23.28 ± 0.22, within 22.95 ± 0.57; Keno column 35.45 ± 0.19, within 34.43 ± 0.55. MarkovMonteCarlo: Lotto 23.08 ± 0.22, Keno 35.33 ± 0.20, EuroMillions size 25.63 ± 0.34; its per-number inclusion reads chi²/df 0.7 to 1.5.
- Mirroring each real history gives the mirrored Markov ticket on 60 of 60 days on all five games.
- The positional paths give byte-identical output under fixed seeds, old against new: Pick3 (also with the within knob set), and histories shaped like Joker+, a week game and a single column.
- 60 production days with production's parameters, old → new: ticket mean; share of the ticket repeated from the last draw; distinct tickets. The Markov column is the code after the review.

| Game (draw mean; chance of a repeat) | Markov | MarkovMonteCarlo | PoissonMarkov |
|---|---|---|---|
| Lotto (23.08; 0.133) | 25.66 → 23.62; 0.164 → 0.119; 60 → 60 | 39.78 → 22.16; 0.128 → 0.144; 54 → 60 | 24.77 → 22.88; 0.128 → 0.128; 60 → 60 |
| EuroMillions (25.54; 0.100) | 25.38 → 27.05; 0.120 → 0.093; 60 → 60 | 46.57 → 26.47; 0.140 → 0.117; 31 → 60 | 27.30 → 24.77; 0.070 → 0.100; 60 → 60 |
| EuroDreams (20.35; 0.150) | 23.15 → 20.17; 0.167 → 0.194; 60 → 60 | 28.94 → 18.82; 0.158 → 0.158; 59 → 58 | 22.41 → 20.64; 0.172 → 0.150; 60 → 60 |
| Vikinglotto (24.82; 0.125) | 28.45 → 26.59; 0.136 → 0.119; 60 → 60 | 30.27 → 28.93; 0.164 → 0.175; 5 → 24 | 28.57 → 24.88; 0.111 → 0.125; 60 → 60 |
| Keno (35.49; 0.286) | 41.79 → 35.64; 0.317 → 0.285; 60 → 60 | 36.97 → 36.37; 0.295 → 0.287; 60 → 60 | 39.68 → 35.80; 0.296 → 0.277; 60 → 60 |

A sixty-day mean carries ± 0.4 to 0.6 (EuroMillions Markov ± 1.8), so what remains is within noise or follows the data. Vikinglotto's MarkovMonteCarlo stays close to a frequency row (order 3, minimum 9, 317 draws).

**Series break.** From the first run on this code, on the five set games only:

- Markov and MarkovMonteCarlo: settle, memorise and sampled rows, main numbers, Keno sub-selections and special columns.
- PoissonMarkov (at the served weights, all below 0.5, its ticket is its Markov part's ticket; its score column changes) and Hybrid (two of its voters change).
- Every reader of these rows: the vote rows, SubsetEnsemble, RL Ticket, the quantum rows, and the meta-learner columns Markov, MarkovMonteCarlo and PoissonMarkov.
- Markov's `score_numbers` changes scale: votes out of 2,000 tickets become masses that sum to the draw size. Until the weekly retrain the served meta-learner artifacts standardise that column with a scaler fitted on vote counts, so the column is near constant for them.
- The tuned `markov*` and `markovMc*` values, their studies and the Markov rows' sample temperatures come from the old sampler.
- Pick3, Joker+ and the market games: no break. No Markov state is stored, so nothing can fail to load.

**Not done.**

- Within mode (served on EuroMillions only) has no lean in the mean, but its top-n prefers the outer numbers more than the sampler it replaces. Uniform 5-of-50 histories, production settings, 2,008 draws, 600 histories: numbers 2-7 on 16-19% of tickets, numbers 17-34 on 5-7% (chance 10%), chi²/df 10.6 against 2.3 for the old sampler (which read 7-15% with a mean lean of −0.6). The share repeated from the last draw is 0.080 against 0.100. On real EuroMillions the day-to-day ticket mean has a standard deviation of 13.7. Ranking each number against its own past scores read chi²/df 1.0 against 4.3 in a trial on 300 histories; it changes the meaning of `score_numbers` and is not built. Whether the mode stays a tuner knob is open.
- Column mode keeps a smaller symmetric residual: Lotto's three lowest and three highest numbers on 10% of tickets against 13.3% (chi²/df 2.4). An order-1 chain on Keno-size histories reads 18-22% against 29%; the production Keno settings (order 2) 27% against 29%.
- `PoissonMarkov`'s blend: its ticket is the ticket of whichever part has the larger weight. On 30 of 30 production days on Lotto, EuroMillions, EuroDreams and Keno it equals its internal Markov part's ticket; that part runs on default settings, and the Poisson part plays no role below a weight of 0.5. The ticket is the top of the row's own `score_numbers` on 0 to 38 of 60 days. Serving the top n of the normalised blend is proposed, not built.
- Dead knobs in the set-game search: the statistical tuner still searches `markovSoftMaxTemperature` and `markovPairDecayFactor` (not read by the Markov row on set games), `markovAlpha` and `markovBlendMode` in within mode, and `markovMcPairDecayFactor`. Dropping them needs `hyperoptSpaces.json` regenerated. Whether set games keep all three blend modes is open.
- The 33 EuroMillions rows in drawn order are sorted on read by Markov only; the per-position boosting rows, the Laplace and Poisson rows and the deep-learning rows still read them as stored.

### EuroDreams main numbers are 1-40; one table of main ranges

*Pages: [models](models.md), [tuning](tuning.md), [research](research.md)*

**Found.**

- `Helpers.get_unique_labels` had no branch for EuroDreams and answered 1-50 for a game that draws 6 of 1-40. Every deep-learning main head carried ten classes no draw can show. Stored sampled deep-learning tickets held a number of 41-50 on 5 of 117 production day files (12, 23 and 30 November, 7 and 21 December 2026). The 21 December entry counted 116 days; production holds 117.
- The MarkovBayesian rows put prior pseudo-counts on ten impossible numbers.
- The meta-learner features, the boosting rows and the RL ticket already read 1-40.
- `CouncilTicket.GAMES` accepted a Viking number of 1-8; the draws use 1-5 since 9 June 2021. A member's answer of 6-8 was accepted though no draw can show it.

**Built.**

- `Helpers.MAIN_NUMBER_RANGES` is the one table of main ranges for the seven lottery games, and `get_unique_labels` reads it. `Helpers.game_of` names the game by its folder. The overrides in `Predictor.addRLTicketPrediction` and `HyperoptRLTicket` are removed; the RL range stays 1-40.
- Cached score tables carry the label ranges they were collected under (`label_ranges`). A table without the stamp is read as written before this date, so the EuroDreams table (main 1-50) is refused once and the other games' unstamped tables are read as before.
- The Council's Viking range is 1-5: an answer of 6-8 is refused and asked again. `SPECIAL_UNIQUE_LABELS` keeps Vikinglotto 1-8 for whole-history loads, as decided on 21 December.
- The self-check of `src/Helpers.py` holds the tuners' `GAME_CONFIG`, `RowChance.GAMES`, `CouncilTicket.GAMES` and the web number grid to the table, and the table to the current-era draws in `data/trainingData`. It fails on the old code at its first assertion.

**Decided.**

- The range is corrected at the source, not by the mask on the sampled scores proposed on 21 December. The weight fingerprints carry the class count, so the EuroDreams weights train fresh once.
- A stamp on the tables and not a format number for this change: the next change of a range refuses that game's table without anyone raising a number, and the other games keep theirs.

**Found in review.** With the labels read by folder, `load_data` still read the special-column count as a substring of the path. A Lotto or Pick3 history under a folder named after a special-column game lost its range check: a 46 in a Lotto file was accepted. Both are read by folder now. No production path was affected.

**Checked.**

- All seven deep-learning classes on scratch copies of the production EuroDreams weights (LSTM Base and GNN for two epochs, the other five for one): each trains fresh, writes 40 classes in its fingerprint, gives a 7 × 45 output and decodes mains in 1-40 with a dream number in 1-5.
- The two Bayesian rows over 100 rebuilt days with the served parameters: the same six numbers on 100 of 100 days, the order differs on 1 day per row, and the scores of 1-40 move by at most 0.70% and 0.52%. The Hybrid row was not measured.
- The ranges match the rules and the production data: Lotto 1-45, EuroMillions 1-50 and 1-12, EuroDreams 1-40 and 1-5, Vikinglotto 1-48 and 1-5, Keno 1-70, Pick3 0-9, Joker+ 0-9 and 0-11. EuroDreams' largest main number over 327 draws is 40.

**Series break.**

- The EuroDreams deep-learning rows have 40-class heads from the first run on this code. All 15 weight files train fresh once (eight row folders and seven memorise folders; the fingerprint carries the class count), also in the tuner's cache and on the workers.
- A EuroDreams row with a main number above 40 now fails the load, as 46 does in a Lotto file.
- A backtest *Run again* of a EuroDreams deep-learning or Bayesian row first run before this date passes the data fingerprint check but runs on other labels.
- New EuroDreams day files store 45 labels per row instead of 55. Stored days are not rebuilt: the five day files with 41-50 stay as history.
- Boosting labels and the RL Ticket policy are unchanged.

**Open.**

- EuroDreams deep-learning studies on the GPU worker, if any, hold trials scored on 50-class heads and are to be started fresh; production's `db.sqlite3` holds none. The deep-learning keys in `bestParams_eurodreams.json` were set on 50-class heads and still load.
- The three EuroDreams studies `MarkovBayesian`, `MarkovBayesianEnhanced` and `HybridStatistical` (240 trials each) were scored with the prior on 1-50. The measurement above says a restart is not needed.
- Other path lookups in `Helpers.py` (`era_start`, `special_era_start`, `special_rule_labels`, `main_number_labels`, `is_jokerplus`, `is_market_game`) still match a game name anywhere in the path. Only a path with two game names is affected; none sets the main label count.

### History: continue or start fresh

*Pages: [tuning](tuning.md), [operations](operations.md)*

**Found.** The Optuna studies are not one store, and they are never synced.

- This server's `db.sqlite3` holds 172 studies with 61,788 trials: the weekly chain's.
- The GPU worker's holds 175 studies with 34,508 trials (84 MB): a copy of this server's from mid November plus its own deep-learning studies, last written on 30 November. The DL360's was not inspected; the fallback folder does not exist yet.
- So a run from the Hyperopts page and the weekly chain never learned from each other.
- The deep-learning form's *Fresh* only restarted the run counter on the same study. *Start a new, empty study* made a second study beside the old one.

**Decided.**

- One switch on every tuner start: *History: Continue* (the default) or *Start fresh*. A fresh start archives the study's trials and removes them. It replaces *Fresh* and *Start a new, empty study*.
- A fresh start from the page is a stamp on the row (`config/hyperoptFresh.json`). Each machine archives and removes its copy of the study once, the first time it opens it after the stamp, the weekly chain included. Deleting on this server at the start of a page run was rejected: it would be refused whenever a job holds `process.lock` and would leave the other machines on old trials.
- A fresh start whose archive fails stops that study; it never continues on the old trials.
- The archives stay on the machine and out of git (`data/hyperoptArchive/` ignores itself).
- The study per set of changed ranges stays: a list held to other values cannot share a study.
- The deep-learning "new run counter on the same study" is dropped without replacement: a stopped run resumes on *Continue*, a finished one starts a new run by itself.

**Built.**

- `src/StudyArchive.py`: the archive (`data/hyperoptArchive/<study>-<UTC stamp>.json.gz`, written, read back and compared before the delete), `--fresh` and `--history-from` on all six tuners, and the hand tool with a dry run.
- `hyperopts.js` and the Hyperopts page: the *History* field on every form, the stamp file, `history fresh <stamp>` or `history continue` in the audit detail, and *Started fresh: N earlier trials archived and removed* per study in a run's drawer.
- `worker/remote-hyperopt.sh`: a stopped run's text reads *the same settings with History on Continue resume the run*.
- `python3 -m src.StudyArchive --self-check` is in `npm test`; `test/hyperopts.test.js` has 200 checks.

**Found in review.** Five defects, fixed before release:

1. A study could be deleted with a trial that finished while its archive was written (up to 22 s for a study of 4,252 trials). The study's trial counts are read again right before the delete; a difference discards the file and deletes nothing.
2. The hand tool looked for a running job once, before a loop of a quarter of an hour. It now looks before every study and stops when a job has started.
3. Cancelling a queued fresh start removed the row's earlier stamp as well. The replaced stamp is kept (`before`) and put back.
4. Cancel said *withdrawn* while a run queued behind it still carried the stamp. The stamp now stays, the answer names that run, and the stamp is withdrawn when that run is cancelled too.
5. The weekly chain acted on the stamp of a fresh start that still waited in the queue. It now waits until the run has started.

Also: the archive's file name is synced to disk before the delete, and the page states that a fresh start with changed ranges empties only the study of those ranges.

**Measured.** On a scratch copy of this server's studies, `--all --write` archived and removed 172 studies with 61,788 trials in 15 min 40 s. The archives take 11 MB; `db.sqlite3` went from 155 MB to 0.1 MB. All 172 archives were compared with production read-only: 61,788 trials, 556,843 parameter values, every state and value equal.

**Consequences of a fresh start.** No served series changes: `bestParams_<game>.json`, the gate records and `hyperoptSpaces.json` are untouched. The study's first ten trials are random draws from the ranges, and a weekly run is 15 trials. The boosting tuner forgets which configurations hit the 20-minute trial limit, and the deep-learning pruner waits for its startup trials again.

**Not checked.** The page in a browser. The statistics, boosting, quantum and deep-learning tuners end to end (the ensemble and RL tuners ran on a scratch copy; the others are covered by the wiring test and their self-checks). Anything on the DL360, whose path and Python are the defaults of `workers.js`.

**Open.**

- No restore command: an archive is a complete, verified record, but nothing loads it back into a study.
- No study has been archived yet. The cleanup is run by hand on each machine; if only this server is cleaned, page runs of the five CPU tuners keep learning from the DL360's November copy. Whether the GPU worker's own deep-learning studies are kept (Pick3 LSTM variety 43 trials, LSTM skill 50, Transformer variety 4) is open, and so is running the cleanup before or after new default search ranges.
- A fresh start that stopped or failed before its tuner opened the study keeps its stamp, so the next *Continue* run of the row starts it fresh.
- After a page fresh start the weekly chain removes its copy of the row's study unattended on the next Saturday, with one log line and one archive file per study.
- `Helpers.cleanupDatabase` (unused) and `SwitchSharesEuronext.delete_studies` (after a database backup) delete studies without an archive.

### What the first production run on this code does

*Pages: [models](models.md), [tuning](tuning.md), [operations](operations.md)*

- **Deploy.** A server restart (`hyperopts.js`) and a web rebuild. The GPU lane's queue is empty at deploy, or a deep-learning hyperopt queued with the old `--fresh` is cancelled and queued again: it would archive and remove its study instead of restarting its run counter. `fresh: true` from a page still open is ignored.
- **The daily runs** serve the new Markov, MarkovMonteCarlo, PoissonMarkov and Hybrid tickets on the five set games at once. The first EuroDreams morning trains every deep-learning row from new weights inside its usual time budget, so that morning's rows may be less converged. Until the weekly retrain the served meta-learner artifacts read the Markov column on the scale they were fitted on (vote counts), so it is near constant for them.
- **The weekly chain** recollects every cached score table (format 4; production's tables are still format 2) and refits the meta-learners. The studies continue unless a row carries a fresh-start stamp. The `markov*` and `markovMc*` studies hold trials of the old sampler; their gates re-score the served values with the new code.
- **The Sunday feature control** skips every game when the deploy falls between the chain and the control.
- **Stored days** are not rebuilt and keep their old tickets.
- **New on disk.** `config/hyperoptFresh.json` with the first fresh start from the page, `data/hyperoptArchive/` with the first archive. A worker gets the code with the copy of its next run.

## 21 December 2026

### The MarkovBayesian rows read a chain and a posterior; the Hybrid vote breaks ties on scores

*Pages: [models](models.md), [scoring](scoring.md)*

**Found.** The code audit of 20 December found that neither MarkovBayesian row tested the method it is named after.

- `MarkovBayesian Model` served the n smallest numbers of the last draw plus its sampled successors. Its "Bayesian" part was the last draw itself, and its temperature divided raw probabilities, which flattened every transition row (a ratio of 3.33 between two transitions became 1.19). On production's data over 40 draws, Lotto tickets averaged 15.0 against a uniform 23.0, with 61% of the numbers repeating the last draw (chance 13%); Keno 23.4 against 35.5, also 61% (chance 29%).
- `MarkovBayesianEnhanched Model` pruned decayed weights, never above about 3, against a threshold tuned as a count from 1 to 20, so Lotto, EuroDreams and Vikinglotto kept no transition. It scored list positions in set order plus random jitter, and its tuned temperature never reached the ticket. Lotto tickets averaged 13.5, with 52% of the numbers from the last draw.
- `HybridStatisticalModel` filled its last places from vote ties by the lowest number: the sixth place fell inside a tie on 7 of 8 Lotto days, from classes of up to 19 numbers. Its tickets averaged 16.1.

**Built.**

- Both rows score every number: a between-draw transition table (each number of a draw to each number of the next), tempered on log-probabilities and blended with a Dirichlet posterior over the game's range (one pseudo-count per number). On set games the ticket is the n best-scored numbers of the whole range, most-probable-first, and `score_numbers` returns the same score. Enhanced prunes on undecayed counts.
- Equal scores follow a random order drawn once per fit. Ties to the smaller number had pulled Keno tickets low (34.7 against 35.5 on uniform histories).
- Hybrid breaks a vote tie by the voters' own scores, each divided by its largest and summed, and stores its ticket most-voted first.

**Found in review.** A first version kept the within-draw chain, whose successors in a sorted draw are always larger (Lotto ticket mean 27.1). A second ranked a pool of one sampled successor per row plus the posterior's top n, so a top-scored number could miss the ticket: a planted dependency was served on 9 of 10 seeds, now on 10 of 10. Sampling no longer changes a set-game ticket; variety is the `· Sampled` row's.

**Checked.** Mirroring each real history (n to max + 1 − n) gives real plus mirrored ticket mean equal to max + 1 on all five games and both rows (Lotto 46.0, Keno 71.0), so there is no lean toward low or high numbers; uniform Keno histories read z +0.16 over 600 seeds. Over 60 days of production data the Lotto ticket means (MarkovBayesian 26.2, Enhanced 19.5) follow the history's frequent numbers, and 58 to 60 of 60 tickets are distinct, except Enhanced on Vikinglotto (27, a frequency-only row there). Hybrid's mirror test holds on 20 of 20 rounds, the old rule on 5.

**Series break.** Both rows' tickets and Keno sub-selections, and Hybrid's ticket, from the first run on this code. Both rows' `score_numbers` are meta-learner features: the cached score tables are refused (format 3) and the meta-learners are refitted by the weekly chain. The tuned `markovBayesian*` and `hybridStatisticalModel*` values and their studies come from the old methods.

**Not done.** The minimum-occurrence search ranges (3-15, 1-20) do not fit between-draw counts: they prune nothing on Lotto, Keno and EuroMillions, and everything for Enhanced on Vikinglotto at 19, a frequency-only row. A range decision comes before the retune; `hyperoptSpaces.json` follows it.

### Markov keeps its contexts; LaplaceMonteCarlo's fit; PoissonMarkov's blend

*Page: [models](models.md)*

**Found.**

- `Markov` pruned every transition cell under `markovMinOccurences`. Pick3 kept 23 to 34 of 100 contexts per column. On the day measured the next draw's context was missing in all three Pick3 columns, all six of Joker+, 3 of 6 on Lotto and 19 of 20 on Keno; over the last 200 draws Pick3 found one in 35% of its columns, Joker+ in 54%, mostly with a single surviving successor. The pair term had a floor of 10⁻⁹, so an unseen pair cost 20.7 nats, and the last three draws held 91% of the pair table.
- `LaplaceMonteCarlo` centred each position on the mean and estimated the scale as MAD/√2, about half the Laplace scale (1.47 against 2.99 on Laplace(5, 3)). Pick3 tickets over 40 days used only digits 3 to 6.
- `PoissonMarkov.score_numbers` added unnormalised scores: on Lotto the Poisson part summed to 2,558 and the Markov part to 12,000, so the Poisson share was 0.024 against a tuned weight of 0.104.

**Built.**

- Markov keeps a context on its total count and smooths inside it toward the column's own frequency; the pair term is smoothed over every unordered pair (an unseen pair costs about 4.1 nats). Pick3 now keeps 100 of 100 contexts, the next draw's context is found in every column on Pick3, Joker+ and Lotto and in 17 of 20 on Keno, and Pick3 Markov gave 61 distinct tickets over 300 days instead of 1. The served day logs the coverage. The memorise rows' tables are unchanged (minimum 1, no smoothing).
- Laplace: the maximum-likelihood fit (median, mean absolute deviation), rounding, and samples outside the history's range drawn again. Production's Pick3 fits are now (6.0, 2.44), (4.5, 2.58) and (4.0, 2.48). Clipping at the wider scale would have put 0.179 on digit 9.
- PoissonMarkov normalises each part before the weight; its scores sum to 1.

**Found in review.** The first Markov build smoothed evenly over each column's values, which moved up to a third of a Keno row's mass onto rare values: the Keno ticket mean went from 41.0 to 44.5 against a draw mean of 35.5. The prior is now the column frequency (41.4). The coverage line was printed for every backtested day; it is printed for the served day only.

**Series break.** Markov and MarkovMonteCarlo (settle and sampled rows, all games, the market week games included), PoissonMarkov, LaplaceMonteCarlo (its memorise row too) and Hybrid, from the first run on this code. Their columns in the meta-learner tables change, so the tables are recollected; until the weekly retrain the served meta-learner artifacts read the PoissonMarkov column at about 10⁻⁴ of the scale they were fitted on. `markovMinOccurences` now means a minimum context total and `markovSmoothingFactor` a pseudo-count per value; the tuned values and the studies of these rows were made on the old meaning.

**Not done.** The sorted column sampler (each pick above the previous one, sharpened by the temperature) leans tickets high, as before: Lotto 24.3 against a draw mean of 23.1, now 24.95. The narrower MarkovMonteCarlo box of the week games was derived from the old per-cell pruning.

### Special columns are read in their current era

*Pages: [models](models.md), [research](research.md), [tuning](tuning.md)*

**Found.** EuroMillions stars were 1-9 until 10 May 2011, 1-11 until 23 September 2016 and 1-12 since 27 September 2016; the VikingLotto viking was 1-8 until 2 June 2021 and 1-5 since 9 June 2021. Special fits read the whole history: star 12 counted at 46% of a fair share, and the OrderStatistics Baseline served stars [2, 9] where the current era gives [2, 12]. The backtest record's random players picked their viking from 1-8, because the last 300 draws still held vikings of 6-8. Over the ten record months the random reference was a mean month of −17.70 EUR and 0.338 months in profit, against −16.66 EUR and 0.405 with 1-5.

**Built.**

- Special-only fits read the current special era with today's labels; the main-number fits keep every draw.
- Synthetic controls draw the specials from today's range.
- The backtest record's random players pick their specials from today's rules. Random months stored with another range are simulated again; the rows' months are kept. Decided: the record's money version for Vikinglotto is not raised, so no row's backtested months are thrown away.
- Deep-learning special heads have today's classes (VikingLotto 5 instead of 8) and skip pre-era targets with zero special loss: 18 of 243 VikingLotto training windows at ten years of history, none on EuroMillions at ten years.

**Found in review.** The era cut first raised on VikingLotto's shuffled null control: its history puts old vikings of 6-8 on in-era dates, and every statistical row would have lost its ticket there. Such draws are left out of the special-only fit.

**Series break.** The special picks of the statistical, boosting and quantum rows on EuroMillions (rows whose window reaches before 27 September 2016) and on VikingLotto; VikingLotto's synthetic controls (another random stream as well); the VikingLotto meta-learner's special grid (1-5 from the next retrain); every VikingLotto deep-learning row, which trains fresh once (weights fingerprint), and its deep-learning tuner scores. The backtest record simulates the random months of EuroMillions, EuroDreams, VikingLotto and Joker+ once more; only VikingLotto's change. Rebuilt day files keep their old special picks.

**Not done.** `SPECIAL_UNIQUE_LABELS` keeps eight viking labels for a rebuild whose newest draw predates the era. EuroDreams main labels run to 50 where the game runs to 40: the sampled deep-learning rows played 41-50 on 5 of 116 days (for example on 7 December 2026); a mask on the sampled scores is proposed.

### Deep-learning tickets: each number once, Keno sub-selections by inclusion, the GNN's slots

*Pages: [models](models.md), [tuning](tuning.md)*

**Found.**

- The per-position argmax was never de-duplicated on the set games. In November and December Keno's LSTM Base ticket repeated a number on 20 of 48 days, Transformer · Memorise on 27 of 41, Autoencoder · Memorise on 24 of 41; Lotto's Autoencoder · Memorise served [23, 23, 12, 10, 38, 7] on 9 December. A Lotto ticket of five distinct numbers expects 0.667 hits instead of 0.8.
- Keno sub-selections were the top-k within the argmax ticket: 337 of 354 differed from the top-k by inclusion, and numbers ranked as low as 28th entered.
- A pruned or timed-out tuner trial left its weights, and the next trial or gate reference warm-started from them.
- The GNN mean-pooled each draw, so on positional games it could not see which slot a value came from: on a planted per-position signal it reached −0.022 nats of excess loss against −0.21 for the LSTM and the Transformer.
- The tuner's `useTopPrediction` branch, never reachable, appended class indices instead of numbers.

**Built.** `src/DeepLearningDecode.py`, used by serving, the tuner and the backtests: a repeated main number gives its place to the best unused number by inclusion, and Keno sub-selections are the top 5 to 10 by inclusion over the whole range. The tuner empties the model folder before and after every trial. The GNN keeps slot identity on positional games, with its own fingerprint. The `useTopPrediction` branch is removed; the key stays and is read nowhere.

**Series break.** Deep-learning hits on the set games on every day the argmax repeated a number (memorise rows most), the Keno deep-learning sub-selections' profit, and the tuner's recorded hits and variety tickets against earlier trials. *Run again* on an older deep-learning backtest of a set game or Keno gives other tickets. The GNN on Pick3, Joker+ and the market games trains fresh once. Stored day files keep their old tickets until rebuilt.

**Not done.** The learning check's same-ticket share stays on the plain per-position argmax.

### The learning check needs 20 validation windows

*Pages: [models](models.md), [tuning](tuning.md)*

**Found.** The held-out check gave a verdict on one or two validation windows. On sharesmonth (2 windows) UnifiedLstmGruTcn beat the frequencies by 0.19 nats and still read `counts-only` and input-blind, with a margin of 1.29 nats. In simulation a model with a real signal read `counts-only` in 200 of 200 runs at 2 windows and `learns` in 149 of 200 at 5. Early stopping, the best epoch and the warm-start guard were chosen on the same windows.

**Decided.**

- Under 20 validation windows the check reads `unchecked` (too few validation windows), never input-blind, and keeps its numbers.
- A strict split under 20 windows switches to the LSTM's reaching-back windows only when those give 20 or more (sharesmonth: about 4 become 24). Otherwise the strict split stays, so cryptomonth keeps training on every draw. The switch is never made when it would leave no training window.
- The deep-learning tuner and backtests take no value and no input-blind evidence from a day under 20 windows, and a trial without any scored day records why.

**Series break.** sharesmonth's strict rows: early stopping, the best epoch, the warm-start guard and the check now read about 24 windows. The labels change from the next run; stored checks keep theirs. cryptomonth can no longer be tuned at 20% held: every deep-learning trial scores minus infinity, with the reason.

### Quantum and SVM rows rank on their decision function; the quantum tuner's days

*Pages: [research](research.md), [tuning](tuning.md)*

**Found.**

- The QuantumMetaLearner and ClassicalSVM rows ranked numbers by libsvm's `predict_proba`: a Platt sigmoid fitted by an internal 5-fold cross-validation over shuffled rows, then coupled. It came out flat or inverted. Keno's QuantumMetaLearner gave exactly 0.5000 for every number, so its ticket was [51 … 70]; on Pick3 every slot model of both rows served the SVM's argmin. On a weak planted signal the decision function's AUC was 0.522 and the served probability's 0.492.
- The trainer's held-out report for the quantum, VQC and SVM rows (the newest 20% of the table) lay inside the days the quantum tuner scored (the newest 25%).
- Q2's RBF SVM was scored on the same libsvm probability.

**Built.**

- The rows rank, tune and gate on the decision function (the VQC on its logit). `predict_proba` is the module's own chronological sigmoid, floored at the base rate where the slope is not positive, flagged in the artifact and in `meta_learner_metrics.json`. Older artifacts serve through their stored sigmoid without the coupling.
- The tuner fits on the first 55% of the days and scores 55-80%; the trainer reports on the newest 20%. On the real Keno table: fitted 1 March to 7 August, scored 8 August to 18 October, reported 19 October to 16 December 2026.
- Q2's RBF SVM is scored on its decision function. The Keno sub-selection step ranks the meta rows as they are served.

**Checked.** All 25 production artifacts unpickle and serve with the new code. Keno's QuantumMetaLearner and every Pick3 slot model of both rows are flagged inverted, Joker+ on 2 of 6 slots per row.

**Series break.** QuantumMetaLearner and ClassicalSVM tickets on every game change at deploy, before any retrain; QuantumVQC's do not. Their calibration and accuracy figures, the quantum tuner's gate records, Q2's RBF SVM and quantum-kernel columns, and the feature control's readings of these rows do not compare with earlier weeks; Q2's first reading after deploy is a new baseline.

**Open.** The studies `<game>-quantum_kernel`, `<game>-classical_svm` and `<game>-quantum_vqc` hold trials scored on the old window and ranking; whether to start them fresh is open. The tuner's scored days still overlap about 27 of the 90 Keno days the sub-selection step scores.

### The logistic meta-learner standardises; the Keno sub-selection step scores out of sample

*Pages: [tuning](tuning.md), [research](research.md), [operations](operations.md)*

**Found.**

- `MetaLearner Model` fitted a logistic regression on columns whose scales differ by about five orders of magnitude, so the L2 penalty silenced the small ones: in the served Lotto artifact Chronos weighed 0.0001 against Markov's 0.05. A planted effect at Chronos' scale gave a held-out AUC of 0.526 unscaled against 0.628 standardised.
- The Keno sub-selection step scored the meta-learner artifacts on days they had been fitted on.

**Built.**

- A `StandardScaler` and logistic pipeline, fitted on the training days. On production's Lotto table the held-out AUC is 0.518 against 0.500.
- Out-of-sample Keno copies fitted before the step's 90 days (about 205 days against 290), a date guard in the step's day table, and keys suggested only for rows with a copy. The trainer takes about 1.5 minutes a week more.
- `META_TABLE_FORMAT` 3: every cached score table is refused, because the base models' scores changed on this date.

**Series break.** The MetaLearner row and its metrics from the first weekly retrain; the feature control's logistic variant; the Keno sub-selection step's meta-row scores and gate record, expected lower. The next weekly chain recollects every score table, as it does each week. A hand run of the trainer or the quantum tuner on unchanged draws recollects in full, and a Sunday feature control after a deploy between the chain and the control skips every game.

### Meta-learner and RL Ticket tickets are stored most probable first

*Page: [scoring](scoring.md)*

**Changed.** The meta-learner rows stored their mains and specials sorted small to large, the RL Ticket row its ticket and Keno sub-selections. Both now store their own rank order, the specials included, and the RL vote-share fallback is most-voted first. The numbers played are unchanged, so no hit or profit series breaks; the Keno meta sub-selections keep their distribution on another random stream.

### The RL rows: no own row among the features, no later policy in a rebuild

*Pages: [models](models.md), [tuning](tuning.md), [markets](markets.md)*

**Found.**

- The RL Ticket policy trained on vote features that included its own past row, which is absent when it serves: the row was in the stored day on 111 of 120 Keno days, 112 of 120 Pick3 days and 32 of 116 Lotto days. Its tuner also kept the variant rows, which the pipeline holds out.
- A rebuild or hole fill warm-started the RL policies from the live policy, trained on later days, and overwrote it. Production's day and week market games sat out; cryptomonth and sharesmonth were exposed.

**Built.** `RLTicketModel.feature_rows` in training and in the tuner; a `trainedThrough` stamp on both policies, so a run with a cutoff uses a stored policy only when it was trained before the cutoff.

**Series break.** A small step in the RL Ticket rows (one voter fewer), and the RL tuner's ticket scores against earlier weeks. Production's policies carry no stamp until their next daily save. Every rebuilt day but the newest trains from zeros, so rebuilt RL rows can differ from earlier rebuilds.

**Open.** Rebuilt days are not chained day over day as the tuner's walk is; a policy file of the rebuild's own would do that.

### Market rows: a block bootstrap, and credit beyond the frequencies needs uniform too

*Page: [markets](markets.md)*

**Found.**

- On sharesweek the column frequencies scored below uniform (−2.3188, `worse`). GARCH, no different from uniform, read better than the frequencies (+0.023, interval [0.005, 0.041]), and so did the uniform forecast itself (+0.0162). The tile read *GARCH beats the frequencies in 3 of 4* while GARCH beat uniform in 2.
- The intervals resampled days independently, while the daily score differences are serially dependent (crypto, lags 1 to 3: 0.17, 0.10, 0.08); a 10-day block widened one interval by 29%. No count of comparisons stood beside the verdicts.

**Built.** `vs_baselines` (better only above uniform and the frequencies), `frequency_below_uniform`, a circular moving-block bootstrap sized by the cadence (crypto and shares 10 days, the week games 4, the month games 2) and `comparisons` with the chance count. On an AR(1) test (φ 0.3) the block intervals cover 92.3% against 84.7% for independent days.

**Series break.** Every interval is wider from the next Sunday's report, so verdicts and the weekly readings can move for reasons of method. The tile changes at once on stored reports: production reads 2 of 4 instead of 3 of 4.

### The combination control holds lottery sets to fair draws

*Pages: [scoring](scoring.md), [roadmap](roadmap.md)*

**Found.** The control moved each real result to another day. That keeps every draw in the record, so a frequency edge scored the same under every shuffle: a row always playing 1-6, against draws favouring 1-6 two to one, averaged 1.345 hits against a fair 0.800 and still read p 0.56.

**Built.** `Helpers._combination_fair_scores`: each of 100 replicates draws a fresh fair result per day under the game's rules and scores the stored tickets against it. The same case reads p 0.01. On fair records p stays about uniform: p ≤ 0.06 in 5.2% of 400 Lotto records, 7.3% of 150 Keno, 6.0% of 150 Pick3 and 4.7% of 150 Joker+ records. The market games keep the shuffled control. Runtime on production's record: 18.8 s against 18.1 s.

**Series break.** The combination p-value of every lottery game, on production's record: Lotto 0.05 → 0.059, EuroMillions 0.347 → 0.257, EuroDreams 0.653 → 0.416, Vikinglotto 0.871 → 0.693, Keno 0.198 → 0.178; Pick3 and Joker+ unchanged. Until the next daily report the stored control reads *timing only* (the market cards too, for that run) and Home shows no combination p.

### Readings made before 21 December 2026

*Pages: [research](research.md), [scoring](scoring.md)*

**Decided.** A reading of a row or control changed on this date describes the method it had then. It is no evidence about the method now under that name:

- *No combination clears its shuffled control* (14 September 2026) tested timing only, not a frequency edge, and is no randomness result.
- Every reading of `MarkovBayesian Model` and `MarkovBayesianEnhanched Model` (Vikinglotto's MarkovBayesian above its band, the Keno MarkovBayesian row followed by the chance test, their places in rankings and standings) is about the "smallest numbers of the last draw plus successors" heuristic, and about a chain that kept no transition on Lotto, EuroDreams and Vikinglotto.
- The Pick3 and Joker+ Markov rows were mostly the column frequencies, with a pruned chain; the LaplaceMonteCarlo and PoissonMarkov readings come from the old fits.
- QuantumMetaLearner and ClassicalSVM readings come from libsvm's probability ranking (flat or inverted on Keno, Pick3 and part of Joker+), their trainer reports from days the tuner selected on.
- The market rows' credit beyond the frequencies on sharesweek, and every market verdict read on intervals over independent days.
- Deep-learning hits on the set games, and the Keno deep-learning sub-selections' profit.

**What the first production run on this code does.**

- The daily runs serve the changed rows at once: QuantumMetaLearner and ClassicalSVM in decision order from their stored artifacts, the new statistical rows and the new deep-learning decode. VikingLotto's deep-learning rows and the GNN on the positional games train fresh once. The RL policies are stamped at their next save. The next daily report rewrites the combination control, and the backtest record simulates its random months once more.
- The weekly chain recollects every meta-learner score table (format 3) and refits the meta-learners, and the Keno sub-selection step gets its out-of-sample copies. The statistical and quantum tuners' studies hold trials scored on the old methods; their gates re-score the served values with the new code.
- The Sunday controls read wider market intervals and the changed Q2 scorer.

## 20 December 2026

### Deep-learning rows without validation draws are checked on their training draws

*Page: [models](models.md)*

**Found.** Since 15 December a row with validation share 0 carried a bare `unchecked`, so nothing said whether it reads its input. Pick3's UnifiedLstmTcn row runs at 0 (window 60), and its tickets since then are 672, 754, 192, 603 and 504. Its training targets are the 3,547 draws of the ten years to 19 December 2026, after the first window. Their per-position most frequent digits are 5, 0 and 4, with top-two gaps of 8, 4 and 19 draws. The served digits trail the counts digits by:

- 8/25/37 draws (672);
- 53/32/0 (754);
- 30/4/37 (192);
- 8/0/28 (603);
- 0/0/0 (504).

At this size the difference between two digits' counts has a standard error of about 27 draws.

**Decided.** Such a row is read on all its training windows. In-sample evidence can never show learning, so the verdict there is `counts-only` (on its training draws) or `unchecked`, never `learns`. It comes from the loss alone: `counts-only` when the row's loss on those windows is not below the training frequencies' loss on them.

A first version read the newest 1,000 windows. It also called a row `counts-only` for the same ticket on 95% of the windows, or for an output within two standard errors of the frequencies. Review showed that all three called rows with a real signal counts-only. The bar of 1,000 windows' own frequencies sat (K − 1)/2,000 nats per position below the training frequencies. A skewed game's argmax need not move while its probabilities do. So the ticket and the distance are now facts beside the verdict (`inputBlind`, `near`).

A `counts-only` here is no proof that the row has nothing to read: a weak signal below about (K − 1)/2n nats per position can still read so (see the page). The label keeps its three verdicts and gains `basis` and a small `training` block. A check that fails gives `unchecked`, so no older verdict stays on the row. The deep-learning tuner does not read these numbers.

**Built.**

- `check_training` in `src/LearningCheck.py`, read in blocks of 1,024 windows. All seven deep-learning row classes call it with their training windows, the served output and the value of class 0.
- `day_excess` refuses a training label and `day_verdict` marks it, both in `src/DeepLearningTuning.py`.
- `admin.js` passes the basis, the two facts and per-position lists of up to 32 positions.
- The Models page tags such a row *no better than the frequencies on its training draws*, or *not checked: trains on every draw*. It marks the row *(training draws)* in the compact top-5 line and counts it apart from the validation-checked rows in the drawer.
- The tag's title gives the loss rule and the facts, the counts ticket, the served ticket with its gap in draws (the *per-position argmax* on the number games), the agreement and the distance.

**Checked.**

- Simulation with a real signal of known strength, newest 1,000 windows against all windows. Pick3 sizes: `counts-only` in 58 of 60 runs → 15 of 60 at ρ 0.02, and 35 → 1 at ρ 0.03. Keno-like sizes: 20 of 20 → 9 of 20 at ρ 0.02, and 20 → 0 at ρ 0.03.
- A skewed five-value game with a real signal and a constant argmax read `counts-only` and now reads `unchecked`.
- On Pick3's production history at window 60, an output equal to the frequencies reads `counts-only` with both facts, top-two gaps 8, 4 and 19 of 3,547 draws.
- A small LSTM on CPU at Keno's whole-history size (6,334 windows, 20 positions, 70 values) took 0.9 s and 25 to 50 MB for the check. In one piece the check alone held about 400 MB.
- Self-checks cover the edges: 5·10⁻⁴ nats below the bar, the same ticket on exactly 95% of the windows, the direction of the KL divergence, and the agreement worked out by hand.
- Each piece of the check was broken in a copy, 33 times: 32 broke a self-check, and the one left changes nothing. Of 15 such changes to `admin.js`, the tests caught all 15.

**Not done.** The production row's own label waits for its next run on the deployed code. The Backtests page still hides the verdict column for a backtest without scored draws, which includes every backtest at share 0. The Models page was not looked at in a browser.

### The eight missing draws of 31 December are added

*Page: [operations](operations.md)*

**Decided.** The eight draws found missing on 19 December are added to production's year files.

**Done.** With the hand tool, one call per draw, a dry run first, while no job ran (04:52, between the weekly chain and the lottery run of 06:00): 31 December 2024 for EuroMillions, Joker+, Keno and Pick3; 31 December 2025 for Lotto, Vikinglotto, Keno and Pick3.

**Checked.** Each of the eight files is its former bytes plus one row under the header. The EuroMillions prize table of 31 December 2024 is stored with it; those of Lotto and Vikinglotto for 31 December 2025 were already held. No stored backtest carried a data fingerprint, so none lost its "Run again".

**Not checked.** The effect on the tuners' caches and on the weekly control series: six games have one more draw in their history from this date on, Keno and Pick3 two.

### Cached score tables carry their dates

*Pages: [research](research.md), [tuning](tuning.md)*

**Found.** A cached meta-learner score table held each row's position in the history and no date; its readers dated a row by that position in the history as loaded at reading time. The eight draws added on this date sit in the middle of the histories, so in the feature control, which accepts a table up to seven draws behind, every cached row after one was dated a draw early and the lockbox days moved by one or two draws (EuroMillions: the lockbox draw of 2 December 2025 entered the fits). A table of equal draw count with other content passed the check of the trainer and the quantum tuner.

**Decided.** A table stores the day of every draw of the history it was collected on (`history_dates`); the format number stays 2. The feature control places the rows by date before the lockbox split, counts inserted draws in its tolerance like appended ones, and refuses a table whose history holds a date the file no longer has. The trainer and the quantum tuner also recollect a table of equal count with other dates. A table without dates is read as before, and the feature control says that its rows are dated by position. Its *behind the data file … accepted* line is printed once every check has passed.

**Built.** `iso_day`, `iso_days` and `place_history` in `src/Lockbox.py`; `dates` in `save_meta_score_table` and `load_meta_score_table`; the record fields `inserted_before` and `rows_dated_by`; self-checks of `TrainMetaLearner.py`, `HyperoptQuantum.py` (the table part) and `IrrelevantFeatureControl.py`, now in the test chain.

**Checked.** The former and the new reader agree on every read of a table without dates (17,280 reads; on copies of production's eleven tables, 6,336). On dated copies of production's tables with the two 31 December draws taken out of the collected history, every row lands on its own date: the lockbox withholds 7 rows by date against 9 by position (Keno, Pick3, Joker+, crypto), 25 against 26 (Lotto). The dates add 0.3% to 10.7% to a table (Pick3: 103 KB).

**Not done.** The tables collected on 19 and 20 December carry no dates. This Sunday's feature-control reading was made on them, by position; the next weekly chain writes dated tables.

### Run again on a backtest without a data fingerprint

*Page: [tuning](tuning.md#run-again)*

**Found.** Records written before 18 December hold no fingerprint of their training data; in production ten deep-learning backtests on Pick3 can be run again. A repeat of one would run unchecked and be shown as a repeat on the same data, although two draws were added to the middle of Pick3's history on this date; no repeat has run in production yet. Several repeats asked at once all ran unchecked, and runs with different fingerprints were counted together.

**Decided.** Such a side is repeated once, unchecked, and *Run again* takes no other request on it until that repeat has finished; its fingerprint is then the group's, marked as taken at that repeat. A finished run whose fingerprint differs from its group's is left out as `other data`. The page and the backtest guide say when a group's first run has no fingerprint.

**Built.** In `backtests.js`: `noFingerprint` on a record, its group and the comparison, the two refusals, `replay.dataSha256From`, the reason `other data`. In `RunBacktest.py`: `result.dataChecked` false on an unchecked repeat. In `src/BacktestPin.py`: the words of a mismatch against a fingerprint taken at a repeat. In `backtestGuide.js`: `dataNotChecked` on a group's line. On the Backtests page: the lines and the grey chip.

**Checked.** `node test/backtests.test.js` and `node test/backtestGuide.test.js`, `python3 -m src.BacktestPin`, the web type check. On a copy of production's records ten carry the new word and nothing else changes; for first runs with a fingerprint the server answers and writes as before.

**Not done.** No repeat ran on the GPU worker with this code, and the page was not seen in a browser.

### The fetch blocks under test, and a folder with only an empty year file

*Page: [operations](operations.md)*

**Found.** The fetch blocks of `Predictor.py` and the three tuners were under no test. A folder whose only year file had 0 bytes was a failed fetch on every run until the file was removed by hand. `wget` never writes over a file: beside an existing file it saves the export as `<file>.1`. A year file of white space only was read as a header of one field, so every fetched row was refused.

**Decided.** The blocks are two functions in `src/DataFetcher.py`, which the entry points call. A year file of 0 bytes or white space only counts as missing. In the daily run a folder with nothing else downloads the export of the current year: the empty file is set aside for the download and put back when no export arrives, so the run still ends with status 74. A file set aside by a run that was stopped is put back by the next one. The tuners download nothing. `update_game` never invents a header.

**Built.** `daily_fetch`, `tuner_fetch`, `year_files_with_header`; small checks in the self-check, each on a folder of its own, and a reading of the four entry points that fails when one fetches by itself again; `*.csv.empty` and `*.csv.[0-9]*` in `.gitignore`. The hand tool's notes for a row older than the newest stored draw name the tickets already made and the cached score tables.

**Checked.** Each block as it stood against the new function over 22 folder cases: printed lines, files, requests, the asked and failed lists and exceptions are identical outside the new rule. The real `wget` against a local server: an empty file is replaced by the export, and put back when the server has none. A stop during the download (SIGTERM) followed by a run: the file is put back and the game is asked and failed. Every year file of both checkouts holds a header line and is read as before.

**Not done.** A folder without any year file whose export does not arrive is still not counted as asked. A run killed while `wget` writes can leave a half-written year file. The lottery's server was not contacted.

### A newest draw of 29 February, a test of adoption after a restart, rotated logs

*Pages: [models](models.md), [operations](operations.md)*

**Found.** The loader's window of years (`Helpers.load_data`, `years_back`) raised `ValueError` for a newest draw of 29 February and a target year without one; the first case is 29 February 2028 with the served 10 years. The adoption of a local job after a server restart had no test, and `test/jobs.test.js` failed when the shell held `SCHEDULER=on` or `off`. Rotated job logs (`log/<job>.log.1`) were committed and pushed by the jobs at every rotation, sixteen times since 22 September; `.gitignore` covered `*.log` only.

**Decided.** The loader uses the rule of `src/MarketData.years_back`: 28 February when the year has no 29th. New rotated logs are not added to git. The six already tracked stay tracked until they are untracked on production itself, while no job runs: untracking them from development would delete them from production's disk at its next pull.

**Built.** The fallback and its self-check in `src/Helpers.py`; in `test/jobs.test.js` checks of a restart (a live run that carries its run id is adopted, a recycled PID is not, a run that ended meanwhile is closed with its exit code, a run that is gone is recorded as such) and its own scheduler mode; `*.log.[0-9]*` in `.gitignore`; the DL360's foundation libraries in [operations](operations.md) (TimesFM is added only before a game switches its column on); the header of `data/links_to_data.md`.

**Checked.** The loader before and after on every newest date from 2019 to 2032 with 1, 3, 4 and 10 years: identical except the 12 loads dated 29 February, where the old code raised. `test/jobs.test.js` passes with `SCHEDULER` on, off, dry and unset, and leaves no process or folder behind.

**Not done.** No predictor or tuner run on a history that ends on 29 February.

## 19 December 2026

### The last draws of a year reach its file

*Page: [operations](operations.md)*

**Found.**

- The daily run and the three tuners each fetched only when the current year's file existed, started at that file's newest row and wrote every fetched draw into that file. After a year turned nothing was asked of the API until a file of the new year existed, and the draw of 31 December was never asked for.
- Eight draws are missing, the same in development and production, and nothing else in the 126 year files: 31 December 2024 for EuroMillions, Joker+, Keno and Pick3; 31 December 2025 for Lotto, Vikinglotto, Keno and Pick3.
- The turn to 2025: the year files were downloads of the lottery's export. The 2024 files were last downloaded on 29 December 2024 (EuroMillions) or added on 3 January 2025 (Joker+, Keno, Pick3), without their last draw. Nothing went back to a finished year.
- The turn to 2026: the run of 31 December 2025 fetched up to 30 December. No draw reached the files from then until 15 January 2026, when the export of 2026 was downloaded. The Keno and Pick3 tickets made for 31 December 2025 were scored against the draw of 1 January.
- Whole rows were compared, so a date was written twice when the stored row carried the export's long date: EuroMillions 2025-06-10 and 2026-01-13, removed on 27 August 2026.
- The start-date fix of 18 December alone would have put up to 30 December rows into a header-only file of the new year.
- `python3 src/DataFetcher.py` without arguments dry-ran Keno and left a file of 0 bytes behind when the current year's file was missing.

**Decided.**

- One writer for the four, `DataFetcher.update_game`. The start is the newest row of the game's whole folder at 00:00 UTC. Each draw goes to the file of its own year. A date is written once. A new year's file is made on its first draw. Only a file that gains a row is written. The export is downloaded only for a folder without any year file.
- The eight missing rows are not added. An older row changes the fingerprint of the deep-learning backtests pinned on or after its date and gets no day file; adding them is a separate decision. The API still serves all eight (asked on this date, nothing written).

**Built.**

- `update_game`, `year_files` and the one table of game names in `src/DataFetcher.py`; `getLatestData` and `calculate_start_date` are removed. `Predictor.py`, `HyperoptBoost.py`, `HyperoptStatistics.py` and `HyperoptDeepLearning.py` call it in place of their own blocks.
- A game counts as asked whether or not a file of the current year exists, so a failed API ends the job with status 74 after a year turn too.
- A span of more than 45 days is asked in windows of 45 days; a row with another number of fields than its file's header is refused; a draw dated outside the days asked is left out.
- The hand tool: `python3 src/DataFetcher.py <game> [--since] [--until] [--write]`, a dry run unless `--write`.

**Checked.**

- The self-check of `src.DataFetcher`, on synthetic folders with the API stubbed: the year turn, a header-only, an empty and a missing new-year file, the long date, other numbers, a short row, three windows for 100 days, a row inserted by hand, a dry run, a failed fetch and a failed write, and the same result under `TZ=UTC` and `TZ=Europe/Brussels`. Each of 21 deliberate faults in the code makes it fail.
- On copies of the 252 year files of both checkouts (50,848 rows): an answer without a new draw leaves every file untouched; a simulated turn puts 31 December on top of the 2026 file and 1 January in a new 2027 file with the 2026 header, every other byte unchanged.
- The Keno answers saved on this date add 31 December 2024 and 2025 to the copies and nothing else; the rows made from them are the rows the old code made.
- Against the live API, as dry runs of the hand tool in development (nothing written): an ordinary Keno fetch gives the row of 18 December that production holds, and each of the eight missing draws is answered with one row of the right number of fields.

**Review.** Three reviews, each finding reproduced by a second reader; all were minor and four changed the code:

- The folder was read before the fetch and written from that reading, so a row another run wrote meanwhile was lost. It is read again once the answer is in.
- A draw in the answer was written whatever its date: an older one in an ordinary run, or one dated after now, from which every later run would have started. A draw outside the days asked is left out.
- By hand, `--since` after the newest row wrote rows beyond a gap that no later run fills. It is asked from the newest row on.
- The hand tool's note on backtest fingerprints read as a fact on a dry run.
- Six rules were not held by a test (a date stored in another year's file, the header of a new file, its line ending, a header without one, the field count of the row's own file, the clock of the call); each has its case now, and each of 12 further faults makes the self-check fail.

**Not done.** A refused row, and a draw that becomes payable after a newer one is written, stay missing until they are asked for by hand. The page of 62 draws is not paged. A folder whose only year file has 0 bytes fails its fetch until the file is removed by hand. The fetch blocks of the four entry points are not under a test of the chain; they were run as extracted text with the API stubbed.

**Not checked.** A write against the live API, the four entry points as a real run, an answer of more than 62 draws, when the draw of 31 December becomes payable, the worker machines.

**Before 1 January 2027.** This and `src/YearFiles.py` went live together on this date at 23:02, ahead of that morning's run: the first draw of 2027 makes a one-row file, which the readers before this build dropped for every game with a column cut off. Once a row of 2027 is stored, the draws of 31 December 2026 are asked for by hand only.

## 18 December 2026

### Explanations go behind the "?" again: Backtests and Hyperopts

*Pages: [operations](operations.md), [tuning](tuning.md)*

**Found.**

- The rule of 13 October (data in view, prose behind a "?") was not followed by the pages added since November. The Backtests page opened with about 165 words of explanation and carried up to 90 more in each row; the Hyperopts page about 240, and its start dialog up to 480.
- The "?" itself had gaps: it looked like a button only inside a card head, it did not close on Escape, and it could not sit beside a page title, a drawer section, a dialog title or a field.
- About 30 explanations on other pages exist only as hover text, which a phone and a keyboard cannot reach. They are not changed yet.

**Decided.**

- One shared component for every "?". It opens in place under its line, starts folded, and closes on a second press or on Escape; inside a drawer or a dialog Escape folds the help first.
- The pages are cleaned one at a time, the ones with the most text in view first. This entry covers Backtests and Hyperopts.
- A row holds chips and one result line; sentences move to the drawer or behind the "?". Row actions are buttons. A caveat stays on the line of its number.

**Built.**

- `web/src/components/Help.tsx`, with a `help` on the page head, the drawer section, the dialog and a field label.
- The Backtests page: about 11 words above the list and about 19 in a row; the start and guide dialogs with their explanation behind the "?".
- The Hyperopts page: about 31 words above the list; the start dialog about 125, with a "?" per field; the gate's three scores as labelled figures in the drawer.
- Both lists head their time column *Requested*: it is the time of the request.

**Not checked.** No page of this entry was seen in a browser before it was handed over; the checks are the type check and renders outside a browser.

### A deep-learning backtest can be run again

*Page: [tuning](tuning.md)*

**Found.**

- A deep-learning retrain starts from a random initialisation and trains against the clock, so two runs of the same values on the same draws differ. One run each of a try and of its reference cannot tell that chance from a difference.
- A record held only the number of draws. After the next draw a second run walked other draws.
- A second try reused the one finished reference, so that run's own chance sat in every difference.
- The statistical, market and boosting rows are seeded: a repeat gives the same number.

**Decided.**

- *Run again* is for the deep-learning rows only, from a finished run, 1 to 5 runs in one request.
- A repeat walks the same draws (a pin on the newest draw of the first run, with a fingerprint of the data up to it) with the same values (those the first run recorded).
- The reference is repeated as often as the try by default, the two alternating in the queue.
- The runs form a group with the mean and the standard error between runs. The try is read against the served values pooled, not paired.
- A difference gets one of three words: *above its bar*, *below its bar: not shown*, *too few runs to tell* (under three runs a side). The words "no difference" are not used: a handful of runs proves neither a difference nor its absence.

**Built.** `src/BacktestPin.py`; the replay and the pin in `RunBacktest.py`; the second form of the start request, the groups and the pooled comparison in `backtests.js`; the list, the dialog and the *Repeats* section of the Backtests page; a group as one line in the language-model guide's prompt.

**Found in review.** The first version set the bar at the degrees of freedom of two equal sides. Simulated without a true difference, it was cleared in 9% of cases with 5 runs against 2, and in 19% when the two sides also differed in spread. The bar now uses the Welch-Satterthwaite degrees of freedom, rounded down, and the verdict waits for three runs a side: *above its bar* then shows in 2.5 to 5.5% of such cases.

**Not checked.** No repeat has run on the GPU worker: the pin, the replay and the fingerprint are checked on copies of the production data and records with the training itself left out.

### Roadmap item 18, and a read of AI-Trader

*Pages: [roadmap](roadmap.md), [models](models.md)*

**Found.**

- Amazon's Chronos-3 (4 December 2026) and Mistral's Timestral (15 October 2026) both exist with open weights that run locally; the facts on the roadmap page were checked twice against the publishers' pages. Their benchmark figures are the publishers' own.
- The repository HKUDS/AI-Trader, read on this date, is the source of a hosted paper-trading venue that outside agents connect to. It holds no forecasting model and no validated method, and its leaderboard has no baseline.

**Decided.**

- Item 18: the two models as two more foundation rows, feature columns off by default, weights fetched beforehand under the limit of the line. Built when its turn comes.
- From AI-Trader two ideas are kept as notes (`inspiration/ai_trader_notes.md`): a prediction market's implied probability as a benchmark for the crypto day game, and drawdown beside return on the paper trader's record. No code is taken, and no agent of this project is connected to that service.

### A year file with one row, or with none

*Page: [models](models.md)*

**Found.**

- The four readers of a game's year files (`src/Helpers.py`) lost a file that holds exactly one row whenever columns are cut off: Lotto, and the main numbers of EuroMillions, EuroDreams, Vikinglotto and Joker+. That is the state of a new year between its first and its second draw. The newest draw was scored and shown, and the statistical, foundation, baseline and boosting rows, and Lotto's deep-learning rows, predicted from a history without it.
- A file with only its header raised inside the one reader that lists the draws: the files listed after it were not read, so the "latest" draw could be an older one, or none.
- The fetcher's start date read the second line of the file and raised on a header alone, before the fetch that would have filled the file.
- Both file states are in the repository's history of January 2025: a header-only EuroMillions file on 2 January, one-row files for Lotto, EuroDreams and Vikinglotto on 4 January. January 2026 shows neither, for another reason: no 2026 file existed until 15 January, so every draw of 1 to 14 January was missing until that day.
- Not fixed here: the last draws of a year never reach its file. The files hold no row for 31 December 2025 (Keno, Pick3, Lotto, Vikinglotto) nor for 31 December 2024 (Keno, Pick3, EuroMillions, Joker+): after the year turns, only the new year's file is filled.

**Decided.** One shared reader: a one-row file is one row, a file without rows is skipped with one line, a file that cannot be read costs that file and never the folder. Files with two or more rows are read by the same call as before.

**Fixed.** `src/YearFiles.py`, used by the four readers; the fetcher's start date takes a header-only file as an empty one; a self-check in the test chain.

**Checked.** Old against new on the 13 game folders of development and production data, 1,860 calls: no difference. On copies with a one-row 2027 file the row is the newest row for every column cut in use, where the old readers gave 1,587 of 1,588 Lotto rows; a header-only file changes nothing. A second, independent comparison agrees.

**Not checked.** What the lottery's file store serves on 1 January 2027, and the worker machines.

### Foundation rows: every game on Parameters, and no call to the hub

*Pages: [models](models.md), [operations](operations.md)*

**Found.**

- Parameters presented the switches of `Chronos Model` and `TimesFM Model` as market games only, while the day files of all 13 games carry both rows. On a lottery game the server refused the switch; no game's page showed a card for the rows.
- The two worker scripts loaded their model by name, with no revision and no offline mode: every start asked the Hugging Face hub (176 and 32 connections a start), and a changed weight file would have been downloaded without a limit inside a nightly run.

**Decided.**

- The workers load from the local cache only. One switch allows the network (`FOUNDATION_ALLOW_DOWNLOAD=1`); no scheduled run sets it.
- Each worker prefers a pinned revision and falls back to what the cache holds, with one line that names the revision loaded. Weights that are absent give one clear line and no row; nothing is downloaded.
- Weights are fetched beforehand, by hand, at 950 kB/s ([models](models.md), *Fetching the weights*).

**Fixed.** Cards for both rows on every game, with a switch that can be set, and help texts for the five foundation settings; the two worker scripts and `src/FoundationModel.py`; the pointers that still named the README.

**Checked.** With the network cut, both models load and give forecasts identical to the unmodified scripts in every variant (pinned, an older snapshot, a revision that is not cached, no warm start); no network connection is opened; an empty cache fails in a tenth of a second with its one line.

**Not checked.** A real download; which snapshot the CPU worker's cache holds (without one, its Chronos column is collected as zeros, with one log line, where it used to download); the Parameters page in a browser.

## 17 December 2026

### A backtest without a loss score is read on its tickets

**Found.**

- Two pick3 backtests of 15 December (a try and its reference, both at validation share 0) were missing from the Backtests list. Without a scored draw the tuner's score is minus infinity, which was written in a form that is not JSON: the server could not read the two records.
- Once readable, the two showed *no score* and *no comparison with served*: the reference was compared on the loss alone, and neither run has one.
- A deep-learning record held one total for its tickets and nothing per draw. That total, the tuner's, sets each retrain's ticket against the draw after the one it was made for: the retrain of a draw is fitted on the draws before it, and its ticket is then linked to the next day's file.

**Fixed.** A record never holds a number that is not finite, and the two existing records are read with that value as empty.

**Decided.**

- Without a loss score the page shows the tickets' profit, or the numbers matched, in its place.
- A try is compared with its reference on the tickets as well: per draw with a standard error, and on the totals for records without figures per draw.
- A ticket is set against the draw it was made for, in the record and in the tuner's own total (next entry).
- The numbers matched are counted on the History card's scale, a repeated number once, so that what fair draws give the same tickets is exact.

**Built.**

- `src/BacktestBook.py`: per draw the ticket, the drawn numbers, the numbers matched of the numbers played and the profit; over the run the totals, the count fair draws give and the exact chance of at least as many.
- The list, the drawer and the per-draw table of the Backtests page; the comparison with the served values on the tickets; the same figures in the language-model guide's prompt ([tuning](tuning.md)).

**Read as.** The two runs of 15 December: profit -29 EUR (dropout 0.3) against -113 EUR (served, 0.25) over 29 draws, 26 against 29 different tickets in 30 draws. These are the tuner's totals, each ticket against the draw after its own; the figures on a ticket's own draw do not exist for these two records. A pick3 ticket stakes 4 EUR a draw and a box prize is 80 EUR, so the 84 EUR between them is about one prize. No difference per draw can be given for these two records.

### A rebuilt day is fitted through its own draw

**Found.**

- A live run fits a day's rows on every draw, the day's own included, and stores the result as the ticket for the next draw. A rebuild (a gap recovery, a game's first build, `-r`) fitted day by day on the draws before that day and stored the result in the same place: a rebuilt day's ticket for the next draw was one draw older than a live one. No draw leaked; the ticket was stale. The rule dates from 2025.
- The stored files show it. On six rebuilt days that follow a live one, all three boosting rows are the live day's rows again (pick3 29 August, 5 September and 29 October, keno 5 September, Joker+ and crypto 29 October); on keno 29 August and 29 October two of the three are. Where the boosting values were tuned again between the live day and the rebuild (8 September) nothing repeats. On the six market games the baseline row recomputed from the draws matches "through the day before" on 29 of 29 decisive rebuilt days and "through the day" on 6 of 6 decisive live days.
- After a rebuild the next ticket is played on the newest rebuilt day's file. The tickets played on 31 October (keno, pick3, Joker+, crypto) were fitted through 29 October; the shares ticket of 2 November through 29 October; the share-week ticket for the week ending 6 November through the week ending 23 October; both month games' November tickets, made on 18 and 19 November, through September. All count as live draws: a ticket is live when it was saved before the close, whatever it was fitted on.
- Share of stored draws whose ticket came from a rebuilt day, for the readers that take every stored day (the all-draws History figures, the ensemble tuner, the RL rows): 21% to 31% on the lottery games and crypto, 48% on shares, 78% and 86% on the two week games, every draw with a ticket on the two month games (31 of 31). Before August 2026 the lottery figures rest on which days were committed together, not on a row that can be recomputed.
- The deep-learning tuner totalled its tickets with the same lag: each retrain's ticket was linked into the next day's file before the total was taken.

**Decided.**

- A rebuilt day is fitted as a live run of that day: on the draws up to and including its own.
- The stored days of the past stay as they are. A second rebuild would not give them back: it runs with today's values, weights and artifacts, and it would turn market days that are live into back-built ones.
- The foundation rows stay rows of a live day.
- The tuner's total sets each ticket against its own draw, as the backtest record does.

**Fixed.**

- `src/RebuildWindow.py`: what a rebuilt day may see. Both rebuild steps take it from there; the RL rows read the stored days up to and including the rebuilt day's own, whose played tickets are linked from the day before first, and a day that follows a rebuilt one is linked to it as soon as that one is finished ([models](models.md), History rebuild).
- Every day file records `fittedThrough`, the newest draw its rows were fitted on.
- `HyperoptDeepLearning.py` totals a trial's tickets with `BacktestBook.unit_total`; a trial, a gate record and a backtest record on this pairing carry `hits_pairing`, as reported by the code that made the total ([tuning](tuning.md)).

**Checked.** Three days of pick3 rebuilt in a copy of the code, without the deep-learning rows: every statistical row of each day read the draws up to that day's own, the RL row was shown the days up to its own, and the newest day's three boosting tickets are those of a live fit. Under the rule until today they were the tickets of the day before.

**Series break.**

- Rebuilt days. A day rebuilt from here on is fitted through its own draw; one rebuilt before was fitted through the draw before. `fittedThrough` tells them apart; a file without it is older than the field.
- The deep-learning tuner's `hits`. From here on they are N tickets over N draws, each on its own draw; before, N - 1 tickets, each on the draw after its own. Trials and gate records written before carry no `hits_pairing`. A figure from before and one from after are not compared. No decision changes: the score, the pruner, the gate and the variety rule never read this figure.

### The size check of the market workbench grows with the record

**Found.** The test chain stopped on 16 December: production's crypto workbench answer had reached 61,527 bytes against a flat 60 KB (61,440 bytes). Nothing was wrong with it. The answer draws every day of the record (the followed plan, the accuracy, the guarded weeks) and grows by about 135 bytes a day; the books and instrument pages grow by 145 to 295.

**Decided.** The check is there to catch raw records leaking into an answer, not to cap a record that grows by design. For the market workbench pages it is 40 KB and 320 bytes for every day file the market holds.

**Not changed.** The answers themselves. Sending the models table and the day table as rows of columns would take about 13 KB off the workbench answer; the orders pages of the workbench are not measured by the test; the largest is about 71,000 bytes.

## 15 December 2026

### The validation share of a deep-learning row is a setting

**Decided.**

- The share of the newest draws a deep-learning row holds back from training is a setting per row and game, from 0 to 0.5. 0 trains on every draw. The higher chance of overfitting is accepted for the flexibility.
- Without validation draws, training follows the loss on the training draws under the same patience rules.
- The deep-learning tuner keeps 0.2: its score needs the validation windows.

**Found.** Only the seven deep-learning rows hold draws back for good. The boosting and statistical rows train on all their history, and the meta-learner and quantum rows are refitted on the full window after their holdout is scored.

**Built.**

- `src/ValidationSplit.py`: the split, used by the seven row classes; 0.2 splits to the draw as before.
- The setting on Parameters (shown as not set until a manual value is given) and in a try-settings backtest ([models](models.md), [tuning](tuning.md)).
- A row without validation draws reads *not checked: trains on every draw* on the Models page instead of keeping its older verdict.
- A backtest of such a row has no score and says why.

## 14 December 2026

### A local model answers, and the LLM manager

**Decided.**

- A local model on the DL360 can answer the prompt for the deep-learning tries, next to a model of the administrator's choice. Slow is accepted: the question runs in the background.
- The model files live on the share, not on the DL360's own disk, which is full.
- Downloads from Hugging Face run on the GPU worker, which is always on, one at a time at 950 kB/s.
- The first local models are the ones the Council rows already use. The Council's services and their list on the DL360 are left as they are.

**Built.**

- *Who answers* in *Ask a language model*: a local model is asked in the background, the wait is shown, the proposals arrive checked ([tuning](tuning.md)).
- *LLM manager* in the sidebar: the models that answer, the files on the share, search and download from Hugging Face.
- `worker/power.sh busy`: the server tells the DL360 that work goes on while a model answers.
- *Delete* on a file in *Files on the share*: behind a confirmation, a split file's parts together, refused while a download runs or a program has the file open.
- A second llama.cpp server on the DL360 for the guide's models (`llama@guide`, port 8097), from a newer build in a folder of its own. The LLM manager reads both servers and asks a model on the one that lists it.

**Found.**

- The first download from Hugging Face (a 35B model, three files, 62 GB) took 18 hours at the limit and is whole on the share.
- The row council's llama.cpp build, from September, does not load the 35B model downloaded today (its tokenizer is unknown to it). A current build does. The council's build is left as it is.
- From a cold start the new model answers the pick3 prompt in 12 minutes on the DL360: 6 to load 60 GB from the share, 4 to read the prompt, 2 to write three proposals. All three pass the check.
- The model's separate draft file loads, but does not make the answer faster on a CPU. It is not used.

**Decided.** A download only stores a file. Serving is a step of its own on the LLM manager page, and the page shows which file each served model runs.

**Built.** *Serve* on a file and *Stop serving* on a model. The list of served models is a file on the share, so it can change while the DL360 is off; the DL360's server reads it when it starts and is restarted at once when it is on.

## 13 December 2026

### Proposals from a language model for the deep-learning tries

**Found.** Tuning a deep-learning row with Optuna costs hours of retrains a trial, and the search needs many trials before it steers. The pick3 tries of this week were chosen by hand with the advice of a language model, a few runs at a time; every figure had to be retyped into the model and every value back into the form.

**Decided.**

- A language model proposes the next tries of a deep-learning row; the tries themselves and their reading against the served values stay as they are.
- Step 1 calls no model from the server: the page builds the prompt and reads the pasted answer. A local model as proposer, and a page to manage local models, come after it.
- The answer is data: only its proposals are read, each checked as a try is, and nothing is queued before the administrator ticks it.

**Built.** *Ask a language model* on the Backtests page: the prompt, the check of the answer, the queue of the ticked proposals with one shared reference, the proposal's reason on the try's record ([tuning](tuning.md)).

## 12 December 2026

### Deep-learning backtests: any number of draws, and a reference for a try

**Found.** A deep-learning backtest was limited to 30 draws, and a try could only be set beside the gate's score, which is on another window and often on another aim. Thirty draws separate little: five tries of one row on pick3 all ended within 0.0015 of the counts.

**Decided.**

- No draw limit of its own for the deep-learning rows: the limit of every row, 1000. About four minutes a draw.
- A try is read against a backtest of the served values over the same draws, its reference. When none stands for today's data and served values, one is queued in front of the try.
- The reference is a whole run of the same length. A draw's retrain starts from the weights of the draw before it in the same run, so parts of another run are not the same draws.

**Built.** The reference on the try's record, the difference per draw with its standard error in the list and the drawer, the served values' score per draw beside the try's ([tuning](tuning.md)).

## 8 December 2026

### The Backtests page: one reading per result

**Found.** Five things on the page pointed in different directions for a deep-learning backtest:

- the ticket variety was on the record but not on the page: a GNN backtest on pick3 that gave one ticket for all 20 draws showed only a score just above 0;
- a gate score on another scale (a variety gate, or another window size) stood under the backtest's score with the words "not comparable";
- "−72 hits on 19 tickets" was the tickets' profit in euro: on keno, pick3 and Joker+ the tuner's hits figure is profit;
- "with 12 manual" counted the manual values of every row of the game, also those the backtested row never reads;
- the score read "above 0 = better" and the per-draw table "below 0 = better".

**Fixed.** The list and the drawer show the tickets (how many different ones, the share on the most common one, *input-blind*); a gate score appears only when it is comparable; the euro figure is called profit; a backtest lists only its row's own manual values; the per-draw table shows the score with the same sign, and each draw's share of same tickets ([tuning](tuning.md)).

### The DL360 "still on" note was a false alarm

**Found.** On 8 December at 02:46 UTC the server noted that the DL360 was still on and idle for 324 minutes. The machine's own journal shows it switched itself off at 02:24 UTC, eight minutes after the last Sunday job ended. The look at its power had answered with the reading the Jobs & services page asked for five hours earlier.

**Fixed.** The look waits for a new reading. When the iLO gives no answer, it looks again later instead of reporting ([operations](operations.md)).

## 7 December 2026

### Null controls: one boosting fit per seven days

**Found.** The monthly null controls spent about 26 hours on keno alone on the worker: 4.3 hours for each of its six control histories. One row caused it. Keno's XGBoost row fits 70 classifiers, and a fit for every one of the 120 days was about 96% of the run; the other seven rows together take seconds per day. The backtest already uses every processor, so running the histories side by side gains nothing.

**Decided.** The boosting rows of a control history are fitted once per block of 7 consecutive days, the boosting tuner's cadence. On a history with nothing in it, a fit that is up to 6 draws older changes no expectation.

**Built.** `NullControls.py --refit-every` (default 7; 1 fits every day) and `refit_every` in the record ([research](research.md)).

**Series break.** Bands from this date come from the 7-day cadence in every game; a record without `refit_every` was fitted every day.

### Remembered search ranges

**Decided.** Search ranges changed on the Hyperopts page can be remembered per row and game, so that a row tuned by hand within the same limits each time does not need them set again for every run. The weekly chain never tunes the deep-learning rows and keeps the tuners' own ranges.

**Built.** *Remember for this row* and *Reset to the tuner's own* in the *Search ranges* block; a new run of the row opens with the remembered ranges ([tuning](tuning.md)). The ticks of a list sit on a line of their own under the setting's name.

## 6 December 2026

### Lists in the search ranges

**Decided.** A hyperopt from the page can hold a list setting to some of its values, so that a search stays within small networks (for example `lstm_units` 16 and 32 only) instead of each row being corrected by hand afterwards.

**Built.**

- The *Search ranges* block shows every list a row picks from, a tick per value; a run with unticked values gets a study of its own, like changed ranges ([tuning](tuning.md)).
- All five tuners take `--choices`; the gate still scores the served values and the defaults as they are.

## 3 December 2026

### Serving a tried backtest, and the wording of manual values

**Found.** *Serve these values* refused every finished try with "0 is not a setting of a model": the backtest script stores the tried values as lines, and the action read only the form the request has. On Parameters, *Release* was read as "publish": two manual values were set and removed again a minute later, so the next run trained from new weights with the tuned values.

**Fixed.**

- *Serve these values* reads both forms ([tuning](tuning.md)).
- *Release* is called *Remove* on Parameters, in its dialog and in the messages.
- A backtest of a deep-learning row no longer calls its score comparable with a gate that scored variety.
- The Crypto and Stocks workbenches are one page: a card kept its own choices when going from one to the other, so the Stocks card asked for the coin picked on Crypto and failed. The cards are built anew per market.

## 1 December 2026

### Backtest record: the first full reading

**Found.** With every row of every lottery game backtested (84 rows, ten months each), 67 rows end above the median random player and 13 are among the best 5% of random players, where 42 and about 4 would be chance. In money 77 rows lose over the ten months, and six of the seven others hang on one month with a large prize.

**Checked.** Rows and random players play the same draws at the same price. Lotto's bonus number is not counted twice. Keno's reference of six separate tickets scores about the same as random nested tickets (0.65 against 0.56 months in profit).

**Read as.** The settings were chosen with these months in view, which is what the pattern above looks like: the record is a count for the settings in use, not evidence that a row predicts draws ([tuning](tuning.md)). A row's settings changed about seven times in seventeen weekends.

**Decided.** No second, out-of-sample count beside the backtest, and no deep-learning rows in the record for now.

### Manual controls: try other values, Games workbench, the markets' settings in view

**Built.**

- *Try other values* on a model's card on Parameters: a backtest with changed values for that backtest only. Its result shows the tried values beside the score, and *Serve these values* turns them into manual values ([tuning](tuning.md)).
- *Games in detail* is called *Games workbench*, like the Crypto and Stocks workbench.
- The Crypto and Stocks workbench have a *Settings and tuning* card: per model and game the tuner's last judgement and the manual values in force, with links to Parameters, Backtests and Hyperopts ([markets](markets.md)). The market games were already covered by those three pages and by Saturday's weekly tuning; the workbench did not say so.

### The month games by hand, and the trader's rules

**Decided.**

- The month games are backtested and tuned by hand only. They have about 50 (crypto) and 110 (shares) draws: a weekly tune on that would mostly fit noise, so the weekly chain keeps leaving them out.
- The trader's rules can be tried and served by hand; there is no tuner for them. The trader's record is 12 crypto days and 9 share sessions.
- A served rule change counts from the next decision on and rewrites nothing in the record.

**Built.**

- Backtests and the statistics tuner on the Hyperopts page take `cryptomonth` and `sharesmonth`, with 24 months of history kept before the first backtested draw; Parameters lists them ([tuning](tuning.md)).
- A *Trader rules* card on the Crypto and Stocks workbench: a read-only replay of the record under other values, and dated rule changes ([markets](markets.md)).
- The users' trader card says "under the buy price" for a stop that does not follow the price.

**Open.** A sell limit can be replayed but not served: the users' card has no instruction for it.

### Search ranges on the Hyperopts page

**Built.** The forms of the statistics, boosting, deep-learning, quantum and RL tuners list the numbers the chosen row searches, with the tuner's own minimum and maximum; a changed one holds for that run ([tuning](tuning.md)). The ensemble tuner has none: it searches which rows to include.

**Decided.**

- Changed ranges get a study of their own, one per set of ranges; the form can also start a new, empty study. Optuna would accept another range inside an existing study, but trials from one box would then steer the search in another.
- The ranges are per run. The weekly chain keeps the tuner's own.
- Choices (categorical settings) are not editable.

## 30 November 2026

### Backtest record: a weekly run on the DL360, a process per row and month

**Found.** After the weekend tuning of 28 and 29 November the daily job needed Keno's boosting rows again: on Sunday LightGBM was cut off behind another row, on Monday CatBoost had the full two hours and was marked too slow. The tuner replaces one to three of Keno's six boosting rows a weekend, so at one row a morning the record never catches up.

**Measured (30 November).**

- A row's backtest keeps one processor busy, on the main server (16 processors) and on the DL360 (24).
- One processor of the DL360 is 3.2 times slower: the same five draws took 39 s against 119 s (XGBoostMultiLabel) and 123 s against 411 s (LightGBM).
- A first run on the DL360 with every row's every month as a process of its own, twenty side by side, over Keno's six boosting rows (60 months): XGBoostMultiLabel was done after 8 minutes, LightGBM after 37, LightGBMMultiLabel after 1 h 18, CatBoostMultiLabel after 4 h 19 and XGBoost after 4 h 22. XGBoost alone took 36.9 hours of processor time. CatBoost's ten months were still running after six and a half hours, on ten processors, with fourteen idle.

**Built.**

- `BacktestRecord.py --workers N`: a process per row and month. A month backtested on its own gives the same result as in a longer stretch (the self-check compares them). No `slow` mark; with `--budget` no new month is started after that time, and the months done stand.
- The CatBoost months go last and share the processors: each gets as many threads as the processors divided by their number allow, eight at most.
- The job `backtestRecordWorker`: Sundays when the lottery predictors have ended, on the DL360 only, behind the Sunday controls, twenty wide, no new month after twelve hours. No fallback to the main server: when the DL360 does not come up the job is skipped and an administrator is notified.
- Two files, two writers: the run's files come back as `data/backtestRecord/worker/<game>.json`; the daily job and the pages read, per row, the entry with months that was backtested last. A `slow` mark given after the worker's backtest stands.
- The first run's Keno file was copied into production's `worker/` folder on 30 November: five boosting rows read their months in profit (3, 3, 1, 3 and 0 of 10; random tickets 0.7 on average).

Open: whether the daily job on the main server runs side by side as well. Its processors are faster, but it shares them with the pages and the Council.

## 29 November 2026

### Home: labelled lines instead of chips

**Found.** The chips of 24 November put three different counts on one line: the draws a row was played on, the months it was backtested over and the draws in a row it held its place. Two reworks on 28 November (month counts, then a strip of the last ten draws) did not help: "50% of 28 draws" was read as the share of draws that made a profit, "25 draws" as the time a row had been best model, and "2 of 9" needed a heading to mean anything.

**Changed.** Plain words, one figure per line.

- Best model and best combination: the name, then three labelled lines: *Played 25 draws* and the result, *Best model for* "9 draws in a row", *Backtest* "profit in 2 of 9 months" (or "not done yet", "too slow to run").
- Each of Home's five rows: one fact beside the name, "in the top 5 for 7 draws" or "new in the top 5". Its backtest is in the tooltip.
- The Lottery page's ticket table: both as lines under the row's name.
- No percentage, bar or strip. The share of all checked draws on which a place was held stays in the tooltips.

## 28 November 2026

### Backtest record: "too slow" only after nearly the full two hours

**Found.** The first run with the 27 November change kept to its two hours and took the waiting Keno rows first: LightGBM was backtested in 50 minutes (profit in 1 of 10 months). LightGBMMultiLabel came second, was cut off after the 70 minutes that were left, and was marked too slow. An hour was too low a line: a row that needs 80 minutes would never be validated.

**Changed.** A row is marked too slow only when it was cut off after 110 minutes or more of its own (`SLOW_SECONDS = 6600`), which is a row the job started first. A mark given with less is not honoured, by the job or by the pages, so LightGBMMultiLabel is tried again. A row cut off behind another one is left for the next run; because failed rows go last, each of them comes first on a later morning.

## 27 November 2026

### Backtest record: a row that is too slow no longer holds up the others

**Found.** On 25, 26 and 27 November the Backtest record job ran 3.1 to 3.2 hours and ended on the same row each day: Keno's XGBoost. Its replay takes about 70 seconds a draw; the first two months went through in 72 minutes, the other eight were cut off at the two-hour limit after 110 of 245 draws. Nothing was recorded, so the next day started on it again, and the four other Keno boosting rows behind it never ran. The job also ran past its own two hours because each stretch of months got the full time that was left.

**Changed.**

- A row cut off at the time limit after an hour or more of its own is marked `slow` with the settings it ran on. It is not started again until those settings change, and reads "too slow to validate" on Home and the Lottery page instead of "not validated".
- A row cut off with less than an hour, because the job's time was nearly up, is left for the next run without a mark.
- A row that failed before is taken behind the others.
- A row's time limit holds for all its months together.

Open: whether such a row gets a longer run of its own on the CPU worker. Keno's XGBoost row would need about 4.5 hours each time its settings change.

## 24 November 2026

### The phase-shift page as a "what if" (roadmap item 17)

*Documented in [scoring.md](scoring.md), What if the peak lag had been played.*

**Decided.** The Phase-shift page also answers what the profit would have been had the peak lag been taken into account. The result stays on that page.

**Built.** `phasewhatif.js`: for every draw the ticket a row made *lag - 1* draws earlier is played on that draw, with the lag the row's peak in the newest run recorded before the draw. Beside it stand the row as played and the average over all thirty lags, what a lag picked at random pays. Computed from the day files when the table is opened; no new job and no new file.

**First reading, on production's day files of 23 November.** Playing the peak lag does not beat a lag picked at random. Over all rows together the what-if ends behind any lag in six of the seven games (keno -4,058 against -3,917 EUR, Joker+ -1,215 against -1,025, Vikinglotto -900 against -833, Lotto -566 against -542, EuroMillions -979 against -971, EuroDreams -788 against -786). Pick3 is the exception (-742 against -1,288), carried by a few straight hits: its two best rows gained on 2 and 3 draws of about 60. In every game fewer than half of the rows are ahead of any lag (7 of 23 up to 17 of 39).

### Backtest record and held place as chips

The lines beside the best model, the best combination and each of the top 5 on Home and the Lottery page were sentences, and five of them beside five tickets read as a block of text. They are chips now, with the sentences as tooltips:

- **"30% validated"**: profit in 3 of 10 backtested calendar months. Green when that is more months than random tickets played the same way; "not validated" (dashed) without a backtest record. A `*` marks settings that changed since the backtest.
- **A bar with a percentage**: the share of the checked draws on which the row held its place; beside the best model and the best combination also "checked over 92 draws".
- **"39 in a row"**: the draws up to the coming one without a break.

The word "score" is gone: it was the share of the checked draws in that place, and "score 1%" beside a row that entered the top 5 today (1 of 92 draws) read as a verdict on the row. The figures are indicators, not proof.

### Home's best model is never a variant row

**Found on 23 November.** Home named `XGBoost Model · Memorise` as Joker+'s best model; the Sampled and Memorise rows are for administrators only.

**Changed.** The best model is chosen among the rows that are not variant rows (`ranking.bestOf`, `lottery.summaryOf`); the saved rankings are read anew once, so the count of how long a best model has held its place follows the same rule.

## 23 November 2026

### How long the best model, the top 5 and the best combination have held their place (roadmap item 16)

*Documented in [scoring.md](scoring.md), How long a place is held.*

**Decided.** Users see it too, as a score. Beside the best model, the best combination and each of the top 5, Home and the Lottery page show over how many draws in a row the place has been held and a score: the share of all counted draws in that place. Administrators have a card *Who held the top* on *Best model & rankings*, with each game's runs; users do not get it, because it names rows outside the day's five.

**Built.** `standing.js` counts the rankings saved before each draw (`rankhistory.js`, whose saved versions now also keep the best model and the best combination; its cache is read anew once) and today's report for the coming draw. No new job and no new file: the count is made when the page is asked for.

**First reading, on the saved rankings of 23 November.** Places change often. Lotto's best model had held its place for 4 draws in a row and before 7 of the 27 counted draws (score 26%); keno's for 27 in a row (30%); Pick3's best model had changed that morning. The longest holders are top-5 rows: Lotto's WeightedEnsemble and Vikinglotto's MarkovBayesian were in the top 5 before every counted draw.

### Vikinglotto: a grid costs 10.00 EUR, not 2.00

*Documented in [scoring.md](scoring.md), Profit for Lotto, EuroMillions, EuroDreams and Vikinglotto.*

**Found in the first backtest record.** Vikinglotto rows ended 4 to 9 of 9 months in profit and random tickets about half of them. The stored prize tables with a grid at 2.00 EUR pay random tickets back 2.5 times their stake, which no lottery does. The play form settles it: a grid is six numbers played with all five vikings, five times the API's base price, and the chosen Super Viking doubles the prize (the `k+Fav` tiers are twice the `k` tiers).

**Changed.** A Vikinglotto grid is booked at 10.00 EUR (`PrizeTables.GRID_PLAYS`, the same in `draws.js`); the stored prize tables keep the API's base price. Random tickets now get back half their stake. Every Vikinglotto euro figure shown between 5 and 23 November was too high by 8.00 EUR a grid; the figures are computed from the day files, so they are right from the first run after this change. The Vikinglotto backtest record made on 23 November is discarded and built anew (`BacktestRecord.MONEY`).

### Council rows: the combined row reads the tickets already in the day file

*Documented in [operations.md](operations.md), the Council rows job.*

**Found on the morning of 23 November.** EuroMillions and Vikinglotto had no new draw, and their day files already held every member's row from earlier mornings. The job asked no member, so the head had nothing to combine and both games stayed without a combined row; Lotto's combined row was made from three of its five member tickets.

**Changed.** The head combines the member tickets of the day file together with the ones of the running morning. A later run of the same day adds the missing combined row without asking a member again.

## 22 November 2026

### Controls: a margin on the shuffled bound, a higher minimum for the row test

*Documented in [research.md](research.md), The verdict and the per-row test.*

**Found in the reading of 22 November.** Crypto's real figure stood at 0.951 to 0.953 for three weeks while its label went "above", "above", "above band, not shuffled": the shuffled control's bound moved 0.943, 0.929, 0.957 between blocks of seeds. And rows were flagged on 13 to 15 live draws.

**Decided and built.**

- The shuffled control's bound carries a margin of two of its own standard errors (verdict version 3). Read back over the four weeks from 1 November, crypto is "above band, not shuffled" in each. A run of weeks on the pages starts anew at the change of rule.
- The per-row test needs 30 live draws (was the ranking's minimum of 10). Rows followed before the change stay followed until their verdict.

**Not changed.** The controls decide nothing: no tuner, gate, ranking or ticket reads them. They are read by the admin pages and the weekly reading only.

### The backtest record on the lottery pages (roadmap item 13)

*Documented in [tuning.md](tuning.md), The backtest record.*

**Decided.**

- The months are the ten newest complete calendar months outside the lockbox: October and November 2025, then March to October 2026. The lockbox months stay shut.
- A row whose settings changed keeps its old count with "settings changed since" until it is backtested again.
- The random reference is the average over many random tickets, not one random ticket's count, which is luck itself.
- The job runs on this server.

**Built.** `BacktestRecord.py`, `src/BacktestMonths.py`, `backtestRecord.js`, the job `backtestRecord`, and the line on Home (best model, best combination, top 5) and on the Lottery page's ticket table.

**Changed from the plan.** The job was to close the weekend chain. That chain already ends on Sunday morning, hours after the night's crypto run was due, so the job runs every morning behind the Council rows instead: with the months it keeps, a usual morning takes seconds, and a row whose settings changed on a weekday is backtested the next morning.

### The Sunday controls wait for the Council rows

*Documented in [operations.md](operations.md), The Sunday controls on the DL360.*

**Found.** On the first Sunday with both, the first control started on the DL360 in the same second as the Council rows. The control took the processors: the row models answered at 0.27 tokens a second instead of 3.8.

**Fixed.** The DL360's queue starts nothing while a job that works the DL360 itself (the Council rows) runs or waits in the scheduler's queue. The Council rows come first because their rows are read in the morning; the controls follow when they have ended.

**Also found and decided.** On the same morning the three row models on the GPU worker did not load: another program held 7.3 GB of the card's 11 GB, and the models were set to load onto the card whole. Decided: the row models fit themselves to the memory that is free and run the rest on the processor. Measured beside the occupied card: about 10 tokens a second instead of 85 to 95, and a load of 2 to 12 minutes a model.

### Experiment: a Pick3 network with hand-written weights (roadmap item 15)

*Roadmap item 15, closed with this entry.*

**Set-up.** A network of 970 weights (a digit's share of the last 300 and the last 30 draws in, ten chances a position out). Four sets of weights written by an LLM from figures of 2012 to November 2025 only, compared on 153 days (March to July 2026); the best of them then scored once on 112 later days (August to November 2026). Beside it: the plain counts and the same network trained three times. The lockbox period is in none of it.

**Found.** Loss per digit on the later days, lower is better; a blind guess is 2.30259.

| | Loss | Against the counts |
| --- | --- | --- |
| Plain counts | 2.30193 | |
| Written network (chosen on the earlier days) | 2.30429 | +0.0024 (standard error 0.0013) |
| Trained network, three runs | 2.308 to 2.310 | +0.006 to +0.008 (standard error 0.005) |

Nothing beats the counts, and the counts beat a blind guess by less than their own noise. The written network loses less than the trained one because it holds fewer weights that differ from zero, not because it found something. In the figures the weights were written from, a digit that came often lately is drawn 10.07% of the time and one that came seldom 9.95%: no rule to write down. The experiment ends here.

## 21 November 2026

### A backtest record on the lottery pages (roadmap item 13)

Decided: the best model, the best combination and the top 5 get a count of the past periods a row ended in profit, out of ten. The periods are ten different calendar months. A row without a record shows "not tested yet" and is not hidden. Lottery games first. Nothing is built yet; the roadmap lists what it needs, with the chance count beside the row's as the first condition for reading it.

### Council rows: the machines answer side by side

The first morning on the larger models made the GPU worker's rows only: 21 rows, three a game. The job asked the machines in turn, the GPU worker first. Its three members took 11 minutes, and in that time the CPU worker, woken for the job and not yet asked anything, switched itself off as idle. Every question to it was refused, so its two members, the record row and the combined rows are absent that day.

Fixed: `CouncilRows.py` asks the machines side by side, each still one member at a time. The CPU worker gets its first question when the job starts, and the head follows its members without a pause. The members' tickets reach the head in the config's order, whichever machine answered first.

Fixed on the way: with the schedule switched off, a lottery run that was still going queued the weekly plans behind it when it finished on a plan day. `jobs.js` now looks at the switch there too. Two checks of `test/jobs.test.js` read the real calendar and failed on a Saturday; one now tests only what it names.

Open: the morning's total time on the CPU worker with gpt-oss 20B is still not measured.

## 20 November 2026

### Council rows: larger models, one record row

*Pages: models, operations, roadmap*

Decided:

- The Council rows get models of their own, larger than the ones the Council pages ask: Granite 4.2 8B, Nemotron 3.5 Bolt and Llama 3.1 8B on the GPU worker, Gemma 4 26B and gpt-oss 20B on the CPU worker, and Qwen3.6 35B as the head. The Council pages keep their models.
- The row models answer with thinking off and within 400 tokens.
- The record question goes to one member (Gemma 4 26B). The draws question goes to every member.
- A member on the GPU worker is left out while a hyperopt or a backtest holds that machine.

Found, in a trial on a copy of the day files (nothing written):

- With thinking on the CPU worker gave one ticket in two hours: an answer ran to 4,096 tokens at 2 to 4 tokens a second, most without a ticket line. On the GPU worker the same seven games took 4 hours 37 minutes, about half of it loading a model for every question, and Granite gave 10 of 14 tickets.
- With thinking off the CPU worker made its rows for seven games in 48 minutes: Gemma 14 of 14 tickets, LFM2.5 10 of 14, the head 10 of 10. LFM2.5 does not follow the thinking switch and needs a thinking budget of zero.
- LFM2.5 24B, the second CPU member of the trial, is replaced by gpt-oss 20B (21 November): 14 of 14 valid tickets on the first try with thinking off, at four to five minutes a ticket against about one for LFM2.5. As a member it is asked seven tickets a morning, about half an hour.
- With thinking off and one model at a time the GPU worker made 42 of 42 tickets in 9.5 minutes, nearly all of it three model loads.
- On the record question the models gave the same ticket as each other in most games: the question shows the leading rows' tickets and they copy one.
- A model loaded on the GPU worker beside a running hyperopt does not fit on the card and stalls both.

Built: `src/llmCouncil/rows.json` (the row models, `record_member`, `guards`); in `CouncilRows.py` the order of asking (one member over every game, then the head), the single record row, the guard and a self-check in the test chain. The wait for one answer is 10 minutes, to cover a model's load.

Fixed: the CPU worker stayed on for a day. A `backtest.pid` left from 10 November named a process number that this boot gave to a kernel thread, so the idle check saw a backtest running. `worker/idle-shutdown.sh` and the new guard believe a pid file only when it is newer than the machine's boot.

Open: the new member names start new rows, so the earlier Council rows end here and the new ones have no history yet.

## 18 November 2026

### The trader's card on the market pages

*Pages: markets, roadmap*

Built: the card "Trader" on the Crypto and Stocks pages, above the day and week positions (`api.js` `traderView`, `web/src/components/TraderCard.tsx`). One row per instrument with the columns "If you do not have it" and "If you have it"; the day, week and month predictions; the buy price, a live quote and the move since the buy; the long positions' record with holding and random days beside it.

Decided:

- The card is written for one look a morning: every instruction names the booking hour (09:00 crypto, 10:00 shares), and a hold names where the stop stands that morning.
- A position the trader holds is not offered to a reader who did not buy on its day; the cell says "Don't buy" and why.
- On shares the card names no standing order: the stop is read on the close and the trader sells the next morning.
- Long positions only; a short of the paper record shows as no position.
- Decided the same day: the day and week cards ("Open positions") leave the user pages, as nobody followed them; the trader's card is the only set of instructions there. The admin workbench keeps its plan cards.
- Decided the same day: the figures under the card move to the trader's record too. The status strip, the three charts, the latest and the closed positions now count the trader's long positions (sold ones, and open ones at the last close) next to holding every instrument from the trader's first day. The record gained a per-day series for the charts (`series`, schema 2); the first charts come with the first run after the change.

### The paper trader books at 09:00 and keeps its decisions

*Pages: markets, roadmap*

Decided: the trader's rule values stay the hand-chosen ones; a hyperopt and a backtest for them, started from the menu, come later. Every instruction has to be one a reader can carry out when they look at the page once a day, between 9 and 10 in the morning.

Built: one decision per instrument and day, booked at 09:00 Brussels time: the Euronext open for the shares, the hourly Binance bar of that hour for crypto (it was the 00:00 UTC close, before the ticket exists). The crypto stop is a standing order read on the hourly bars. Every market export stores the trader's decision for the coming day in `data/markets/<market>-trader.json`; the trader starts without a position on its first stored day, and a position is live only when its decisions were stored before 09:00 of their days. The totals are given for all positions and for the long ones, which are the ones a reader can follow.

Found: under the 09:00 booking the crypto replay comes to -36.72 USDT over 24 positions (it was -32.49); its long positions alone made -33.72 USDT over 11 positions, against -25.89 for the same positions at random. The shares are unchanged. Of the 24 crypto positions 18 date from before the hourly bars and are booked at 00:00 UTC.

Open: the card on the user pages; the month game; whether a reader of the shares page, ordering later than 09:00, needs a price of their own.

### The month games

*Pages: markets, operations, roadmap*

Decided: the paper trader's rules read three predictions (day, week, month); the shares are booked at the 10:00 hourly price; the stop is moved once a day as the price rises; a take-profit limit is built but off.

Built: `cryptomonth` and `sharesmonth`, one draw per calendar month, cut from the base market's bars like the week games and predicted in the night and evening runs. A month is cut by the first run after its last close, so the shares' month ticket exists before the next month's first open. The trader does not read them yet.

Found: 51 crypto months and 106 share months can be binned. In a trial run on a copy with deep learning and boosting on, the crypto month ticket had 13 rows (the Regime HMM rows and all deep-learning rows but the two LSTM rows had too little history and left none) and the share month ticket 21. Yahoo serves hourly prices of the five Euronext listings for two years back.

Open: the month games in the tuners, the controls and the admin pages.

### The paper trader reads three predictions

*Pages: markets, roadmap*

Decided: a position is bought only when the day call (two days running), the week call and the month call are all up. It is held while the week and month calls are not both down: a day call against it, or one of the two longer calls alone, changes nothing. It is sold when the week and month calls are both down; the earlier rule that all three down also needed two down mornings is covered by this one. Long positions are what a card shows.

Built: the rules above in `src/MarketTrader.py`, with crypto's shorts as their mirror; the stop measured from the best close since the entry, with each morning's decision carrying where it stands; a take limit that is off; the shares booked at the 10:00 hourly price, fetched from Yahoo with every evening export.

Found in a replay on a copy with the month games back-built (crypto 78 game days, shares 42 sessions; back-built calls, so what the rules would have done, not a record):

| | Trader | Long positions only | Hold everything | Its own positions at random | Random runs beaten |
| --- | --- | --- | --- | --- | --- |
| Crypto (100 USDT a position) | -10.82 over 7 positions | -24.91 over 4 | -113.63 | +3.13 | 24% |
| Shares (1,000 EUR a position) | +0.98 over 3 positions | the same | +212.88 | +110.96 | 6% |

The three-prediction rule trades far less than the two-prediction one (7 crypto positions against 24). None of the four long crypto positions closed with a gain; all four ended on the stop. In the shares all three positions are still open. With 3 to 21 positions under any rule values tried, the record still cannot choose between them. The first Yahoo fetch wrote 32,740 hourly bars for the five shares.

Open: the card on the user pages.

### A run stopped half-way left a draw without a ticket

*Pages: operations*

Found: the Joker+ draw of 17 November had no ticket. A power outage on the morning of 17 November ended the Joker+ run after 42 minutes without an exit code (and the Keno run after 7). The live path writes the day file once after the deep-learning step, with an empty new ticket, and again at the end; the run died in between. The run started by hand later that morning found the file and answered "Prediction already made".

Built: a day file that exists without a ticket is made again by the next run (`dayFileWithoutTicket` in `Predictor.py`). The lottery test accepts a production draw without a ticket: it shows no row and no figures.

The existing completeness check (`entryIsComplete`) did not catch it: it runs only when the newest day file is missing, and it looks for the labels, which the half-written file has. The Joker+ draw of 17 November stays without a ticket.

## 17 November 2026

### The paper trader: rules and a first replay

*Pages: markets, roadmap*

Decided: the month game is cut per calendar month (crypto has 76 months of history, the shares 131). The paper trader is built before the month game, on the day and week calls, and reads the row each game's page follows.

Built: `src/MarketTrader.py`, one trader per instrument. It enters when the week call agrees and the day call has persisted, and leaves on a turned week call, on day calls against it, on a stop or after a longest hold; the shares are long only and never buy and sell on one day, crypto may sell short. It books at the market's stake and costs and comes with two comparisons: holding everything, and its own positions laid at random over the same days. A replay prints what it would have done over the stored record. Nothing is on a page.

Found in the replay over the stored record (crypto 77 game days from 1 September, shares 42 sessions from 21 September; most of these days were back-built, so this is what the rule would have done, not a record):

| | Trader | Hold everything | Its own positions at random | Random runs beaten |
| --- | --- | --- | --- | --- |
| Crypto (100 USDT a position) | -32.49 over 24 positions | -120.33 | -10.19 | 20% |
| Shares (1,000 EUR a position) | -20.03 over 4 positions | +212.12 | +53.57 | 16% |

The trader lost less than holding in crypto because it was in the market 39% of the time and short for part of a falling stretch, not because it timed well: its own positions at random places did better four times in five. In the shares it was out of a rising market. Under other rule values the crypto total runs from -94 to +11 USDT and the shares' from -176 to +25 EUR; with 3 to 58 positions each, no value can be chosen from this record.

Open: the rule values; the month game as the third input; the trader's own stored record; crypto's entry price, which is booked five minutes before the ticket exists.

### Council rows

*Pages: models, operations*

Decided: the Council's LLMs give tickets as tracked rows on all seven lottery games, in both kinds (from the other rows' record, from the draws alone), each as one row per member and one combined row. The CPU worker is switched on for it every morning. The rows are scored and ranked like every other row and are no input of another row.

Built: `CouncilRows.py` and `src/CouncilTicket.py`; the job `councilRows`, queued behind the morning's lottery predictors and ahead of the weekly plans, with the worker's marked wake and a notification when no model answers. The ensemble member selection, the RL ticket row and its tuner, and the combination search leave the rows out. A history rebuild puts back the Council rows a day file holds.

Found in the first trials against the models: the head thinks for about 150 tokens before it answers, so an allowance of 160 tokens cut every answer off. Given the members' tickets as lines, the head answered with all of them one after the other, also when told what was wrong; given a tally of what the members chose, it gives one ticket. The small models tend to list more numbers than asked on the long tickets (Lotto's nine, Keno's twenty), which is why a set game's answer is cut to the first numbers asked for.

Evidence: two dry runs over five games (Pick3, EuroMillions, Lotto, Keno, Joker+), nothing written. In the second, with the tally, 22 of 30 rows were valid tickets on Lotto, Keno and Joker+; the rows that failed were mostly one member answering with a single number. A game takes about 10 minutes, so the seven games take a little over an hour after the predictors; the machine answers 4 minutes after it is switched on and its models a further 3 minutes later. Some valid answers are plainly lazy (the numbers 1 to 9 for Lotto).

Open: the retry that names what was wrong with the last answer was built after these runs and has not been tried against the models. The market games have no Council rows.

## 16 November 2026

### A predictor job per lottery game

*Page: operations*

Decided: each of the seven lottery games gets a predictor job of its own, all due at 06:00 Brussels and run one after the other. Crypto and the stocks stay one job each. Each game pushes its own day files. A game's job that runs far longer than usual is stopped by the schedule, recorded as failed with a notification, and the next game starts.

Why: one run made all seven games, so a game that crashed, hung or got no data could cost the others their run; roadmap item 8 had this as its last open point. A base market game and its week game share their bars, so splitting them gains nothing.

Built: `jobs.js` has seven jobs `<game>Predictor` with their own logs, retries and usual durations; the Saturday chain and the Sunday controls start behind the last of them (none running, queued or waiting for a retry). The stop rule: twice the longest of a game's last successful runs and at least two hours, or four hours with fewer than seven runs to compare with. The notifications of a morning without data are raised once, not once per game. The run history keeps 160 runs instead of 40. `Predictor.py` ends with status 1 when a game's prediction raised an error, so that run is recorded as failed; before, it ended with 0.

Built: the admin pages read the lottery morning as one run a day, continuous with the one job's earlier runs: the Today tile and This week show how many games are made, which were not ok and which wait, and a day's drawer lists each game's run. On its first start the new schedule takes over the old job's handled slots, its pending retry and its queue entry, so a deploy after 06:00 does not make the morning a second time.

Found in review, the same day: the kill a minute after the stop never came, because the stop ends the job's wrapper at once and the run is finished before the minute is over, while a process that ignores the stop keeps `process.lock`. A stop during a write could leave git's index lock or a file written halfway, unsaid. And the weekly plans waited for the 23:00 net when the last lottery job went without finishing (removed from the queue, a late retry dropped, a launch that failed).

Built: the stopped job's process group is watched until it is gone, across a restart: the next game waits for it, a process left after a minute is killed, one left after two is named in a notification. Only the processes that were in the group at the stop count, by PID and start time. After the stop a notification names an index lock or uncommitted tracked files. The three ways a lottery job goes without finishing start the weekly plans when no other lottery job is left.

Evidence: seven separate runs start Python and load the libraries seven times, which adds about a quarter of an hour to the morning; it is usually done by about 10:30, before the first sales close.

### A lottery run without data is a failed run, tried again by the schedule

*Page: operations*

Finding: the morning lottery run of 16 November got a web page instead of JSON from the lottery API for every game, three times each. It fell back to the CSV files, predicted nothing new and ended with status 0, so the schedule recorded a success and nothing was tried again that day. The log showed the first characters of the page's markup, which said nothing about what the page was.

Decided: a run in which the fetch failed for every game asked for is a failed run. The schedule starts it again by itself, every hour, at most six times. Partial failures stay as they were: a game that failed is a draw behind and catches up on the next run.

Built: `Predictor.py` ends such a run with status 74 after finishing the report and releasing the lock; `jobs.js` plans the retries (kept in `config/scheduler.json`, shown on Jobs & services), and holds the weekly plans until a run with data, or the last retry, finishes; `src/DataFetcher.py` logs a web page as its title and visible text.

### Notifications for the administrator instead of a mail

*Page: operations*

Decided: what goes wrong unattended is shown in the app: a bell with the unread count, the unread list after signing in, and a Notifications page. The notifications are stored on the server and read per administrator.

Why: the roadmap had "a mail on failure", but the server has no mail server to send through, and the administrator opens the app daily. A chat webhook stays possible later.

Built: `notifications.js` (store `config/notifications.json`, the newest 200) with two routes; raised by the schedule for a job that failed, a run without data and the end of its retries, a queue blocked for six hours, the controls falling back from the DL360, a week's reading not written and a job running far longer than usual (1.5 times the longest of its last successful runs and at least half an hour more); raised by the workers for a hyperopt falling back, the DL360 not coming up, and the DL360 still on long after its last work.

Built: the server now looks whether the DL360 switched itself off after its work. Before, a machine that stayed on was only seen by opening Jobs & services.

## 15 November 2026

### Documentation split from decisions; in-app wiki

*Page: documentation*

Decided: the pages under `docs/` describe how the software works now, in the present tense and without dates; every decision, measurement and finding goes to this changelog with its date; the documentation names no person.

Why: the pages had grown as a running log, so a reader could not tell current behaviour from history, and a cross-check against the code found 15 to 25 outdated statements on every page (schedule times, removed pages, the exchange of the shares, model counts, tuners without their gates).

Built: every page rewritten against the code; the "Out of date" lists that closed each page are gone, their points corrected; `docs/changelog.md` assembled from the dated parts of the old pages.

Built: the wiki, Admin > Wiki, for administrators only: `docs.js` serves `README.md` and `docs/*.md`, the app renders them with its own markdown reader (`web/src/wiki/markdown.ts`), and `test/docs.test.js` checks that every page is present, that every link leads somewhere and that no page names a person.

### Code comments name no person

*Page: documentation*

Decided: the rule of the documentation holds for the code too: comments, help texts and page texts state a decision and its date, not who took it.

Built: the personal attributions in the comments of 78 files reworded; the word stays where it is technical (the process that holds `process.lock`, the reader a Council session belongs to). No behaviour changed.

### Feature control on the DL360 computed nothing

*Page: operations*

Found: the first Sunday feature control on the DL360 ended after 18 seconds with status 0 and no record. The DL360 had no foundation libraries, so it expected a set of models without `Chronos Model` and refused all eleven cached meta-learner tables. The week's reading carried the feature control of 8 November.

Built: the foundation libraries and the Chronos weights installed on the DL360 (the same forecast as the main server to 1e-6); the feature control rerun there the same day on the Sunday's own snapshot, and the reading rebuilt. `IrrelevantFeatureControl.py` ends with status 1 when it wrote no game's record.

### Market instructions leave the fixed intervals; Council rows planned

*Page: roadmap*

Decided: the buy, hold and sell instructions for crypto and shares are no longer to be tied to a day or week interval. A paper trader per instrument holds for as long as its rules say, reading the day, week and month predictions together; a month game is added as a prediction beside day and week, for both markets, and the three games become inputs only: the reader gets the trader's card and no day or week card. Shares are long term and long only, without a buy and a sale on one day; crypto may go short and may, in an extreme case, buy and sell on one day. This is roadmap item 11; the crypto follower's book is dropped in its favour.

Decided: tracked rows from the Council, per member and for the combined answer, in two kinds: from the other rows' record, and from the draws alone, on the lottery games first. This is roadmap item 12 (before: the LLM predictor row).

### The Sunday controls stay on the DL360

*Page: operations*

Found: the controls run 2.5 to 4 times slower on the DL360 than on the main server (15 November: randomness discrimination 4.3 h, feature control 2.2 h, market rows 29 min). Measured with one benchmark on both machines and the same numpy: the DL360's Xeon E5645 has no AVX, so dense linear algebra is about 9 times slower there, and code that uses no vector instructions is about 2 times slower because of the older cores. The frequency governor is already `performance`.

Decided: the controls stay on the DL360. A control that runs long or goes wrong there never holds up the predictor on the main server; the longer run time is accepted.

### Deleting hyperopt and backtest runs

*Page: [operations](operations.md)*

Built: *Delete* on the Hyperopts page removes a run's record, result, served snapshot and log; on the Backtests page the backtest's record. Both are refused while the run is queued or running and both go to the audit log.

Finding: deleting a hyperopt does not remove its trials from the worker's study, and applied values stay in `bestParams_<game>.json`.

### Models page rewritten against the code

*Page: [models](models.md)*

Fixed: the page was rewritten as present-tense documentation and checked against the code. Corrected: the meta-learner rows are served on positional games through a positional artifact (a flat artifact is refused), not skipped on Pick3; no deep-learning row blends with a Markov chain; `LSTM.py` does not compile `full_draw_accuracy`; multi-label boosting is skipped on every positional game, not Pick3 alone; the RL ticket row is skipped on Joker+ and replaced by the RL Position row on markets.

Fixed: the automatic deep-learning deadline includes the memorise rows: 8 x 300 + 7 x 180 + 120 = 3780 s (63 min) for a lottery game with `-a true`, not 42 min.

Built: added to the page: foundation rows, three further meta-learner rows, market rows, RL Position Model, manual-override labels, per-row `yearsOfHistory`, `markovTransitionMode`, statistical flag defaults.

### Scoring page rewritten as documentation; stale claims corrected

*Page: [scoring](scoring.md)*

Finding: a cross-check against the code found 16 stale or imprecise claims, among them: all seven lottery games ranked on the profit bound and only the market games on average hits; the tuners scored Joker+ on slot hits with profit as a 0.001-weighted tie-breaker, not on profit per bet; the top five skipped variant rows and rows missing from the day's table; the combination search took at most 32 established rows without variants; the lag window was the target draw plus 29, a peak needed 10 draws and a run was recorded only when its sample grew; vote and RL Ticket rows carried extras.

Decided: the page was split into documentation of the present behaviour and this changelog.

### Day files grew with the variant rows

*Page: [roadmap](roadmap.md)*

Finding: a lotto day file of 11 Nov 2026 held 80 rows (32 model rows, 17 Memorise and 31 Sampled variants, since 8 Nov) in 101 KB, of which the two raw arrays were about 12%; the default run covers eleven games. The 30 Sep growth figures understate the files, and dropping the raw arrays saves far less than a factor of four.

## 14 November 2026

### The deep-learning tuner's aim: variety by default

*Page: [operations](operations.md)*

Decided: the tuner got two aims (`--aim`). Variety, the default: per retrained draw the share of validation windows whose ticket differs from the most common one, minus a penalty once the excess loss passes the tolerance (`--loss-tolerance`, 0.025 nats; each tolerance's worth above costs one full point). Skill: the earlier score, unchanged.

Why: the skill score (minus the excess loss over the counts) pulls a row toward the counts and so toward one fixed ticket.

Evidence: the reference for how a row should predict was pick3 UnifiedLstmGruTcn: 47 different tickets over 61 draws at a validation loss about 0.02 nats above the counts.

Decided: each aim has its own Optuna studies (`<game>-<model>-variety`, `-skill`). The variety aim is not a measure of hits, which stay at chance; the tuner is not scheduled, so only hand-started runs changed.

### What a rerun continues

*Page: [operations](operations.md)*

Finding: every tuner opens its Optuna study with `load_if_exists`, so a second run of the same game and row (and aim) adds trials to the same study; *Fresh* on the deep-learning form only restarts the run's own trial count. The GPU worker, the DL360 and the server's fallback folder each keep their own study history.

## 13 November 2026

### Deep-learning variety measure extended across draws

*Page: [operations](operations.md)*

Finding: the 13 Nov pick3 LSTM run's winner gave the same ticket on 94 % of its windows on every draw, just under the line, and the same ticket on all 10 draws.

Fixed: a deep-learning candidate is also input-blind when it gives the same ticket on the line's share of its backtested draws or more.

## 12 November 2026

### All six tuners on Hyperopts; variety line a setting

*Page: [operations](operations.md)*

Decided: the page also starts the statistical, boosting, quantum, ensemble and RL tuners, on the DL360 in its backtest queue (the ensemble and RL tuners with six hours). When the DL360 does not come up before the tuner ran, the run moves to the server (exit 75), first in the queue, niced, in `localDir`.

Decided: the variety line became a setting (`config/tuning.json`, `varietyLine`, 95 % when missing) that the weekly chain reads; every tuner writes the same result file (`src/TuningResult.py`).

Evidence: on 12 Nov 2026 no served statistical, boosting, ensemble, quantum or RL lottery row gave its most common ticket on more than 34 % of its last 90 draws (pick3 PoissonMonteCarlo; most under 10 %), so at 95 % the rule only stops a candidate collapsed onto one ticket. Variety is not skill.

Finding: `worker/idle-shutdown.sh` had to be reinstalled on the DL360 to count a running hyperopt as busy.

## 11 November 2026

### Sunday controls moved to the DL360

*Page: [operations](operations.md)*

Decided: with a `cpu` entry in `config/workers.json` the control plan's four jobs run on the DL360, in their own queue beside the server's run, taking no `process.lock`.

Evidence: on 1 Nov 2026 the band held the server's queue from 10:05 to 21:52 UTC, which with the 18:05 shares run would have made the Sunday shares card hours late.

Finding: a first Sunday's band takes about 24 hours there instead of 12, so the weekly controls and the reading come on Monday afternoon, inside the plan's window. The feature control and the market rows read what the Saturday chain produced, so the plan stays after the chain.

Decided: fallback: anything failing before the control started there ends with 75, and that control and those behind it are queued on the server in order, so no week's reading is lost.

### Deep-learning hyperopts from the admin pages

*Page: [operations](operations.md)*

Decided: Admin › Models › Hyperopts starts `HyperoptDeepLearning.py` for one model on one game on the GPU worker, in the same queue as the deep-learning backtests; budget every trial at its time limit plus the gate's two references and an hour, two weeks at most.

Decided: record only: nothing a run finds is served. *Apply* writes the gate's result, or the run's best trial against the gate's verdict, into `bestParams_<game>.json` on the server; refused while a job holds `process.lock`, and it asks first when a value changed since the run started.

Finding: from then on the deep-learning studies lived on the GPU worker; a hyperopt run by hand on the server uses the server's `db.sqlite3` and no longer sees them.

### Variety rule in the tuners' gates

*Page: [operations](operations.md)*

Decided: a usable parameter set has to predict new sequences; recurring numbers are fine. A candidate that gives the same ticket at or above a line is input-blind: never the challenger, never served back, and not a score the challenger must beat. When every trial is input-blind, the served values stay.

Decided: the market rows (GARCH, Regime HMM, RL Position and every strategy on the markets) are not judged, because a market call may well repeat and RL Position sizes positions.

## 10 November 2026

### Worker machines for backtests

*Page: [operations](operations.md)*

Built: `workers.js` ran backtests on two machines beside the server: the deep-learning rows on an RTX 2080 Ti LXC container (always on, shared, TensorFlow capped to `gpuMemoryMb` of the 11 GB card), the statistical, market and boosting rows on an HP DL360 G7 (2 x Xeon E5645, 24 threads, 148 GB, no AVX). The main server stayed the only writer of `data/` and `bestParams_*.json`.

Evidence: the DL360 measured about half the server's speed: plain Python 0.84 s against 0.45 s a task, all cores 14.7 against 27.5 tasks a second, numpy the same ratio; the same 10-draw Markov backtest gave the same score on both to the last digit.

Decided: the weekend tuning chain stayed on the server (about twice as long there). The DL360 draws about 185 W idle, so it is switched on through its iLO when there is work and switches itself off after 10 idle minutes, only on a boot the worker marked.

Finding: a DL360 that does not come up usually has a USB disk plugged in; its start-up then stops at a red screen.

### Backtests on the DL360

*Page: [tuning](tuning.md)*

Built: with a CPU worker set up, the statistical, market and boosting backtests run on the DL360 beside the schedule, 12 hours at most.

Evidence: the same 10-draw Markov backtest of lotto gave 0.5472474768348052 on both machines.

### Deep-learning rows in the Backtests page

*Page: [tuning](tuning.md)*

Built: the seven deep-learning rows are backtested on the lottery games with the deep-learning tuner's evaluation on the GPU worker; `suggest_model_params` was moved out of the tuner's objective for this.

Decided: 3 draws by default (the deep-learning gate's window) and 30 at most, because each draw is a retrain.

Evidence: one LSTM draw on lotto takes about 2 minutes on the worker.

## 9 November 2026

### Lottery run moved to 06:00 Brussels

*Page: [operations](operations.md)*

Finding: the first night run of the lottery games (00:30 UTC on 9 Nov) fetched nothing: the API answered all seven games with a reply that was not JSON (`Expecting value: line 1 column 1`), every game fell back to its CSV and said *Prediction already made*; the day's predictions came from a hand run at noon. The same request answered normally that afternoon; one night does not tell whether the API has a night maintenance window.

Decided: the lottery job (*Morning predictor: lottery games*) runs at 06:00 Brussels local time, usually done by about 08:00, before the first sales close (13:00 on Sundays for Keno, Pick3 and Joker+). The plans' anchor moved to 06:00.

Fixed: `src/DataFetcher.py` tries a failed answer three times (after 30 s and 120 s) and logs each failure's HTTP status and the start of the reply.

## 8 November 2026

### The night schedule: three daily runs

*Page: [operations](operations.md)*

Decided: crypto at 00:05 UTC (five minutes after the crypto day closes, so the card is up minutes after the 00:00 UTC entry instead of about eight hours), the seven lottery games at 00:30 UTC behind it, the stocks at 18:05 Brussels on weekdays (18:30 before), caught up until 08:30.

Evidence: over 30 days the lottery API's `resultsAvailableTime` put every draw's results within about two and a half hours of the draw: 30 minutes for keno and Pick3 up to 2 h 17 min for Vikinglotto, the latest around 22:30 Brussels.

Decided: only the lottery run starts the weekly plans; their anchor moved from 09:00 to 03:00 and the catch-up nets kept their clock times. The scheduler's tests pin `TZ=Europe/Brussels`.

### Parameters page and per-row years of history

*Page: [tuning](tuning.md)*

Built: Admin › Models › Parameters shows every setting of a game's `bestParams_<game>.json`, one card per model.

Built: every deep-learning row reads its own `<prefix>_yearsOfHistory`; the LSTM rows read the bare key, the fallback for the others.

Finding: on 8 Nov every game's per-model values equalled the bare one, so no row's history changed.

### Manual overrides and fresh retrain

*Page: [tuning](tuning.md)*

Built: manual values in `config/paramOverrides.json` win over the tuners from the next predictor run until released; a changed deep-learning setting asks the row for one training from new weights.

Decided: the predictor and `TrainMetaLearner.py` apply the overrides; the tuners and the controls keep reading the tuned file.

Why: the meta-learners are trained on the base rows the daily run serves; a manual value is an experiment on the served rows, not a new tuned value.

### Backtests page

*Page: [tuning](tuning.md)*

Built: Admin › Models › Backtests runs the tuner's own evaluation for one row with the served or tuned values, as the scheduler's `backtest` job (starts with at least 15 minutes before the next scheduled run, ends 10 minutes before it, 3 hours at most).

Evidence: on a scratch copy of lotto with the draws the 7 Nov gate saw, the 90-draw backtest of Markov's served values gave 0.8460825194316038, the gate's incumbent to the last digit.

### Variant rows: settle, memorise, sampled

*Page: [models](models.md)*

Decided: every model is tracked in up to three forms (`src/RowVariants.py`): the settle row, `<row> · Memorise` and `<row> · Sampled`. Not on the market games; sampled rows on number games only.

Why: to see next to each other a model that settles on the counts, one made to chase the noise, and one that draws from its own scores.

Evidence: the check of the stored history found the models serving almost the same ticket day after day (the deep-learning rows repeated 70-95% of their numbers since Feb/Aug 2026) while the early shallow networks varied; hits per ticket were at chance either way.

Decided: `LSTM Smoothed Model` has no memorise row (it differs from LSTM Base only by the smoothing that memorise drops); CatBoost memorise rows are off unless `memoriseCatBoost` is true, because depth is its cost.

### Variant rows kept out of ranking and votes

*Page: [models](models.md)*

Decided: variants are administrator rows: ranked after every other row and marked `variant` in `modelPerformance.json`, never the best model or in the users' top five, and kept out of the vote chart, the vote rows, SubsetEnsemble and its tuner, the RL ticket (the day and its training history), the per-row chance test's family and the combination search.

Decided: they join any of these only through a gated decision (with versus without them), later.

## 7 November 2026

### Deep-learning score became excess loss over the counts

*Page: [tuning](tuning.md)*

Finding: `val_loss` carries label smoothing and the L2 penalty, both tuned knobs. The 6 Nov lotto run "won" all three studies largely by lowering the smoothing (the counts-only baseline sits at ~3.27 at smoothing 0.05 and ~3.19 at 0) while every row still read counts-only.

Decided: the score is minus the mean of the learning check's `excessLoss` (plain cross-entropy minus that of the training frequencies, no smoothing, no L2). Hits are on the record only (0.05 a hit had been ~100 standard errors of the old score), with `val_loss_mean` and `learns_days`.

Built: the new score writes to its own studies (`<game>-<model_type>-skill`), so old trials feed neither the sampler nor the pruner's median.

Decided: `-d` defaults to 3 (8 until then); the warm-started days agreed to the third decimal.

Finding: where frequencies drift, an output that only shrinks the counts toward uniform scores above 0 without reading its input; `learns_days` is the test for that.

## 6 November 2026

### Deep-learning tuner safeguards

*Page: [tuning](tuning.md)*

Built (`src/DeepLearningTuning.py`): a run marker in `data/hyperOptCache/deeplearning-run.json` so a repeated command resumes; each study's decision written and committed when the study ends; every rebuilt day's validation loss printed; a MedianPruner after `--prune-after-days` (2; first 3 trials never pruned); every training run capped at `--train-seconds` (240).

Why: until then the tuner trained up to 1,000 epochs while production stops at 240 s, so parameters were not chosen for the way production trains them.

### Deep-learning tuner put behind the gate

*Page: [tuning](tuning.md)*

Decided: this run's best trial replaces the served parameters only if it beats them and Predictor.py's defaults, trained and scored on the same days with the same budget, by one standard error; the defaults are served back when they score above the incumbent.

Finding: the standard error is taken over warm-started retrains on almost the same history, so one SE is a floor, not a test; the validation split (the last 20% of each retrain's ten years) contains the lockbox period and is not withheld. The references cost one or two extra full trials per study.

### Gate for the deep-learning tuner

*Page: [roadmap](roadmap.md)*

Built: `HyperoptDeepLearning.py` got a gate, with resume, per-study saves, pruning and production's 240 s training budget.

Finding: its validation split still contains the lockbox period; the gate records say so.

## 5 November 2026

### Operations text moved out of the README; stale points found

*Page: [operations](operations.md)*

Built: the operations text was moved out of the README word for word into `docs/operations.md`.

Finding: the check of that day found the library list incomplete and the pip lines pinning TensorFlow 2.18 against 2.16.2 in `requirements.txt`; `Dockerfile` pins differing the same way, `Dockerfile.gpu` unmentioned; `npm run build:web` missing from the Node steps.

Finding: runs are started by the server's scheduler, not cron; `LSTM.py` is `src/LSTM.py` and `GRU.py` does not exist; shares quotes come from Yahoo's chart on the Euronext listing, not Nasdaq, and a share week follows the Euronext sessions.

Finding: the production pm2 process is named `sequencePredictor`, not `predictor`; `COUNCIL_ACCESS` and `COUNCIL_API_HOST` were undocumented; `npm test` (then 15 Node tests and the Python self-checks) is the test suite and `sequenceToPredict_*.json` does not exist.

Finding: `Council_Integration.md` in the repository root describes wiring the old server-rendered Council page, which `/app/council` replaced.

### Tuning text moved out of the README

*Page: [tuning](tuning.md)*

Built: the tuning text was moved out of the README into this page word for word on 5 Nov 2026, with a list of the points a check against the code found out of date.

Finding: cron and `runHyperopt.sh` were replaced by the server's scheduler (`jobs.js`); the Saturday chain runs HyperoptStatistics, HyperoptBoost, HyperoptRLTicket, HyperoptEnsemble, HyperoptQuantum, TrainMetaLearner, keno subset tuning.

Finding: the text still said the ensemble and deep-learning tuners write without a gate (gated 15 Oct and 6 Nov).

Finding: `HyperoptBoost.py` tunes six strategies, not one; GARCH and Regime HMM cover all four market games.

Finding: "the 8 base models" of the meta-learner was outdated (Chronos, the market rows); `meta_learner.joblyb` was a typo for `.joblib`; the trainer runs after HyperoptQuantum in the chain.

### Models text moved out of the README

*Page: [models](models.md)*

Built: the models description was moved word for word from the README into docs/models.md.

Finding: a comparison with the code on that day found five groups of statements no longer true; they were listed under "Out of date" instead of being rewritten, so that nothing changed meaning unseen (see the following entries).

### Out-of-date check: main idea named only lotteries

*Page: [models](models.md)*

Finding: the page's main idea named only the lottery games. Missing were the market games (crypto, shares and their week games) and the fact that money was no longer scored on Keno and Pick3 alone: Joker+ had a payout table, and Lotto, EuroMillions and EuroDreams were scored on each draw's prize table (`src/PrizeTables.py`).

### Out-of-date check: TCN and unified rows were live

*Page: [models](models.md)*

Finding: `TCN Base Model`, `UnifiedLstmTcn Model` and `UnifiedLstmGruTcn Model` were live rows; the sentences saying TCN was never exercised and every game was hard-coded to `lstm_model` were outdated.

Finding: still true on that day: `SelfAttentionBlock` in `LSTM.py` was unused and `num_lstm_layers` had no effect on the built network.

### Out-of-date check: boosting constant name

*Page: [models](models.md)*

Finding: the page called the shared key list `BOOSTING_PARAM_REFIXES`; in `src/BoostingBase.py` it was `BOOSTING_PARAM_SUFFIXES`. Six boosting rows existed, all with `score_numbers`.

### Out-of-date check: combination section incomplete

*Page: [models](models.md)*

Finding: the row list in "How predictions are combined" was incomplete; keno served all six ticket sizes (`use_5` to `use_10`), not `use_10` alone; the meta-learner's base models also included Chronos (TimesFM opt-in) and, on the markets, the four market rows.

Finding: the sentence "Also skipped for Pick3" on the MetaLearner row had been restored from git on 5 Nov, dated from August 2026 and had not been re-checked.

### Out-of-date check: runs started by the server scheduler

*Page: [models](models.md)*

Finding: `runPredictor.sh` and cron no longer started the prediction runs; the scheduler inside the server (`jobs.js`) did.

### Vikinglotto joined the prize-table games

*Page: [scoring](scoring.md)*

Decided: Vikinglotto was scored in euro at 2.00 EUR a grid (six numbers and the viking number) once its tier names were confirmed; one correct number already paid the price back.

Built: its tables filled in on the first daily run after the deploy; until then the game ranked on hits. The Home summary showed the best row by money for the four games.

### History pages show profit for the prize-table games

*Page: [scoring](scoring.md)*

Built: `draws.js` (`PRIZE_GAMES`) mirrored the Python scoring ticket for ticket: each ticket's profit of one grid, a draw's and a month's profit over the grids the table could score; a ticket that is not a full grid, or a draw without a table, showed no profit.

### Scoring page moved out of the README; stale points listed

*Page: [scoring](scoring.md)*

Built: the scoring text was moved out of the README word for word.

Finding: the check of that day listed three stale points instead of rewriting them: "both payout games" (three fixed-table games and four prize-table games existed); "Keno/Pick3 rank on profit, the others on hits" (Joker+, Lotto, EuroMillions and EuroDreams ranked on the profit bound too); multi-pick step 4 (the prize per rank per draw was stored; only the euro value of a 7- to 9-number system play was missing).

### Research page moved out of the README; stale points listed

*Page: [research](research.md)*

Finding: the 5 Nov check of the moved text found: Chronos is a base model too, so "eight base models / seven scores" were outdated; pick3 was tuned on the slot-hit bound, not the payout; Q2 and the negative controls read as proposals but were built and ran every Sunday; the lockbox example dates were illustrative (the real file holds 2025-12-01 to 2026-02-28); `current_era` also cut lotto; keno served all six sizes; Q0 was done except the dead LSTM layer-count setting, Q3 and Q4 and the suggested project structure were not built.

### Out-of-date check of the markets page

*Page: [markets](markets.md)*

Finding: the page moved out of the README word for word still described Stooq/Nasdaq prices and the NVDA/AAPL/MSFT/ASML universe (current: Euronext download plus Yahoo back-build; Shell, ING, AB InBev, KBC, UCB), omitted the tables `meta`, `intraday_bars` and `ticket_published`, and described the pre-app pages (History page, New predictions) instead of the app's Crypto, Shares and admin workbench.

### Scheduler after cutover

*Page: [roadmap](roadmap.md)*

Finding (check of 5 Nov 2026): item 8 was done: 13 jobs (2 daily, 7 in the Saturday chain, 4 Sunday controls) and production ran with `SCHEDULER=on`.

Finding (check of 15 Nov 2026): 15 job entries: three daily predictors since 8 Nov (crypto 00:05 UTC, lottery 06:00 Brussels since 9 Nov, stocks 18:05 on weekdays), seven chain steps, four Sunday controls and an on-demand backtest job; the Sunday controls can run on the CPU worker with the server as fallback. The per-game predictor job was half done (three group jobs); no mail on failure.

### Vikinglotto in euro

*Page: [roadmap](roadmap.md)*

Built: Vikinglotto is scored on each draw's prize table like Lotto, EuroMillions and EuroDreams. The best-combination search, the tuners and the meta-learners still rank those four games on hits.

### Roadmap moved out of the README and checked

*Page: [roadmap](roadmap.md)*

Built: the roadmap items moved word for word from the README to `docs/roadmap.md`, with an "Out of date" list of what the check of that day found.

Finding (check of 15 Nov 2026): of about 60 checkable claims 16 were stale or superseded, most in items 1, 2, 7 and 8; item 4 (markets) had no section on the page; the research notice half of the "beginners' page and notice" item was built (a sticky footer on every page, 5 Nov 2026).

Decided (15 Nov 2026): the page lists open items only; decisions, measurements and findings move to the changelog.

## 4 November 2026

### Vikinglotto winner counts checked against the tier reading

*Page: [scoring](scoring.md)*

Evidence: on four draws the Belgian winner counts fitted the odds of the tier reading ('k' = k numbers without the viking number, 'k+Fav' = with it, '6/' = all six whatever the viking number).

## 3 November 2026

### RL ticket special column taken from the day's vote

*Page: [models](models.md)*

Decided: the RL ticket's special column (EuroMillions' two stars, EuroDreams' dream number, Vikinglotto's viking) is the value(s) the day's other rows put there most often (`RLTicketModel.voted_specials`, ties to the smaller value).

Why: the row's ticket had to be a grid that can be played and scored on the prize tables.

### Lottery profit read from each draw's prize table

*Page: [models](models.md)*

Finding: from 3 Nov 2026 Lotto, EuroMillions and EuroDreams were scored on each draw's prize table (`src/PrizeTables.py`).

### Lotto, EuroMillions and EuroDreams scored in euro

*Page: [scoring](scoring.md)*

Decided: the three games were scored in euro from each draw's own prize table (`src/PrizeTables.py`, `<game>-prizes.json`), since their prizes are pari-mutuel and no fixed table exists; the draw API carried the tiers back to at least 2015.

Decided: a row's profit was one grid of its own ticket at the draw's price; a tier nobody won was valued at the announced jackpot (top tier) or the tier's median over the draws where it paid; EuroDreams' annuities counted at their rule value; the raffles (Lucky Lotto, My Bonus) were not scored.

Built: the report ranked these games on the capped profit bound, so one jackpot could not carry a row; a draw without a table had no bet.

Decided: the combination search with its control, the tuners and the meta-learners stayed on hits; the combination search would have needed every ticket scored against every other draw's table.

### Old seven-value Lotto tickets trimmed to six

*Page: [scoring](scoring.md)*

Decided: the statistical Lotto rows of 8 Nov 2025 to 13 May 2026 had stored a 7th value, a guess at the bonus column that no grid plays; the one-time `TrimLottoBonusGuess.py` cut it from the day files, with a backup. Until it ran, those rows played their first six.

Finding: RL Ticket rows before 3 Nov 2026 lacked their full special column and so had no bet on those draws, hits only.

## 2 November 2026

### Order card switched on for users

*Page: [operations](operations.md)*

Decided (31 Oct 2026): `markets.ORDERS_SHOWN_FROM` was set to 2026-11-02; the user pages showed the order card from the crypto day card of Monday 2 Nov and the week starting that day, the first full week with recorded publication times.

Decided: no shadow period, because the pages had no users yet; the gate is the card's day, not the clock, and Admin showed the order book throughout.

### Shares game moved to five Euronext shares

*Page: [models](models.md)*

Finding: the shares game covered five Euronext shares from 2 Nov 2026.

### Probability order for the other number games

*Page: [scoring](scoring.md)*

Decided: EuroMillions, EuroDreams, Vikinglotto and keno rows stored their mains most probable first as well, without extras; stars, dream and viking numbers stayed in place, every keno ticket and subset was ordered, the positional games kept their slots.

Why: the order shows whether the lower-rated places hit about as often as the top ones, which is what a fair game predicts.

Built: a deep-learning row ranked by its main positions only, since a star's softmax shares labels with the mains. Day files before 2 Nov 2026 kept small-to-large tickets. The users' Home showed each game's top five tickets in the stored order.

## 1 November 2026

### Q0 band refreshed monthly

*Page: [research](research.md)*

Decided (30 Oct 2026): `NullControls.py` runs on the first Sunday of the month only; between two first Sundays the Controls drawer and the weekly reading show the latest band with its date.

Why: the band is context only since the per-row test.

### Euronext switch tool tested

*Page: [markets](markets.md)*

Built: `SwitchSharesEuronext.py`: dry run by default; `--apply --backup` refuses while `process.lock` names a live process, on code that is not the Euronext universe, or when the switch was already made; it archives files and both databases, removes the Nasdaq record, keeps `data/readings/`, installs the five shares and fetches and back-builds their bars.

Evidence: on a `cp -a` copy of production: 100 paths (283 files), 19 studies, crypto untouched, 2,773 bars a share from 2016-01-04, archive byte-identical.

## 31 October 2026

### Order rows written from the reader's side

*Page: [operations](operations.md)*

Decided: the open-positions table stayed as it was, with every cell an instruction: Buy says what to do without the coin, Sell what to do with it; the full "If you ..." branches moved to the row's hover text and "How to read this", and the Admin workbench kept every detail.

### Newcomer entries on a roll day

*Page: [operations](operations.md)*

Decided: on a day the day book rolls a position, the card shows two branches ("If you bought ... yesterday" and "If you did not buy ... yesterday"), and each such card books a newcomer entry in a separate ledger (`MarketOrders.newcomer_entry`), never added to "Following this card so far".

Why: a reader who had not bought the day before used to read "no new order today".

Decided: a newcomer position rolls exactly like the main position and shares its limit and fill scan from its roll card on.

Evidence: on the 13-30 Oct back-test (scratch copy, times estimated) the edge book rolled once and booked one newcomer entry (25 Oct BTC, -0.07 USDT against -0.57 for the position next to it); mid booked 4 (+1.22), fixed 10 (+1.88). A mechanics check, not evidence.

### Shares run moved to 18:30 on weekdays

*Page: [operations](operations.md)*

Decided: the shares got their own run at 18:30 Monday to Friday, separate from the 09:00 run of every other game; it never starts the weekly plans.

Why: Euronext opens at 09:00, before the morning run's cards could be up, and its day is complete after 18:00, so the card is up the evening before.

### First weekly chain under the per-tuner margins

*Page: [tuning](tuning.md)*

Finding: the first weekly chain under the 27 Oct margin rules ran on Saturday 31 Oct 2026.

### Shares moved to Euronext

*Page: [markets](markets.md)*

Decided: the shares game moves from NVDA, AAPL, MSFT and ASML-USD to five Euronext shares a Belgian investor can buy: Shell and ING (Amsterdam), AB InBev, KBC and UCB (Brussels); the Nasdaq record is removed, not kept.

Built: source `euronext` (about two years per answer, kept after 18:00 Brussels), a one-time Yahoo back-build since 2016 (`--back-build`), the Yahoo live quote (Euronext's live endpoints answer encrypted), the Euronext calendar checked against every session of the five shares 2016-2026, five slots, and an own evening run so the card is up the evening before its session.

Decided: money is 1,000 EUR a position in whole shares at Bolero's costs plus the 0.35% stock exchange tax, about 0.85% a leg; crypto keeps 100 USDT and 0.1%. The return-unit P&L (`FEE`) is unchanged because it scores calls, not money.

Finding: a daily round trip needs about 1.7% to break even; in the self-check's synthetic market with 1.5% daily moves even a perfect model loses on its daily book. The fee tiers above 1,000 EUR were as remembered, not re-read from the tariff sheet.

## 30 October 2026

### The null band became monthly

*Page: [operations](operations.md)*

Decided: `NullControls.py` runs only on the first Sunday of the month (Sunday day 1 to 7), from Sunday 1 Nov 2026 on; the other three controls stayed weekly. The job became *Monthly controls: null histories (Q0 band, context)* with `monthly: { since: '2026-11-01' }`.

Why: the band took about 14 hours and was context only since Q0 became the daily report's per-row test.

Built: the band became the plan's first job, so the last job, whose finish writes the week's reading, is `MarketRows.py`; the reading is written every week and carries the latest band with its own date when there is no fresh one.

Finding: on a first Sunday the three weekly controls (about 3 hours together) start after the band, so they and the reading land in the early hours of Monday; a catch-up started late on Monday could leave the reading past Tuesday 09:00.

### Crypto order book decided, intraday store added

*Page: [operations](operations.md)*

Decided: the crypto day and week cards tell a reader exactly what a paper book does: buy at market when the card appears, a sell limit at X, sell at market at a deadline or on the week's daily-call exit. `src/MarketOrders.py` booked that rule next to the existing books, none of which changed, exported as `trading.orders`.

Why: daily bars cannot support it; neither the price when a card appears nor whether the day's high came after it is in a daily bar.

Built: the store gained `intraday_bars` (Binance 1h bars from 12 Oct 2026, 1m bars in a window around every card publication) and `ticket_published` (first seen only; not stamped when the export comes more than three hours after `madeAt`).

Built: the history since 13 Oct came from a one-time `python3 -m src.MarketOrders --backfill 2026-10-13`, since an export reaches back three days only.

### Order book rules D1-D7

*Page: [operations](operations.md)*

Decided: entry at the open of the first 1m bar at or after publication (before 30 Oct `madeAt` + 15 min, flagged "estimated"). No order when X is less than 0.30 % above the base close, at or below the price, or less than 0.30 % above it. A limit fills at X only on a high of X × 1.0005.

Decided: D1 the deadline is the publication of the next card of the same game, 12:00 UTC the next day (Monday for the week) at the latest, not 00:00 UTC, which is no reader's moment in Brussels. D5 a day position called up again with a new limit at least 0.30 % above the price is rolled without fees.

Decided: D4 the week buys only when the week call and Monday's daily call are both up; D2 it sells at the first later day card that turns flat or down; D3 it never buys back that week. D7 late entries are a separate ledger, shown Tuesday to Sunday while both calls are up, the price at least 1 % below X and the deadline at least 24 h away.

Decided: money is `cash_pnl` with 0.1 % on both legs and a sized row's size. A missing bar makes an order pending, never guessed.

### Limit variants pre-registered

*Page: [operations](operations.md)*

Decided: D6 three variants of X were booked for Admin: `edge` (the predicted bin's lower edge), `mid` (the bin's representative return) and `fixed` (entry plus 1 % a day, 4 % a week, a control). `edge` was pre-registered in `ORDER_VARIANT_LOG` as the primary before the back-test was read, because a right call then fills.

Decided: a switch of variant is a logged decision at one review (60 live day orders or 31 Jan 2027, whichever is later; a paired per-order comparison whose lower bound is above 0), never a "best so far".

### Order book back-test: a mechanics check

*Page: [operations](operations.md)*

Evidence: on a scratch copy (16 day cards of 14-29 Oct, three week cards) the edge book placed 8 day orders and skipped 8, half of the skips because the price was already at the limit when the card appeared; 15 of the 16 cards were BTC bin 6 from GARCH.

Evidence: +3.75 USDT for the edge book against -6.41 for the old daily book on the same days and -58.46 for buying every coin at the card. The week book bought one coin in two closed weeks (ETH, sold the next morning on a down daily call); most week-up coins never got Monday's daily trigger.

Finding: this checked the mechanics and nothing more.

### Default still served back when challenger has no SE

*Page: [tuning](tuning.md)*

Decided: the default is served back when it beats the incumbent by the revert margin even when the challenger has no standard error.

Why: that comparison does not involve the challenger.

Finding: from 27 to 30 Oct such a row reverted nothing.

### Boosting tuner got its own CheckpointPruner

*Page: [tuning](tuning.md)*

Built: a trial is judged only at half and at three quarters of the scored days, on its partial score at that day, and only against the completed trials of this run.

Why: Optuna's pruner judged the best partial so far, which a lucky first stretch kept up after it faded; and earlier weeks' trials, fitted on another window, set the bar in a study reused every weekend.

### Row-test replay applies the since.json freeze

*Page: [research](research.md)*

Decided: the first replay flags only on or after the `since.json` freeze; an entry kept without `testFrom` is reset once by the next run.

Evidence: the replay without the freeze followed 8 rows and decided 6 *not confirmed* (keno 3, pick3 2, EuroDreams 1); production's first replay (28 Oct) ran that way. On production's 29 Oct record the 28 Oct verdicts on rows flagged before 27 Sep were withdrawn; keno MarkovBayesian followed from 27 Sep on 215 draws, pick3 LightGBM from 11 Oct, EuroDreams LaplaceMonteCarlo from 25 Oct; pick3 UnifiedLstmGruTcn, flagged on 27 Sep itself, stayed *not confirmed*.

### Dirichlet prior on the HMM transition matrix

*Page: [markets](markets.md)*

Fixed: the M-step takes the posterior mode under one pseudo-transition per cell (`TRANSITION_PSEUDOCOUNT`): (expected transitions + 1) / (row total + K), so no exit that a week game's roughly 100 rows never showed is fixed at 0. On a daily game's roughly 1,000 rows it moves a probability by about 1/rows.

## 27 October 2026

### Sunday plan: Q2 with weekly seeds, null job renamed

*Page: [operations](operations.md)*

Decided: randomness discrimination ran `-n 20 --seed weekly` for every game, and the `NullControls.py` job was named *Weekly controls: null histories (Q0 band, context)*, its band no longer a label.

Evidence: the Q2 run went from about a quarter of an hour to about 80 minutes, so the first Sunday read as over its usual time once.

### Margins in standard errors for every tuner

*Page: [tuning](tuning.md)*

Finding: a gain of 0 let noise through every week. On 24 Oct the statistical tuner replaced 30 of its 73 rows, every one by less than one standard error (median 0.23 SE, largest 0.86; four with the incumbent's very hit mean).

Decided: statistical (all strategies, GARCH, Regime HMM, `KenoSubsetTuning`), RL ticket and RL position: k = 1, revert by any gain. Ensemble: k = 1 as before, plain vote back by any gain. Quantum: k = 2.5, revert keeps the margin. Boosting unchanged (k = 1, revert at the margin). Records carry `margin_se` and `revert_margin`.

Why: the untuned default is the unselected reference; going back to it costs nothing in expectation on a row without skill.

Evidence: replay of production's 312 gate decisions of 17-18 and 24-25 Oct: statistical replacements 27 and 30 became 3 and 0 (reverts 6 and 0 became 7 and 0); RL ticket 6 and 3 became 0 and 0 (reverts 0 and 1 became 5 and 2); quantum 15 and 5 became 0 and 0 (reverts 5 became 2 on 25 Oct); boosting unchanged.

Finding: one SE is a bar on a best-of-15 selection, not a calibrated test. Over 26 Sep - 24 Oct it would have let 4 of about 242 statistical row-weeks through; GARCH and Regime HMM won by 0.06-0.47 SE; the RL default drifted 0.36 SE in a week, so part of the reverts is noise.

### Quantum gate margin raised to 2.5 standard errors

*Page: [tuning](tuning.md)*

Decided: `--gate-se-margin` 2.5 for the quantum tuner (1 until then), without a refit confirmation (zero cost).

Evidence: a single fit's score moves about 0.9 SE with its seed alone; the defaults drifted 1.28 SE in a week; the fifteen replacements of 18 Oct lost a median 1.41 SE on 25 Oct. A fair-game simulation replaces 2-5% of rows a week at 2.5, against 34-46% at 1.

### Ensemble plain vote served back by any gain

*Page: [tuning](tuning.md)*

Decided: `--gate-revert-margin` 0 for the ensemble tuner.

Why: the plain vote is a fixed reference, not picked from trials.

Evidence: pick3's served selection [LaplaceMonteCarlo, Markov] trailed the plain vote two weeks running (−2.1734 against −1.6841, −2.8680 against −2.6982) and stayed served on the challenger's 1.30 and 1.12 margin.

### Every gate fails closed without a standard error

*Page: [tuning](tuning.md)*

Fixed: with k > 0 a challenger without a standard error (None or 0) is never written ("no standard error - kept").

Finding: until then the margin fell back silently to `--gate-margin`, 0.

### RL Position sit-out measured in standard errors

*Page: [tuning](tuning.md)*

Decided: the served sizing is used only when its score (mean − 1 SE) is above max(`--gate-margin`, one standard error of its own), i.e. mean money per position more than two standard errors above 0; a sizing without a standard error sits out; no exposure floor.

Built: the record adds `sit_out_floor`, `sit_out_se_margin`, `served_mean_size`, `served_mean_nonzero_size`.

Evidence: on 17 and 24 Oct none of the eight market-weeks cleared it, where production served a sizing in 2 and 3 of the 4 markets (crypto on 24 Oct: +0.0084, SE 0.0128, mean size 0.0225, replacing an incumbent at +3e-19 that bet on one day of 40).

Finding: t > 2 on a best-of-15 sizing is a minimum bar, not a calibrated test.

### Tuning gates drawer shows margins and sit-out

*Page: [tuning](tuning.md)*

Built: the admin Tuning gates drawer shows each row's margin as "margin X = k SE", groups the chip by k, gives a margin-free revert its own line and the RL Position row a *sits out* chip with its reason (`gates.js` `describe()`; `marginSeCounts` on the Tuning page and the This week tiles).

Finding: older records lack the new keys and read null.

### Lottery games ranked on the live record

*Page: [scoring](scoring.md)*

Decided: a row's draw counted in its live record only when its ticket was saved before that draw's sales close (`src/Liveness.py`, `src/drawClose.json`); the lottery games, the users' top five and the point-in-time History ranking (`rankhistory.js`, `CACHE_VERSION` 2) moved to that record.

Why: history rebuilds and late runs had written tickets after the sales close and some tickets had been rewritten after the draw, so the all-draws record counted tickets nobody could have played.

Evidence: the closes are the draw API's `drawTime`, wagers stopping one second before it; checked over a year for Lotto, EuroDreams, keno and Pick3 and over six weeks for EuroMillions, Vikinglotto and Joker+.

Finding: ranking on the live record changed the best row of Vikinglotto (MarkovBayesian to MetaLearner, on exactly the 10 live draws the guard asks), keno (QuantumVQC to HybridStatisticalModel) and Joker+ (MetaLearner to LightGBM).

Decided: a game whose liveness could not be judged read "unchecked" and was never ranked on its live record, so a one-day git failure did not become the users' history. The point-in-time cut-off became 15:00 Brussels time or the sales close when earlier.

### Readers left on every stored ticket

*Page: [scoring](scoring.md)*

Finding: the combination search, the phase-shift analysis, `HyperoptEnsemble.py`, `HyperoptRLTicket.py` / `src/RLTicketModel.py` and `src/RLPositionModel.py` were not moved to the live record and still read every stored ticket; the market games kept their day-level check.

### Since record counts live tickets; no band on rankings

*Page: [scoring](scoring.md)*

Decided: the forward record counted the live record only, falling back to the stored rows for a game whose liveness could not be judged.

Why: not every stored day had been predicted before its draw.

Decided: from the same day no chance band labelled any ranking column; the per-row chance test became its own card.

### Per-row chance test replaces the band as a label

*Page: [research](research.md)*

Decided: every row is tested on its own live draws (`src/RowChance.py`): exact fair-draw null for lottery, block permutation for markets, Holm over the family, a row followed from its first flag and judged once on new draws (confirmed at p < 0.01). The band labels and greys no row and is context in the Controls drawer.

Why: the band says how the best of eight untuned rows looks on 120 fair draws and nothing about one row on its own record; with the rows' own tickets and fair draws it showed at least one row above in 98% of lotto weeks.

Evidence: replayed on a copy of production on 27 Oct, no row held and none was confirmed in any game; 5 rows read under 5% across eleven games against about 10 by chance. About 2 s for the first run, under 1 s a day after. Readings written before 1 Nov 2026 read *band rule*.

### Q2 verdict version 2: power rule and seed-count bounds

*Page: [research](research.md)*

Decided: one power rule in `controlRules.json` (`few_windows` 250 held-out windows, else *too few draws*); bounds from the seed count (null mean + k sd, k = t(n-1) x sqrt(1+1/n): 5.23 at 3 seeds, 2.43 at 10, 2.19 at 20), the shuffled bound the same way; fewer than 2 scored seeds reads *failed*; twenty seeds a week for every game (about 80 minutes). First weekly run 1 Nov 2026.

Why: on unchanged histories 6 of 11 labels changed between 18 and 25 Oct. Lotto's 3-seed thresholds came out 0.570, 0.572 and 0.751 against 0.686 ± 0.021 on 20 seeds, and *too few draws* came from the run itself (a band reaching 0.8).

Evidence: under the windows rule EuroDreams and Viking Lotto (150 windows), the shares week (208) and the crypto week (108) read *too few draws*. On 4,000 resampled weeks of 20 seeds: no false *above* on the seven lottery games, 0.06 label changes a week (all shares), crypto *above* in 99.7% of weeks. On the 26 Oct histories lotto read 0.573 against 0.686 ± 0.021 (*within*), crypto 0.938 against 0.622 with a shuffled bound of 0.899 (*above*). A paired test by seed was measured and left out as anti-conservative.

### Sit-out floor raised to one standard error

*Page: [markets](markets.md)*

Decided: the served sizing must beat 0 by more than one standard error of its own score (`position_sit_out`), instead of any bound above 0.

### Null band became context; later monthly

*Page: [roadmap](roadmap.md)*

Decided (27 Oct 2026): the null band of the ranking became context only, when each row got its own chance test.

Decided (1 Nov 2026): `NullControls.py` runs on the first Sunday of the month only; the other three Sunday controls stay weekly.

Finding (check of 5 Nov 2026): the "next reading" dates in the item were past; the readings ran weekly from 5 Oct 2026. By 15 Nov 2026 the reading is written by the scheduler when the Sunday plan's last job finishes (`readings.js`).

## 26 October 2026

### Cleanup of the old page code (batch 6b)

*Page: [operations](operations.md)*

Built: the old page handlers and everything only they used were removed with their tests: the server's pages and their scoring imports (`draws.js` kept the one copy of the scoring), the market workbench page and its chart client, the Council page, the account, users, activity, jobs and What's new pages with their form posts, and `help.js`.

Evidence: `server.js` went from 1761 lines to about 110 and only wires modules; `test/server.test.js` checks the routes, their order, that none of the removed ones is back and that loading the file starts nothing.

### Keno sub-selection tuning joined the weekly chain

*Page: [operations](operations.md)*

Built: `HyperoptStatistics.py -g keno -s KenoSubsetTuning` became the chain's seventh and last step, because it scores the artifacts the retrain has just written.

Built: with two steps running the same script, the job holding `process.lock` was named by script and arguments (`jobs.jobOfCmdline`, also used by the run banner), and the test matched the shell mirror on whole lines.

Built: the job carried `since: '2026-10-26'`, so *This week* expected it only from that weekend on; the admin pages counted the `KenoSubsetTuning` gate record as the keno step's decision by its row.

Finding: the job list reaches production only with a server restart, which had to come before the chain of Saturday 31 Oct was queued; otherwise that weekend would have run no keno sub-selection tuning.

### Keno subset tuning moved to the chain's last step

*Page: [tuning](tuning.md)*

Decided: a plain statistical run leaves out `KenoSubsetTuning`; it runs as the chain's own last step after `TrainMetaLearner.py`.

Why: inside the first job its day table read the keno meta-learner artifacts and the weighted vote a week old, and the retrain then replaced the artifacts it had just tuned on.

Evidence: the statistical job became 11-13 minutes shorter; the new step takes about a quarter of an hour.

Built: `HyperoptEnsemble.py` writes the keno slicing it scored with as the row's own `subsetEnsembleSubsetMode` / `subsetEnsembleSubsetTemperature` and records it as `kenoSlicing`; the next run reads past that pin, so the row follows the weighted vote a weekend behind; keys set by hand are kept.

### Boosting prune percentile corrected to 75

*Page: [tuning](tuning.md)*

Fixed: `--prune-percentile` defaults to 75 (25 until then), so only the bottom quartile is stopped.

Evidence: costs at most +0.46 to +0.65 h on the ~10.4 h boosting run, for up to 479 completed trials.

### Lockbox days withheld in every row tuner

*Page: [tuning](tuning.md)*

Decided: no score that decides what is served counts a lockbox day: trials, references, the standard error behind a margin, `modelScores` and the keno day table. Fitting still uses those days. Every gate record carries `lockbox_days_withheld`.

Finding: until then the row tuners scored the newest draws regardless, and only some printed a `LOCKBOX WARNING` when their window overlapped the period.

### Measurement: how much of the stored history was live

*Page: [scoring](scoring.md)*

Finding: on the production history of 26 Oct 2026, of 12,170 scored row-draws 7,301 were live as stored, 2,018 had been rewritten after the draw (recovered) and 2,851 were back-built or late; 502 of 1,124 draws were fully live as stored; no draw after 10 Sep 2026 was back-built or late.

### Lockbox withheld in the four row tuners

*Page: [research](research.md)*

Decided: `HyperoptStatistics.py`, `HyperoptBoost.py`, `HyperoptEnsemble.py` and `HyperoptRLTicket.py` withhold the lockbox days from selection (trials, gate re-scores, standard errors, `modelScores`, the Keno subset day table, the boosting pruner's steps) through `src/Lockbox.py`; fitting on them stays allowed. `TuningControls.py` withholds the same days and compares `lockbox_days_withheld`.

Why: until then two tuners only warned and two did not look, so every score that decided what was served counted those days and the meta-learners' lockbox evaluation rested on rows tuned inside it.

Evidence: windows reached into the period by 22 of 90 tuning draws (euromillions, lotto, eurodreams), 12-13 (vikinglotto, week games), 25-26 of the ensemble's ~100 days, 6 of vikinglotto's 40 RL ticket days. Scored days after the change: 68 of 90 (lotto's served Markov SE 0.0765 to 0.0861), 78 for vikinglotto, 78 and 77 for the week games, 74 of lotto's 99 ensemble days, 34 of 40 RL ticket days.

### Shuffled market control re-cuts its bins

*Page: [research](research.md)*

Fixed: the shuffled market history reorders the returns and re-cuts the bins by the causal rule, so bin frequencies move a little (total variation 0.006-0.035 over the Q2 window). Before, days kept the bins their returns were cut with in their original place. The series of the shuffled market control breaks at this date.

### HMM passes redone in log space

*Page: [markets](markets.md)*

Fixed: a forward or backward pass whose normaliser underflows, and a filter or validation pass that flushed a reachable regime, are redone in log space; the validation slice is scored inside one forward pass; the mixture takes the exact log of the predicted weights.

Finding: a K=4 candidate on about 100 weekly rows could end with an absorbing regime, the others 890-1,060 nats below; a later row summed the scaled step to 0, giving 0/0 warnings, a ValueError and K=4 silently dropped. Seen in the 10 Oct cryptoweek study (trial 6) and two 18 Oct null controls; another window was scored 4,539 nats too low without error.

Evidence: K=2 won in every replayed case, so no served forecast changed; trial 6's K=4 scores -4,047 nats exactly, not -79,627. On served parameters 1 forecast filter in 192 takes the log path and moves by about 1e-12.

Finding: not hardened: an E-step that flushes a state without underflowing (5 of 12,000 fuzz cases, none in about 5,000 real E-steps).

### Frequency baselines under the proper score

*Page: [markets](markets.md)*

Built: `MarketRows.py` scores `random`, `column_frequency` and `global_frequency` by the log-score (add-one smoothing) and every row carries a `vs_frequency` interval; Admin > Controls shows a Beat the frequencies column.

Why: beating uniform is not skill, because the bins are equally likely only over the whole history.

Evidence: on the 25 Oct windows the column frequencies alone beat uniform by +0.068 a day on crypto and +0.014 on shares; on sharesweek `global_frequency` beats `column_frequency` by +0.011.

### Shuffled market control re-cut causally

*Page: [markets](markets.md)*

Fixed: the shuffled control reorders whole days of returns and cuts their bins by the game's causal rule; before, shuffled days kept the bins cut in their original place.

Finding: over the last 120 game days the old bins disagreed with a causal re-cut on 14-28% of slots (agreement 0.72-0.76 crypto, 0.82-0.86 shares, 0.73-0.84 cryptoweek, 0.82-0.86 sharesweek), so GARCH and the HMM rows were scored against bins they could not have predicted.

Evidence: estimated on the 25 Oct seeds, classical suite: crypto 0.872 to 0.813, cryptoweek 0.870 to 0.801, shares 0.634 to 0.612 against a real 0.621, sharesweek 0.544 to 0.511.

Decided: the market Q0 and Q2 shuffled values are a break in the series from the first Sunday run with the change.

### Row tuners withhold the lockbox on week games

*Page: [markets](markets.md)*

Fixed: the row tuners withhold the lockbox weeks from every score; before, the tuner warned and tuned on them anyway. The week games' windows score 78 and 77 weeks until they move past February 2026.

### Items 1 to 3 outlived their pages

*Page: [roadmap](roadmap.md)*

Finding (check of 5 Nov 2026): items 1 to 3 described the old pages, deleted on 26 Oct 2026. The best-combination card moved to Admin > Models; accounts are managed at `/app/admin/people`.

Finding (check of 15 Nov 2026): every signed-in reader can change their own password on `/account` (current password required, the same lockout); there is still no reset without the current password. A user sees the slim user view; the History pages no longer exist as such.

## 25 October 2026

### One-member votes infeasible; market vote weights

*Page: [tuning](tuning.md)*

Decided: a weighted combination that one member outweighs is infeasible like a one-row subset; a served selection in that state is scored as nothing with a note naming the member. On the markets XGBoost + LightGBM alone are infeasible.

Built: the gate record gained `effectiveMembers` and `weightedEqualsFlat` (crypto, shares and sharesweek were "weighted" with every member at 1.0 that day).

Built: on the market games the vote is weighted by each candidate's own score on the run's window (`member_scores`, `subset_weights` to [1, 2]), written as `subsetEnsembleWeights` whatever the gate decides, raw values in `memberScores`.

Why: `modelScores` on the markets cover only the four statistical rows.

Evidence: simulated on that day's files the weights alone lifted crypto's served selection from −0.38 to −0.08, within one standard error of the best challenger; with a weight per member only flat pairs stay in the market search (108 infeasible combinations on crypto, against 41).

Finding: the market plain vote the gate compares with is therefore no longer exactly the served `WeightedEnsemble Model`, which keeps `modelScores`.

### LSTM Smoothed Model added as a second row

*Page: [models](models.md)*

Built: `LSTM Smoothed Model` (`useLstmSmoothed`) trains the same network on the same tuned keys with `labelSmoothing` in the loss of both heads, with its own weights and fingerprint in `data/models/lstm_smoothed_model`.

Why: the pair shows what smoothing does to one model.

Evidence: it cost a second LSTM training per game and day, about 150 s on average.

Finding: the `lstm_model` study sampled `labelSmoothing` but scored LSTM Base's unsmoothed loss, so the stored value (0.02-0.10 across the lottery games) was whatever the best trial happened to draw; the market games had no tuned LSTM keys and used the model default 0.1.

### Voter set moved to src/VoteRows.py

*Page: [models](models.md)*

Built: `POSITIONAL_VOTE_DEFAULT_ROWS` moved to `src/VoteRows.py`.

Why: the `RL Position Model` and its tuner had to read the same voter set as the vote rows.

### Market vote ties go to the middle bin

*Page: [models](models.md)*

Decided: on the market games a tied slot goes to the tied bin nearest the middle of the bins, then the lower one, wherever a market vote is taken or scored (WeightedEnsemble, SubsetEnsemble, RL Position Model, `HyperoptEnsemble.py`). The lotteries keep the lowest digit.

Why: the lowest bin is the most bearish call, so lowest-first leaned every tie towards "no long", a direction no voter gave.

Evidence: replayed read-only on the last 30 production day files, the tie-break changed the market ticket on 2-8 days per market.

### XGBoost and LightGBM count as one market voter

*Page: [models](models.md)*

Decided: on the market games `XGBoost Model` and `LightGBM Model` count as one voter, half the weight each when both vote (`MARKET_SHARED_VOTE_ROWS`). The lotteries tune each library on its own and keep two voters.

Why: on the markets both ran untuned on identical defaults (one depth-3 learner fitted twice on the same features), so every market vote counted one call twice.

Evidence: the two rows agreed on 67-77% of slots. Replayed on the last 30 production day files, the one-voter rule changed the market ticket on 8-14 days per market.

### Dominated SubsetEnsemble selection no longer served

*Page: [models](models.md)*

Decided: a weighted selection is not served on a day one member outweighs the others together (`VoteRows.effective_members`); the tuner scores such a selection as nothing. Exact equality is not a copy, a flat vote cannot collapse, and keno is exempt because its played 5-10 number selections are drawn from the vote's own scores.

Why: the dominant member wins every slot the others disagree on, so the vote is that member's ticket under this row's name.

Evidence: pick3's LaplaceMonteCarlo + Markov pair served Markov's ticket on 35 of 35 days; eurodreams' LSTM Base + LaplaceMonteCarlo pair served Laplace's.

Finding: under that day's weights those two rows paused until the next Saturday tuning replaced their selections.

Decided: on the market games the vote is weighted by the tuner's own per-row scores once written (`subsetEnsembleWeights`), and a selection of only XGBoost and LightGBM is one voter and skipped the same way.

### Warm-start guard keeps loaded weights unless beaten

*Page: [models](models.md)*

Fixed: until this date whatever a warm-started training ended on was saved and served, even when no epoch beat the weights it started from, so the rows that memorise (pick3 `UnifiedLstmGruTcn` and `LSTM Base`, the market Transformer and Autoencoder) drifted further from the held-out draws every day. `Helpers.fit_with_warm_start_guard` scores the loaded weights on the validation split before `fit` and puts them back when no epoch beats them.

Built: `last_val_loss`, which `HyperoptDeepLearning.py` reads, became the val_loss of the weights actually served.

### Weights version 2: every row trained fresh once

*Page: [models](models.md)*

Decided: the fingerprints carry `weightsVersion` 2, so every deep-learning row of every game, the tuner's cache included, trained fresh once on its first run after the change.

Why: the guard alone would have frozen weights that had drifted for two months.

Evidence: pick3 UnifiedLstmGruTcn stood at val_loss 3.52.

Finding: most rows trained to the full budget that day, and the deep-learning tickets were expected to change with it.

### Learning check added as a label only

*Page: [models](models.md)*

Built: `src/LearningCheck.py`: after training each deep-learning row is read on its validation windows (`valLoss` against `baselineLoss` minus `margin`; verdict `learns` or `counts-only`; `inputBlind` at 95% identical tickets), stored on the row and in `modelPerformance.json`, shown only on the admin Models pages as a "no better than the frequencies" tag.

Why: on a draw with nothing to learn a network ignores its input and serves the training split's most common value per position, and a memorising row does worse than those frequencies; on the pages both looked like a model at work.

Evidence: pick3's 604/504 came from four rows, sharesweek GNN's 9909 every week. Margins: 0.004 nats for pick3, 0.11-0.16 for lotto, euromillions, cryptoweek and sharesweek, where the bar errs strict.

Decided: nothing ranks, filters, hides or reweights on the label, and the users' pages do not show it.

Finding: on that day's data every deep-learning row was expected to read `counts-only`.

### Narrower Markov box on the week games

*Page: [markets](markets.md)*

Decided: the statistical tuner searches `MarkovMonteCarlo` on the week games at order 1 only, with a minimum transition count up to 3 (cryptoweek) and 5 (sharesweek) (`MARKOV_MC_WEEK_CHAIN_RANGES`); studies keep their names because the objective is unchanged.

Why: on 223 and 425 weekly draws 97-100% of the order-2 and order-3 transitions seen at all are seen once or twice, so the chain is pruned and falls back to plain frequencies; cryptoweek's study had 32 of 45 trials at order 3 and served order 3 / minimum 20, the fallback on every week.

Evidence: the new maxima keep nine of ten columns live over the 90-week window (cryptoweek 92% at 3, 69% at 4; sharesweek 99% at 5, 85% at 6). On cryptoweek the served fallback scored 0.655, the untuned default 0.625 and 26 points of the new box 0.44-0.57.

Finding: the `Markov Model` row's own chain is just as pruned (cryptoweek live on 4% of the window's columns, sharesweek on none) and was left as it is.

### RL Position votes over the ensemble's voters

*Page: [markets](markets.md)*

Fixed: the row's ticket and its two voter features are computed over the `WeightedEnsemble Model`'s voters by the same rule, XGBoost and LightGBM as one voter; before, the stuck deep-learning tickets, the constant OrderStatistics Baseline, the three Regime HMM rows and the aggregates outvoted them.

Evidence: the ticket matched the WeightedEnsemble's on only 2-5 of the last 30 days per market; on sharesweek it replayed GNN's constant [9,9,0,9] on 9 runs.

Built: policy files carry `featureVersion` 2; a file without it is not warm-started from.

### ZeroMean regimes separated again

*Page: [markets](markets.md)*

Finding: from 10 Oct, when the tuner set `regimeHmmFeatures` to `returns`, the ZeroMean row never separated its regimes on crypto, shares and sharesweek (cryptoweek until 24 Oct): with every mean at zero each state began at the same covariance and stayed a copy (weights exactly [0.5, 0.5]). Its readings of 10-25 Oct are of the collapsed model.

Fixed: in that case only (`GaussianHMM._variance_only`) each restart spreads the regimes' starting covariances; crypto's weights became [0.949, 0.05, 0.001]. Every other row and feature set is bit-for-bit unchanged.

### HMM tickets name the median bin

*Page: [markets](markets.md)*

Decided: the three Regime HMM rows' ticket is the bin that holds the mixture's predictive median; GARCH keeps the most likely bin. Probabilities and the proper score are unchanged.

Why: the bins are quantiles of fat-tailed returns, narrow in the middle and wide outside, so a near-zero-mean forecast put most mass in bin 1 or 8 and the side was set by the edges' asymmetry (ZeroMean went long on BTC, ETH and XRP every crypto day and never in shares).

Evidence: on the last 30 scored days exact hits went from 17, 8, 6 of 150 slots (full, ZeroMean, Single) to 28, 29, 27 on crypto and from 22, 19, 9 to 24, 22, 22 on cryptoweek, moving by five or fewer of 120 on the shares games; crypto's full row went from -0.38 to -0.06 summed log return after fees. One month, not a result.

Finding: nearly every HMM ticket moved to bin 4 or 5; the RL Position Model's `regime` feature mixes the two rules until older days leave its window.

### Bins are not equiprobable in every stretch

*Page: [markets](markets.md)*

Finding: the bins are equally likely over the history each day is cut from, not within every stretch: crypto's outer bins hold about 6% of days each and its middle bins 12.6%, shares' outer bins 12.5% and middle bins 8.5%; crypto's two middle bins each held about 19% of the 30 days up to 23 Oct. A row that keeps naming an over-filled bin beats 10% without skill.

Decided: the expanding window stays; the chance levels (10%, 28%, 50%) are documented as the design target.

### OrderStatistics Baseline on positional games: per-column modes

*Page: [roadmap](roadmap.md)*

Fixed: on the positional games (pick3, Joker+, the market games) the baseline's ticket became each column's own mode with repeats kept in their slots (`Baselines.positional_column_frequency_ticket`, ties to the lowest value, one copy shared with the Backtester's positional baseline).

Finding: until then the ticket went through the set-game construction, whose dedupe filled a slot sharing its mode with an earlier slot from the pooled ranking: pick3 served 804 for the per-slot mode 800 and crypto [4,5,3,6,2] for [4,4,5,4,5].

Decided: the set games were unchanged and the row was not restarted; its record and 'since' ran on across the change.

## 24 October 2026

### The switch to the app (batch 6)

*Page: [operations](operations.md)*

Built: `switchover.js` answered every old page address with a 302 to its app page (`Cache-Control: no-store`), and installed the last handlers (404, 500; JSON under `/api/` and `/council/api/`), with the error stack only in the log.

Why: Express's own error handler prints the stack whenever `NODE_ENV` is not `production`.

Built: the server kept rendering only the sign-in, "page not found" and "something went wrong" pages (`shell.js`).

Evidence: every element of the old pages was mapped to its app home before the switch (`web/PARITY.md`, sections A-D); the gaps found were closed or listed there.

### Boosting pruner had stopped most trials

*Page: [tuning](tuning.md)*

Finding: Optuna's percentile is the share of trials kept, so the default of 25 stopped all but the top quarter. On 24 Oct 224 trials were pruned against 314 completed of 540, and 7 of the 36 studies finished three or fewer.

Finding: with a refit cadence above 1 all blocks fit concurrently, so pruning saved little compute (0.79 trial-hours on 24 Oct); it is kept because it is free and protects the cadence-1 path.

## 21 October 2026

### Decision to replace the old pages fully

*Page: [operations](operations.md)*

Decided: the app would replace the server-rendered pages fully; at the switch the old pages retire at once for every reader, with no grace period and no `/legacy`.

Decided: a user gets the slim view (Home, Lottery with today's top 5 and each past draw's top 5 as ranked before it, Crypto, Shares, the Council's ask box and own sessions); the administrator gets everything else under the Admin menu.

## 20 October 2026

### User pages count what the page said each week

*Page: [operations](operations.md)*

Decided: the user pages counted the plain week book for every week closing before `markets.GUARD_SHOWN_FROM` (26 Oct 2026, the first full week the page showed the guard) and the guarded book from then on; the week of 19 Oct showed the guard as information with the sell at the week's end.

Evidence: production served the guard rows from the evening of 20 Oct.

Evidence: on 20 Oct the two live crypto weeks gave guard -25.02, plain -41.00, market -57.84 USDT; shares -3.92, -9.72, -19.05 USD, mostly from staying out of a falling market.

## 19 October 2026

### Earlier guard weeks marked as booked after the fact

*Page: [operations](operations.md)*

Finding: the rule was chosen on 16 Oct, when all weeks but the newest had closed, and that week's two sales closed before the rule existed.

Built: `MarketSettle.GUARD_FORWARD_FROM` (exported as `forward_from`) recorded the first week the guard ran forward; earlier weeks were marked "booked after the fact" on the workbench card.

## 17 October 2026

### The guarded week rule

*Page: [operations](operations.md)*

Decided: the user page's week positions followed the week game with a daily guard (`MarketSettle.guarded_week`): the week's followed row names the instruments in play, the daily followed row's call decides the held days. Bought at the entry of the first day with an up daily call, sold at the close of a day whose call is flat or down, bought again on the next up call, sold at the week's close at the latest.

Decided: one deviation from "buy at the week's start": a flat or down call on the week's first day buys nothing, so the page never says buy and sell on the same down day.

Evidence: a week held on every day equalled the plain week book to the cent on production's 11 Oct week (BTC -3.38, BNB -5.37, XRP -7.45, SOL -8.62 either way).

Evidence: on the records of 17 Oct the guard changed the one live crypto week from -24.82 to -21.69 USDT and the two live share weeks from -9.72 to -3.92 USD; in the week to 16 Oct NVDA's daily call was flat every day, so the guard never bought the position the plain week lost -6.58 on. In the crypto week of 12-18 Oct the guard sold ETH on the 13th, SOL on the 14th and never bought BNB.

Finding: these figures said nothing yet about skill.

## 16 October 2026

### One headline figure and no "game" wording

*Page: [operations](operations.md)*

Decided: the market pages' headline figures counted what following the whole table made, the daily and weekly positions together, a week's result on the day it settled; the words a reader sees never say "game". The two parts stayed in the record as `status.dailyTotal` and `status.weeklyTotal`.

Evidence: a review of the batch by three readers produced 30 findings, all applied; it made these rules explicit.

## 15 October 2026

### React app started under /app

*Page: [operations](operations.md)*

Decided: the interface was rebuilt as a React application in `web/` (Vite, TypeScript, ECharts), with FreqUI as the model: positions, a trades log, profit per day and per instrument, little text.

Built: the market pages read `GET /api/me`, `GET /api/markets/:market` and `GET /api/quotes/:market`; a signed-out client got a JSON 401 on `/api/*`, never the login page.

Built: from 15 Oct 2026 the per-instrument money of the followed row travelled in the followed-plan points (`MarketSettle.followed_plan`, the ninth element); an older record gave the days but no positions until the next run rewrote it.

### Ensemble tuner put behind the gate

*Page: [tuning](tuning.md)*

Finding: until 15 Oct 2026 the run's best combination was written as it was.

Decided: the best combination is written only if it beats the served selection and the plain vote (every candidate, weighted) by one standard error of its own score; the plain vote is served back when it beats both.

Fixed: a served selection that cannot be served (a dead member, nothing written yet) is scored as nothing, so the row is revived. A first draft scored the selection minus the missing member, a proxy the challenger could never beat by the margin.

Evidence: on keno and pick3 the standard error of a selection's score exceeded the spread between any two selections (0.67 and 1.06 against 0.42 and 0.15 on 15 Oct), so there the gate keeps what is served unless it cannot be served or the plain vote beats it.

### Quantum rows' keno subset keys joined the subset tuning

*Page: [tuning](tuning.md)*

Built: `KenoSubsetTuning` searches the quantum and control rows' subset mode and temperature keys with the classical meta rows'.

Finding: until then they kept the softmax/0.5 defaults.

### Ensemble tuner gated

*Page: [roadmap](roadmap.md)*

Decided: the ensemble tuner runs through the gate; it was the last tuner of the Saturday chain that wrote its result without a comparison. `HyperoptDeepLearning.py` was not in the chain and stayed ungated at that point (gated on 6 Nov 2026).

### Keno subset tuning covers the quantum rows; stale flags pruned

*Page: [roadmap](roadmap.md)*

Built: the Keno subset tuning (`KenoSubsetTuning` in `HyperoptStatistics.py`, `KENO_SUBSET_META_ROWS`) also searches the sub-selection mode and temperature of `QuantumMetaLearner Model`, `QuantumVQC Model` and `ClassicalSVM Model` (`quantumMetaLearnerSubset*`, `quantumVqcSubset*`, `classicalSvmSubset*`), from their artifacts on the same cached day table.

Why: until then those three rows played Keno with the untuned softmax / 0.5 defaults while the classical meta rows were tuned.

Fixed: the 84 per-model `<model>_use_<n>` flags in `bestParams_keno.json`, written by the tuners until September 2026 and read by nothing since, are dropped the next time the statistical or boosting tuner writes the file (`TuningGate.prune_keno_flags`).

### Feature-control card shows each game's column count

*Page: [roadmap](roadmap.md)*

Fixed: the card shows each game's base-model column count instead of saying eight, and gives the chance of one column clearing a two-sigma band by luck for the smallest and the largest count.

Evidence: on the 11 Oct records 6 columns for pick3 and Joker+, 9 for the lotto games and keno, 10 for the market games.

## 14 October 2026

### Quantum tuner put behind the gate

*Page: [tuning](tuning.md)*

Finding: until 14 Oct 2026 the quantum tuner wrote its run's best trial as it was.

Decided: a run's best trial is written only if it beats the served parameters and `QUANTUM_DEFAULTS` (0.25 standing in for scikit-learn's `"scale"` gamma), both re-scored on the run's holdout, by one standard error of the challenger's score; each run judges its own trials only.

Why: cross-week trial scores were measured on different holdout windows and are not comparable.

### Pick3 and Joker+ quantum objective became the slot bound

*Page: [tuning](tuning.md)*

Finding: the old objective was the mean real payout of the argmax ticket (+0.01 × top-1 accuracy); one pair (+46 against −4 on a miss) moved production's 56-day holdout mean by 0.9 a day.

Decided: the objective is the statistical tuner's positional score (slot-hit lower bound plus 0.001 × capped-profit bound), in fresh studies `<game>-<variant>_slot_bound`; the raw payout and top-1 accuracy stay on the record. The market games keep their P&L objective.

### Quantum tuner gated; pick3 on the slot-hit bound

*Page: [research](research.md)*

Decided: `HyperoptQuantum.py` scores pick3 and Joker+ on the slot-hit lower bound, not the raw payout, and every study goes through the champion/challenger gate with a one-standard-error margin. Why: the payout sits at minus the stake on almost every day with rare spikes, so one lucky ticket in a 15-75 day holdout decided a study.

Built: the feature control gained the `inconclusive` verdict (ratio exceeded, pooled importance not two standard errors above zero); Q2 gained *too few draws*.

### Quantum tuner gated on the slot-hit bound

*Page: [roadmap](roadmap.md)*

Decided: `HyperoptQuantum.py` runs its three studies through the gate; the positional games' objective became the common slot-hit bound, and every quantum challenger must win by one standard error.

Why: the review of the gate showed that on pick3 one pair decided all three decisions.

### Regime HMM feature set travels with the results

*Page: [roadmap](roadmap.md)*

Decided: the three Regime HMM rows keep sharing one tuned feature set, because the ablations stop being ablations otherwise.

Built: the `Regime HMM Model` gate record carries `features`; every entry in `data/markets/<market>-regimes.json` carries the row's `features`; the Sunday report (`MarketRows.py`) carries `hmm_features`; the market pages say it in the regime card and in *how rows are judged*.

Finding: the 10 Oct studies chose `returns` alone in all four markets, unannounced. On `returns` alone the *Single* row is a Gaussian with a constant mean and variance per instrument, a random walk with drift, so "not better than *Single*" says the returns hold no regimes in mean or variance; with volatility and momentum in the set it is the linear regression of the returns on them.

### Q2 verdict "too few draws"

*Page: [roadmap](roadmap.md)*

Built: `RandomnessDiscrimination.compute_verdict` marks a record `too_few_draws` when the null band's ceiling (mean + 2 sd of the best-of-suite AUC on fair draws) is 0.80 or more; `--reanalyze` rewrites the saved verdicts and the page reads older records by the same rule.

Why: fair draws alone reach that ceiling when the held-out windows are few, so such a record can show nothing either way.

Evidence: on the 11 Oct records 496 windows gave ceilings of 0.60-0.75, the shares week's 208 gave 0.83, eurodreams' and vikinglotto's 148 gave 0.89 and 1.00, the crypto week's 106 gave 0.97.

Superseded on 27 Oct 2026 by the windows rule in `controlRules.json`.

### Feature control verdict "inconclusive"

*Page: [roadmap](roadmap.md)*

Built: `FeatureControl.summarise` has a third verdict, *inconclusive*: the noise ratio is exceeded but the pooled noise importance is not two standard errors above zero (the repeats disagree).

Why: the card had shown that case as *noise ignored* in green.

### Null report without the special-number rows

*Page: [roadmap](roadmap.md)*

Fixed: `NullControls.selection_report` no longer counts the special-number rows (`<row>_special`: the bonus, the stars, the dream number, scored on another column and scale) among the rows compared; they stay in `per_row_mean`.

Evidence: 16 rows instead of 8 were compared on euromillions, eurodreams and vikinglotto, 10 instead of 5 on Joker+, which pulled the row mean down (by a sixth on euromillions, two fifths on eurodreams and vikinglotto, a third on Joker+) and inflated the selection gain (euromillions synthetic: 0.164 reported, 0.095 over the main rows). The band's ceiling did not move: the special rows never won a seed.

### "Best since the freeze" without back-built market days

*Page: [roadmap](roadmap.md)*

Fixed: for a market game the column counts only the days whose ticket was out before the day's close (`Helpers._days_predicted_before_draw`, on `MarketSettle.ticket_times`).

Why: the back-built history the market games started with on 1 and 5 Oct sat after the 27 Sep freeze date and was being counted as the frozen design's record.

## 13 October 2026

### Explanations moved behind a "?"

*Page: [operations](operations.md)*

Decided: every page showed its data and kept the explaining prose (how to read, definitions, method, caveats, history notes) behind a small round "?" that opens in place (a native `<details>`, no hover).

Decided: titles, summary lines, data, headline results, the plan's orders and a one-line version of any warning a reader must see before acting stayed visible.

### Within-draw Markov chain got a start state

*Page: [tuning](tuning.md)*

Finding: the within chain as built on 5 Oct never played number 1; only the frequency fill gave it a score (about a tenth of its fair share under the `log` blend). The smallest number of a sorted draw is nobody's successor.

Fixed: every draw is read as a chain from a start state (`Markov.WITHIN_START`) to its smallest number and on; the ticket draws its first pick from the start state's table and stops at the draw's size.

Decided: the lotto and euromillions within rows tuned on 10 Oct are re-scored like for like by the next gate.

### Boosting challenger must win by one standard error

*Page: [tuning](tuning.md)*

Decided: the boosting tuner's challenger must also win by one standard error of its own score (`--gate-se-margin` 1); `TuningScore` reports `score_se` and the gate uses the larger of the two margins.

Evidence: the boosting winners of 3 Oct outside keno lost 0.07 on average when re-scored a week later; 11 of the 20 replacements outside keno on 10 Oct had won by less than that.

Why: a boosting fit moves with every new draw through its refit blocks.

### Gate reverts on a tie and on a beaten incumbent

*Page: [tuning](tuning.md)*

Fixed: an exact tie of the run's best trial with the default now reverts. Before, it kept an incumbent worse than both: three rows on each of 3 and 10 Oct 2026 (in five of six cases parameters far from the default that score exactly what it scores; once, vikinglotto LaplaceMonteCarlo, the sampler re-drew the default's 900 simulations).

Fixed: the defaults are also written back when the challenger beats the incumbent by the margin but not the defaults. Without it the incumbent, the lowest of the three, stayed: euromillions XGBoost and LightGBMMultiLabel and pick3 LightGBM on the 10 Oct scores.

### RL ticket tuner gated on the capped bound

*Page: [tuning](tuning.md)*

Finding: until 13 Oct 2026 the RL ticket trials were scored by the plain uncapped mean per day and the study's all-time best was written without a gate; for keno that was a 13 Sep trial on the 1-80 game with one ticket size, for pick3 one 500 EUR straight.

Decided: scored by the shared capped lower bound (keno subsets against a fair ticket of each size, pick3 by slot hits, hits elsewhere) and written only through the gate, in fresh studies `<game>-rl_ticket_gated`.

### Keno day table refits its boosting row weekly

*Page: [tuning](tuning.md)*

Finding: with the XGBoost the 3 Oct boosting gate served (one keno fit measured at 430 s) the daily refit took the keno day table past its hour after 61 of 90 days on 10 Oct 2026; `KenoSubsetTuning` kept its 3 Oct settings for a week.

Fixed: the table's boosting row refits once per week of the window (`KENO_DAY_TABLE_REFIT_EVERY`); the Backtester cuts its worker blocks on the same refit slices.

### Money games ranked on the capped profit bound

*Page: [scoring](scoring.md)*

Decided: keno, Pick3 and Joker+ were ranked on the profit bound: per draw the profit per bet with every bet capped at 20 EUR (a keno bet against a fair ticket of its size), mean minus one standard error; the raw profit per bet kept its own column.

Why: the raw profit per bet was decided by one winning ticket.

Evidence: on 13 Oct 2026 a 65-bet keno row with one 9-number ticket at 7 of 9 led a 513-bet row, and Pick3's best row was one straight.

### Fresh control seeds every week

*Page: [research](research.md)*

Decided: the Sunday plan runs on `--seed weekly`: (ISO year x 100 + ISO week of the weekend's Saturday) x 10000 + 1 on, for Q0, Q2 and the feature control's noise columns; five histories instead of three for the four market games (`--market-repetitions 5`). A hand run keeps seed 1; `NullControls.py` removes a game's control folders of earlier seeds.

Why: seeds 1-3 rebuilt the same synthetic histories every week, appending only the newest draws, so a second week re-ran the first week's test.

Built: `current_era` also drops lotto before 1 October 2011 (6 of 42 until then), 1747 draws, by date.

### Sit-out floor after the position gate

*Page: [markets](markets.md)*

Built: `tune_position` sets `rlPositionSitOut` when what the gate serves does not beat 0 by the gate's margin; the row is then served at size 0 everywhere with the vote's ticket, its tuned knobs kept for the next comparison. The record carries the trial's mean size so a sit-out can be told from a sizing. The lottery ticket studies went under the same gate that day.

### Following the plan record

*Page: [markets](markets.md)*

Built: `MarketSettle.followed_plan`: per settled day the row the page's rule would have followed, picked from the record before that day, its money under the plan's rule against buying everything; a day is live only when its ticket was made before the plan's entry (`entry_instant`). `Predictor.py` stamps `madeAt` into day files (`stampTicket`).

Fixed: `update_matching_numbers` keeps a day file's modification time when a missed-day recovery re-links files; rewriting it would have turned every past live day into a back-built one.

Evidence: first reading on a copy of production: the daily crypto plan, live since 1 Oct, made -10.21 USDT over 12 days against -48.39 for buying every coin every day; shares -1.50 USD over 8 sessions against -13.41; the week cards one live week each, -24.82 against -31.98 and -3.14 against -3.85. Days, not evidence.

### Sized row booked wrongly in day records

*Page: [markets](markets.md)*

Fixed: the Day by day records and the results CSVs (`pnl_cash`) read a position through `position_of`; they had booked the RL Position Model by the bin rule at full stake, so the page showed it trading on days it sat out.

Evidence: over 30 weeks per week game: crypto +14.79 USDT shown against a sized -47.05, shares +43.74 USD against a sized +10.36.

### Plan cards open with labelled lines

*Page: [markets](markets.md)*

Finding: the plan card's headline (+23.17 USDT from 81 positions) was read as what following the card had made, and the Models calling up column as the models deciding the orders; neither was so. A first draft said "one of the 28 models" next to a column reading "of 29".

Decided: plan cards open with three labelled lines: One model's calls (the model's record, not a reader's), Following this card so far (the live total of the followed record, paper money, against buying everything) and the sell at the close. Counts match the adjacent table, the ahead/behind phrase is computed from the figures as printed, the Models calling up column is labelled context, and a settled week is named by its end.

### Second control reading: runtimes, keno artefacts closed

*Page: [roadmap](roadmap.md)*

Evidence: every job of the 10-11 Oct weekend exited 0: statistical tuner 5.6 h against 4.2 (the keno day table alone about an hour, its 3600 s budget), boosting 8.2 h, quantum 3.5 h against 7.2 (all of it the keno score table), Q0 12.0 h.

Finding: the keno artefacts of 5 Oct closed in all three controls on the 1-70 game: the null control's random ticket hit 5.74 against a fair 5.71 and no keno row cleared the band (6.30); Q2's keno AUC fell from 1.000 to 0.607, *no evidence*; the feature control's keno flags went with the 80-number table (held-out AUC 0.49-0.52).

### Second control reading: nothing above a band week after week

*Page: [roadmap](roadmap.md)*

Finding: vikinglotto's `MarkovBayesian Model` was above for a second week on one new draw (46 draws, inside a band scaled to its record); crypto's five rows above 0.878 rose with the whole table on a mostly back-built record; lotto's seven were short-record rows (three deep-learning rows, LightGBM and three aggregates); shares' Transformer fell back inside.

Finding: Q2 repeated crypto's *above both controls* (0.909 against a shuffled 0.863). Shares turned *not temporal*: its real AUC (0.631, was 0.628) cleared a null threshold that fell from 0.639 to 0.627, but stayed below its redrawn shuffled control (0.652, was 0.613). The week games', eurodreams' and vikinglotto's Q2 had too few draws for a verdict (thresholds 0.83-1.0).

Finding: none of the first week's feature-control flags repeated; lotto's quantum-kernel `Chronos Model` column was the one above its band twice.

### Second control reading: market rows

*Page: [roadmap](roadmap.md)*

Finding: the `Chronos Model` row was back (second in crypto, behind GARCH). GARCH kept +0.092 nats over uniform in crypto and +0.032 in shares, most of it the period's bin frequencies rather than timing (a constant forecast at its own average scored +0.073 in crypto). The full `Regime HMM Model` row beat uniform after its first tuning (crypto +0.049, shares +0.017, the shares part inside the tuning window); its two ablation rows were worse than uniform in crypto (-0.065 each) and no different in shares.

### Second control reading: defects fixed the same day

*Page: [roadmap](roadmap.md)*

Fixed: the position gate's missing zero floor; the full-stake booking of the sized row; the gate's tie case; the keno day table's daily XGBoost refit; the within-draw Markov chain's unreachable number 1.

### Second control reading: design defects listed for decision

*Page: [roadmap](roadmap.md)*

Finding: the RL ticket and quantum tuners wrote without a gate (keno served an RL ticket trial of 13 Sep from the 1-80 game with one ticket size; pick3's new knobs came from one 500-EUR straight on an uncapped mean).

Finding: boosting replacements were mostly selection luck: outside keno the previous week's winners lost 0.07 on average when re-scored, and 11 of the week's 20 replacements outside keno (26 in all) cleared the gate's bar by less than that.

Finding: the Regime HMM's two ablation rows share the full row's tuned knobs, so its returns-only choice turned the *Single* ablation into the random walk with drift.

Finding: the control histories reused seeds 1-3 every week (a synthetic history never resampled; Q2's null band was byte-identical for the long games), three seeds made the shuffled band jumpy, and lotto's shuffled control mixed the 6/42 and 6/45 eras.

Finding: the ranking named a keno best model by profit per bet from ten draws on, which one winning ticket decided (`QuantumVQC Model` on 65 bets).

Finding: two input columns were degenerate: eurodreams' XGBoost scored 1-50 in a 1-40 game and vikinglotto's was constant.

### Lotto's 6-of-42 era excluded

*Page: [roadmap](roadmap.md)*

Decided: `Helpers.GAME_ERA_START` gained `lotto: 2011-10-01`, the day Belgian Lotto moved from 42 to 45 balls.

Why: 1747 of 3315 draws, half the history the whole-history lotto rows (statistical, boosting, meta-learner) and the controls read, came from a game in which 43, 44 and 45 could not be drawn (no main number above 42 is drawn before that date in the files).

Fixed: `era_start` matches a whole folder name; by substring "vikinglotto" would have inherited lotto's cut.

The deep-learning rows read ten years and lost nothing; the cached meta-learner tables key on the row count and were recollected by the next chain.

### Gates, margins, fresh seeds and the profit-bound ranking

*Page: [roadmap](roadmap.md)*

Decided: the RL ticket studies are gated and scored by the shared capped bound.

Decided: boosting replacements must win by one standard error.

Decided: the controls draw fresh seeds every week, five histories for the market games (`jobs.js`, `runHyperopt.sh`).

Decided: the payout games are ranked by the profit bound.

Evidence: on the 13 Oct data keno's best stayed `QuantumVQC Model`, now on 40 draws of a size-10 record well above a fair ticket rather than on its one 9-ticket; pick3's moved from the row with one straight to `LightGBM Model`.

### Two degenerate XGBoost input columns: cause

*Page: [roadmap](roadmap.md)*

Finding: nothing failed and no fallback ran; XGBoost's own `min_child_weight` rule produced them. Under `multi:softprob` every class starts at 1/K, so each training row adds 2 x (1/K) x (1 - 1/K) to a node's Hessian sum (0.041 at K = 48); a leaf whose sum stays under `min_child_weight` gets weight 0, and with too few rows every tree is a single zero leaf and `predict_proba` is exactly 1/K.

Evidence: vikinglotto's served value (8.49 at subsample 0.53) needed about 396 training rows; its 306 draws gave at most 262, so the row scored every number 1/48 on every day of the meta-learner table and played the same degenerate ticket ([1, 45, 46, 47, 48] or close) on six of its eight day files since 19 Aug.

Finding: eurodreams hit the same wall on the table's oldest days only, because `HyperoptQuantum.py` built its 300-day tables from row 6 of a 306-draw game with no history floor; its column also spanned 1-50, the default of `Helpers.get_unique_labels`, which has no eurodreams branch (the deep-learning fingerprints carry its class count).

Finding: the degenerate tickets came from the refill: uniform probabilities put number 1 first in every position and collisions were refilled from the `top_k` candidates only; with `top_k` 4 that pool cannot fill six slots. The same short-ticket bug gave keno's and eurodreams' LightGBM rows (`top_k` 1) tickets of 17-19 and 5 numbers in September.

### Two degenerate XGBoost input columns: fix

*Page: [roadmap](roadmap.md)*

Fixed: `XGBoostBackend._fit_classifier` caps `min_child_weight` at half the root's expected Hessian sum (rows by weight x subsample x 2(1/K)(1-1/K)), which never binds on the long games.

Fixed: the per-position refill takes the `top_k` candidates and then every other number by inclusion probability.

Fixed: `BoostingBase.load_numbers` uses `Helpers.main_number_labels` (eurodreams 1-40); `Predictor.addRLTicketPrediction` and `HyperoptRLTicket.tune_ticket` keep their own copies.

Fixed: `TrainMetaLearner.meta_table_start_index` gives the quantum tuner the trainer's history floor, and cached tables carry a format (`META_TABLE_FORMAT` 2) so every table was recollected once.

Evidence: on a copy of production's data with the served settings, vikinglotto at 1, 164 and 300 draws back and eurodreams at 1 and 165 back scored 0.01-0.08 rather than a constant, with six distinct numbers in range.

The served vikinglotto `xgBoost*` values had been tuned while the row was constant; the next boosting gate re-scored them like for like. The constant tickets stay in the history.

## 10 October 2026

### First chain comparing the two Markov modes

*Page: [tuning](tuning.md)*

Finding: the Saturday chain of 10 Oct 2026 was the first fair comparison. It chose `within` for lotto and euromillions on margins of 0.4 and 0.6 standard errors (lotto: best column trial 0.8140 against within's 0.8148), kept column for eurodreams and vikinglotto, and for keno sampled within only, every trial below both column references.

### First position gate served sizings below zero

*Page: [markets](markets.md)*

Finding: the 10 Oct gate, which compared only with the served and the untuned knobs, served sizings scoring below 0 on crypto (-0.015 at a mean size of 0.03) and shares (-0.126). A policy that sits out everywhere scores exactly 0, which is the ceiling of a market whose calls lose money net of fees.

## 8 October 2026

### Keno serves all six ticket sizes

*Page: [models](models.md)*

Finding: from 8 Oct 2026 keno served all six ticket sizes (`use_5` to `use_10`), not `use_10` alone.

### Deep-learning ranking changed to summed inclusion probability

*Page: [scoring](scoring.md)*

Fixed: the deep-learning rows' number ranking had been the per-number softmax maximum over the positions; it was changed to the probability summed over the main positions.

Why: the maximum favoured numbers at the edges of the range (keno subsets such as 1, 4, 63, 66, 70).

### Per-position rows' keno subsets picked the range edges

*Page: [research](research.md)*

Finding: the first morning with all six sizes served, four of seven deep-learning rows gave the 5-subset [1, 4, 63, 66, 70], the others within two numbers, and the per-position boosting rows were close ([1, 3, 4, 67, 70], [2, 3, 68, 69, 70]). `Helpers.score_numbers_from_prediction` scored a number by its highest probability at any one position; sorted positions are order statistics (slot 1 gives number 1 a probability of 2/7, slot 20 gives 70 the same), so a row that learned only the marginals always ranked the edges first.

Fixed: the score is the inclusion probability summed over the positions (flat 20/70 on a fair table); the boosting rows slice keno subsets from `BoostingBase._inclusion_probabilities`. This also reordered the lotto multi-pick of the deep-learning rows. `python3 -m src.Helpers` checks the property on the exact order-statistic table.

Evidence: the stored LSTM softmax spanned 0.25-0.33 and its 5-subset under the sum was [1, 16, 32, 42, 60]. Keno boosting values of 3 Oct (xgBoostTopK 16, lightGbmTopK 3, catBoostTopK 29) were selected through the old read-out. Subsets recorded before this date were edge tickets.

### Edge numbers remaining in two keno rows

*Page: [research](research.md)*

Finding: `WeightedEnsemble Model` votes over every row's twenty-number ticket; the thirteen per-position tickets all carry 70 and nearly all carry 1, so the vote kept 1 and 70 on every day of 1-8 Oct. The foundation rows (`Chronos` [1, 3, 25, 68, 70], `TimesFM` [1, 5, 44, 65, 70]) pool the positions, but their quantile read-out clips out-of-range mass onto the first and last label. Neither was fixed by the inclusion-probability change.

Finding: the deep-learning rows' twenty-number tickets are the order-statistic modes to within near-ties (five of seven rows within one number of the same ticket on 8 Oct): a per-position model of a fair draw has nothing else to learn.

### Keno draws test fair at number, pair and overlap level

*Page: [research](research.md)*

Evidence: on the 6202 draws of the 1-70 era, number chi-square 42 against 48 ± 9 in twenty simulated fair histories, pair chi-square 2103 against 2185 ± 164, consecutive-draw overlap 5.714 against 5.714.

Decided: the nested read-out stays; there is no joint structure a size-specific model could use that a per-number ranking does not carry.

### M4 part 3: position tuner

*Page: [markets](markets.md)*

Built: `HyperoptRLTicket.py` opens a `<market>-rl_position` study for the four market games; each trial walks forward over the newest 40 scored days (30 weeks for a week game) and scores the lower confidence bound of the per-day capped money per position; the study goes through the gate and records the plain rule on the same days; the row never enters `modelScores`.

Evidence: on a scratch copy of production a four-trial crypto study took 88 s on 36 days, a cryptoweek study 64 s on 30 weeks.

Finding: the 20 cap bites often on a week game, where a quarter of crypto's instrument-weeks move more than ten percent; `rlPositionTrainDays` cannot move a score until a market has more than 60 scored days.

### Week games in tuners and controls

*Page: [markets](markets.md)*

Built: `cryptoweek` and `sharesweek` joined the statistical tuner, the meta-learner retrain, the ensemble tuner, `TuningControls.py` and the Sunday plan's controls; `MarketRows.py` and `TrainMetaLearner.py` keep a history floor of 100 rows for a game shorter than their window.

Fixed: `ControlHistories.control_market` cuts a week game's synthetic history after `MIN_WEEK_HISTORY` weeks; with the daily cut-off only the newest 71 of cryptoweek's 221 weeks and 272 of sharesweek's 422 would have had a cut and the control would have stopped.

Decided: the quantum tuner skips the week games unless named (three studies per game on a seven-hour step, for a few hundred weekly draws); the boosting tuner tunes no market game.

Finding: the week games' 90-draw tuning window holds 12 (cryptoweek) and 13 (sharesweek) lockbox weeks.

## 7 October 2026

### Keno is a 1-70 game everywhere

*Page: [research](research.md)*

Decided: after assessing a proposal for one model and one hyperopt per subset size, no per-size models. Why: no base row's objective sees a subset; the fair expected loss is 46-48 cents per euro at every size; for per-number probabilities around chance the top-k by probability is the expected-value-optimal k-subset (checked by enumeration), so the sizes are slices of one ranking. Six models per row would cost about nine more hours of Saturday tuning and six gates per strategy.

Fixed: `Helpers.get_unique_labels` says 1-70 for keno (ten dead softmax classes went), and `Helpers.load_data` drops draws of an earlier game version (`GAME_ERA_START`). The deep-learning keno rows retrained once; the six control folders of 4 Oct held 1-80 draws until the Sunday plan rebuilt them.

### Keno subsets follow each row's own probabilities

*Page: [research](research.md)*

Fixed: `MarkovBayesian` and `MarkovBayesianEnhanched` cut their subset with an ascending sort and a constant Markov term, serving the ticket's coldest numbers; `PoissonMonteCarlo`, `PoissonMarkov` and `LaplaceMonteCarlo` drew a weighted sample tilted to the ticket's lowest numbers; `Markov` and `MarkovMonteCarlo` ranked by global frequency while the tuned `markovSubsetSelectionMode` was never read; the deep-learning rows sampled at temperature 0.5 and could return a repeated number twice. Every row now ranks its ticket by its own per-number mass and takes the top k (`Helpers.generate_subset_from_scores`, mode `top`).

Decided: `markovSubsetSelectionMode` retired, not revived: the stored softmax would have sampled almost uniformly (masses span 0.27-0.30).

### Keno bets scored against the fair capped value

*Page: [research](research.md)*

Built: `TuningScore.fair_capped_ev`, what a fair k-ticket is worth per euro under the 20 EUR cap (-0.64 at k=5, -0.52 at 6, -0.67 at 7, -0.64 at 8, -0.68 at 9, -0.70 at 10; raw expectation -0.46 to -0.48), subtracted from every keno bet's capped profit so a fair ticket scores 0 at every size. The ranking shows profit per bet and bets per size (`profit_by_size`).

Evidence: within one run the baseline is a constant and changes no gate decision; the bound's penalty still differs under the null (about -0.17 for a fair 6-ticket over 90 days, -0.10 for a 10-ticket). Earlier keno gate scores and trial values are on the old scale.

Decided: served sizes stayed `use_10` alone for the moment (last written 23 July 2026); serving all six was left as a choice, and all six were served from 8 Oct 2026. A per-size hyperopt, if ever, belongs on the slicing read-out (`KenoSubsetTuning`: 15 trials in 28 s after a 22-minute day-table precompute).

## 5 October 2026

### Markov transition mode became a tuned knob

*Page: [tuning](tuning.md)*

Decided: `markovTransitionMode` offers `column` (default) and `within` for the set games, scored on the same days under the gate; the positional games keep the column path only.

Why: the tuner, not a table of old hit rates, should answer which definition is better.

Evidence: stored day files, within-draw era (12 Nov 2025 - 2 Feb 2026) against column era (4 Feb - 5 Oct 2026): keno 6.04 hits over 82 draws against 5.53 over 243 (random 5.71; the column tickets carried 55 numbers above 70 and six duplicates, fair baseline 5.63); lotto 0.65 over 23 against 0.79 over 70 (random 0.80); euromillions 0.48 against 0.46 (0.50); eurodreams 0.88 over 24 against 0.63 over 27 (0.90); vikinglotto 0.50 over 10 against 0.83 over 35 (0.75).

Finding: the keno figure was 1.7 standard errors above chance; the best of eight rows scores 6.14 on a shuffled keno history; the two rows still on the within-draw table sat at 5.84 and 5.54 over 330 draws, chance.

Built: the `within` path differs from 2025 in three things: today's log-space softmax, bonus and star columns left out, and (from 13 Oct) a start state.

### Keno control drew the wrong game (1-80)

*Page: [research](research.md)*

Finding: keno's range in `HyperoptStatistics.GAME_CONFIG` and the boosting tuner's mirror stood at 1-80, while the game has drawn 20 of 1-70 since 9 March 2008 (the 58 draws of 2 January to 8 March 2008 are the earlier game, 56 with numbers above 70). The synthetic control drew the wrong game; Q2's 4 Oct keno verdict (AUC 1.000 on real and shuffled alike) was that artefact; the random-ticket baseline scored 4.96 and 5.03 hits where a 1-70 ticket scores 5.71; the keno meta-learner tables carried ten never-drawn numbers as free negatives. The live `Markov Model` and `LaplaceMonteCarlo Model` keno rows had picked fourteen numbers above 70 in the 120 days before.

Fixed: range 1-70 in both tables; `ControlHistories.read_real_rows` drops draws of an earlier version of a game (`current_era`); the literal 1-80 fallback in `Markov.generate_best_subset` took the model's range.

Evidence: keno tuning and meta-learner numbers recorded before this date were measured over 80 numbers and are not comparable in the last decimals.

### Chronos row missing from the Sunday market report

*Page: [research](research.md)*

Fixed: `MarketRows.py` never precomputed the foundation rows before the Backtester forked, so the Chronos row was unavailable in every worker and silently absent from `data/controls/markets/<market>-rows.json`. It now calls `ModelFactory.prepare_foundation_scores`, records `foundation_days`, and writes a row that scored no day to `errors` with the reason.

### First control reading: runtimes and null band

*Page: [roadmap](roadmap.md)*

Evidence: every Sunday job finished: Q2 11 min, feature control 38 min, market rows 10 min, Q0 13.8 h (keno's six histories alone took half a day).

Finding: in the lottery games the only ranked row well above its band was vikinglotto's `MarkovBayesian Model` (1.044 against 0.961 over 45 draws). The others above were young or marginal: lotto's four ten-draw deep-learning rows, eurodreams' `LightGBM Model` by 0.004 over 13 draws, Joker+'s `TimesFM Model` by 0.01 over 13. Pick3's six rows above its band were read on average set hits while the game ranks on profit, so its band was information only.

Finding: shares' `Transformer Model` (0.75 against 0.675 over 32 draws) was the one to watch; crypto's four rows above its band (LaplaceMonteCarlo, Markov, Autoencoder, the OrderStatistics baseline) were a 34-day record held against a band measured on 120-day histories.

### First control reading: Q2 and the feature control

*Page: [roadmap](roadmap.md)*

Finding: Q2 read *no evidence* for every lottery game and for shares. Crypto read *above both controls* (real 0.909, shuffled 0.858, null threshold 0.677): the shuffled part is the cross-coin correlation the per-coin random walk lacks and the rest volatility clustering, both direction-free and both what the GARCH row models, so expected rather than evidence. Keno's verdict was an artefact of the 1-80 range defect.

Finding: feature control: 34 of the 45 variant fits *fit noise* and held-out AUC sat at 0.46-0.60 in every game. Keno's quantum kernel and VQC put all nine base rows above the noise band, which the 80-number table may explain (the ten numbers never drawn make every real column zero exactly where the label is always zero). Elsewhere one or two columns in one or two variants (lotto, euromillions, crypto): first-week flags.

### First control reading: market rows under the proper score

*Page: [roadmap](roadmap.md)*

Finding: GARCH was better than uniform in both markets (+0.093 nats over 217 crypto days, +0.029 over 189 shares days). Against uniform the Regime HMM rows were no different in shares; in crypto only ZeroMean was no different and the full and Single rows were worse; the base rows were worse or no different. Against GARCH every other row was worse in both markets.

## 4 October 2026

### Ensemble tuner extended to the market games

*Page: [tuning](tuning.md)*

Built: since 4 Oct 2026 the market games are tuned too, with the fixed rule in bin space as the day's score (`Helpers.market_ticket_profit`).

### Hold-while-up book

*Page: [markets](markets.md)*

Built: `MarketSettle.hold_book`: a position opened on an up call is kept while the next call is up and sold at the close of the last up day, so a run costs one fee pair and the stake compounds; benchmark buy-and-hold from the first settled day to the last.

### Long-and-short twins of the books

*Page: [markets](markets.md)*

Built: every book has a long-and-short twin where a lower-half bin is a short, with the same stake and fees; the sized RL row never shorts. Each view draws buying everything and selling everything.

Finding: every long-and-short book was in the red on both markets: against a rising month a short pays the drift and both fees (a long and a short of one instrument-day cost four fee legs, 0.40 on the stake), and 42% of the crypto shorts were bin-4 calls, which cannot cover two fee legs. LightGBM's down calls still beat random short days.

Decided: shorts are paper only; the plan names a paper short on a down call and gives no order.

### Open-to-close book for shares

*Page: [markets](markets.md)*

Built: a third rule for shares: the stake bought at the session's open and sold at its close (`ledger` `open`, `OPEN_RULE_MARKETS`).

Why: it is the one rule a reader can follow, since the ticket is up before the session opens; crypto's UTC day opens at the previous close, so its open book would repeat the daily one.

### Today's plan card and honest fill wording

*Page: [markets](markets.md)*

Built: the pages open with a Today's plan card that turns the best book's calls into two orders (for a share a market order before the open and one before the close; for a coin buy now, sell at the close of the UTC day); the followed book needs ten positions (`MIN_PLAN_TRADES`), else the best exact rate. Supporting cards moved into one collapsed Background card.

Finding: the daily book buys at the previous close, for crypto the 00:00 UTC price eight to ten hours before the ticket was on the page (the daily run started at 09:00 Belgian time and finished between 10:06 and 10:38 on most days), so the book is the model's call scored on the daily candle, not what a reader could have made. The pages say so and name when a ticket was written and when it is judged.

### M5: the week game

*Page: [markets](markets.md)*

Built: `cryptoweek` and `sharesweek`, one draw per week (`MarketGame.weekly_returns`), ten quantile bins of the instrument's past weeks with 100 weeks minimum, own instruments in the store reading the base market's bars, the Week ahead card.

Why: a hold planned at the open needs a multi-day forecast, and every row predicts the next draw after the newest one, so a rolling five-day return would predict a window already half over.

Decided: a week counts only once it is over and its last bar is in the store (`week_closed_by`), because a lagging source would otherwise make a six-day week dated a day early, re-cut the next morning, and orphan its ticket.

Finding: GARCH, Regime HMM and RL Position run on weekly returns with their daily knobs, which is crude.

### M4 part 2: RL Position Model

*Page: [markets](markets.md)*

Built: `src/RLPositionModel.py`: per instrument and day a size from 0, 0.5, 1, 1.5 or 2 times the stake, linear softmax policy trained by REINFORCE on the stored day files, reward money − `rlPositionRiskAversion` × money² (default 0.1); its ticket is the vote's, its contribution the sizes that every book applies.

Why: expected money is linear in the size, so a risk-neutral learner would only choose 0 or the maximum; the quadratic term makes a middle size right for an uncertain call.

Built: the weekly retrain trained the positional meta-learners of both markets without code changes; `HyperoptEnsemble.py` included the two markets, scored with the fixed rule in bin space.

## 3 October 2026

### Lotto rows in probability order with three extra numbers

*Page: [scoring](scoring.md)*

Decided: every Lotto row kept six numbers but listed them most probable first instead of small to large, and named the three next most probable unplayed numbers (`multiPick`, `src/MultiPick.py`) for a system play of 7, 8 or 9 numbers (7, 28, 84 grids at 1.50 EUR).

Why: hits of a set game are set hits, so the scoring did not move; the extras test whether the ranking's tail carries signal.

Built: the RL Ticket Model's rank feature was changed to read every ticket sorted ascending, so its stored policy kept the meaning it was trained on. Day files kept the six as the ticket, so existing readers were untouched. Without a meta-learner artifact the daily run computed the rankings itself (about ten seconds a day).

### Multi-pick read against chance levels, not raw hits

*Page: [scoring](scoring.md)*

Decided: the extras were scored against exact hypergeometric levels: 3 or more main hits 2.38% with six numbers, 3.94% with seven, 5.94% with eight, 8.39% with nine; a single extra number is drawn 13.3% of the time.

Why: more numbers win more by arithmetic alone (nine numbers: 3.5 times the chance at 84 times the price), so "do nine hit more than six" had a known answer before any data.

Decided: the reading plan (roadmap item 10): after about fifty Lotto draws (spring 2027) read the extra-number hit rates with a binomial interval against 13.3% and the nine-number win rate against 8.39%, per row and pooled; only then reconsider how the first six are built (an argmax-by-ranking ticket, tested on the backtest first); a euro value of the system play needed the prize per rank per draw.

### M4 part 1: market row knobs in the tuner

*Page: [markets](markets.md)*

Built: `HyperoptStatistics.py` strategies `Garch` and `RegimeHmm` for the market games, through the champion/challenger gate, scored by the lower confidence bound of the mean log-score (`TuningScore`, `proper=True`).

Why: a near-one-hot forecast wins hit rates and loses the log-score the moment it is wrong.

Decided: the three Regime HMM rows read the same `regimeHmm*` keys (tuned apart they would stop being ablations); the served score is not written to `modelScores`, because a log-score of about -2.3 next to slot-hit scores of about 0.7 would pin itself to the lowest vote weight.

### First chain under a valid lockbox; reading the bands

*Page: [roadmap](roadmap.md)*

Built: Saturday 3 Oct 2026 was the first chain under a valid lockbox, with the third quantum-tuner study per game and the retrain that wrote the `ClassicalSVM Model` artifact and the corrected VQC circuit; Sunday 4 Oct brought the first `ClassicalSVM Model` prediction and the first Sunday plan with all three controls.

Decided: with eight base models tested against a two-sigma band, one clears it by chance about one week in five, so only a column that stays above the band week after week counts.

### Roadmap item 10: lotto multi-pick step 1

*Page: [roadmap](roadmap.md)*

Built: three extra numbers per lotto row for a 7-, 8- or 9-number system play, the rows ordered by probability, and the scoring against the exact chance levels.

Decided: the reading after about fifty draws belongs with the weekly control readings: a 7th-9th number that hits more than 13.3% over a few weeks is what the null band says about the best of thirty rows, noise unless it stays.

Finding (check of 5 Nov 2026): the prize tables step 4 needs exist since 3 Nov 2026; the system-play euro value does not.

## 2 October 2026

### Paper trading with a fixed stake

*Page: [markets](markets.md)*

Built: every long call is paper-traded with a fixed stake of 100 (USDT or USD) bought at the previous game day's close and sold at the day's close, 0.1% fee on each leg, summed per model into a book next to a market benchmark that buys every instrument every day (`MarketSettle.ledger`, `cash_pnl`, `pnl_cash` in the CSVs).

Why: a fixed stake rather than one coin, because one BTC and one XRP are not comparable positions; a book has to beat the benchmark before it means anything.

Decided: a model with fewer than ten settled days ranks after the others (`MIN_RANK_DAYS`).

## 1 October 2026

### Three sections: Lottery games, Crypto, Shares

*Page: [operations](operations.md)*

Decided: Home became the choice between Lottery games, Crypto and Shares, each with its headline, and the menu repeated them, followed by the Council and the Admin menu.

Why: the market "games" were hard to read next to the lottery ones.

Decided: a market was explained in market terms first, with its draws as digits (the game view) second. The workbench's *Background: how a day becomes a draw* kept three steps written for a newcomer: two closes give one number (the day's move); the move falls into one of ten bins cut from the instrument's own past moves, about one day in ten each; the bins side by side are the draw.

Finding: the first version of that explanation was too abstract; a newcomer persona and a trader persona reviewed the rewording.

### A flat call drawn as a price: no lag

*Page: [operations](operations.md)*

Finding: a call drawn as a price is the previous game day's close moved by the bin's representative return, so a flat call sits on the previous close and a line of them looks like the close a day late.

Decided: the price view stayed the default and the page said that this is not a lag; the moves view showed the real move against each call's interval.

### GARCH and Regime HMM tuned on the log-score

*Page: [tuning](tuning.md)*

Built: the `Garch` and `RegimeHmm` strategies tune the market rows through the same studies, gate and record, scored by the lower bound of the per-day mean log-score (floored at `1e-4`; uniform −2.303).

Why: hit rate is not a proper score and a near-one-hot forecast games it.

Decided: the three Regime HMM rows share the `regimeHmm*` keys, the template knobs are not searched, and the served score stays out of `modelScores` (another scale than the slot-hit scores the vote weights are mapped from).

### Home page as three kinds of sequence

*Page: [markets](markets.md)*

Decided: the home page is a choice between Lottery games, Crypto and Shares, and the top bar repeats it; the former home page became the lottery section's New predictions. The market pages open with a worked example of how a day becomes a draw and a day-by-day list of settled days.

## 30 September 2026

### Market rows joined the Sunday plan

*Page: [operations](operations.md)*

Built: `MarketRows.py` was added to the Sunday plan after the feature control (roadmap item 4, M3).

### Server time zone set to Europe/Brussels

*Page: [operations](operations.md)*

Decided: the machine's local time became Europe/Brussels (it was UTC), so a 09:00 slot meant 09:00 Belgian time and followed summer and winter time.

Finding: a `pm2 restart` was needed once for the server process to read the new zone, because Node fixes its zone at start.

### Market games joined every control

*Page: [research](research.md)*

Built: crypto and shares joined the controls with their own fair history (a geometric random walk with the real volatility) and their own shuffled history. Their week games joined on 8 Oct 2026.

### Markets track: SQLite store and daily bars

*Page: [markets](markets.md)*

Decided: the markets track is a predictor with tracked predictions and honest scoring, not a trading bot. Storage is SQLite inside the repo (`data/markets.sqlite3`; the repo already carried `db.sqlite3` for Optuna, so no new service) and the cadence is daily bars, one draw per trading day.

Why: daily bars keep parity with the lottery framing and the daily cron rhythm.

### Design: returns as a positional game

*Page: [markets](markets.md)*

Decided: each instrument's next-day return is cut into K quantile bins fitted on the training window only; a day's draw is the vector of bins across instruments, a positional game (instrument = position, bin = digit) run by the pick3/Joker+ machinery. Scoring is per-position hits (exact, adjacent) plus the paper P&L of a fixed rule (long when the predicted bin is above the median, else flat, minus a fee).

Why: models stay untouched because they only see integer sequences; the bar is the efficient-market prior (random-walk control, shuffled control, untouched holdout) before any accuracy above 1/K is read as predictability.

Decided: settlement is per instrument at its next available bar, so a Friday share prediction settles on Monday and no artificial holiday rows exist.

### Universe frozen at kickoff

*Page: [markets](markets.md)*

Decided: start small and fixed. Crypto: BTC, ETH, BNB, XRP, SOL, the five largest non-stablecoins on CoinGecko that day, quoted in USDT; Tether (#3) and USDC (#6) skipped because a coin pegged to the quote currency has no return to predict. Shares: NVDA, AAPL, MSFT and ASML's Nasdaq listing, so the four shared one calendar and one currency.

Why: re-selecting "the top 5" every day would smuggle survivorship and look-ahead into the results; the list changes only between evaluation windows.

Finding: SOL (listed 2020-08-11) bounded the joint crypto history at about six years.

### M1 data layer built

*Page: [markets](markets.md)*

Built: `src/MarketData.py` (store, sources, incremental update, checks), `FetchMarkets.py` (`--init`, `--update`, `--check`, `--status`, `--set-source`) and the self-check `python3 -m src.MarketData`. `install_universe` adds what is missing and never changes a row. The fetch takes no `process.lock` and was not yet scheduled; the daily fetch arrived with the market predictor in M2.

Evidence: the first Binance fetch stored 15,224 crypto bars in twelve seconds with no gaps (paginated by 1,000, the running day's candle skipped until it closes).

### Source probe: Stooq dead, Yahoo 429, Nasdaq works

*Page: [markets](markets.md)*

Finding: Stooq's CSV URL served a JavaScript browser check whatever the client claimed to be. Yahoo answered 429 to everything from this address, including the cookie endpoint; its client was implemented and fixture-tested but kept as an alternate. Nasdaq's keyless endpoint (`api.nasdaq.com/api/quote/<symbol>/historical` with browser-like headers) worked: ten years in one answer, 2,513 rows for NVDA and ASML.

Decided: Nasdaq became the shares source; Alpha Vantage (25 requests/day) and Twelve Data were noted as keyed alternatives.

### Split-adjusted history refetched whole

*Page: [markets](markets.md)*

Finding: Nasdaq and Yahoo serve the whole history adjusted to the share basis of the day of the call (NVDA's 2024 bars at a tenth of the traded price, AAPL's 2020 bars at a quarter). A three-day incremental window would have spliced two price scales at the next split and produced a fake return of minus the log of the split ratio, with no check firing.

Fixed: for adjusted sources every update refetches the full answer and rewrites the history in place; a uniform rescale of overlapping bars is logged as `HISTORY RESCALED`; bars older than the source's window are put on the new basis with the same factor.

Why: a uniform factor moves no log return and no bin; dropping the older bars instead would have re-anchored the expanding window and re-cut a fifth of the shares' history (found in a second review).

Built: `--check` counts jumps beyond 35% close to close (a 2:1 seam is 69%); `--update --refetch-all` is the manual repair.

### Review hardening of the data layer

*Page: [markets](markets.md)*

Fixed: the update loop survives any exception per instrument (a truncated response, an odd payload, the 29 February on which a ten-year window has no date). A source change clears an instrument's bars because price bases differ. A source symbol with an exchange suffix is refused for a USD instrument (ASML.AS is the EUR listing, not the same instrument).

Fixed: an instrument added in a later window carries its own date, and an entry whose slot is held by another symbol is reported as a conflict instead of silently ignored.

### Store gitignored, text exports tracked

*Page: [markets](markets.md)*

Decided: `data/markets.sqlite3` is gitignored, revising the first decision to track it.

Why: the daily commit is `git add -A`, and a binary file that changes every day would add about a megabyte a day for data one call re-fetches. The tracked record is text exports per market and year.

### M2 built: the game, settlement and pages

*Page: [markets](markets.md)*

Built: `src/MarketGame.py` (ten quantile bins on an expanding window of at least 250 returns, yearly game files in the lottery shape, `game_days` with each day's edges), `crypto` and `shares` registered as positional games, `src/MarketSettle.py` (exact, adjacent and direction hits, fixed-rule P&L with a 0.1% fee, results CSVs, the page JSON), the Crypto and Shares pages, and `MarketsDaily.py` as the hand-run refresh under `process.lock`.

Decided: three market rules: a hit is the bin in the right slot, never a set intersection; the RL ticket row is skipped; where the positional machinery asks for a profit it gets the fixed rule in bin space (`Helpers.market_ticket_profit`).

Built: a new market back-builds 31 game days, with deep-learning rows on the newest day only, because a deep-learning child costs ten to twenty minutes a day.

Fixed: found in review: the weekly statistical tuner now names market games to the Backtester so tickets stay in drawn order and skips the lottery fetch for them; the History page's portfolio control scores a market ticket slot by slot; the fetcher refuses an empty game name, because the all-games endpoint would have appended every lottery's draws to the market files.

### Market pages as their own sections

*Page: [markets](markets.md)*

Decided: two sections, Crypto and Shares, in the top navigation next to the lottery predictor, instead of a Markets tab on the History page. Each shows per instrument the actual price course with the predicted course and band, the daily accuracy and the paper profit per model.

### M3 built: GARCH and Regime HMM rows

*Page: [markets](markets.md)*

Built: `<market>-returns.tsv` next to the game files (not `.csv`, because every `.csv` in a game folder is read as draws) and `src/MarketModels.py`: `GARCH Model` (GARCH(1,1) per instrument, constant mean, Student-t innovations, newest 2,000 returns) and `Regime HMM Model` with the ablations `Regime HMM ZeroMean Model` and `Regime HMM Single Model`; persistent regime templates by 2-Wasserstein distance; the regime reading file.

Decided: EM written out in numpy and scipy instead of `hmmlearn` and `arch`.

Why: neither package is on the pipeline interpreter, and hmmlearn's defaults (diagonal covariances, ten iterations) would have changed the model silently.

Evidence: GARCH fits in about a second a day and finds persistence 0.97-0.999 and 3-6 degrees of freedom; the regime count selected two for crypto and three for shares on the 30 Sept histories.

### Proper score judges the market rows first

*Page: [markets](markets.md)*

Decided: the Regime HMM row is judged by the mean log-score of its bin probabilities with a 95% paired bootstrap interval against GARCH before hits or paper P&L are read (`MarketRows.py`, Sundays, 250 days).

Why: regimes add information beyond GARCH only if regime-conditional means differ; tuning or judging on the fixed rule's P&L would turn the row back into an allocator.

Evidence: first hand run over the newest 40 crypto and 60 share days, not a result: GARCH on the uniform forecast on both markets (-2.298 against -2.303), the HMM rows a little under it, the full and Single rows worse on crypto; the lottery rows' near-one-hot scores punished hard (Markov -5.4, MarkovMonteCarlo -3.4) while their hit rates looked no worse.

### Market controls and the lockbox

*Page: [markets](markets.md)*

Built: the synthetic control of a market is a geometric random walk (independent Gaussian log returns with each instrument's own mean and standard deviation, cut by the game's causal quantile rule); the shuffled control reorders the game days. `NullControls.py`, `RandomnessDiscrimination.py` and `IrrelevantFeatureControl.py` took `crypto,shares` in the Sunday plan.

Decided: the lockbox period (Dec 2025 - Feb 2026) lies inside both market histories; the trainer, the quantum tuner, the feature control and the market rows report withhold its days.

### BLAS oversubscription in backtests

*Page: [markets](markets.md)*

Finding: the Backtester's forked workers each ran numpy with every core's worth of OpenBLAS threads; fifteen of them fitting the HMM put the load average at 230.

Fixed: the report pins one BLAS thread per process before numpy loads, and the Backtester's workers limit their thread pools to one.

### Regime paper read as a design, not a result

*Page: [markets](markets.md)*

Finding: arXiv 2603.04441 is a single-author preprint (no venue, code or data statement) with no numeric hyperparameters, tickers, test dates or significance test. Its Sharpe 2.18 against 1.59 and drawdown -5.43% against -14.62% are gross of costs over about 680 trading days (roughly June 2023 to February 2026), a window without 2008, 2020 or 2022 and coinciding with a gold rally; its own figure shows the S&P 500 falling about 19% where its table prints -14.62%.

Evidence: with 2.7 years of data the standard error of an annualised Sharpe is about 0.6, so the reported gap is about one standard error.

Decided: the regime machinery is imported as a design and validated against GARCH and the controls; the paper's mean-variance allocator is not built.

### Sentiment feeds: indicators only, not built

*Page: [markets](markets.md)*

Decided: news and social-sentiment feeds (CryptoPanic, LunarCrush, QuantMuse) can only be an indicator, never a predictor: a sentiment score could enter as one more meta-learner feature column and would be held to the irrelevant-feature control. Nothing was built.

### Roadmap item 9: day-file growth measured, raw arrays kept

*Page: [roadmap](roadmap.md)*

Evidence (production, 30 Sep 2026): day files 10 MB in 1,029 files, 1.2 MB added in June and 4.8 MB in September, about 10 MB a month with the markets; training CSVs 0.9 MB, a few KB a year per game; git pack 438 MB, about 1 MB a month from the day files, the rest legacy Keras blobs of 65-70 MB each from before model artifacts were ignored.

Finding: the fourfold growth since June came from the rows per day (7 then, about 30), not from the days. Three quarters of a day file were the two raw probability arrays, which nothing reads after the predictor copies them forward.

Decided: the raw arrays stay for now; dropping them would have shrunk every new day file about four times without a migration and remains the cheap first step.

Decided: the migration to SQLite waits for a trigger that is not size (10 MB a month is 120 MB a year on disk and about 12 MB a year in git): queries the files cannot give cheaply, or the report's scan over every file (about 3,600 files per year of nine games then) costing seconds in the daily run.

## 28 September 2026

### Irrelevant-feature control joined the Sunday plan

*Page: [operations](operations.md)*

Built: `IrrelevantFeatureControl.py` was added to the Sunday plan, between randomness discrimination and the null controls.

### Meta-learner calibration metrics and library versions

*Page: [tuning](tuning.md)*

Built: the trainer reports per-number calibration and ranking metrics (`src/Calibration.py`: Brier and log-loss against base rate, AUC, ten reliability bins with ECE, top-`draw_size` hits per day against chance; per-slot top-1 accuracy and argmax-ticket profit for positional games) instead of a printed accuracy line.

Built: every artifact stores `versions` (Python, numpy, scikit-learn, joblib); the same in `meta_learner_metrics.json`.

Why: a pickled model is only as loadable as the library that wrote it, and a metric that moved between two weeks reads differently when the library moved too. The metrics file is the durable record of the comparison between the meta-learner variants.

### Phase Q1 implemented and its gaps closed

*Page: [research](research.md)*

Built: `QuantumMetaLearner Model` (quantum-kernel SVC), `QuantumVQC Model` (variational classifier) and the classical control `ClassicalSVM Model` (same pipeline, RBF kernel, own tuned C and sample cap) as tracked rows, trained by `TrainMetaLearner.py` from the one-pass backtest table and tuned by `HyperoptQuantum.py`. One module, `src/QuantumModels.py`, holds a pure-numpy batched statevector simulator, the feature map and the classifiers; the proposed package layout was not built.

Decided: the per-game flags default on and act as off-switches. Why: the opt-in was proposed when heavy simulation was assumed; the 4-qubit numpy implementation trains in seconds to about a minute per game.

Decided: the control has its own study per row, tuned by the same objective on the same day split. Why: a C chosen for the fidelity kernel is not the right C for an RBF, and an untuned control would be handicapped.

### Encoding-scale search widened to 0.1-2.0

*Page: [research](research.md)*

Finding: `encodingScale` behaves as the kernel bandwidth and matters more than any other knob. Hand tests favoured about 0.3-0.5 over 1.0, and the first tuned values per game sat at 0.5-1.0, the bottom of the 0.5-2.0 grid.

Decided: search 0.1-2.0 in steps of 0.05. Every old grid value lies on the new grid, and Optuna continued the persisted studies.

### VQC readout moved to the last qubit

*Page: [research](research.md)*

Fixed: the readout was qubit 0, the entangling ring's final target; Z on a CNOT target pulls back to an observable without that qubit, so the last layer's two rotations on qubit 0 could never change the output, and a finite-difference check passed them as 0 = 0. The readout is now the last qubit, the ring's final control, whose Z pulls back to all four qubits.

Built: the self-check compares every RZ and RY angle and both readout parameters with central finite differences (agreement to 1e-10 over 18 parameters, shown to catch a 1% error in one) and asserts every angle has a live gradient.

Evidence: served artifacts carry their own readout sign vector, so earlier VQC rows kept serving as trained until the next weekly retrain.

### Pick3 quantum rows through the positional formulation

*Page: [research](research.md)*

Built: pick3 was first excluded because a per-number ranking does not express digit order; with the positional meta-learner it got quantum rows, one classifier per digit position. `HyperoptQuantum.py` tuned them on the real pick3 payout of the argmax ticket (mean `pick3_ticket_profit` per held-out day, per-position top-1 accuracy as tie-breaker).

### Lockbox declared in lockbox.json

*Page: [research](research.md)*

Built: a hand-written `lockbox.json` at the repository root (dates inclusive, no file meaning no lockbox), honoured by `TrainMetaLearner.py` and `HyperoptQuantum.py`, which drop the period from their tables before splitting and fitting, and evaluated once with `TrainMetaLearner.py --lockbox-report`.

Why: repeatedly inspecting the same holdout and changing the model afterwards turns the holdout into development data.

### TuningControls: the selection effect of tuning

*Page: [research](research.md)*

Built: `TuningControls.py` runs the statistical tuner's own objectives for `-t` trials on a control history and compares the best trial with the untuned defaults, next to the gate's real-history gain. `-t` and `-d` default to the weekly tuner's values; the gate record gained `run_trials`, `study_trials` and `window_days`, and a record made with other values gets no verdict.

Why: the maximum of n trials grows with n, so only like-with-like comparisons are read. The band is a floor: the weekly study is warm, a control study starts cold.

### Irrelevant-feature control built

*Page: [research](research.md)*

Built: `IrrelevantFeatureControl.py` and `src/FeatureControl.py`: every served meta-learner variant refitted on the cached table (lockbox days removed) with three noise columns, three repeats, the trainer's 80/20 day split and permutation importance on both sides. It runs in the Sunday plan after Q2; records in `data/controls/features/<game>.json`.

Fixed (in review): importance is the drop in |AUC - 0.5|, not the signed AUC drop. A Platt-scaled SVM fitted on noise often has probabilities inverted against the labels, where a signed drop read a column the model leans on as ignored.

Evidence: about an hour for the seven games, almost all of it the four VQC refits per game (a keno-sized VQC fit at 120 epochs about 160 s). With three noise columns among eleven, a model that cannot tell noise from signal lands near a 27% share; with eight real columns against a two-sigma band one clears it by chance about one week in five.

### Q0 completed: tuning on a control history, calibration metrics

*Page: [roadmap](roadmap.md)*

Built: the hyperopt on a control history (`TuningControls.py`), which measures the selection effect of tuning on top of the selection over rows; per-number calibration and ranking metrics persisted by `fit_meta_model` (`src/Calibration.py`, `meta_learner_metrics.json`).

Finding: still open in Q0: the dead `num_lstm_layers` setting (stored and written to metadata, never used by `create_model`).

### Q1 gaps closed

*Page: [roadmap](roadmap.md)*

Built: the classical-kernel (RBF) SVM comparison as its own tracked row, `ClassicalSVM Model` (`RbfKernelClassifier` in `src/QuantumModels.py`: the quantum-kernel row with only the kernel swapped), trained by `TrainMetaLearner.py` and tuned by `HyperoptQuantum.py`; `data/models/<game>/meta_learner_metrics.json` as the durable record of every variant's held-out metrics; package versions in every artifact under `versions`, next to `trained_at` and `params`; a finite-difference check of the parameter-shift gradient in `python3 -m src.QuantumModels`; the `encodingScale` grid 0.1-2.0 in steps of 0.05.

Evidence: the `runHyperopt.sh` pass of 26 Sep 2026 delivered tuned quantum keys for pick3 and Joker+.

Finding: what the phase leaves is the comparison itself: whether the quantum kernel ever separates from its classical control, and either from the null band, is a question for the ranking over months, not for more code.

### Negative-control suite complete; state of Q3 and Q4

*Page: [roadmap](roadmap.md)*

Built: the irrelevant-feature control (`IrrelevantFeatureControl.py`): shuffled-copy noise columns appended to the meta-learner table must not gain stable importance, and the base models are held to the noise columns' held-out band. With the shuffled and synthetic histories and the lockbox the suite was complete.

Finding: Q3 existed only in the weak sense (the Q1 rows emit a per-number quantum-assisted probability from base-model scores); Q4 was missing entirely and has the lowest value for the research question (a cost study, not a predictability study).

Decided: order Q0 and controls, then the Q1 gaps, Q2, Q3, with Q4 only if the earlier phases leave a reason; a fuller layout (`src/quantum/`, `experiments/quantum/`) only when Q2-Q4 code arrives.

## 27 September 2026

### Sunday control plan added to the schedule

*Page: [operations](operations.md)*

Built: `RandomnessDiscrimination.py` and `NullControls.py` became a second weekly plan, started when Sunday's predictor finished, with the same catch-up net as the chain (23:00 of its day until 09:00 two days later).

Why: the controls were measurements of the rows, never inputs to them, and hours long; at the tail of the Saturday chain they would have pushed Sunday's predictions behind them.

### Forward record from a design freeze date

*Page: [scoring](scoring.md)*

Built: a `since.json` at the repository root (`2026-09-27`, "September 2026 design freeze", `src/Since.py`) made the report add, per game, the same ranking over the days on or after that date, shown next to the all-history best row.

Why: the date is a filter that turns the record after a freeze into that design's own out-of-sample track record, the forward counterpart of the lockbox; nothing is rebuilt.

Decided: no chance band was applied to the since column, because the best of thirty rows over a handful of draws clears a band measured over long histories by luck alone.

### Controls run weekly for every game

*Page: [research](research.md)*

Built: both control scripts joined the scheduler's Sunday plan for every game.

### First lockbox declared

*Page: [roadmap](roadmap.md)*

Decided: the first lockbox was declared on 27 Sep 2026 in `lockbox.json`: 1 Dec 2025 to 28 Feb 2026 (`src/Lockbox.py`). `TrainMetaLearner.py`'s 80/20 and `HyperoptQuantum.py`'s 75/25 splits never see it.

## 26 September 2026

### First gated production run reverted three rows

*Page: [tuning](tuning.md)*

Finding: the first production run under the gate (26 Sept 2026) found three rows whose served parameters scored below the code defaults, e.g. lotto LaplaceMonteCarlo at 0.77 against the default's 0.82; the defaults were written back.

## 21 September 2026

### Null controls built: synthetic and shuffled histories

*Page: [research](research.md)*

Built: `src/ControlHistories.py` (synthetic and shuffled histories on the real calendar), `NullControls.py` (Q0) and `RandomnessDiscrimination.py` (Q2). The admin pages read their records through `controls.js`: the Best model per game card got a Q0 band column (mean over control histories of the best row plus two standard deviations, over the higher of the two controls) and greyed every hits-ranked row at or under it; for the payout games the band was shown as information only. The Randomness watch carried Q2's verdict next to its tripwires.

Why: the best row of a ranking is a maximum over rows and sits above the mean even when every row is worthless.

### First Q0 measurement on lotto

*Page: [research](research.md)*

Evidence: lotto, 120 days x 3 seeds, eight rows on untuned defaults, hits per draw. Synthetic: average row 0.781, best row 0.883, selection gain +0.102, best-to-worst spread 0.219, random baseline 0.794. Shuffled: average 0.821, best 0.964, gain +0.143, spread 0.289, baseline 0.794. Chance is 6x6/45 = 0.8.

Finding: a different row won almost every run (PoissonMonteCarlo, XGBoost, Markov on synthetic; PoissonMonteCarlo and PoissonMarkov on shuffled). The shuffled control was the harder bar, because it keeps the real number frequencies. On lotto a tracked row was not interesting below about 0.96 hits per draw.

Finding: the same winning row reached exactly the same score in two control histories (PoissonMonteCarlo 0.9417 on synthetic seed 1 and shuffled seed 1; PoissonMarkov 0.975 on two shuffled seeds). Not a reused dataset: hits over 120 days are multiples of 1/120 and every other row differed.

### First Q2 result: nothing separates real from fair

*Page: [research](research.md)*

Evidence: 1000 draws, 5 repetitions, best AUC of the suite per repetition. Lotto: real 0.588 ± 0.049, null band 0.565 ± 0.076, shuffled 0.582. Euromillions: 0.551 ± 0.050, 0.544 ± 0.030, 0.536. Pick3: 0.495 ± 0.043, 0.540 ± 0.045, 0.534. All within the null band.

Finding: no classifier, classical or quantum, separated real draws from correctly simulated fair ones beyond what the same pipeline scores on two histories identical in law.

### Shuffled control cut before the shuffle

*Page: [research](research.md)*

Fixed: permuting the whole 1995-2026 history and then taking its newest 600 draws sampled every rule era. Per-number counts had a standard deviation of 13.5 against the real 9.1 (chi-square p < 0.0001), so the control no longer shared the marginals it exists to preserve and "separated" better than the real history. The window is now cut before the shuffle and the two match exactly.

Finding: the control's own null band caught the defect.

### Q2 verdict compares best-of-suite with best-of-suite

*Page: [research](research.md)*

Fixed: comparing the best AUC over seven classifiers and five repetitions against the mean of the null comparison's individual runs made euromillions read as evidence (0.637 against a 0.598 threshold). Held against the null's own best-of-seven it is 0.551 ± 0.050 against 0.544 ± 0.030: nothing.

Built: `--reanalyze` recomputes the verdicts of saved records under the current rule without rerunning.

### Foundation models measured on CPU

*Page: [roadmap](roadmap.md)*

Evidence (Chronos-2 / TimesFM-3): first run downloads about 460 MB / about 1.2 GB in 6 min; warm load 1.4 s / 4.2 s; six lotto positions 0.16 s / 0.41 s; a further point in time 0.28 s / 0.40 s; resident memory 0.84 GB / 2.84 GB; quantile grid 21 levels (0.01-0.99) / 9 (the deciles).

Finding: both are cheap enough to run for every game every day without the GPU or the deep-learning budget.

### Foundation rows on the live day only

*Page: [roadmap](roadmap.md)*

Decided: the foundation rows run on the live day only (`skipRows == 0`), never inside a history rebuild.

Why: the rebuild runs the statistical step in a pool of up to eight spawned children, and a worker in each would add 0.8-2.8 GB apiece on top of their TensorFlow imports; and backfilling a new row into days that are already scored gives it a track record it never earned out of sample, the rule the tuned `SubsetEnsemble Model` follows too.

### OrderStatistics Baseline as the foundation rows' yardstick

*Page: [roadmap](roadmap.md)*

Built: the `OrderStatistics Baseline` row (`Baselines.ColumnFrequencyBaseline`), the historical mode of each position from the same data through the same interface.

Why: for the sorted set games the per-position series are order statistics (position 1 of lotto is the minimum of six draws from 1-45), so a forecast of "about 5" is arithmetic; the row is meaningless against chance and a per-position model is interesting only once it beats this baseline.

Evidence: Chronos's six lotto positions peaked at 2, 11, 18, 25, 35, 44.

### Chronos on pick3 tracks recency noise

*Page: [roadmap](roadmap.md)*

Finding: on the positional games the forecasts are near-uniform and repeated-digit tickets (`[9, 9, 9]` on 20 Sep, `[8, 8, 8]` on 21 Sep 2026) are that result, not a fault; the model acts as a recency-weighted frequency estimator, in the same class as the baseline. The scores are the output worth reading, not the ticket.

Evidence: Chronos gave digit 8 a mass of 0.121 / 0.126 / 0.128 across the three positions against 0.083-0.089 for the least likely digit (ratio 1.4-1.5). Over the last 100 draws 8 was the most frequent digit in positions 1 and 3 (0.160 and 0.180) and 9 in position 2; a digit's frequency over 100 draws has a standard deviation of 0.030, so these are 2.0 and 2.7 deviations, the largest of 30 digit-by-position cells where the expected largest is about 2.2. Over the full 512 draws the digit sat at 0.104 / 0.100 / 0.113, inside one deviation of uniform (0.013).

Evidence: the quantile grid is not involved: 21 native levels, 199 levels inside the trained range and 199 reaching past it gave the same distribution to three decimals.

Decided: the worker asks inside the trained span only.

### Quantile tails anchored at the game's support

*Page: [roadmap](roadmap.md)*

Finding: TimesFM-3's first lotto forecast returned 1 as the most likely value for four of six positions, each at exactly 0.100. The shared step that turns a quantile curve into label probabilities read the curve as a CDF clamped at its outermost levels and folded the outside mass onto the first and last label; with Chronos-2's 0.01/0.99 levels that moved 0.005 per side and changed no argmax, with TimesFM-3's deciles it put a flat 0.100 on the lowest label of every series.

Fixed: the curve is anchored at the bounds of the game's own support (the points (first label - 0.5, 0) and (last label + 0.5, 1) are added before interpolating), so each tail is spread uniformly over the stretch it occupies (`src/foundation/quantile_labels.py`).

Evidence: Chronos's published numbers were unchanged to three decimals. The second implementation found the defect within an hour.

### The two foundation models side by side

*Page: [roadmap](roadmap.md)*

Evidence: lotto, the same 512 draws: Chronos 2, 11, 18, 25, 35, 44 against TimesFM 2, 11, 21, 25, 40, 44: agreement on four of six positions and the same shape.

Evidence: pick3, the same 512 draws: Chronos `[8, 8, 8]`, TimesFM `[9, 3, 9]`; on the first day both rows were served (21 Sep 2026) Chronos `[8, 1, 8]` against TimesFM `[9, 9, 9]`. TimesFM's spread was wider (ratios 1.5-2.6 against 1.4-1.5), which on nine knots is as much resolution as signal.

Finding: two models from different labs giving different most likely digits from the same history says there is nothing there to find.

### Foundation models as meta-learner columns

*Page: [roadmap](roadmap.md)*

Built: `Chronos Model` became a base-model column (`BASE_MODEL_NAMES` in `src/ModelFactory.py`), appended last so older artifacts, which store their own `feature_names`, keep working. `TimesFM Model` is available behind `useTimesFmFeature`.

Decided: the TimesFM column is off by default.

Why: 2.8 GB for a second reading of the same kind of signal is a choice, not a default.

Built: the score-table cache is invalidated by the base-model set, not only by their parameters, so `TrainMetaLearner.py` recollects automatically.

### Foundation forecasts precomputed before the Backtester forks

*Page: [roadmap](roadmap.md)*

Built: `ModelFactory.prepare_foundation_scores` forecasts every day the backtest will ask for in the parent with one warm worker, closes it and switches the model to cache-only; forked children read the inherited dictionary and a day nobody precomputed returns "no signal". `python3 src/FoundationModel.py <game>` is the self-check (precompute, fork four children, assert zero workers started).

Why: a forked child must neither talk to the parent's worker (two conversations in one pipe) nor start its own (fifteen children x 0.8-2.8 GB).

Evidence: 0.51 s per lotto day (forecast plus data reload), about 2.5 minutes for a 300-day window. On pick3 the collected table carried `Chronos Model_position_scores`, the trained artifact's features were Markov, MarkovMonteCarlo, PoissonMonteCarlo, LaplaceMonteCarlo, XGBoost, Chronos, and a process scan saw a peak of one forecasting worker.

Fixed: the first attempt recognised the models with `isinstance`, which returned False because `src/` modules are imported both as `src.X` and as `X` (two copies of the class); the precompute did nothing and the pool spawned a worker per child. Identity became an attribute (`IS_FOUNDATION_MODEL`), and `_start_worker` refuses when the model is used in a process other than the one that built it.

### Adversarial review of the foundation work: three defects that mattered

*Page: [roadmap](roadmap.md)*

Fixed: the column was trained on real scores and served as 0.0: `Predictor.py` fills 0.0 for any feature it has no instance for, and the foundation models were missing from that instance map. Evidence: pick3 served with and without the instance gave `MetaLearnerV2` `[1, 5, 8]` against `[0, 7, 8]`.

Fixed: one unusable day killed a whole game: `precompute()` had no per-key guard; with the default 300-day window eurodreams (exactly 300 stored draws) asked for a slice with no rows and `Helpers.load_data` raised. Now a per-key `except` and a `try/finally` that releases the worker (a mid-run failure had left 0.8-2.8 GB resident).

Fixed: `_unavailable` was set on any worker failure and never cleared, while `Predictor` closes the worker between games, so one transient timeout on the first game dropped the row for every later game. `close()` re-arms; permanent refusals (missing libraries, a model carried across a fork, cache-only) are re-checked on every call.

Finding: the convention "absent feature means 0.0" turns a wiring mistake into a wrong answer instead of a crash.

### Adversarial review of the foundation work: three smaller defects

*Page: [roadmap](roadmap.md)*

Fixed: the Chronos worker fed possibly-crossing quantiles into an interpolation that needs a monotone curve (now sorted after the clip).

Fixed: `foundationContext` was not part of the score-table cache fingerprint, so a changed context could have been trained against a stale table.

Fixed: exact argmax ties, common because a piecewise-linear CDF is flat across stretches of labels, always resolved to the lowest label, a measured bias of about 0.8 of a label; ties now break toward the slot's own mean.

Evidence: none of the documented numbers changed; they were re-measured after every fix.

### Foundation flags and their defaults

*Page: [roadmap](roadmap.md)*

Decided: in `bestParams_<game>.json` the three rows are on by default (`useChronos`, `useTimesFm`, `useOrderStatisticsBaseline`), the Chronos meta-learner column is on (`useChronosFeature`), the TimesFM one off (`useTimesFmFeature`), and `foundationContext` defaults to 512 past draws. On a machine without the libraries every one degrades to nothing with a single log line.

Decided: nothing stayed open in the item; fine-tuning and a third checkpoint were left for later, if the tracked results justify them.

### Q0: null controls built

*Page: [roadmap](roadmap.md)*

Built: `NullControls.py` on `src/ControlHistories.py` runs the production evaluation path against two control histories per game (shuffled and synthetic fair) and reports what the best row scores when there is provably nothing to find.

Built earlier: `TCN.py` became tunable and runs as `TCN Base Model`; the daily run had `--ai` on again, so TCN accrued a production record.

From 27 Sep 2026 the control ran weekly for every game and fed the null band of the ranking.

### Q2: randomness discrimination built, first answer no

*Page: [roadmap](roadmap.md)*

Built: `RandomnessDiscrimination.py` turns windows of draws into multi-hot counts (per slot for the positional games) and trains logistic, RBF SVM, random forest, gradient boosting, small NN, quantum kernel and VQC classifiers on a chronological holdout, repeated over independent synthetic histories.

Finding: across lotto, pick3 and euromillions (1000 draws, 10-draw windows, 5 repetitions) the real-versus-synthetic separation sat inside the band the same pipeline produces on two histories identical in law.

From 27 Sep 2026 it ran weekly for every game with its verdict as a column on the Randomness watch card. Left open: other window lengths and feature families, and a rule-change map.

## 20 September 2026

### Council API became a supervised service

*Page: [operations](operations.md)*

Built: `services.js` started the Council API (`src/llmCouncil/api.py`) with the server, restarted it with a growing backoff, marked it failed after five exits within ten minutes, and adopted an instance already answering on its port.

Why: before 20 Sep 2026 the Council API had to be started by hand, so the Council was a dead link whenever nobody had.

Decided: a service stayed an ordinary child of the server (cheap to restart, must simply be up), while pipeline jobs were launched detached because a twelve-hour tuning run must survive a deploy.

### Roadmap item 5: foundation models, zero-shot

*Page: [roadmap](roadmap.md)*

Decided: zero-shot, no fine-tuning; fine-tuning stays ruled out until a zero-shot row proves interesting.

Built (20-21 Sep 2026): every drawn position is one univariate series; `amazon/chronos-2` is asked for the next value's distribution, which serves as the `Chronos Model` row (`src/ChronosModel.py`) with `run()`, `score_positions()` and `score_numbers()`. TimesFM-3 (`google/timesfm-3.0-pytorch`, `src/TimesFmModel.py`) followed through the identical protocol; both are thin subclasses of `src/FoundationModel.py`, which owns the worker, the cache and the ticket construction.

Why two: they are different models from different labs trained on different corpora, so what they agree on is a property of the data and what only one sees is a property of that model.

### Foundation libraries run outside the pipeline's interpreter

*Page: [roadmap](roadmap.md)*

Decided: the libraries live in their own directory (`/root/.foundation-libs`, `FOUNDATION_LIBS` to move it) that only a small worker process puts on its path (JSON lines over stdin/stdout).

Why: the foundation stack pulls numpy 2.x while the pipeline runs TensorFlow 2.16 on numpy 1.26; installing it into the system interpreter would have upgraded numpy underneath the daily predictor. A plain target directory, not a virtualenv, because `python3-venv` was not present on the machine.

Built: the worker is kept warm for the life of the model object and is launched with `PR_SET_PDEATHSIG` and an `atexit` close, because the history rebuild runs the statistical step in a pool of spawned processes and eight orphaned 0.4 GB workers would exhaust a 16 GB machine. Missing libraries, a crash or a timeout disable the row with one log line.

Evidence: install about 630 MB plus a 457 MB model cache; installing TimesFM pulled the CUDA build's dependencies, and removing the `nvidia` and `triton` folders reclaimed 2.8 GB without affecting forecasting. `timesfm` needs `--no-deps` only because its torch extra would re-resolve the CPU wheel.

### Scheduler built in two halves, shipped in dry mode

*Page: [roadmap](roadmap.md)*

Built (20-21 Sep 2026): first the services (`services.js`): the Council API supervised and shown on the admin Jobs page. Then the schedule (`jobs.js`): seven jobs (the daily predictor and the six of the weekly chain), a single-worker FIFO queue that waits on `process.lock`, the chain trigger, catch-up, `setsid --fork` launches verified to come up with PPID 1, adoption of a job that outlived a server restart, rotation of `log/*.log` at 10 MB, and a run record with the git SHA. `test/jobs.test.js` covers the schedule arithmetic and fails if `jobs.js` and the shell scripts disagree.

Evidence: a restarted server picked its running job back up and still recorded the right duration and exit code.

Decided: it shipped in `dry` mode (works out what it would start, records it, starts nothing), which made it safe next to the live crontab. Cutover: watch a weekend, remove the crontab entries, set `SCHEDULER=on` and restart; fallback `touch config/scheduler.disabled` and re-add the crontab lines.

Left open: a per-game predictor job and a mail to the administrator when a job exits non-zero.

## 19 September 2026

### The schedule moved from crontab into the server

*Page: [operations](operations.md)*

Decided: the daily predictor, the weekly tuning chain and the weekly controls became the server's own work (`jobs.js`, roadmap item 8), with `runPredictor.sh` and `runHyperopt.sh` kept as the hand-run path and `test/jobs.test.js` failing when the two drift apart.

Why: under cron the chain started at 14:00 whatever the predictor did, and a job that found the pipeline busy exited, which could skip a week of tuning in silence.

Evidence: on 2026-09-19 the chain sat idle for 3.5 hours between the predictor's end and 14:00.

Built: the chain started when Saturday's predictor finished; a busy pipeline queued the job (single worker, first in first out); a missed slot was caught up for 20 hours and the chain until Monday 09:00; jobs were launched with `setsid --fork` so a deploy did not end them; every run was recorded with reason, duration, exit code and git SHA.

Built: `SCHEDULER=dry` was made the default so the scheduler could be deployed next to a live crontab; the first ever start recorded the slots in its window as handled, because they belonged to the crontab era.

### Roadmap item 8: why cron was replaced

*Page: [roadmap](roadmap.md)*

Finding: on 19 Sep 2026 the predictor finished at 10:30 and the weekly chain sat idle until its 14:00 cron slot, then ran 16.5 h to 06:29, while `process.lock` already guaranteed one Python job at a time. A tuner that found the lock held simply exited, so a whole week's tuning could be skipped in silence.

Decided: the Node server owns the schedule (`jobs.js`, required by `server.js`, so the web process stays the one thing pm2 supervises): a single-worker queue mirrors the lock, the weekly chain is triggered by Saturday's predictor finishing, a run missed while the machine was down is caught up, and every job is launched through `setsid --fork`.

Evidence: pm2 runs with `treekill`, so a job spawned as an ordinary child of the server was killed 1.6 s into any `pm2 restart`; after `setsid --fork` the job's parent is PID 1, so a deploy, crash or restart cannot touch a running 12-hour tuning job.

### Scheduler decisions: queueing, crontab, access

*Page: [roadmap](roadmap.md)*

Decided: a Saturday chain that overruns into Sunday's predictor slot (09:00 then) queues that predictor behind it rather than pre-empting the tuner.

Decided: the three crontab entries are removed at cutover; a `config/scheduler.disabled` flag file falls back without a restart.

Decided: the UI keeps its public Tailscale funnel (onboarding a user is a link, not a VPN setup), so every trigger route is admin-gated, POST-only and CSRF-checked.

Decided: the Jobs page is admin-only, but a small "prediction running" indicator is visible to every user.

## 17 September 2026

### Time-boxed deep learning back in the daily run

*Page: [models](models.md)*

Built: every model's training run got a wall-clock budget (`--dl-model-seconds`, default 240 s, `src/TimeBudget.py`) that stops training the way an early stop does, and the per-day child a hard deadline (`--dl-timeout`, automatic by default) with a checkpoint after every model; rows finished before a kill are kept. The cheap research rows run first, then the LSTM, then TCN and the unified rows.

Why: this let the heavy rows back into the daily run; training quality may degrade at the budget but never the row.

Evidence: the first batch of a freshly compiled graph cost up to 50 s on the TCN in testing. The automatic deadline came to 37 min for seven models (42 min for eight after 25 Oct 2026), so up to about 4.9 h on a day every lottery game has a draw (typically 3-5 games, 2-3.5 h), multiplied by the days rebuilt after a gap.

Decided: `runHyperopt.sh` waits for the predictor's lock instead of skipping the week.

### Joker+ lost its deep-learning step to a KeyError

*Page: [models](models.md)*

Finding: the first `--ai` run lost Joker+'s whole deep-learning step to a `KeyError` on `batchSize`; Joker+ had never been DL-tuned.

Fixed: `LSTM Base Model` falls back to `LSTMModel`'s own defaults for any tuning key missing from `bestParams_<game>.json` and logs which keys are untuned.

### Roadmap item 3: login form with roles

*Page: [roadmap](roadmap.md)*

Decided: a login form with basic user management instead of HTTP Basic Auth.

Why: a login page with roles needs a session and a logout, which Basic cannot express.

Built: `auth.js`. The administrator is `WEB_USER` / `WEB_PASSWORD` from the environment (never on disk; unset = open access for local development); further accounts live in the gitignored `config/users.json` as salted `scrypt` hashes, managed by the administrator, no self-service reset. Two roles. Sessions are a signed `HttpOnly` `SameSite=Strict` cookie (secret from `WEB_SESSION_SECRET`, minimum 32 bytes, or generated once into `config/session.secret`), `Secure` over HTTPS, 24 h with renewal and a 7-day absolute limit, revoked by a password change or deletion; five failed sign-ins per user name and client address lock for 15 minutes; forms carry a CSRF token; user names cannot equal the administrator's.

No npm dependency was added (Node's `crypto` hashes and signs). HTTPS stayed the deployment's job (reverse proxy).

### Security review of the first login version

*Page: [roadmap](roadmap.md)*

Finding: an independent review of the first version found nine defects.

Fixed: a backslash open redirect in the post-login target; the lockout keying on the proxy's address; sessions surviving password changes; the CSRF token rotating on renewal; user-name enumeration through sign-in timing; no minimum secret length; an unbounded failure map; write access to the user page in open mode; a bare 401 on logout with an expired session.

### Optuna dashboard removed from the UI

*Page: [roadmap](roadmap.md)*

Decided: the Optuna dashboard was removed from the UI entirely (the navbar link and the `optuna-dashboard` process the server used to start) instead of being proxied behind the login; it is started by hand when needed.

### Roadmap item 7: a vote per position for pick3

*Page: [roadmap](roadmap.md)*

Decided: a weighted vote per slot: every model's digit in a slot casts a vote weighted like the ensemble (`modelScores`, min-max mapped to 1-2), the slot's digit is the argmax, ties go to the lowest digit, duplicates across slots are allowed, drawn order is kept, and the row carries a per-slot confidence.

Why: the row did not exist for the positional games (`addWeightedEnsemblePrediction` returned early) and removing the guard would have been wrong: the set-game path takes the three most voted distinct digits and sorts them, which destroys what pick3 pays on (straight, front pair and back pair are exact-order, the consolation depends on the last slot, and 28% of draws repeat a digit).

Built (phase 1): the per-slot hard vote on the models' final tickets (`Helpers.count_position_votes` / `build_positional_vote_predictions`, new code beside the untouched pooled counters, which Keno subset generation and tuning depend on), served as `WeightedEnsemble Model` over the rows that own a model (`POSITIONAL_VOTE_DEFAULT_ROWS`) and as `SubsetEnsemble Model` over the subset `HyperoptEnsemble.py`'s positional branch selects (exhaustive include flags, scored with `pick3_ticket_profit`, lower confidence bound plus a 0.01 x per-slot accuracy tie-breaker), with `positionConfidence` on the row and `positionFrequency` in the day JSON.

Decided: the tuner's own score is never written into `modelScores` (it would feed back into its own weights); it runs after `HyperoptBoost.py` and `HyperoptRLTicket.py`.

Decided: Joker+ is mechanically covered (six digit slots plus the sign as slot 7) but gated off behind `useJokerplusEnsemble`, because the player cannot choose the digits.

Decided: deferred: phase 2 (the soft vote, which needs a `positionScores` sidecar) and excluding the ensemble row from the RL row's pick3 vote features.

### Item 7 pitfalls: weights, double counting, pick3 scoring

*Page: [roadmap](roadmap.md)*

Finding: the `modelScores` weights were, until September 2026, a min-max over a 31-day profit per bet: lucky-strike dominated and sign-blind (for Joker+ three negative boosting scores mapped to weights 2.0 / 1.75 / 1.0, so XGBoost counted double). The capped lower-bound objective replaced it.

Finding: the three deep-learning research rows emitted identical tickets day after day and the four meta rows are aggregates of the base rows, so an all-rows vote double-counts.

Decided: the default include set is the rows that own a model (statistical and per-position boosting rows); meta and deep-learning rows are opt-in through the tuned selection.

Fixed: `server.js` scored a pick3 ticket first-match-wins without deducting the stake while the backtest used the cumulative four-bet model (an exact `[1,2,3]` was 500 in the UI and 676 in the backtest), so every pick3 row's shown profit disagreed with its tuning profit; the server now uses the same model as `Helpers.pick3_ticket_profit`. The scoring moved to `draws.js` on 22 Oct 2026.

## 16 September 2026

### Subset selections for five games; candidacy rule tightened

*Page: [roadmap](roadmap.md)*

Finding: the first production run (15 Sep 2026, exhaustive over 256-512 combinations per game) gave selections for all five games; the lotto and eurodreams selections included `LSTM Base Model`, a row the cron had stopped emitting in mid-August (`--ai` off), so those two served rows were skipped daily.

Decided: a candidate row must additionally be present on three of the last five scoreable days.

Why: so a selection can no longer include a row the pipeline has stopped emitting.

The deep-learning rows ran again in every scheduled run (`-a true`) from 16 Sep 2026, after which the two rows were served without a re-run.

## 14 September 2026

### No combination clears its shuffled control

*Page: [scoring](scoring.md)*

Finding: on 14 Sep 2026 no game's combination p-value was anywhere near small; the card showed the winner of a lottery among combinations, which is what the control was built to make visible.

### Roadmap item 2: portfolio of rows, ranked per draw

*Page: [roadmap](roadmap.md)*

Built: `Helpers._build_combination_report` (pairs, triples, greedy build-up, the `minDrawsForRanking` floor on shared draws, the number of combinations evaluated, a shuffled-history control with 100 shuffles and a p-value), shown as the "Best combination per game" card.

Decided: payout games rank portfolios by profit per draw (a set wins only if at least two rows are positive on the shared draws, and the card states whether it beats the best single row); hit-scored games by the best line held per draw, pairs and triples ranked within their size, no greedy build-up.

Why: the original plan ranked by summed payout over summed stakes, profit per bet; a portfolio's profit per bet is the stake-weighted mean of its members', so it could never beat the best member. On hits every extra line raises the best line, so a greedy build-up says nothing.

Finding: on the first reading of the real data no game's p-value was anywhere near small.

### Roadmap item 2: searched subset-ensemble row

*Page: [roadmap](roadmap.md)*

Built: `SubsetEnsemble Model`, selected by the new `HyperoptEnsemble.py` and served by `Predictor.addSubsetEnsemblePrediction`.

Decided: the vote recipe moved into `Helpers.build_vote_ensemble_predictions`.

Why: so the served row and the tuner cannot drift apart.

Pick3 joined on 17 Sep 2026 with item 7's per-slot vote (Joker+ behind `useJokerplusEnsemble`).

## 13 September 2026

### Roadmap item 1: Settings dropdown removed

*Page: [roadmap](roadmap.md)*

Built: the top-right Settings dropdown was removed, with the navbar status text, the `/playedModel` and `/playedNumbers` endpoints and the body-parsing middleware only they used, the `selectedModel`/`filterDataByModel` plumbing and the related CSS.

Why: the global model filter's option list was hardcoded to seven statistical models while the pipeline tracked about 25 rows per game, so the filter silently hid most rows; the "Keno played numbers" form was only echoed in the navbar and never used in a calculation.

Evidence: every page (home, History, the seven game pages, oldest and newest day page per game) was rendered with the previous and the new `server.js`; outside the removed navbar block the HTML was byte-identical and the two removed routes answered 404.

The `.nav-btn` style that survived this change went with the old pages on 26 Oct 2026.

## 1 September 2026

### Lower-bound, capped objective replaced raw profit

*Page: [tuning](tuning.md)*

Finding: a trial's value was its raw profit per bet over 31 days, decided by whether one top payout fell in the window. The keno LightGBM parameters served from 10 Sept scored 5.0 per bet: one draw (a 6/6 with its nested 5/5, +348 EUR) was everything, the other 60 bets lost 38 EUR. The pick3 XGBoost and CatBoost winners were single straights (+756 and +676 EUR); the pick3 statistical bests (21 and 42 per bet) were one and two straights.

Evidence: the per-day intermediate values of these trials were negative for most of the window and jumped on one day.

Decided: trials are scored by a lower confidence bound over the days (mean − std/√days, the estimator `HyperoptEnsemble.py` already used); keno bets capped at the lucky-strike threshold of 20 EUR net; positional games by slot hits with the capped-profit bound as a 0.001 tie-breaker; hits bound for games without a payout table.

Why: almost every pick3 window is a flat loss once a straight is capped, so profit alone would rank noise; the Backtester's own pick3 `_hits` column is a set count that scores a box like a straight, so `TuningScore` counts slot hits from the drawn-order ticket.

Finding: on the September data every keno and pick3 trial's bound was negative, as a fair ticket's would be.

### Default tuning window raised from 31 to 90 draws

*Page: [tuning](tuning.md)*

Decided: `-d` defaults to 90 draws for the statistical and boosting tuners (31 before).

Why: 31 days were decided by single payouts.

Finding: the boosting refit cadence scales with the window (five blocks at 29 days or more), so a boosting trial's cost, its 20-minute budget and the parallelism stayed unchanged; the run grew only by up to two reference backtests per strategy and game. Statistical trials and the keno precompute took roughly twice as long as at 31 days.

### Champion/challenger gate replaced writing the study's best

*Page: [tuning](tuning.md)*

Finding: every run wrote `study.best_params`, the best trial the study had ever seen, which under the old objective was the trial that caught the biggest payout (the keno 5.0 was never approached again: 2.13, 1.26).

Decided: this run's best completed trial is the challenger and replaces the served parameters only if it beats the re-scored incumbent and the untuned defaults by `--gate-margin`; the defaults are written back when they beat the incumbent; a trial without a finite score is never a challenger; a reference that cannot be scored cannot block.

Built: references scored through the strategy's own objective with an `optuna.trial.FixedTrial`, each in a forked child (`HyperoptRunner.run_isolated`); every decision recorded under `tuningGate`; `modelScores` carries the score of what is served, and an unscored row loses its old raw-profit entry.

Why: the coordinator must never run a fit itself before forking the next study's trials; a weight measured on another scale must not stay.

### Per-model keno subset flags were never read

*Page: [tuning](tuning.md)*

Finding: the per-model keno flags the tuners searched (`lightgbm_use_5`, `markov_use_6`, ...) were written to the file but never read at serve time; `Predictor.getKenoSubsetSizes` uses the global `use_<n>` flags for every row. A trial's value depended on ticket sizes that never reached production, and the gate would have compared unlike tickets.

Fixed: trials and references bet the served sizes (`served_keno_subsets`); the stale per-model keys are ignored.

### Keno subset precompute bounded at three trial budgets

*Page: [tuning](tuning.md)*

Decided: the keno subset-tuning precompute, the one step no trial budget reaches, is bounded at three trial budgets (an hour); the row is skipped for the run when it does not finish.

### MarkovMonteCarlo pick3 ticket made per-slot

*Page: [models](models.md)*

Fixed: `MarkovMonteCarlo Model`'s pick3 ticket was the sorted set of its top-voted unique digits (never a repeated digit, order meaningless), so every straight/pair payout it was tracked on was scored against a scrambled ticket. It became the per-slot mode of its simulated tickets in drawn order, the same tallies its `score_positions()` gives the positional meta-learner.

Finding: the row's tracked pick3 history before this fix is not comparable with what follows.

### Markov fallback range derived from the data

*Page: [models](models.md)*

Fixed: nothing ever called `setGameRange`, so an unseen-context fallback in `Markov` used the 1-80 default for every game and could emit an impossible digit. The range is now derived from the data the model is built on (pick3 0-9, lotto 1-45, a special-only pass its special range).

## 25 August 2026

### RL ticket rows stored without special columns

*Page: [models](models.md)*

Finding: every `RL Ticket Model` ticket since late August 2026 was stored mains-only in EuroMillions, EuroDreams and Vikinglotto, because the policy builds main numbers only. Those tickets cannot be completed afterwards, so they count on hits only and carry no profit on the prize tables.

## 22 August 2026

### Second out-of-memory kill; training moved to a child

*Page: [models](models.md)*

Finding: the Predictor was OOM-killed a second time, at 10.3 GB RSS.

Built: all deep-learning training runs in a one-shot spawned child process per day. An OOM in the child surfaces as a caught `BrokenProcessPool`: that day loses only its deep-learning rows (the half-built file is repaired on the next run), everything else still runs.

Why: recycling the process per day releases the memory that caused the kills.

## 20 August 2026

### Predictor killed by the memory limit

*Page: [models](models.md)*

Finding: the container's 16 GB memory cgroup OOM-killed the Predictor at 16.7 GB RSS: a single long-lived process accumulated TF/Keras allocations across about 24 model trainings and was killed without a trace.

## 15 August 2026

### Heavy deep-learning rows switched off in the daily run

*Page: [models](models.md)*

Decided: the heavy deep-learning rows (LSTM, TCN, Unified) were switched off in the daily run from mid-August 2026.

Why: their unbounded training blocked the prediction flow for hours.

Finding: the rows had no tracked history for about a month as a result.

## 1 August 2026

### A hung run held the pipeline lock for two days

*Page: [operations](operations.md)*

Finding: in August 2026 a run hung alive while holding `process.lock` for two days; a single log line was the only evidence, and no predictions were produced meanwhile.

Decided: a blocked queue has to stay noisy. Waiting on the lock was re-logged every half hour, and after six hours (the point where `runHyperopt.sh` used to give up) the wait was recorded as a blocked entry on the Jobs & services page.

### Ensemble candidates must be recently present

*Page: [tuning](tuning.md)*

Finding: the `LSTM Base Model` row stopped appearing in mid-August 2026, still covered 79 of 87 lotto days, got selected, and the served SubsetEnsemble row was then skipped daily for a missing member.

Decided: a candidate must also be present on at least three of the last five days, next to the 80% coverage of the window.

## 3 February 2026

### Markov row switched to per-column transitions

*Page: [tuning](tuning.md)*

Built: on 3 Feb 2026 ("updated markov to learn transition t+1") the `Markov Model` became one table per column, from the number in a column of the previous draw(s) to the number in the same column of the next draw.

Finding: the Backtester, the tuner and the meta-learners scored this definition from then on; `MarkovBayesian Model` and `MarkovBayesianEnhanched Model` kept the within-draw table.

### Label smoothing left the LSTM loss

*Page: [models](models.md)*

Finding: label smoothing left `LSTM Base Model`'s loss on 3 Feb 2026 (commit 49bcb2f5). From then on the row trained on plain categorical cross-entropy; the tuned `labelSmoothing` was stored but not applied.

## 1 August 2025

### Mean-minus-std repeat objective tried and reverted

*Page: [tuning](tuning.md)*

Built: a mean-minus-std variant over repeated evaluations per trial was added in August 2025 (the original `Hyperopt.py` had three repeats per trial).

Decided: reverted a week later.

Finding: repeats could not have helped; the Backtester is seeded per day, so a repeat returns the same number. The luck is in the draws of the window, not in the model's randomness.

## 13 February 2025

### Markov row learned a within-draw table

*Page: [tuning](tuning.md)*

Built: from 13 Feb 2025 the `Markov Model` learned one table over the whole game, from each number to the next number inside the same sorted draw (the shape of a ticket, not time).

Finding: the bonus and star columns rode along in that table as the last step of every draw.

## Undated

### Optuna dashboard no longer started by the server

*Page: [operations](operations.md)*

Decided: the server stopped starting and linking the Optuna dashboard; it is started by hand (`optuna-dashboard sqlite:///db.sqlite3`).

### Login and audit design reasons

*Page: [operations](operations.md)*

Decided: the administrator's credential lives only in the environment and is not editable from the web, since it is the one that can change everyone else's.

Decided: accounts, secrets and state live in the git-ignored `config/` folder because the daily predictor commits everything under `data/`; what an account has seen is kept apart from the password hashes.

Decided: a failure to write the audit trail is logged and swallowed: a trail that can break a sign-in is worse than one that misses a line. With only one of `WEB_USER` and `WEB_PASSWORD` set the server refuses to start rather than silently running open.

Decided: the run banner is shown to every reader, so a reader who wonders why today's draw is missing gets the answer instead of an empty card.

### Process-per-trial runner and trial budgets

*Page: [tuning](tuning.md)*

Built: `src/HyperoptRunner.py`, one coordinator for every tuner with expensive trials: forked process per trial, parallel within a memory gate, crashed trials marked failed, teardown on Ctrl+C or kill, stale `RUNNING` trials failed at the next start, `constant_liar` sampling.

Built: `HyperoptStatistics.py` got the wall-clock budget (1200 s) and prewarms the keno precompute in the parent; `HyperoptRLTicket.py` runs one trial per core with a scratch policy directory and BLAS pinned to one thread; `HyperoptQuantum.py` got an 1800 s deadline; the deep-learning child got a 2 h budget.

Evidence: the keno precompute took 43 min in production when rebuilt; a hung deep-learning trial once had to be found and killed by hand.

Built: `runHyperopt.sh` waits up to 6 h for `process.lock` instead of letting each tuner exit on a live lock.

Why: with the deep-learning rows back in the daily run, a long Saturday run would otherwise silently skip the week's tuning.

### Ensemble search: enumeration replaced TPE

*Page: [tuning](tuning.md)*

Finding: sampling boolean flags independently, TPE collapsed onto its mode: a production run spent 162 trials on 37 distinct subsets, one of them 62 times, and the process-per-trial runner spent ~2 s launching each 5 ms evaluation.

Decided: the space is enumerated exhaustively when it fits the budget, else a deterministic hill-climb; each combination evaluated once (2-20 ms in-process; writing a trial to SQLite ~70 ms).

### Ensemble subsets need 60% joint coverage

*Page: [tuning](tuning.md)*

Finding: with a looser floor the search found a six-row subset that broke even on the ten days its members coexisted and ranked it above every subset that lost keno's house edge over 300 days.

Decided: a subset counts only when its members coexist on at least 60% of the window.

Why: every scored subset then sits on nearly the same draws; with thousands of subsets such a fluke is always there to be found.

Finding: rows only weeks old are not candidates at the default window; they join as they age into it.

### CatBoost depth capped at 7 in the search

*Page: [tuning](tuning.md)*

Decided: CatBoost's tree depth is searched over 1-7; XGBoost and LightGBM keep 1-10.

Evidence: median minutes per trial by depth: 1-6 → 1-4, 8 → 24, 10 → 64, single trials up to 12 hours (symmetric trees cost 2^depth).

### Boosting cost gate for predicted timeouts

*Page: [tuning](tuning.md)*

Finding: TPE proposes its first ten trials at random, and on keno roughly half the search space cannot finish one refit block inside the budget; keno LightGBM burned six 20-minute timeouts in its first seven trials.

Decided: a configuration at least as expensive (fit-cost proxy) as one that already timed out under the same budget tag is skipped and not counted toward `--trials`.

### Boosting refit cadence

*Page: [tuning](tuning.md)*

Decided: one fit per block of days (`--refit-every`, default the window over five blocks), block-aligned on the data before the block, identical for every trial.

Evidence: eurodreams CatBoostMultiLabel (2 trials × 21 days): 7.5 min at cadence 1, 66 s at cadence 7, objective values in the same range.

### Boosting threads per library and parallel trials

*Page: [tuning](tuning.md)*

Evidence: CatBoost scales (one fit: 4 threads = 3.1x); giving XGBoost 5 threads made a study 5x slower; an inherited 16-thread BLAS pool cost ~10 cores of spin-waiting per fit.

Decided: CatBoost gets the idle cores; XGBoost and LightGBM fit single-threaded with BLAS/OpenMP pinned to one thread, and their trials run in parallel (3 at a time with 5 refit blocks on 15 cores) within a memory reserve.

### CatBoost border count exposed, default kept

*Page: [tuning](tuning.md)*

Finding: on this data (integer features with at most 50 distinct values) 32 against 254 made no difference in fit time (1014 s vs 1016 s for a 50-classifier multi-label fit) or ranking (Spearman 1.0).

Decided: `--catboost-border-count` stays at 254; the knob is for experimentation only.

### Boosting tuner rebuilt as a mirror of the statistical one

*Page: [tuning](tuning.md)*

Finding: the legacy boosting tuner could not run: it imported `src/LSTM_ARIMA_Model.py`, `src/RefinemePrediction.py` and `src/TopPrediction.py`, none of which existed any more.

Built: it evaluates through `src/Backtester.py`, scores with the shared function instead of raw total profit, bets the served keno sizes and writes `modelScores` so the boosting rows are weighted in the vote.

### Quantum score table collected once and cached

*Page: [tuning](tuning.md)*

Built: the backtest score table is persisted to `data/hyperOptCache/meta_score_table_<game>.joblib` and reused by `TrainMetaLearner.py` in the same weekly run (any new draw or changed base-model parameter recollects).

Why: the pipeline's most expensive stage runs once, not twice.

Finding: kernel and RBF-control trials run in under a second, VQC trials in seconds to half a minute.

### Special-column ranges determined from the data

*Page: [tuning](tuning.md)*

Finding: no special range is hardcoded; `determine_special_range` found Euromillions stars 1-12, EuroDreams dream number 1-5, VikingLotto super viking 1-8.

### Pick3 meta-learners use a positional formulation

*Page: [tuning](tuning.md)*

Decided: pick3 is trained on the 30 (position, digit) pairs per day with one classifier per position, instead of being skipped.

Why: a per-number ranking cannot express digit order or repeated digits.

Built: base models expose `score_positions()`, normalised per slot so the learned weights do not depend on tuned simulation counts; this gave pick3 the classical meta-learner rows for the first time.

### Real LSTM/TCN fusion replaced the Unified prototype

*Page: [models](models.md)*

Built: `UnifiedLstmTcn` and `UnifiedLstmGruTcn` concatenate their branches before a shared attention, pooling and output head, and run as two rows with their own tuner studies and prefixed keys (`unifiedLstmTcn_*`, `unifiedLstmGruTcn_*`), so they do not overwrite LSTM Base's tuned values.

Why: the old `src/Unified.py` prototype trained LSTM, GRU and TCN separately and only averaged their output probabilities afterwards: an ensemble, not a fusion, and never wired into anything.

Decided: no Markov blending in either fused model (out of scope at the time).

### Model dispatch through MODEL_REGISTRY

*Page: [models](models.md)*

Fixed: `Predictor.py` and `HyperoptDeepLearning.py` selected the model with `modelToUse = tcn if "lstm_model" not in model_type else lstm` and then called a hard-coded, LSTM-only setter block. `TCNModel` had none of those setters, so any model type other than `lstm_model` would have crashed immediately (none was ever used until the fused models).

Built: `HyperoptDeepLearning.py` dispatches through `MODEL_REGISTRY`, mapping each model type to its own instance and `configure` function.

Finding: at that time `tcn_model` was still not exercised by either script's sweep, and every dataset was hard-coded to `lstm_model`; the TCN row became live later.

### External feedforward network compared, not ported

*Page: [models](models.md)*

Finding: sminerport/SequencePredictionANN, suggested as a comparison point, uses a single-hidden-layer sigmoid feedforward network trained with MSE, without recurrence, convolution or attention; its own README lists LSTM/GRU as a future improvement.

Decided: not ported; it is a step below what `LSTM.py` and `TCN.py` already do, kept as a baseline data point only.

### Six boosting rows on one shared implementation

*Page: [models](models.md)*

Built: three libraries (XGBoost, LightGBM, CatBoost) in two formulations (per-position multiclass, multi-label) as six tracked rows sharing `src/BoostingBase.py`; XGBoost gained `score_numbers()` with this alignment.

Why: a difference between rows had to be attributable to the library or the formulation and not to incidental plumbing. Multi-hot features answer a membership question; raw sorted values encode order-statistic structure.

Decided: `XGBoost Model` keeps the earlier `xgBoost` prefix and `useBoost` flag so its tracked history stays continuous.

Decided: the multi-label formulation is skipped on Pick3, where set membership can represent neither digit order nor repeated digits.

### Keno subset sizes unified across all rows

*Page: [models](models.md)*

Fixed: the deep-learning rows hard-coded `range(5, 11)` and so bet at all six keno sizes while every statistical model played only the tuned ones (at the time just `use_10`), which made their tracked results non-comparable. Every row now asks `getKenoSubsetSizes` for the tuned `use_5`..`use_10` flags.

Built: `HyperoptDeepLearning.py` reads the same choice through `tuned_keno_subset_sizes`, falling back to all six only when a game has no tuned flags, so its profit signal never silently becomes zero.

### Per-slot vote for the positional games

*Page: [models](models.md)*

Built: on pick3 and Joker+ the `WeightedEnsemble Model` became a vote per slot (`Helpers.build_positional_vote_predictions`) over the rows that own a per-position model; argmax per slot, ties to the lowest digit, duplicates and drawn order kept; the row carries `positionConfidence`, the day file `positionFrequency`.

Why: a set-style top-3 sorts the digits and can never express a repeated digit.

Evidence: 28% of pick3 draws contain a repeated digit.

Decided: the meta rows and the deep-learning research rows do not vote: the former are aggregates of the voters, the latter emitted identical tickets, so an all-rows vote would double-count.

### SubsetEnsemble row served from a tuned selection

*Page: [models](models.md)*

Built: `SubsetEnsemble Model`: the WeightedEnsemble vote restricted to the rows `HyperoptEnsemble.py` selected (`subsetEnsembleModels`, `subsetEnsembleWeighted`), served through the shared recipe `Helpers.build_vote_ensemble_predictions` so the served ticket is what the tuner scored.

Decided: not served until a selection exists, and skipped on a day one selected row did not run; a vote among the remaining rows would be a different ensemble under this row's name.

Decided: its own result is never written into `modelScores`, so it cannot feed back into its members' weights.

### Meta-learner saw only the special column

*Page: [models](models.md)*

Fixed: the meta-learner's `collect_scores` data only ever saw the special column, never the main numbers. A second, separately trained model in the same artifact now ranks the special column(s) independently, mirroring the WeightedEnsemble split.

Decided: `HybridStatisticalModel` is excluded from the base models, since it is itself a vote over several of them and would be circular.

### MetaLearnerV2 added as its own row

*Page: [models](models.md)*

Decided: a second model class per game (`GradientBoostingClassifier`, `meta_learner_v2.joblib`) was added as its own tracked row instead of replacing `MetaLearner Model`.

Why: a tree-based model can pick up nonlinear interactions between base-model scores that a logistic regression cannot, and its errors need not correlate with the linear model's, so real-life tracking can show which is worth keeping.

Built: both rows share the base-model scores (cached by feature-name set, so nothing is scored twice).

### Rebuild flag did nothing

*Page: [models](models.md)*

Fixed: `-r/--rebuild_history` existed but did nothing; it now force-regenerates (overwrites) the last `-d` draws, existing files included.

Built: gap recovery anchors on the newest existing prediction file and builds every missing draw after it plus interior holes within the last `-d` draws, without overwriting existing files.

### NaN training runs contained

*Page: [models](models.md)*

Fixed: exploding gradients on some hyperparameter combinations (most often keno's 20 x 80 output space) drove the loss to NaN. Training stops at the first NaN batch (`TerminateOnNaN`) instead of burning the early-stop patience on dead epochs; a healthy earlier epoch's checkpoint is restored; if the very first batch is NaN the model raises and the day's row is skipped.

Why: a prediction from NaN weights is an argmax over garbage and would pollute the tracked history and the WeightedEnsemble vote.

### Research rows implemented

*Page: [models](models.md)*

Built: `GNN Model`, `Transformer Model`, `Autoencoder Model` (with the `anomalyWatch` z-score monitor), `RL Ticket Model` and the entropy and divergence analysis run in the daily pipeline as tracked rows or monitoring layers.

Decided: the three light rows run regardless of `--ai`, inside the same spawned child, each with its own `use…` flag.

Evidence: at two smoke-test epochs on CPU the three light rows together cost less than a single `UnifiedLstmGruTcn` training.

Decided: the Autoencoder's label smoothing defaults to 0 so its negative log-likelihood stays an honest likelihood.

### Hits counted per pool, not as one intersection

*Page: [scoring](scoring.md)*

Decided: main numbers scored only against the drawn mains, special columns (stars, dream number, viking number) only against the drawn specials; shown as `N (M)`. Lotto followed the real tiers: six played numbers against the six mains, the bonus only supplementing a partial match and matched against the played numbers.

Why: the pools are separate drawings, so a predicted main equal to a star's numeric value was not a hit; a full Lotto main match makes a bonus match impossible.

Built: the split was carried through the day views, `matchingNumbers` in the day files, `draws.js`, the report's `avg_hits` / `avg_special_hits`, the lag analysis, the randomness watch and `src/Backtester.py`, whose baselines were changed to bet main-sized tickets.

### Games classified once as positional or set-based

*Page: [scoring](scoring.md)*

Decided: one predicate (`Helpers.is_positional_game`) decided every positional branch instead of tests on a game name; at the time it covered Pick3 and Joker+.

Why: positional games keep the drawn order, repeat digits, use per-position models and have no set-style rows.

### Joker+ modelled as six digits plus a categorical sign

*Page: [scoring](scoring.md)*

Decided: Joker+ was modelled as a 6-slot positional game with the zodiac sign as one categorical special column, encoded 0-11 at every CSV parse site. Hits were tracked as `L/R (Z)` after the regulation (Reglement Joker+, Sept 2023): runs of consecutive matches from the left and the right end, plus the sign.

Decided: `RL Ticket Model` was left out for Joker+ and the per-slot vote rows stayed off unless `useJokerplusEnsemble` was set.

Why: the player cannot choose the digits (combinations are system-generated, only the sign is selectable), so digit ticket construction would be fiction; digit predictability is an integrity signal, and the sign's own tier only refunds the stake.

Finding: 86% of Joker+ draws repeated a digit.

### Payout rules for Pick3 and Joker+ taken from the regulations

*Page: [scoring](scoring.md)*

Built: `pick3_ticket_profit` followed the Belgian Pick-3 rules (Reglement Pick-3, July 2024): all four bet types on one ticket (4 EUR, triples 3 EUR), prizes cumulating, an exact hit netting +676 or +756. `jokerplus_ticket_profit` followed Art. 27 of the Joker+ regulation: stake 1.50 EUR, 20,000 EUR for six digits, 200,000 EUR with the sign, otherwise the left and right run prizes plus 1.50 EUR for the sign.

### Keno profit made net of the stake

*Page: [scoring](scoring.md)*

Fixed: `keno_ticket_profit` had returned gross wins and double-counted the stake on losses; it was changed to payout minus the 1 EUR stake.

Why: profit per bet had to be comparable across games.

### Short records sorted below the ranked rows

*Page: [scoring](scoring.md)*

Decided: models with fewer scored draws than `minDrawsForRanking` (10, or the largest count available if lower) were listed but marked as a short record and sorted below the ranked ones.

Why: a two-day-old model could otherwise claim "best" off one lucky draw. Averages per bet and per draw were used rather than totals because models joined the tracking at different times.

### Next draw's date derived from the stored history

*Page: [scoring](scoring.md)*

Decided: the draw a prediction applies to was derived from the weekdays of the game's last 40 stored draws rather than from a hardcoded calendar, so a schedule change is picked up and an older page is read with the schedule of its own time.

Evidence: checked against the full stored history, the rule reproduced the draw that actually followed in 765 of 767 cases; the two misses were a missing 31 December file for the two daily games, a gap in the stored data rather than a wrong schedule.

Finding: a coming-draw date already in the past appeared when the predictor had not run since, for example while the weekly hyperopt held `process.lock`.

### Phase-shift persistence check automated

*Page: [scoring](scoring.md)*

Built: each run kept only its single best lag peak per model and appended it to `data/database/lagPeakHistory.json` (one entry per run date, last 60 runs); the page showed the peak with a z-score, the most frequent peak across runs (highlighted from 3 runs with 50% agreement) and a run-length-encoded trail.

Why: with under about 100 scored draws per lag the best lag moved around by chance; only the same peak lag held over time would point to a real phase shift.

### Combination search with a shuffled-history control

*Page: [scoring](scoring.md)*

Built: per game every pair and triple of ranked rows was scored on shared draws (roadmap item 2): net profit per draw for keno, Pick3 and Joker+ with a greedy build-up, best line held per draw for the hit-scored games, and a control that re-ran the search 100 times with each draw's result moved to another day.

Why: hundreds of combinations were scored, so a best one existed by luck alone; profit per bet of a set is a stake-weighted mean and can never beat the best member, so it was shown, not ranked on.

Evidence: scores were computed once as matrix products, and the section added under two seconds to the daily run.

### Quantum track proposed as a research layer

*Page: [research](research.md)*

Decided: quantum models were added as an adversarial test of the draw process, not on the assumption that a random draw can be predicted. The first integration was to be a quantum meta-learner on the existing meta-learner table, as its own tracked row, never replacing a classical meta-learner.

Why: the quantum-kernel model gives a clean comparison with a classical RBF support-vector machine; the variational classifier was to follow once data flow, persistence and evaluation were stable.

Decided: phases Q0 (classical controls first), Q1 (quantum meta-learning), Q2 (randomness discrimination), Q3 (direct quantum scoring), Q4 (Grover candidate search). The original proposal assumed seven base-model scores reduced to four features on four qubits, an opt-in flag, and a `src/quantum/` package with an `experiments/quantum/` folder.
