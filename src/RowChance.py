"""
Q0, the per-row chance test (27 Oct 2026, B3 of the 26 Oct weekly reading; README "Controls"): would a row's hits on
its live draws be this good by chance, and has a row that looked good gone on to show it on new draws?

Until 27 Oct 2026 the Q0 card read each ranked row's hits per draw over ALL its stored draws against one band per game
- the best of 8 untuned rows on 120 fair draws plus 2 sd across 3 seeds (NullControls.py) - and called the rows over it
"above the band". With the rows' own tickets and fair draws that label showed at least one row above in 98% of lotto
weeks (26-57% in the other games): the band knows neither a row's record length nor its own fair level, which depends
on its ticket's shape (lotto's 7-number tickets of Nov 2025 - May 2026 are worth 0.933 hits against 0.800, pick3's by
its distinct digits, keno's DL rows hold numbers 71-80 that cannot be drawn) and, in a market, on the bins a stretch
favours. And week after week it re-read the same record plus a draw or two ("3rd week above"). The band stays as
context in the Controls drawer only; nothing is labelled, greyed or counted on it any more.

THE TEST, per row, on its LIVE draws - the live record of Helpers.generate_model_performance_report: a lottery ticket
saved before the draw's sales close (a ticket rewritten after the draw as it stood at the close; src/Liveness.py), a
market day whose ticket was out before the close - on the card's own hit scale (main hits per draw; pick3's digits in
place since 22 Dec 2026; Joker+ L + R; a market's slot hits per day or week):
  lottery  the EXACT fair-draw null. Given each draw's ticket, a fair draw's hit count has a known distribution: the
           hypergeometric for the set games and keno's 20-number ticket (its distinct in-range numbers against the
           drawn count; the ranges are HyperoptStatistics.GAME_CONFIG's, asserted by the self-check), pick3's
           Binomial(its positions, 1/10) - a digit in its place - and Joker+'s run rule over its positions. The
           record's total is their convolution: p = P(total >= the row's hits). Exact for any record length and
           ticket shape. A permutation null would condition on the stretch's own draws and could never see the one
           edge a lottery could have (numbers that come up more often), so it was not used (the design's
           measurements, 26 Oct 2026).
  markets  a BLOCK permutation null - there is no fair draw: the bins are expanding-window deciles and a stretch's bin
           mix is not uniform. The row's own tickets are shuffled among its own live days within blocks of BLOCK
           consecutive live days (live weeks for the week games), the outcomes fixed, PERMUTATIONS times, seeded by
           the record (crc32 of 'game|row|n|last date', so p does not move between two runs on the same record):
           p = (1 + #{shuffled >= observed}) / (B + 1). A row that calls the same bins every day scores the same
           shuffled (p = 1), and the bins a few days favour stay with those days: a stretch's bin mix and the drift
           of its volatility regime do not count as skill. What it does not remove: a row that TIMES the regime
           within a week can still pass - real, but it carries no direction; the market rows' proper score against
           GARCH (MarketRows.py) stays the reference for that. A free shuffle over the whole stretch counted regime
           drift (the critic, 26 Oct: crypto LSTM Base p 0.027 free, 0.053 in blocks of 7).
           CONSERVATIVE for a row that follows recent outcomes (22 Dec 2026; until then this text and the
           documentation called the test slightly anti-conservative): the ticket of day t is made from the outcomes
           through t - 1, and inside a block the shuffle pairs it with days it has already seen. Every market row
           looks back, so its shuffled level sits above what a row without skill reaches on an unseen day and p is
           pushed towards 1 - on production's live record of 20 Dec 2026 a ticket scored 0.736 (crypto) / 0.560
           (shares) hits against the in-block days it had seen, 0.640 / 0.487 against the later ones and 0.620 / 0.497
           on its own day; the block p averaged 0.71 / 0.64 over the 30 rows. Rows that lean on yesterday's bins carry
           most of it (a planted +0.22 hits a day was found in 57% / 63% of the rows, in 0-17% of those).
  markets, beside it (22 Dec 2026, FORWARD): the forward difference - per live day the ticket's hits on its own day
           minus the same ticket's mean hits on the next FORWARD live days' outcomes, which it cannot have seen (fewer
           forward days at the record's end, none for the last day, which is left out); the mean difference with a
           one-sided sign-flip p (PERMUTATIONS flips, seeded like the shuffle). Near days keep the regime, so drift
           still does not count. With it "seen" and "unseen" - the ticket's mean hits on the FORWARD live days before
           and after its own - and their gap, so a block p near 1 reads as "follows recent outcomes"; and the row
           against the persistence ticket (yesterday's outcome played today) as a paired difference with its own
           sign-flip p, because the forward difference credits plain persistence where the bins are autocorrelated.
           The forward test is weaker on short records (a planted +0.22 on 36 share days: found in 37% against the
           block test's 63%), so it is RECORDED, not used: the flag and the verdict stay on the block p until both
           have run side by side; every flag and verdict of a market row keeps both p values.
The family: the rows with at least minDrawsForRanking live draws (week games: 10 live weeks - no family before about
13 Dec 2026). Holm over the family at ALPHA ("holds"); "under" = raw p < ALPHA, always next to what chance puts there
(the sum of each row's real discrete level P(p < ALPHA) for the exact test, m x ALPHA for the permutation). Under fair
draws Holm gives a false "holds" in 3-4% of weeks per card, so with eight cards about one week in four shows one
somewhere: "holds" and "under" are this week's figures, never a colour, a chip or a streak (admin.js). The payout
games (keno, pick3, Joker+) are tested on hits too, information only.

FRESH EVIDENCE, the one thing that counts (a row "confirmed"). From the first Sunday F on which a row's live draws
dated before F (at least minDrawsForRanking of them) read p < ALPHA, the row is "followed": its live draws dated on or
after F are kept apart, and once there are verdictLength of them, exactly those are tested alone - "confirmed" at
p < the attempt's level, "not confirmed" otherwise. Before that it is "running" (the figures so far, no p: a p read
week after week until it dips is no verdict), and "stopped" once no new live draw has come for STOPPED_DAYS. Measured
for a worthless lotto row (sim_fresh.py): reading the fresh p every week at 0.05 would confirm 0.91 false rows per
27-row card-year; the fixed length at 0.01 about 0.04.

THE VERDICT IS RE-TESTABLE (22 Dec 2026; until then one verdict on 10 to 52 draws was kept for good, and a lotto row
with a true +0.16 hits a draw ended "not confirmed" for ever in 123 of 150 simulated five-year records):
  length    from the power wanted, not from the length that happened to flag: the fewest draws at which the verdict has
            VERDICT_POWER at the stated edge - VERDICT_EDGE more hits per draw than the fair level, the alternative
            each draw's fair distribution tilted exponentially to that mean - at least MIN_VERDICT, at most a year of
            the game's draws and never over MAX_VERDICT (max_verdict: 104 for the games drawn twice a week, 52 for
            Vikinglotto, 156 for the daily ones; a verdict that took three years would outlive the row's method).
            verdict_length, exact, on the ticket shape of the newest draw that flagged the row. A market row has no
            fair distribution to plan with: MIN_VERDICT. The power of the verdict as taken, at the same edge, is kept
            with it (exact on the judged draws' tickets; a market row's from the shuffled sd, a normal approximation)
            and stands beside "not confirmed", which without it reads as "random".
  attempts  after "not confirmed" a row can be flagged again, on its live draws dated AFTER the verdict's last draw
            only (at least minDrawsForRanking of them before the Sunday, p < ALPHA; never a draw that flagged or
            judged it before), and is judged on new draws again at the next level of VERDICT_LEVELS (0.01, 0.005,
            0.0025: under 0.02 spent in all). The attempt number is kept and shown, the earlier verdicts stay in
            "past". After the last level the row stays "not confirmed"; "confirmed" is never reopened. The levels
            hold for a row whose method stands: a series break (below) starts the running attempt again, and a tuner
            that replaces a row's values after a poor stretch cancels the follow-ups that were going badly. Worst case
            simulated 2026-12-23 (values replaced after every month under the fair level, three years): the first
            attempt confirms 1.8% of worthless keno rows instead of 1.0%, 0.1% of lotto's.
  reopened  a verdict taken on fewer than MIN_DRAWS draws (the rows flagged before 22 Nov 2026: 10 to 25) is no
            verdict: the row runs again from the same Sunday F to the new length, at the same level - whatever the
            short verdict said - and that verdict moves to "past" marked "reopened". A row still running under an
            older, shorter length gets the new one.

SERIES BREAKS, named here so that no record mixes two things:
  SERIES         a game whose hit scale changed (pick3, 22 Dec 2026: digits in place, until then the distinct digits
                 shared). Every flag and verdict kept for it was taken on the old scale: the game's entry is emptied
                 and its Sundays are replayed once on the new one (from testFrom, as a first run does); the entry
                 keeps the date under "series".
  series breaks  a row whose method changed (game, row, the first draw date of the new method): its earlier draws
                 are another row's. From that date on a follow-up that has not got its verdictLength draws before the
                 break starts again on the draws dated on or after it (the flag that made it followed stays, the draws
                 in between are counted as "setAside"); a new flag or a flag after "not confirmed" reads only the draws
                 from the break on. The row's whole-record p above still reads every live draw and carries
                 "seriesBreak". The date is read from what the day files say, not from a planned deploy day (23 Dec
                 2026); the latest of these counts:
                 METHOD_CHANGES  a code change, the rows it changed and how a ticket of the new code is told: by when
                                 it was made (madeAt), or by the mark the new code leaves in the day file (the vote
                                 rows' "methods" stamp, src/VoteRows.py, or a deep-learning row's "trainingRecord",
                                 src/WeightsStamp.py - Joker+ has no vote rows; or the "method" one row's
                                 trainingRecord names, for a change to that row alone; or either of the two, for a build
                                 of many rows). The break is the day after the first
                                 day file that carries such a ticket and carried it before its draw closed (a rebuilt
                                 day says nothing: its live ticket is the old one). Found once by note_breaks, kept in
                                 the entry's "methods" {change: date} and never looked for again.
                 the boosting rows' served parameters (served_digests): a row whose values changed - the reset tool, a
                                 tuner's replacement, a manual value - breaks at the first ticket made after the
                                 parameter file was written. The digests are kept in the entry's "served".
                 SERIES_BREAKS   a line by hand (it travels with the code that changes the method).
                 "seriesBreaks"  {row: date} in the kept entry: what note_breaks found for the boosting rows, and what
                                 set_series_break was asked to set (a change made on the running system).

PERSISTED, so F and a verdict never move: data/database/rowChance.json (FILE_NAME), written by the report with sorted
keys and only when it changes, so a rerun without a new draw leaves it - and git - as it was. Per game: checkedThrough
(the newest Sunday tested), freeze (the since.json date it was kept under), testFrom (after a reset, the first Sunday a
flag may take), rules (RULES, the version of the follow-up rules the entry was last kept under), series (SERIES, when
the game has one), seriesBreaks ({row: date}, when a method change set one), methods and served (the two readings of
note_breaks, above) and per followed row {since (F), flagDraws, flagP, flagMean, flagNull, verdictLength, state
('running' or the verdict), verdictAt (the date of the draw the verdict was taken on), decidedOn (the report's date
that took it), p, mean, null (the verdict's figures), attempt, alpha (the attempt's level), power, edge (the verdict's
power at +edge hits per draw), and where they apply past (the earlier verdicts), reopened, freshFrom, seriesBreak,
flagForwardP, forwardP, forwardDiff (markets)}. An entry written before 22 Dec 2026 has none of the new fields and
loads: a row without "attempt" is on its first, at VERDICT_ALPHA. First write wins: the first run with no entry for a
game replays its Sundays
ONCE (every row ever flagged on a Sunday on or after the since.json freeze declared then - the first replay applies the
freeze as the reset rule would have, 30 Oct 2026, so no flag from before it is kept - an entry the replay of
28 Oct kept under the freeze without it (no testFrom) is reset once by the next run; daily runs end with the
replay's flags and verdicts, decidedOn apart, as long as every draw dated before a Sunday is in by that Sunday's run:
27 Oct 2026 review, on production's record); every later run tests only the Sundays after checkedThrough, for the rows
not followed and those judged "not confirmed" (the first run under RULES 2 replays, once, the Sundays after each such
verdict), and reads a decided verdict back - never recomputed, whatever later happens to the record (a liveness
rescan, a change of minDrawsForRanking, a rewritten day file). A renamed row is a new row. The resets: a since.json
freeze declared after the game's entry was kept (freeze moves forward) drops the entries of the rows flagged before
the new freeze date - the design they were flagged under is gone - and those rows are tested again from the first
Sunday on or after it; no row is flagged on a Sunday before it from then on (a freeze dated ahead holds every flag
until its day); and a SERIES date newer than the entry's (above). A lottery game judged without git ('stamp only')
reads its entries back and stores nothing that day; one whose liveness could not be judged gets no test at all.

Pure: functions of the day table, the models and the stored entry; the report (src/Helpers.py) reads and writes the
file. The prototype and the calibration scripts (sim_fair.py, sim_fresh.py, placebo.py) are in the B3 design's
scratch folder, not in CI.

    python3 -m src.RowChance        # self-check (no production file is read or written)
"""

import ast
import copy
import json
import math
import os
import zlib
from datetime import date, datetime, timedelta, timezone

import numpy as np

ALPHA = 0.05            # the per-row screen, Holm's level and the flag
VERDICT_ALPHA = 0.01    # the fresh verdict of a row's first attempt (decided 26 Oct 2026)
# The level of a row's 1st, 2nd and 3rd verdict (22 Dec 2026): after "not confirmed" a row can be flagged again on the
# draws after that verdict and judged again, each attempt at half the level before - 0.0175 spent in all.
VERDICT_LEVELS = (VERDICT_ALPHA, 0.005, 0.0025)
PERMUTATIONS = 20000
BLOCK = 7               # market shuffles stay within this many consecutive live days (weeks for the week games)
FORWARD = 6             # the forward difference reads a ticket on this many later live days (22 Dec 2026)
# The verdict's length (22 Dec 2026): the fewest draws that give VERDICT_POWER at VERDICT_EDGE - that share more hits
# per draw than the fair level - never under MIN_VERDICT, never over MAX_VERDICT. Until then the length was the number
# of draws that happened to flag the row, at most 52 (on 52 lotto draws a +20% row is confirmed 18% of the time).
VERDICT_EDGE = 0.2
VERDICT_POWER = 0.5
MIN_VERDICT = 52
MAX_VERDICT = 156
# A verdict takes a year of the game's draws at most (max_verdict): its draws a week, as src/drawClose.json lists
# them (the self-check holds the two together). Lotto would need 144 draws and Vikinglotto 152 - three years of
# Wednesdays - for VERDICT_POWER; they get 104 and 52, and the power those have is said beside the verdict.
DRAWS_A_WEEK = {"lotto": 2, "euromillions": 2, "eurodreams": 2, "vikinglotto": 1, "keno": 7, "pick3": 7, "jokerplus": 7}
# The fewest live draws a row needs before it is tested and can be flagged (22 Nov 2026): the ranking's own minimum
# (10) put rows on the card on 13 to 15 draws, where one lucky ticket decides the p value. The test uses the larger of
# this and the ranking's minimum (Helpers). A verdict taken on fewer draws than this is reopened (22 Dec 2026).
MIN_DRAWS = 30
STOPPED_DAYS = 28       # a followed row with no new live draw for four weeks reads "stopped"
FILE_NAME = "rowChance.json"
VERSION = 1
RULES = 2               # the follow-up rules an entry is kept under: 2 = re-testable verdicts (22 Dec 2026)
# A game whose hit scale changed, with the date (22 Dec 2026: pick3 is read on digits in place, as the draw pages, the
# tuners and the lag analysis read it; until then on the distinct digits shared). An entry kept under an older date
# is emptied and replayed once.
SERIES = {"pick3": "2026-12-22"}
# A row whose method changed: {game: {row: the first draw date of the new method}} ("*": every row of the game).
# eurodreams QuantumMetaLearner, 22 Dec 2026: production took the 21 Dec method changes on 22 Dec, after that
# morning's run had made the ticket of the 24 Dec draw - the first ticket of the changed method is the one for the
# draw of 28 Dec. Its follow-up since 1 Nov 2026 starts again on the draws from 25 Dec on.
SERIES_BREAKS = {"eurodreams": {"QuantumMetaLearner Model": "2026-12-25"}}
# Code changes that made rows other rows (23 Dec 2026). Each: "id" (the key in the kept entry's "methods"), how a day
# file's ticket is known to come from the changed code - "from", the instant the code went live on production, held
# against madeAt; or "stamp", the methods date the new code writes on the vote rows, with a deep-learning row's
# trainingRecord (written since the same build) for the game without vote rows; or "mark", (row, method): the row's
# trainingRecord names that method or a later one; a line with both a stamp and a mark is met by either - and the rows,
# by the kind of game:
# "set", "pick3", "joker", "market", or a game's own name. A later change: a line here with the new
# VoteRows.METHODS_SINCE; the old lines stay (a game that has not drawn since still needs them).
_DEEP = ("LSTM Base Model", "LSTM Smoothed Model", "TCN Base Model", "UnifiedLstmTcn Model", "UnifiedLstmGruTcn Model",
         "Transformer Model", "GNN Model", "Autoencoder Model")
_MARKOV = ("Markov Model", "MarkovMonteCarlo Model")
_CHAIN = ("MarkovBayesian Model", "MarkovBayesianEnhanched Model", "PoissonMarkov Model", "HybridStatisticalModel")
_VOTES = ("WeightedEnsemble Model", "SubsetEnsemble Model")
_KERNEL = ("QuantumMetaLearner Model", "ClassicalSVM Model")
_READERS = ("MetaLearner Model", "MetaLearnerV2 Model", "QuantumVQC Model", "RL Ticket Model", "RL Position Model")
_UNTUNED_DEEP = ("TCN Base Model", "UnifiedLstmTcn Model", "UnifiedLstmGruTcn Model", "GNN Model", "Autoencoder Model")
# the build of 28 Dec 2026: the networks with a new reader, those with other validation windows, the rows with a set width,
# and what reads Markov's pair term on a market
_READ_ANEW = ("UnifiedLstmTcn Model", "UnifiedLstmGruTcn Model", "Autoencoder Model")
_WINDOWS = ("TCN Base Model", "Transformer Model", "GNN Model")
_WIDTH = _KERNEL + ("QuantumVQC Model",)
_PAIRED = ("Markov Model", "WeightedEnsemble Model", "RL Position Model", "MetaLearner Model", "MetaLearnerV2 Model")
METHOD_CHANGES = (
    # The changes of 21 and 22 Dec 2026 (production pulled b0a2d771 on 22 Dec, 11:00:03 in Brussels): the Markov family
    # and Laplace, Hybrid, the kernel rows' ranking, the deep-learning decode of the set games; the graph row's slots
    # on the positional and market games; the vote rows with the members they vote over.
    {"id": "code of 22 Dec 2026", "from": "2026-12-22T10:00:03+00:00", "rows": {
        "set": _MARKOV + _CHAIN + _KERNEL + _VOTES + _DEEP + ("LaplaceMonteCarlo Model",),
        "pick3": _MARKOV + _KERNEL + _VOTES + ("LaplaceMonteCarlo Model", "GNN Model"),
        "joker": _MARKOV + _KERNEL + _VOTES + ("LaplaceMonteCarlo Model", "GNN Model"),
        "market": _MARKOV + _KERNEL + _VOTES + ("LaplaceMonteCarlo Model", "GNN Model")}},
    # The build of 22-23 Dec 2026, whenever it goes live: the deep-learning ticket of the set games by inclusion, the
    # vote on scores, the Poisson rows, the foundation rows' read on the positional and market games, the regime rows'
    # count, new training settings for the deep-learning rows without tuned values, the binary cap that stopped
    # XGBoostMultiLabel from answering base rates (Lotto, EuroDreams, Vikinglotto). The Markov family is named again:
    # the fixed parameters are reset with this build. The rows that read the others' output (the meta-learners, the
    # quantum and reinforcement-learning rows) change with their inputs.
    {"id": "build of 23 Dec 2026", "stamp": "2026-12-22", "rows": {
        "set": _MARKOV + _CHAIN + _KERNEL + _VOTES + _DEEP + _READERS + ("PoissonMonteCarlo Model",),
        "pick3": _MARKOV + _KERNEL + _VOTES + _READERS + ("PoissonMonteCarlo Model", "Chronos Model", "TimesFM Model", "TCN Base Model"),
        "joker": _MARKOV + _KERNEL + _VOTES + _READERS + _UNTUNED_DEEP + ("PoissonMonteCarlo Model", "Chronos Model", "TimesFM Model"),
        "market": _MARKOV + _KERNEL + _VOTES + _READERS + _UNTUNED_DEEP + (
            "PoissonMonteCarlo Model", "Chronos Model", "TimesFM Model", "Regime HMM Model", "Regime HMM ZeroMean Model"),
        "lotto": ("XGBoostMultiLabel Model",), "eurodreams": ("XGBoostMultiLabel Model",), "vikinglotto": ("XGBoostMultiLabel Model",)}},
    # The build of 25 Dec 2026, whenever it goes live: the graph row reads which number was drawn (src/GNN.GRAPH_METHOD)
    # on every kind of game. With it only the rows that take the graph row's ticket in: the two votes and the
    # reinforcement-learning ticket on the set games, the tuned vote and that ticket on pick3, the tuned vote on the
    # markets. Not the plain vote and the position row there (they vote over VoteRows.POSITIONAL_VOTE_DEFAULT_ROWS, no
    # deep-learning row among them), nor the meta-learners and the quantum rows (ModelFactory.BASE_MODEL_NAMES: the
    # same). The tuned vote restarts also where today's selection leaves the graph row out. The build of 23 Dec named those because the statistical rows they read had changed too.
    {"id": "build of 25 Dec 2026", "mark": ("GNN Model", "2026-12-25"), "rows": {
        "set": ("GNN Model", "RL Ticket Model") + _VOTES,
        "pick3": ("GNN Model", "SubsetEnsemble Model", "RL Ticket Model"),
        "joker": ("GNN Model", "SubsetEnsemble Model"),   # the vote is off there today (JOKERPLUS_ENSEMBLE_FLAG)
        "market": ("GNN Model", "SubsetEnsemble Model")}},
    # The Transformer row's own change of 25 Dec 2026 (src/TransformerModel.READER_METHOD: a learned vector per drawn
    # value, the newest draw's state, the numbers scored on the set games), on every kind of game. A line of its own:
    # the two changes can go live on different days, so each has its mark and its date; live together, the dates are one.
    # Its ticket goes into the same rows as the graph row's, each looked up again:
    #   set     both votes (Predictor.addWeightedEnsemblePrediction takes every row but the yardstick,
    #           HyperoptEnsemble.EXCLUDED_ROWS leaves every deep-learning row a candidate) and the RL ticket
    #           (RLTicketModel.feature_rows: every row but the variant, the Council and the RL rows)
    #   pick3   the tuned vote and the RL ticket; the plain vote reads VoteRows.POSITIONAL_VOTE_DEFAULT_ROWS
    #   joker   the tuned vote, off today (JOKERPLUS_ENSEMBLE_FLAG); no RL ticket there
    #   market  the tuned vote; the position row reads the default voters, GARCH, the regime and the plain vote
    # Not the meta-learners and the quantum rows: their columns are ModelFactory.BASE_MODEL_NAMES, no deep-learning row.
    # Nor the Council (record) rows, as with the graph row: they are shown the tickets of the ten best-ranked rows, so this
    # row is at most one of ten that a language model reads, and only while it ranks among them.
    {"id": "Transformer build of 25 Dec 2026", "mark": ("Transformer Model", "2026-12-25"), "rows": {
        "set": ("Transformer Model", "RL Ticket Model") + _VOTES,
        "pick3": ("Transformer Model", "SubsetEnsemble Model", "RL Ticket Model"),
        "joker": ("Transformer Model", "SubsetEnsemble Model"),
        "market": ("Transformer Model", "SubsetEnsemble Model")}},
    # The TCN row's change of 26 Dec 2026 (src/TCN.READER_METHOD), the same as the Transformer row's of the day before, on
    # every kind of game. Its ticket goes into the same rows: it is a deep-learning row like that one, and none of the
    # readers named above tells the two apart.
    {"id": "TCN build of 26 Dec 2026", "mark": ("TCN Base Model", "2026-12-26"), "rows": {
        "set": ("TCN Base Model", "RL Ticket Model") + _VOTES,
        "pick3": ("TCN Base Model", "SubsetEnsemble Model", "RL Ticket Model"),
        "joker": ("TCN Base Model", "SubsetEnsemble Model"),
        "market": ("TCN Base Model", "SubsetEnsemble Model")}},
    # The build of 28 Dec 2026 (the third audit's fixes), told by the vote rows' new date (VoteRows.METHODS_SINCE) or by the
    # mark of the UnifiedLstmTcn row, whichever a day file holds: Joker+ has no vote rows, the month games no such network.
    #   every game  the two unified rows and the Autoencoder read a draw in the new way; TCN, Transformer and GNN choose their
    #               epoch on validation windows that reach back into the training draws. The tuned vote takes them in
    #   set         the ticket of the three per-position boosting rows (the summed inclusion probability), Hybrid (its ties
    #               read Laplace's exact scores), the RL ticket (trained from zeros), both votes; the trained rows, whose
    #               Laplace column is exact now. Not the MultiLabel rows, nor Laplace's own 20 or 6 numbers, nor the
    #               Markov family (no pair term there)
    #   pick3       the RL ticket; the kernel, circuit and SVM rows (their width). Not Markov (pair weight 0), so neither the
    #               plain vote nor the two meta-learners
    #   joker       Markov (order 1, the ordered pairs) and every trained row (that column)
    #   market      the kernel, circuit and SVM rows (their width); where Markov is served with a pair weight - crypto and
    #               cryptoweek - Markov, and what reads it: the plain vote, the position row (its ticket is that vote) and
    #               the two meta-learners. The position row's new sizes on the other markets are no hits: no break there
    #   cryptomonth the two LSTM rows train on every draw (under 20 held-back draws nothing is held back)
    # The widths come with the retrain, not with the code: run it before the first run on the new code, or that game's kernel
    # rows break later than this line says (set_series_break).
    {"id": "build of 28 Dec 2026", "stamp": "2026-12-28", "mark": ("UnifiedLstmTcn Model", "2026-12-28"), "rows": {
        "set": _READ_ANEW + _WINDOWS + _WIDTH + _VOTES + ("XGBoost Model", "LightGBM Model", "CatBoost Model", "HybridStatisticalModel",
                                                         "MetaLearner Model", "MetaLearnerV2 Model", "RL Ticket Model"),
        "pick3": _READ_ANEW + _WINDOWS + _WIDTH + ("SubsetEnsemble Model", "RL Ticket Model"),
        "joker": _READ_ANEW + _WINDOWS + _WIDTH + ("SubsetEnsemble Model", "Markov Model", "MetaLearner Model", "MetaLearnerV2 Model"),
        "market": _READ_ANEW + _WINDOWS + _WIDTH + ("SubsetEnsemble Model",),
        "crypto": _PAIRED, "cryptoweek": _PAIRED, "cryptomonth": ("LSTM Base Model", "LSTM Smoothed Model")}},
)
# The boosting rows change only with their served parameters (served_digests): {row: its key prefix in
# bestParams_<game>.json}, and what production served on 23 Dec 2026 - the first report compares with these, so a reset
# made before it is seen too. A game or row not listed starts from what is served at its first report.
SERVED_ROWS = {"XGBoost Model": "xgBoost", "XGBoostMultiLabel Model": "xgBoostMl", "LightGBM Model": "lightGbm",
               "LightGBMMultiLabel Model": "lightGbmMl", "CatBoost Model": "catBoost", "CatBoostMultiLabel Model": "catBoostMl"}
SERVED_AT_START = {
    "lotto": {"XGBoost Model": "1ce37a78", "XGBoostMultiLabel Model": "3f2ef296", "LightGBM Model": "8d9d81cd",
              "LightGBMMultiLabel Model": "c170fafa", "CatBoost Model": "156cc19f", "CatBoostMultiLabel Model": "15403c46"},
    "euromillions": {"XGBoost Model": "e3d10f71", "XGBoostMultiLabel Model": "c646c267", "LightGBM Model": "41ead14c",
                     "LightGBMMultiLabel Model": "9e8bf213", "CatBoost Model": "f17a2969", "CatBoostMultiLabel Model": "0090299b"},
    "eurodreams": {"XGBoost Model": "52b56f94", "XGBoostMultiLabel Model": "e4d2b3b9", "LightGBM Model": "6b3aa5de",
                   "LightGBMMultiLabel Model": "c7aa0e44", "CatBoost Model": "b77b5eea", "CatBoostMultiLabel Model": "a83f55db"},
    "vikinglotto": {"XGBoost Model": "545a27f3", "XGBoostMultiLabel Model": "5b5ff809", "LightGBM Model": "3036625c",
                    "LightGBMMultiLabel Model": "08e87f20", "CatBoost Model": "cd7c17e5", "CatBoostMultiLabel Model": "8e7d1ce4"},
    "keno": {"XGBoost Model": "72267c11", "XGBoostMultiLabel Model": "6929b003", "LightGBM Model": "f6969943",
             "LightGBMMultiLabel Model": "38ef6b7f", "CatBoost Model": "8938d337", "CatBoostMultiLabel Model": "03871808"},
    "pick3": {"XGBoost Model": "3aff9edb", "LightGBM Model": "d67d45eb", "CatBoost Model": "bdc92695"},
    "jokerplus": {"XGBoost Model": "08e87f20", "LightGBM Model": "b7d7d3ce", "CatBoost Model": "1b925bd7"},
}
RULE = ("per row on its live draws: lottery against the exact fair-draw null (hypergeometric, pick3 digits in place, "
        f"Joker+ runs), markets against its own tickets shuffled within blocks of {BLOCK} live days or weeks "
        f"({PERMUTATIONS} permutations); Holm at {ALPHA} over the rows with at least minDrawsForRanking live draws; "
        f"followed from the first Sunday its record read p < {ALPHA}, judged on new live draws - as many as give "
        f"{VERDICT_POWER:.0%} power at +{VERDICT_EDGE:.0%} hits, {MIN_VERDICT} to a year's draws ({MAX_VERDICT} at most) - confirmed at p < {VERDICT_ALPHA}; "
        f"after 'not confirmed' flagged again on the draws after that verdict only, judged at {VERDICT_LEVELS[1]} and "
        f"{VERDICT_LEVELS[2]}")

# game: (kind, lowest number, highest number, numbers drawn) - the self-check holds these to HyperoptStatistics.GAME_CONFIG
GAMES = {
    "lotto": ("set", 1, 45, 6),
    "euromillions": ("set", 1, 50, 5),
    "eurodreams": ("set", 1, 40, 6),
    "vikinglotto": ("set", 1, 48, 6),
    "keno": ("set", 1, 70, 20),
    "pick3": ("pick3", 0, 9, 3),
    "jokerplus": ("joker", 0, 9, 6),
    "crypto": ("market", 0, 9, 5),
    "shares": ("market", 0, 9, 5),
    "cryptoweek": ("market", 0, 9, 5),
    "sharesweek": ("market", 0, 9, 5),
    "cryptomonth": ("market", 0, 9, 5),
    "sharesmonth": ("market", 0, 9, 5),
}
# the games no tuner knows (18 Nov 2026: the month games, in the daily runs only): not in HyperoptStatistics.GAME_CONFIG
UNTUNED = ("cryptomonth", "sharesmonth")


def kind_of(game):
    """'set', 'pick3', 'joker' or 'market'; None for a game this test does not know."""
    spec = GAMES.get(game)
    return spec[0] if spec else None


def method_of(game):
    return "permutation" if kind_of(game) == "market" else "exact"


# --- the fair-draw distributions --------------------------------------------------------------------------------------
def hypergeom_pmf(population, drawn, ticket):
    """P(k of a ticket's `ticket` distinct numbers are among `drawn` numbers drawn from `population`), k = 0..min."""
    total = math.comb(population, ticket)
    top = min(ticket, drawn)
    return np.array([math.comb(drawn, k) * math.comb(population - drawn, ticket - k) / total for k in range(top + 1)])


_PICK3 = {}
_JOKER = {}


def joker_hits(ticket, result):
    """Joker+'s hits as Helpers.jokerplus_runs scores them: the leading run plus the trailing run, all positions when
    every one matches (the runs never count a position twice)."""
    n = min(len(ticket), len(result))
    left = 0
    while left < n and int(ticket[left]) == int(result[left]):
        left += 1
    if left == n:
        return n
    right = 0
    while right < n - left and int(ticket[n - 1 - right]) == int(result[n - 1 - right]):
        right += 1
    return left + right


def draw_pmf(game, ticket, drawn):
    """The distribution of a fair draw's hits against this ticket, counted as numbers in common (index = hits) -
    Joker+ by its runs. drawn: how many main numbers that draw had (its result's length). pick3 here is the count of
    distinct digits SHARED, whichever their place: the scale of src/BacktestBook's "matched" and of the report's
    separate digits-shared column. The row test reads pick3 on digits in place: row_pmf."""
    kind = kind_of(game)
    if kind == "set":
        _, lo, hi, _ = GAMES[game]
        inside = len({int(v) for v in ticket if lo <= int(v) <= hi})
        return hypergeom_pmf(hi - lo + 1, drawn, inside)
    if kind == "pick3":
        # |set(ticket) & set(result)| with the result's digits drawn independently 0-9: only the ticket's count of
        # distinct digits matters
        distinct = len({int(v) for v in ticket})
        key = (distinct, drawn)
        if key not in _PICK3:
            counts = np.zeros(min(distinct, drawn) + 1)
            mine = set(range(distinct))
            for outcome in range(10 ** drawn):
                digits = {(outcome // 10 ** i) % 10 for i in range(drawn)}
                counts[len(mine & digits)] += 1
            _PICK3[key] = counts / 10 ** drawn
        return _PICK3[key]
    if kind == "joker":
        # each position matches with probability 1/10, independently; the runs as joker_hits counts them
        positions = min(len(ticket), drawn)
        if positions not in _JOKER:
            pmf = np.zeros(positions + 1)
            for mask in range(2 ** positions):
                match = [(mask >> i) & 1 for i in range(positions)]
                chance = math.prod(0.1 if m else 0.9 for m in match)
                pmf[joker_hits([0] * positions, [0 if m else 1 for m in match])] += chance
            _JOKER[positions] = pmf
        return _JOKER[positions]
    raise ValueError(f"{game}: no fair-draw distribution (a market has none)")


_PLACE = {}


def row_pmf(game, ticket, drawn):
    """The distribution of a fair draw's hits against this ticket on the row test's scale (index = hits): draw_pmf,
    except pick3 - its digits IN PLACE (22 Dec 2026: the scale of the draw pages, the tuners and the lag analysis, and
    since that day of the report's avg_hits; Helpers.is_positional_game). Each position matches a fair digit with
    probability 1/10, independently: Binomial(positions, 1/10), whatever digits the ticket holds."""
    if kind_of(game) != "pick3":
        return draw_pmf(game, ticket, drawn)
    positions = min(len(ticket), drawn)
    if positions not in _PLACE:
        _PLACE[positions] = np.array([math.comb(positions, k) * 0.1 ** k * 0.9 ** (positions - k) for k in range(positions + 1)])
    return _PLACE[positions]


# --- the verdict's power ----------------------------------------------------------------------------------------------
_TILTED = {}


def tilted(pmf, share=VERDICT_EDGE):
    """The alternative the power is stated at: the draw's fair distribution tilted exponentially (weights
    exp(theta x hits)) until its mean is (1 + share) times the fair mean."""
    pmf = np.asarray(pmf, dtype=float)
    key = (pmf.tobytes(), share)
    if key not in _TILTED:
        x = np.arange(len(pmf))
        mean = float((x * pmf).sum())
        target = mean * (1 + share)
        if mean <= 0 or target >= x[pmf > 0].max():
            _TILTED[key] = pmf
        else:
            def tilt(theta):
                w = pmf * np.exp(theta * (x - x.max()))
                return w / w.sum()
            lo, hi = 0.0, 1.0
            while float((x * tilt(hi)).sum()) < target and hi < 64:
                hi *= 2
            for _ in range(60):
                mid = (lo + hi) / 2
                if float((x * tilt(mid)).sum()) < target:
                    lo = mid
                else:
                    hi = mid
            _TILTED[key] = tilt(hi)
    return _TILTED[key]


def _power(null, alternative, alpha):
    """P(the total reaches the smallest total whose fair tail is under alpha), under the alternative."""
    tails = np.cumsum(null[::-1])[::-1]
    under = np.nonzero(tails < alpha)[0]
    return float(min(1.0, alternative[under[0]:].sum())) if len(under) else 0.0


def power_of(pmfs, alpha=VERDICT_ALPHA, share=VERDICT_EDGE):
    """The chance that the exact test on these draws reads p < alpha when every draw gives (1 + share) times its fair
    hits (tilted). Exact, for any mix of ticket shapes."""
    null, alternative = np.array([1.0]), np.array([1.0])
    for pmf in pmfs:
        null = np.convolve(null, pmf)
        alternative = np.convolve(alternative, tilted(pmf, share))
    return _power(null, alternative, alpha)


_LENGTHS = {}


def max_verdict(game):
    """The longest verdict of a game: a year of its draws, MIN_VERDICT at least, MAX_VERDICT at most."""
    return min(MAX_VERDICT, max(MIN_VERDICT, 52 * DRAWS_A_WEEK.get(game, 1)))


def verdict_length(pmf, alpha=VERDICT_ALPHA, most=MAX_VERDICT):
    """(draws, power): the fewest draws of this ticket shape at which a verdict at alpha has VERDICT_POWER at
    VERDICT_EDGE - at least MIN_VERDICT; `most` (a game's max_verdict) with the power it has there when none
    reaches it."""
    pmf = np.asarray(pmf, dtype=float)
    key = (pmf.tobytes(), alpha, most)
    if key not in _LENGTHS:
        other = tilted(pmf)
        null, alternative = np.array([1.0]), np.array([1.0])
        found = None
        for n in range(1, max(most, MIN_VERDICT) + 1):
            null = np.convolve(null, pmf)
            alternative = np.convolve(alternative, other)
            if n >= MIN_VERDICT:
                found = (n, _power(null, alternative, alpha))
                if found[1] >= VERDICT_POWER:
                    break
        _LENGTHS[key] = found
    return _LENGTHS[key]


def normal_power(edge, sd, alpha=VERDICT_ALPHA):
    """A market verdict's power at +edge hits, from its shuffled mean's sd: a normal approximation (no fair draw)."""
    if edge is None or not sd or sd <= 0:
        return None
    from statistics import NormalDist
    return float(NormalDist().cdf(edge / sd - NormalDist().inv_cdf(1 - alpha)))


class Tail:
    """A running convolution: add a record's draws in date order, read P(total >= its hits) at any point."""

    def __init__(self):
        self.acc = np.array([1.0])
        self.n = 0
        self.total = 0
        self.mean = 0.0
        self.var = 0.0

    def add(self, pmf, hits):
        self.acc = np.convolve(self.acc, pmf)
        self.n += 1
        self.total += int(hits)
        x = np.arange(len(pmf))
        m = float((x * pmf).sum())
        self.mean += m
        self.var += float(((x - m) ** 2 * pmf).sum())

    def p(self):
        return float(min(1.0, max(0.0, self.acc[self.total:].sum()))) if self.total < len(self.acc) else 0.0

    def level(self, alpha=ALPHA):
        """P(p < alpha) under the null: the largest tail under alpha - a discrete test's real level."""
        tails = np.cumsum(self.acc[::-1])[::-1]
        under = tails[tails < alpha]
        return float(under.max()) if len(under) else 0.0


def exact_test(game, recs):
    tail = Tail()
    for r in recs:
        tail.add(row_pmf(game, r["ticket"], len(r["result"])), r["hits"])
    return {"p": tail.p(), "null": tail.mean / tail.n, "nullSd": math.sqrt(tail.var) / tail.n, "level": tail.level()}


def _seed(game, name, recs):
    return zlib.crc32(f"{game}|{name}|{len(recs)}|{recs[-1]['date'].isoformat()}".encode())


def hits_matrix(recs):
    """M[j, i]: ticket j's slot hits against outcome i (a market's rule: the same bin in the same slot)."""
    width = max(max(len(r["ticket"]) for r in recs), max(len(r["result"]) for r in recs))
    # a missing slot never matches: tickets padded with -1, outcomes with -2
    tickets = np.full((len(recs), width), -1)
    results = np.full((len(recs), width), -2)
    for i, r in enumerate(recs):
        tickets[i, :len(r["ticket"])] = [int(v) for v in r["ticket"]]
        results[i, :len(r["result"])] = [int(v) for v in r["result"]]
    return (tickets[:, None, :] == results[None, :, :]).sum(-1)


def permutation_test(game, name, recs, permutations=PERMUTATIONS, block=BLOCK):
    """The row's own tickets shuffled among its live days within consecutive blocks of `block` (the record in date
    order, the last block shorter), the outcomes fixed; p = (1 + #{S >= observed}) / (B + 1)."""
    n = len(recs)
    M = hits_matrix(recs)
    observed = float(np.trace(M)) / n
    rng = np.random.default_rng(_seed(game, name, recs))
    shuffled = np.zeros(permutations)
    null = 0.0
    for start in range(0, n, block):
        idx = np.arange(start, min(start + block, n))
        sub = M[np.ix_(idx, idx)]
        null += float(sub.sum()) / len(idx)
        if len(idx) == 1:
            shuffled += sub[0, 0]
            continue
        order = np.argsort(rng.random((permutations, len(idx))), axis=1)   # order[k, i]: the ticket that lands on day i
        shuffled += sub[order, np.arange(len(idx))[None, :]].sum(axis=1)
    shuffled /= n
    p = (1 + int((shuffled >= observed - 1e-9).sum())) / (permutations + 1)
    return {"p": p, "null": null / n, "nullSd": float(shuffled.std()), "level": ALPHA}


def _sign_flip(values, rng, permutations):
    """One-sided sign-flip p of a mean of paired differences: (1 + #{flipped mean >= observed}) / (B + 1)."""
    values = np.asarray(values, dtype=float)
    observed = float(values.sum())
    count = 0
    for start in range(0, permutations, 2000):                       # in slices: 20000 x a long record is a lot of memory
        size = min(2000, permutations - start)
        signs = rng.integers(0, 2, size=(size, len(values))) * 2 - 1
        count += int(((signs * values).sum(axis=1) >= observed - 1e-9).sum())
    return (1 + count) / (permutations + 1)


def forward_test(game, name, recs, permutations=PERMUTATIONS, forward=FORWARD):
    """
    A market row against outcomes it cannot have seen (22 Dec 2026; recorded beside the block p, which stays the
    flag's and the verdict's test until both have run side by side). The record in date order:
      diff, p, days   per day the ticket's hits on its own day minus its mean hits on the next `forward` live days'
                      outcomes (fewer at the record's end; the last day has none and is left out), the mean of those
                      differences over `days` days and its one-sided sign-flip p
      seen, unseen    the ticket's mean hits on the `forward` live days before its own day and on those after it
      gap             seen - unseen: how far the row leans on outcomes it was made from (the block null pairs a ticket
                      with both kinds, so a large gap pushes the block p towards 1)
      persistence     {diff, p, days}: the row's hits minus those of yesterday's outcome played today, paired by day
    None for a record under two days.
    """
    n = len(recs)
    if n < 2:
        return None
    M = hits_matrix(recs).astype(float)
    own = np.diag(M)
    later = np.array([M[t, t + 1:t + 1 + forward].mean() for t in range(n - 1)])
    earlier = np.array([M[t, max(0, t - forward):t].mean() for t in range(1, n)])
    differences = own[:-1] - later
    rng = np.random.default_rng(_seed(game, name, recs) ^ 0x5EED)
    # the persistence ticket of day t is the outcome of the live day before it
    persistent = np.array([sum(1 for a, b in zip(recs[t - 1]["result"], recs[t]["result"]) if int(a) == int(b)) for t in range(1, n)], dtype=float)
    against = own[1:] - persistent
    return {"diff": float(differences.mean()), "p": _sign_flip(differences, rng, permutations), "days": n - 1,
            "seen": float(earlier.mean()), "unseen": float(later.mean()), "gap": float(earlier.mean() - later.mean()),
            "persistence": {"diff": float(against.mean()), "p": _sign_flip(against, rng, permutations), "days": n - 1}}


def test(game, name, recs):
    return permutation_test(game, name, recs) if kind_of(game) == "market" else exact_test(game, recs)


def holm(ps):
    """Holm's step-down adjusted p values, in the order given."""
    m = len(ps)
    out = [None] * m
    running = 0.0
    for rank, i in enumerate(sorted(range(m), key=lambda k: ps[k])):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        out[i] = running
    return out


# --- Sundays ----------------------------------------------------------------------------------------------------------
def _as_date(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return datetime.strptime(str(value)[:10], "%Y-%m-%d").date()


def sunday_on_or_before(day):
    day = _as_date(day)
    return day - timedelta(days=(day.weekday() + 1) % 7)


def sunday_on_or_after(day):
    day = _as_date(day)
    return day + timedelta(days=(6 - day.weekday()) % 7)


def sundays(first, last):
    """The Sundays from `first` (a Sunday) through `last`."""
    day = first
    while day <= last:
        yield day
        day += timedelta(days=7)


def _sig(x):
    return None if x is None else float(f"{x:.4g}")


def _r4(x):
    return None if x is None else round(float(x), 4)


def flag_of(game, name, recs, min_draws, tested):
    """The first Sunday of `tested` (in order) whose record - the live draws dated before it, at least min_draws of
    them - read p < ALPHA, with that record's figures; None when none did."""
    if not tested or len(recs) < min_draws:
        return None
    if kind_of(game) != "market":
        tail, i = Tail(), 0
        for sunday in tested:
            while i < len(recs) and recs[i]["date"] < sunday:
                tail.add(row_pmf(game, recs[i]["ticket"], len(recs[i]["result"])), recs[i]["hits"])
                i += 1
            if tail.n >= min_draws and tail.p() < ALPHA:
                return sunday, recs[:i], {"p": tail.p(), "null": tail.mean / tail.n}
        return None
    for sunday in tested:
        prefix = [r for r in recs if r["date"] < sunday]
        if len(prefix) >= min_draws:
            result = permutation_test(game, name, prefix)
            if result["p"] < ALPHA:
                return sunday, prefix, result
    return None


# --- one game ---------------------------------------------------------------------------------------------------------
def records_of(days):
    """{name: [{date, ticket, result, hits}]} in date order, from the report's day table: each scored day's
    {"date", "result" (the drawn mains), "live": {name: {"ticket" (as scored, in order), "hits"}}}."""
    out = {}
    for day in sorted(days, key=lambda d: _as_date(d["date"])):
        when = _as_date(day["date"])
        for name, row in (day.get("live") or {}).items():
            out.setdefault(name, []).append({"date": when, "ticket": list(row["ticket"]), "result": list(day["result"]),
                                             "hits": int(row["hits"])})
    return out


def _new_entry(freeze):
    return {"checkedThrough": None, "freeze": freeze, "testFrom": None, "rows": {}}


DECIDED = ("confirmed", "not confirmed")


def _changed_by(change, game):
    """The rows a METHOD_CHANGES line names for this game: those of its kind and those under its own name."""
    rows = change["rows"]
    return set(rows.get(kind_of(game)) or ()) | set(rows.get(game) or ())


def series_break(game, name, entry=None):
    """The first draw date of a row's current method; None when it has none. The latest of the lines that name it: its
    own or the game's "*" in SERIES_BREAKS, the same two in the kept entry's "seriesBreaks" (note_breaks,
    set_series_break), and the day a METHOD_CHANGES line that names it reached this game (the entry's "methods")."""
    found = []
    for breaks in (SERIES_BREAKS.get(game) or {}, (entry or {}).get("seriesBreaks") or {}):
        for key in (name, "*"):
            if breaks.get(key):
                found.append(_as_date(breaks[key]))
    reached = (entry or {}).get("methods") or {}
    found += [_as_date(reached[change["id"]]) for change in METHOD_CHANGES if reached.get(change["id"]) and name in _changed_by(change, game)]
    return max(found) if found else None


def _plan(game, flagged, level):
    """(verdictLength, power, edge) of a verdict at `level` for a row flagged on the draws `flagged`: from the power
    wanted, on the ticket shape of the newest of them. A market row, or one without a draw to read: MIN_VERDICT."""
    if kind_of(game) == "market" or not flagged:
        return MIN_VERDICT, None, None
    pmf = row_pmf(game, flagged[-1]["ticket"], len(flagged[-1]["result"]))
    length, power = verdict_length(pmf, level, max_verdict(game))
    return length, _r4(power), _r4(VERDICT_EDGE * float((np.arange(len(pmf)) * pmf).sum()))


def _past(kept, reopened=False):
    """A verdict as "past" keeps it: its attempt, state, Sunday, last draw, length and figures."""
    out = {"attempt": int(kept.get("attempt") or 1), "state": kept.get("state"), "since": kept.get("since"),
           "verdictAt": kept.get("verdictAt"), "verdictLength": kept.get("verdictLength"), "p": kept.get("p"),
           "mean": kept.get("mean"), "null": kept.get("null")}
    if reopened:
        out["reopened"] = True
    return out


def game_chance(game, days, models, min_draws, today, stored=None, freeze=None, persist=True):
    """
    One game's row tests. days: the report's scored days (records_of); models: the report's rows [{"name", "draws"}]
    (draws = every stored draw); stored: this game's entry of rowChance.json, or None (then its Sundays are replayed
    once); freeze: the since.json date or None; persist: False when the record must not be learnt from (a lottery game
    judged without git) - no Sunday is tested and no verdict kept, the entry comes back as it was.
    -> ({name: chance block}, the game's summary, the entry to keep).
    """
    today = _as_date(today)
    freeze = _as_date(freeze).isoformat() if freeze else None
    recs = records_of(days)
    method = method_of(game)
    market = method == "permutation"

    # the cumulative test of every row with a live draw
    per = {}
    for m in models:
        name = m["name"]
        mine = recs.get(name, [])
        block = {"draws": len(mine), "notLive": max(0, int(m.get("draws") or 0) - len(mine))}
        if mine:
            result = test(game, name, mine)
            block.update(mean=_r4(sum(r["hits"] for r in mine) / len(mine)), null=_r4(result["null"]), nullSd=_r4(result["nullSd"]),
                         p=_sig(result["p"]), inFamily=len(mine) >= min_draws, pHolm=None, last=mine[-1]["date"].isoformat(),
                         _level=result["level"], _p=result["p"])
            forward = forward_test(game, name, mine) if market else None
            if forward:
                # beside the block p, never in its place (22 Dec 2026): the forward difference, how far the row leans
                # on outcomes it has seen, and the row against yesterday's outcome played today
                block["forward"] = {"diff": _r4(forward["diff"]), "p": _sig(forward["p"]), "days": forward["days"],
                                    "seen": _r4(forward["seen"]), "unseen": _r4(forward["unseen"]), "gap": _r4(forward["gap"]),
                                    "persistence": {"diff": _r4(forward["persistence"]["diff"]), "p": _sig(forward["persistence"]["p"]),
                                                    "days": forward["persistence"]["days"]}}
                block["_forward"] = forward["p"]
        else:
            block.update(inFamily=False)
        per[name] = block
    family = [n for n, b in per.items() if b.get("inFamily")]
    for name, adjusted in zip(family, holm([per[n]["_p"] for n in family])):
        per[name]["pHolm"], per[name]["_pHolm"] = _sig(adjusted), adjusted

    # the followed rows: read back, flagged on the Sundays not tested yet, judged when their new draws are in
    entry = copy.deepcopy(stored) if stored else _new_entry(freeze)
    entry.setdefault("rows", {})
    newest = sunday_on_or_before(today)
    # a row whose method changed (SERIES_BREAKS, or the entry's own "seriesBreaks"): said on its line
    for name, block in per.items():
        if series_break(game, name, entry) is not None:
            block["seriesBreak"] = series_break(game, name, entry).isoformat()
    # a hit scale that changed (SERIES): what was kept was flagged and judged on the old one - emptied, and the game's
    # Sundays replayed once on the new one (a read-only run shows none of it and keeps nothing)
    series = SERIES.get(game)
    if stored and series and str(entry.get("series") or "") < series:
        entry["rows"], entry["checkedThrough"] = {}, None
    if series:
        entry["series"] = series
    # an entry kept before RULES 2: no Sunday was ever tested for a row judged "not confirmed" - replayed once below
    replay = bool(stored) and int(entry.get("rules") or 1) < RULES
    entry["rules"] = RULES

    # rows kept before 22 Dec 2026 (no "attempt"): a verdict on fewer than MIN_DRAWS draws is reopened, a verdict still
    # to take gets the length the power asks for. Once, when the row has a live record to plan with.
    for name, kept in entry["rows"].items():
        mine = recs.get(name, [])
        if "attempt" in kept or not mine:
            continue
        kept["attempt"], kept["alpha"] = 1, VERDICT_ALPHA
        decided = kept.get("state") in DECIDED
        if decided and int(kept.get("verdictLength") or 0) < MIN_DRAWS:
            kept["past"] = [_past(kept, reopened=True)]
            kept.update(state="running", verdictAt=None, decidedOn=None, p=None, mean=None, null=None, reopened=True)
            decided = False
        if not decided:
            flagged = [r for r in mine if r["date"] < _as_date(kept["since"])] or mine
            length, power, edge = _plan(game, flagged, VERDICT_ALPHA)
            if length >= int(kept.get("verdictLength") or 0):
                kept.update(verdictLength=length, power=power, edge=edge)

    reset, checked, floor = None, None, None
    if persist:
        # a later freeze - or an entry kept under the freeze by the first replay of 28 Oct 2026, before the
        # decision of 30 Oct that the replay applies it (no testFrom yet): reset once, as the reset rule would have
        legacy = bool(stored and freeze and not entry.get("testFrom"))
        if stored and freeze and (legacy or entry.get("freeze") is None or freeze > entry["freeze"]):
            # a later freeze: the rows flagged under the design before it start again from it, and from now on no flag
            # takes a Sunday before it (testFrom; a freeze declared for a date still to come holds every flag till then)
            reset = sunday_on_or_after(freeze)
            entry["rows"] = {n: e for n, e in entry["rows"].items() if e.get("since") and e["since"] >= freeze}
            entry["testFrom"] = reset.isoformat()
        if not stored and freeze:
            # the first replay keeps the freeze as the reset rule would have (30 Oct 2026): no row is flagged on a
            # Sunday before it, so a design the freeze set aside decides no permanent verdict
            entry["testFrom"] = sunday_on_or_after(freeze).isoformat()
        if freeze and (entry.get("freeze") is None or freeze > entry["freeze"]):
            entry["freeze"] = freeze
        checked = _as_date(entry["checkedThrough"]) if entry.get("checkedThrough") else None
        floor = _as_date(entry["testFrom"]) if entry.get("testFrom") else None

    def judge(name, kept, mine, broke):
        """Takes the row's verdict when its new draws are in (True); before that, moves a follow-up that a series
        break cut short onto the draws from the break on."""
        if kept.get("state") in DECIDED:
            return False
        start = _as_date(kept.get("freshFrom") or kept["since"])
        need = int(kept["verdictLength"])
        fresh = [r for r in mine if r["date"] >= start]
        if broke is not None and broke > start and today >= broke and sum(1 for r in fresh if r["date"] < broke) < need:
            # the method changed before the verdict's draws were in: the draws so far are another row's
            kept["freshFrom"] = kept["seriesBreak"] = broke.isoformat()
            fresh = [r for r in fresh if r["date"] >= broke]
        if len(fresh) < need:
            return False
        judged = fresh[:need]
        result = test(game, name, judged)
        level = float(kept.get("alpha") or VERDICT_ALPHA)
        verdict = {"state": "confirmed" if result["p"] < level else "not confirmed",
                   "verdictAt": judged[-1]["date"].isoformat(), "decidedOn": today.isoformat(), "p": _sig(result["p"]),
                   "mean": _r4(sum(r["hits"] for r in judged) / need), "null": _r4(result["null"]),
                   "edge": _r4(VERDICT_EDGE * result["null"])}
        if market:
            # the verdict is the block p; the forward p is kept beside it until both have run side by side
            ahead = forward_test(game, name, judged)
            verdict.update(power=_r4(normal_power(VERDICT_EDGE * result["null"], result["nullSd"], level)),
                           forwardP=_sig(ahead["p"]), forwardDiff=_r4(ahead["diff"]))
        else:
            verdict["power"] = _r4(power_of([row_pmf(game, r["ticket"], len(r["result"])) for r in judged], level))
        kept.update(verdict)
        return True

    taken = set()        # the rows judged in this run: the Sundays after such a verdict are still to test
    for m in models:
        name = m["name"]
        mine = recs.get(name, [])
        broke = series_break(game, name, entry)
        for _ in range(2 * len(VERDICT_LEVELS)):
            kept = entry["rows"].get(name)
            again = kept is not None and kept.get("state") == "not confirmed" and int(kept.get("attempt") or 1) < len(VERDICT_LEVELS)
            if kept is None or again:
                if not persist:
                    break
                # a first flag reads every live draw; one after "not confirmed" only the draws after that verdict's
                # last; both only the draws of the row's current method
                after = _as_date(kept["verdictAt"]) if again else None
                eligible = [r for r in mine if (after is None or r["date"] > after) and (broke is None or r["date"] >= broke)]
                if len(eligible) < min_draws:
                    break
                first = sunday_on_or_after(eligible[0]["date"] + timedelta(days=1))   # the first Sunday after its first draw
                start = max(first, checked + timedelta(days=7)) if checked and not (again and (replay or name in taken)) else first
                if reset is not None and stored and not again and (name in (stored.get("rows") or {})):
                    start = max(first, reset)
                if floor is not None:
                    start = max(start, floor)
                flag = flag_of(game, name, eligible, min_draws, list(sundays(start, newest)))
                if not flag:
                    break
                sunday, prefix, figures = flag
                flagged = len(prefix)
                attempt = int(kept.get("attempt") or 1) + 1 if again else 1
                length, power, edge = _plan(game, prefix, VERDICT_LEVELS[attempt - 1])
                row = {
                    "since": sunday.isoformat(), "flagDraws": flagged, "flagP": _sig(figures["p"]),
                    "flagMean": _r4(sum(r["hits"] for r in prefix) / flagged), "flagNull": _r4(figures["null"]),
                    "verdictLength": length, "attempt": attempt, "alpha": VERDICT_LEVELS[attempt - 1], "power": power, "edge": edge,
                    "state": "running", "verdictAt": None, "decidedOn": None, "p": None, "mean": None, "null": None,
                }
                if again:
                    row["past"] = list(kept.get("past") or []) + [_past(kept)]
                if market:
                    row["flagForwardP"] = _sig(forward_test(game, name, prefix)["p"])
                entry["rows"][name] = kept = row
            if not judge(name, kept, mine, broke):
                break
            taken.add(name)
    if persist and newest >= (checked or newest):
        entry["checkedThrough"] = newest.isoformat()

    for name, kept in entry["rows"].items():
        if name not in per:
            continue
        mine = recs.get(name, [])
        since = _as_date(kept["since"])
        start = _as_date(kept.get("freshFrom") or kept["since"])
        fresh = [r for r in mine if r["date"] >= start]
        need = int(kept["verdictLength"])
        level = float(kept.get("alpha") or VERDICT_ALPHA)
        out = {k: kept.get(k) for k in ("since", "flagDraws", "flagP", "flagMean", "flagNull", "verdictLength")}
        out["draws"] = len(fresh)
        out["last"] = fresh[-1]["date"].isoformat() if fresh else None
        out.update(attempt=int(kept.get("attempt") or 1), attempts=len(VERDICT_LEVELS), alpha=level, power=kept.get("power"), edge=kept.get("edge"))
        for key in ("past", "reopened", "freshFrom", "seriesBreak", "flagForwardP", "forwardP", "forwardDiff"):
            if kept.get(key) is not None:
                out[key] = kept[key]
        if kept.get("freshFrom"):
            out["setAside"] = sum(1 for r in mine if since <= r["date"] < start)
        if kept["state"] in DECIDED:
            # decided: read back, never recomputed
            out.update({k: kept.get(k) for k in ("state", "verdictAt", "decidedOn", "p", "mean", "null")})
            judged = fresh[:need]
            if out["power"] is None and not market and len(judged) == need and judged[-1]["date"].isoformat() == kept.get("verdictAt"):
                # a verdict kept before 22 Dec 2026 has no power with it: read from the draws it was taken on (shown, not kept)
                pmfs = [row_pmf(game, r["ticket"], len(r["result"])) for r in judged]
                out["power"] = _r4(power_of(pmfs, level))
                out["edge"] = _r4(VERDICT_EDGE * sum(float((np.arange(len(q)) * q).sum()) for q in pmfs) / need)
        else:
            # the figures so far, no p: read week after week, a running p would be a verdict taken when it dips
            stale = (today - (fresh[-1]["date"] if fresh else start)).days >= STOPPED_DAYS
            out.update(state="stopped" if stale else "running", verdictAt=None, decidedOn=None, p=None)
            if fresh:
                so_far = test(game, name, fresh) if not market else None
                out["mean"] = _r4(sum(r["hits"] for r in fresh) / len(fresh))
                out["null"] = _r4(so_far["null"] if so_far else _market_null(fresh))
            else:
                out["mean"] = out["null"] = None
        per[name]["fresh"] = out

    states = [b["fresh"]["state"] for b in per.values() if b.get("fresh")]
    summary = {
        "method": method, "alpha": ALPHA, "verdictAlpha": VERDICT_ALPHA, "minDraws": min_draws,
        "permutations": PERMUTATIONS if market else None, "block": BLOCK if market else None,
        "family": len(family), "liveMax": max((b["draws"] for b in per.values()), default=0),
        "under": sum(1 for n in family if per[n]["_p"] < ALPHA),
        "expected": round(sum(per[n]["_level"] for n in family), 2),
        "holds": sum(1 for n in family if per[n]["_pHolm"] < ALPHA),
        "followed": states.count("running") + states.count("stopped"), "running": states.count("running"),
        "stopped": states.count("stopped"), "confirmed": states.count("confirmed"), "notConfirmed": states.count("not confirmed"),
        "checkedThrough": entry.get("checkedThrough") if persist else (stored or {}).get("checkedThrough"),
        "stored": "written" if persist else "read only",
        # the re-testable verdict (22 Dec 2026): each attempt's level, and what a verdict's length and power are stated at
        "verdictLevels": list(VERDICT_LEVELS), "edge": VERDICT_EDGE, "powerWanted": VERDICT_POWER,
        "minVerdict": MIN_VERDICT, "maxVerdict": MAX_VERDICT,
        # the date the game's hit scale changed (pick3: digits in place), None for the others
        "series": series,
    }
    if market:
        # the forward difference beside the block p: how many family rows it puts under ALPHA (recorded, not used)
        summary.update(forward=FORWARD, forwardUnder=sum(1 for n in family if per[n].get("_forward") is not None and per[n]["_forward"] < ALPHA))
    for block in per.values():
        for key in ("_p", "_pHolm", "_level", "_forward"):
            block.pop(key, None)
    return per, summary, (entry if persist else stored)


def _market_null(recs):
    """A market record's shuffled level without the shuffles: within each block, the mean over every ticket-day pair."""
    M = hits_matrix(recs)
    n = len(recs)
    total = 0.0
    for start in range(0, n, BLOCK):
        idx = np.arange(start, min(start + BLOCK, n))
        total += float(M[np.ix_(idx, idx)].sum()) / len(idx)
    return total / n


def unchecked(game, reason):
    """The summary of a lottery game whose liveness could not be judged: no test at all (stored entries untouched)."""
    return {"method": method_of(game), "alpha": ALPHA, "verdictAlpha": VERDICT_ALPHA, "error": reason, "family": 0}


# --- method changes, read from the day files --------------------------------------------------------------------------
def _day_files(database_dir, game):
    """[(date, path)] of a game's day files, oldest first. A file holds that draw's result and the ticket for the next."""
    folder = os.path.join(database_dir, game)
    out = []
    for name in (os.listdir(folder) if os.path.isdir(folder) else []):
        try:
            year, month, day = (int(x) for x in name[:-5].split("-")) if name.endswith(".json") else (0, 0, 0)
            out.append((date(year, month, day), os.path.join(folder, name)))
        except ValueError:
            continue
    return sorted(out)


def _closes(game, day):
    """When the draw of `day` closes, as a UTC datetime: the sales close of a lottery draw, the end of a market's day."""
    if kind_of(game) == "market":
        return datetime(day.year, day.month, day.day, tzinfo=timezone.utc) + timedelta(days=1)
    try:
        from src import Liveness
    except ImportError:  # imported from within src/
        import Liveness
    return Liveness.close_instant(game, day)[0]


def _next_draw(game, day):
    """The draw after `day` by the schedule (src/drawClose.json); a market has none to read: None."""
    if kind_of(game) == "market":
        return None
    try:
        from src import Liveness
    except ImportError:  # imported from within src/
        import Liveness
    return next((day + timedelta(days=i) for i in range(1, 8) if Liveness.close_instant(game, day + timedelta(days=i))[1]), None)


def first_new_draw(game, files, is_new):
    """
    The first draw date whose ticket the changed method made: the day after the first day file whose ticket
    is_new(file, made) holds for and was made before the draw it plays closed. None while there is none. Read from the
    newest file back to the newest live ticket of the old method. A file without madeAt, one that cannot be read and
    one written after its draw (a rebuilt day: its live ticket is the one that stood at the close) say nothing.
    """
    found = None
    for i in range(len(files) - 1, -1, -1):
        day, path = files[i]
        try:
            with open(path) as handle:
                content = json.load(handle)
            made = datetime.fromisoformat(str(content["madeAt"]))
        except (OSError, ValueError, KeyError, TypeError):
            continue
        made = made if made.tzinfo else made.replace(tzinfo=timezone.utc)
        plays = files[i + 1][0] if i + 1 < len(files) else _next_draw(game, day)
        if plays is not None and made >= _closes(game, plays):
            continue
        if not is_new(content, made):
            break
        found = day + timedelta(days=1)
    return found


def _made_by(change):
    """is_new of first_new_draw for a METHOD_CHANGES line."""
    if change.get("from"):
        start = datetime.fromisoformat(change["from"])
        return lambda content, made: made >= start
    if change.get("mark") and change.get("stamp"):
        # a build of many rows (28 Dec 2026): the vote rows' date or the row's own mark. Here a trainingRecord alone says
        # nothing - every deep-learning row has one since the build of 23 Dec
        by_row = _made_by({"mark": change["mark"]})
        return lambda content, made: by_row(content, made) or any(
            isinstance(row, dict) and str(row.get("methods") or "") >= change["stamp"] for row in content.get("newPrediction") or [])
    if change.get("mark"):
        name, method = change["mark"]

        def marked(content, made):
            trained = [row.get("trainingRecord") for row in content.get("newPrediction") or [] if isinstance(row, dict) and row.get("name") == name]
            return any(isinstance(t, dict) and str(t.get("method") or "") >= method for t in trained)
        return marked

    def stamped(content, made):
        # the vote rows' key is VoteRows.METHODS_KEY (the self-check holds the two together)
        return any(isinstance(row, dict) and (str(row.get("methods") or "") >= change["stamp"] or isinstance(row.get("trainingRecord"), dict))
                   for row in content.get("newPrediction") or [])
    return stamped


def served_digests(root, game):
    """({boosting row: a digest of the parameters it is served on this game}, when the files they come from were last
    written). Only what the row reads there (BoostingBase.unread_suffixes), with the code's default for a missing key
    and a manual value over the tuned one: a key nothing reads, or its removal, changes no digest. ({}, None) without
    a parameter file."""
    try:
        from src import ParamOverrides
        from src.BoostingBase import BOOSTING_PARAM_SUFFIXES, unread_suffixes
    except ImportError:  # imported from within src/
        import ParamOverrides
        from BoostingBase import BOOSTING_PARAM_SUFFIXES, unread_suffixes
    path = os.path.join(root, f"bestParams_{game}.json")
    if not os.path.exists(path):
        return {}, None
    with open(path) as handle:
        params, _ = ParamOverrides.apply(json.load(handle), ParamOverrides.game_entry(root, game)["overrides"])
    written = [os.path.getmtime(p) for p in (path, os.path.join(root, ParamOverrides.FILE)) if os.path.exists(p)]
    out = {}
    for row, prefix in SERVED_ROWS.items():
        if prefix.endswith("Ml") and kind_of(game) != "set":
            continue                                             # the multi-label rows run on the set games only
        unread = unread_suffixes(prefix, game)
        values = {suffix: params.get(f"{prefix}{suffix}", default) for suffix, _, default in BOOSTING_PARAM_SUFFIXES if suffix not in unread}
        # 1 and 1.0 are one value
        values = {k: float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v for k, v in values.items()}
        out[row] = f"{zlib.crc32(json.dumps(values, sort_keys=True).encode()):08x}"
    return out, datetime.fromtimestamp(max(written), tz=timezone.utc)


def note_breaks(database_dir, store):
    """
    Writes into the store's entries what changed the rows' methods since they were kept (23 Dec 2026), so no deploy day
    has to be typed in: "methods" {change: first draw date} for each METHOD_CHANGES line that has reached the game, and
    for the boosting rows "served" (served_digests) with a "seriesBreaks" date for a row whose served values changed.
    A changed digest is kept only together with its date: until a ticket made after the change is there, the old one
    stays and the next run looks again. A break never moves back. A failure costs one game its reading of the day,
    never the report. The store is only changed in memory; the report writes it.
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(database_dir)))
    for game, entry in store["games"].items():
        if kind_of(game) is None or not isinstance(entry, dict):
            continue
        try:
            files = _day_files(database_dir, game)
            if not files:
                continue
            for change in METHOD_CHANGES:
                if not (entry.get("methods") or {}).get(change["id"]):
                    first = first_new_draw(game, files, _made_by(change))
                    if first is not None:
                        entry.setdefault("methods", {})[change["id"]] = first.isoformat()
            now, written = served_digests(root, game)
            if not now:
                continue
            kept = dict(entry.get("served") or {**now, **SERVED_AT_START.get(game, {})})
            changed = [row for row in now if kept.get(row, now[row]) != now[row]]
            first = first_new_draw(game, files, lambda content, made: made >= written) if changed else None
            for row in now:
                if row not in changed:
                    kept[row] = now[row]
                elif first is not None:
                    kept[row] = now[row]
                    _set_break(entry, row, first)
            entry["served"] = kept
        except Exception as e:
            print(f"row chance {game}: the method changes could not be read ({e.__class__.__name__}: {e})")


def _set_break(entry, name, day):
    """Keeps a row's break in the entry's "seriesBreaks"; False when the one kept is as late (a break never moves back)."""
    when = _as_date(day).isoformat()
    breaks = entry.setdefault("seriesBreaks", {})
    if str(breaks.get(name) or "") >= when:
        return False
    breaks[name] = when
    return True


# --- the file ---------------------------------------------------------------------------------------------------------
def read_store(database_dir):
    """rowChance.json as {"version", "games": {game: entry}}, with the method changes the day files show since it was
    written (note_breaks); an empty store when there is none; None when the file is there but cannot be read (then
    nothing is written over it this run)."""
    path = os.path.join(database_dir, FILE_NAME)
    if not os.path.exists(path):
        return {"version": VERSION, "games": {}}
    try:
        with open(path) as handle:
            store = json.load(handle)
        if store.get("version") != VERSION or not isinstance(store.get("games"), dict):
            return None
    except (OSError, ValueError, AttributeError):
        return None
    note_breaks(database_dir, store)
    return store


def store_text(store):
    """One line per followed row, keys sorted: a day that flags a row or decides one changes one line in git."""
    lines = ["{", f'  "version": {VERSION},', f'  "rule": {json.dumps(RULE)},', '  "games": {']
    games = sorted(store.get("games", {}).items())
    for gi, (game, entry) in enumerate(games):
        rows = sorted((entry.get("rows") or {}).items())
        lines.append(f"    {json.dumps(game)}: {{")
        lines.append(f'      "checkedThrough": {json.dumps(entry.get("checkedThrough"))},')
        lines.append(f'      "freeze": {json.dumps(entry.get("freeze"))},')
        lines.append(f'      "testFrom": {json.dumps(entry.get("testFrom"))},')
        # the follow-up rules and the hit scale the entry is kept under (22 Dec 2026; an older entry has neither)
        for key in ("rules", "series"):
            if entry.get(key) is not None:
                lines.append(f'      "{key}": {json.dumps(entry[key])},')
        # the rows whose method changed, with the first draw date of the new one (set_series_break; only when there are
        # any), the day each code change reached the game and the boosting rows' served parameters (note_breaks)
        for key in ("seriesBreaks", "methods", "served"):
            if entry.get(key):
                lines.append(f'      "{key}": {json.dumps(entry[key], sort_keys=True)},')
        if rows:
            lines.append('      "rows": {')
            for ri, (name, row) in enumerate(rows):
                lines.append(f"        {json.dumps(name)}: {json.dumps(row, sort_keys=True)}{',' if ri < len(rows) - 1 else ''}")
            lines.append("      }")
        else:
            lines.append('      "rows": {}')
        lines.append("    }" + ("," if gi < len(games) - 1 else ""))
    lines += ["  }", "}", ""]
    return "\n".join(lines)


def write_store(database_dir, store):
    """Writes rowChance.json when its text changed (through a temporary file and a rename); True when written."""
    path = os.path.join(database_dir, FILE_NAME)
    text = store_text(store)
    try:
        with open(path) as handle:
            if handle.read() == text:
                return False
    except OSError:
        pass
    tmp = os.path.join(database_dir, f".{FILE_NAME}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w") as handle:
            handle.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return True


def set_series_break(database_dir, game, name, day):
    """
    A method change set by hand (22 Dec 2026; note_breaks finds the changes of the code and of the boosting rows'
    parameters by itself): from `day` - the date of the first draw whose ticket the changed method made - the row `name` of `game` ("*": every row of the game) is another row. Kept in the game's entry of
    rowChance.json under "seriesBreaks" {row: date}; the next report moves a follow-up that has not got its draws
    before that day onto the draws from it, and reads only those for a new flag (series_break, game_chance). A date
    earlier than the one kept changes nothing: a break never moves back. True when the file was written; False when
    nothing changed, the game has no entry yet (its first report makes one) or the file cannot be read.
    """
    store = read_store(database_dir)
    if not store or game not in store["games"] or kind_of(game) is None:
        return False
    if not _set_break(store["games"][game], name, day):
        return False
    return write_store(database_dir, store)


# --- self-check -------------------------------------------------------------------------------------------------------
def _self_check():
    import contextlib
    import io
    import random
    import shutil
    import sys
    import tempfile

    failures = []

    def check(condition, message):
        if not condition:
            failures.append(message)

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # the ranges and draw sizes are HyperoptStatistics.GAME_CONFIG's, read from its source (importing it would load
    # optuna and the models)
    with open(os.path.join(root, "HyperoptStatistics.py")) as handle:
        tree = ast.parse(handle.read())
    config = next(ast.literal_eval(node.value) for node in tree.body
                  if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "GAME_CONFIG" for t in node.targets))
    for game, (_, lo, hi, drawn) in GAMES.items():
        if game in UNTUNED:
            check(game not in config and (lo, hi, drawn) == GAMES[game.replace("month", "")][1:], f"{game}: no tuner knows it, the shape of its base market")
            continue
        c = config.get(game)
        check(c is not None and (c["min"], c["max"], c["draw_size"]) == (lo, hi, drawn),
              f"{game}: range {lo}-{hi}, {drawn} drawn, against GAME_CONFIG {c and (c['min'], c['max'], c['draw_size'])}")
    check(set(config) == set(GAMES) - set(UNTUNED), f"every game of GAME_CONFIG is known here: {sorted(set(config) ^ set(GAMES))}")

    mean = lambda pmf: float((np.arange(len(pmf)) * pmf).sum())
    check(abs(mean(draw_pmf("lotto", range(1, 7), 6)) - 0.8) < 1e-9 and abs(mean(draw_pmf("lotto", range(1, 8), 6)) - 0.93333) < 1e-4,
          "lotto: 6 numbers 0.800 hits, 7 numbers 0.933")
    check(len(draw_pmf("lotto", [1, 2, 3, 4, 46, 47], 6)) == 5 and abs(mean(draw_pmf("lotto", [1, 2, 3, 4, 46, 47], 6)) - 4 * 6 / 45) < 1e-9,
          "lotto: two numbers out of range leave four that can hit")
    check(abs(mean(draw_pmf("lotto", [5, 5, 6, 7, 8, 9], 6)) - 5 * 6 / 45) < 1e-9, "a repeated number counts once")
    check(abs(mean(draw_pmf("euromillions", range(1, 6), 5)) - 0.5) < 1e-9 and abs(mean(draw_pmf("vikinglotto", range(1, 7), 6)) - 0.75) < 1e-9
          and abs(mean(draw_pmf("eurodreams", range(1, 7), 6)) - 0.9) < 1e-9, "EuroMillions 0.5, Vikinglotto 0.75, EuroDreams 0.9")
    check(abs(mean(draw_pmf("keno", range(1, 21), 20)) - 5.7143) < 1e-4 and abs(mean(draw_pmf("keno", list(range(1, 19)) + [71, 80], 20)) - 5.1429) < 1e-4,
          "keno: 20 numbers in range 5.714, 18 in range 5.143")
    check([round(mean(draw_pmf("pick3", t, 3)), 3) for t in ([1, 1, 1], [1, 1, 2], [1, 2, 3])] == [0.271, 0.542, 0.813],
          "pick3's digits shared (draw_pmf, src/BacktestBook's scale) by distinct digits")
    # the row test reads pick3 on digits in place (22 Dec 2026): Binomial(3, 1/10) whatever the ticket, against
    # every outcome 000-999
    place = np.bincount([sum(a == b for a, b in zip((7, 7, 2), (o // 100, (o // 10) % 10, o % 10))) for o in range(1000)], minlength=4) / 1000
    check(all(np.allclose(row_pmf("pick3", t, 3), place) for t in ([1, 1, 1], [1, 1, 2], [7, 7, 2])) and abs(mean(row_pmf("pick3", [1, 2, 3], 3)) - 0.3) < 1e-12,
          f"pick3 in place: Binomial(3, 0.1) for every ticket, 0.3 hits a draw: {row_pmf('pick3', [1, 2, 3], 3)}")
    check(all(row_pmf(g, t, d) is draw_pmf(g, t, d) or np.allclose(row_pmf(g, t, d), draw_pmf(g, t, d))
              for g, t, d in (("lotto", [1, 2, 3, 4, 5, 6], 6), ("keno", list(range(1, 21)), 20), ("jokerplus", [1, 2, 3, 4, 5, 6], 6))),
          "every other game: the row test's distribution is draw_pmf's")
    joker = draw_pmf("jokerplus", [1, 2, 3, 4, 5, 6], 6)
    check(abs(joker.sum() - 1) < 1e-12 and abs(mean(joker) - 0.2222) < 1e-4, f"Joker+: sums to 1, mean 0.2222 ({mean(joker):.4f})")
    # the hypergeometric against brute force on a small population, and Joker+'s run pmf against every outcome scored
    # by Helpers' own rule
    from itertools import combinations
    brute = np.zeros(4)
    for drawn in combinations(range(10), 3):
        brute[len({0, 1, 2, 3} & set(drawn))] += 1
    check(np.allclose(hypergeom_pmf(10, 3, 4), brute / brute.sum()), "hypergeometric = enumeration (10 numbers, 3 drawn, ticket of 4)")
    sys.path.insert(0, root)
    from src.Helpers import Helpers
    helpers = Helpers()
    outcomes = np.array([[(o // 10 ** i) % 10 for i in range(5, -1, -1)] for o in range(10 ** 6)], dtype=np.int8)
    ticket = np.array([3, 1, 4, 1, 5, 9])
    match = outcomes == ticket
    left = np.where(match.all(axis=1), 6, np.argmin(match, axis=1))
    right = np.argmin(match[:, ::-1], axis=1)
    every = np.bincount(np.where(left == 6, 6, left + right), minlength=7) / 10 ** 6
    check(np.allclose(every, joker), f"Joker+ pmf = every outcome's L + R: {np.round(every, 5)}")
    sample = random.Random(7).sample(range(10 ** 6), 3000)
    check(all(joker_hits(list(ticket), list(outcomes[o])) == sum(helpers.jokerplus_runs(list(ticket), list(outcomes[o]))) for o in sample),
          "joker_hits is Helpers.jokerplus_runs' L + R")

    # the exact tail against brute force: two pick3 draws on digits in place (every pair of outcomes) and three Joker+ draws
    d0, d1 = date(2026, 1, 5), date(2026, 1, 6)
    pick = [{"date": d0, "ticket": [1, 2, 3], "result": [1, 1, 9], "hits": 1}, {"date": d1, "ticket": [4, 4, 5], "result": [4, 5, 0], "hits": 1}]
    in_place = lambda ticket: np.array([sum(a == b for a, b in zip(ticket, (o // 100, (o // 10) % 10, o % 10))) for o in range(1000)])
    hits_a, hits_b = in_place((1, 2, 3)), in_place((4, 4, 5))
    brute_p = float(((hits_a[:, None] + hits_b[None, :]) >= 2).mean())
    check(abs(exact_test("pick3", pick)["p"] - brute_p) < 1e-12 and abs(exact_test("pick3", pick)["null"] - 0.3) < 1e-12,
          f"pick3: exact p {exact_test('pick3', pick)['p']} = enumeration {brute_p}, on digits in place")
    tail = Tail()
    for _ in range(3):
        tail.add(joker, 0)
    tail.total = 2
    three = np.convolve(np.convolve(joker, joker), joker)
    check(abs(tail.p() - three[2:].sum()) < 1e-12 and tail.level() <= ALPHA, "Tail: P(total >= 2) over three Joker+ draws, its level under alpha")

    # the verdict's power and length: the tilted alternative has (1 + edge) times the fair mean; the power of n draws
    # against brute force on two lotto draws; the length is the fewest draws with VERDICT_POWER, MIN_VERDICT to MAX_VERDICT
    six = row_pmf("lotto", range(1, 7), 6)
    check(abs(mean(tilted(six)) - 0.8 * (1 + VERDICT_EDGE)) < 1e-9 and abs(tilted(six).sum() - 1) < 1e-12 and tilted(six) is tilted(six),
          f"tilted: {VERDICT_EDGE:.0%} more hits than the fair draw ({mean(tilted(six)):.4f})")
    two_null, two_alt = np.convolve(six, six), np.convolve(tilted(six), tilted(six))
    critical = int(np.argmax(np.cumsum(two_null[::-1])[::-1] < 0.01))
    check(abs(power_of([six, six], 0.01) - two_alt[critical:].sum()) < 1e-12 and power_of([six], 1e-12) == 0.0,
          "power_of: the alternative's chance of the smallest total under alpha; 0 when no total is")
    lotto_length, lotto_power = verdict_length(six)
    check(MIN_VERDICT < lotto_length < MAX_VERDICT and lotto_power >= VERDICT_POWER > power_of([six] * (lotto_length - 1))
          and abs(power_of([six] * lotto_length) - lotto_power) < 1e-12,
          f"lotto: the fewest draws with {VERDICT_POWER:.0%} power at +{VERDICT_EDGE:.0%} ({lotto_length}: {lotto_power:.3f})")
    check(0.15 < power_of([six] * 52) < 0.21, f"52 lotto draws at 0.01: about 18% power at +0.16 hits ({power_of([six] * 52):.3f})")
    check(verdict_length(row_pmf("keno", range(1, 21), 20))[0] == MIN_VERDICT and verdict_length(row_pmf("pick3", [1, 2, 3], 3)) == (MAX_VERDICT, power_of([row_pmf("pick3", [1, 2, 3], 3)] * MAX_VERDICT))
          and verdict_length(row_pmf("pick3", [1, 2, 3], 3))[1] < VERDICT_POWER and verdict_length(six, VERDICT_LEVELS[1])[0] > lotto_length,
          "keno needs no more than the minimum, pick3 stops at the maximum with the power it has there, a later attempt's level asks for more draws")
    # a year of draws at most: the draws a week are src/drawClose.json's weekdays
    with open(os.path.join(root, "src", "drawClose.json")) as handle:
        closes = json.load(handle)["games"]
    check({g: len(days) for g, days in closes.items()} == DRAWS_A_WEEK and set(DRAWS_A_WEEK) == {g for g in GAMES if kind_of(g) != "market"},
          f"DRAWS_A_WEEK is the draw schedule's: {DRAWS_A_WEEK}")
    check([max_verdict(g) for g in ("lotto", "euromillions", "eurodreams", "vikinglotto", "keno", "pick3", "jokerplus", "crypto")] == [104, 104, 104, 52, 156, 156, 156, 52]
          and verdict_length(six, VERDICT_ALPHA, 60) == (60, power_of([six] * 60)) and verdict_length(row_pmf("keno", range(1, 21), 20), VERDICT_ALPHA, max_verdict("keno"))[0] == MIN_VERDICT,
          "max_verdict: a year of the game's draws, 52 to 156; a length stops there, keno's stays at the minimum")
    check(sum(VERDICT_LEVELS) < 0.02 and VERDICT_LEVELS[0] == VERDICT_ALPHA and all(a > b for a, b in zip(VERDICT_LEVELS, VERDICT_LEVELS[1:])),
          f"the attempts' levels: {VERDICT_LEVELS}, under 0.02 in all")
    check(abs(normal_power(0.0, 1.0, 0.01) - 0.01) < 1e-9 and normal_power(0.1, 0.0) is None and normal_power(3.0, 1.0) > 0.7,
          "normal_power: the level without an edge, None without an sd")

    # the block permutation
    rng = random.Random(4)
    days = [date(2026, 10, 1) + timedelta(days=i) for i in range(28)]
    outcomes = [[rng.randrange(10) for _ in range(5)] for _ in days]
    constant = [{"date": d, "ticket": [4, 4, 5, 3, 5], "result": o, "hits": sum(a == b for a, b in zip([4, 4, 5, 3, 5], o))} for d, o in zip(days, outcomes)]
    check(permutation_test("crypto", "C", constant)["p"] == 1.0, "a constant ticket scores the same shuffled: p = 1")
    distinct = [[i % 10, (i * 3) % 10, (i * 7) % 10, (i + 5) % 10, (i * 9 + 1) % 10] for i in range(len(days))]
    seer = [{"date": d, "ticket": o, "result": o, "hits": 5} for d, o in zip(days, distinct)]
    check(permutation_test("crypto", "S", seer)["p"] == 1 / (PERMUTATIONS + 1), "a row that knows each day's outcome: p = 1 / (B + 1)")
    noisy = [{"date": d, "ticket": o2, "result": o, "hits": sum(a == b for a, b in zip(o2, o))}
             for d, o, o2 in zip(days, outcomes, outcomes[1:] + outcomes[:1])]
    again = permutation_test("crypto", "C", noisy)
    check(again == permutation_test("crypto", "C", noisy) and again["p"] != permutation_test("crypto", "D", noisy)["p"],
          "seeded by game, row, length and last date: the same record gives the same p, another row its own")
    # regime timing: four weeks alternating calm (bin 2) and wild (bin 8); a row that calls the week's regime passes a
    # free shuffle but not the blocks - the regime is not a call on the day
    regime = [[2] * 5 if (i // 7) % 2 == 0 else [8] * 5 for i in range(28)]
    timer = [{"date": d, "ticket": o, "result": o, "hits": 5} for d, o in zip(days, regime)]
    check(permutation_test("crypto", "R", timer)["p"] == 1.0 and permutation_test("crypto", "R", timer, block=28)["p"] < 0.001,
          "a row that only knows the week's regime: p 1 in blocks of 7, < 0.001 shuffled freely")
    check(abs(permutation_test("crypto", "C", constant)["null"] - _market_null(constant)) < 1e-12, "the block null without shuffles")
    check(all(abs(np.trace(hits_matrix(x)) / len(x) - sum(r["hits"] for r in x) / len(x)) < 1e-12 for x in (constant, seer, timer)),
          "the matrix diagonal is the hits as scored")

    # the forward difference (22 Dec 2026): a row that plays yesterday's bins with a planted +0.45 hits a day cannot
    # pass the block shuffle - shuffled, its tickets meet the days they were copied from - and the forward difference
    # finds it; without the planted skill neither does, and the row is the persistence ticket itself
    frng = random.Random(11)
    span = [date(2026, 6, 1) + timedelta(days=i) for i in range(140)]
    bins = [[frng.randrange(10) for _ in range(5)] for _ in span]

    def follower(skill):
        out = []
        for i in range(1, len(span)):
            ticket = [bins[i][slot] if frng.random() < skill else bins[i - 1][slot] for slot in range(5)]
            out.append({"date": span[i], "ticket": ticket, "result": bins[i], "hits": sum(a == b for a, b in zip(ticket, bins[i]))})
        return out

    skilled, copycat = follower(0.09), follower(0.0)
    fs, fc = forward_test("crypto", "F", skilled), forward_test("crypto", "F", copycat)
    check(permutation_test("crypto", "F", skilled)["p"] > 0.9 and fs["p"] < 0.01 and fs["diff"] > 0.2 and fs["gap"] > 0.5 and fs["days"] == len(skilled) - 1,
          f"a follower with a planted edge: block p {permutation_test('crypto', 'F', skilled)['p']:.3f}, forward p {fs['p']:.4f}, seen - unseen {fs['gap']:.2f}")
    check(fc["p"] > 0.05 and fc["gap"] > 0.5 and fc["persistence"]["diff"] == 0.0 and fc["persistence"]["p"] == 1.0 and fs["persistence"]["p"] < 0.01,
          f"a follower without one: forward p {fc['p']:.3f}; it is the persistence ticket (difference 0), the skilled one beats it")
    by_hand = [float(np.mean([sum(a == b for a, b in zip(skilled[t]["ticket"], skilled[u]["result"])) for u in range(t + 1, min(t + 1 + FORWARD, len(skilled)))]))
               for t in range(len(skilled) - 1)]
    check(abs(fs["diff"] - float(np.mean([skilled[t]["hits"] - by_hand[t] for t in range(len(skilled) - 1)]))) < 1e-12 and abs(fs["unseen"] - float(np.mean(by_hand))) < 1e-12,
          "the forward difference by hand: own day minus the next days' mean, fewer days at the end, the last day left out")
    check(forward_test("crypto", "S", seer)["p"] <= 2 / (PERMUTATIONS + 1) and forward_test("crypto", "S", seer[:1]) is None
          and forward_test("crypto", "F", skilled) == fs, "a row that knows each day: the smallest p; one day: none; seeded by the record")

    check([round(x, 4) for x in holm([0.01, 0.04, 0.03])] == [0.03, 0.06, 0.06], f"Holm by hand: {holm([0.01, 0.04, 0.03])}")
    check(sunday_on_or_before(date(2026, 10, 27)) == date(2026, 10, 25) and sunday_on_or_before(date(2026, 10, 25)) == date(2026, 10, 25)
          and sunday_on_or_after(date(2026, 9, 27)) == date(2026, 9, 27) and sunday_on_or_after(date(2026, 9, 28)) == date(2026, 10, 4), "Sundays")

    # one lottery game, a row that runs hot and is then followed: lotto draws Wednesday and Saturday from 3 Jan 2026
    draws = []
    day = date(2026, 1, 3)
    while len(draws) < 220:
        draws.append(day)
        day += timedelta(days=4 if day.weekday() == 5 else 3)
    result = [1, 2, 3, 4, 5, 6]

    def table(hot_until, live=lambda i: True):
        """'Hot' hits 3 a draw up to draw `hot_until`, 0 after; 'Cold' 1 on every other draw (0.5 against 0.8)."""
        out = []
        for i, d in enumerate(draws):
            rows = {}
            if live(i):
                rows["Hot Model"] = {"ticket": [1, 2, 3, 40, 41, 42] if i < hot_until else [40, 41, 42, 43, 44, 45], "hits": 3 if i < hot_until else 0}
            rows["Cold Model"] = {"ticket": [1, 30, 31, 32, 33, 34], "hits": 1} if i % 2 else {"ticket": [30, 31, 32, 33, 34, 35], "hits": 0}
            out.append({"date": d, "result": result, "live": rows})
        return out

    models = [{"name": "Hot Model", "draws": len(draws)}, {"name": "Cold Model", "draws": len(draws)}]
    game_length, game_power = verdict_length(six, VERDICT_ALPHA, max_verdict("lotto"))    # a year of lotto draws: the power's 144 is over it
    check(game_length == 104 == max_verdict("lotto") < lotto_length and 0.3 < game_power < VERDICT_POWER,
          f"lotto's verdict stops at a year of draws, with the power it has there ({game_length}: {game_power:.3f})")
    end = draws[-1] + timedelta(days=1)
    per, summary, entry = game_chance("lotto", table(12, live=lambda i: i != 5), models, 10, end)
    hot, cold = per["Hot Model"], per["Cold Model"]
    first_sunday = sunday_on_or_after(draws[10] + timedelta(days=1))   # the 10th live draw is draws[10] (draws[5] not live)
    new_draws = [d for d in draws if d >= first_sunday]
    check(hot["draws"] == len(draws) - 1 and hot["notLive"] == 1 and hot["inFamily"] and cold["draws"] == len(draws) and cold["notLive"] == 0,
          f"a draw not live is left out and counted apart: {hot['draws']} live, {hot['notLive']} not")
    check(entry["rows"]["Hot Model"]["since"] == first_sunday.isoformat() and entry["rows"]["Hot Model"]["flagDraws"] == 10,
          f"flagged on the first Sunday with 10 live draws before it: {entry['rows'].get('Hot Model')}")
    fresh = hot["fresh"]
    check(fresh["verdictLength"] == game_length and fresh["state"] == "not confirmed" and fresh["mean"] == round((1 * 3) / game_length, 4)
          and fresh["verdictAt"] == new_draws[game_length - 1].isoformat() and fresh["decidedOn"] == end.isoformat(),
          f"judged on exactly the first {game_length} new draws - the length the power asks for, not the 10 that flagged it (one hot draw left, then cold): {fresh}")
    check(fresh["attempt"] == 1 and fresh["attempts"] == len(VERDICT_LEVELS) and fresh["alpha"] == VERDICT_ALPHA and fresh["edge"] == 0.16
          and abs(fresh["power"] - game_power) < 1e-4 and "past" not in fresh,
          f"the verdict carries its attempt, its level and its power at the stated edge: {fresh}")
    check("Cold Model" not in entry["rows"] and "fresh" not in cold and summary["family"] == 2 and summary["notConfirmed"] == 1
          and summary["followed"] == 0 and entry["checkedThrough"] == sunday_on_or_before(end).isoformat() and entry["rules"] == RULES
          and summary["verdictLevels"] == list(VERDICT_LEVELS) and summary["edge"] == VERDICT_EDGE and summary["series"] is None and "forward" not in summary,
          f"the cold row is never followed; the summary counts the verdict: {summary}")
    check(summary["holds"] == sum(1 for b in per.values() if b.get("pHolm") is not None and b["pHolm"] < ALPHA)
          and summary["under"] == sum(1 for b in per.values() if b.get("inFamily") and b["p"] < ALPHA) and 0 < summary["expected"] <= 2 * ALPHA,
          f"holds, under and the chance count from the rows themselves: {summary}")

    # first write wins: a decided verdict is read back even when the record changes under it (a rescan, a rewrite)
    rewritten = table(30)
    per2, _, entry2 = game_chance("lotto", rewritten, models, 10, end, stored=entry)
    check(per2["Hot Model"]["fresh"]["state"] == "not confirmed" and entry2 == entry,
          f"a decided verdict is never recomputed: {per2['Hot Model']['fresh']['state']}")
    # a row that keeps hitting is confirmed; before its last fresh draw it is running, with no p
    per3, _, entry3 = game_chance("lotto", table(len(draws)), models, 10, end)
    check(per3["Hot Model"]["fresh"]["state"] == "confirmed" and per3["Hot Model"]["fresh"]["p"] < VERDICT_ALPHA, f"a lasting row is confirmed: {per3['Hot Model']['fresh']}")
    early = draws[18] + timedelta(days=1)
    short_table = [d for d in table(len(draws)) if d["date"] <= draws[18]]
    per4, s4, entry4 = game_chance("lotto", short_table, models, 10, early)
    f4 = per4["Hot Model"]["fresh"]
    check(f4["state"] == "running" and f4["p"] is None and f4["mean"] == 3.0 and f4["draws"] < f4["verdictLength"] == game_length and s4["running"] == 1
          and abs(f4["power"] - game_power) < 1e-4,
          f"running: the figures so far, no p, the power its verdict will have: {f4}")
    # later runs test only the new Sundays: the stored flag does not move when an earlier Sunday would now read hot
    per5, _, entry5 = game_chance("lotto", table(len(draws)), models, 10, end, stored=entry4)
    check(entry5["rows"]["Hot Model"]["since"] == entry4["rows"]["Hot Model"]["since"] and per5["Hot Model"]["fresh"]["state"] == "confirmed",
          "the next run reads the flag back and decides once its new draws are in")
    _, _, entry5b = game_chance("lotto", table(len(draws)), models, 10, end + timedelta(days=400), stored=entry5)
    check(entry5b["rows"] == entry5["rows"], "a confirmed row is never flagged or judged again")
    stopped, _, _ = game_chance("lotto", short_table, models, 10, early + timedelta(days=STOPPED_DAYS), stored=entry4)
    check(stopped["Hot Model"]["fresh"]["state"] == "stopped", "four weeks without a new live draw: stopped")
    # a run judged without git stores nothing and tests no Sunday; the stored entries are still read
    per6, s6, kept = game_chance("lotto", table(len(draws)), models, 10, end, stored=entry4, persist=False)
    check(kept is entry4 and s6["stored"] == "read only" and per6["Hot Model"]["fresh"]["since"] == entry4["rows"]["Hot Model"]["since"]
          and entry4["rows"]["Hot Model"]["state"] == "running", "read only: nothing tested, nothing kept")
    # a later since.json freeze resets the rows flagged before it, which start again from it
    per7, _, entry7 = game_chance("lotto", table(len(draws)), models, 10, end, stored=dict(entry4, freeze="2025-01-01"), freeze=draws[30])
    since7 = entry7["rows"].get("Hot Model", {}).get("since")
    check(entry7["freeze"] == draws[30].isoformat() and since7 is not None and since7 >= draws[30].isoformat(),
          f"a later freeze: the row flagged before it is flagged again from it: {entry7['rows'].get('Hot Model')}")
    # an entry kept under the freeze before 30 Oct (no testFrom): the next run resets it once, then never again
    legacy = dict(entry4, freeze=draws[30].isoformat(), testFrom=None)
    _, _, migrated = game_chance("lotto", table(len(draws)), models, 10, end, stored=legacy, freeze=draws[30])
    since_m = migrated["rows"].get("Hot Model", {}).get("since")
    check(migrated["testFrom"] == sunday_on_or_after(draws[30]).isoformat() and (since_m is None or since_m >= draws[30].isoformat()),
          f"a pre-30-Oct entry is reset once: {migrated}")
    _, _, again = game_chance("lotto", table(len(draws)), models, 10, end, stored=migrated, freeze=draws[30])
    check(again["rows"] == migrated["rows"] and again["testFrom"] == migrated["testFrom"], "and never again")
    # the first replay keeps a freeze already declared: no flag takes a Sunday before it
    _, _, first_frozen = game_chance("lotto", table(len(draws)), models, 10, end, freeze=draws[30])
    since_ff = first_frozen["rows"].get("Hot Model", {}).get("since")
    check(first_frozen["testFrom"] == sunday_on_or_after(draws[30]).isoformat() and (since_ff is None or since_ff >= draws[30].isoformat()),
          f"the first replay applies a declared freeze: {first_frozen}")
    _, _, entry8 = game_chance("lotto", table(len(draws)), models, 10, end, stored=entry5, freeze=date(2025, 1, 1))
    check(entry8["rows"] == entry5["rows"], "an earlier or the same freeze resets nothing")
    ahead = end + timedelta(days=10)
    _, _, entry9 = game_chance("lotto", table(len(draws)), models, 10, end, stored=dict(entry4, freeze="2025-01-01"), freeze=ahead)
    _, _, entry10 = game_chance("lotto", table(len(draws)), models, 10, end + timedelta(days=7), stored=entry9, freeze=ahead)
    check("Hot Model" not in entry9["rows"] and "Hot Model" not in entry10["rows"] and entry10["testFrom"] == sunday_on_or_after(ahead).isoformat(),
          f"a freeze dated ahead: no row is flagged before its day, not even by the next week's run: {entry10}")

    # A game that draws on Sundays too (27 Oct 2026 review: lotto's Wednesdays and Saturdays above left every rule below
    # unchecked). Keno from Thursday 1 Jan 2026, every day: 1-10 Jan are the 10 draws before Sunday 11 Jan; a keno
    # verdict is MIN_VERDICT draws at every level (its power at +20% is there at once), so 11 Jan - 3 Mar.
    #   Edge   hot on 1-10 Jan, then a fresh p between VERDICT_ALPHA and ALPHA on its 52 new draws: flagged on 11 Jan by
    #          the 10 draws before it - the draw dated that Sunday is the first fresh one, never in the record that
    #          flagged it - and judged on 11 Jan - 3 Mar: not confirmed, the verdict needs p < VERDICT_ALPHA
    #   Late   cold for 60 draws, then all 20 numbers every day: flagged on 80 draws, judged on the 52 the power asks for
    #   Gone   hot on 1-10 Jan, live on 11-13 Jan only: running for 27 days after its last draw, stopped from STOPPED_DAYS
    #   Young  3 live draws of 15 hits: its p is tiny, but it is outside the family and the "under" count
    #   Spent  22 Dec 2026: hot before each flag, 5.5 hits on each verdict's draws - flagged again after "not confirmed"
    #          on the draws after that verdict only (4-14 Mar, then 6-16 May), judged at 0.01, 0.005 and 0.0025, and
    #          after the third never flagged again however hot it runs
    #   Again  the same until its second verdict's draws, which all hit: confirmed on the second attempt, at 0.005
    every_day = [date(2026, 1, 1) + timedelta(days=i) for i in range(230)]
    twenty = list(range(1, 21))
    keno_pmf = row_pmf("keno", twenty, 20)
    check(all(verdict_length(keno_pmf, level)[0] == MIN_VERDICT for level in VERDICT_LEVELS), "keno: every attempt's verdict is the minimum length")
    edge = Tail()
    for _ in range(MIN_VERDICT):
        edge.add(keno_pmf, 0)
    tails = np.cumsum(edge.acc[::-1])[::-1]
    edge_total = int(np.argmax(tails < ALPHA))            # the smallest 52-draw total under ALPHA
    check(VERDICT_ALPHA <= tails[edge_total] < ALPHA, f"keno: a {MIN_VERDICT}-draw total between the two levels ({edge_total}: {tails[edge_total]:.4f})")
    edge_hits = [edge_total // MIN_VERDICT + (1 if i < edge_total % MIN_VERDICT else 0) for i in range(MIN_VERDICT)]
    calm = lambda i: 5 + i % 2                            # 5.5 hits a draw, under the fair 5.714: never flagged

    def keno_table(last, first=0):
        out = []
        for i, d in enumerate(every_day):
            if d >= last:
                break
            burst = i < 10 or 62 <= i < 73 or 125 <= i < 136 or i >= 188
            rows = {"Edge Model": {"ticket": twenty, "hits": 12 if i < 10 else (edge_hits[i - 10] if i < 62 else calm(i))},
                    "Late Model": {"ticket": twenty, "hits": 2 if i < 60 else 20},
                    "Spent Model": {"ticket": twenty, "hits": 12 if burst else calm(i)},
                    "Again Model": {"ticket": twenty, "hits": 12 if (i < 10 or 62 <= i < 73) else (20 if i >= 73 else calm(i))}}
            if i < 13:
                rows["Gone Model"] = {"ticket": twenty, "hits": 12 if i < 10 else 6}
            if 140 <= i < 143:
                rows["Young Model"] = {"ticket": twenty, "hits": 15}
            out.append({"date": d, "result": twenty, "live": rows})
        return out

    keno_models = [{"name": n, "draws": len(every_day)} for n in ("Edge Model", "Late Model", "Gone Model", "Young Model", "Spent Model", "Again Model")]
    kend = every_day[-1] + timedelta(days=1)
    perk, sk, ek = game_chance("keno", keno_table(kend), keno_models, 10, kend)
    fe = perk["Edge Model"].get("fresh") or {}
    check(ek["rows"].get("Edge Model", {}).get("since") == "2026-01-11" and fe.get("flagDraws") == 10 and fe.get("verdictAt") == "2026-03-03"
          and fe.get("state") == "not confirmed" and fe.get("p") is not None and VERDICT_ALPHA <= fe["p"] < ALPHA and fe.get("attempt") == 1 and fe.get("power", 0) > 0.95,
          f"a Sunday's draw is fresh, never in the flag's record; a fresh p under {ALPHA} but not {VERDICT_ALPHA} is not confirmed: {fe}")
    late = ek["rows"].get("Late Model") or {}
    check(late.get("flagDraws", 0) > MIN_VERDICT and late.get("verdictLength") == MIN_VERDICT and late.get("state") == "confirmed",
          f"the verdict's length is the power's, not the {late.get('flagDraws')} draws that flagged it: {late}")
    young = perk["Young Model"]
    family_names = ("Edge Model", "Late Model", "Gone Model", "Spent Model", "Again Model")
    check(young["draws"] == 3 and young["p"] < ALPHA and not young["inFamily"] and young["pHolm"] is None and "Young Model" not in ek["rows"]
          and sk["family"] == 5 and sk["under"] == sum(1 for n in family_names if perk[n]["p"] < ALPHA),
          f"a row with fewer than minDraws live draws: outside the family, Holm and the under count: {young} {sk}")
    gone_last = every_day[12]
    still, _, _ = game_chance("keno", keno_table(gone_last + timedelta(days=STOPPED_DAYS - 1)), keno_models, 10, gone_last + timedelta(days=STOPPED_DAYS - 1))
    gone, _, _ = game_chance("keno", keno_table(gone_last + timedelta(days=STOPPED_DAYS)), keno_models, 10, gone_last + timedelta(days=STOPPED_DAYS))
    check(still["Gone Model"]["fresh"]["state"] == "running" and gone["Gone Model"]["fresh"]["state"] == "stopped"
          and gone["Gone Model"]["fresh"]["draws"] == 3, f"stopped from exactly {STOPPED_DAYS} days after the last new live draw")

    # the re-testable verdict (22 Dec 2026)
    spent, again_row = ek["rows"].get("Spent Model") or {}, ek["rows"].get("Again Model") or {}
    past = spent.get("past") or []
    check(spent.get("state") == "not confirmed" and spent.get("attempt") == 3 and spent.get("alpha") == VERDICT_LEVELS[2] and spent.get("since") == "2026-05-17"
          and spent.get("flagDraws") == 11 and spent.get("verdictAt") == every_day[187].isoformat()
          and [(x["attempt"], x["state"], x["since"], x["verdictAt"]) for x in past]
          == [(1, "not confirmed", "2026-01-11", "2026-03-03"), (2, "not confirmed", "2026-03-15", every_day[124].isoformat())],
          f"flagged again after 'not confirmed' on the draws after that verdict only (11 of them before the Sunday), three attempts in all: {spent}")
    check(perk["Spent Model"]["p"] < 0.001 and perk["Spent Model"]["fresh"]["attempt"] == 3 and perk["Spent Model"]["fresh"]["attempts"] == 3
          and len(perk["Spent Model"]["fresh"]["past"]) == 2 and sk["notConfirmed"] == 2 and sk["confirmed"] == 2,
          f"after the last level a row stays not confirmed, however hot its whole record reads (p {perk['Spent Model']['p']}): {sk}")
    check(again_row.get("state") == "confirmed" and again_row.get("attempt") == 2 and again_row.get("alpha") == VERDICT_LEVELS[1] and again_row.get("p") < VERDICT_LEVELS[1]
          and again_row.get("since") == "2026-03-15" and again_row.get("verdictAt") == every_day[124].isoformat() and len(again_row.get("past") or []) == 1,
          f"a row that earns it on the second attempt is confirmed at {VERDICT_LEVELS[1]}: {again_row}")
    # day by day, each run reading the entry the run before kept, ends where the one replay does (decidedOn apart)
    step = None
    for i in range(5, len(every_day) + 1):
        today_i = every_day[0] + timedelta(days=i)
        _, _, step = game_chance("keno", keno_table(today_i), keno_models, 10, today_i, stored=step)
    strip = lambda rows: {n: {k: v for k, v in row.items() if k != "decidedOn"} for n, row in rows.items()}
    check(strip(step["rows"]) == strip(ek["rows"]) and step["checkedThrough"] == ek["checkedThrough"],
          f"daily runs end with the replay's flags, verdicts and attempts: {sorted(set(map(str, strip(step['rows']).items())) ^ set(map(str, strip(ek['rows']).items())))}")
    _, _, once_more = game_chance("keno", keno_table(kend), keno_models, 10, kend, stored=ek)
    check(once_more == ek, "a rerun on the same record keeps the entry as it was")

    # an entry kept before 22 Dec 2026 (as production's file holds them: no attempt, no rules) loads and is brought
    # under the new rules once: a verdict on fewer than MIN_DRAWS draws is reopened, a verdict still to take gets the
    # power's length, and the Sundays after an older "not confirmed" are replayed for a second flag
    old_row = lambda **kw: {"decidedOn": None, "flagDraws": 10, "flagMean": 12.0, "flagNull": 5.7143, "flagP": 2.83e-29, "mean": None, "null": None,
                            "p": None, "since": "2026-01-11", "state": "running", "verdictAt": None, "verdictLength": 10, **kw}
    old_entry = {"checkedThrough": sunday_on_or_before(kend).isoformat(), "freeze": None, "testFrom": None, "rows": {
        "Edge Model": old_row(state="not confirmed", verdictAt="2026-01-20", decidedOn="2026-01-21", p=0.3, mean=6.0, null=5.7143),
        "Again Model": old_row(state="not confirmed", verdictLength=40, verdictAt="2026-02-19", decidedOn="2026-02-20", p=0.8, mean=5.5, null=5.7143),
        "Late Model": old_row(since="2026-03-22", flagDraws=80, verdictLength=17)}}
    kept_old = copy.deepcopy(old_entry)
    pero, so, eo = game_chance("keno", keno_table(kend), keno_models, 10, kend, stored=old_entry)
    reopened = eo["rows"]["Edge Model"]
    check(old_entry == kept_old and eo["rules"] == RULES and reopened.get("reopened") is True and reopened["since"] == "2026-01-11" and reopened["verdictLength"] == MIN_VERDICT
          and reopened["verdictAt"] == "2026-03-03" and reopened["state"] == "not confirmed" and reopened["attempt"] == 1
          and reopened["past"] == [{"attempt": 1, "state": "not confirmed", "since": "2026-01-11", "verdictAt": "2026-01-20", "verdictLength": 10,
                                    "p": 0.3, "mean": 6.0, "null": 5.7143, "reopened": True}],
          f"a verdict on 10 draws is reopened: the same Sunday, the power's length, the short verdict in past: {reopened}")
    second = eo["rows"]["Again Model"]
    check(second["attempt"] == 2 and second["state"] == "confirmed" and second["since"] == "2026-03-08" and second["flagDraws"] == 16
          and second["past"] == [{"attempt": 1, "state": "not confirmed", "since": "2026-01-11", "verdictAt": "2026-02-19", "verdictLength": 40,
                                  "p": 0.8, "mean": 5.5, "null": 5.7143}],
          f"a verdict on 40 draws stands, and the Sundays after it are replayed once for a second flag (the draws from 20 Feb on): {second}")
    check(eo["rows"]["Late Model"]["verdictLength"] == MIN_VERDICT and eo["rows"]["Late Model"]["state"] == "confirmed" and eo["rows"]["Late Model"]["since"] == "2026-03-22",
          f"a row still running under a 17-draw length gets the power's: {eo['rows']['Late Model']}")
    _, _, eo2 = game_chance("keno", keno_table(kend), keno_models, 10, kend, stored=eo)
    check(eo2 == eo, "brought under the new rules once: the next run changes nothing")
    perr, _, kept_r = game_chance("keno", keno_table(kend), keno_models, 10, kend, stored=old_entry, persist=False)
    check(kept_r is old_entry and old_entry == kept_old and perr["Edge Model"]["fresh"]["verdictLength"] == MIN_VERDICT and perr["Edge Model"]["fresh"].get("reopened") is True
          and perr["Again Model"]["fresh"]["attempt"] == 1 and perr["Again Model"]["fresh"]["power"] is not None,
          f"a read-only run shows an old entry under the new rules (a kept verdict with the power of its draws) and keeps nothing: {perr['Again Model']['fresh']}")

    # a row's series break (SERIES_BREAKS: the first draw date of its new method)
    kept_breaks = copy.deepcopy(SERIES_BREAKS)
    try:
        def breaking(until):
            return [{"date": d, "result": twenty, "live": {"Break Model": {"ticket": twenty, "hits": 12 if i < 10 else calm(i)}}}
                    for i, d in enumerate(every_day) if d < until]
        one = [{"name": "Break Model", "draws": len(every_day)}]
        SERIES_BREAKS.clear()
        _, _, flagged_before = game_chance("keno", breaking(date(2026, 1, 20)), one, 10, date(2026, 1, 20))    # followed since 11 Jan, then its method changes
        SERIES_BREAKS["keno"] = {"Break Model": "2026-02-01"}
        check(series_break("keno", "Break Model") == date(2026, 2, 1) and series_break("keno", "Other Model") is None and series_break("lotto", "Break Model") is None,
              "series_break: the row's own line")
        pb, _, eb = game_chance("keno", breaking(date(2026, 1, 25)), one, 10, date(2026, 1, 25), stored=flagged_before)
        check(pb["Break Model"]["fresh"]["draws"] == 14 and "freshFrom" not in pb["Break Model"]["fresh"] and pb["Break Model"]["seriesBreak"] == "2026-02-01",
              f"before the break's day the follow-up counts on: {pb['Break Model']['fresh']}")
        pb2, _, eb2 = game_chance("keno", breaking(date(2026, 2, 10)), one, 10, date(2026, 2, 10), stored=eb)
        fb = pb2["Break Model"]["fresh"]
        check(fb["freshFrom"] == fb["seriesBreak"] == "2026-02-01" and fb["setAside"] == 21 and fb["draws"] == 9 and fb["state"] == "running"
              and fb["since"] == "2026-01-11" and fb["flagDraws"] == 10 and fb["attempt"] == 1 and eb2["rows"]["Break Model"]["freshFrom"] == "2026-02-01",
              f"a follow-up cut by the break starts again on the draws from it; the flag stays, the 21 draws in between are set aside: {fb}")
        pb3, _, eb3 = game_chance("keno", breaking(date(2026, 4, 1)), one, 10, date(2026, 4, 1), stored=eb2)
        check(pb3["Break Model"]["fresh"]["verdictAt"] == "2026-03-24" and pb3["Break Model"]["fresh"]["state"] == "not confirmed",
              f"and is judged on its {MIN_VERDICT} draws from the break on: {pb3['Break Model']['fresh']}")
        SERIES_BREAKS["keno"] = {"Break Model": "2026-03-10"}
        pb4, _, eb4 = game_chance("keno", breaking(date(2026, 4, 1)), one, 10, date(2026, 4, 1), stored=flagged_before)
        check(pb4["Break Model"]["fresh"]["verdictAt"] == "2026-03-03" and "freshFrom" not in eb4["rows"]["Break Model"],
              "a follow-up whose draws were in before the break is judged on them")
        SERIES_BREAKS["keno"] = {"*": "2026-01-11"}
        pb5, _, eb5 = game_chance("keno", breaking(date(2026, 4, 1)), one, 10, date(2026, 4, 1))
        check("Break Model" not in eb5["rows"] and pb5["Break Model"]["seriesBreak"] == "2026-01-11" and pb5["Break Model"]["p"] < ALPHA,
              "a flag reads only the draws of the row's current method ('*': every row of the game); its whole-record p still reads them all")
        # the kept entry's own date field does the same, and the later of the two dates counts
        SERIES_BREAKS.clear()
        with_field = dict(copy.deepcopy(flagged_before), seriesBreaks={"Break Model": "2026-02-01"})
        pf, _, ef = game_chance("keno", breaking(date(2026, 2, 10)), one, 10, date(2026, 2, 10), stored=with_field)
        check(pf["Break Model"]["fresh"] == fb and pf["Break Model"]["seriesBreak"] == "2026-02-01" and ef["seriesBreaks"] == {"Break Model": "2026-02-01"}
              and series_break("keno", "Break Model", with_field) == date(2026, 2, 1) and series_break("keno", "Other Model", with_field) is None,
              f"the entry's seriesBreaks field cuts a follow-up as a SERIES_BREAKS line does: {pf['Break Model']['fresh']}")
        SERIES_BREAKS["keno"] = {"Break Model": "2026-01-20", "*": "2026-01-05"}
        check(series_break("keno", "Break Model", with_field) == date(2026, 2, 1) and series_break("keno", "Other Model", with_field) == date(2026, 1, 5)
              and series_break("keno", "Break Model", {"seriesBreaks": {"*": "2026-03-01"}}) == date(2026, 3, 1),
              "the latest of the lines that name a row is its break")
        SERIES_BREAKS.clear()
        folder = tempfile.mkdtemp(prefix="rowchance-break-")
        try:
            write_store(folder, {"version": VERSION, "games": {"keno": flagged_before}})
            check(set_series_break(folder, "keno", "Break Model", date(2026, 2, 1)) is True and set_series_break(folder, "keno", "Break Model", "2026-02-01") is False
                  and set_series_break(folder, "keno", "Break Model", "2026-01-15") is False and set_series_break(folder, "lotto", "Break Model", "2026-02-01") is False,
                  "set_series_break: written once, never moved back, never for a game without an entry")
            kept_file = read_store(folder)
            check(kept_file["games"]["keno"]["seriesBreaks"] == {"Break Model": "2026-02-01"} and kept_file["games"]["keno"]["rows"] == flagged_before["rows"]
                  and '"seriesBreaks": {"Break Model": "2026-02-01"},' in open(os.path.join(folder, FILE_NAME)).read(),
                  f"the file keeps the date beside the rows, which it leaves alone: {kept_file['games']['keno'].get('seriesBreaks')}")
            ps, _, es = game_chance("keno", breaking(date(2026, 2, 10)), one, 10, date(2026, 2, 10), stored=kept_file["games"]["keno"])
            check(ps["Break Model"]["fresh"] == fb and es["rows"]["Break Model"]["freshFrom"] == "2026-02-01", "and the next report starts the follow-up again from it")
            with open(os.path.join(folder, FILE_NAME), "w") as handle:
                handle.write("{")
            check(set_series_break(folder, "keno", "Break Model", "2026-03-01") is False and open(os.path.join(folder, FILE_NAME)).read() == "{",
                  "a file that cannot be read is not written over")
        finally:
            shutil.rmtree(folder, ignore_errors=True)
    finally:
        SERIES_BREAKS.clear()
        SERIES_BREAKS.update(kept_breaks)

    # method changes read from the day files (23 Dec 2026): the break follows the first ticket the new code made, whenever
    # it went live; a rebuilt day says nothing; a boosting row breaks only when its served parameters changed
    folder = tempfile.mkdtemp(prefix="rowchance-methods-")
    try:
        base = os.path.join(folder, "data", "database")
        stamp_change, dated_change = METHOD_CHANGES[1], METHOD_CHANGES[0]

        def day_file(game, day, made, mark=None, reader=None, tcn=None):
            rows = [{"name": "CatBoost Model", "predictions": [[1, 2, 3]]}]
            if mark == "vote":
                rows.append({"name": "WeightedEnsemble Model", "predictions": [[1, 2, 3]], "methods": "2026-12-22"})
            elif mark == "weights":
                rows.append({"name": "TCN Base Model", "predictions": [[1, 2, 3]], "trainingRecord": {"runs": 1}})
            elif mark in ("graph", "raw counts"):
                rows.append({"name": "GNN Model", "predictions": [[1, 2, 3]], "trainingRecord": {"runs": 1, **({"method": "2026-12-25"} if mark == "graph" else {})}})
            # the Transformer row: reader None = it did not run, "" = the code without a method, else the method it names
            if reader is not None:
                rows.append({"name": "Transformer Model", "predictions": [[1, 2, 3]], "trainingRecord": {"runs": 1, **({"method": reader} if reader else {})}})
            if tcn is not None:     # the TCN row, the same way
                rows.append({"name": "TCN Base Model", "predictions": [[1, 2, 3]], "trainingRecord": {"runs": 1, **({"method": tcn} if tcn else {})}})
            os.makedirs(os.path.join(base, game), exist_ok=True)
            with open(os.path.join(base, game, f"{day.year}-{day.month}-{day.day}.json"), "w") as handle:
                json.dump({"realResult": [1, 2, 3], "madeAt": made, "currentPrediction": [], "newPrediction": rows}, handle)

        def params(values, at):
            path = os.path.join(folder, "bestParams_vikinglotto.json")
            with open(path, "w") as handle:
                json.dump(values, handle)
            when = datetime.fromisoformat(at).timestamp()
            os.utime(path, (when, when))

        def noted(store):
            note_breaks(base, store)
            return store["games"]

        # production's days around 22 Dec 11:00: keno's first ticket of the changed code is the one for 23 Dec,
        # EuroDreams' ticket for 24 Dec was made that morning before the change
        for day, made in ((20, "2026-12-21T07:14:47+00:00"), (21, "2026-12-22T07:37:26+00:00"), (22, "2026-12-23T07:56:21+00:00")):
            day_file("keno", date(2026, 12, day), made)
        day_file("eurodreams", date(2026, 12, 21), "2026-12-22T05:25:20+00:00")
        day_file("jokerplus", date(2026, 12, 22), "2026-12-23T06:22:28+00:00")
        day_file("vikinglotto", date(2026, 12, 16), "2026-12-17T09:23:35+00:00")
        empty = {g: _new_entry(None) for g in ("keno", "eurodreams", "jokerplus", "vikinglotto", "lotto")}
        got = noted({"version": VERSION, "games": copy.deepcopy(empty)})
        check(got["keno"]["methods"] == {dated_change["id"]: "2026-12-23"} and got["jokerplus"]["methods"] == {dated_change["id"]: "2026-12-23"}
              and "methods" not in got["eurodreams"] and "methods" not in got["vikinglotto"] and got["lotto"] == _new_entry(None),
              f"the change of 22 Dec by when the tickets were made: {got}")
        # the build goes live later than planned, on 29 Dec: keno by the vote rows' stamp, Joker+ (no vote rows) by a
        # deep-learning row's training record; its rebuilt days carry the stamp too and move nothing
        for day in range(23, 31):
            day_file("keno", date(2026, 12, day), f"2026-12-{day + 1:02d}T07:50:00+00:00", "vote" if day >= 28 else None)
            day_file("jokerplus", date(2026, 12, day), f"2026-12-{day + 1:02d}T06:20:00+00:00", "weights" if day >= 28 else None)
        for day in range(20, 26):
            day_file("keno", date(2026, 12, day), "2026-12-30T15:00:00+00:00", "vote")
        day_file("eurodreams", date(2026, 12, 24), "2026-12-25T05:25:00+00:00")
        day_file("eurodreams", date(2026, 12, 28), "2026-12-29T05:25:00+00:00", "vote")
        late = noted({"version": VERSION, "games": copy.deepcopy(got)})
        check(late["keno"]["methods"] == {dated_change["id"]: "2026-12-23", stamp_change["id"]: "2026-12-29"} == late["jokerplus"]["methods"]
              and late["eurodreams"]["methods"] == {dated_change["id"]: "2026-12-25", stamp_change["id"]: "2026-12-29"},
              f"a build that goes live on 29 Dec breaks on the first draw its tickets play, not on a planned date: {late}")
        check(series_break("keno", "Transformer Model", late["keno"]) == date(2026, 12, 29) and series_break("keno", "LaplaceMonteCarlo Model", late["keno"]) == date(2026, 12, 23)
              and series_break("keno", "LightGBM Model", late["keno"]) is None and series_break("keno", "OrderStatistics Baseline", late["keno"]) is None
              and series_break("jokerplus", "Chronos Model", late["jokerplus"]) == date(2026, 12, 29) and series_break("keno", "Chronos Model", late["keno"]) is None
              and series_break("jokerplus", "LSTM Base Model", late["jokerplus"]) is None and series_break("eurodreams", "XGBoostMultiLabel Model", late["eurodreams"]) == date(2026, 12, 29)
              and series_break("keno", "XGBoostMultiLabel Model", late["keno"]) is None,
              "each row's break is the latest change that names it; a row no change names has none")
        kept_once = copy.deepcopy(late)
        check(noted({"version": VERSION, "games": late}) == kept_once, "found once: the next run changes nothing")
        # the graph row's change (25 Dec 2026) is read from its own training record: a ticket of the old graph carries
        # one too, without a method, and never fires it, nor do the marks of the build before; the readers of the graph
        # row break with it, the rows that do not read it keep their record. Late December's tickets, live on 2 Jan
        by_mark = {c["mark"][0]: c for c in METHOD_CHANGES if c.get("mark")}
        graph_change, reader_change = by_mark["GNN Model"], by_mark["Transformer Model"]
        check("mark" in graph_change and all(graph_change["id"] not in late[g]["methods"] for g in ("keno", "jokerplus", "eurodreams")),
              f"the marks of the build before say nothing about the graph row: {late}")
        for game, days_of in (("pick3", range(27, 32)), ("crypto", range(27, 32))):
            for day in days_of:
                day_file(game, date(2026, 12, day), f"{'2027-01-01' if day == 31 else f'2026-12-{day + 1:02d}'}T0{'8' if game == 'pick3' else '0'}:20:00+00:00", "raw counts")
        before = noted({"version": VERSION, "games": {g: _new_entry(None) for g in ("pick3", "crypto")}})
        check(all(graph_change["id"] not in (before[g].get("methods") or {}) and stamp_change["id"] in before[g]["methods"] for g in before),
              f"a graph row's record without a method is the old code: {before}")
        day_file("pick3", date(2027, 1, 1), "2027-01-02T08:20:00+00:00", "graph")
        day_file("crypto", date(2027, 1, 1), "2027-01-02T00:20:00+00:00", "graph")
        day_file("pick3", date(2026, 12, 28), "2027-01-02T15:00:00+00:00", "graph")          # a day made again
        after = noted({"version": VERSION, "games": copy.deepcopy(before)})
        check(all(after[g]["methods"][graph_change["id"]] == "2027-01-02" for g in after), f"the first ticket of the new graph row: {after}")
        check(series_break("pick3", "GNN Model", after["pick3"]) == date(2027, 1, 2) == series_break("pick3", "RL Ticket Model", after["pick3"])
              and series_break("crypto", "SubsetEnsemble Model", after["crypto"]) == date(2027, 1, 2)
              and all(series_break("pick3", row, after["pick3"]) == _as_date(after["pick3"]["methods"][stamp_change["id"]]) for row in ("WeightedEnsemble Model", "MetaLearner Model", "TCN Base Model"))
              and all("GNN Model" in graph_change["rows"][kind] for kind in ("set", "pick3", "joker", "market")),
              f"the graph row and the rows that read it, on every kind of game; no other: {after}")
        # the Transformer row's change of the same date goes live later, on 6 Jan: its line reads its own row's record,
        # so the graph row's mark never fires it, nor does a record without a method, with an older one, or of the
        # memorise row. A break of the one moves none of the other; the rows that read both take the later
        reader_new = reader_change["mark"][1]
        for game, days_of, hour in (("pick3", (2, 3, 4), "08"), ("crypto", (2, 3, 4), "00"), ("euromillions", (1,), "05")):
            for day in days_of:
                day_file(game, date(2027, 1, day), f"2027-01-{day + 1:02d}T{hour}:20:00+00:00", "graph", reader={3: "2026-01-01", 4: None}.get(day, ""))
        path = os.path.join(base, "pick3", "2027-1-4.json")
        with open(path) as handle:
            only_memorise = json.load(handle)
        only_memorise["newPrediction"].append({"name": "Transformer Model · Memorise", "predictions": [[1, 2, 3]], "trainingRecord": {"runs": 1, "method": reader_new}})
        with open(path, "w") as handle:
            json.dump(only_memorise, handle)
        waits = noted({"version": VERSION, "games": {**copy.deepcopy(after), "euromillions": _new_entry(None)}})
        check(all(reader_change["id"] not in waits[g]["methods"] and graph_change["id"] in waits[g]["methods"] for g in ("pick3", "crypto", "euromillions")),
              f"no mark of the new reader yet: {waits}")
        for game, hour in (("pick3", "08"), ("crypto", "00"), ("euromillions", "05")):
            day_file(game, date(2027, 1, 5), f"2027-01-06T{hour}:20:00+00:00", "graph", reader=reader_new)
        day_file("pick3", date(2026, 12, 29), "2027-01-06T15:00:00+00:00", "graph", reader=reader_new)      # a day made again
        both = noted({"version": VERSION, "games": copy.deepcopy(waits)})
        check(all(both[g]["methods"] == {**waits[g]["methods"], reader_change["id"]: "2027-01-06"} for g in both), f"the first ticket of the new reader, the graph row's day unmoved: {both}")
        fresh_look = noted({"version": VERSION, "games": {g: _new_entry(None) for g in both}})
        check(all(fresh_look[g]["methods"] == both[g]["methods"] for g in both), f"both lines read in one run give the same two days: {fresh_look}")
        sixth = date(2027, 1, 6)
        check(all(series_break(g, row, both[g]) == sixth for g, rows in (
                  ("pick3", ("Transformer Model", "SubsetEnsemble Model", "RL Ticket Model")), ("crypto", ("Transformer Model", "SubsetEnsemble Model")),
                  ("euromillions", ("Transformer Model", "WeightedEnsemble Model", "SubsetEnsemble Model", "RL Ticket Model"))) for row in rows)
              and all(series_break(g, row, both[g]) == series_break(g, row, waits[g]) != sixth for g, rows in (
                  ("pick3", ("GNN Model", "WeightedEnsemble Model", "MetaLearner Model", "QuantumMetaLearner Model", "LSTM Base Model")),
                  ("crypto", ("GNN Model", "WeightedEnsemble Model", "RL Position Model")), ("euromillions", ("GNN Model", "MetaLearner Model", "TCN Base Model"))) for row in rows)
              and all("Transformer Model" in reader_change["rows"][kind] for kind in ("set", "pick3", "joker", "market")),
              f"the Transformer row and the rows that read it; no other: {both}")
        # the TCN row's change of the day after goes live on 9 Jan: neither mark above fires it, nor does a record of its
        # own without a method or with the Transformer's older date; the rows that read all three take the latest day
        tcn_change = by_mark["TCN Base Model"]
        for game, hour in (("pick3", "08"), ("crypto", "00"), ("euromillions", "05")):
            for day, method in ((6, ""), (7, reader_new)):
                day_file(game, date(2027, 1, day), f"2027-01-{day + 1:02d}T{hour}:20:00+00:00", "graph", reader=reader_new, tcn=method)
        still = noted({"version": VERSION, "games": copy.deepcopy(both)})
        check(still == both and all(tcn_change["id"] not in still[g]["methods"] for g in still), f"no mark of the new TCN yet: {still}")
        for game, hour in (("pick3", "08"), ("crypto", "00"), ("euromillions", "05")):
            day_file(game, date(2027, 1, 8), f"2027-01-09T{hour}:20:00+00:00", "graph", reader=reader_new, tcn=tcn_change["mark"][1])
        all_three = noted({"version": VERSION, "games": copy.deepcopy(both)})
        check(all(all_three[g]["methods"] == {**both[g]["methods"], tcn_change["id"]: "2027-01-09"} for g in both), f"the first ticket of the new TCN: {all_three}")
        ninth = date(2027, 1, 9)
        check(all({row for row in _DEEP + _VOTES + _READERS + _KERNEL if series_break(g, row, all_three[g]) == ninth} == rows for g, rows in (
                  ("pick3", {"TCN Base Model", "SubsetEnsemble Model", "RL Ticket Model"}), ("crypto", {"TCN Base Model", "SubsetEnsemble Model"}),
                  ("euromillions", {"TCN Base Model", "WeightedEnsemble Model", "SubsetEnsemble Model", "RL Ticket Model"})))
              and tcn_change["rows"] == {kind: tuple("TCN Base Model" if row == "Transformer Model" else row for row in rows) for kind, rows in reader_change["rows"].items()},
              f"the TCN row and the rows that read it; no other: {all_three}")
        # the build of 28 Dec 2026 goes live on 12 Jan: found by the vote rows' new date where the network did not run
        # (crypto), by the network's mark where there are no vote rows (Joker+), by neither the older date nor a mere
        # training record; the rows of the game's kind and those under the game's own name break, no other
        build = next(c for c in METHOD_CHANGES if c["id"] == "build of 28 Dec 2026")
        def unified(game, day, made, methods=None, mark=None):
            path = os.path.join(base, game, f"{day.year}-{day.month}-{day.day}.json")
            with open(path, "w") as handle:
                json.dump({"realResult": [1, 2, 3], "madeAt": made, "currentPrediction": [], "newPrediction":
                           ([{"name": "WeightedEnsemble Model", "predictions": [[1, 2, 3]], "methods": methods}] if methods else [])
                           + [{"name": "UnifiedLstmTcn Model", "predictions": [[1, 2, 3]], "trainingRecord": {"runs": 1, **({"method": mark} if mark else {})}}]}, handle)
        for day in (9, 10):
            unified("crypto", date(2027, 1, day), f"2027-01-{day + 1:02d}T00:20:00+00:00", methods="2026-12-22")
            unified("jokerplus", date(2027, 1, day), f"2027-01-{day + 1:02d}T06:20:00+00:00")
        early = noted({"version": VERSION, "games": {g: _new_entry(None) for g in ("crypto", "jokerplus")}})
        check(all(build["id"] not in early[g].get("methods", {}) for g in early), f"neither the older date nor a training record is the build of 28 Dec: {early}")
        unified("crypto", date(2027, 1, 11), "2027-01-12T00:20:00+00:00", methods=build["stamp"])
        unified("jokerplus", date(2027, 1, 11), "2027-01-12T06:20:00+00:00", mark=build["mark"][1])
        built = noted({"version": VERSION, "games": copy.deepcopy(early)})
        twelfth = "2027-01-12"
        check(all(built[g]["methods"][build["id"]] == twelfth for g in built), f"the vote rows' date or the network's mark: {built}")
        broke = lambda g, entry: {row for row in _DEEP + _MARKOV + _CHAIN + _VOTES + _READERS + _KERNEL + tuple(SERVED_ROWS) + ("LaplaceMonteCarlo Model", "GARCH Model")
                                  if series_break(g, row, entry) == date(2027, 1, 12)}
        only = {"methods": {build["id"]: twelfth}}
        networks = {"UnifiedLstmTcn Model", "UnifiedLstmGruTcn Model", "Autoencoder Model", "TCN Base Model", "Transformer Model", "GNN Model"}
        width, metas = {"QuantumMetaLearner Model", "QuantumVQC Model", "ClassicalSVM Model"}, {"MetaLearner Model", "MetaLearnerV2 Model"}
        check(broke("crypto", built["crypto"]) == broke("cryptoweek", only) == networks | width | metas | {"SubsetEnsemble Model", "Markov Model", "WeightedEnsemble Model", "RL Position Model"}
              and broke("shares", only) == broke("sharesweek", only) == networks | width | {"SubsetEnsemble Model"}
              and broke("cryptomonth", only) == networks | width | {"SubsetEnsemble Model", "LSTM Base Model", "LSTM Smoothed Model"}
              and broke("jokerplus", built["jokerplus"]) == networks | width | metas | {"SubsetEnsemble Model", "Markov Model"}
              and broke("pick3", only) == networks | width | {"SubsetEnsemble Model", "RL Ticket Model"}
              and broke("keno", only) == broke("lotto", only) == networks | width | metas | set(_VOTES) | {"RL Ticket Model", "HybridStatisticalModel", "XGBoost Model", "LightGBM Model", "CatBoost Model"},
              f"the build's rows on each kind of game: {built}")
        # a ticket rewritten after its draw closed is no live ticket, also on the newest day
        day_file("vikinglotto", date(2026, 12, 23), "2026-12-30T21:00:00+00:00", "vote")
        check("methods" not in noted({"version": VERSION, "games": {"vikinglotto": _new_entry(None)}})["vikinglotto"],
              "a newest day made after the next draw's close says nothing")
        # the boosting rows: the reset of a row's parameters breaks it at the first ticket made after the file was
        # written; the other rows, and keys no row reads there, do not
        os.remove(os.path.join(base, "vikinglotto", "2026-12-23.json"))
        old_values = {"catBoostEstimators": 100, "catBoostSubsample": 0.6, "catBoostTopK": 15, "lightGbmMaxdepth": 5, "catBoostSubsetMode": "top"}
        params(old_values, "2026-12-20T02:33:04+00:00")
        first_run = noted({"version": VERSION, "games": {"vikinglotto": dict(_new_entry(None), served=served_digests(folder, "vikinglotto")[0])}})["vikinglotto"]
        check("seriesBreaks" not in first_run and set(first_run["served"]) == set(SERVED_ROWS), f"nothing changed: no break: {first_run}")
        params({"catBoostEstimators": 100.0, "catBoostSubsample": 1.0, "catBoostTopK": 15, "lightGbmMaxdepth": 5}, "2026-12-29T10:00:00+00:00")
        waiting = noted({"version": VERSION, "games": {"vikinglotto": copy.deepcopy(first_run)}})["vikinglotto"]
        check(waiting == first_run, "changed, but the ticket that stands was made before: the old digest stays until there is a new one")
        day_file("vikinglotto", date(2026, 12, 23), "2026-12-24T09:20:00+00:00", "vote")
        day_file("vikinglotto", date(2026, 12, 30), "2026-12-31T09:20:00+00:00", "vote")
        reset = noted({"version": VERSION, "games": {"vikinglotto": copy.deepcopy(waiting)}})["vikinglotto"]
        check(reset["seriesBreaks"] == {"CatBoost Model": "2026-12-31"} and series_break("vikinglotto", "CatBoost Model", reset) == date(2026, 12, 31)
              and series_break("vikinglotto", "CatBoostMultiLabel Model", reset) is None and series_break("vikinglotto", "LightGBM Model", reset) is None
              and reset["served"]["CatBoost Model"] != first_run["served"]["CatBoost Model"],
              f"the reset row breaks at the draw its next ticket plays; a dropped key it does not read and the other rows do not: {reset}")
        # the first report after a reset made before it: compared with what production served on 23 Dec 2026
        started = noted({"version": VERSION, "games": {"vikinglotto": _new_entry(None)}})["vikinglotto"]
        check(started["seriesBreaks"].get("CatBoost Model") == "2026-12-31", f"no digest kept yet: read against SERVED_AT_START: {started}")
        # through the file: read_store notes, the follow-up of a changed row starts again, the text keeps the readings
        cut = {"checkedThrough": "2026-12-27", "freeze": None, "testFrom": None, "rules": RULES, "rows": {
            "Transformer Model": old_row(since="2026-11-01", flagDraws=55, verdictLength=MIN_VERDICT, attempt=1, alpha=VERDICT_ALPHA)}}
        write_store(base, {"version": VERSION, "games": {"keno": cut}})
        read_back = read_store(base)
        span = [date(2026, 11, 20) + timedelta(days=i) for i in range(41)]           # through 30 Dec
        play = [{"date": d, "result": twenty, "live": {"Transformer Model": {"ticket": twenty, "hits": 6}}} for d in span]
        pt, _, et = game_chance("keno", play, [{"name": "Transformer Model", "draws": 41}], 30, date(2026, 12, 31), stored=read_back["games"]["keno"])
        ft = pt["Transformer Model"]["fresh"]
        check(ft["freshFrom"] == "2026-12-29" and ft["draws"] == 2 and ft["setAside"] == 39 and ft["state"] == "running", f"the follow-up starts again on the new code's draws: {ft}")
        write_store(base, {"version": VERSION, "games": {"keno": et}})
        check(read_store(base)["games"]["keno"] == et and et["methods"][stamp_change["id"]] == "2026-12-29", "the file keeps what was read")
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    with open(os.path.join(root, "src", "VoteRows.py")) as handle:
        marks = {t.id: node.value.value for node in ast.parse(handle.read()).body if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
                 for t in node.targets if getattr(t, "id", None) in ("METHODS_KEY", "METHODS_SINCE")}
    check(marks == {"METHODS_KEY": "methods", "METHODS_SINCE": [c["stamp"] for c in METHOD_CHANGES if c.get("stamp")][-1]},
          f"the newest METHOD_CHANGES line with a stamp reads the one the vote rows carry (a new METHODS_SINCE needs a line): {marks}")
    for row, module, constant in (("GNN Model", "GNN.py", "GRAPH_METHOD"), ("Transformer Model", "TransformerModel.py", "READER_METHOD"), ("TCN Base Model", "TCN.py", "READER_METHOD"),
                                  ("UnifiedLstmTcn Model", "UnifiedLstmTcn.py", "READER_METHOD"),
                                  ("UnifiedLstmTcn Model", "UnifiedLstmGruTcn.py", "READER_METHOD"),    # one line, one date for the three
                                  ("UnifiedLstmTcn Model", "AutoencoderAnomaly.py", "READER_METHOD")):
        with open(os.path.join(root, "src", module)) as handle:
            method = [node.value.value for node in ast.parse(handle.read()).body if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == constant]
        check(method == [[c["mark"][1] for c in METHOD_CHANGES if c.get("mark", ("",))[0] == row][-1]],
              f"the newest line of the {row} reads the method src/{module} writes (a new {constant} needs a line): {method}")
    check(set(SERVED_AT_START) == {g for g in GAMES if kind_of(g) != "market"} and all(set(v) <= set(SERVED_ROWS) for v in SERVED_AT_START.values())
          and len({c["id"] for c in METHOD_CHANGES}) == len(METHOD_CHANGES) and all(set(c["rows"]) <= {"set", "pick3", "joker", "market"} | set(GAMES) for c in METHOD_CHANGES),
          "the change and parameter tables name known games and rows")

    # production's eurodreams line of 22 Dec 2026, as its file holds it: QuantumMetaLearner, followed since 1 Nov on a
    # 17-draw length, 15 new draws in, its method changed on production on 22 Dec (SERIES_BREAKS: the draws from 25 Dec)
    quantum = {"decidedOn": None, "flagDraws": 17, "flagMean": 1.2941, "flagNull": 0.9, "flagP": 0.03652, "mean": None, "null": None, "p": None,
               "since": "2026-11-01", "state": "running", "verdictAt": None, "verdictLength": 17}
    dreams_entry = {"checkedThrough": "2026-12-20", "freeze": "2026-09-27", "testFrom": "2026-09-27", "rows": {"QuantumMetaLearner Model": quantum}}
    dream_days = [d for d in (date(2026, 9, 3) + timedelta(days=i) for i in range(150)) if d.weekday() in (0, 3)]

    def dreams(until):
        return [{"date": d, "result": [1, 2, 3, 4, 5, 6], "live": {"QuantumMetaLearner Model": {"ticket": [1, 20, 21, 22, 23, 24], "hits": 1}}}
                for d in dream_days if d < until]
    dream_models = [{"name": "QuantumMetaLearner Model", "draws": len(dream_days)}]
    dream_length = verdict_length(row_pmf("eurodreams", range(1, 7), 6), VERDICT_ALPHA, max_verdict("eurodreams"))[0]
    pq, _, eq = game_chance("eurodreams", dreams(date(2026, 12, 23)), dream_models, 30, date(2026, 12, 23), stored=dreams_entry, freeze="2026-09-27")
    fq = pq["QuantumMetaLearner Model"]["fresh"]
    check(fq["state"] == "running" and fq["draws"] == 15 and fq["verdictLength"] == dream_length > MIN_VERDICT and fq["since"] == "2026-11-01" and fq["flagDraws"] == 17
          and "freshFrom" not in fq and pq["QuantumMetaLearner Model"]["seriesBreak"] == "2026-12-25",
          f"production's eurodreams lead loads: still running, on the power's length ({dream_length}) instead of 17: {fq}")
    pq2, _, eq2 = game_chance("eurodreams", dreams(date(2026, 12, 29)), dream_models, 30, date(2026, 12, 29), stored=eq, freeze="2026-09-27")
    fq2 = pq2["QuantumMetaLearner Model"]["fresh"]
    check(fq2["state"] == "running" and fq2["freshFrom"] == fq2["seriesBreak"] == "2026-12-25" and fq2["setAside"] == 16 and fq2["draws"] == 1 and fq2["last"] == "2026-12-28"
          and fq2["since"] == "2026-11-01" and fq2["flagDraws"] == 17 and fq2["verdictLength"] == dream_length,
          f"from 25 Dec its follow-up starts again on the changed method's draws: 16 set aside, the draw of 28 Dec the first: {fq2}")

    # a hit scale that changed (SERIES, pick3 on digits in place): what the entry held was flagged and judged on the
    # old scale - emptied and replayed once on the new one. 'Box' shares all three digits and has none in place,
    # 'Straight' has two in place for 30 draws.
    pick_days = [{"date": every_day[i], "result": [1, 2, 3],
                  "live": {"Box Model": {"ticket": [2, 3, 1], "hits": 0}, "Straight Model": {"ticket": [1, 2, 9] if i < 30 else [9, 9, 9], "hits": 2 if i < 30 else 0}}}
                 for i in range(60)]
    pick_models = [{"name": "Box Model", "draws": 60}, {"name": "Straight Model", "draws": 60}]
    pick_old = {"checkedThrough": "2026-02-22", "freeze": None, "testFrom": None, "rows": {
        "Box Model": old_row(state="not confirmed", verdictLength=41, verdictAt="2026-02-20", decidedOn="2026-02-21", p=0.4, mean=0.9, null=0.8, flagMean=3.0, flagNull=0.8)}}
    pp, sp, ep = game_chance("pick3", pick_days, pick_models, 10, every_day[60], stored=pick_old)
    check(ep["series"] == SERIES["pick3"] == sp["series"] and "Box Model" not in ep["rows"] and "fresh" not in pp["Box Model"] and pp["Box Model"]["null"] == 0.3
          and ep["rows"].get("Straight Model", {}).get("since") == "2026-01-11" and ep["rows"]["Straight Model"]["flagNull"] == 0.3
          and ep["rows"]["Straight Model"]["verdictLength"] == max_verdict("pick3") == MAX_VERDICT and ep["checkedThrough"] == sunday_on_or_before(every_day[60]).isoformat(),
          f"pick3: an entry of the shared-digits scale is emptied and its Sundays replayed on digits in place: {ep}")
    _, _, ep2 = game_chance("pick3", pick_days, pick_models, 10, every_day[60], stored=ep)
    check(ep2 == ep, "once: an entry already on the new scale is left alone")
    ppr, _, kept_p = game_chance("pick3", pick_days, pick_models, 10, every_day[60], stored=pick_old, persist=False)
    check(kept_p is pick_old and "series" not in pick_old and "fresh" not in ppr["Box Model"], "a read-only run shows no verdict of the old scale and keeps nothing")

    # the same for a market: the day dated on the flag's Sunday is fresh, never in the shuffled record that flagged it;
    # the verdict is the block p, with the forward p kept beside it
    seen = [[i % 10, (i * 3) % 10, (i * 7) % 10, (i + 5) % 10, (i * 9 + 1) % 10] for i in range(70)]
    market_days = [{"date": every_day[i], "result": seen[i], "live": {"Seer Model": {"ticket": seen[i], "hits": 5}}} for i in range(70)]
    pm, sm, em = game_chance("crypto", market_days, [{"name": "Seer Model", "draws": 70}], 10, every_day[70])
    seer_kept = em["rows"].get("Seer Model") or {}
    check(seer_kept.get("since") == "2026-01-11" and seer_kept.get("flagDraws") == 10 and seer_kept.get("verdictLength") == MIN_VERDICT
          and seer_kept.get("verdictAt") == "2026-03-03" and seer_kept.get("state") == "confirmed",
          f"a market's flag and verdict around the Sunday's own day, on {MIN_VERDICT} days: {seer_kept}")
    check(seer_kept.get("flagForwardP") is not None and seer_kept.get("forwardP") is not None and seer_kept.get("forwardDiff") > 0 and seer_kept.get("power") is not None
          and sm["forward"] == FORWARD and sm["forwardUnder"] == 1 and set(pm["Seer Model"]["forward"]) == {"diff", "p", "days", "seen", "unseen", "gap", "persistence"}
          and pm["Seer Model"]["forward"]["days"] == 69 and "_forward" not in pm["Seer Model"],
          f"a market row keeps the forward p beside the block p, at the flag and at the verdict: {seer_kept} {pm['Seer Model']['forward']}")

    # the file: sorted, one line per row, written only when it changes
    folder = tempfile.mkdtemp(prefix="rowchance-")
    try:
        store = {"version": VERSION, "games": {"lotto": entry5, "crypto": _new_entry(None)}}
        check(write_store(folder, store) and not write_store(folder, copy.deepcopy(store)), "written once, unchanged the second time")
        text = open(os.path.join(folder, FILE_NAME)).read()
        check(read_store(folder) == {**json.loads(text)} and json.loads(text)["games"]["lotto"] == entry5 and text.index('"crypto"') < text.index('"lotto"'),
              "the file reads back as written, games sorted")
        check(f'"rules": {RULES},' in text and '"series"' not in text and '"attempt": 1' in text and "digits in place" in json.loads(text)["rule"],
              "the file keeps the rules an entry is under, a series only where the game has one, each row's attempt")
        # a file as production wrote it before 22 Dec 2026 (no rules, no series, rows without an attempt) reads back whole
        with open(os.path.join(folder, FILE_NAME), "w") as handle:
            handle.write(store_text({"version": VERSION, "games": {"eurodreams": dreams_entry, "keno": old_entry}}))
        before = read_store(folder)
        check(before is not None and before["games"]["eurodreams"] == dreams_entry and before["games"]["keno"] == old_entry
              and '"rules"' not in open(os.path.join(folder, FILE_NAME)).read(),
              "an entry kept before 22 Dec 2026 is written and read back without the new keys")
        with open(os.path.join(folder, FILE_NAME), "w") as handle:
            handle.write('{"version": 1, "games": {"lo')
        check(read_store(folder) is None and read_store(os.path.join(folder, "none")) == {"version": VERSION, "games": {}},
              "a broken file reads None (nothing written over it), a missing one empty")
    finally:
        shutil.rmtree(folder, ignore_errors=True)

    # the report: a crypto game (stamped tickets, live by the day) and a lotto game in a folder that is no git checkout
    # (src/Liveness.py: "stamp only" - the tests run, nothing is stored for it)
    repo = tempfile.mkdtemp(prefix="rowchance-report-")
    try:
        database = os.path.join(repo, "data", "database")
        os.makedirs(os.path.join(database, "crypto"))
        os.makedirs(os.path.join(database, "lotto"))
        start = date(2026, 8, 30)
        outcomes = [[rng.randrange(10) for _ in range(5)] for _ in range(40)]
        for i in range(40):
            d = start + timedelta(days=i)
            ticket = outcomes[i] if i % 3 else [0, 0, 0, 0, 0]   # Seer knows two days in three
            made = datetime(d.year, d.month, d.day, 8, 0).isoformat() + "+00:00"   # the next day's ticket, out before its close
            with open(os.path.join(database, "crypto", f"{d.year}-{d.month}-{d.day}.json"), "w") as handle:
                json.dump({"realResult": outcomes[i], "madeAt": made,
                           "currentPrediction": [{"name": "Seer Model", "predictions": [ticket]}, {"name": "Flat Model", "predictions": [[4, 4, 5, 3, 5]]}],
                           "newPrediction": [{"name": "Seer Model", "predictions": [[0] * 5]}, {"name": "Flat Model", "predictions": [[4, 4, 5, 3, 5]]}]}, handle)
        for i, d in enumerate(draws[:20]):
            made = (datetime(d.year, d.month, d.day, 21, 0) - timedelta(days=3)).isoformat() + "+00:00"
            with open(os.path.join(database, "lotto", f"{d.year}-{d.month}-{d.day}.json"), "w") as handle:
                json.dump({"realResult": [1, 2, 3, 4, 5, 6, 7], "madeAt": made,
                           "currentPrediction": [{"name": "A Model", "predictions": [[1, 2, 3, 40, 41, 42]]}],
                           "newPrediction": [{"name": "A Model", "predictions": [[1, 2, 3, 40, 41, 42]]}]}, handle)

        # pick3 in the report (22 Dec 2026): avg_hits and best_hits are digits in place, the distinct digits shared
        # stand beside them under their own name, and the row test reads the in-place count against 0.3 a draw.
        # 'Box' holds the drawn digits in another order every day, 'Straight' two of them in place.
        os.makedirs(os.path.join(database, "pick3"))
        for i in range(12):
            d = start + timedelta(days=i)
            made = (datetime(d.year, d.month, d.day, 8, 0) - timedelta(days=1)).isoformat() + "+00:00"
            rows = [{"name": "Box Model", "predictions": [[3, 1, 2]]}, {"name": "Straight Model", "predictions": [[1, 2, 9]]}]
            with open(os.path.join(database, "pick3", f"{d.year}-{d.month}-{d.day}.json"), "w") as handle:
                json.dump({"realResult": [1, 2, 3], "madeAt": made, "currentPrediction": rows, "newPrediction": rows}, handle)

        def report():
            with contextlib.redirect_stdout(io.StringIO()):
                return Helpers().generate_model_performance_report(database, combinationShuffles=0)

        first = report()
        pick_rows = {m["name"]: m for m in first["games"]["pick3"]["models"]}
        box, straight = pick_rows["Box Model"], pick_rows["Straight Model"]
        check((box["avg_hits"], box["best_hits"], box["avg_digits_shared"]) == (0.0, 0, 3.0)
              and (straight["avg_hits"], straight["best_hits"], straight["avg_digits_shared"]) == (2.0, 2, 2.0),
              f"the report scores pick3 on digits in place, the shared digits apart: {box['avg_hits']}/{box.get('avg_digits_shared')} {straight['avg_hits']}/{straight.get('avg_digits_shared')}")
        check(first["games"]["pick3"]["chance"].get("series") == SERIES["pick3"]
              and all(m["chance"]["null"] == 0.3 and m["chance"]["mean"] == m["avg_hits"] for m in (box, straight) if m.get("chance", {}).get("draws")),
              f"and its row test reads that count against 0.3 a draw: {box.get('chance')} {first['games']['pick3'].get('chance')}")
        check(all("avg_digits_shared" not in m for g in ("crypto", "lotto") for m in first["games"][g]["models"]), "no other game carries a shared-digits column")
        crypto = first["games"]["crypto"]
        seer = next(m for m in crypto["models"] if m["name"] == "Seer Model")
        flat = next(m for m in crypto["models"] if m["name"] == "Flat Model")
        check(crypto["chance"]["method"] == "permutation" and crypto["chance"]["block"] == BLOCK and crypto["chance"]["stored"] == "written",
              f"crypto: the block permutation, stored: {crypto.get('chance')}")
        check(seer["chance"]["draws"] == seer["live_draws"] and seer["chance"]["notLive"] == seer["draws"] - seer["live_draws"]
              and seer["chance"]["p"] < 0.001 and flat["chance"]["p"] == 1.0 and seer["chance"]["fresh"]["since"],
              f"a row's live draws as the report counts them; the seer passes and is followed, the flat row cannot: {seer['chance']} {flat['chance']}")
        lotto = first["games"]["lotto"]
        check(lotto["liveness"]["checked"] == "stamp only" and lotto["chance"]["stored"] == "read only: liveness judged without git" and lotto["models"][0]["chance"]["draws"] >= 10,
              f"lotto judged by stamps alone: tested, nothing stored: {lotto.get('chance')}")
        kept_text = open(os.path.join(database, FILE_NAME)).read()
        check(json.loads(kept_text)["games"].get("crypto", {}).get("rows", {}).get("Seer Model") and "lotto" not in json.loads(kept_text)["games"],
              "the file keeps crypto's followed row and nothing of the stamp-only lotto")
        mtime = os.stat(os.path.join(database, FILE_NAME)).st_mtime_ns
        second = report()
        check(open(os.path.join(database, FILE_NAME)).read() == kept_text and os.stat(os.path.join(database, FILE_NAME)).st_mtime_ns == mtime
              and second["games"]["crypto"]["chance"] == crypto["chance"],
              "a rerun with no new draw: the file untouched, the same figures")
        # a failure in the tests costs the fields, never the report
        import importlib
        module = importlib.import_module("src.RowChance")   # the module the report imports (this file runs as __main__)
        kept_function = module.game_chance
        module.game_chance = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom"))
        try:
            failed = report()
        finally:
            module.game_chance = kept_function
        check("chance" not in failed["games"]["crypto"] and all("chance" not in m for m in failed["games"]["crypto"]["models"])
              and failed["games"]["crypto"]["bestModel"] and open(os.path.join(database, FILE_NAME)).read() == kept_text,
              "a test that raises: no chance fields, the report and the file as they were")
        # a file caught broken is never written over: the tests run, nothing is kept, the page says why
        with open(os.path.join(database, FILE_NAME), "w") as handle:
            handle.write('{"version": 1, "games": {"cry')
        broken_run = report()
        check(open(os.path.join(database, FILE_NAME)).read() == '{"version": 1, "games": {"cry'
              and broken_run["games"]["crypto"]["chance"]["stored"] == f"read only: {FILE_NAME} could not be read"
              and broken_run["games"]["crypto"]["chance"]["family"] == crypto["chance"]["family"],
              f"an unreadable {FILE_NAME}: tested, nothing written over it, said why")
    finally:
        shutil.rmtree(repo, ignore_errors=True)

    if failures:
        print("RowChance self-check FAILED:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("RowChance self-check passed")


if __name__ == "__main__":
    _self_check()
