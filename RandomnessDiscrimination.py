#!/usr/bin/env python3
"""
Q2 randomness discrimination (README roadmap item 6 and "Randomness-
discrimination experiment"): can any classifier tell real draw windows from
correctly simulated fair ones?

  Class 1 = real historical draws
  Class 0 = synthetic draws generated under the game's rules

This is the phase that speaks directly to the research question. A classifier
that reliably separates the two has found a way in which the real process is
not the fair process - though NOT necessarily a predictable one, and not
necessarily anything about the draw at all (see the interpretation list
below). A classifier stuck at chance is the honest negative result.

WHY THERE ARE THREE COMPARISONS, not one. A single number - "AUC 0.55 on the
holdout" - cannot be read, because this pipeline has a noise floor of its own
and because "different from synthetic" has many boring causes. So every run
measures all three, through the identical feature builder, split and model
suite:

  real vs synthetic       the question.
  synthetic vs synthetic  the NULL BAND: two independent fair histories,
                          where the true answer is provably 0.5. Whatever
                          this scores is what the pipeline scores on nothing,
                          and the real comparison has to beat it to mean
                          anything at all.
  shuffled vs synthetic   the MARGINALS control: the real draws reordered, so
                          every frequency and co-occurrence survives and only
                          time order is destroyed. If this separates as well
                          as the real comparison, the classifier is reading
                          marginals or rules - not next-draw dependence.
                          For a market game, since 26 Oct 2026, the returns
                          are reordered and their bins re-cut causally, so
                          the bin frequencies move a little (total variation
                          0.006-0.035 over this script's window): the series
                          breaks there (src/ControlHistories.py). Since
                          28 Dec 2026 they are reordered on either side of
                          the first held-out draw, never across it: a drift
                          of the bin mix between the two parts then counts
                          as a marginal, as it does on the real side.

Interpretation, from the README's own list: performance above chance can come
from historical rule changes, changed number ranges, sorted-versus-drawn
order, missing or duplicated records, preprocessing artifacts, schedule
changes, or simply an incorrect synthetic generator - all before any claim
about the draw itself. The default window therefore covers only the most
recent draws (--draws), where the rules have not changed; widen it and you
are measuring the rule history as much as the randomness.

The verdict (compute_verdict, version 2 since 27 Oct 2026) says "too few
draws" under controlRules.json's few_windows held-out windows - decided by the
history before any classifier runs - and otherwise holds the real comparison
against a bound from the null's and the shuffled control's own seeds that
widens by itself when the seeds are few, so give a hand run its 20 seeds too:

  python3 RandomnessDiscrimination.py -g lotto -w 10 -n 20

WHAT "WITHIN" IS WORTH (22 Dec 2026, pipeline 2 and verdict version 4). Until
then a window was its per-number counts and nothing else, so the order of the
draws inside it was invisible: a history in which one draw in five kept two
numbers of the draw before read "within" (best-of-suite AUC 0.61-0.63 under a
bound of 0.68) while counting those repeats directly gave z = 9 to 12. Since
then
  - a window also carries its repeats from the draw one, two and three back
    (window_features), so serial dependence between neighbouring draws is in
    the table the classifiers read;
  - the training windows that share a draw with a held-out window are left
    out of the fit (chronological_split, purge);
  - a seed is read on its best |AUC - 0.5|, written as 0.5 + |AUC - 0.5|: a
    suite that separates the classes the wrong way round has separated them;
  - the power rule is said in independent windows (windows at stride 1 share
    all but one draw: 250 held-out windows of 10 draws are 25 independent
    ones, both classes together);
  - a PLANTED POSITIVE CONTROL goes through the same feature builder, split,
    suite and verdict (planted_record): a fair history with a known frequency
    bias or a known serial dependence planted in it, which Q2 must see. The
    smallest planted bias it sees in 80% of the planted histories, per game
    shape, is measured by power_table and kept in SMALLEST_DETECTED - what a
    "within" rules out, and all it rules out.
Q2 stays the omnibus check. The exact direct tests on the same draws (number
counts, repeats from the previous draw, gaps, pairs, per-slot counts, lag-1
transitions) are the next research build for the lottery games; their results
will sit beside Q2's in the record (direct_tests).

THE MARKET GAMES since 28 Dec 2026 (pipeline 3, verdict version 5). The bound
of the shuffled control was mean + k sd on a score that stops at 1.0: on
crypto it stood at 1.0088, so no data could have read "above" and the label
was the bound's, not the days'. The bounds are now worked out on the logit of
the score, and a bound no score can pass reads "cannot be decided" (for every
game). "Above band, not shuffled" says that the real days are not clearly
above the same days reordered; it does NOT say that their order carries
nothing. What a market is known to have - large and small moves in clusters -
is tested directly beside it (size_cluster_test).

THE LOTTERY GAMES since 29 Dec 2026 (pipeline 3, verdict version 6). The two
quantum models encode at 0.2 instead of 1.0, as they do on the markets and in
the served rows; the verdict is version 4's rule, number for number. On their
own they see weaker plants there (the kernel a frequency bias of 1.75 on Lotto
and Pick3, 2.5 at 1.0). The verdict does not gain by it: the five classical
models see more than either, and the two now spread more on fair draws, which
lifts the null bound (SMALLEST_DETECTED).
"""

import argparse
import json
import math
import os
import statistics
import sys
import time
from datetime import datetime
from functools import partial

import numpy as np
from scipy.stats import norm, t as student_t
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.ControlHistories import control_draws, main_numbers, CONTROL_ROOT, control_seed, repetitions_for, synthetic_row
from src.Helpers import Helpers
from src.QuantumModels import fit_quantum_kernel, fit_quantum_vqc
from HyperoptStatistics import GAME_CONFIG, is_running, create_lock, remove_lock

helpers = Helpers()
RESULT_DIR = os.path.join(CONTROL_ROOT, "discrimination")
# Q2's power rule, one number shared with the server: controlRules.json at the repository root, which controls.js
# reads too (27 Oct 2026). Until then it lived twice - here as a 0.8 ceiling on the null band, in admin.js as 250
# test windows - and the two disagreed. The file is tracked, so a missing one fails here, loudly.
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "controlRules.json")) as _rules:
    Q2_RULES = json.load(_rules)["q2"]
FEW_WINDOWS = int(Q2_RULES["few_windows"])
# The record's pipeline (22 Dec 2026): 2 = order-aware window features and the purge at the split; a record without the
# field is pipeline 1 (per-number counts only, the first window - 1 held-out windows per class sharing draws with the
# training windows). --reanalyze re-reads an old record's AUCs under the current verdict rule and leaves its pipeline 1.
# 3 = the two quantum models at QUANTUM_SCALE 0.2 (1.0 before); for the market games also the shuffled control reordered
# on either side of the first held-out draw (ControlHistories.control_market, split). The markets are on it since
# 2026-12-28, the lottery games since 2026-12-29. A record of pipeline 3 is not compared with an older one.
PIPELINE_VERSION = 3
# The quantum models' encoding scale, passed explicitly so that a change of the served default never moves this
# experiment unseen. 0.2 is the value decided for the served rows on 2026-12-28; every pipeline-2 record ran at 1.0.
QUANTUM_SCALE = 0.2
# The share of the windows held out: the newest quarter, for both classes
HOLDOUT = 0.25
# The draws back a window's repeats are counted over: the draw before, two back, three back
ORDER_LAGS = 3


# --- features ----------------------------------------------------------------
def window_features(game, draws, window):
    """
    One row per window of `window` consecutive draws, at stride 1.

    Set games: how often each number came up in the window (multi-hot counts
    over the game's range, divided by the window length). Positional games:
    the same per slot, so digit order survives - a pick3 window is three
    ten-bin histograms, not one.

    These are deliberately the plainest features that can express what people
    look for in draw histories - hot and cold numbers, repeats, coverage. A
    fair process makes them fluctuate; only a biased one makes them
    fluctuate differently from a simulated fair process.

    Then the ORDER of the draws inside the window (22 Dec 2026), which the
    counts cannot see: for each of the ORDER_LAGS lags k, the repeats from
    the draw k back, averaged over the window's draw pairs (window - k of
    them). Set games: the share of a draw's numbers that were in the draw k
    back, one column per lag. Positional games: per slot, the share of draws
    with the same value in that slot as the draw k back, one column per lag
    and slot. The count columns come first and are what they always were.
    """
    cfg = GAME_CONFIG[game]
    values = main_numbers(game, draws)
    positional = helpers.is_positional_game(game)
    low, high = cfg["min"], cfg["max"]
    span = high - low + 1

    rows = []
    for start in range(0, len(values) - window + 1):
        chunk = values[start:start + window]
        if positional:
            counts = np.zeros((cfg["draw_size"], span), dtype=float)
            for draw in chunk:
                for position, value in enumerate(draw):
                    counts[position][int(value) - low] += 1
            rows.append((counts / window).ravel())
        else:
            counts = np.zeros(span, dtype=float)
            for draw in chunk:
                for value in draw:
                    counts[int(value) - low] += 1
            rows.append(counts / window)
    counts = np.asarray(rows, dtype=float)
    if not len(counts):
        return counts
    return np.concatenate([counts, order_features(values, window, positional)], axis=1)


def order_features(values, window, positional):
    """
    The order-aware columns of window_features: one row per window, the repeats from the draw k back for k = 1 ..
    ORDER_LAGS, averaged over the draw pairs that lie inside the window (none when the window is not longer than
    the lag: the column is 0 then). Set games: len(a & b) / draw size, one column per lag (fair lotto: 6/45 = 0.133).
    Positional games: the same value in the same slot, one column per lag and slot (fair: 1 / the slot's range).
    """
    draws = [[int(value) for value in draw] for draw in values]
    total = len(draws)
    width = len(draws[0]) if (positional and draws) else 1
    as_sets = None if positional else [set(draw) for draw in draws]
    columns = []
    for lag in range(1, ORDER_LAGS + 1):
        # repeats[t] = draw t against draw t - lag (rows 0 .. lag - 1 have no such draw and are never read)
        repeats = np.zeros((total, width), dtype=float)
        for t in range(lag, total):
            if positional:
                repeats[t] = [float(a == b) for a, b in zip(draws[t], draws[t - lag])]
            else:
                repeats[t, 0] = len(as_sets[t] & as_sets[t - lag]) / max(1, len(draws[t]))
        running = np.concatenate([np.zeros((1, width)), np.cumsum(repeats, axis=0)])
        pairs = window - lag
        block = np.zeros((total - window + 1, width), dtype=float)
        if pairs > 0:
            # the window starting at s reads draws s + lag .. s + window - 1 against their own draw `lag` back
            starts = np.arange(total - window + 1)
            block = (running[starts + window] - running[starts + lag]) / pairs
        columns.append(block)
    return np.concatenate(columns, axis=1)


def dataset_of(game, window, positive_draws, negative_draws):
    """
    (X, y, order) for two histories in memory - class 1 and class 0 - with the windows of both classes in the same
    chronological order, so a chronological split cuts both at the same point in time. What dataset() builds from
    the control histories and the planted positive control (planted_record) from its own.
    """
    x_positive = window_features(game, positive_draws, window)
    x_negative = window_features(game, negative_draws, window)
    size = min(len(x_positive), len(x_negative))
    x_positive, x_negative = x_positive[-size:], x_negative[-size:]
    X = np.concatenate([x_positive, x_negative])
    y = np.concatenate([np.ones(size), np.zeros(size)])
    order = np.concatenate([np.arange(size), np.arange(size)])   # window index in time
    return X, y, order


def dataset(game, window, positive, negative, draws_kept):
    """
    (X, y) for one comparison, with the windows of both classes in the same
    chronological order - so a chronological split cuts both at the same
    point in time, not at an arbitrary place in one of them.
    """
    def history(kind, seed):
        # draws_kept goes INTO control_draws, not after it: see the note in
        # src/ControlHistories.control_draws - shuffling the whole history
        # and then taking its tail samples every era the game ever had, which
        # silently breaks the one property the shuffled control must keep.
        # a market's shuffled control is reordered inside the training part and inside the held-out part (2026-12-28)
        parts = (lambda count: first_heldout_draw(count, window)) if kind == "shuffled" and helpers.is_market_game(game) else None
        _, all_draws = control_draws(game, kind, seed, recent=draws_kept, split=parts)
        return all_draws

    return dataset_of(game, window, history(*positive), history(*negative))


def first_heldout_draw(draws, window, holdout=HOLDOUT):
    """The index of the first draw a held-out window reads, of `draws` draws cut in windows of `window` (chronological_split's cut): 743 of 1000 at window 10."""
    return int((draws - window) * (1 - holdout)) + 1


def chronological_split(X, y, order, holdout=HOLDOUT, purge=0):
    """
    The newest `holdout` of the windows are the test set, for both classes.

    purge: the newest that many training windows of each class are left out of the fit. Windows are cut at stride
    1, so the last window - 1 training windows share draws with the first held-out ones; the experiment passes
    purge = window - 1 (22 Dec 2026, compare), after which no fitted window holds a draw that a scored window
    holds. The purge is taken from the training side: the held-out windows are the scarce ones and all stay scored.
    Until then the first 9 held-out windows per class at window 10 were partly training data - on the null side as
    much as on the real one, so it widened the band rather than tilting the verdict.
    """
    cut = int(max(order) * (1 - holdout))
    train = order <= cut - int(purge)
    test = order > cut
    return X[train], y[train], X[test], y[test]


def split_shape(order, window, features, holdout=HOLDOUT):
    """
    The record's shape for one comparison. windows_train: the training side of the cut, both classes together, as
    it always was (the admin pages work the draws a record used out of windows_train + windows_test); windows_purged
    of them - the newest window - 1 per class - are not fitted and windows_fitted are. windows_test: the held-out
    windows, both classes, every one scored. independent_windows_test: the same held-out draws in windows that
    share no draw - windows_test / window, what the power rule is said in.
    """
    cut = int(max(order) * (1 - holdout))
    purge = max(0, int(window) - 1)
    train, fitted, test = int(np.sum(order <= cut)), int(np.sum(order <= cut - purge)), int(np.sum(order > cut))
    return {"windows_train": train, "windows_test": test, "features": int(features),
            "windows_purged": train - fitted, "windows_fitted": fitted,
            "independent_windows_test": round(test / max(1, int(window)), 1)}


# --- the model suite ----------------------------------------------------------
def classifiers(skip_quantum=False, seed=0, quantum_scale=QUANTUM_SCALE):
    suite = {
        "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        # scored on its decision function (21 Dec 2026, score_of): libsvm's probability=True Platt fit (internal CV over
        # shuffled rows) and pairwise coupling can flatten or invert the SVM's own ranking, the meta-learner rows' fault
        "rbf_svm": lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=seed)),
        "random_forest": lambda: RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1),
        "gradient_boosting": lambda: GradientBoostingClassifier(random_state=seed),
        "small_nn": lambda: make_pipeline(StandardScaler(),
                                          MLPClassifier(hidden_layer_sizes=(32,), max_iter=800, random_state=seed)),
    }
    if not skip_quantum:
        # The same two quantum variants the meta-learner rows use
        # (src/QuantumModels.py), on their defaults but for the encoding
        # scale, which the pipeline fixes (QUANTUM_SCALE, 2026-12-28): this
        # is a comparison of families, not a tuning contest - and tuning the
        # suite on the question it is meant to answer is how a null result
        # turns into a false positive.
        suite["quantum_kernel"] = lambda: _Factory(partial(fit_quantum_kernel, params={"quantumKernel_encodingScale": quantum_scale}))
        suite["quantum_vqc"] = lambda: _Factory(partial(fit_quantum_vqc, params={"quantumVqc_encodingScale": quantum_scale}))
    return suite


class _Factory:
    """Adapts QuantumModels' fit_X(X, y) factories to the fit/predict_proba shape."""

    def __init__(self, factory):
        self._factory = factory
        self._model = None

    def fit(self, X, y):
        self._model = self._factory(X, y)
        return self

    def predict_proba(self, X):
        return self._model.predict_proba(X)


def score_of(model, X):
    """
    (the score a model's AUC is read on, its class-1 predictions). A model without predict_proba (the rbf_svm,
    21 Dec 2026: no libsvm Platt probability) is read on its decision function, class 1 above zero (SVC.predict's
    rule); every other model on predict_proba[:, 1], class 1 at 0.5 or above, as before.
    """
    if not hasattr(model, "predict_proba") and hasattr(model, "decision_function"):
        decision = np.asarray(model.decision_function(X), dtype=float).ravel()
        return decision, (decision > 0).astype(int)
    probabilities = model.predict_proba(X)[:, 1]
    return probabilities, (probabilities >= 0.5).astype(int)


def score(model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    ranking, predictions = score_of(model, X_test)
    return {"auc": float(roc_auc_score(y_test, ranking)),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions))}


# --- one comparison -----------------------------------------------------------
COMPARISONS = {
    # name: (positive class, negative class) - the seed offsets keep the two
    # sides independent where both are generated.
    "real_vs_synthetic": (("real", 0), ("synthetic", 0)),
    "synthetic_vs_synthetic": (("synthetic", 1000), ("synthetic", 0)),
    "shuffled_vs_synthetic": (("shuffled", 0), ("synthetic", 0)),
}


def run_comparison(game, name, window, seed, draws_kept, skip_quantum):
    positive, negative = COMPARISONS[name]
    # The seed varies the GENERATED side only - the real history is the one
    # that exists, so repetitions measure how much the answer moves with the
    # synthetic draw, which is the only randomness this experiment has.
    positive = (positive[0], positive[1] + seed)
    negative = (negative[0], negative[1] + seed)
    X, y, order = dataset(game, window, positive, negative, draws_kept)
    return compare(X, y, order, window, seed, skip_quantum)


def compare(X, y, order, window, seed, skip_quantum, quantum_scale=QUANTUM_SCALE):
    """
    One comparison on a table already built: the chronological split with its purge, the suite, each model's
    score. (results per classifier, the shape). The one path for the control histories (run_comparison) and the
    planted positive control (planted_record).
    """
    X_train, y_train, X_test, y_test = chronological_split(X, y, order, purge=max(0, int(window) - 1))
    results = {}
    for label, build in classifiers(skip_quantum, seed, quantum_scale).items():
        started = time.time()
        try:
            results[label] = score(build(), X_train, y_train, X_test, y_test)
            results[label]["seconds"] = round(time.time() - started, 1)
        except Exception as exc:
            results[label] = {"error": f"{type(exc).__name__}: {exc}"}
    return results, split_shape(order, window, X.shape[1])


# --- the verdict --------------------------------------------------------------
# Version 2 (27 Oct 2026; the Sunday run of 1 Nov 2026 is the first under it). Version 1 read "above" when the real
# mean cleared the null mean + 2 sd of three seeds (five for the markets) and the bare shuffled mean, and "too few
# draws" when that threshold reached 0.8. On the same histories 6 of 11 labels changed between 18 and 25 Oct 2026:
# the 2 sd of three seeds is itself a coin toss (lotto's 3-seed thresholds came out 0.570, 0.572 and 0.751, against
# 0.673 +/- 0.019 from 20 seeds), the seven fair lottery games between them read "above" about once every two weeks,
# and "too few draws" flipped with the seeds (eurodreams, the two week games). Version 2:
#   too few draws  fewer held-out windows than FEW_WINDOWS (controlRules.json). A property of the history's length,
#                  --draws and --window, fixed before any classifier runs, never by an AUC; the short games still run
#                  at the full seed count, so their numbers stay on the page.
#   null band      the real mean above the one-sided BAND_COVERAGE prediction bound for ONE further fair run, from the
#                  n null seeds: null mean + band_factor(n) x null sd. The bound widens by itself when the seeds are
#                  few (k 5.23 at 3, 2.43 at 10, 2.19 at 20), so a hand run on three seeds can no longer produce the
#                  18 Oct lotto label. The real MEAN is held against a single-run bound on purpose: the real history
#                  is the one that exists, and averaging seeds removes only the synthetic side's noise, never the part
#                  of a run's variance that belongs to the history itself (3-44% on the 26 Oct grid, wide intervals).
#   shuffled       the same bound on the shuffled control's own seeds: real mean > shuffled mean + band_factor(n) x
#                  shuffled sd. Symmetric with the null leg and as conservative. A paired t by seed was measured and
#                  left out: it leaves out the real ordering's own place among its reorderings, so as a test of time
#                  order it is anti-conservative, and for the markets (crypto clears the null band by 0.3 every week)
#                  it would have been the only gate.
#   failed         a suite that scored fewer than 2 seeds has no spread, so there is no bound: every number None, both
#                  flags False, and the status says "failed" - a broken run never reads as a clean "within".
# Measured on the 26 Oct 2026 scratch pools (40 seeds per lottery game, 20 per market game, the market shuffled
# control re-cut as on 26 Oct), 4,000 resampled weeks of 20 seeds: no false "above" on the lottery games, 0.06 label
# changes a week over the 11 games (all of them shares, a genuine borderline case), crypto "above" in 99.7%.
BAND_COVERAGE = float(norm.cdf(2.0))   # 0.97725: the one-sided coverage "+ 2 sd" stood for, now made exact
# Version 4 (22 Dec 2026, with pipeline 2; the first Sunday run after its deployment is the first under it). A SERIES
# BREAK: no number of a version-4 record is comparable with a version-3 one, for the lottery and the market games.
#   the metric     a seed's best |AUC - 0.5| over the suite, written as 0.5 + |AUC - 0.5| (folded_auc), where it was
#                  the best AUC. A suite that ranks the held-out windows the wrong way round has told the classes
#                  apart as surely as one that ranks them right, and the best-of-suite maximum could not show it
#                  (pick3 and vikinglotto averaged 0.47 per classifier on 20 Dec 2026 - as their shuffled controls
#                  did, so no label changes on that alone). The null and the shuffled control are folded the same
#                  way, so the bounds stay like with like; every mean moves up a little (seeds_inverted says how
#                  many seeds' best was an inverted one).
#   the windows    the power rule is unchanged in what it decides - under few_windows held-out windows at stride 1,
#                  both classes together - and is now also said in the windows that share no draw
#                  (independent_windows_test, few_independent_windows: windows / window length; 250 are 25 at window
#                  10, about 12 per class). "250 test windows" read as far more evidence than it is.
#   the pipeline   the record's pipeline (PIPELINE_VERSION) and, for a game shape power_table has measured at the
#                  record's window and draws, the smallest planted bias this experiment sees (smallest_detected).
VERDICT_VERSION = 4
# Version 5 (2026-12-28), for the market games' pipeline-3 records only - a SERIES BREAK for them; every older market
# record is read by version 4, unchanged but for the status below:
#   the scale      both bounds and all three means on the logit of the seeds' scores, given back as AUCs. A score that
#                  stops at 1 has no normal bound near its end: crypto's shuffled seeds, 0.827 +/- 0.060, gave
#                  1.0088. A seed's score is clipped at SCORE_TOP first, or a single 1.0 would carry the mean and the
#                  spread: the held-out side holds about 25 windows a class that share no draw, so a step of its AUC
#                  is 1/625 and half of one 0.0008.
# For every version since that day: a bound at or above the highest score there is cannot be passed by any data. A
# record held against one reads "cannot be decided" - never "not shuffled", which would be the bound's answer. A real
# mean inside a null band that could have been passed still reads "within".
MARKET_VERDICT_VERSION = 5
# Version 6 (2026-12-29), for the lottery games' pipeline-3 records only: version 4's rule unchanged, on scores of a suite
# whose quantum models encode at 0.2. Its own number because it is a SERIES BREAK: the pages end a run of weeks where
# the version changes. An older lottery record is read by version 4.
LOTTERY_VERDICT_VERSION = 6
SCORE_TOP = 1 - 1e-3
# The margin on the shuffled control's bound (version 3, 22 Nov 2026). The bound is worked out from 20 shuffled seeds
# and moves from run to run by about its own standard error: crypto's real mean stood at 0.951-0.953 for three weeks
# while its bound moved 0.943 -> 0.929 -> 0.957, and the label went above -> above -> not shuffled on that alone.
# "Above the shuffled control" now means past the bound by this many of the bound's standard errors.
SHUFFLED_MARGIN_SE = 2.0
STATUSES = ("above", "above band, not shuffled", "within", "cannot be decided", "too few draws", "failed")


def folded_auc(auc):
    """0.5 + |AUC - 0.5|: how far a model's ranking of the held-out windows is from chance, whichever way round."""
    return 0.5 + abs(float(auc) - 0.5)


def logit(score):
    """A folded score (0.5 to 1) on the logit scale, clipped at SCORE_TOP: 0 at chance, 6.9 at the top."""
    clipped = min(float(score), SCORE_TOP)
    return math.log(clipped / (1 - clipped))


def from_logit(value):
    return 1 / (1 + math.exp(-value))


def band_factor(n):
    """
    k in "mean + k sd" over n runs: the one-sided BAND_COVERAGE prediction bound for one further run, a t quantile
    with n - 1 degrees of freedom widened by sqrt(1 + 1/n) for the uncertainty of the mean (5.227 at 3 runs, 2.433
    at 10, 2.193 at 20). None under 2 runs: one run has no spread.
    """
    if n < 2:
        return None
    return float(student_t.ppf(BAND_COVERAGE, n - 1) * math.sqrt(1 + 1 / n))


def compute_verdict(record, few_windows=FEW_WINDOWS):
    """
    The verdict has to compare LIKE WITH LIKE, and getting that wrong is the
    error this whole experiment exists to expose.

    Each repetition runs a suite of seven classifiers and the interesting
    number is the best of them - but the best of seven is biased upwards even
    when all seven are worthless, so it cannot be held against the AVERAGE of
    the null comparison's individual runs. It has to be held against the
    distribution of the null's OWN best-of-seven. Measured on euromillions
    2026-09-21, the difference decides the answer: the best single real AUC
    (0.637) clears the mean+2sd of the null's individual AUCs (0.598) and
    reads as evidence, while the real best-of-suite averaged over seeds
    (0.551 +/- 0.050) sits inside the null's best-of-suite (0.544 +/- 0.030)
    and reads, correctly, as nothing.

    The rule itself (version 2, the block above): "too few draws" under
    few_windows held-out windows, else both bounds from the seeds' own spread.
    The record keeps the few_windows it was judged by, so a later change of
    controlRules.json never re-labels it silently.
    """
    inverted = {}

    def per_seed_max(name):
        # a seed whose whole suite failed has no best AUC and is left out; the best is the AUC furthest from 0.5,
        # on either side (version 4, folded_auc)
        values, wrong_way = [], 0
        for run in record["runs"].get(name, []):
            scores = [entry["auc"] for entry in run.values() if "auc" in entry]
            if scores:
                furthest = max(scores, key=folded_auc)
                values.append(folded_auc(furthest))
                wrong_way += furthest < 0.5
        inverted[name] = int(wrong_way)
        return values

    # version 5: a market record of pipeline 3 is read on the logit scale; everything else as version 4 read it, a
    # lottery record of pipeline 3 under its own number (version 6)
    pipeline = record.get("pipeline") if isinstance(record.get("pipeline"), int) else 1
    market = bool(helpers.is_market_game(record.get("game")))
    on_logit = market and pipeline >= 3
    version = VERDICT_VERSION if pipeline < 3 else MARKET_VERDICT_VERSION if market else LOTTERY_VERDICT_VERSION
    to_scale, to_auc = (logit, from_logit) if on_logit else (float, float)
    top = to_scale(SCORE_TOP) if on_logit else 1.0

    def mean_sd(values):
        return (statistics.fmean(values), statistics.stdev(values)) if len(values) >= 2 else (None, None)

    def number(value, digits=4):
        # None, never NaN: the admin pages' JSON reader rejects NaN and would drop the record
        return None if value is None or value != value else round(float(value), digits)

    real_values, null_values, shuffled_values = (per_seed_max("real_vs_synthetic"),
                                                 per_seed_max("synthetic_vs_synthetic"),
                                                 per_seed_max("shuffled_vs_synthetic"))
    # the first run's shape (run_game): every record main() writes has one; a hand-made one without it is judged on
    # its AUCs alone
    windows_test = (record.get("shape") or {}).get("windows_test")
    windows_test = int(windows_test) if isinstance(windows_test, int) else None
    too_few = windows_test is not None and windows_test < int(few_windows)
    # the same rule in windows that share no draw (version 4): at stride 1 neighbouring windows share all but one
    # draw, so the held-out windows divided by the window length are the independent ones, both classes together
    window = record.get("window")
    window = int(window) if isinstance(window, int) and window > 0 else None
    independent = round(windows_test / window, 1) if windows_test is not None and window else None
    few_independent = round(int(few_windows) / window, 1) if window else None
    failed = min(len(real_values), len(null_values), len(shuffled_values)) < 2

    real_mean = real_sd = null_mean = null_sd = shuffled_mean = shuffled_sd = None
    band_k = shuffled_k = threshold = threshold_se = shuffled_threshold = shuffled_plain = shuffled_se = None
    above_band = survives = undecidable = False
    if not failed:
        (real_mean, real_sd), (null_mean, null_sd), (shuffled_mean, shuffled_sd) = (
            mean_sd([to_scale(v) for v in values]) for values in (real_values, null_values, shuffled_values))
        n_null = len(null_values)
        band_k = band_factor(n_null)
        threshold = null_mean + band_k * null_sd
        # the threshold's own standard error (mean and sd both estimated from the n null seeds): about 0.42 sd at 20
        threshold_se = null_sd * math.sqrt(1 / n_null + band_k ** 2 / (2 * (n_null - 1)))
        shuffled_k = band_factor(len(shuffled_values))
        # the shuffled control's bound, the same way, then the margin: its own standard error SHUFFLED_MARGIN_SE times
        n_shuffled = len(shuffled_values)
        shuffled_plain = shuffled_mean + shuffled_k * shuffled_sd
        shuffled_se = shuffled_sd * math.sqrt(1 / n_shuffled + shuffled_k ** 2 / (2 * (n_shuffled - 1)))
        shuffled_threshold = shuffled_plain + SHUFFLED_MARGIN_SE * shuffled_se
        above_band = real_mean > threshold
        survives = real_mean > shuffled_threshold
        # no data could have passed the bound that decides (the block above, MARKET_VERDICT_VERSION)
        undecidable = threshold >= top or (above_band and shuffled_threshold >= top)
        if on_logit:
            # back to AUCs for the record: means and bounds through the scale, the errors as half the distance one
            # standard error covers there; the spreads are the seeds' own, as the page draws them
            half = lambda at, error: (to_auc(at + error) - to_auc(at - error)) / 2
            threshold_se, shuffled_se = half(threshold, threshold_se), half(shuffled_plain, shuffled_se)
            real_mean, null_mean, shuffled_mean, threshold, shuffled_plain, shuffled_threshold = (
                to_auc(v) for v in (real_mean, null_mean, shuffled_mean, threshold, shuffled_plain, shuffled_threshold))
            real_sd, null_sd, shuffled_sd = (statistics.stdev(v) for v in (real_values, null_values, shuffled_values))

    if too_few:
        status = "too few draws"
    elif failed:
        status = "failed"
    elif undecidable:
        status = "cannot be decided"
    elif above_band and survives:
        status = "above"
    elif above_band:
        status = "above band, not shuffled"
    else:
        status = "within"

    return {
        "version": version,
        "status": status,
        "metric": "best 0.5 + |AUC - 0.5| of the classifier suite, per repetition",
        # the scale the means and the bounds were worked out on (version 5: the logit, given back as AUCs)
        "scale": "logit" if on_logit else "auc",
        # the record's pipeline (1 = counts only, no purge: a record from before 22 Dec 2026 re-read by --reanalyze)
        "pipeline": pipeline,
        "real_max_of_suite_mean": number(real_mean), "real_max_of_suite_sd": number(real_sd),
        "null_max_of_suite_mean": number(null_mean), "null_max_of_suite_sd": number(null_sd),
        "shuffled_max_of_suite_mean": number(shuffled_mean), "shuffled_max_of_suite_sd": number(shuffled_sd),
        # the seeds whose suite scored at all, per comparison: under 2 in any of them is "failed"
        "seeds_scored": {"real": len(real_values), "null": len(null_values), "shuffled": len(shuffled_values)},
        # of those, the seeds whose best was an AUC under 0.5 (version 4: read by its distance from 0.5)
        "seeds_inverted": {"real": inverted["real_vs_synthetic"], "null": inverted["synthetic_vs_synthetic"],
                           "shuffled": inverted["shuffled_vs_synthetic"]},
        "band_coverage": round(BAND_COVERAGE, 5),
        "band_k": number(band_k, 3), "shuffled_k": number(shuffled_k, 3),
        "null_threshold": number(threshold), "null_threshold_se": number(threshold_se),
        # shuffled_threshold: what the real mean is held against (the plain bound plus the margin, version 3)
        "shuffled_threshold": number(shuffled_threshold), "shuffled_threshold_plain": number(shuffled_plain),
        "shuffled_threshold_se": number(shuffled_se), "shuffled_margin_se": SHUFFLED_MARGIN_SE,
        "per_seed_real": [round(v, 4) for v in real_values],
        "per_seed_null": [round(v, 4) for v in null_values],
        "per_seed_shuffled": [round(v, 4) for v in shuffled_values],
        # a bound no score can pass decided nothing: the status is then "cannot be decided"
        "undecidable": bool(undecidable),
        "above_null_band": bool(above_band),
        "survives_marginals_control": bool(survives),
        "too_few_draws": bool(too_few),
        "few_windows": int(few_windows),
        "windows_test": windows_test,
        # the power rule in windows that share no draw, both classes together (None: a record without its window)
        "independent_windows_test": independent, "few_independent_windows": few_independent,
        # what a "within" of this record rules out: the smallest planted bias power_table saw in 80% of the planted
        # histories for this game shape and suite (None: not measured for this game, suite, window, draws, held-out
        # windows or pipeline)
        "smallest_detected": smallest_detected(record.get("game"), window, record.get("draws"), pipeline,
                                               record.get("quantum"), windows_test),
        "rule": (f"a seed is read on its best 0.5 + |AUC - 0.5| over the suite{', on the logit scale' if on_logit else ''}; above = the real mean above the null "
                 f"band's {BAND_COVERAGE:.1%} bound for one fair run (null mean "
                 f"+ k sd, k from the seed count: 2.19 at 20) and above the shuffled control's bound (shuffled mean + "
                 f"k sd, the same way, plus {SHUFFLED_MARGIN_SE:g} standard errors of that bound); cannot be decided when a bound it is held against is not under the highest score there is; too few draws under {int(few_windows)} held-out windows, fixed by the history "
                 f"before the run; failed when a comparison scored fewer than 2 seeds"),
        "power_rule": (f"too few draws under {int(few_windows)} held-out windows at stride 1, both classes together"
                       + (f" - {few_independent:g} windows that share no draw" if few_independent is not None else "")
                       + ": set by the history's length, --draws and --window before any classifier runs, never by an "
                         "AUC - on fewer windows the fair-vs-fair band is too wide to show anything either way"),
    }


def _f3(value):
    return "-" if value is None else f"{value:.3f}"


def verdict_line(record):
    """One line per record: its status and the numbers it was read from (the log, --reanalyze)."""
    v = record["verdict"]
    n = v.get("seeds_scored") or {}
    return (f"{record['game']:<14} {v['status']:<25} real {_f3(v['real_max_of_suite_mean'])} +/- "
            f"{_f3(v['real_max_of_suite_sd'])} | null {_f3(v['null_max_of_suite_mean'])} +/- "
            f"{_f3(v['null_max_of_suite_sd'])} -> threshold {_f3(v['null_threshold'])} +/- "
            f"{_f3(v['null_threshold_se'])} (k {_f3(v['band_k'])}) | shuffled {_f3(v['shuffled_max_of_suite_mean'])} "
            f"-> {_f3(v['shuffled_threshold'])} | seeds {n.get('real', '-')}/{n.get('null', '-')}/"
            f"{n.get('shuffled', '-')} | {v['windows_test'] if v['windows_test'] is not None else '?'} test windows")


def reanalyze(folder=None):
    """Recompute the verdicts of saved records under the current rule - so a
    corrected rule can be applied to a run that took an hour, without paying
    for it twice. folder: the records' folder, RESULT_DIR by default (a copy
    elsewhere is how a new rule is tried without touching the live records)."""
    import glob
    for path in sorted(glob.glob(os.path.join(folder or RESULT_DIR, "*.json"))):
        with open(path) as handle:
            record = json.load(handle)
        record["verdict"] = compute_verdict(record)
        with open(path, "w") as handle:
            json.dump(record, handle, indent=2)
        print(verdict_line(record))
    return 0


# --- the planted positive control ----------------------------------------------
# What a "within" is worth (22 Dec 2026). A fair history with a KNOWN bias planted in it goes through the experiment's
# own feature builder, split, suite and verdict; what Q2 does not see there, a "within" on the real draws cannot
# rule out. Two plants, each with uniform everything-else:
#   frequency  set games: PLANT_HOT numbers (the history seed picks them) are `strength` times as likely per pick, the
#              whole history. Positional games: one value per slot is `strength` times as likely.
#   serial     set games: a share `strength` of the draws keep PLANT_KEPT numbers of the draw before and draw the rest
#              fairly, so every number stays equally likely. Positional games: a share `strength` of the draws repeat
#              the draw before in one slot (drawn per draw).
PLANT_KINDS = ("frequency", "serial")
PLANT_HOT = 5
PLANT_KEPT = 2
PLANT_UNITS = {
    ("frequency", False): f"{PLANT_HOT} numbers this many times as likely per pick",
    ("frequency", True): "one value per slot this many times as likely",
    ("serial", False): f"this share of the draws keep {PLANT_KEPT} numbers of the draw before",
    ("serial", True): "this share of the draws repeat the draw before in one slot",
}
# power_table's ladders, strongest first: it walks down and stops at the first strength seen in under DETECT_SHARE of
# the planted histories
PLANT_LADDERS = {"frequency": (3.0, 2.5, 2.0, 1.75, 1.5, 1.35, 1.25, 1.15),
                 "serial": (1.0, 0.75, 0.5, 0.35, 0.25, 0.2, 0.15, 0.1)}
DETECT_SHARE = 0.8


def planted_draws(game, kind, strength, seed, draws=1000):
    """
    `draws` main-number draws in the game's shape: kind "fair" (the generator of the synthetic control,
    ControlHistories.synthetic_row), or a plant of the block above at `strength`. Seeded per kind, so a planted
    history and a fair one of the same seed are different draws.
    """
    cfg = GAME_CONFIG[game]
    positional = helpers.is_positional_game(game)
    low, high, size = cfg["min"], cfg["max"], cfg["draw_size"]
    span = high - low + 1
    rng = np.random.default_rng([(("fair",) + PLANT_KINDS).index(kind), int(seed)])

    def fair_row():
        return synthetic_row(rng, cfg, positional, [], 0, 0)

    if kind == "fair":
        return [fair_row() for _ in range(draws)]
    if kind == "frequency":
        if positional:
            chances = np.ones((size, span))
            chances[np.arange(size), rng.integers(0, span, size=size)] = float(strength)
            chances /= chances.sum(axis=1, keepdims=True)
            return [[low + int(rng.choice(span, p=chances[slot])) for slot in range(size)] for _ in range(draws)]
        weights = np.zeros(span)
        weights[rng.choice(span, size=min(PLANT_HOT, span), replace=False)] = math.log(float(strength))
        # `size` distinct numbers, each pick in proportion to the weights of what is left (the Gumbel form of it)
        keys = rng.gumbel(size=(draws, span)) + weights
        return [sorted(low + int(v) for v in row) for row in np.argsort(-keys, axis=1)[:, :size]]
    if kind == "serial":
        out = [fair_row()]
        for _ in range(draws - 1):
            row, previous = fair_row(), out[-1]
            if rng.random() < float(strength):
                if positional:
                    slot = int(rng.integers(0, size))
                    row[slot] = previous[slot]
                else:
                    kept = [int(v) for v in rng.choice(previous, size=min(PLANT_KEPT, size), replace=False)]
                    others = [n for n in range(low, high + 1) if n not in set(kept)]
                    row = sorted(kept + [int(v) for v in rng.choice(others, size=size - len(kept), replace=False)])
            out.append(row)
        return out
    raise ValueError(f"unknown plant {kind}")


def _best_folded(results):
    scores = [entry["auc"] for entry in results.values() if "auc" in entry]
    return max(folded_auc(v) for v in scores) if scores else None


def planted_record(game, kind, strength, seeds, history_seed=1, draws=1000, window=10, skip_quantum=True, null_runs=None):
    """
    Q2 on a planted history, as run_game runs it on the real one: the planted history against a fair one per seed,
    two fair ones (the null band), the planted history reordered (the marginals control) - the same dataset_of,
    compare and compute_verdict. kind "fair" plants nothing: the negative control. null_runs: a dict the null
    comparison's results are kept in per (game, window, draws, seed), so several plants on one game shape pay for
    the band once. Writes nothing.
    """
    # a fair "planted" history takes a seed no fair negative of the run has (1000 + seed is the null's other side)
    planted = planted_draws(game, kind, strength, 2000 + history_seed if kind == "fair" else history_seed, draws)
    record = {"game": game, "window": window, "draws": draws, "repetitions": len(seeds), "seeds": list(seeds),
              "quantum": not skip_quantum, "pipeline": PIPELINE_VERSION,
              "planted": {"kind": kind, "strength": strength, "history_seed": history_seed},
              "runs": {name: [] for name in COMPARISONS}}
    null_runs = {} if null_runs is None else null_runs
    for seed in seeds:
        fair = planted_draws(game, "fair", 0, seed, draws)
        results, shape = compare(*dataset_of(game, window, planted, fair), window, seed, skip_quantum)
        record["runs"]["real_vs_synthetic"].append(results)
        record.setdefault("shape", shape)
        key = (game, window, draws, seed)
        if key not in null_runs:
            other = planted_draws(game, "fair", 0, 1000 + seed, draws)
            null_runs[key] = compare(*dataset_of(game, window, other, fair), window, seed, skip_quantum)[0]
        record["runs"]["synthetic_vs_synthetic"].append(null_runs[key])
        reordered = [planted[i] for i in np.random.default_rng([len(PLANT_KINDS) + 1, int(seed)]).permutation(len(planted))]
        record["runs"]["shuffled_vs_synthetic"].append(
            compare(*dataset_of(game, window, reordered, fair), window, seed, skip_quantum)[0])
    record["verdict"] = compute_verdict(record)
    return record


def power_table(games=("lotto", "euromillions", "keno", "pick3", "jokerplus"), window=10, draws=1000, null_seeds=20,
                histories=10, seeds=4, ladders=None, skip_quantum=True, log=print):
    """
    The smallest planted bias Q2 sees, per game shape: for each plant, the weakest strength of its ladder at which
    the null band is cleared in at least DETECT_SHARE of `histories` planted histories - every stronger one too.
    "Cleared" is the verdict's own first leg: the mean of the best 0.5 + |AUC - 0.5| over `seeds` fair histories
    above the bound of `null_seeds` fair-against-fair seeds (null mean + band_factor x sd). The Sunday run averages
    the real side over 20 seeds where this takes `seeds`: the mean of 4 moves more than the mean of 20, so right at
    the edge the share seen here is a rough one. The shuffled leg is not part of "seen": a frequency plant clears
    the band and reads "above band, not shuffled", as it should. The classical suite by default; skip_quantum=False
    measures the Sunday run's seven (the variational classifier alone costs four times the other six). Writes
    nothing and returns {game: {bound, null_mean, null_sd, frequency: {smallest, shares}, serial: {...}}}; a plant
    never seen at its strongest reads smallest None.

    By hand (the weekly run does not call it), 17 to 20 minutes a game shape for the classical suite with five
    game shapes side by side on 16 cores:
      python3 -c 'import RandomnessDiscrimination as R; R.power_table()'
    SMALLEST_DETECTED holds the last measurement per suite; a change to window_features, the split, the suite or
    the verdict is a reason to measure again.
    """
    table = {}
    for game in games:
        null = []
        for seed in range(1, null_seeds + 1):
            fair, other = planted_draws(game, "fair", 0, seed, draws), planted_draws(game, "fair", 0, 1000 + seed, draws)
            null.append(_best_folded(compare(*dataset_of(game, window, other, fair), window, seed, skip_quantum)[0]))
        null = [v for v in null if v is not None]
        bound = statistics.fmean(null) + band_factor(len(null)) * statistics.stdev(null)
        row = {"window": window, "draws": draws, "null_seeds": len(null), "histories": histories, "seeds": seeds,
               "null_mean": round(statistics.fmean(null), 4), "null_sd": round(statistics.stdev(null), 4),
               "bound": round(bound, 4)}
        log(f"{game}: null {row['null_mean']:.3f} +/- {row['null_sd']:.3f} over {len(null)} seeds -> bound {bound:.3f}")
        for kind in PLANT_KINDS:
            smallest, shares = None, {}
            for strength in (ladders or PLANT_LADDERS)[kind]:
                seen, means = 0, []
                for history in range(1, histories + 1):
                    planted = planted_draws(game, kind, strength, history, draws)
                    best = [_best_folded(compare(*dataset_of(game, window, planted, planted_draws(game, "fair", 0, seed, draws)),
                                                 window, seed, skip_quantum)[0]) for seed in range(1, seeds + 1)]
                    best = [v for v in best if v is not None]
                    means.append(statistics.fmean(best) if best else 0.5)
                    seen += means[-1] > bound
                shares[strength] = round(seen / histories, 2)
                log(f"  {kind} {strength:g}: seen in {seen} of {histories} planted histories "
                    f"(mean {statistics.fmean(means):.3f}, lowest {min(means):.3f})")
                if seen / histories < DETECT_SHARE:
                    break
                smallest = strength
            row[kind] = {"smallest": smallest, "shares": shares,
                         "unit": PLANT_UNITS[(kind, bool(helpers.is_positional_game(game)))]}
        table[game] = row
    log(power_lines(table))
    return table


def power_lines(table):
    """power_table's result, one line per game shape."""
    lines = []
    for game, row in table.items():
        parts = []
        for kind in PLANT_KINDS:
            found = row.get(kind) or {}
            smallest = found.get("smallest")
            parts.append(f"{kind}: {'not seen at any strength tried' if smallest is None else f'{smallest:g}'} "
                         f"({found.get('unit')})")
        lines.append(f"{game:<13} bound {row['bound']:.3f} | " + " | ".join(parts))
    return "\n".join(lines)


# The suite a record ran, from its "quantum" flag (run_game): "full" = the seven classifiers of the Sunday run,
# "classical" = the five of --skip-quantum. The best of seven has another null band than the best of five, so what a
# "within" rules out is measured per suite and never carried from one to the other.
def suite_of(quantum):
    return "full" if quantum else "classical"


# The last measurement of power_table (29 Dec 2026, the quantum models at 0.2; the classical rows came out as on 22 Dec
# 2026: window 10, the newest 1000 draws - 496 held-out windows -, 20 null
# seeds, 10 planted histories per strength, 4 fair histories each): per suite and game shape the smallest planted bias
# Q2 saw in 80% of the planted histories. None = not seen at the strongest strength tried. Ten histories per strength:
# "80%" is 8 of 10, so read the edge as one ladder step wide, not as a decimal. A game missing here was not measured:
# the short games (eurodreams, vikinglotto) read "too few draws" and never "within"; the market games' fair process is
# a random walk, not a draw. Keno's serial figure is that large because of the plant's unit, not only of Q2: keeping
# 2 of 20 numbers moves the expected repeats from the draw before from 5.7 to 6.8 of 20 even when every draw does it.
SMALLEST_DETECTED = {
    "measured": "2026-12-29", "window": 10, "draws": 1000, "windows_test": 496, "share": DETECT_SHARE,
    "pipeline": PIPELINE_VERSION,
    "suites": {
        "classical": {
            "lotto": {"frequency": 1.75, "serial": 0.25},
            "euromillions": {"frequency": 1.75, "serial": 0.25},
            "keno": {"frequency": 1.5, "serial": 0.75},
            "pick3": {"frequency": 1.75, "serial": 0.2},
            "jokerplus": {"frequency": 1.5, "serial": 0.25},
        },
        # at 0.2 one of the two quantum models is the best in about one planted run in seven, and they
        # lift the null bound (lotto 0.708 -> 0.720, euromillions 0.730 -> 0.761, Joker+ 0.648 -> 0.692). Against
        # pipeline 2 that is one ladder step less on lotto (serial), euromillions and Joker+ (frequency); with a bound
        # from 60 fair seeds instead of 20 only lotto's is left. Over the four strengths at the edge of each ladder, with
        # bounds from 20 of 60 fair seeds: 65% seen at 0.2, 67% at 1.0, 67% without them (one more fair run passes the
        # bound in 3.1%, 4.0% and 3.8%). That is the bound's height, not a loss shown: behind a bar that 5% of fair
        # histories pass (24 a game, read over 4 seeds as the planted ones) the three see 82%, 83% and 83%
        "full": {
            "lotto": {"frequency": 1.75, "serial": 0.35},
            "euromillions": {"frequency": 2.0, "serial": 0.25},
            "keno": {"frequency": 1.5, "serial": 0.75},
            "pick3": {"frequency": 1.75, "serial": 0.2},
            "jokerplus": {"frequency": 1.75, "serial": 0.35},
        },
    },
}

# Pipeline 2's table (22 Dec 2026, the quantum models at 1.0), for the records made by it: a --reanalyze reads them so
SMALLEST_DETECTED_2 = {
    **SMALLEST_DETECTED, "measured": "2026-12-22", "pipeline": 2,
    "suites": {"classical": SMALLEST_DETECTED["suites"]["classical"], "full": {
        "lotto": {"frequency": 1.75, "serial": 0.25},
        "euromillions": {"frequency": 1.75, "serial": 0.25},
        "keno": {"frequency": 1.5, "serial": 0.75},
        "pick3": {"frequency": 1.75, "serial": 0.2},
        "jokerplus": {"frequency": 1.5, "serial": 0.35},
    }},
}


def smallest_detected(game, window, draws, pipeline=PIPELINE_VERSION, quantum=False, windows_test=None):
    """
    What a "within" rules out for this game: the row of its pipeline's table (SMALLEST_DETECTED, or pipeline 2's) for the record's suite (quantum: the record's
    flag; None - a record without it - is no suite), when the record was made at the window, draws and pipeline the
    table was measured at; None otherwise - never a number from another design. windows_test: the record's held-out
    windows when known; a history shorter than --draws gives fewer than the table's and gets None too.
    """
    measured = next((table for table in (SMALLEST_DETECTED, SMALLEST_DETECTED_2) if table["pipeline"] == pipeline), None)
    if quantum is None or measured is None:
        return None
    suite = suite_of(quantum)
    row = measured["suites"].get(suite, {}).get(game)
    if not row or window != measured["window"] or draws != measured["draws"]:
        return None
    if windows_test is not None and windows_test != measured["windows_test"]:
        return None
    positional = bool(helpers.is_positional_game(game))
    return {"measured": measured["measured"], "share": measured["share"], "suite": suite,
            **{kind: {"smallest": row.get(kind), "unit": PLANT_UNITS[(kind, positional)]} for kind in PLANT_KINDS}}


def smallest_detected_line(found):
    """One sentence for the log from a verdict's smallest_detected, or '' when the game shape was not measured."""
    if not found:
        return ""
    parts = []
    for kind in PLANT_KINDS:
        entry = found.get(kind) or {}
        smallest = entry.get("smallest")
        parts.append(f"{kind} - {entry.get('unit')}: " + ("not seen at any strength tried" if smallest is None else f"{smallest:g}"))
    return (f"the smallest planted bias this experiment saw in {found.get('share', DETECT_SHARE):.0%} of planted "
            f"histories ({found.get('suite')} suite, measured {found.get('measured')}): " + "; ".join(parts)
            + ". A weaker one would read within too.")


# --- the direct tests ----------------------------------------------------------
# The one direct test built so far (2026-12-28), for the market games: does the SIZE of moves cluster from one day (or
# week) to the next? The size of a move is |bin - 4.5|, 0.5 in the middle bins and 4.5 in the outer two; the statistic
# is the lag-1 product of the standardised sizes, averaged over the days and the slots - a correlation. Q2 could not
# show this on crypto (its bar stood above 1.0) while it is plainly there: it is the volatility clustering every market
# has and GARCH models. It says nothing about up or down, and it is no signal: the Signals card names it in a note and
# raises no notification.
#   whole days are reordered, so what the coins or shares do together on a day stays together and is not taken for order
#   inside blocks of CLUSTER_BLOCK days only, so a slow drift from calm to wild months is in the shuffles too and is not
#     sold as day-to-day order (shares: z 3.4 against free shuffles, 1.4 inside the blocks)
#   the statistic's share that the shuffles have too is taken off its size
# False alarms and what it sees, measured on made-up days: _self_check_cluster.
CLUSTER_BLOCK = 50
CLUSTER_PERMUTATIONS = 4000
CLUSTER_ALPHA = 0.01
CLUSTER_SEED = 20261228


def size_cluster_test(draws, block=CLUSTER_BLOCK, permutations=CLUSTER_PERMUTATIONS, seed=CLUSTER_SEED):
    """
    The clustering test on a market game's bins (days x slots, oldest first). Returns {name, statistic, expected, size,
    p, p_holm, smallest_detected, alpha, clusters, draws, block, permutations}: size = the statistic minus its mean over
    the shuffles; p = the one-sided share of the shuffles at least as large, the real order counted in; clusters = p
    under CLUSTER_ALPHA; smallest_detected = the size this test finds in 80% of histories this long at that level, from
    its own shuffles' spread. p_holm is p: a family of one. None on fewer than two blocks of draws. The seed is fixed:
    the same days read the same.
    """
    sizes = np.abs(np.asarray(draws, dtype=float) - 4.5)
    if sizes.ndim != 2 or len(sizes) < 2 * block:
        return None
    days, spread = len(sizes), sizes.std(axis=0)
    # a slot whose moves are all of one size has no order to test
    standard = (sizes - sizes.mean(axis=0))[:, spread > 0] / spread[spread > 0]
    if not standard.shape[1]:
        return None
    rng = np.random.default_rng(seed)
    # blocks counted from the newest day: a block cut short, if there is one, is the oldest
    which = (days - 1 - np.arange(days)) // block
    products = lambda z: float((z[1:] * z[:-1]).mean())
    observed = products(standard)
    shuffled = np.array([products(standard[np.lexsort((rng.random(days), -which))]) for _ in range(int(permutations))])
    p = float((1 + np.sum(shuffled >= observed)) / (1 + len(shuffled)))
    seen = float((norm.ppf(1 - CLUSTER_ALPHA) + norm.ppf(DETECT_SHARE)) * shuffled.std(ddof=1))
    return {"name": "size of moves, one step to the next", "statistic": round(observed, 4), "expected": round(float(shuffled.mean()), 4),
            "size": round(observed - float(shuffled.mean()), 4), "p": round(p, 5), "p_holm": round(p, 5),
            "smallest_detected": round(seen, 4), "alpha": CLUSTER_ALPHA, "clusters": bool(p < CLUSTER_ALPHA),
            "draws": days, "block": int(block), "permutations": len(shuffled)}


def direct_tests(game, draws_kept):
    """
    The direct tests on the draws Q2 reads, kept as record["direct_tests"] next to record["verdict"]:
    {"version": 1, "tests": [size_cluster_test], "family": "holm"} for a market game (2026-12-28), None for a lottery
    game - and in every record written before - which every reader must take as "not available".

    Q2 is an omnibus check with little power (SMALLEST_DETECTED): one draw in ten keeping two numbers of the draw
    before reads "within" here while counting those repeats gives z = 6.5. The planned family for the lottery games, each
    test with its own fair-draw null and its own planted positive control, Holm over the family:
      number counts (chi-square), repeats from the previous draw, gaps between a number's appearances, pair counts,
      and for the positional games per-slot counts and lag-1 transitions.
    """
    if not helpers.is_market_game(game):
        return None
    _, draws = control_draws(game, "real", 0, recent=draws_kept)
    test = size_cluster_test(main_numbers(game, draws))
    return {"version": 1, "tests": [test] if test else [], "family": "holm"}


def _self_check():
    """compute_verdict on hand-made records: python3 -c 'import RandomnessDiscrimination as R; R._self_check()' (npm test)."""
    # the constants: k from the seed count, the coverage "+ 2 sd" stood for, the power rule from controlRules.json
    assert [round(band_factor(n), 3) for n in (3, 10, 20)] == [5.227, 2.433, 2.193], [band_factor(n) for n in (3, 10, 20)]
    assert band_factor(1) is None and band_factor(0) is None and band_factor(2) > band_factor(3)
    assert round(BAND_COVERAGE, 5) == 0.97725 and round(float(student_t.ppf(BAND_COVERAGE, 19)), 2) == 2.14
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "controlRules.json")) as handle:
        assert FEW_WINDOWS == int(json.load(handle)["q2"]["few_windows"]) > 0, FEW_WINDOWS

    def runs(values):
        # one seed per value: the best of a two-model suite is the value (the other model sits halfway to 0.5, on
        # the same side, so it is never the further one); None = a seed whose whole suite failed
        return [{"logistic": {"auc": 0.5 + (v - 0.5) / 2}, "random_forest": {"auc": v}} if v is not None
                else {"logistic": {"error": "ValueError: boom"}, "random_forest": {"error": "ValueError: boom"}}
                for v in values]

    def record(real, null, shuffled, windows=496):
        return {"game": "lotto", "window": 10, "draws": 1000, "pipeline": PIPELINE_VERSION, "quantum": False,
                "shape": {"windows_train": 1486, "windows_test": windows, "features": 48},
                "runs": {"real_vs_synthetic": runs(real), "synthetic_vs_synthetic": runs(null),
                         "shuffled_vs_synthetic": runs(shuffled)}}

    def verdict(rec, few=250):
        v = compute_verdict(rec, few_windows=few)
        json.dumps(v, allow_nan=False)   # never NaN, whatever failed
        assert v["version"] == (LOTTERY_VERDICT_VERSION if rec.get("pipeline") == 3 else VERDICT_VERSION), v
        assert v["status"] in STATUSES and v["few_windows"] == few, v
        assert v["scale"] == "auc" and (v["status"] == "cannot be decided") <= v["undecidable"], v
        if v["status"] not in ("too few draws", "failed", "cannot be decided"):
            # the status is the flags', and the flags are the numbers'
            assert v["status"] == ("above" if v["above_null_band"] and v["survives_marginals_control"] else
                                   "above band, not shuffled" if v["above_null_band"] else "within"), v
            assert v["above_null_band"] == (v["real_max_of_suite_mean"] > v["null_threshold"]), v
            assert v["survives_marginals_control"] == (v["real_max_of_suite_mean"] > v["shuffled_threshold"]), v
        return v

    z = list(np.random.RandomState(0).standard_normal(20))
    z = [(x - statistics.fmean(z)) / statistics.stdev(z) for x in z]   # mean 0, sd 1 exactly
    # every value above 0.5, so the folding of version 4 leaves these as written (_self_check_version_4 has the rest)
    null20 = [0.65 + 0.05 * x for x in z]
    real20 = [0.90 + 0.03 * x for x in z[::-1]]
    shuffled20 = [0.68 + 0.05 * x for x in z[1:] + z[:1]]
    assert min(null20 + real20 + shuffled20) > 0.5

    # 20 seeds, real far above both: above; the threshold is mean + 2.193 sd with its standard error
    v = verdict(record(real20, null20, shuffled20))
    assert v["status"] == "above" and v["band_k"] == 2.193 and v["shuffled_k"] == 2.193, v
    assert abs(v["null_threshold"] - (0.65 + 2.1934 * 0.05)) < 1e-3 and abs(v["shuffled_threshold_plain"] - (0.68 + 2.1934 * 0.05)) < 1e-3, v
    assert abs(v["shuffled_threshold"] - (v["shuffled_threshold_plain"] + 2 * 0.05 * math.sqrt(1 / 20 + 2.1934 ** 2 / 38))) < 1e-3 and v["shuffled_margin_se"] == 2.0, v
    assert abs(v["null_threshold_se"] - 0.05 * math.sqrt(1 / 20 + 2.1934 ** 2 / 38)) < 1e-4, v
    assert v["seeds_scored"] == {"real": 20, "null": 20, "shuffled": 20} and v["band_coverage"] == 0.97725 and len(v["per_seed_real"]) == 20
    # version 3: past the shuffled control's plain bound but inside the margin (crypto, 15 Nov 2026: real 0.951, plain
    # bound 0.929) is not "above" - the bound itself moves by that much from one block of seeds to the next
    edge = verdict(record([0.81 + 0.03 * x for x in z[::-1]], null20, shuffled20))
    assert edge["shuffled_threshold_plain"] < edge["real_max_of_suite_mean"] < edge["shuffled_threshold"], edge
    assert edge["status"] == "above band, not shuffled" and not edge["survives_marginals_control"], edge
    # the same with the shuffled control separating as well as the real draws, seed by seed: a marginal, not time
    v = verdict(record(real20, null20, real20))
    assert v["status"] == "above band, not shuffled" and v["above_null_band"] and not v["survives_marginals_control"], v
    # a 3-seed block in the shape of the 18 Oct 2026 lotto one: version 1 read it "above" (0.590 against mean + 2 sd,
    # 0.578); k = 5.23 reads it within. (Its null seeds were 0.52, 0.48, 0.53; a best under 0.5 is read by its
    # distance from 0.5 since version 4, so the stand-ins here stay above it.)
    v = verdict(record([0.58, 0.61, 0.58], [0.52, 0.56, 0.53], [0.55, 0.52, 0.56]))
    assert v["status"] == "within" and v["band_k"] == 5.227 and v["null_threshold"] > 0.64 and not v["above_null_band"], v
    # too few draws: the windows decide it, before and whatever the AUCs say - even 0.95 against a fair 0.65
    v = verdict(record([0.95] * 20, null20, shuffled20, windows=150))
    assert v["status"] == "too few draws" and v["too_few_draws"] and v["windows_test"] == 150, v
    assert v["null_threshold"] is not None and v["above_null_band"], "a too-few record keeps its numbers for the page"
    assert verdict(record(real20, null20, shuffled20, windows=249))["status"] == "too few draws"
    assert verdict(record(real20, null20, shuffled20, windows=250))["status"] == "above", "250 windows are enough"
    assert verdict(record(real20, null20, shuffled20, windows=208), few=200)["status"] == "above", "the rule is the record's few_windows"
    # a seed whose whole suite failed is left out of its comparison, not counted as a zero and not shifted
    v = verdict(record([None] + real20[1:], null20, shuffled20))
    assert v["seeds_scored"]["real"] == 19 and v["per_seed_real"] == [round(x, 4) for x in real20[1:]] and v["status"] == "above", v
    # each bound's k from its own control's seeds - the null's 20 above, not the real side's 19; a shuffled control
    # that scored 10 gets the wider k of 10 (review, 27 Oct 2026: a k from the wrong count passed every case before)
    assert v["band_k"] == 2.193 and v["shuffled_k"] == 2.193, v
    v = verdict(record(real20, null20, shuffled20[:10]))
    assert v["band_k"] == 2.193 and v["shuffled_k"] == 2.433 and v["seeds_scored"]["shuffled"] == 10, v
    # failed: fewer than 2 seeds in any comparison - no number, both flags False, never "within"
    for broken in (record(real20, [0.55], shuffled20), record([None] * 20, null20, shuffled20),
                   record(real20, null20, [0.6, None, None]), record([], [], [])):
        v = verdict(broken)
        assert v["status"] == "failed" and not v["above_null_band"] and not v["survives_marginals_control"], v
        assert all(v[k] is None for k in ("real_max_of_suite_mean", "real_max_of_suite_sd", "null_max_of_suite_mean",
                                          "null_max_of_suite_sd", "shuffled_max_of_suite_mean", "shuffled_max_of_suite_sd",
                                          "band_k", "shuffled_k", "null_threshold", "null_threshold_se", "shuffled_threshold",
                                          "shuffled_threshold_plain", "shuffled_threshold_se")), v
    # ... unless the history already decided it: too few draws first
    assert verdict(record([None] * 3, [0.5], [], windows=150))["status"] == "too few draws"
    # controls whose seeds all scored the same: no spread, each bound is its mean (no division by zero); two seeds
    # are the least that give a bound, and a wide one (k 17.1)
    v = verdict(record([0.62, 0.64], [0.6, 0.6], [0.5, 0.5]))
    assert v["null_threshold"] == 0.6 and v["null_threshold_se"] == 0.0 and v["shuffled_threshold"] == 0.5 and v["status"] == "above", v
    # two seeds a little apart put the shuffled bound past 1: no data could have passed it (2026-12-28; "not shuffled" before)
    v = verdict(record([0.62, 0.64], [0.6, 0.6], [0.5, 0.52]))
    assert v["shuffled_threshold"] > 1 and v["status"] == "cannot be decided", v
    # a real mean that only touches the bound has not cleared it
    assert verdict(record([0.6, 0.6], [0.6, 0.6], [0.5, 0.5]))["status"] == "within"
    # the seed counts main() accepts: 2 to 999 per game, the market games' own count included
    assert repetitions_error(["lotto", "crypto"], 20, 0) is None and repetitions_error(["lotto", "shares"], 999, 2) is None
    assert repetitions_error(["lotto"], 1, 0) and repetitions_error(["lotto"], 1000, 0) and repetitions_error(["lotto"], 0, 5)
    assert repetitions_error(["lotto", "crypto"], 20, 1) and repetitions_error(["crypto"], 20, 1000) and not repetitions_error(["lotto"], 20, 1)
    # the record keeps the rule it was judged by, by default controlRules.json's
    assert compute_verdict(record(real20, null20, shuffled20))["few_windows"] == FEW_WINDOWS
    _self_check_version_4(record, verdict, real20, null20, shuffled20)
    _self_check_market_verdict(record)
    _self_check_reanalyze(record, real20, null20, shuffled20)
    clustered = _self_check_cluster()
    _self_check_svm_scored_on_decision()
    _self_check_features_and_split()
    seen = _self_check_planted()
    print("RandomnessDiscrimination self-check OK: k from the seed count (5.227 / 2.433 / 2.193), too few draws by the "
          "windows, both bounds, a failed suite never reads within; the rbf_svm is scored on its decision function; "
          "a seed is read on its best |AUC - 0.5|; a window carries its repeats from the draws before and no fitted "
          f"window shares a draw with a scored one; planted positive control on the lotto shape: {seen}; a bound no score can pass "
          f"reads cannot be decided, a market's bounds are worked out on the logit scale; the size of moves: {clustered}")
    print("  smallest planted bias seen in 80% of planted histories (power_table, measured "
          f"{SMALLEST_DETECTED['measured']}, window {SMALLEST_DETECTED['window']}, newest {SMALLEST_DETECTED['draws']} "
          "draws) - what a 'within' rules out, and all it rules out:")
    for suite, games in SMALLEST_DETECTED["suites"].items():
        for game in games:
            found = smallest_detected(game, SMALLEST_DETECTED["window"], SMALLEST_DETECTED["draws"], quantum=suite == "full")
            print(f"    {suite:<10}{game:<13}" + "; ".join(
                f"{kind} {'not seen' if found[kind]['smallest'] is None else format(found[kind]['smallest'], 'g')} ({found[kind]['unit']})"
                for kind in PLANT_KINDS))


def _self_check_version_4(record, verdict, real20, null20, shuffled20):
    """
    Verdict version 4 (22 Dec 2026) on hand-made records: the folded metric, the power rule said in independent
    windows, the pipeline a record was made by and what its "within" rules out.
    """
    assert VERDICT_VERSION == 4 and LOTTERY_VERDICT_VERSION == 6 and PIPELINE_VERSION == 3
    # version 6 is version 4's rule under its own number: the same record of either pipeline reads the same, but for the
    # table a "within" is read from
    six, four = (verdict({**record(real20, null20, shuffled20), "pipeline": p}) for p in (3, 2))
    apart = {key for key in six if six[key] != four[key]}
    assert (six["version"], four["version"]) == (6, 4) and {"version", "pipeline"} <= apart <= {"version", "pipeline", "smallest_detected"}, apart
    assert folded_auc(0.3) == folded_auc(0.7) == 0.7 and folded_auc(0.5) == 0.5
    # a suite that separates the classes the wrong way round has separated them: 0.20 is read as 0.80, and the best
    # of a suite is the AUC furthest from 0.5 - version 3 read this seed as 0.55 and the record as within
    wrong_way = record(real20, null20, shuffled20)
    wrong_way["runs"]["real_vs_synthetic"] = [{"logistic": {"auc": 0.20}, "random_forest": {"auc": 0.55},
                                               "small_nn": {"error": "ValueError: boom"}} for _ in range(20)]
    v = verdict(wrong_way)
    assert v["per_seed_real"] == [0.8] * 20 and v["real_max_of_suite_mean"] == 0.8, v
    assert v["seeds_inverted"] == {"real": 20, "null": 0, "shuffled": 0} and v["status"] == "above band, not shuffled", v
    assert "|AUC - 0.5|" in v["metric"] and "|AUC - 0.5|" in v["rule"], v["metric"]
    # the controls are folded the same way: a null seed whose best is 0.38 counts as 0.62
    low_null = record(real20, [0.38 if i == 0 else x for i, x in enumerate(null20)], shuffled20)
    v = verdict(low_null)
    assert v["per_seed_null"][0] == 0.62 and v["seeds_inverted"]["null"] == 1, v["per_seed_null"]
    # the power rule in windows that share no draw: 496 held-out windows of 10 draws are 49.6, the rule's 250 are 25
    v = verdict(record(real20, null20, shuffled20))
    assert v["independent_windows_test"] == 49.6 and v["few_independent_windows"] == 25.0 and v["windows_test"] == 496, v
    assert "25 windows that share no draw" in v["power_rule"], v["power_rule"]
    v = verdict(record(real20, null20, shuffled20, windows=158))
    assert v["status"] == "too few draws" and v["independent_windows_test"] == 15.8, v
    # ... and the two say the same thing, at every count
    for windows in (240, 249, 250, 251):
        v = verdict(record(real20, null20, shuffled20, windows=windows))
        assert v["too_few_draws"] == (v["independent_windows_test"] < v["few_independent_windows"]) == (windows < 250), v
    # a record from before 22 Dec 2026 - no pipeline, here no window either - still gets a verdict: pipeline 1, no
    # independent count, nothing claimed about what its "within" rules out
    old = record(real20, null20, shuffled20)
    del old["pipeline"], old["window"], old["draws"]
    v = verdict(old)
    assert v["status"] == "above" and v["pipeline"] == 1 and v["independent_windows_test"] is None, v
    assert v["few_independent_windows"] is None and v["smallest_detected"] is None and "share no draw" not in v["power_rule"], v
    assert verdict({**record(real20, null20, shuffled20), "pipeline": 1})["smallest_detected"] is None
    # what a "within" rules out is the measured table's row, and only at the design it was measured at
    table = SMALLEST_DETECTED
    assert table["window"] == 10 and table["draws"] == 1000 and table["pipeline"] == PIPELINE_VERSION and table["share"] == 0.8
    assert table["measured"] and table["windows_test"] == 496 and set(table["suites"]) == {"classical", "full"}, table
    assert suite_of(True) == "full" and suite_of(False) == "classical"
    # every game that can read "within" on the Sunday run (1000 draws of history, a drawing rule) has its row
    assert set(table["suites"]["classical"]) == set(table["suites"]["full"]) == {"lotto", "euromillions", "keno", "pick3", "jokerplus"}, table["suites"]
    for suite, games in table["suites"].items():
        for game, row in games.items():
            assert game in GAME_CONFIG and not helpers.is_market_game(game) and set(row) == set(PLANT_KINDS), (game, row)
            assert row["frequency"] is None or row["frequency"] in PLANT_LADDERS["frequency"], row
            assert row["serial"] is None or row["serial"] in PLANT_LADDERS["serial"], row
            found = smallest_detected(game, 10, 1000, quantum=suite == "full", windows_test=496)
            assert found["measured"] == table["measured"] and found["suite"] == suite, found
            assert {k: found[k]["smallest"] for k in PLANT_KINDS} == row, found
            assert smallest_detected_line(found).startswith("the smallest planted bias") and f"({suite} suite" in smallest_detected_line(found)
    within = verdict(record([0.58] * 20, null20, shuffled20))
    assert within["status"] == "within" and within["smallest_detected"] == smallest_detected("lotto", 10, 1000), within
    assert within["smallest_detected"]["suite"] == "classical" and within["smallest_detected"]["serial"]["smallest"] == 0.25, within
    # ... and only at the design it was measured at: the record's suite, window, draws, held-out windows, pipeline
    assert smallest_detected("lotto", 20, 1000) is None and smallest_detected("lotto", 10, 500) is None
    assert smallest_detected("lotto", 10, 1000, pipeline=1) is None and smallest_detected("crypto", 10, 1000) is None
    assert smallest_detected("lotto", 10, 1000, windows_test=300) is None and smallest_detected("lotto", 10, 1000, quantum=None) is None
    full = verdict({**record([0.58] * 20, null20, shuffled20), "quantum": True})
    assert full["smallest_detected"] == smallest_detected("lotto", 10, 1000, quantum=True), "a full-suite record never reads the classical row"
    assert full["smallest_detected"]["suite"] == "full" and full["smallest_detected"]["frequency"]["smallest"] == 1.75, full
    # the suites differ where the null bound does: Joker+'s serial plant is seen a ladder step later by the seven
    assert smallest_detected("jokerplus", 10, 1000, quantum=True)["serial"]["smallest"] == 0.35
    assert smallest_detected("jokerplus", 10, 1000, quantum=False)["serial"]["smallest"] == 0.25
    no_flag = record([0.58] * 20, null20, shuffled20)
    del no_flag["quantum"]
    assert verdict(no_flag)["smallest_detected"] is None, "a record that does not say its suite gets no figure"
    assert verdict(record([0.58] * 20, null20, shuffled20, windows=300))["smallest_detected"] is None, "fewer held-out windows than measured"
    assert smallest_detected_line(None) == ""
    # the direct tests beside the verdict: the market games' only, None for a lottery game until their own build
    assert direct_tests("lotto", 1000) is None and "Holm" in direct_tests.__doc__


def _self_check_market_verdict(record):
    """
    Verdict version 5 (2026-12-28) on hand-made records: a bound no score can pass is no reading, a market's bounds on
    the logit scale stay under the top, and nothing of it touches a lottery record.
    """
    assert MARKET_VERDICT_VERSION == 5
    assert abs(logit(0.5)) < 1e-12 and logit(1.0) == logit(SCORE_TOP) and abs(from_logit(logit(0.83)) - 0.83) < 1e-12
    # crypto on 27 Dec 2026: 20 shuffled seeds of 0.827 +/- 0.060 put the version-4 bound at 1.009. A suite that tells
    # the real days apart without one error still read "above band, not shuffled": the label was the bound's
    z = np.random.RandomState(1).standard_normal(20)
    z = (z - z.mean()) / z.std(ddof=1)
    shuffled, null = [float(v) for v in 0.827 + 0.060 * z], [float(v) for v in 0.60 + 0.035 * z[::-1]]
    crypto = {**record([1.0] * 20, null, shuffled), "game": "crypto"}
    old = compute_verdict({**crypto, "pipeline": 2})
    assert old["version"] == 4 and old["shuffled_threshold"] > 1 and old["above_null_band"], old
    assert old["status"] == "cannot be decided" and old["undecidable"] and not old["survives_marginals_control"], old
    # the same rule for a lottery record; a real mean inside a band that could have been passed is still within
    assert compute_verdict({**crypto, "game": "lotto", "pipeline": 2})["status"] == "cannot be decided"
    inside = compute_verdict({**crypto, "pipeline": 2, "runs": {**crypto["runs"], "real_vs_synthetic": record([0.6] * 20, null, null)["runs"]["real_vs_synthetic"]}})
    assert inside["status"] == "within" and not inside["undecidable"], inside
    # a null band that reaches the top decides nothing either (3 seeds far apart, k 5.2)
    assert compute_verdict(record([0.99] * 3, [0.6, 0.75, 0.9], [0.6, 0.61, 0.6]))["status"] == "cannot be decided"
    # pipeline 3: the bound is worked out on the logit scale, stays under the top and can be passed
    new = compute_verdict({**crypto, "pipeline": 3})
    json.dumps(new, allow_nan=False)
    assert new["version"] == 5 and new["scale"] == "logit" and new["status"] == "above" and new["pipeline"] == 3, new
    assert 0.92 < new["shuffled_threshold_plain"] < new["shuffled_threshold"] < 0.98 and "logit" in new["rule"], new
    on_scale = [logit(v) for v in shuffled]
    by_hand = statistics.fmean(on_scale) + 2.1934 * statistics.stdev(on_scale)
    assert abs(new["shuffled_threshold_plain"] - from_logit(by_hand)) < 1e-3, (new["shuffled_threshold_plain"], from_logit(by_hand))
    assert abs(new["shuffled_max_of_suite_sd"] - 0.060) < 1e-4 and 0 < new["null_threshold_se"] < 0.05, "the spread is the seeds' own"
    # its status is its printed numbers', at the real crypto values too: 0.921 is under that bound, and says no more
    real = compute_verdict({**crypto, "pipeline": 3, "runs": {**crypto["runs"], "real_vs_synthetic": record([0.921] * 20, null, null)["runs"]["real_vs_synthetic"]}})
    assert real["status"] == "above band, not shuffled" and real["null_threshold"] < real["real_max_of_suite_mean"] < real["shuffled_threshold"], real
    # one shuffled seed at 1.0 is clipped, not infinite; shuffled seeds that all reach the top leave nothing to pass
    clipped = compute_verdict({**crypto, "pipeline": 3, "runs": {**crypto["runs"], "shuffled_vs_synthetic": record([0.5], null, shuffled[1:] + [1.0])["runs"]["shuffled_vs_synthetic"]}})
    assert clipped["shuffled_threshold"] < 1 and not math.isnan(clipped["shuffled_threshold"]), clipped
    full = compute_verdict({**crypto, "pipeline": 3, "runs": {**crypto["runs"], "shuffled_vs_synthetic": record([0.5], null, [1.0] * 20)["runs"]["shuffled_vs_synthetic"]}})
    assert full["status"] == "cannot be decided", full
    # too few draws and a failed suite come first, on this scale too
    assert compute_verdict({**crypto, "pipeline": 3, "shape": {"windows_test": 112}})["status"] == "too few draws"
    assert compute_verdict({**crypto, "pipeline": 3, "runs": {}})["status"] == "failed"
    assert set(MEANING) == set(STATUSES) and "not temporal" not in MEANING["above band, not shuffled"]
    # the split of the market's shuffled control is the split of the windows, and only the shuffled control gets it
    assert first_heldout_draw(1000, 10) == 743
    order = np.concatenate([np.arange(991), np.arange(991)])
    _, _, held, _ = chronological_split(order[:, None].astype(float), order, order)
    assert held.min() == 743, "the first held-out window starts at that draw"
    asked = []
    kept = globals()["control_draws"]
    globals()["control_draws"] = lambda game, kind, seed, recent=None, split=None: (asked.append((game, kind, split and split(1000))), (None, planted_draws("pick3", "fair", 0, seed, 60)))[1]
    try:
        for game in ("crypto", "pick3"):
            for kind in ("shuffled", "real"):
                try:
                    dataset(game, 10, (kind, 0), ("synthetic", 0), 1000)
                except (KeyError, IndexError):
                    pass      # the stand-in draws have pick3's three slots, crypto has five: only the calls are read
    finally:
        globals()["control_draws"] = kept
    assert [a for a in asked if a[1] != "synthetic"] == [("crypto", "shuffled", 743), ("crypto", "real", None), ("pick3", "shuffled", None), ("pick3", "real", None)], asked
    # the quantum models run at the pipeline's scale, whatever the served default is
    scales = []
    kept = globals()["fit_quantum_kernel"], globals()["fit_quantum_vqc"]
    globals()["fit_quantum_kernel"] = globals()["fit_quantum_vqc"] = lambda X, y, params=None: scales.append(params)
    try:
        for suite in (classifiers(False, 0), classifiers(False, 0, 1.0)):
            for label in ("quantum_kernel", "quantum_vqc"):
                suite[label]().fit(None, None)
    finally:
        globals()["fit_quantum_kernel"], globals()["fit_quantum_vqc"] = kept
    assert scales == [{"quantumKernel_encodingScale": 0.2}, {"quantumVqc_encodingScale": 0.2},
                      {"quantumKernel_encodingScale": 1.0}, {"quantumVqc_encodingScale": 1.0}], scales


def _self_check_reanalyze(record, real20, null20, shuffled20):
    """--reanalyze on a folder of its own: every record keeps its pipeline and is read by the version that belongs to it."""
    import contextlib
    import io
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        for name, over in (("lotto", {"pipeline": 2}), ("pick3", {"game": "pick3"}), ("crypto", {"game": "crypto", "pipeline": 3, "direct_tests": {"version": 1, "tests": []}}),
                           ("shares", {"game": "shares", "pipeline": 2})):
            with open(os.path.join(folder, f"{name}-w10.json"), "w") as handle:
                json.dump({**record(real20, null20, shuffled20), **over}, handle)
        with contextlib.redirect_stdout(io.StringIO()):
            assert reanalyze(folder) == 0
        read = {}
        for name in ("lotto", "pick3", "crypto", "shares"):
            with open(os.path.join(folder, f"{name}-w10.json")) as handle:
                read[name] = json.load(handle)
        # an older record stays a version-4 reading: it is not compared with a pipeline-3 one
        assert {name: (r["pipeline"], r["verdict"]["version"]) for name, r in read.items()} == {"lotto": (2, 4), "pick3": (3, 6), "crypto": (3, 5), "shares": (2, 4)}, read
        assert read["lotto"]["verdict"]["smallest_detected"]["measured"] == "2026-12-22" != read["pick3"]["verdict"]["smallest_detected"]["measured"]
        assert read["crypto"]["direct_tests"] == {"version": 1, "tests": []} and read["lotto"]["verdict"]["status"] == "above"


def made_up_moves(days, slots, rng, repeat=0.0, together=False, drift=False):
    """
    Market bins without any direction (days x slots), for the clustering test's own checks. repeat: the share of days
    whose moves keep the size of the day before (each with a new direction). together: every slot moves by the same size
    on a day, as coins do. drift: the outer bins grow steadily likelier over the history, day-to-day order apart.
    """
    size = rng.integers(0, 5, size=(days, 1 if together else slots))
    if drift:
        # from mostly small to mostly large moves over the whole history
        lean = np.linspace(-1, 1, days)[:, None]
        size = np.clip(np.floor(5 * rng.random(size.shape) ** np.exp(-0.8 * lean)), 0, 4).astype(int)
    size = np.broadcast_to(size, (days, slots)).copy()
    for t in np.flatnonzero(rng.random(days) < repeat):
        if t:
            size[t] = size[t - 1]
    up = rng.random((days, slots)) < 0.5
    return np.where(up, 5 + size, 4 - size)


def _self_check_cluster(histories=120):
    """
    size_cluster_test on made-up days: a planted clustering is found, days without order are not called clustered - with
    the slots moving on their own, moving together, and on a slow drift. A few hundred shuffles a history (seconds); the
    rates of the build are in the comment.
    """
    rng = np.random.default_rng(28)
    moves = made_up_moves(1000, 5, rng, repeat=0.3)
    found = size_cluster_test(moves, permutations=500)
    assert found["clusters"] and 0.2 < found["size"] < 0.4 and found["p"] == found["p_holm"] < 0.01, found
    assert found == size_cluster_test(moves, permutations=500), "the same days read the same"
    # the direction is not read: every move turned round gives the same figures
    assert size_cluster_test(9 - moves, permutations=500) == found
    assert size_cluster_test(moves[:99]) is None and size_cluster_test(np.full((200, 5), 4)) is None
    alarms = {}
    for name, how in (("apart", {}), ("together", {"together": True}), ("drifting", {"drift": True, "together": True})):
        alarms[name] = sum(size_cluster_test(made_up_moves(1000, 5, rng, **how), permutations=200)["clusters"] for _ in range(histories))
        # 1% of 120 is 1.2; six or more has a chance of 0.2%
        assert alarms[name] <= 5, (name, alarms)
    # the drift is what the blocks are for: shuffled freely, the same histories read as clustered
    drifting = [made_up_moves(1000, 5, rng, drift=True) for _ in range(10)]
    assert sum(size_cluster_test(m, block=500, permutations=200)["clusters"] for m in drifting) >= 5
    # smallest_detected is what it says: histories with that clustering planted are found about 80% of the time
    sees = size_cluster_test(made_up_moves(1000, 5, rng, together=True), permutations=500)["smallest_detected"]
    seen = sum(size_cluster_test(made_up_moves(1000, 5, rng, repeat=sees, together=True), permutations=200)["clusters"] for _ in range(60)) / 60
    assert 0.6 <= seen <= 0.95, (sees, seen)
    return f"a planted clustering is found, days in random order ring in {sum(alarms.values())} of {3 * histories} histories, a size of {sees:.2f} seen in {seen:.0%}"


def _self_check_features_and_split():
    """
    Pipeline 2 (22 Dec 2026): a window's order-aware columns against a count by hand, on a set game and a positional
    one; the count columns are what they were; the purge at the split.
    """
    rng = np.random.default_rng(12)
    lotto = [sorted(int(v) for v in rng.choice(range(1, 46), size=6, replace=False)) for _ in range(60)]
    X = window_features("lotto", lotto, 10)
    assert X.shape == (51, 45 + ORDER_LAGS), X.shape
    for start in (0, 17, 50):
        chunk = lotto[start:start + 10]
        assert np.allclose(X[start, :45], [sum(n in draw for draw in chunk) / 10 for n in range(1, 46)])
        for lag in range(1, ORDER_LAGS + 1):
            by_hand = statistics.fmean(len(set(lotto[t]) & set(lotto[t - lag])) / 6 for t in range(start + lag, start + 10))
            assert abs(X[start, 44 + lag] - by_hand) < 1e-12, (start, lag)
    # a history in which every draw keeps two numbers of the one before shows in the lag-1 column and in no count
    kept = planted_draws("lotto", "serial", 1.0, 5, 400)
    fair = planted_draws("lotto", "fair", 0, 5, 400)
    assert all(len(draw) == 6 == len(set(draw)) and draw == sorted(draw) and 1 <= draw[0] and draw[-1] <= 45 for draw in kept)
    assert min(len(set(a) & set(b)) for a, b in zip(kept[1:], kept)) >= 2
    kept_x, fair_x = window_features("lotto", kept, 10), window_features("lotto", fair, 10)
    assert kept_x[:, 45].mean() > 0.36 and abs(fair_x[:, 45].mean() - 6 / 45) < 0.02, (kept_x[:, 45].mean(), fair_x[:, 45].mean())
    assert abs(kept_x[:, :45].mean() - fair_x[:, :45].mean()) < 1e-12, "the counts of a window sum to the same either way"
    # positional: per slot, the same value as the draw `lag` back
    pick3 = [[int(v) for v in rng.integers(0, 10, size=3)] for _ in range(40)]
    P = window_features("pick3", pick3, 10)
    assert P.shape == (31, 30 + 3 * ORDER_LAGS), P.shape
    for start in (0, 30):
        for lag in range(1, ORDER_LAGS + 1):
            for slot in range(3):
                by_hand = statistics.fmean(float(pick3[t][slot] == pick3[t - lag][slot]) for t in range(start + lag, start + 10))
                assert abs(P[start, 30 + (lag - 1) * 3 + slot] - by_hand) < 1e-12, (start, lag, slot)
    stuck = planted_draws("pick3", "serial", 1.0, 2, 300)
    assert all(any(a == b for a, b in zip(x, y)) for x, y in zip(stuck[1:], stuck))
    hot = np.array(planted_draws("pick3", "frequency", 3.0, 2, 3000))
    assert all(np.bincount(hot[:, slot], minlength=10).max() / 3000 > 0.2 for slot in range(3)), "one value per slot, 3x: 0.25"
    hot = np.array(planted_draws("lotto", "frequency", 2.0, 2, 3000))
    counts = np.sort(np.bincount(hot.ravel(), minlength=46)[1:])
    assert counts[-PLANT_HOT:].min() > 1.4 * counts[:-PLANT_HOT].mean() and all(len(set(row)) == 6 for row in hot.tolist())
    # windows no longer than a lag have no pair at that lag: the column is 0, nothing breaks; a history shorter
    # than the window gives no rows, as before
    assert window_features("lotto", lotto, 2).shape == (59, 48) and not window_features("lotto", lotto, 2)[:, 46:].any()
    assert len(window_features("lotto", lotto[:5], 10)) == 0
    # the split: with the purge no fitted window holds a draw a scored window holds; the held-out side is untouched
    X, y, order = dataset_of("lotto", 10, planted_draws("lotto", "fair", 0, 1, 1000), planted_draws("lotto", "fair", 0, 2, 1000))
    tagged = np.column_stack([X, order])
    plain_train, _, plain_test, plain_y = chronological_split(tagged, y, order)
    train, _, test, test_y = chronological_split(tagged, y, order, purge=9)
    assert plain_train[:, -1].max() + 9 >= plain_test[:, -1].min(), "without it the last training windows reach into the test draws"
    assert train[:, -1].max() + 9 < test[:, -1].min() and np.array_equal(test, plain_test) and np.array_equal(test_y, plain_y)
    assert len(plain_train) - len(train) == 18
    shape = split_shape(order, 10, X.shape[1])
    assert shape == {"windows_train": 1486, "windows_test": 496, "features": 48, "windows_purged": 18,
                     "windows_fitted": 1468, "independent_windows_test": 49.6}, shape
    # compare() is the path of both the control histories and the planted control, and it purges
    results, compared = compare(X[:, :2], y, order, 10, 0, True)
    assert compared == {**shape, "features": 2} and set(results) == set(classifiers(skip_quantum=True)), compared


def _self_check_planted(seeds=(1, 2, 3, 4, 5, 6)):
    """
    The planted positive control, end to end on the lotto shape (1000 draws, window 10, the classical suite, six
    seeds: about a minute). A serial dependence Q2 must see AND tell from a marginal; a frequency bias it must see
    and must NOT call temporal; a fair history it must not see anything in. Pipeline 1 read this serial plant
    0.69 - inside the shuffled control's bound, so never "above".
    """
    cache = {}
    serial = planted_record("lotto", "serial", 0.35, list(seeds), null_runs=cache)
    v = serial["verdict"]
    assert v["status"] == "above" and v["above_null_band"] and v["survives_marginals_control"], verdict_line(serial)
    assert v["real_max_of_suite_mean"] > 0.8 and v["shuffled_max_of_suite_mean"] < v["null_threshold"], verdict_line(serial)
    assert serial["shape"]["windows_purged"] == 18 and serial["shape"]["features"] == 48 and v["pipeline"] == PIPELINE_VERSION
    frequency = planted_record("lotto", "frequency", 2.0, list(seeds), null_runs=cache)
    f = frequency["verdict"]
    # never "above", whichever of the two the shuffled bound gives: on six seeds (k 2.86) it can lie past 1 (2026-12-28)
    assert f["status"] in ("above band, not shuffled", "cannot be decided") and f["above_null_band"], verdict_line(frequency)
    assert (f["status"] == "cannot be decided") == (f["shuffled_threshold"] >= 1) and not f["survives_marginals_control"], verdict_line(frequency)
    assert f["shuffled_max_of_suite_mean"] > f["null_threshold"], "a frequency bias survives the reordering"
    assert f["null_max_of_suite_mean"] == v["null_max_of_suite_mean"], "one null band for both plants"
    # the negative control: a third fair history against the same fair ones stays under the bound
    nothing = planted_draws("lotto", "fair", 0, 2001, 1000)
    fair = [_best_folded(compare(*dataset_of("lotto", 10, nothing, planted_draws("lotto", "fair", 0, seed, 1000)), 10, seed, True)[0])
            for seed in seeds]
    assert statistics.fmean(fair) < v["null_threshold"], (fair, v["null_threshold"])
    # the plants of this check are at or above what the table says Q2 sees on this shape
    floor = SMALLEST_DETECTED["suites"]["classical"].get("lotto")
    if floor:
        assert floor["serial"] is not None and floor["serial"] <= 0.35 and floor["frequency"] is not None and floor["frequency"] <= 2.0, floor
    return (f"serial 0.35 above ({v['real_max_of_suite_mean']:.3f} over bounds {v['null_threshold']:.3f} and "
            f"{v['shuffled_threshold']:.3f}), frequency 2x above the band and not temporal ({f['real_max_of_suite_mean']:.3f}, "
            f"reordered {f['shuffled_max_of_suite_mean']:.3f}), a fair history {statistics.fmean(fair):.3f} under {v['null_threshold']:.3f}")


def _self_check_svm_scored_on_decision():
    """
    21 Dec 2026: the rbf_svm's AUC is the AUC of its decision function, not of libsvm's probability=True Platt
    probability (which can come out flat or inverted); its balanced accuracy is SVC.predict's (decision above
    zero). The other models keep predict_proba and the report keeps its keys.
    """
    rng = np.random.RandomState(4)
    X = rng.standard_normal((240, 3))
    y = (X[:, 0] + 0.8 * rng.standard_normal(240) > 0.6).astype(int)
    suite = classifiers(skip_quantum=True, seed=0)
    svm = suite["rbf_svm"]()
    assert not svm.steps[-1][1].probability, "the rbf_svm is built without libsvm's probability"
    result = score(svm, X[:180], y[:180], X[180:], y[180:])
    assert set(result) == {"auc", "balanced_accuracy"}, result
    decision = svm.decision_function(X[180:])
    assert result["auc"] == float(roc_auc_score(y[180:], decision)), result
    assert result["balanced_accuracy"] == float(balanced_accuracy_score(y[180:], svm.predict(X[180:]))), result
    logistic = suite["logistic"]()
    result = score(logistic, X[:180], y[:180], X[180:], y[180:])
    assert result["auc"] == float(roc_auc_score(y[180:], logistic.predict_proba(X[180:])[:, 1])), result


def run_game(game, window, draws, seeds, skip_quantum):
    """
    One game's record: the three comparisons over the seeds, and the verdict. Writes nothing - main() does - so a
    check can run a game into a folder of its own. shape is the first run's; every run of a game is cut from the
    same history, --draws and --window, so a run whose shape differs is a bug: it is recorded (shape_mismatch) and
    the run goes on, rather than an assert costing the rest of the Sunday's games over metadata (27 Oct 2026).
    """
    record = {"game": game, "window": window, "draws": draws,
              "repetitions": len(seeds), "seeds": seeds, "quantum": not skip_quantum, "pipeline": PIPELINE_VERSION,
              "generated_at": datetime.now().isoformat(timespec="seconds"), "runs": {}}
    for name in COMPARISONS:
        per_seed = []
        for seed in seeds:
            results, shape = run_comparison(game, name, window, seed, draws, skip_quantum)
            per_seed.append(results)
            if "shape" not in record:
                record["shape"] = shape
            elif shape != record["shape"]:
                record.setdefault("shape_mismatch", []).append({"comparison": name, "seed": seed, **shape})
        record["runs"][name] = per_seed
        print(f"  {name}:")
        for label in per_seed[0]:
            aucs = [run[label]["auc"] for run in per_seed if "auc" in run[label]]
            if not aucs:
                print(f"    {label:<20} failed: {per_seed[0][label].get('error')}")
                continue
            spread = f" +/- {statistics.stdev(aucs):.3f}" if len(aucs) > 1 else ""
            print(f"    {label:<20} AUC {statistics.fmean(aucs):.3f}{spread}")
    record["verdict"] = compute_verdict(record)
    # the direct tests beside Q2's verdict: the market games' clustering of the size of moves (None = not available)
    try:
        record["direct_tests"] = direct_tests(game, draws)
    except Exception as exc:
        # an hour of Q2 is not lost over it: the record says there is none
        record["direct_tests"] = None
        print(f"  the direct test failed: {type(exc).__name__}: {exc}")
    return record


def repetitions_error(games, repetitions, market_repetitions):
    """
    Each game's own count of seeds (repetitions_for: --market-repetitions included) must be 2 to 999: one run has
    no spread, so no band; and the null side's second fair history is seed + 1000 inside the week's 10,000-seed
    block (control_seed), so from 1000 seeds on a null history would be another seed's negative one. The message
    for the first game outside that, or None. main() checks it before the first game runs, not an hour in.
    """
    for game in games:
        count = repetitions_for(game, repetitions, market_repetitions)
        if not 2 <= count <= 999:
            return f"{game} would run {count} repetitions: -n and --market-repetitions must give every game 2 to 999"
    return None


# What each status means, for the log under its numbers
MEANING = {
    "too few draws": "the history gives fewer held-out windows than the power rule asks for, so this record cannot "
                     "show evidence either way - fixed by the history's length before the run, not by these AUCs.",
    "failed": "a comparison scored fewer than 2 seeds (see the errors above), so there is no band to read: "
              "not a negative result, no result.",
    "within": "no evidence: the real comparison does not clear the bound one run on two histories known to be "
              "identical in law stays under. That rules out only what this experiment can see (smallest_detected).",
    "above band, not shuffled": "the real draws differ from fair ones, but not clearly more than the same draws "
                                "reordered: frequencies or a rule explain it, and whether the order adds to it this "
                                "test cannot tell.",
    "cannot be decided": "a bound the real draws were held against is not under the highest score there is, so no "
                         "data could have passed it: no result, neither for nor against an order.",
    "above": "above both controls. Before calling this evidence, check the README's list: rule changes in the "
             "window, range changes, sorted-versus-drawn order, missing or duplicated records, and the synthetic "
             "generator itself.",
}


def main():
    parser = argparse.ArgumentParser(
        prog="Randomness discrimination",
        description="Can a classifier tell real draw windows from fair simulated ones? (README roadmap item 6, Q2)")
    parser.add_argument("-g", "--games", default="lotto", help='Comma-separated games (default lotto)')
    parser.add_argument("-w", "--window", type=int, default=10, help="Draws per window (default 10)")
    parser.add_argument("-n", "--repetitions", type=int, default=20,
                        help="Independent synthetic histories, 2 to 999 (default 20, the Sunday plan's since 1 Nov 2026)")
    parser.add_argument("--seed", default="1",
                        help='First seed; repetitions count up from it. "weekly" = a fresh block of seeds every ISO week '
                             '(the Sunday plan, since 13 Oct 2026); a number reproduces a run')
    parser.add_argument("--market-repetitions", type=int, default=0,
                        help="Repetitions for the market games (crypto, shares and their week games); 0 = -n")
    parser.add_argument("--draws", type=int, default=1000,
                        help="Use only the most recent N draws, where the rules have not changed (0 = all)")
    parser.add_argument("--skip-quantum", action="store_true", help="Classical suite only (much faster)")
    parser.add_argument("--reanalyze", action="store_true",
                        help="Recompute the verdicts of saved records under the current rule and exit")
    args = parser.parse_args()

    if args.reanalyze:
        return reanalyze()

    games = [g.strip() for g in args.games.split(",") if g.strip()]
    unknown = [g for g in games if g not in GAME_CONFIG]
    if unknown:
        print(f"Unknown games: {', '.join(unknown)}")
        return 1
    wrong = repetitions_error(games, args.repetitions, args.market_repetitions)
    if wrong:
        parser.error(wrong)

    os.makedirs(RESULT_DIR, exist_ok=True)
    first_seed = control_seed(args.seed)
    for game in games:
        repetitions = repetitions_for(game, args.repetitions, args.market_repetitions)
        seeds = list(range(first_seed, first_seed + repetitions))
        print(f"\n{game}: window {args.window} draws, newest {args.draws or 'all'} draws, "
              f"{repetitions} repetitions (seeds {seeds[0]}..{seeds[-1]})")
        record = run_game(game, args.window, args.draws, seeds, args.skip_quantum)
        with open(os.path.join(RESULT_DIR, f"{game}-w{args.window}.json"), "w") as handle:
            json.dump(record, handle, indent=2)

        verdict = record["verdict"]
        print(f"  best-of-suite per repetition, mean over seeds: {verdict_line(record)}")
        if record.get("shape_mismatch"):
            print(f"  WARNING: {len(record['shape_mismatch'])} runs were cut to another shape than the first "
                  f"({record['shape']}): shape_mismatch in the record")
        print(f"  -> {verdict['status']}: {MEANING[verdict['status']]}")
        if verdict["status"] == "within" and verdict.get("smallest_detected"):
            print(f"     {smallest_detected_line(verdict['smallest_detected'])}")
        for test in (record["direct_tests"] or {}).get("tests", []):
            print(f"  direct test, {test['name']}: {'clusters' if test['clusters'] else 'no clustering shown'}, size "
                  f"{test['size']:+.3f} (p {test['p']:.4f}, seen from {test['smallest_detected']:.3f} on, blocks of "
                  f"{test['block']}, {test['draws']} draws) - says nothing about up or down")
    print(f"\nRecords written to {os.path.relpath(RESULT_DIR)}/")
    return 0


if __name__ == "__main__":
    # The same process.lock every other entry point takes (imported from
    # HyperoptStatistics so the rule lives in one place): the scheduler and a
    # hand-run runPredictor.sh both decide from it whether the box is busy, and
    # a control run is a full backtest per history. A live lock means exit, as
    # for the tuners - the scheduler queues the job behind the holder.
    if is_running():
        print("Another instance is already running. Exiting.")
        sys.exit(1)
    if not create_lock():
        print("Failed to create lock file. Exiting.")
        sys.exit(1)
    try:
        sys.exit(main())
    finally:
        remove_lock()
