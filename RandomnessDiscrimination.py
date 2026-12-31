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
widens by itself when the seeds are few, so give a hand run its 20 seeds too
(and, since 31 Dec 2026, its 39 fair histories and 20 reorderings - the
defaults of --histories and --reorderings):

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

THE BAR since 30 Dec 2026 (pipeline 4, verdict version 7, every game). The
real history was read on its MEAN over the seeds and held against a bound for
ONE run on a fair history. That is not like with like: a mean over the seeds
moves far less than a single run, so the bar stood too high (0 of 200 fair
histories passed it). Both bounds now come from histories read exactly as the
real one is - --histories fair histories for the null bound and as many
reorderings of the real history for the shuffled one, each compared with every
seed's fair history and read on its mean over those seeds (the block above
GRID_VERDICT_VERSION). A game is then 2 x histories x seeds + seeds
comparisons, 820 at 20 x 20, which run side by side in a pool of processes
(--jobs, Lanes).

THE BAR since 31 Dec 2026 (pipeline 5, verdict version 8, every game). The
null bound of version 7 was "mean + k sd" of 20 fair-history means, which is
right for means that spread as a normal curve does. They do not: they are
skewed to the right, and more fair histories passed the bar than the 2.3% it
aims at (3.9% of 600, measured 2026-12-31). The real history is now held against the fair histories by its RANK
among them: with --histories 39 fair histories it reads above the band when
its mean is above all 39 - "above 39 of 39 fair histories". If the real
history is one more draw of the fair generator, the 40 means can come in any
order with the same chance, so that happens 1 time in 40 (RANK_ONE_IN)
whatever their shape: no curve is assumed. A fair history that ties with the
real one counts against it. Under 39 fair histories scored the rank cannot
decide at that level and the record reads "failed". The reorderings' bound
is version 7's, from --reorderings reorderings (20), a count of its own. A
game is then seeds x (histories + reorderings + 1) comparisons, 1,200 at
20 x (39 + 20 + 1) (the block above RANK_VERDICT_VERSION).
"""

import argparse
import contextlib
import io
import json
import math
import multiprocessing
import os
import statistics
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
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
# 4 = the two controls as grids (2026-12-30, every game): 20 fair histories and as many reorderings of the
# real one (one count for both then, --histories), each compared with every seed's fair history, stored compactly (compact_grid). The features, the split and
# the suite are pipeline 3's; what changed is what the real history is held against (GRID_VERDICT_VERSION). A record of
# pipeline 4 is not compared with an older one.
# 5 = the null bound by rank (2026-12-31, every game): NULL_HISTORIES fair histories and REORDERINGS reorderings, two
# counts of their own ("histories" and "reorderings" in the record), compared and stored as pipeline 4's grids are.
# What changed is the null bound alone (RANK_VERDICT_VERSION). A record of pipeline 5 is not compared with an older one.
PIPELINE_VERSION = 5
# The false-alarm level of the null leg since pipeline 5, as "1 in": a fair history in the real one's place reads above
# the band at most 1 time in RANK_ONE_IN. 40 = 2.5%, beside the 2.3% the normal bound of before aimed at (and missed).
RANK_ONE_IN = 40
# M, the fair histories the real one is ranked among (--histories): RANK_ONE_IN - 1 = 39, the fewest that can decide at
# that level - the real history must then be above every one of them. (Pipeline 4: 20, for both controls.)
NULL_HISTORIES = RANK_ONE_IN - 1
# R, the reorderings of the real history the shuffled bound is made from (--reorderings), its own count since
# pipeline 5: 20 as the seeds are 20, k = 2.19, and the bound's own standard error is 0.42 of the reorderings' sd.
REORDERINGS = 20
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
    return table_of(window_features(game, positive_draws, window), window_features(game, negative_draws, window))


def table_of(x_positive, x_negative):
    """
    (X, y, order) from the window features of two histories (window_features), class 1 and class 0: dataset_of's
    second half, on its own since 2026-12-30 so that a history compared with many others is cut into windows once.
    """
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
    return dataset_of(game, window, history_draws(game, *positive, window, draws_kept),
                      history_draws(game, *negative, window, draws_kept))


def history_draws(game, kind, seed, window, draws_kept):
    """One control history as this experiment reads it: kind "real", "synthetic" or "shuffled", the newest draws_kept draws."""
    # draws_kept goes INTO control_draws, not after it: see the note in
    # src/ControlHistories.control_draws - shuffling the whole history
    # and then taking its tail samples every era the game ever had, which
    # silently breaks the one property the shuffled control must keep.
    # a market's shuffled control is reordered inside the training part and inside the held-out part (2026-12-28)
    parts = (lambda count: first_heldout_draw(count, window)) if kind == "shuffled" and helpers.is_market_game(game) else None
    _, all_draws = control_draws(game, kind, seed, recent=draws_kept, split=parts)
    return all_draws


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
    # sides independent where both are generated. The three legs of a record,
    # in this order; the history pair per seed is how pipelines 1 to 3 ran
    # them (run_comparison) - since pipeline 4 the two controls are grids of
    # histories (run_game).
    "real_vs_synthetic": (("real", 0), ("synthetic", 0)),
    "synthetic_vs_synthetic": (("synthetic", 1000), ("synthetic", 0)),
    "shuffled_vs_synthetic": (("shuffled", 0), ("synthetic", 0)),
}


def run_comparison(game, name, window, seed, draws_kept, skip_quantum):
    """One comparison as pipelines 1 to 3 ran it, a history pair per seed. run_game goes through run_legs since pipeline 4."""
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


# --- the comparisons of a game, side by side ------------------------------------
# Since pipeline 4 (2026-12-30) a game is 2 x histories x seeds + seeds comparisons - 820 at 20 x 20 - so they run in
# a pool of processes (--jobs). Measured that day on the main server, one thread a process: a comparison of the seven
# models on 1000 draws costs 10 s of one core (8 of them the variational classifier; the five classical models 2.4 s),
# on the short games 2.6 to 4.9 s; a child holds 225 MB at its peak. The Sunday run of eleven games at 20 x 20 is
# 69,800 core-seconds: about 85 minutes on 14 processes. Since pipeline 5 (2026-12-31) a game is seeds x (histories +
# reorderings + 1) comparisons - 1,200 at 20 x (39 + 20 + 1), 1.46 times as many: by the same costs about 102,000
# core-seconds and two hours on 14 processes (worked out from the figures above, not measured).
#   spawn      never fork: a parent that ran OpenMP or CUDA work segfaults forked children, and a plain Pool then hangs.
#              ProcessPoolExecutor raises instead; a broken pool is rebuilt POOL_RESTARTS times for the tasks left.
#   one thread a child: the random forest asks for every core (n_jobs=-1) and the BLAS does too, so `jobs` children
#              would each start that many threads. THREAD_LIMITS are set to 1 in this process's environment while it
#              hands in tasks - a spawned child takes the environment over before it loads numpy - and put back after.
#   the order  a result is filed by its task's index, never by when it came back, and a comparison's seeds are its
#              own (the classifier seed, the histories' seeds): a record does not depend on --jobs.
#   failures   an exception in a task is that task's result ("error", text): one failed run, never a lost game.
#   orphans    a child whose parent is gone (killed, stopped from the Jobs page) ends itself within WATCH_SECONDS:
#              a worker of this pool waits on its queue for ever otherwise.
THREAD_LIMITS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "LOKY_MAX_CPU_COUNT")
POOL_RESTARTS = 2
WATCH_SECONDS = 5
BROKEN_POOL_SECONDS = 2      # how long a broken pool's thread gets to end by itself (Lanes.close)
PROGRESS_EVERY = 50


def default_jobs():
    """--jobs when it is not given: the cores this process may use minus 2, at least 1."""
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:
        cores = os.cpu_count() or 1
    return max(1, cores - 2)


@contextlib.contextmanager
def one_thread_children():
    """THREAD_LIMITS at 1 in the environment while children are started, the former values back after."""
    kept = {name: os.environ.get(name) for name in THREAD_LIMITS}
    os.environ.update({name: "1" for name in THREAD_LIMITS})
    try:
        yield
    finally:
        for name, value in kept.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _child_start(parent):
    """A pool child's first call: watch the parent and end with it (the block above, orphans)."""
    def watch():
        while os.getppid() == parent:
            time.sleep(WATCH_SECONDS)
        os._exit(1)
    threading.Thread(target=watch, daemon=True).start()


def _guarded(function, task):
    """A task's result as ("ok", value) or ("error", "Type: message"): what Lanes.run returns per task."""
    try:
        return "ok", function(task)
    except Exception as exc:
        return "error", f"{type(exc).__name__}: {exc}"


class Lanes:
    """
    The processes a run's tasks are spread over (the block above): Lanes(jobs).run(function, tasks) gives one
    ("ok", value) or ("error", text) per task, in the tasks' order. jobs 1: no pool, every task in this process, on
    as many threads as the models take themselves. The pool is started at the first run() and kept until close(),
    so the games of one run share it. function and tasks must pickle (a module-level function, plain arguments).
    """

    def __init__(self, jobs=1):
        self.jobs = max(1, int(jobs))
        self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self, wait=True, broken=False):
        pool, self._pool = self._pool, None
        if pool is None:
            return
        if broken:
            # 2026-12-30, found by killing a child in mid-run on Python 3.10.12: the game was finished in a new pool
            # and its record was right, but this process never ended. The broken pool's feeder thread stays in the
            # write of a task (a comparison's two tables, 0.2 to 1.2 MB, into a pipe of 64 kB) that no child reads
            # any more; the pool's own thread waits for the feeder, and the interpreter for that thread at its
            # exit. CPython closes the pipe's reading end itself from 3.11.5 on (gh-94777); the same here for the
            # older ones. Only when the pool's thread has not ended by itself: it does within milliseconds when no
            # write is stuck, and then nothing is touched (the feeder closes that end itself as it ends, and two
            # closes at once could hit each other).
            try:
                thread = getattr(pool, "_executor_manager_thread", None)
                if thread is not None:
                    thread.join(BROKEN_POOL_SECONDS)
                    if thread.is_alive():
                        pool._call_queue._reader.close()
            except Exception:
                pass
        try:
            pool.shutdown(wait=wait, cancel_futures=True)
        except TypeError:
            pool.shutdown(wait=wait)      # a Python before 3.9 has no cancel_futures

    def run(self, function, tasks, each=None):
        """each(done): called in this process after every task, with the count of tasks done so far."""
        tasks = list(tasks)
        results = [None] * len(tasks)
        done = 0
        if self.jobs <= 1:
            for index, task in enumerate(tasks):
                results[index] = _guarded(function, task)
                if each:
                    each(index + 1)
            return results
        left, why = list(range(len(tasks))), ""
        with one_thread_children():
            for attempt in range(POOL_RESTARTS + 1):
                if not left:
                    break
                if self._pool is None:
                    self._pool = ProcessPoolExecutor(max_workers=self.jobs, mp_context=multiprocessing.get_context("spawn"),
                                                     initializer=_child_start, initargs=(os.getpid(),))
                futures, again = {}, set(left)
                try:
                    for index in left:
                        futures[self._pool.submit(_guarded, function, tasks[index])] = index
                except BrokenProcessPool as exc:
                    why = f"{type(exc).__name__}: {exc}"      # the tasks not handed in stay in `again`
                for future in as_completed(futures):
                    index = futures[future]
                    try:
                        results[index] = future.result()
                    except BrokenProcessPool as exc:
                        why = f"{type(exc).__name__}: {exc}"
                        continue
                    except Exception as exc:
                        # a task or a result that does not pickle: that task's failure
                        results[index] = ("error", f"{type(exc).__name__}: {exc}")
                    again.discard(index)
                    done += 1
                    if each:
                        each(done)
                left = sorted(again)
                if left:
                    # a child died (out of memory, a segfault): every task still out is run again in a new pool. The log
                    # says so (2026-12-30): a run that recovered said nothing, and its record is as if nothing happened,
                    # so a child killed for memory every Sunday would never have been seen.
                    print(f"  a process of the pool ended before its task did ({why}): {len(left)} of {len(tasks)} tasks "
                          f"{'are given up' if attempt == POOL_RESTARTS else 'run again in a new pool'}", flush=True)
                    self.close(wait=False, broken=True)
        for index in left:
            results[index] = ("error", f"the process pool broke {POOL_RESTARTS + 1} times, the last: {why}")
            done += 1
            if each:
                each(done)
        return results


def _history_task(task):
    """(game, kind, seed, window, draws kept) -> that control history's window features (history_draws, window_features)."""
    game, kind, seed, window, draws_kept = task
    # a pool child keeps its standard output to itself: the dropped-era note (ControlHistories.current_era) is said
    # once a process, and this run's own process said it when it read the real history
    in_child = multiprocessing.parent_process() is not None
    with contextlib.redirect_stdout(io.StringIO()) if in_child else contextlib.nullcontext():
        return window_features(game, history_draws(game, kind, seed, window, draws_kept), window)


def _compare_task(task):
    """(class 1's window features, class 0's, window, seed, skip_quantum) -> compare()'s (results, shape)."""
    x_positive, x_negative, window, seed, skip_quantum = task
    return compare(*table_of(x_positive, x_negative), window, seed, skip_quantum)


def run_legs(legs, fair, seeds, window, skip_quantum, lanes, log=None):
    """
    The comparisons of a record, on window features already built. legs: {comparison name: [history, ...]}, one
    history for the real leg and the M histories of a grid for a control; fair: the fair history of every seed, in
    the seeds' order. A history is Lanes.run's ("ok", window features) or ("error", text). Every history of every leg
    is compared with every seed's fair history, the classifier seed being that seed. Returns {name: [[(results,
    shape) per seed] per history]}; a comparison that failed, or whose history did, has an "error" per classifier
    and no shape. The one path of run_game, planted_record and power_table.
    """
    suite = list(classifiers(skip_quantum))
    failed = lambda text: ({label: {"error": text} for label in suite}, None)
    out = {name: [[None] * len(seeds) for _ in histories] for name, histories in legs.items()}
    plan, tasks = [], []
    for name, histories in legs.items():
        for row, history in enumerate(histories):
            for column, seed in enumerate(seeds):
                wrong = next((side[1] for side in (history, fair[column]) if side[0] != "ok"), None)
                if wrong is not None:
                    out[name][row][column] = failed(f"no history to compare: {wrong}")
                else:
                    plan.append((name, row, column))
                    tasks.append((history[1], fair[column][1], window, seed, skip_quantum))
    started = time.time()

    def each(done):
        if log and done % PROGRESS_EVERY == 0 and done < len(tasks):
            log(f"    {done} of {len(tasks)} comparisons, {time.time() - started:.0f} s")

    for (name, row, column), (state, value) in zip(plan, lanes.run(_compare_task, tasks, each)):
        out[name][row][column] = value if state == "ok" else failed(value)
    return out


def compact_grid(models, history_seeds, rows):
    """
    A control's grid as the record keeps it (pipeline 4 and later): {"grid": True, "models": the classifiers, "history_seeds":
    the M histories' seeds, "auc": M lists (a history) of n lists (a seed, the record's "seeds" order) of one AUC per
    model at 4 decimals - None where that fit failed -, "errors": the fits that failed}. rows: [[results per seed] per
    history], compare()'s results. 13 times the runs of pipeline 3 in about the size of its record; the balanced
    accuracy and the seconds of a control's fits are not kept (the real side keeps them, as before).
    """
    def auc4(entry):
        value = (entry or {}).get("auc")
        return round(float(value), 4) if isinstance(value, (int, float)) and math.isfinite(value) else None

    auc = [[[auc4(results.get(label)) for label in models] for results in row] for row in rows]
    return {"grid": True, "models": list(models), "history_seeds": [int(seed) for seed in history_seeds], "auc": auc,
            "errors": sum(value is None for row in auc for cell in row for value in cell)}


def grid_results(leg):
    """A stored grid (compact_grid) back as one {model: {"auc": ...}} per run, history by history: for the log's lines."""
    return [{label: ({"auc": value} if value is not None else {"error": "failed"}) for label, value in zip(leg["models"], cell)}
            for row in leg["auc"] for cell in row]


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
# Version 7 (2026-12-30), for every game's pipeline-4 records - a SERIES BREAK for every game, lottery and market: no
# bound, no control mean and no label of a version-7 record is comparable with an older one. Older records are read
# as they were (pipeline 1 and 2 by version 4, pipeline 3 by version 5 or 6).
#   what was wrong  versions 2 to 6 held the real MEAN over the n seeds against a bound for ONE further run, made from
#                   n single runs of the control. A mean of n runs on one history moves far less than a single run, so
#                   that was not like with like. Measured on 40 fair histories x 20 seeds per game shape with the seven
#                   models: a single run's sd is 0.039-0.048, that of a history's mean over 20 seeds 0.011-0.015; most
#                   of a run's spread is history-x-seed noise that the mean over the seeds removes. 0 of 200 fair
#                   histories passed the bar (a bound of this coverage lets 2.3% pass), and it saw 35% of the planted
#                   histories at the ladders' edge where this rule sees 72% (the block above SMALLEST_DETECTED).
#   the rule        both bounds from histories read exactly as the real one is. The seeds are what they were: F_s is
#                   the fair history of seed s and the classifier seed of a comparison against F_s is s.
#     real leg      unchanged: the real history against F_s for every seed, n scores (a run's best 0.5 + |AUC - 0.5|
#                   of the suite), their mean.
#     null leg      a grid: M fair histories (seeds first + 1000 + m, the generator of the null's other side before),
#                   EACH compared with EVERY F_s, M x n runs; a history is read on its mean over the seeds, as the
#                   real one is: the M history means.
#     shuffled leg  a grid the same way: M reorderings of the real history (reordering seeds first + m, the reordering
#                   of before - for a market the split, re-cut control), each against every F_s.
#     the bounds    null bound = mean of the M null history means + band_factor(M) x their sd: the one-sided
#                   BAND_COVERAGE prediction bound for one further fair HISTORY read over the n seeds. A history's
#                   own part of the spread, which no number of seeds removes, is what the M means differ by: it stays
#                   in the bound. Its standard error by the formula of before, M in the place of n. The shuffled bound the same way from the M
#                   reordering means, plus SHUFFLED_MARGIN_SE of its standard errors (the margin of version 3, kept).
#     the scale     a market game keeps the logit of version 5: every run's score to the logit (clipped at SCORE_TOP),
#                   the history means and the real mean taken there, the bounds there, all given back as AUCs. A
#                   lottery game stays on the AUC scale.
#     the statuses  unchanged in meaning. failed = fewer than 2 real seeds scored, or fewer than 2 null histories, or
#                   fewer than 2 reorderings; a history counts when at least one of its seeds scored, and its mean is
#                   over the seeds that did.
#   the rank        beside the bound, the exact place of the real history among the M + 1: how many of the null
#                   history means, and of the reordering means, are at or above the real mean.
#   what is left    the F_s are shared by the real history and every control history, so their part of the noise is
#                   common to all M + 1 means: the bound takes the control histories as exchangeable with the real
#                   one given the F_s, which fair histories are and reorderings are when the order carries nothing.
GRID_VERDICT_VERSION = 7
# Version 8 (2026-12-31), for every game's pipeline-5 records - a SERIES BREAK for every game: the null bound, the
# null flag and the label of a version-8 record are not comparable with an older one. Older records are read as they
# were (pipeline 4 by version 7, number for number).
#   what was wrong  version 7's null bound is "mean + k sd" of the M = 20 fair-history means: the BAND_COVERAGE bound
#                   for one further mean IF the means spread as a normal curve does. They are skewed to the right
#                   (+0.3 to +0.8 on the grid run of 2026-12-30), and 4.7% +/- 0.7 of the fair histories passed a bar
#                   that aims at 2.3% (10 of 200, the block above SMALLEST_DETECTED_4; on 600 fair histories a day
#                   later 3.9%, the block above SMALLEST_DETECTED). No k repairs that for every
#                   game shape: the skew differs from game to game, and 20 means do not measure it (a skewness from
#                   20 values has a standard error of about 0.5).
#   the rule        the real history's RANK among the fair ones; no curve is assumed. The null leg is version 7's grid:
#                   M fair histories (--histories, seeds first + 1000 + m), each compared with every F_s and read on
#                   its mean over the seeds. With m of them scored and `above` = how many of their means are AT OR
#                   ABOVE the real mean (rank_bound):
#                       allowed = (m + 1) // RANK_ONE_IN - 1     0 at 39 to 78 histories, 1 at 79 to 118
#                       above the band = above <= allowed        (1 + above) / (m + 1) <= 1 / RANK_ONE_IN, in whole numbers
#                   If the real history is one more draw of the fair generator, the m + 1 means are exchangeable -
#                   every order of them is as likely as any other - so it passes at most 1 time in RANK_ONE_IN
#                   whatever their distribution, and exactly 1 time in 40 at 39 histories without ties.
#     the bound     null_threshold = the fair-history mean the real one must be strictly above: the (allowed + 1)-th
#                   highest of the m (the highest at 39), given back as an AUC for a market game. A rank has no k and
#                   no standard error: band_k and null_threshold_se are None. null_threshold_normal keeps version 7's
#                   bound over the same m means beside it: context, never deciding.
#     ties          a fair history whose mean equals the real one counts against the real one, so a tie can only make
#                   the rule stricter. The means are compared unrounded, on the logit scale for a market game.
#     the real leg  as version 7's, but for one thing: its AUCs are read at the 4 decimals a grid keeps a control's
#                   at (compact_grid). A fair history in the real one's place then has exactly the mean it has as a
#                   row of the null grid - the exchangeability the rank rests on, to the last bit. A real mean moves
#                   by under 0.00005 with it.
#     shuffled leg  unchanged: mean of the reordering means + band_factor(R) x their sd + SHUFFLED_MARGIN_SE standard
#                   errors of that bound, from R reorderings (--reorderings, seeds first + m) - a count of its own.
#     failed        fewer than 2 real seeds scored, or fewer than RANK_ONE_IN - 1 fair histories (the rank has no bound
#                   at that level: allowed would be -1), or fewer than 2 reorderings. No bound, no rank, both flags
#                   False. At exactly 39 histories one fair history lost whole is therefore a failed record;
#                   --histories 40 to 78 keeps a reserve at the same allowed 0, a little stricter than 1 in 40.
#     the rest      undecidable, the statuses and their order, too few draws: as version 7.
#     same seeds    exactness needs the real history read over the SAME seeds as the fair ones, so both controls are
#                   read over the seeds the real history scored on and no other (grid_scores' columns). Sized
#                   2026-12-31 before that was built, by drawing from the measured rows of the 120 fair histories
#                   per lottery shape: a fair history in the real one's place that ALONE lost seeds, ranked among
#                   histories read over all 20, passed 2.5-2.7% at 19 of 20 seeds, 2.7-3.6% at 15, 3.1-5.7% at 10 and
#                   11-20% at 2 (normal draws on the variance parts of 16 of the histories gave more: 2.6-2.8%,
#                   3.1-4.2%, 4.4-7.6% and 16-25%). A seed lost by every history alike (its F_s could not be built)
#                   costs nothing: 2.52% +/- 0.08 with one seed in ten missing. With the controls read over the real
#                   one's seeds: 1 in 40 within the sampling error at 19, 15 and 10 of 20.
#   what is left    a fair history that lost seeds the real one scored on is a mean over fewer runs and not quite
#                   one of the same kind (main_game's WARNING lines say so); it errs to the safe side: one of the 39
#                   read on 10 of 20 seeds gives 2.4-2.5%, on 2 seeds 2.1-2.3% (drawn from the same rows). The F_s are shared by the
#                   m + 1 histories, as before: they are exchangeable given the F_s. The rank is exact against the generator of the
#                   fair histories and nothing else: for a lottery game the drawing rule as synthetic_row draws it, for
#                   a market game a matched random walk - a real market that differs from that walk in its marginals
#                   passes the null leg for that reason, which is what the shuffled leg is for. The level is per game
#                   and run: over eleven games a fair history passes the null leg about once in four Sundays (11 / 40),
#                   before the shuffled leg and the too-few-draws rule. With 39 histories the smallest p there is, is
#                   0.025: the rank says "above all 39", never by how much. What the rule sees: SMALLEST_DETECTED.
RANK_VERDICT_VERSION = 8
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


def rank_bound(means, real_mean, one_in=RANK_ONE_IN):
    """
    Version 8's null leg on the fair-history means (the block above RANK_VERDICT_VERSION): (above, allowed, passes,
    threshold) - how many of the means are at or above real_mean, how many may be, above <= allowed, and the mean the
    real one must be strictly above (the (allowed + 1)-th highest; passes is real_mean > threshold, said in whole
    numbers). None when the means are fewer than one_in - 1: the rank cannot decide at 1 in one_in. The values as they
    are, unrounded, on the scale the caller compares on.
    """
    one_in = int(one_in)
    if one_in < 2:
        raise ValueError(f"1 in {one_in} is no level: one_in must be 2 or more")
    allowed = (len(means) + 1) // one_in - 1
    if allowed < 0:
        return None
    above = sum(value >= real_mean for value in means)
    return int(above), int(allowed), bool(above <= allowed), sorted(means, reverse=True)[allowed]


def compute_verdict(record, few_windows=FEW_WINDOWS, one_in=RANK_ONE_IN):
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

    A record of pipeline 4 (2026-12-30) is read by version 7 and one of pipeline
    5 (2026-12-31) by version 8, both in compute_grid_verdict: their two
    controls are grids of histories. Everything below is the rule of the older
    records and reads them as it always did. one_in: version 8's level, 1 in
    RANK_ONE_IN for every record a run makes; another value is for a check on
    a small design (and --reanalyze passes the one a stored verdict holds).
    """
    if isinstance(record.get("pipeline"), int) and record["pipeline"] >= 4:
        return compute_grid_verdict(record, few_windows, one_in)
    inverted = {}

    def per_seed_max(name):
        # a seed whose whole suite failed has no best AUC and is left out; the best is the AUC furthest from 0.5,
        # on either side (version 4, folded_auc)
        values, wrong_way = [], 0
        # a leg that is not a list of runs - a grid of pipeline 4 in a record that says it is older - has no seed here:
        # the record reads "failed" and --reanalyze goes on to the next (2026-12-30; it raised)
        leg = record["runs"].get(name, [])
        for run in leg if isinstance(leg, list) else []:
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


def grid_scores(leg, to_scale=float, columns=None):
    """
    A control's grid (compact_grid) read history by history: (the history means on the scale, the fewest seeds scored
    in one counted history, the runs whose best was an AUC under 0.5). A run is read on its best 0.5 + |AUC - 0.5|
    over the models that gave an AUC; a history counts when at least one of its seeds scored and its mean is over the
    seeds that did. Anything that is not a grid has no history, and a row or a cell that is not a list holds no score
    (2026-12-30: a number in the place of a row raised and stopped --reanalyze). columns: the places of the seeds
    to read (version 8: those the real history scored on), every seed when None; a history that scored on none of
    them does not count.
    """
    means, fewest, wrong_way = [], 0, 0
    columns = None if columns is None else set(columns)
    if not (isinstance(leg, dict) and leg.get("grid")):
        return means, fewest, wrong_way
    listed = lambda value: value if isinstance(value, list) else []
    for row in listed(leg.get("auc")):
        scores = []
        for place, cell in enumerate(listed(row)):
            if columns is not None and place not in columns:
                continue
            aucs = [float(value) for value in listed(cell) if isinstance(value, (int, float)) and math.isfinite(value)]
            if aucs:
                furthest = max(aucs, key=folded_auc)
                scores.append(to_scale(folded_auc(furthest)))
                wrong_way += furthest < 0.5
        if scores:
            means.append(statistics.fmean(scores))
            fewest = len(scores) if not fewest else min(fewest, len(scores))
    return means, fewest, int(wrong_way)


def compute_grid_verdict(record, few_windows=FEW_WINDOWS, one_in=RANK_ONE_IN):
    """
    Verdict versions 7 and 8, for a record whose two controls are grids of histories: the real history's mean over
    the seeds against the M fair histories and the R reorderings, each read on its mean over the same seeds.

    Version 7 (the block above GRID_VERDICT_VERSION), a record of pipeline 4: both bounds "mean + k sd" of the
    history means. The keys of the older verdicts with these meanings: null_/shuffled_max_of_suite_mean and _sd are
    the mean and sd of the history means; band_k and shuffled_k come from the histories counted; seeds_scored's null
    and shuffled are the fewest seeds scored in one counted history. New then: histories_scored, per_history_null and
    per_history_shuffled (in the place of per_seed_null and per_seed_shuffled), null_histories_above and
    shuffled_histories_above.

    Version 8 (the block above RANK_VERDICT_VERSION), a record of pipeline 5 or later: the null leg by the real
    history's rank among the fair ones (rank_bound), the shuffled leg as version 7. Every key of version 7 stays;
    null_threshold is the rank's bound, null_histories_above the deciding count, band_k and null_threshold_se are
    None. New: rank_one_in (the level the record was read at, one_in), rank_allowed, null_rank_p and
    null_threshold_normal (version 7's bound over the same means: context, never deciding).
    """
    pipeline = record["pipeline"]
    ranked = pipeline >= 5
    on_logit = bool(helpers.is_market_game(record.get("game")))
    to_scale, to_auc = (logit, from_logit) if on_logit else (float, float)
    top = to_scale(SCORE_TOP) if on_logit else 1.0
    runs = record.get("runs") or {}
    one_in = int(one_in)
    if ranked and one_in < 2:
        raise ValueError(f"1 in {one_in} is no level: one_in must be 2 or more")

    def number(value, digits=4):
        # None, never NaN: the admin pages' JSON reader rejects NaN and would drop the record
        return None if value is None or value != value else round(float(value), digits)

    # the real side, seed by seed as before: a seed whose whole suite failed is left out. An AUC counts as it does in
    # a grid - a finite number - so a None or a NaN there is a failed fit and never an exception (2026-12-30)
    real_values, real_inverted, real_places = [], 0, []
    real_runs = runs.get("real_vs_synthetic")
    for place, run in enumerate(real_runs if isinstance(real_runs, list) else []):
        scores = [float(entry["auc"]) for entry in (run.values() if isinstance(run, dict) else [])
                  if isinstance(entry, dict) and isinstance(entry.get("auc"), (int, float)) and math.isfinite(entry["auc"])]
        if ranked:
            # version 8: at the 4 decimals a grid keeps a control's AUCs at (compact_grid), so the real history is
            # read to the last bit as a fair history in its place would be as a row of the null grid (2026-12-31)
            scores = [round(value, 4) for value in scores]
        if scores:
            furthest = max(scores, key=folded_auc)
            real_values.append(folded_auc(furthest))
            real_inverted += furthest < 0.5
            real_places.append(place)
    # version 8: a control history is read over the seeds the real history scored on, and no other (2026-12-31). A
    # real history that alone lost seeds was a mean over fewer and other runs than the fair ones it is ranked among,
    # and passed more often than 1 in one_in (the block above RANK_VERDICT_VERSION). Every seed scored, as in a
    # clean run: nothing changes. Version 7 reads every seed of a control, as it did. A real history that scored on
    # NO seed has no seeds to read the controls over: the record is failed whatever they say, and they are counted as
    # they scored (2026-12-31, review: such a record read "0 fair histories scored" - the log named the wrong leg).
    places = real_places if ranked and real_places else None
    null_means, null_fewest, null_inverted = grid_scores(runs.get("synthetic_vs_synthetic"), to_scale, places)
    shuffled_means, shuffled_fewest, shuffled_inverted = grid_scores(runs.get("shuffled_vs_synthetic"), to_scale, places)

    windows_test = (record.get("shape") or {}).get("windows_test")
    windows_test = int(windows_test) if isinstance(windows_test, int) else None
    too_few = windows_test is not None and windows_test < int(few_windows)
    window = record.get("window")
    window = int(window) if isinstance(window, int) and window > 0 else None
    independent = round(windows_test / window, 1) if windows_test is not None and window else None
    few_independent = round(int(few_windows) / window, 1) if window else None
    # version 8: under one_in - 1 fair histories the rank has no bound at 1 in one_in (39 at 1 in 40)
    null_needed = max(1, one_in - 1) if ranked else 2
    failed = len(real_values) < 2 or len(null_means) < null_needed or len(shuffled_means) < 2

    real_mean = real_sd = null_mean = null_sd = shuffled_mean = shuffled_sd = None
    band_k = shuffled_k = threshold = threshold_se = shuffled_threshold = shuffled_plain = shuffled_se = None
    null_above = shuffled_above = rank_allowed = rank_p = threshold_normal = None
    above_band = survives = undecidable = False
    if not failed:
        real_on_scale = [to_scale(value) for value in real_values]
        real_mean, real_sd = statistics.fmean(real_on_scale), statistics.stdev(real_on_scale)
        m_null = len(null_means)
        # (a level of 1 in 2 decides on one fair history, which has no spread: a check's design, never a run's)
        null_mean, null_sd = statistics.fmean(null_means), statistics.stdev(null_means) if m_null >= 2 else None
        shuffled_mean, shuffled_sd = statistics.fmean(shuffled_means), statistics.stdev(shuffled_means)
        if ranked:
            # version 8: the real history's place among the m + 1, the bound it must be strictly above, and version
            # 7's bound over the same means beside it (context: it decides nothing here)
            null_above, rank_allowed, above_band, threshold = rank_bound(null_means, real_mean, one_in)
            rank_p = (1 + null_above) / (m_null + 1)
            threshold_normal = null_mean + band_factor(m_null) * null_sd if m_null >= 2 else None
        else:
            # the bound for one further fair history read over the seeds, and its own standard error (mean and sd both
            # estimated from the M history means: about 0.42 sd at 20)
            band_k = band_factor(m_null)
            threshold = null_mean + band_k * null_sd
            threshold_se = null_sd * math.sqrt(1 / m_null + band_k ** 2 / (2 * (m_null - 1)))
            above_band = real_mean > threshold
            # the real history's exact place among the M + 1
            null_above = sum(value >= real_mean for value in null_means)
        # the reorderings' bound the same way, then the margin: its own standard error SHUFFLED_MARGIN_SE times
        m_shuffled = len(shuffled_means)
        shuffled_k = band_factor(m_shuffled)
        shuffled_plain = shuffled_mean + shuffled_k * shuffled_sd
        shuffled_se = shuffled_sd * math.sqrt(1 / m_shuffled + shuffled_k ** 2 / (2 * (m_shuffled - 1)))
        shuffled_threshold = shuffled_plain + SHUFFLED_MARGIN_SE * shuffled_se
        survives = real_mean > shuffled_threshold
        # no data could have passed the bound that decides (the block above MARKET_VERDICT_VERSION)
        undecidable = threshold >= top or (above_band and shuffled_threshold >= top)
        # the real history's exact place among its own reorderings
        shuffled_above = sum(value >= real_mean for value in shuffled_means)
        if on_logit:
            # back to AUCs for the record, as version 5 does: means and bounds through the scale, the errors as half
            # the distance one standard error covers there; the spreads are those of the values the page draws
            half = lambda at, error: (to_auc(at + error) - to_auc(at - error)) / 2
            threshold_se = None if threshold_se is None else half(threshold, threshold_se)
            shuffled_se = half(shuffled_plain, shuffled_se)
            real_mean, null_mean, shuffled_mean, threshold, shuffled_plain, shuffled_threshold = (
                to_auc(v) for v in (real_mean, null_mean, shuffled_mean, threshold, shuffled_plain, shuffled_threshold))
            threshold_normal = None if threshold_normal is None else to_auc(threshold_normal)
            real_sd = statistics.stdev(real_values)
            null_sd = statistics.stdev([to_auc(v) for v in null_means]) if len(null_means) >= 2 else None
            shuffled_sd = statistics.stdev([to_auc(v) for v in shuffled_means])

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

    scale_words = ", on the logit scale" if on_logit else ""
    if ranked:
        rule = (f"a run is read on its best 0.5 + |AUC - 0.5| over the suite{scale_words} and a history on the mean of its runs over the seeds; "
                f"above = the real history's mean above the fair histories' by its rank among them, read over the same seeds - of m fair histories "
                f"at most (m + 1) // {one_in} - 1 may be at or above it (none at {one_in - 1} to {2 * one_in - 2} histories; a tie counts against it), which a fair history "
                f"in its place passes at most 1 time in {one_in} whatever the spread of the means - and above the bound of the real history's own reorderings "
                f"(mean of their means + k sd, k from their count: 2.19 at 20, plus {SHUFFLED_MARGIN_SE:g} standard errors of that bound); cannot be decided when a bound it is held against is not "
                f"under the highest score there is; too few draws under {int(few_windows)} held-out windows, fixed by the history before the run; failed when "
                f"fewer than 2 real seeds, {null_needed} fair {'history' if null_needed == 1 else 'histories'} or 2 reorderings scored")
    else:
        rule = (f"a run is read on its best 0.5 + |AUC - 0.5| over the suite{scale_words} and a history on the mean of its runs over the seeds; "
                f"above = the real history's mean above the {BAND_COVERAGE:.1%} bound for one further fair history read over the same seeds "
                f"(mean of the fair histories' means + k sd, k from their count: 2.19 at 20) and above the bound of the real history's own reorderings "
                f"(their means the same way, plus {SHUFFLED_MARGIN_SE:g} standard errors of that bound); cannot be decided when a bound it is held against is not "
                f"under the highest score there is; too few draws under {int(few_windows)} held-out windows, fixed by the history before the run; failed when "
                f"fewer than 2 real seeds, 2 fair histories or 2 reorderings scored")
    # what a "within" of this record rules out: the table's row, only at the seeds and histories it was measured at -
    # and, for a rank, only at the level the table was measured at. Version 8: the seeds are those the record was READ
    # over - the real history's scored seeds, which the controls are read over too - so a record whose real history
    # lost seeds is another design and claims nothing (2026-12-31, review: over 10 of the 20 seeds pick3's frequency
    # 1.5 is seen in 70% of the planted histories, not 80%). Version 7 keeps the seeds the run asked for, as it did.
    seeds_read = len(real_values) if ranked else record.get("repetitions")
    found = None if ranked and one_in != RANK_ONE_IN else smallest_detected(
        record.get("game"), window, record.get("draws"), pipeline, record.get("quantum"), windows_test,
        seeds_read, record.get("histories"))

    return {
        "version": RANK_VERDICT_VERSION if ranked else GRID_VERDICT_VERSION,
        "status": status,
        "metric": "best 0.5 + |AUC - 0.5| of the classifier suite, per repetition",
        # the scale the means and the bounds were worked out on (a market game: the logit, given back as AUCs)
        "scale": "logit" if on_logit else "auc",
        "pipeline": pipeline,
        # real: mean and sd over the seeds; null and shuffled: mean and sd of the history means
        "real_max_of_suite_mean": number(real_mean), "real_max_of_suite_sd": number(real_sd),
        "null_max_of_suite_mean": number(null_mean), "null_max_of_suite_sd": number(null_sd),
        "shuffled_max_of_suite_mean": number(shuffled_mean), "shuffled_max_of_suite_sd": number(shuffled_sd),
        # real: the seeds whose suite scored at all; null and shuffled: the fewest seeds scored in one counted history
        # (version 8: counted among the seeds the real history scored on, so "real" is their full count there)
        "seeds_scored": {"real": len(real_values), "null": null_fewest, "shuffled": shuffled_fewest},
        # the histories each leg was read from (one counts when at least one of its seeds scored). Version 7: under 2
        # is "failed"; version 8: under rank_one_in - 1 fair histories or 2 reorderings
        "histories_scored": {"null": len(null_means), "shuffled": len(shuffled_means)},
        # the runs whose best was an AUC under 0.5: of the real seeds, and of all the runs of each grid
        "seeds_inverted": {"real": int(real_inverted), "null": null_inverted, "shuffled": shuffled_inverted},
        "band_coverage": round(BAND_COVERAGE, 5),
        # version 8: a rank has no k and no standard error (None); null_threshold is the fair-history mean the real
        # one must be strictly above
        "band_k": number(band_k, 3), "shuffled_k": number(shuffled_k, 3),
        "null_threshold": number(threshold), "null_threshold_se": number(threshold_se),
        # shuffled_threshold: what the real mean is held against (the plain bound plus the margin, version 3)
        "shuffled_threshold": number(shuffled_threshold), "shuffled_threshold_plain": number(shuffled_plain),
        "shuffled_threshold_se": number(shuffled_se), "shuffled_margin_se": SHUFFLED_MARGIN_SE,
        # version 8 only: the level (1 in rank_one_in), the fair histories that may be at or above the real one, the
        # real history's p among the m + 1 - (1 + null_histories_above) / (m + 1) -, and version 7's bound over the
        # same means (context, never deciding)
        **({"rank_one_in": one_in, "rank_allowed": rank_allowed, "null_rank_p": number(rank_p),
            "null_threshold_normal": number(threshold_normal)} if ranked else {}),
        "per_seed_real": [round(v, 4) for v in real_values],
        # a history's mean over its seeds, as an AUC: what each bound is made from
        "per_history_null": [round(to_auc(v), 4) for v in null_means],
        "per_history_shuffled": [round(to_auc(v), 4) for v in shuffled_means],
        # the control histories whose mean is at or above the real one: the real history is one of M + 1 (version 8:
        # the null count is the deciding number)
        "null_histories_above": None if null_above is None else int(null_above),
        "shuffled_histories_above": None if shuffled_above is None else int(shuffled_above),
        # a bound no score can pass decided nothing: the status is then "cannot be decided"
        "undecidable": bool(undecidable),
        "above_null_band": bool(above_band),
        "survives_marginals_control": bool(survives),
        "too_few_draws": bool(too_few),
        "few_windows": int(few_windows),
        "windows_test": windows_test,
        "independent_windows_test": independent, "few_independent_windows": few_independent,
        "smallest_detected": found,
        "rule": rule,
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
    if v.get("histories_scored") and v.get("rank_one_in"):
        # version 8: the real history's rank among the fair histories, the reorderings' bound as version 7
        m, tests = v["histories_scored"], v["windows_test"] if v["windows_test"] is not None else "?"
        place = lambda count: "-" if count is None else count
        fair, above = m.get("null") or 0, v.get("null_histories_above")
        if above is None and fair < v["rank_one_in"] - 1:
            rank = f"no rank: {fair} fair histories scored, 1 in {v['rank_one_in']} needs {v['rank_one_in'] - 1}"
        elif above is None:
            # enough fair histories, so it is the real side or the reorderings that failed
            rank = (f"no rank: {fair} fair histories scored, but {n.get('real', '-')} real seeds and {m.get('shuffled', '-')} "
                    f"reorderings (2 of each are needed)")
        else:
            rank = (f"above {fair - above} of {fair} fair histories, {above} at or above the real one where "
                    f"{place(v.get('rank_allowed'))} may be for 1 in {v['rank_one_in']} (p {_f3(v.get('null_rank_p'))}); to pass: above "
                    f"{_f3(v['null_threshold'])} - the bound of before, mean + k sd: {_f3(v.get('null_threshold_normal'))}")
        return (f"{record['game']:<14} {v['status']:<25} real {_f3(v['real_max_of_suite_mean'])} +/- "
                f"{_f3(v['real_max_of_suite_sd'])} over {n.get('real', '-')} seeds | fair histories "
                f"{_f3(v['null_max_of_suite_mean'])} +/- {_f3(v['null_max_of_suite_sd'])} -> {rank} | reordered "
                f"{_f3(v['shuffled_max_of_suite_mean'])} +/- {_f3(v['shuffled_max_of_suite_sd'])} "
                f"-> {_f3(v['shuffled_threshold'])} ({m.get('shuffled', '-')} reorderings, {place(v.get('shuffled_histories_above'))} at or "
                f"above) | {tests} test windows")
    if v.get("histories_scored"):
        # version 7: the controls are histories read over the seeds
        m, tests = v["histories_scored"], v["windows_test"] if v["windows_test"] is not None else "?"
        place = lambda count: "-" if count is None else count
        return (f"{record['game']:<14} {v['status']:<25} real {_f3(v['real_max_of_suite_mean'])} +/- "
                f"{_f3(v['real_max_of_suite_sd'])} over {n.get('real', '-')} seeds | fair histories "
                f"{_f3(v['null_max_of_suite_mean'])} +/- {_f3(v['null_max_of_suite_sd'])} -> bound {_f3(v['null_threshold'])} +/- "
                f"{_f3(v['null_threshold_se'])} (k {_f3(v['band_k'])}, {m.get('null', '-')} histories, {place(v.get('null_histories_above'))} "
                f"at or above the real one) | reordered {_f3(v['shuffled_max_of_suite_mean'])} +/- {_f3(v['shuffled_max_of_suite_sd'])} "
                f"-> {_f3(v['shuffled_threshold'])} ({m.get('shuffled', '-')} reorderings, {place(v.get('shuffled_histories_above'))} at or "
                f"above) | {tests} test windows")
    return (f"{record['game']:<14} {v['status']:<25} real {_f3(v['real_max_of_suite_mean'])} +/- "
            f"{_f3(v['real_max_of_suite_sd'])} | null {_f3(v['null_max_of_suite_mean'])} +/- "
            f"{_f3(v['null_max_of_suite_sd'])} -> threshold {_f3(v['null_threshold'])} +/- "
            f"{_f3(v['null_threshold_se'])} (k {_f3(v['band_k'])}) | shuffled {_f3(v['shuffled_max_of_suite_mean'])} "
            f"-> {_f3(v['shuffled_threshold'])} | seeds {n.get('real', '-')}/{n.get('null', '-')}/"
            f"{n.get('shuffled', '-')} | {v['windows_test'] if v['windows_test'] is not None else '?'} test windows")


def write_record(path, record):
    """
    A record on disk, whole or not at all (2026-12-30): written beside its place and moved onto it, so a run stopped
    in the middle of a write leaves last week's record and never half a file. The name of the file in the making does
    not end in .json: the pages and --reanalyze do not read it.
    """
    making = f"{path}.tmp"
    try:
        with open(making, "w") as handle:
            json.dump(record, handle, indent=2)
    except BaseException:
        # nothing half-made stays beside the record (a killed process still leaves one: the next write replaces it)
        with contextlib.suppress(OSError):
            os.remove(making)
        raise
    os.replace(making, path)


def reanalyze(folder=None):
    """Recompute the verdicts of saved records under the current rule - so a
    corrected rule can be applied to a run that took an hour, without paying
    for it twice. folder: the records' folder, RESULT_DIR by default (a copy
    elsewhere is how a new rule is tried without touching the live records)."""
    import glob
    for path in sorted(glob.glob(os.path.join(folder or RESULT_DIR, "*.json"))):
        with open(path) as handle:
            record = json.load(handle)
        # a record of pipeline 5 keeps the level its verdict was read at (rank_one_in; RANK_ONE_IN for every record a
        # run made): another rule of the day never turns a check's small design into a failed record, nor the reverse
        level = (record.get("verdict") or {}).get("rank_one_in") if isinstance(record.get("verdict"), dict) else None
        level = level if isinstance(level, int) and not isinstance(level, bool) and level >= 2 else RANK_ONE_IN
        record["verdict"] = compute_verdict(record, one_in=level)
        write_record(path, record)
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


def planted_record(game, kind, strength, seeds, history_seed=1, draws=1000, window=10, skip_quantum=True, null_runs=None,
                   null_histories=NULL_HISTORIES, lanes=None, reorderings=REORDERINGS, one_in=RANK_ONE_IN):
    """
    Q2 on a planted history, as run_game runs it on the real one (pipeline 5): the planted history against the fair
    history of every seed; `null_histories` fair histories, each against every one of those (the null grid);
    `reorderings` reorderings of the planted history the same way (the marginals control) - the same run_legs,
    compact_grid and compute_verdict. one_in: the level of the rank (compute_verdict); another than RANK_ONE_IN is for
    a small design, which needs one_in - 1 fair histories where a run needs 39. kind "fair" plants nothing: the
    negative control, the fair history of seed 2000 + history_seed - with seeds starting at 1 (the default use) no
    history of the run; seeds from 1001 or 2001 on would make it one of the run's own. The fair histories are
    planted_draws' (seed s for a seed, seeds[0] + 1000 + m for the m-th null history, as run_game numbers them).
    null_runs: a dict the null grid is kept in per (game, window, draws, seeds, null_histories, suite), so several
    plants on one game shape pay for the fair histories once. lanes: the processes to run on (Lanes), this process
    alone by default. Writes nothing.
    """
    seeds = [int(seed) for seed in seeds]
    first = seeds[0]
    # a fair "planted" history takes a seed no fair negative of the run has (first + 1000 + m are the null histories)
    planted = planted_draws(game, kind, strength, 2000 + history_seed if kind == "fair" else history_seed, draws)
    record = {"game": game, "window": window, "draws": draws, "repetitions": len(seeds), "seeds": seeds,
              "histories": int(null_histories), "reorderings": int(reorderings), "quantum": not skip_quantum,
              "pipeline": PIPELINE_VERSION,
              "planted": {"kind": kind, "strength": strength, "history_seed": history_seed}, "runs": {}}
    table = lambda history: ("ok", window_features(game, history, window))
    fair = [table(planted_draws(game, "fair", 0, seed, draws)) for seed in seeds]
    null_seeds = [first + 1000 + m for m in range(int(null_histories))]
    shuffled_seeds = [first + m for m in range(int(reorderings))]
    legs = {"real_vs_synthetic": [table(planted)]}
    null_runs = {} if null_runs is None else null_runs
    key = (game, window, draws, tuple(seeds), int(null_histories), bool(skip_quantum))
    if key not in null_runs:
        legs["synthetic_vs_synthetic"] = [table(planted_draws(game, "fair", 0, seed, draws)) for seed in null_seeds]
    legs["shuffled_vs_synthetic"] = [
        table([planted[i] for i in np.random.default_rng([len(PLANT_KINDS) + 1, int(seed)]).permutation(len(planted))])
        for seed in shuffled_seeds]
    out = run_legs(legs, fair, seeds, window, skip_quantum, lanes or Lanes(1))
    models = list(classifiers(skip_quantum))
    record["runs"]["real_vs_synthetic"] = [results for results, _ in out["real_vs_synthetic"][0]]
    if key not in null_runs:
        null_runs[key] = compact_grid(models, null_seeds, [[results for results, _ in row] for row in out["synthetic_vs_synthetic"]])
    record["runs"]["synthetic_vs_synthetic"] = null_runs[key]
    record["runs"]["shuffled_vs_synthetic"] = compact_grid(
        models, shuffled_seeds, [[results for results, _ in row] for row in out["shuffled_vs_synthetic"]])
    shape = next((shape for _, shape in out["real_vs_synthetic"][0] if shape), None)
    if shape:
        record["shape"] = shape
    record["verdict"] = compute_verdict(record, one_in=one_in)
    return record


def power_table(games=("lotto", "euromillions", "keno", "pick3", "jokerplus"), window=10, draws=1000,
                null_histories=NULL_HISTORIES, histories=10, seeds=20, ladders=None, skip_quantum=True, log=print, jobs=None,
                one_in=RANK_ONE_IN):
    """
    The smallest planted bias Q2 sees, per game shape, by the rule of pipeline 5: for each plant, the weakest strength
    of its ladder at which the null leg is passed in at least DETECT_SHARE of `histories` planted histories - every
    stronger one too. "Passed" is the verdict's own first leg, like with like: a planted history's mean of the best
    0.5 + |AUC - 0.5| over the fair histories of seeds 1 .. `seeds`, ranked among `null_histories` fair histories
    read over the SAME seeds - above all of them at the default 39, version 8's rule - through run_legs, compact_grid
    and compute_verdict's above_null_band itself, so there is one line that works out the rank. The shuffled leg is
    not part of "seen": a frequency plant passes the null leg and reads "above band, not shuffled", as it should. The
    classical suite by default; skip_quantum=False measures the Sunday run's seven. one_in: the level of the rank
    (compute_verdict); another than RANK_ONE_IN is for a small design and is no figure for SMALLEST_DETECTED. Writes
    nothing and returns {game: {bound, null_mean, null_sd, one_in, frequency: {smallest, shares}, serial: {...}}};
    bound is the fair-history mean a planted one must be above (the highest of the 39); a plant never seen at its
    strongest reads smallest None.

    By hand (the weekly run does not call it). A game shape is null_histories x seeds comparisons for the rank and
    histories x seeds for every strength tried, both plants: 780 + 200 a step at the defaults, 2,400 to 4,000 a game
    shape as the ladders stop after four to eight steps. On `jobs` processes (default_jobs() when None: 14 of the
    main server's 16 cores), one thread each, a comparison of the classical suite costs 2.4 s of one core and one
    of the seven 10 s (measured 2026-12-30 on the main server). Worked out from those costs, not timed: 7 to 11
    minutes a game shape for the classical suite and 28 to 47 minutes for the seven, the five game shapes one after
    the other - 35 minutes to an hour for the classical table, two and a half to four hours for the seven.
      python3 -c 'import RandomnessDiscrimination as R; R.power_table()'
    SMALLEST_DETECTED holds the last measurement per suite; a change to window_features, the split, the suite, the
    seeds, the histories or the verdict is a reason to measure again.
    """
    seed_list = list(range(1, int(seeds) + 1))
    models = list(classifiers(skip_quantum))
    table = {}
    with Lanes(default_jobs() if jobs is None else jobs) as lanes:
        for game in games:
            features = lambda history: ("ok", window_features(game, history, window))
            fair = [features(planted_draws(game, "fair", 0, seed, draws)) for seed in seed_list]
            null_seeds = [seed_list[0] + 1000 + m for m in range(int(null_histories))]
            out = run_legs({"synthetic_vs_synthetic": [features(planted_draws(game, "fair", 0, seed, draws)) for seed in null_seeds]},
                           fair, seed_list, window, skip_quantum, lanes)
            null_grid = compact_grid(models, null_seeds, [[results for results, _ in row] for row in out["synthetic_vs_synthetic"]])

            def read(runs):
                # the verdict's own reading of one history against the null grid (2026-12-30: the bound was worked
                # out here in a line of its own, which no check held to the verdict's). The null grid stands in the
                # reorderings' place: only the first leg, above_null_band, is read.
                return compute_verdict({"game": game, "window": window, "draws": draws, "pipeline": PIPELINE_VERSION,
                                        "repetitions": len(seed_list), "histories": len(null_seeds),
                                        "reorderings": len(null_seeds), "quantum": not skip_quantum,
                                        "runs": {"real_vs_synthetic": runs, "synthetic_vs_synthetic": null_grid,
                                                 "shuffled_vs_synthetic": null_grid}}, one_in=one_in)

            # the bound itself, read with a fair history in the real one's place: the first that scored on 2 seeds or
            # more, for a verdict without a real side has no bound (2026-12-30: the first fair history stood there
            # whatever it had scored, and one that scored on a single seed raised a TypeError at the line below).
            # Version 8: the bound is the fair-history mean a planted one must be above, whatever stands in that place
            fair_runs = [[results for results, _ in history] for history in out["synthetic_vs_synthetic"]]
            null = read(next((runs for runs in fair_runs if sum(_best_folded(results) is not None for results in runs) >= 2),
                             fair_runs[0]))
            if null["null_threshold"] is None:
                log(f"{game}: fewer than {max(1, int(one_in) - 1)} fair histories scored (1 in {one_in} needs that many), "
                    f"or none of them on 2 seeds: no bound")
                continue
            row = {"window": window, "draws": draws, "null_histories": null["histories_scored"]["null"], "histories": histories,
                   "seeds": len(seed_list), "null_mean": null["null_max_of_suite_mean"], "null_sd": null["null_max_of_suite_sd"],
                   "bound": null["null_threshold"], "one_in": null["rank_one_in"]}
            log(f"{game}: fair histories {row['null_mean']:.3f} +/- {_f3(row['null_sd'])} over {row['null_histories']} histories x "
                f"{len(seed_list)} seeds -> to be seen, a planted history's mean must be above {row['bound']:.3f} "
                f"(all but {null['rank_allowed']} of them: 1 in {row['one_in']})")
            for kind in PLANT_KINDS:
                smallest, shares = None, {}
                for strength in (ladders or PLANT_LADDERS)[kind]:
                    planted = [features(planted_draws(game, kind, strength, history, draws)) for history in range(1, histories + 1)]
                    out = run_legs({"real_vs_synthetic": planted}, fair, seed_list, window, skip_quantum, lanes)
                    seen, means = 0, []
                    for runs in out["real_vs_synthetic"]:
                        verdict = read([results for results, _ in runs])
                        means.append(verdict["real_max_of_suite_mean"] if verdict["real_max_of_suite_mean"] is not None else 0.5)
                        seen += verdict["above_null_band"]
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
        lines.append(f"{game:<13} bound {row['bound']:.3f}" + (f" (rank, 1 in {row['one_in']})" if row.get("one_in") else "")
                     + " | " + " | ".join(parts))
    return "\n".join(lines)


# The suite a record ran, from its "quantum" flag (run_game): "full" = the seven classifiers of the Sunday run,
# "classical" = the five of --skip-quantum. The best of seven has another null band than the best of five, so what a
# "within" rules out is measured per suite and never carried from one to the other.
def suite_of(quantum):
    return "full" if quantum else "classical"


# The measurement of power_table per pipeline: per suite and game shape the smallest planted bias Q2 saw in 80% of the
# planted histories (window 10, the newest 1000 draws - 496 held-out windows -, 10 planted histories per strength).
# None = not seen at the strongest strength tried. Ten histories per strength: "80%" is 8 of 10, so read the edge as
# one ladder step wide, not as a decimal. A game missing here was not measured: the short games (eurodreams,
# vikinglotto) read "too few draws" and never "within"; the market games' fair process is a random walk, not a draw.
# Keno's serial figure is that large because of the plant's unit, not only of Q2: keeping 2 of 20 numbers moves the
# expected repeats from the draw before from 5.7 to 6.8 of 20 even when every draw does it.
#
# Pipeline 5 (2026-12-31): the rule of verdict version 8 - a planted history read over "seeds" fair histories and
# ranked among "null_histories" fair histories read over the same seeds: seen when it is above all 39. A record made
# with other seeds or other histories than these gets no figure (smallest_detected), and neither does a verdict read
# at another level than RANK_ONE_IN. No figure of pipeline 4's table below is carried over: the bar is another one,
# and the rows were measured anew. Measured 2026-12-30/31 with the seven models of the Sunday run on the grid run's
# raw comparisons: the 10 planted histories per strength of pipeline 4's table and 120 fair histories per game shape
# (80 more than that table had), every one against the fair histories of seeds 1-20; the rank's bound - the highest
# of 39 - drawn 20,000 times from the 120, the share seen averaged over them. The classical suite was not measured
# by this rule: None, and a "within" of such a record claims nothing.
#   against pipeline 4   the same ten figures. Over the 39 cells at the ladders' edge the rank sees 69.1% of the
#                        planted histories where pipeline 4's bound sees 71.7% (72.2% made from 39 histories)
#   false alarms         1 in 40 by construction; drawn from the 120 as a check of the reading: 2.49%. Pipeline 4's
#                        bound on the same 600 fair histories: 3.9% from 20 histories (3.4% to about 5% by game shape),
#                        3.9% from 39, and 21 of 600 = 3.5% with all the other 119 of a game shape as the null - less
#                        than the 4.7% read from 200 on 2026-12-30, and still above the 2.3% it aims at
#   the bound            the highest of 39 fair means moves more from one draw of the 39 to the next than mean + k sd
#                        does where the means are most skewed: lotto 0.655 +/- 0.010 against 0.643 +/- 0.008 (skew
#                        +1.0 over the 120), pick3 0.630 +/- 0.003 against 0.629 +/- 0.005 (skew +0.4)
#   the steps below      pick3 frequency 1.5 stands at the line itself (80.3%: 8 of its 10 planted histories are above
#                        every fair one); lotto frequency 1.35 is seen in 48% (72% by pipeline 4's bound) and lotto
#                        serial 0.15 in 58% (73%), 0.1 - one draw in ten - in 7% (24%); euromillions serial 0.1 in 50%;
#                        keno serial 0.5 in 75%; pick3 serial 0.15 in 77%; Joker+ serial 0.25 and 0.2 in 73% and 77% -
#                        its figure is 0.35 by the rule, the edge is flat
SMALLEST_DETECTED = {
    "measured": "2026-12-31", "window": 10, "draws": 1000, "windows_test": 496, "share": DETECT_SHARE,
    "pipeline": PIPELINE_VERSION, "seeds": 20, "null_histories": NULL_HISTORIES,
    "suites": {
        "classical": {"lotto": None, "euromillions": None, "keno": None, "pick3": None, "jokerplus": None},
        "full": {
            "lotto": {"frequency": 1.5, "serial": 0.2},
            "euromillions": {"frequency": 1.5, "serial": 0.15},
            "keno": {"frequency": 1.35, "serial": 0.75},
            "pick3": {"frequency": 1.5, "serial": 0.2},
            "jokerplus": {"frequency": 1.5, "serial": 0.35},
        },
    },
}

# Pipeline 4's table, for the records made by it: a --reanalyze reads them so.
# Pipeline 4 (2026-12-30): the rule of verdict version 7 - a planted history read over "seeds" fair histories against
# the bound from "null_histories" fair histories read over the same seeds. A record made with other seeds or other
# histories than these gets no figure (smallest_detected). Measured on the grid run of 2026-12-30 with the seven models
# of the Sunday run: 10 planted histories per strength and 40 fair histories per game shape, every one against the
# fair histories of seeds 1-20; the bound made 20,000 times from 20 of the 40, the share seen averaged over them. The
# classical suite was not measured by this rule: None, and a "within" of such a record claims nothing.
#   against pipeline 3   over the four strengths at the edge of each ladder (39 cells): 72% seen, where the rule of
#                        before saw 35% of the same planted histories read over the same 20 seeds. The cells lie
#                        one step lower than those of 29 Dec 2026, where that rule saw 65%
#   false alarms         the null bound is passed by 4.7% +/- 0.7 of the fair histories (10 of 200 with the other 39 as
#                        the null; 3.2% at 10 seeds, within the noise of 2.3%), where the normal bound aims at 2.3%: the history means are skewed to
#                        the right (+0.3 to +0.8). Both bounds: not measured; with fair histories standing in for the
#                        reorderings about 1%. The rule of before: 0 of 200.
#   the steps below      lotto serial 0.15 is seen in 76% and 0.1 (one draw in ten) in 25%; euromillions serial 0.1 in
#                        50%; keno serial 0.5 in 74%; pick3 serial 0.15 in 79.8% and 0.1 in 38%; lotto frequency 1.35 in 79%;
#                        Joker+ serial 0.25 and 0.2 in 75% and 78% - its figure is 0.35 by the rule, the edge is flat
#   10 seeds             the same table but for pick3 frequency (1.75) and Joker+ serial (0.25), 68% of the 39 cells
SMALLEST_DETECTED_4 = {
    "measured": "2026-12-30", "window": 10, "draws": 1000, "windows_test": 496, "share": DETECT_SHARE,
    "pipeline": 4, "seeds": 20, "null_histories": 20,
    "suites": {
        "classical": {"lotto": None, "euromillions": None, "keno": None, "pick3": None, "jokerplus": None},
        "full": {
            "lotto": {"frequency": 1.5, "serial": 0.2},
            "euromillions": {"frequency": 1.5, "serial": 0.15},
            "keno": {"frequency": 1.35, "serial": 0.75},
            "pick3": {"frequency": 1.5, "serial": 0.2},
            "jokerplus": {"frequency": 1.5, "serial": 0.35},
        },
    },
}

# Pipeline 3's table (29 Dec 2026, the quantum models at 0.2; the classical rows came out as on 22 Dec 2026), by the
# rule of then: 20 null seeds, the planted history's mean over 4 fair histories against the bound for one run. For the
# records made by pipeline 3: a --reanalyze reads them so.
SMALLEST_DETECTED_3 = {
    "measured": "2026-12-29", "window": 10, "draws": 1000, "windows_test": 496, "share": DETECT_SHARE,
    "pipeline": 3,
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
    **SMALLEST_DETECTED_3, "measured": "2026-12-22", "pipeline": 2,
    "suites": {"classical": SMALLEST_DETECTED_3["suites"]["classical"], "full": {
        "lotto": {"frequency": 1.75, "serial": 0.25},
        "euromillions": {"frequency": 1.75, "serial": 0.25},
        "keno": {"frequency": 1.5, "serial": 0.75},
        "pick3": {"frequency": 1.75, "serial": 0.2},
        "jokerplus": {"frequency": 1.5, "serial": 0.35},
    }},
}


def smallest_detected(game, window, draws, pipeline=PIPELINE_VERSION, quantum=False, windows_test=None, seeds=None,
                      histories=None):
    """
    What a "within" rules out for this game: the row of its pipeline's table (SMALLEST_DETECTED, pipeline 4's, 3's
    or 2's) for the record's suite (quantum: the record's flag; None - a record without it - is no suite), when
    the record was made at the window, draws and pipeline the table was measured at; None otherwise - never a number
    from another design. windows_test: the record's held-out windows when known; a history shorter than --draws gives
    fewer than the table's and gets None too. seeds, histories: the record's seeds and histories; a table measured
    by the rule of pipeline 4 or 5 names its own ("seeds", "null_histories") and a record with other counts, or none,
    gets None (the reorderings are no part of "seen" and are not asked for). A row not measured yet (None in the table) gives None.
    """
    measured = next((table for table in (SMALLEST_DETECTED, SMALLEST_DETECTED_4, SMALLEST_DETECTED_3, SMALLEST_DETECTED_2)
                     if table["pipeline"] == pipeline), None)
    if quantum is None or measured is None:
        return None
    suite = suite_of(quantum)
    row = measured["suites"].get(suite, {}).get(game)
    if not row or window != measured["window"] or draws != measured["draws"]:
        return None
    if windows_test is not None and windows_test != measured["windows_test"]:
        return None
    if "seeds" in measured and (seeds != measured["seeds"] or histories != measured["null_histories"]):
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
    before is found here in 7% of the cases (24% by the bound of 2026-12-30) while counting those repeats gives z = 6.5. The planned family for the lottery games, each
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
        # a record of pipeline 3, a history pair per seed: the rule of versions 4 to 6, which must read it as it did
        # (_self_check_grid_verdict has the records of pipeline 4, _self_check_rank_verdict those of pipeline 5)
        return {"game": "lotto", "window": 10, "draws": 1000, "pipeline": 3, "quantum": False,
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
    # ... and the fair histories the real one is ranked among: 39 to 999, 39 when not given (2026-12-31: under 39 the
    # rank cannot decide at 1 in 40) - and the reorderings, a count of their own: 2 to 999, 20 when not given
    assert repetitions_error(["lotto"], 20, 0, 39) is None and repetitions_error(["lotto"], 20, 0, 79) is None and repetitions_error(["lotto"], 20, 0, 999) is None
    assert "--histories 38" in repetitions_error(["lotto"], 20, 0, 38) and "--histories" in repetitions_error(["lotto"], 20, 0, 20) and repetitions_error(["lotto"], 20, 0, 1000)
    assert "--histories" in repetitions_error(["lotto"], 20, 0, 2) and repetitions_error(["lotto"], 20, 0, 0), "the counts of pipeline 4 are no rank"
    assert repetitions_error(["lotto"], 20, 0, 39, 20) is None and repetitions_error(["lotto"], 20, 0, 39, 2) is None and repetitions_error(["lotto"], 20, 0, 39, 999) is None
    assert "--reorderings 1:" in repetitions_error(["lotto"], 20, 0, 39, 1) and repetitions_error(["lotto"], 20, 0, 39, 1000) and repetitions_error(["lotto"], 20, 0, 39, 0)
    assert "--histories" in repetitions_error(["lotto"], 20, 0, 38, 1), "the first count outside is the one named"
    # the record keeps the rule it was judged by, by default controlRules.json's
    assert compute_verdict(record(real20, null20, shuffled20))["few_windows"] == FEW_WINDOWS
    _self_check_version_4(record, verdict, real20, null20, shuffled20)
    _self_check_market_verdict(record)
    grid_record = _self_check_grid_verdict(record, z)
    rank_record, small_record = _self_check_rank_verdict(record, z)
    _self_check_reanalyze(record, real20, null20, shuffled20, grid_record, rank_record, small_record)
    _self_check_run_game()
    _self_check_power_table()
    _self_check_write_and_exit()
    lanes = _self_check_lanes()
    clustered = _self_check_cluster()
    _self_check_svm_scored_on_decision()
    _self_check_features_and_split()
    seen = _self_check_planted()
    print("RandomnessDiscrimination self-check OK: k from the count (5.227 / 2.433 / 2.193), too few draws by the "
          "windows, both bounds, a failed suite never reads within; the rbf_svm is scored on its decision function; "
          "a run is read on its best |AUC - 0.5|; a window carries its repeats from the draws before and no fitted "
          "window shares a draw with a scored one; verdict version 8: the real history's mean over the seeds ranked "
          "among 39 fair histories read over the same seeds - above all of them, 1 in 40 whatever the spread of their "
          "means - and against the bound of its own 20 reorderings; a record of pipeline 4 reads as it did under "
          "version 7, older records as they were; "
          f"{lanes}; planted positive control on the lotto shape: {seen}; a bound no score can pass "
          f"reads cannot be decided, a market's bounds are worked out on the logit scale; the size of moves: {clustered}")
    table = SMALLEST_DETECTED
    print("  smallest planted bias seen in 80% of planted histories (power_table, the measurement of "
          f"{table['measured']}, window {table['window']}, newest {table['draws']} draws, {table['seeds']} seeds, "
          f"{table['null_histories']} fair histories) - what a 'within' rules out, and all it rules out:")
    for suite, games in table["suites"].items():
        for game in games:
            found = smallest_detected(game, table["window"], table["draws"], quantum=suite == "full",
                                      seeds=table["seeds"], histories=table["null_histories"])
            print(f"    {suite:<10}{game:<13}" + ("not measured yet: a within of this game claims nothing" if not found else "; ".join(
                f"{kind} {'not seen' if found[kind]['smallest'] is None else format(found[kind]['smallest'], 'g')} ({found[kind]['unit']})"
                for kind in PLANT_KINDS)))


def _self_check_version_4(record, verdict, real20, null20, shuffled20):
    """
    Verdict version 4 (22 Dec 2026) on hand-made records: the folded metric, the power rule said in independent
    windows, the pipeline a record was made by and what its "within" rules out.
    """
    assert VERDICT_VERSION == 4 and LOTTERY_VERDICT_VERSION == 6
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
    # (pipeline 3's table here, the rule of these records; pipeline 4's is _self_check_grid_verdict's)
    table = SMALLEST_DETECTED_3
    assert table["window"] == 10 and table["draws"] == 1000 and table["pipeline"] == 3 and table["share"] == 0.8
    assert "seeds" not in table and "null_histories" not in table and "seeds" not in SMALLEST_DETECTED_2 and SMALLEST_DETECTED_2["pipeline"] == 2
    assert table["measured"] and table["windows_test"] == 496 and set(table["suites"]) == {"classical", "full"}, table
    assert suite_of(True) == "full" and suite_of(False) == "classical"
    # every game that can read "within" on the Sunday run (1000 draws of history, a drawing rule) has its row
    assert set(table["suites"]["classical"]) == set(table["suites"]["full"]) == {"lotto", "euromillions", "keno", "pick3", "jokerplus"}, table["suites"]
    for suite, games in table["suites"].items():
        for game, row in games.items():
            assert game in GAME_CONFIG and not helpers.is_market_game(game) and set(row) == set(PLANT_KINDS), (game, row)
            assert row["frequency"] is None or row["frequency"] in PLANT_LADDERS["frequency"], row
            assert row["serial"] is None or row["serial"] in PLANT_LADDERS["serial"], row
            found = smallest_detected(game, 10, 1000, 3, quantum=suite == "full", windows_test=496)
            assert found["measured"] == table["measured"] and found["suite"] == suite, found
            assert {k: found[k]["smallest"] for k in PLANT_KINDS} == row, found
            assert smallest_detected_line(found).startswith("the smallest planted bias") and f"({suite} suite" in smallest_detected_line(found)
    within = verdict(record([0.58] * 20, null20, shuffled20))
    assert within["status"] == "within" and within["smallest_detected"] == smallest_detected("lotto", 10, 1000, 3), within
    assert within["smallest_detected"]["suite"] == "classical" and within["smallest_detected"]["serial"]["smallest"] == 0.25, within
    # ... and only at the design it was measured at: the record's suite, window, draws, held-out windows, pipeline
    assert smallest_detected("lotto", 20, 1000, 3) is None and smallest_detected("lotto", 10, 500, 3) is None
    assert smallest_detected("lotto", 10, 1000, pipeline=1) is None and smallest_detected("crypto", 10, 1000, 3) is None
    assert smallest_detected("lotto", 10, 1000, 3, windows_test=300) is None and smallest_detected("lotto", 10, 1000, 3, quantum=None) is None
    full = verdict({**record([0.58] * 20, null20, shuffled20), "quantum": True})
    assert full["smallest_detected"] == smallest_detected("lotto", 10, 1000, 3, quantum=True), "a full-suite record never reads the classical row"
    assert full["smallest_detected"]["suite"] == "full" and full["smallest_detected"]["frequency"]["smallest"] == 1.75, full
    # the suites differ where the null bound does: Joker+'s serial plant is seen a ladder step later by the seven
    assert smallest_detected("jokerplus", 10, 1000, 3, quantum=True)["serial"]["smallest"] == 0.35
    assert smallest_detected("jokerplus", 10, 1000, 3, quantum=False)["serial"]["smallest"] == 0.25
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


def _self_check_reanalyze(record, real20, null20, shuffled20, grid_record, rank_record, small_record):
    """
    --reanalyze on a folder of its own: every record keeps its pipeline and is read by the version that belongs to it,
    a record of pipeline 5 at the level its verdict holds (rank_record: 39 x 20, no verdict yet; small_record: 3 fair
    histories read at 1 in 4).
    """
    import contextlib
    import io
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        for name, over in (("lotto", {"pipeline": 2}), ("pick3", {"game": "pick3"}), ("crypto", {"game": "crypto", "pipeline": 3, "direct_tests": {"version": 1, "tests": []}}),
                           ("shares", {"game": "shares", "pipeline": 2})):
            with open(os.path.join(folder, f"{name}-w10.json"), "w") as handle:
                json.dump({**record(real20, null20, shuffled20), **over}, handle)
        # the records of pipeline 4 beside them, a lottery and a market game: read by version 7, their grids left as they are
        for name in ("keno", "sharesweek"):
            with open(os.path.join(folder, f"{name}-w10.json"), "w") as handle:
                json.dump({**grid_record, "game": name}, handle)
        # the records of pipeline 5 beside those, a lottery and a market game: read by version 8 at 1 in RANK_ONE_IN;
        # and one a check made on a small design, whose verdict says it was read at 1 in 4: it is read so again, and
        # one whose verdict holds no usable level is read at the run's
        assert small_record["verdict"]["rank_one_in"] == 4 and small_record["verdict"]["status"] == "above", small_record["verdict"]
        for name, made in (("jokerplus", rank_record), ("cryptoweek", rank_record), ("euromillions", small_record),
                           ("eurodreams", {**small_record, "verdict": {"rank_one_in": "4"}})):
            with open(os.path.join(folder, f"{name}-w10.json"), "w") as handle:
                json.dump({**made, "game": name}, handle)
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            assert reanalyze(folder) == 0
        read = {}
        for name in ("lotto", "pick3", "crypto", "shares", "keno", "sharesweek", "jokerplus", "cryptoweek", "euromillions", "eurodreams"):
            with open(os.path.join(folder, f"{name}-w10.json")) as handle:
                read[name] = json.load(handle)
        # an older record stays a version-4 reading: it is not compared with a pipeline-3 one, nor that with a pipeline-4
        # one, nor that with a pipeline-5 one
        assert {name: (r["pipeline"], r["verdict"]["version"]) for name, r in read.items()} == {
            "lotto": (2, 4), "pick3": (3, 6), "crypto": (3, 5), "shares": (2, 4), "keno": (4, 7), "sharesweek": (4, 7),
            "jokerplus": (5, 8), "cryptoweek": (5, 8), "euromillions": (5, 8), "eurodreams": (5, 8)}, read
        assert read["keno"]["runs"] == grid_record["runs"] and read["keno"]["verdict"] == {**compute_verdict({**grid_record, "game": "keno"})}
        assert (read["keno"]["verdict"]["scale"], read["sharesweek"]["verdict"]["scale"]) == ("auc", "logit")
        assert "rank_one_in" not in read["keno"]["verdict"] and read["keno"]["verdict"]["band_k"] == 2.193, "pipeline 4 keeps its k"
        assert read["jokerplus"]["runs"] == rank_record["runs"] and read["jokerplus"]["verdict"] == compute_verdict({**rank_record, "game": "jokerplus"})
        assert (read["jokerplus"]["verdict"]["scale"], read["cryptoweek"]["verdict"]["scale"]) == ("auc", "logit")
        assert read["jokerplus"]["verdict"]["rank_one_in"] == RANK_ONE_IN and read["jokerplus"]["verdict"]["status"] == "above" and read["jokerplus"]["verdict"]["band_k"] is None
        assert read["euromillions"]["verdict"] == compute_verdict({**small_record, "game": "euromillions"}, one_in=4) and read["euromillions"]["verdict"]["status"] == "above"
        assert read["eurodreams"]["verdict"]["rank_one_in"] == RANK_ONE_IN and read["eurodreams"]["verdict"]["status"] == "failed", "3 fair histories are no rank at 1 in 40"
        assert "per_seed_null" in read["pick3"]["verdict"] and "per_history_null" not in read["pick3"]["verdict"]
        # the log's line says which rule read the record
        lines = {line.split()[0]: line for line in said.getvalue().splitlines()}
        assert "fair histories" in lines["keno"] and "20 reorderings" in lines["keno"] and "fair histories" not in lines["lotto"] and "seeds 20/20/20" in lines["lotto"], lines
        assert "(k 2.193, 20 histories" in lines["keno"] and "above 39 of 39 fair histories" in lines["jokerplus"] and "20 reorderings" in lines["jokerplus"], lines
        assert "above 3 of 3 fair histories" in lines["euromillions"] and "1 in 4 " in lines["euromillions"] and "no rank: 3 fair histories scored" in lines["eurodreams"], lines
        assert read["lotto"]["verdict"]["smallest_detected"]["measured"] == "2026-12-22" != read["pick3"]["verdict"]["smallest_detected"]["measured"]
        assert read["crypto"]["direct_tests"] == {"version": 1, "tests": []} and read["lotto"]["verdict"]["status"] == "above"


def _self_check_grid_verdict(record, z):
    """
    Verdict version 7 (2026-12-30) on hand-made grids of pipeline 4, no fit: like with like - the case the rule of before read
    "within" from the same runs -, the fair case, the rank among the histories, what counts as a history, failed,
    the market games' logit scale, and what a "within" may claim. Returns the first record, for --reanalyze's check.
    z: 20 values of mean 0 and sd 1.
    """
    # the records here say pipeline 4 themselves: version 7 reads them whatever PIPELINE_VERSION has become since
    # (_self_check_rank_verdict has the records of pipeline 5)
    assert GRID_VERDICT_VERSION == 7 and PIPELINE_VERSION >= 4
    models = ["logistic", "random_forest"]

    def results(v):
        # the best of this two-model suite is v, as in _self_check's runs(); None = a run whose whole suite failed
        return ({"logistic": {"auc": 0.5 + (v - 0.5) / 2, "seconds": 0.1}, "random_forest": {"auc": v, "balanced_accuracy": 0.5}}
                if v is not None else {label: {"error": "ValueError: boom"} for label in models})

    def grid(values, first):
        # values: M rows (a history) of n scores (a seed), through compact_grid as run_game stores them
        return compact_grid(models, range(first, first + len(values)), [[results(v) for v in row] for row in values])

    def grid_record(real, null, shuffled, game="lotto", windows=496):
        runs = {"real_vs_synthetic": [results(v) for v in real], "synthetic_vs_synthetic": grid(null, 1001),
                "shuffled_vs_synthetic": grid(shuffled, 1)}
        return {**record([], [], [], windows), "game": game, "pipeline": 4, "repetitions": len(real),
                "seeds": list(range(1, len(real) + 1)), "histories": len(null), "runs": runs}

    def verdict(rec, few=250):
        v = compute_verdict(rec, few_windows=few)
        json.dumps(v, allow_nan=False)
        assert v["version"] == 7 and v["pipeline"] == 4 and v["status"] in STATUSES and v["few_windows"] == few, v
        assert v["scale"] == ("logit" if helpers.is_market_game(rec["game"]) else "auc"), v
        assert "per_seed_null" not in v and "per_seed_shuffled" not in v, "version 7 has history means, no control seeds"
        if v["status"] not in ("too few draws", "failed", "cannot be decided"):
            assert v["status"] == ("above" if v["above_null_band"] and v["survives_marginals_control"] else
                                   "above band, not shuffled" if v["above_null_band"] else "within"), v
            assert v["above_null_band"] == (v["real_max_of_suite_mean"] > v["null_threshold"]), v
            assert v["survives_marginals_control"] == (v["real_max_of_suite_mean"] > v["shuffled_threshold"]), v
        return v

    def histories(centre, between, within, turn=0):
        # 20 histories x 20 seeds as measured on fair draws: a history's own part (sd `between`) and the far larger
        # history-x-seed noise (sd `within`). Every row holds all of z, shifted, so history m's mean is centre +
        # between x z[m + turn] exactly; the diagonal - history m on seed m, the one pair a seed ran until pipeline 3 -
        # holds all of z too (3m mod 20), so its mean is centre
        return [[centre + between * z[(m + turn) % 20] + within * z[(s + 2 * m) % 20] for s in range(20)] for m in range(20)]

    # LIKE WITH LIKE. A real history at 0.70 over 20 seeds; fair histories at 0.65 whose means differ by 0.012 and
    # whose single runs by 0.04. The rule of before, on the very runs it would have had (the diagonal): a bound for
    # one run, 0.65 + 2.19 x 0.04 - "within". Version 7 on the whole grid: a bound for one history's mean,
    # 0.65 + 2.19 x 0.012 = 0.676 - "above"
    real = [0.70 + 0.03 * x for x in z[::-1]]
    null, shuffled = histories(0.65, 0.012, 0.038), histories(0.65, 0.012, 0.038, turn=1)
    assert min(min(row) for row in null + shuffled) > 0.5
    diagonal = lambda rows: [rows[m][m] for m in range(20)]
    before = compute_verdict(record(real, diagonal(null), diagonal(shuffled)))
    assert before["version"] == 6 and before["status"] == "within" and before["null_threshold"] > 0.705 > before["real_max_of_suite_mean"], before
    assert abs(before["null_max_of_suite_mean"] - 0.65) < 1e-4 and before["null_max_of_suite_sd"] > 0.025, before
    first = grid_record(real, null, shuffled)
    v = verdict(first)
    assert v["status"] == "above" and v["above_null_band"] and v["survives_marginals_control"], v
    assert v["band_k"] == 2.193 and v["shuffled_k"] == 2.193 and v["band_coverage"] == 0.97725 and v["shuffled_margin_se"] == 2.0, v
    assert abs(v["null_max_of_suite_mean"] - 0.65) < 1e-4 and abs(v["null_max_of_suite_sd"] - 0.012) < 1e-4, v
    assert abs(v["null_threshold"] - (0.65 + 2.1934 * 0.012)) < 2e-4, v
    error = 0.012 * math.sqrt(1 / 20 + 2.1934 ** 2 / 38)
    assert abs(v["null_threshold_se"] - error) < 1e-4 and abs(v["shuffled_threshold_se"] - error) < 1e-4, v
    assert abs(v["shuffled_threshold_plain"] - (0.65 + 2.1934 * 0.012)) < 2e-4 and abs(v["shuffled_threshold"] - (v["shuffled_threshold_plain"] + 2 * error)) < 2e-4, v
    assert abs(v["real_max_of_suite_mean"] - 0.70) < 1e-4 and abs(v["real_max_of_suite_sd"] - 0.03) < 1e-4 and v["per_seed_real"] == [round(x, 4) for x in real], v
    assert v["seeds_scored"] == {"real": 20, "null": 20, "shuffled": 20} and v["histories_scored"] == {"null": 20, "shuffled": 20}, v
    assert all(abs(got - (0.65 + 0.012 * x)) < 1e-4 for got, x in zip(v["per_history_null"], z)), v["per_history_null"]
    assert all(abs(got - (0.65 + 0.012 * x)) < 1e-4 for got, x in zip(v["per_history_shuffled"], z[1:] + z[:1])), v["per_history_shuffled"]
    assert v["null_histories_above"] == 0 and v["shuffled_histories_above"] == 0 and v["seeds_inverted"] == {"real": 0, "null": 0, "shuffled": 0}, v
    assert "|AUC - 0.5|" in v["rule"] and "one further fair history" in v["rule"] and "reorderings" in v["rule"] and "logit" not in v["rule"], v["rule"]
    assert "|AUC - 0.5|" in v["metric"] and v["independent_windows_test"] == 49.6 and "25 windows that share no draw" in v["power_rule"], v
    # the keys of the older verdicts all stay, but for the two lists of control seeds
    assert set(v) == (set(before) - {"per_seed_null", "per_seed_shuffled"}) | {
        "histories_scored", "per_history_null", "per_history_shuffled", "null_histories_above", "shuffled_histories_above"}, set(v) ^ set(before)
    # the grid as the record keeps it: one AUC per model at 4 decimals, the histories' seeds, nothing else of a run
    kept = first["runs"]["synthetic_vs_synthetic"]
    assert set(kept) == {"grid", "models", "history_seeds", "auc", "errors"} and kept["grid"] is True and kept["errors"] == 0, set(kept)
    assert kept["models"] == models and kept["history_seeds"] == list(range(1001, 1021)) and first["runs"]["shuffled_vs_synthetic"]["history_seeds"] == list(range(1, 21))
    assert len(kept["auc"]) == 20 and all(len(row) == 20 and all(len(cell) == 2 for cell in row) for row in kept["auc"])
    assert kept["auc"][3][5] == [round(0.5 + (null[3][5] - 0.5) / 2, 4), round(null[3][5], 4)], kept["auc"][3][5]
    assert isinstance(first["runs"]["real_vs_synthetic"], list) and len(first["runs"]["real_vs_synthetic"]) == 20
    assert [_best_folded(run) for run in grid_results(kept)[:20]] == [round(x, 4) for x in null[0]], "the log's lines read the grid back"

    # THE FAIR CASE: a real history like the fair ones stays within, and its place among them is counted exactly
    fair = verdict(grid_record([0.655 + 0.03 * x for x in z], null, shuffled))
    place = sum(0.65 + 0.012 * x >= 0.655 for x in z)
    assert fair["status"] == "within" and not fair["above_null_band"] and 3 <= place <= 10, (fair, place)
    assert fair["null_histories_above"] == place and fair["shuffled_histories_above"] == place, (fair["null_histories_above"], place)
    # past the fair histories but not past its own reorderings: a marginal, as before
    marginal = verdict(grid_record(real, null, histories(0.70, 0.012, 0.038)))
    assert marginal["status"] == "above band, not shuffled" and marginal["shuffled_histories_above"] == sum(x >= 0 for x in z), marginal
    # inside the margin of the reorderings' bound is not above it (the margin of version 3, kept)
    edge = verdict(grid_record([0.68 + 0.03 * x for x in z], null, shuffled))
    assert edge["shuffled_threshold_plain"] < edge["real_max_of_suite_mean"] < edge["shuffled_threshold"] and edge["status"] == "above band, not shuffled", edge
    # at or above: a history whose mean equals the real one counts, the real history is one of M + 1
    tie = verdict(grid_record([0.62, 0.62], [[0.60, 0.60], [0.62, 0.62], [0.70, 0.70]], [[0.55, 0.55], [0.56, 0.56]]))
    assert tie["null_histories_above"] == 2 and tie["shuffled_histories_above"] == 0 and tie["histories_scored"] == {"null": 3, "shuffled": 2}, tie
    assert tie["band_k"] == 5.227 and tie["shuffled_k"] > 17 and tie["per_history_null"] == [0.6, 0.62, 0.7], "each bound's k from its own histories"
    spread = statistics.stdev([0.60, 0.62, 0.70])
    assert abs(tie["null_threshold"] - (0.64 + band_factor(3) * spread)) < 1e-4 and abs(tie["null_threshold_se"] - spread * math.sqrt(1 / 3 + band_factor(3) ** 2 / 4)) < 1e-4, tie
    # a run is read on its best |AUC - 0.5|, in a grid too: 0.38 counts as 0.62 and is counted as inverted
    low = verdict(grid_record([0.9, 0.9], [[0.38, 0.62], [0.60, 0.60]], [[0.38, 0.38], [0.60, 0.60]]))
    assert low["per_history_null"] == [0.62, 0.6] and low["seeds_inverted"] == {"real": 0, "null": 1, "shuffled": 2}, low

    # WHAT COUNTS AS A HISTORY: one whose seeds scored at least once, read on the seeds that did
    part = grid_record(real, [[0.60, None, 0.62]] + [[0.64 + 0.01 * m] * 3 for m in range(4)], [[0.6] * 3, [0.61] * 3, [None] * 3])
    assert part["runs"]["synthetic_vs_synthetic"]["errors"] == 2 and part["runs"]["shuffled_vs_synthetic"]["errors"] == 6
    v = verdict(part)
    assert v["per_history_null"][0] == 0.61 and v["histories_scored"] == {"null": 5, "shuffled": 2} and v["seeds_scored"] == {"real": 20, "null": 2, "shuffled": 3}, v
    assert v["status"] != "failed" and v["band_k"] == round(band_factor(5), 3) and v["shuffled_k"] == round(band_factor(2), 3), v
    # FAILED: one history is no spread, so no bound - on either control - and neither is one real seed; no number,
    # both flags False, never "within"
    for broken in (grid_record(real, [[0.6] * 20], shuffled), grid_record(real, null, [[0.6] * 20, [None] * 20]),
                   grid_record([0.9] + [None] * 19, null, shuffled), grid_record(real, [], []),
                   {**first, "runs": {**first["runs"], "synthetic_vs_synthetic": record([], real, [])["runs"]["synthetic_vs_synthetic"]}},
                   {**first, "runs": {}}):
        v = verdict(broken)
        assert v["status"] == "failed" and not v["above_null_band"] and not v["survives_marginals_control"] and not v["undecidable"], v
        assert all(v[k] is None for k in ("real_max_of_suite_mean", "real_max_of_suite_sd", "null_max_of_suite_mean",
                                          "null_max_of_suite_sd", "shuffled_max_of_suite_mean", "shuffled_max_of_suite_sd",
                                          "band_k", "shuffled_k", "null_threshold", "null_threshold_se", "shuffled_threshold",
                                          "shuffled_threshold_plain", "shuffled_threshold_se", "null_histories_above",
                                          "shuffled_histories_above")), v
    assert verdict(grid_record(real, [[0.6] * 20], shuffled))["histories_scored"] == {"null": 1, "shuffled": 20}
    # WHAT IS NOT A SCORE (2026-12-30): a None, a NaN or a text in the place of an AUC is a failed fit on the real side as
    # it is in a grid - that seed is left out, nothing raises; a row or a cell that is not a list holds no score
    odd = {**first, "runs": {**first["runs"], "real_vs_synthetic": [
        {"logistic": {"auc": None}, "random_forest": {"auc": float("nan")}}, {"logistic": {"auc": "0.9"}, "random_forest": None}]
        + first["runs"]["real_vs_synthetic"][2:]}}
    v = verdict(odd)
    assert v["seeds_scored"]["real"] == 18 and v["per_seed_real"] == [round(x, 4) for x in real[2:]] and v["status"] == "above", v
    assert verdict({**first, "runs": {**first["runs"], "real_vs_synthetic": first["runs"]["synthetic_vs_synthetic"]}})["status"] == "failed", "a grid is no real side"
    for auc in ([0.6, 0.61], [[0.6, 0.61], [0.6, 0.6]], 0.6, "0.6"):
        v = verdict({**first, "runs": {**first["runs"], "synthetic_vs_synthetic": {"grid": True, "models": models, "history_seeds": [1001, 1002], "auc": auc}}})
        assert v["status"] == "failed" and v["histories_scored"] == {"null": 0, "shuffled": 20} and v["null_threshold"] is None, (auc, v)
    # a record that says it is older than its grids is read by the version of the pipeline it names, where a grid is no
    # list of seeds: failed - never an exception that stops --reanalyze, never a version-7 reading of another pipeline
    older = compute_verdict({**first, "pipeline": 3})
    assert older["version"] == LOTTERY_VERDICT_VERSION and older["status"] == "failed" and older["seeds_scored"] == {"real": 20, "null": 0, "shuffled": 0}, older
    # a real mean that only touches the bound has not cleared it, under version 7 as under the older rule
    touch = verdict(grid_record([0.6, 0.6], [[0.6, 0.6], [0.6, 0.6]], [[0.55, 0.55], [0.55, 0.55]]))
    assert touch["real_max_of_suite_mean"] == touch["null_threshold"] == 0.6 and touch["status"] == "within" and not touch["above_null_band"], touch
    # too few draws comes first and keeps its numbers; a bound no score can pass decides nothing (2 histories: k 17)
    v = verdict(grid_record(real, null, shuffled, windows=150))
    assert v["status"] == "too few draws" and v["too_few_draws"] and v["null_threshold"] is not None and v["above_null_band"], v
    assert verdict(grid_record(real, [[0.6] * 20], shuffled, windows=150))["status"] == "too few draws"
    v = verdict(grid_record([0.99, 0.99], [[0.60, 0.60], [0.70, 0.70]], [[0.60, 0.60], [0.61, 0.61]]))
    assert v["null_threshold"] > 1 and v["status"] == "cannot be decided" and v["undecidable"], v

    # THE MARKET GAMES keep the logit scale of version 5: a run's score to the logit (clipped), a history's mean and
    # the bound taken there, all given back as AUCs
    days = [[0.83 + 0.02 * z[m] + 0.05 * z[(s + 2 * m) % 20] for s in range(20)] for m in range(20)]
    fair_days = histories(0.60, 0.012, 0.03)
    crypto = grid_record([1.0] * 20, fair_days, days, game="crypto")
    v = verdict(crypto)
    stored = crypto["runs"]["shuffled_vs_synthetic"]["auc"]
    means = [statistics.fmean(logit(folded_auc(cell[1])) for cell in row) for row in stored]
    plain = statistics.fmean(means) + 2.1934 * statistics.stdev(means)
    margin = 2 * statistics.stdev(means) * math.sqrt(1 / 20 + 2.1934 ** 2 / 38)
    assert v["scale"] == "logit" and "on the logit scale" in v["rule"] and v["status"] == "above", v
    assert abs(v["shuffled_threshold_plain"] - from_logit(plain)) < 1e-4 and abs(v["shuffled_threshold"] - from_logit(plain + margin)) < 1e-4, (v, from_logit(plain))
    assert abs(v["shuffled_max_of_suite_mean"] - from_logit(statistics.fmean(means))) < 1e-4 and v["shuffled_threshold"] < SCORE_TOP, v
    assert v["per_history_shuffled"] == [round(from_logit(x), 4) for x in means], "a history's mean is taken on the logit scale"
    assert abs(v["shuffled_max_of_suite_sd"] - statistics.stdev(from_logit(x) for x in means)) < 1e-4, "the spread is that of the values the page draws"
    assert v["real_max_of_suite_mean"] == round(SCORE_TOP, 4) and v["real_max_of_suite_sd"] == 0 and 0 < v["null_threshold_se"] < 0.02, v
    # ... which is not the mean of the AUCs: the same grids under a lottery game's name are read on the AUC scale
    as_lottery = verdict({**crypto, "game": "lotto"})
    assert as_lottery["scale"] == "auc" and as_lottery["per_history_shuffled"] != v["per_history_shuffled"], as_lottery
    assert abs(as_lottery["per_history_shuffled"][0] - statistics.fmean(cell[1] for cell in stored[0])) < 1e-4, as_lottery
    # reorderings that all reach the top leave nothing to pass; a single 1.0 is clipped, not infinite
    top = verdict(grid_record([1.0] * 20, fair_days, [[1.0] * 20] * 20, game="crypto"))
    assert top["status"] == "cannot be decided" and top["per_history_shuffled"] == [round(SCORE_TOP, 4)] * 20 and top["shuffled_histories_above"] == 20, top
    one = verdict(grid_record([0.95] * 20, fair_days, [[1.0] + row[1:] for row in days], game="crypto"))
    assert one["shuffled_threshold"] < 1 and not math.isnan(one["shuffled_threshold"]), one
    assert verdict(grid_record([1.0] * 20, fair_days, days, game="crypto", windows=112))["status"] == "too few draws"

    # WHAT A "WITHIN" MAY CLAIM: the row of pipeline 4's table, only for a record made with the table's seeds and
    # histories; nothing while the row is not measured, and never a row of another pipeline's table
    table = SMALLEST_DETECTED_4
    assert table["pipeline"] == 4 and table["measured"] == "2026-12-30" and table["seeds"] == 20 and table["null_histories"] == 20, table
    assert table["window"] == 10 and table["draws"] == 1000 and table["windows_test"] == 496 and table["share"] == DETECT_SHARE
    assert set(table["suites"]) == {"classical", "full"}
    assert all(set(games) == {"lotto", "euromillions", "keno", "pick3", "jokerplus"} for games in table["suites"].values()), table["suites"]
    for suite, games in table["suites"].items():
        for game, row in games.items():
            found = smallest_detected(game, 10, 1000, 4, quantum=suite == "full", windows_test=496, seeds=20, histories=20)
            if row is None:
                assert found is None, "a row not measured yet gives no figure"
                continue
            assert set(row) == set(PLANT_KINDS) and all(row[kind] is None or row[kind] in PLANT_LADDERS[kind] for kind in PLANT_KINDS), (game, row)
            assert found["measured"] == "2026-12-30" and found["suite"] == suite and {k: found[k]["smallest"] for k in PLANT_KINDS} == row, found
    kept_row = table["suites"]["classical"]["lotto"]
    table["suites"]["classical"]["lotto"] = {"frequency": 1.5, "serial": 0.2}
    try:
        within = verdict(grid_record([0.655 + 0.03 * x for x in z], null, shuffled))
        found = smallest_detected("lotto", 10, 1000, 4, quantum=False, windows_test=496, seeds=20, histories=20)
        assert within["status"] == "within" and within["smallest_detected"] == found and found["serial"]["smallest"] == 0.2 and found["suite"] == "classical", within
        # version 7 goes by the seeds the run asked for, as it always did: a real history that lost a seed keeps the
        # row (version 8 reads such a record as another design, _self_check_rank_verdict; 2026-12-31, review)
        lost_one = verdict(grid_record([None] + [0.655 + 0.03 * x for x in z][1:], null, shuffled))
        assert lost_one["seeds_scored"]["real"] == 19 and lost_one["smallest_detected"] == found, lost_one
        assert smallest_detected("lotto", 10, 1000, seeds=20, histories=20) is None, "pipeline 4 is no longer the default: 20 histories are no row of pipeline 5's table"
        # other seeds, other histories or neither given: no figure
        assert smallest_detected("lotto", 10, 1000, 4, seeds=4, histories=20) is None and smallest_detected("lotto", 10, 1000, 4, seeds=20, histories=10) is None
        assert smallest_detected("lotto", 10, 1000, 4) is None and smallest_detected("lotto", 10, 1000, 4, seeds=20) is None
        assert smallest_detected("lotto", 10, 1000, 4, windows_test=300, seeds=20, histories=20) is None and smallest_detected("lotto", 20, 1000, 4, seeds=20, histories=20) is None
        assert smallest_detected("lotto", 10, 1000, 4, quantum=None, seeds=20, histories=20) is None
        assert smallest_detected("lotto", 10, 1000, 4, quantum=True, seeds=20, histories=20) == (
            None if table["suites"]["full"]["lotto"] is None else smallest_detected("lotto", 10, 1000, 4, True, 496, 20, 20)), "never the other suite's row"
        short = grid_record([0.6, 0.6, 0.6], [[0.60] * 3, [0.62] * 3, [0.64] * 3], [[0.60] * 3, [0.62] * 3, [0.64] * 3])
        assert verdict(short)["status"] == "within" and verdict(short)["smallest_detected"] is None, "3 seeds x 3 histories is another design"
        # the tables of the older pipelines are theirs alone
        assert smallest_detected("lotto", 10, 1000, 3)["serial"]["smallest"] == 0.25 and smallest_detected("lotto", 10, 1000, 3, seeds=20, histories=20)["measured"] == "2026-12-29"
    finally:
        table["suites"]["classical"]["lotto"] = kept_row
    return first


def _self_check_rank_verdict(record, z):
    """
    Verdict version 8 (2026-12-31) on hand-made grids: the real history passes the null leg iff no fair history is at
    or above it (39 histories), a tie with the highest fails, 38 scored histories are no rank, 79 allow one above;
    the market games' logit scale; no k and no standard error, and nothing that is not JSON; a small design through
    one_in; pipeline 4 beside it, read as it was. Then the two things the rank rests on: a seeded simulation on skewed
    fair means (1 fair history in 40 passes, where the normal bound of version 7 lets clearly more pass), and - the
    one part with fits, six comparisons on small tables - a fair history in the real leg scoring exactly what it
    scores as a row of the null grid. Returns (a record of 39 x 20, one of a small design read at 1 in 4), for
    --reanalyze's check. z: 20 values of mean 0 and sd 1.
    """
    assert PIPELINE_VERSION == 5 and RANK_VERDICT_VERSION == 8 and RANK_ONE_IN == 40, (PIPELINE_VERSION, RANK_VERDICT_VERSION, RANK_ONE_IN)
    assert NULL_HISTORIES == RANK_ONE_IN - 1 == 39 and REORDERINGS == 20, (NULL_HISTORIES, REORDERINGS)
    models = ["logistic", "random_forest"]

    def results(v):
        # the best of this two-model suite is v, as in _self_check's runs(); None = a run whose whole suite failed
        return ({"logistic": {"auc": 0.5 + (v - 0.5) / 2, "seconds": 0.1}, "random_forest": {"auc": v, "balanced_accuracy": 0.5}}
                if v is not None else {label: {"error": "ValueError: boom"} for label in models})

    def grid(values, first):
        return compact_grid(models, range(first, first + len(values)), [[results(v) for v in row] for row in values])

    def rank_record(real, null, shuffled, game="lotto", windows=496):
        # real: one score per seed; null and shuffled: rows (a history) of scores (a seed), as run_game stores them
        runs = {"real_vs_synthetic": [results(v) for v in real], "synthetic_vs_synthetic": grid(null, 1001),
                "shuffled_vs_synthetic": grid(shuffled, 1)}
        return {**record([], [], [], windows), "game": game, "pipeline": 5, "repetitions": len(real),
                "seeds": list(range(1, len(real) + 1)), "histories": len(null), "reorderings": len(shuffled), "runs": runs}

    def verdict(rec, few=250, one_in=RANK_ONE_IN):
        v = compute_verdict(rec, few_windows=few, one_in=one_in)
        json.dumps(v, allow_nan=False)   # a rank has no k and no standard error: None, never NaN
        assert v["version"] == 8 and v["pipeline"] == 5 and v["status"] in STATUSES and v["few_windows"] == few and v["rank_one_in"] == one_in, v
        assert v["scale"] == ("logit" if helpers.is_market_game(rec["game"]) else "auc"), v
        assert v["band_k"] is None and v["null_threshold_se"] is None, "a rank has no k and no standard error"
        m = v["histories_scored"]["null"]
        if v["null_threshold"] is None:
            # no rank: every number of the null leg None, both flags False
            assert v["status"] in ("failed", "too few draws") and not v["above_null_band"] and not v["survives_marginals_control"], v
            assert all(v[k] is None for k in ("rank_allowed", "null_rank_p", "null_threshold_normal", "null_histories_above",
                                              "shuffled_histories_above", "real_max_of_suite_mean", "null_max_of_suite_mean",
                                              "shuffled_threshold", "shuffled_k")), v
            return v
        # the flag is the count's, the count is the listed means', and the bound says the same in one number
        assert v["rank_allowed"] == (m + 1) // one_in - 1 >= 0 and v["above_null_band"] == (v["null_histories_above"] <= v["rank_allowed"]), v
        assert v["null_rank_p"] == round((1 + v["null_histories_above"]) / (m + 1), 4), v
        assert v["above_null_band"] == ((1 + v["null_histories_above"]) * one_in <= m + 1), "the same in whole numbers"
        assert v["null_threshold"] == sorted(v["per_history_null"], reverse=True)[v["rank_allowed"]], v
        if v["status"] not in ("too few draws", "cannot be decided"):
            assert v["status"] == ("above" if v["above_null_band"] and v["survives_marginals_control"] else
                                   "above band, not shuffled" if v["above_null_band"] else "within"), v
        return v

    # 39 FAIR HISTORIES x 20 seeds, their means 0.600, 0.601 .. 0.638 exactly (every row holds all of z around its
    # mean); 20 reorderings around 0.60. The real history passes iff none of the 39 is at or above it
    flat = lambda centre, spread=0.0: [round(centre, 4)] * 2 if not spread else [centre + spread * x for x in z]
    null39 = [[0.600 + 0.001 * m + 0.03 * z[(s + 2 * m) % 20] for s in range(20)] for m in range(39)]
    shuffled20 = [[0.60 + 0.004 * z[m] + 0.03 * z[(s + 3 * m) % 20] for s in range(20)] for m in range(20)]
    assert min(min(row) for row in null39 + shuffled20) > 0.5
    first = rank_record(flat(0.6405, 0.02), null39, shuffled20)
    v = verdict(first)
    assert v["status"] == "above" and v["above_null_band"] and v["null_histories_above"] == 0 and v["rank_allowed"] == 0 and v["null_rank_p"] == 0.025, v
    assert v["histories_scored"] == {"null": 39, "shuffled": 20} and v["seeds_scored"] == {"real": 20, "null": 20, "shuffled": 20}, v
    assert v["null_threshold"] == 0.638 == max(v["per_history_null"]) and len(v["per_history_null"]) == 39 and len(v["per_history_shuffled"]) == 20, v
    assert abs(v["null_max_of_suite_mean"] - 0.619) < 1e-4 and abs(v["null_max_of_suite_sd"] - statistics.stdev(0.6 + 0.001 * m for m in range(39))) < 1e-4, v
    # THE SAME SEEDS (2026-12-31): a real history that scored on its last ten seeds only is ranked among fair
    # histories read over those ten and no other. Here every control scores 0.9 on the first ten seeds: read over
    # all twenty each of them would stand far above the real 0.65 (within, 39 at or above)
    half = lambda rows: [[0.9] * 10 + [round(statistics.fmean(row), 4)] * 10 for row in rows]
    lost = rank_record([None] * 10 + [0.65] * 9 + [0.6501], half(null39), half(shuffled20))
    seen = verdict(lost)
    assert seen["seeds_scored"] == {"real": 10, "null": 10, "shuffled": 10} and seen["histories_scored"] == {"null": 39, "shuffled": 20}, seen
    assert seen["status"] == "above" and seen["null_histories_above"] == 0 and seen["null_threshold"] == 0.638 and seen["shuffled_max_of_suite_mean"] < 0.61, seen
    # a control history that scored on none of the real one's seeds does not count: 38 are left and the rank has no bound
    gone = rank_record([None] * 10 + [0.65] * 9 + [0.6501], [[0.9] * 10 + [None] * 10] + half(null39)[1:], half(shuffled20))
    seen = verdict(gone)
    assert seen["status"] == "failed" and seen["histories_scored"] == {"null": 38, "shuffled": 20} and seen["null_threshold"] is None, seen
    # a real history that scored on NO seed has no seeds to read the controls over: failed, and the controls are
    # counted as they scored, so the log names the leg that failed (2026-12-31, review: it read "0 fair histories scored")
    seen = verdict(rank_record([None] * 20, null39, shuffled20))
    assert seen["status"] == "failed" and seen["seeds_scored"] == {"real": 0, "null": 20, "shuffled": 20} and seen["histories_scored"] == {"null": 39, "shuffled": 20}, seen
    assert "no rank: 39 fair histories scored, but 0 real seeds and 20 reorderings" in verdict_line({"game": "lotto", "verdict": seen}), verdict_line({"game": "lotto", "verdict": seen})
    # version 7 reads every seed of a control, as it did
    assert compute_verdict({**lost, "pipeline": 4})["status"] == "within"
    # version 7's bound over the same 39 means stands beside it and decides nothing: these means have no tail, so it
    # lies above the real history that the rank lets pass
    normal = 0.619 + band_factor(39) * statistics.stdev(0.6 + 0.001 * m for m in range(39))
    assert abs(v["null_threshold_normal"] - normal) < 2e-4 and v["null_threshold_normal"] > v["real_max_of_suite_mean"] > v["null_threshold"], v
    # the shuffled leg is version 7's, from its own count: k of 20 reorderings, the margin, the count at or above
    error = 0.004 * math.sqrt(1 / 20 + 2.1934 ** 2 / 38)
    assert v["shuffled_k"] == 2.193 and abs(v["shuffled_threshold_plain"] - (0.60 + 2.1934 * 0.004)) < 2e-4 and abs(v["shuffled_threshold_se"] - error) < 1e-4, v
    assert abs(v["shuffled_threshold"] - (v["shuffled_threshold_plain"] + 2 * error)) < 2e-4 and v["shuffled_histories_above"] == 0 and v["shuffled_margin_se"] == 2.0, v
    assert "rank" in v["rule"] and "1 time in 40" in v["rule"] and "39 fair histories" in v["rule"] and "one further fair history" not in v["rule"] and "logit" not in v["rule"], v["rule"]
    # every key of version 7 stays; four are new
    seven = compute_verdict({**first, "pipeline": 4})
    assert seven["version"] == 7 and set(v) == set(seven) | {"rank_one_in", "rank_allowed", "null_rank_p", "null_threshold_normal"}, set(v) ^ set(seven)
    assert seven["band_k"] == round(band_factor(39), 3) and abs(seven["null_threshold"] - v["null_threshold_normal"]) < 1e-4 and not seven["above_null_band"], seven
    line = verdict_line({**first, "verdict": v})
    assert "above 39 of 39 fair histories" in line and "20 reorderings" in line and "1 in 40" in line, line

    # PASSES IFF NO FAIR HISTORY IS AT OR ABOVE: real means on a grid of values around the top of the 39, two seeds
    # of one value each so that a mean is that value to the last bit
    exact39 = [flat(0.600 + 0.001 * m) for m in range(39)]
    quiet = [flat(0.55), flat(0.55)]        # two reorderings of one mean: their bound is 0.55, out of the way
    for real in (0.61, 0.6375, 0.6379, 0.638, 0.6381, 0.65):
        v = verdict(rank_record(flat(real), exact39, quiet))
        above = sum(round(0.600 + 0.001 * m, 4) >= real for m in range(39))
        assert v["null_histories_above"] == above and v["above_null_band"] == (above == 0) == (real > 0.638), (real, v)
        assert v["status"] == ("above" if above == 0 else "within") and v["null_threshold"] == 0.638 and v["null_rank_p"] == round((1 + above) / 40, 4), (real, v)
    # A TIE WITH THE HIGHEST FAILS: the real history is one of 40 and shares the top place
    tie = verdict(rank_record(flat(0.638), exact39, quiet))
    assert tie["real_max_of_suite_mean"] == tie["null_threshold"] == 0.638 and tie["null_histories_above"] == 1 and tie["status"] == "within" and tie["null_rank_p"] == 0.05, tie
    assert "above 38 of 39 fair histories" in verdict_line({"game": "lotto", "verdict": tie})
    # the real leg is read at the 4 decimals a grid keeps: 0.63804 is 0.6380 and ties, as it would as a row of the grid
    assert verdict(rank_record([0.63804, 0.63804], exact39, quiet))["null_histories_above"] == 1
    assert grid([[0.63804, 0.63804]], 1)["auc"][0][0][1] == 0.638
    # the rank is on the means as they are, never on the 4 decimals the verdict shows: 0.638025 over four seeds is
    # above a fair 0.638 while both read 0.638 in the record (2026-12-31, review: a rank on the rounded means passed
    # every case before)
    fine = verdict(rank_record([0.638, 0.638, 0.638, 0.6381], [[round(0.600 + 0.001 * m, 4)] * 4 for m in range(39)], [[0.55] * 4] * 2))
    assert fine["above_null_band"] and fine["null_histories_above"] == 0 and fine["status"] == "above", fine
    assert fine["real_max_of_suite_mean"] == fine["null_threshold"] == 0.638 and fine["null_rank_p"] == 0.025, fine
    # a run is read on its best |AUC - 0.5| on either side, in the rank too: 0.36 counts as 0.64
    low = verdict(rank_record(flat(0.6381), exact39[:38] + [[0.36, 0.36]], quiet))
    assert low["null_histories_above"] == 1 and low["null_threshold"] == 0.64 and low["seeds_inverted"]["null"] == 2 and low["status"] == "within", low

    # 38 SCORED HISTORIES ARE NO RANK: failed, no bound - whether 38 were run or one of 39 did not score at all
    for null in (exact39[:38], exact39[:38] + [[None, None]], []):
        v = verdict(rank_record(flat(0.70), null, quiet))
        assert v["status"] == "failed" and v["null_threshold"] is None and v["histories_scored"]["null"] == min(38, len(null)), v
    lost = verdict_line({"game": "lotto", "verdict": verdict(rank_record(flat(0.70), exact39[:38], quiet))})
    assert "no rank: 38 fair histories scored, 1 in 40 needs 39" in lost, lost
    # ... and so are fewer than 2 real seeds or fewer than 2 reorderings, as before
    for broken in (rank_record([0.70, None], exact39, quiet), rank_record(flat(0.70), exact39, quiet[:1]), {**first, "runs": {}},
                   {**first, "runs": {**first["runs"], "synthetic_vs_synthetic": record([], [0.6] * 39, [])["runs"]["synthetic_vs_synthetic"]}}):
        v = verdict(broken)
        assert v["status"] == "failed" and v["null_threshold"] is None, v
    lost = verdict_line({"game": "lotto", "verdict": verdict(rank_record([0.70, None], exact39, quiet))})
    assert "no rank: 39 fair histories scored, but 1 real seeds and 2 reorderings (2 of each are needed)" in lost, lost
    # too few draws comes first: with a rank it keeps its numbers, without one it has no bound (main_game reads that)
    v = verdict(rank_record(flat(0.70), exact39, quiet, windows=150))
    assert v["status"] == "too few draws" and v["null_threshold"] == 0.638 and v["above_null_band"] and v["null_histories_above"] == 0, v
    v = verdict(rank_record(flat(0.70), exact39[:38], quiet, windows=150))
    assert v["status"] == "too few draws" and v["null_threshold"] is None and not v["above_null_band"], v
    # a history that scored on one seed only still counts, on that seed (as version 7 counts it)
    part = verdict(rank_record(flat(0.70), exact39[:38] + [[None, 0.61]], quiet))
    assert part["status"] == "above" and part["histories_scored"]["null"] == 39 and part["seeds_scored"]["null"] == 1, part
    # a bound no score can pass decides nothing: a fair history at the very top
    v = verdict(rank_record([1.0, 1.0], exact39[:38] + [[1.0, 1.0]], quiet))
    assert v["status"] == "cannot be decided" and v["undecidable"] and v["null_threshold"] == 1.0 and v["null_histories_above"] == 1, v

    # 79 HISTORIES ALLOW ONE ABOVE: the bound is then the second highest. 78 still allow none
    exact79 = [flat(0.600 + 0.0005 * m) for m in range(79)]          # 0.6000 .. 0.6390
    for real, above in ((0.6395, 0), (0.639, 1), (0.6388, 1), (0.6385, 2), (0.6382, 2), (0.62, 39)):
        v = verdict(rank_record(flat(real), exact79, quiet))
        assert v["rank_allowed"] == 1 and v["null_histories_above"] == above and v["above_null_band"] == (above <= 1), (real, v)
        assert v["null_threshold"] == 0.6385 == sorted(v["per_history_null"])[-2] and v["null_rank_p"] == round((1 + above) / 80, 4), (real, v)
    v = verdict(rank_record(flat(0.6382), exact79[:78], quiet))
    assert v["rank_allowed"] == 0 and v["null_histories_above"] == 1 and not v["above_null_band"] and v["null_threshold"] == 0.6385 and v["null_rank_p"] == round(2 / 79, 4), v
    # the count allowed at every number of histories, and the same rule as a p: (1 + above) / (m + 1) <= 1 / 40
    assert rank_bound([0.6] * 38, 0.7) is None and rank_bound([], 0.7) is None
    for m, allowed in ((39, 0), (40, 0), (78, 0), (79, 1), (118, 1), (119, 2), (399, 9)):
        means = [0.5 + 0.001 * i for i in range(m)]
        for above in range(0, allowed + 3):
            real = means[-above] - 0.0005 if above else 1.0
            got = rank_bound(means, real)
            assert got == (above, allowed, above <= allowed, sorted(means)[-1 - allowed]), (m, above, got)
            assert got[2] == ((1 + above) / (m + 1) <= 1 / RANK_ONE_IN + 1e-12) == (real > got[3]), (m, above, got)
    try:
        rank_bound([0.6], 0.7, 1)
    except ValueError:
        pass
    else:
        raise AssertionError("1 in 1 is no level")

    # THE MARKET GAMES keep the logit scale: a history's mean, the rank and the bound are taken there. The fair
    # history [0.60, 0.80] is 0.70 as a mean of AUCs and 0.7101 on the logit scale: above a real 0.707 there only
    days = [flat(0.55 + 0.002 * m) for m in range(37)] + [[0.60, 0.80], [0.70, 0.71]]
    reordered = [[0.62 + 0.01 * z[m] + 0.02 * z[(s + m) % 20] for s in range(20)] for m in range(20)]
    crypto = rank_record(flat(0.707), days, reordered, game="crypto")
    v = verdict(crypto)
    on_scale = [statistics.fmean(logit(value) for value in row) for row in days]
    assert v["scale"] == "logit" and "on the logit scale" in v["rule"] and v["null_histories_above"] == 1 and v["status"] == "within", v
    assert v["null_threshold"] == round(from_logit(max(on_scale)), 4) == 0.7101 and v["per_history_null"] == [round(from_logit(x), 4) for x in on_scale], v
    assert abs(v["null_threshold_normal"] - from_logit(statistics.fmean(on_scale) + band_factor(39) * statistics.stdev(on_scale))) < 1e-4, v
    assert abs(v["null_max_of_suite_mean"] - from_logit(statistics.fmean(on_scale))) < 1e-4, v
    assert abs(v["null_max_of_suite_sd"] - statistics.stdev(from_logit(x) for x in on_scale)) < 1e-4, "the spread is that of the values the page draws"
    assert v["real_max_of_suite_mean"] == 0.707 and v["shuffled_k"] == 2.193 and 0.62 < v["shuffled_threshold_plain"] < v["shuffled_threshold"] < 0.70, v
    as_lottery = verdict({**crypto, "game": "lotto"})
    assert as_lottery["scale"] == "auc" and as_lottery["null_histories_above"] == 0 and as_lottery["null_threshold"] == 0.705 and as_lottery["status"] == "above", as_lottery
    # the real leg is read at the grid's 4 decimals on that scale too: 0.70004 and 0.71004 are the fair history
    # [0.70, 0.71] to the last bit, a tie (2026-12-31, review: no case held a market game's real leg to it)
    assert verdict(rank_record([0.70004, 0.71004], days, reordered, game="crypto"))["null_histories_above"] == 2
    assert verdict(rank_record([0.7001, 0.7101], days, reordered, game="crypto"))["null_histories_above"] == 1
    # a real history past every fair one and past its own reorderings reads above on that scale too; all at the top: no reading
    assert verdict(rank_record(flat(0.95), days, reordered, game="crypto"))["status"] == "above"
    top = verdict(rank_record([1.0, 1.0], days, [[1.0] * 20] * 20, game="crypto"))
    assert top["status"] == "cannot be decided" and top["above_null_band"] and top["real_max_of_suite_mean"] == round(SCORE_TOP, 4), top
    assert verdict(rank_record(flat(0.95), days, reordered, game="crypto", windows=112))["status"] == "too few draws"

    # A SMALL DESIGN through one_in: 3 fair histories decide at 1 in 4, and at the run's own level they are no rank
    small = rank_record([0.66, 0.68], [[0.60, 0.62], [0.63, 0.61], [0.64, 0.66]], [[0.60, 0.61], [0.61, 0.60]])
    v = verdict(small, one_in=4)
    assert v["status"] == "above" and v["rank_allowed"] == 0 and v["null_rank_p"] == 0.25 and v["null_threshold"] == 0.65 and "1 time in 4 " in v["rule"], v
    assert verdict(small)["status"] == "failed" and verdict(small, one_in=5)["status"] == "failed", "under one_in - 1 histories"
    assert verdict(small, one_in=2)["rank_allowed"] == 1 and verdict(small, one_in=2)["null_threshold"] == 0.62, "4 // 2 - 1 = 1 may be above"
    # 1 in 2 decides on a single fair history, which has no spread: no sd and no normal bound, and still JSON
    one = verdict({**small, "runs": {**small["runs"], "synthetic_vs_synthetic": grid([[0.60, 0.62]], 1001)}}, one_in=2)
    assert one["status"] == "above" and one["null_max_of_suite_sd"] is None and one["null_threshold_normal"] is None and one["null_threshold"] == 0.61, one
    # pipeline 4 does not know the level: the same record under that number is version 7's, whatever one_in says
    assert compute_verdict({**small, "pipeline": 4}, one_in=4) == compute_verdict({**small, "pipeline": 4}) and "rank_one_in" not in compute_verdict({**small, "pipeline": 4})

    # WHAT A "WITHIN" MAY CLAIM: the row of pipeline 5's table, only at its seeds, its 39 fair histories and its level;
    # nothing while a row is not measured, and never a figure of pipeline 4's table
    table = SMALLEST_DETECTED
    assert table["pipeline"] == 5 and table["seeds"] == 20 and table["null_histories"] == 39 and table["measured"], table
    assert table["window"] == 10 and table["draws"] == 1000 and table["windows_test"] == 496 and table["share"] == DETECT_SHARE
    assert set(table["suites"]) == {"classical", "full"}
    assert all(set(games) == {"lotto", "euromillions", "keno", "pick3", "jokerplus"} for games in table["suites"].values()), table["suites"]
    for suite, games in table["suites"].items():
        for game, row in games.items():
            found = smallest_detected(game, 10, 1000, 5, quantum=suite == "full", windows_test=496, seeds=20, histories=39)
            if row is None:
                assert found is None, "a row not measured yet gives no figure"
                continue
            assert set(row) == set(PLANT_KINDS) and all(row[kind] is None or row[kind] in PLANT_LADDERS[kind] for kind in PLANT_KINDS), (game, row)
            assert found["measured"] == table["measured"] and found["suite"] == suite and {k: found[k]["smallest"] for k in PLANT_KINDS} == row, found
    kept_row = table["suites"]["classical"]["lotto"]
    table["suites"]["classical"]["lotto"] = {"frequency": 1.5, "serial": 0.2}
    try:
        within = verdict(rank_record(flat(0.62, 0.02), null39, shuffled20))
        found = smallest_detected("lotto", 10, 1000, 5, quantum=False, windows_test=496, seeds=20, histories=39)
        assert within["status"] == "within" and within["smallest_detected"] == found and found["serial"]["smallest"] == 0.2 and found["suite"] == "classical", within
        assert smallest_detected("lotto", 10, 1000, seeds=20, histories=39) == found, "pipeline 5 is the default"
        assert smallest_detected("lotto", 10, 1000, 5, seeds=20, histories=20) is None and smallest_detected("lotto", 10, 1000, 5, seeds=10, histories=39) is None
        assert smallest_detected("lotto", 10, 1000, 5) is None and smallest_detected("lotto", 10, 1000, 4, seeds=20, histories=39) is None
        # the same record read at another level is another bar: no figure
        assert verdict(rank_record(flat(0.62, 0.02), null39, shuffled20), one_in=20)["smallest_detected"] is None
        # a record whose real history lost a seed was read over 19 seeds, the controls too: another design than the
        # table's 20, no figure (2026-12-31, review)
        short = verdict(rank_record([None] + flat(0.62, 0.02)[1:], null39, shuffled20))
        assert short["status"] == "within" and short["seeds_scored"] == {"real": 19, "null": 19, "shuffled": 19} and short["smallest_detected"] is None, short
        assert verdict(rank_record(flat(0.62, 0.02), null39[:38] + exact39[:1], shuffled20[:19]))["smallest_detected"] == found, "the reorderings are no part of what is seen"
    finally:
        table["suites"]["classical"]["lotto"] = kept_row
    # pipeline 4's table is its own: 20 fair histories, the figures of 2026-12-30
    assert SMALLEST_DETECTED_4["pipeline"] == 4 and SMALLEST_DETECTED_4["null_histories"] == 20 and SMALLEST_DETECTED_4["measured"] == "2026-12-30"
    assert smallest_detected("lotto", 10, 1000, 4, quantum=True, seeds=20, histories=20)["serial"]["smallest"] == 0.2
    assert [t["pipeline"] for t in (SMALLEST_DETECTED, SMALLEST_DETECTED_4, SMALLEST_DETECTED_3, SMALLEST_DETECTED_2)] == [5, 4, 3, 2]

    # 1 IN 40, WHATEVER THE SHAPE (seeded): 20,000 times 40 fair-history means from one skewed distribution - a
    # lognormal of skewness +0.78, the top of what the grid run of 2026-12-30 measured - the first in the real one's
    # place. The rank lets 1 in 40 pass within its sampling error; version 7's bound over the same 39 (and over 20
    # of them, as it ran) lets clearly more pass than the 2.3% it aims at
    rng = np.random.default_rng(20261231)
    trials, sigma = 20000, 0.25
    raw = rng.lognormal(0.0, sigma, size=(trials, RANK_ONE_IN))
    means = 0.60 + 0.012 * (raw - math.exp(sigma ** 2 / 2)) / math.sqrt((math.exp(sigma ** 2) - 1) * math.exp(sigma ** 2))
    real, fair = means[:, 0], means[:, 1:]
    by_rank = sum(rank_bound(list(row), value)[2] for row, value in zip(fair, real))
    by_normal = int(np.sum(real > fair.mean(axis=1) + band_factor(39) * fair.std(axis=1, ddof=1)))
    by_normal_20 = int(np.sum(real > fair[:, :20].mean(axis=1) + band_factor(20) * fair[:, :20].std(axis=1, ddof=1)))
    expected, error = trials / RANK_ONE_IN, math.sqrt(trials * (1 / RANK_ONE_IN) * (1 - 1 / RANK_ONE_IN))
    assert abs(by_rank - expected) < 3 * error, f"the rank passed {by_rank} of {trials} fair histories, 1 in 40 is {expected:.0f} +/- {error:.0f}"
    aimed = trials * (1 - BAND_COVERAGE)
    assert by_normal > expected + 6 * error and by_normal_20 > expected + 6 * error and min(by_normal, by_normal_20) > 1.5 * aimed, (by_normal, by_normal_20, aimed)
    # ... and the verdicts say what that count says: the first 300 of those through compute_verdict, as a record of
    # pipeline 5 and as the same grids under pipeline 4 (at the 4 decimals a grid keeps)
    for row, value in zip(np.round(fair[:300], 4).tolist(), np.round(real[:300], 4).tolist()):
        rec = rank_record([value, value], [[x, x] for x in row], quiet)
        eight, seven = compute_verdict(rec), compute_verdict({**rec, "pipeline": 4})
        expect = rank_bound(row, value)
        assert (eight["null_histories_above"], eight["rank_allowed"], eight["above_null_band"], eight["null_threshold"]) == (*expect[:3], round(expect[3], 4)), (eight, expect)
        assert seven["above_null_band"] == (value > statistics.fmean(row) + band_factor(39) * statistics.stdev(row)), seven
        assert eight["null_threshold_normal"] == seven["null_threshold"] and seven["null_histories_above"] == eight["null_histories_above"], (eight, seven)

    # THE EXCHANGEABILITY THE RANK RESTS ON, with real fits: a fair history in the real leg scores exactly the mean
    # it scores as a row of the null grid - the same comparisons, the same seeds, the same 4 decimals. One fair
    # history against the fair histories of three seeds, once in each place (six comparisons on small tables)
    seeds = [1, 2, 3]
    cut = lambda seed: ("ok", window_features("pick3", planted_draws("pick3", "fair", 0, seed, 160), 10))
    history = cut(1001)
    out = run_legs({"real_vs_synthetic": [history], "synthetic_vs_synthetic": [history]}, [cut(seed) for seed in seeds], seeds, 10, True, Lanes(1))
    suite = list(classifiers(skip_quantum=True))
    as_real = [results for results, _ in out["real_vs_synthetic"][0]]
    as_row = compact_grid(suite, [1001], [[results for results, _ in out["synthetic_vs_synthetic"][0]]])
    assert as_row["errors"] == 0 and all(set(run) == set(suite) and all("auc" in entry for entry in run.values()) for run in as_real), as_row
    assert [[round(run[label]["auc"], 4) for label in suite] for run in as_real] == as_row["auc"][0], "the same comparison in either place"
    # the reorderings' place is filled with the same row twice: only the null leg is read here
    twice = {**as_row, "history_seeds": [1, 2], "auc": as_row["auc"] * 2}
    placed = json.loads(json.dumps({"game": "pick3", "window": 10, "draws": 160, "pipeline": 5, "repetitions": 3, "seeds": seeds,
                                    "histories": 1, "reorderings": 2, "quantum": False,
                                    "runs": {"real_vs_synthetic": as_real, "synthetic_vs_synthetic": as_row, "shuffled_vs_synthetic": twice}}))
    v = verdict(placed, few=1, one_in=2)
    row_mean = grid_scores(placed["runs"]["synthetic_vs_synthetic"])[0][0]
    assert v["null_histories_above"] == 1 and not v["above_null_band"] and v["null_rank_p"] == 1.0, "a tie to the last bit: the history is its own equal"
    assert v["real_max_of_suite_mean"] == v["per_history_null"][0] == v["null_threshold"] == round(row_mean, 4) and v["shuffled_histories_above"] == 2, v
    # unrounded, the real leg's mean would lie within the rounding of the grid of that - close, and not the same thing
    unrounded = statistics.fmean(_best_folded(run) for run in as_real)
    assert abs(unrounded - row_mean) < 5e-5, (unrounded, row_mean)
    small["verdict"] = compute_verdict(small, one_in=4)
    return first, small


def _self_check_power_table():
    """
    power_table by the rule of pipeline 5, without a fit (2026-12-31, review: no check ran it - with its histories
    read as a record of pipeline 4, or at another level than the one asked for, every check passed). run_legs is a
    stand-in that gives every history a made-up score on every seed: the fair histories 0.600, 0.601, ... and the
    planted ones of a strength the next score of a list. The bound is the highest fair mean, a planted history is
    seen when it is above every fair one (a tie is not), a ladder stops at the first strength seen in under
    DETECT_SHARE; under one_in - 1 fair histories a game has no row.
    """
    kept, scores, said = globals()["run_legs"], [], []

    def stand_in(legs, fair, seeds, window, skip_quantum, lanes, log=None):
        suite, out = list(classifiers(skip_quantum)), {}
        for name, histories in legs.items():
            assert name in ("synthetic_vs_synthetic", "real_vs_synthetic") and len(fair) == len(seeds), (name, len(fair))
            given = [0.600 + 0.001 * m for m in range(len(histories))] if name == "synthetic_vs_synthetic" else [scores.pop(0)] * len(histories)
            out[name] = [[({label: {"auc": score} for label in suite}, None) for _ in seeds] for score in given]
        return out

    def play(null_histories, planted, ladders, **level):
        scores[:] = planted
        said.clear()
        table = power_table(games=("pick3",), draws=60, null_histories=null_histories, histories=2, seeds=2, ladders=ladders,
                            log=said.append, jobs=1, **level)
        assert not scores, f"strengths not tried: {scores}"
        return table

    globals()["run_legs"] = stand_in
    try:
        # the run's own design: 39 fair histories, 0.600 to 0.638, read at 1 in 40. Frequency 2.0 scores 0.64 and is
        # seen, 1.5 ties with the highest fair history and is not; serial 0.5 lies under it
        row = play(39, [0.64, 0.638, 0.63], {"frequency": (2.0, 1.5, 1.25), "serial": (0.5, 0.25)})["pick3"]
        assert row["bound"] == 0.638 and row["one_in"] == RANK_ONE_IN and row["null_histories"] == 39 and row["seeds"] == 2, row
        assert abs(row["null_mean"] - 0.619) < 1e-9 and row["frequency"] == {"smallest": 2.0, "shares": {2.0: 1.0, 1.5: 0.0}, "unit": row["frequency"]["unit"]}, row
        assert row["serial"]["smallest"] is None and row["serial"]["shares"] == {0.5: 0.0}, row
        assert "must be above 0.638 (all but 0 of them: 1 in 40)" in said[0] and "(rank, 1 in 40)" in said[-1], said
        # a small design through one_in: 3 fair histories (top 0.602) decide at 1 in 4 ...
        row = play(3, [0.70, 0.6025, 0.602, 0.601], {"frequency": (2.0, 1.5, 1.25), "serial": (0.5, 0.25)}, one_in=4)["pick3"]
        assert row["bound"] == 0.602 and row["one_in"] == 4 and row["null_histories"] == 3, row
        assert row["frequency"]["smallest"] == 1.5 and row["frequency"]["shares"] == {2.0: 1.0, 1.5: 1.0, 1.25: 0.0} and row["serial"]["smallest"] is None, row
        # ... and are no rank at the run's own level: no row, and the log says why
        assert play(3, [], {"frequency": (2.0,), "serial": (0.5,)}) == {} and "fewer than 39 fair histories scored" in said[0], said
    finally:
        globals()["run_legs"] = kept


def _self_check_write_and_exit():
    """
    The record on disk whole or not at all, and the exit code of a run (2026-12-30): a write that breaks leaves the
    record that was there and no file that ends in .json; a run of which a game read "failed" ends with 1 after
    every game ran, any other with 0. main_game is a stand-in there: nothing is computed and RESULT_DIR is not
    written; a count of fair histories under 39 or of reorderings under 2 ends the run before its first game
    (2026-12-31). Then main_game itself on records made by hand (run_game is the stand-in, the folder a temporary
    one; the records are a small design, 5 fair histories read at 1 in 5): the record it writes, what it returns -
    "failed" for a record without a bound whatever its status - and its two WARNING lines, which a healthy run never
    prints, a market game on --market-repetitions included.
    """
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "lotto-w10.json")
        write_record(path, {"game": "lotto", "week": 1})
        try:
            write_record(path, {"game": "lotto", "week": 2, "not json": {1, 2}})
        except TypeError:
            pass
        else:
            raise AssertionError("a set is no JSON: the stand-in for a write that stops half-way")
        with open(path) as handle:
            assert json.load(handle) == {"game": "lotto", "week": 1}, "the record of the week before stays"
        assert [name for name in os.listdir(folder) if name.endswith(".json")] == ["lotto-w10.json"], os.listdir(folder)
        write_record(path, {"game": "lotto", "week": 3})
        with open(path) as handle:
            assert json.load(handle)["week"] == 3
        assert os.listdir(folder) == ["lotto-w10.json"], f"the next write leaves nothing beside the record: {os.listdir(folder)}"
    kept = {name: globals()[name] for name in ("main_game", "run_game", "RESULT_DIR")}
    argv, ran = sys.argv, []
    try:
        with tempfile.TemporaryDirectory() as folder:
            globals()["RESULT_DIR"] = folder
            for statuses, code in (({"lotto": "within", "pick3": "too few draws"}, 0), ({"lotto": "failed", "pick3": "above"}, 1)):
                ran.clear()
                globals()["main_game"] = lambda game, args, first_seed, lanes: ran.append(game) or statuses[game]
                sys.argv = ["RandomnessDiscrimination.py", "-g", "lotto,pick3", "-n", "2", "--histories", "39", "--reorderings", "2", "--jobs", "1"]
                said = io.StringIO()
                with contextlib.redirect_stdout(said):
                    assert main() == code, (statuses, said.getvalue())
                assert ran == ["lotto", "pick3"], "a failed game does not cost the games after it"
                assert ("ERROR: no result for lotto (failed)" in said.getvalue()) == (code == 1), said.getvalue()
            # the counts are checked before the first game: under 39 fair histories the rank cannot decide, one
            # reordering has no bound - the parser's error (exit code 2), no game run. The defaults are 39 and 20
            for counts, named in ((["--histories", "38"], "--histories 38"), (["--histories", "20"], "--histories 20"),
                                  (["--reorderings", "1"], "--reorderings 1"), (["--histories", "1000"], "--histories 1000")):
                ran.clear()
                sys.argv = ["RandomnessDiscrimination.py", "-g", "lotto,pick3", "-n", "2", "--jobs", "1"] + counts
                said = io.StringIO()
                try:
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(said):
                        main()
                except SystemExit as stopped:
                    assert stopped.code == 2 and named in said.getvalue(), (stopped.code, said.getvalue())
                else:
                    raise AssertionError(f"{' '.join(counts)} ran")
                assert ran == [], "no game runs on counts that cannot decide"
            given = []
            globals()["main_game"] = lambda game, args, first_seed, lanes: given.append((args.histories, args.reorderings)) or "within"
            sys.argv = ["RandomnessDiscrimination.py", "-g", "lotto", "--jobs", "1"]
            with contextlib.redirect_stdout(io.StringIO()):
                assert main() == 0 and given == [(39, 20)], given

            # main_game itself: a record of one model made by hand, None = a run that did not score
            def grid(rows):
                return {"grid": True, "models": ["logistic"], "history_seeds": list(range(len(rows))),
                        "auc": [[[value] for value in row] for row in rows],
                        "errors": sum(value is None for row in rows for value in row)}

            def made(game, real, null, reordered, windows=FEW_WINDOWS):
                record = {"game": game, "window": 10, "draws": 1000, "repetitions": len(real), "seeds": list(range(5, 5 + len(real))),
                          "histories": len(null), "reorderings": len(reordered), "quantum": False, "pipeline": PIPELINE_VERSION,
                          "shape": {"windows_train": 3 * windows, "windows_test": windows, "features": 48},
                          "runs": {"real_vs_synthetic": [{"logistic": {"error": "ValueError: boom"} if value is None else {"auc": value}} for value in real],
                                   "synthetic_vs_synthetic": grid(null), "shuffled_vs_synthetic": grid(reordered)},
                          "direct_tests": None}
                # a small design: 5 fair histories read at 1 in 5 (4 are the fewest that decide there, as 39 are at
                # 1 in 40). main_game reads the verdict it is given and works out none
                record["verdict"] = compute_verdict(record, one_in=5)
                return record

            def play(record, market_repetitions=0):
                asked = []
                globals()["run_game"] = lambda game, window, draws, seeds, skip_quantum, histories, lanes=None, reorderings=None: asked.append(
                    (game, window, draws, list(seeds), skip_quantum, histories, reorderings)) or record
                args = argparse.Namespace(window=10, draws=1000, repetitions=3, market_repetitions=market_repetitions, histories=5,
                                          reorderings=4, skip_quantum=True)
                said = io.StringIO()
                with contextlib.redirect_stdout(said):
                    returned = kept["main_game"](record["game"], args, 5, Lanes(1))
                assert asked == [(record["game"], 10, 1000, record["seeds"], True, 5, 4)], asked
                with open(os.path.join(folder, f"{record['game']}-w10.json")) as handle:
                    assert json.load(handle) == record, "the record run_game gave is the record on disk"
                return returned, said.getvalue()

            fair = [[0.60, 0.62, 0.61], [0.63, 0.60, 0.62], [0.61, 0.64, 0.60], [0.62, 0.61, 0.63], [0.61, 0.62, 0.62]]
            turned = fair[:4]
            healthy = made("lotto", [0.60, 0.61, 0.62], fair, turned)
            returned, said = play(healthy)
            assert healthy["verdict"]["version"] == RANK_VERDICT_VERSION and healthy["verdict"]["histories_scored"] == {"null": 5, "shuffled": 4}, healthy["verdict"]
            assert healthy["verdict"]["status"] == "within" and returned == "within" and "WARNING" not in said, said
            assert "5 fair histories and 4 reorderings: 30 comparisons on 1 process" in said and "above 0 of 5 fair histories" in said, said
            # a market game on its own count of seeds (--market-repetitions 2 beside -n 3): healthy, so nothing is warned
            market = made("crypto", [0.60, 0.61], [row[:2] for row in fair], [row[:2] for row in turned])
            returned, said = play(market, market_repetitions=2)
            assert market["verdict"]["seeds_scored"] == {"real": 2, "null": 2, "shuffled": 2} and returned == market["verdict"]["status"] != "failed"
            assert "2 repetitions (seeds 5..6)" in said and "20 comparisons" in said and "WARNING" not in said, said
            # a fair history that did not score at all: a rank among four of five - still the fewest that decide - said
            fewer = made("lotto", [0.60, 0.61, 0.62], [fair[0], [None] * 3, fair[2], fair[3], fair[4]], turned)
            returned, said = play(fewer)
            assert returned == fewer["verdict"]["status"] == "within" and said.count("WARNING") == 1, said
            assert ("WARNING: part of the controls did not score - fair histories 4 of 5 (fewest seeds in one: 3 of 3), "
                    "reorderings 4 of 4 (fewest seeds in one: 3 of 3)") in said, said
            # one more lost and the rank has no bound at that level: the run failed, and says why
            fewest = made("lotto", [0.60, 0.61, 0.62], [fair[0], [None] * 3, [None] * 3, fair[3], fair[4]], turned)
            returned, said = play(fewest)
            assert fewest["verdict"]["status"] == "failed" and fewest["verdict"]["null_threshold"] is None and returned == "failed", fewest["verdict"]
            assert "WARNING" not in said and "-> failed:" in said and "no rank: 3 fair histories scored, 1 in 5 needs 4" in said, said
            # a reordering that did not score at all: a bound from three of four, each count against its own
            thin = made("lotto", [0.60, 0.61, 0.62], fair, [turned[0], [None] * 3, turned[2], turned[3]])
            returned, said = play(thin)
            assert returned == "within" and said.count("WARNING") == 1 and "fair histories 5 of 5 (fewest seeds in one: 3 of 3), reorderings 3 of 4 (" in said, said
            # a reordering read on two of the three seeds: said too
            thinner = made("lotto", [0.60, 0.61, 0.62], fair, [turned[0], turned[1], [0.61, None, 0.60], turned[3]])
            returned, said = play(thinner)
            assert returned == "within" and said.count("WARNING") == 1 and "reorderings 4 of 4 (fewest seeds in one: 2 of 3)" in said, said
            # a seed of the real history that did not score: its mean is over the others, said
            gap = made("lotto", [0.60, 0.61, None], fair, turned)
            returned, said = play(gap)
            assert returned == gap["verdict"]["status"] != "failed" and said.count("WARNING") == 1, said
            assert "WARNING: the real history scored on 2 of 3 seeds" in said, said
            # a short game: "too few draws" and a bound is no failure; without a bound it is one, whatever the status says
            short = made("lotto", [0.60, 0.61, 0.62], fair, turned, windows=FEW_WINDOWS - 1)
            returned, said = play(short)
            assert short["verdict"]["null_threshold"] is not None and returned == "too few draws" and "WARNING" not in said, said
            broke = made("lotto", [0.60, None, None], fair, turned, windows=FEW_WINDOWS - 1)
            returned, said = play(broke)
            assert broke["verdict"]["status"] == "too few draws" and broke["verdict"]["null_threshold"] is None, broke["verdict"]
            assert returned == "failed" and said.count("WARNING") == 1 and "WARNING: this run failed as well" in said, said
            # ... and a short game whose fair histories are too few for a rank is one too (2026-12-31)
            unranked = made("lotto", [0.60, 0.61, 0.62], fair[:3], turned, windows=FEW_WINDOWS - 1)
            returned, said = play(unranked)
            assert unranked["verdict"]["status"] == "too few draws" and returned == "failed" and "WARNING: this run failed as well" in said, said
            lost = made("lotto", [0.60, None, None], fair, turned)
            returned, said = play(lost)
            assert lost["verdict"]["status"] == "failed" and returned == "failed" and "WARNING" not in said and "-> failed:" in said, said
            assert sorted(os.listdir(folder)) == ["crypto-w10.json", "lotto-w10.json"], os.listdir(folder)
    finally:
        sys.argv = argv
        globals().update(kept)


def _self_check_run_game():
    """
    run_game end to end on stand-in draws and a two-model suite (no file read, a few seconds): the record of
    pipeline 5 as the pages get it, the same twice, and a history that cannot be built or a comparison that raises
    as so many failed runs - never a lost game (2026-12-30). A small design, 4 fair histories and 3 reorderings on 3
    seeds: run_game reads it at 1 in RANK_ONE_IN as it reads every record - no rank from 4 histories - and the check
    reads the same record at 1 in 5 for the rank's numbers. Then one game at the run's own 39 fair histories.
    """
    kept = {name: globals()[name] for name in ("control_draws", "classifiers", "compare")}
    broken, calls = set(), []

    def stand_in(game, kind, seed, recent=None, split=None):
        if (kind, seed) in broken:
            raise ValueError(f"no {kind} {seed}")
        draws = planted_draws(game, "fair", 0, 900, recent)
        if kind == "synthetic":
            draws = planted_draws(game, "fair", 0, seed, recent)
        elif kind == "shuffled":
            draws = [draws[i] for i in np.random.default_rng(seed).permutation(len(draws))]
        return None, draws

    def two_models(skip_quantum=False, seed=0, quantum_scale=QUANTUM_SCALE):
        return {label: build for label, build in kept["classifiers"](True, seed).items() if label in ("logistic", "rbf_svm")}

    def counted(*args, **kwargs):
        # what was compared: class 1's windows, class 0's, the classifier seed
        half = len(args[0]) // 2
        calls.append((args[0][:half].tobytes(), args[0][half:].tobytes(), args[4]))
        if len(calls) in broken:
            raise RuntimeError("boom")
        return kept["compare"](*args, **kwargs)

    def play(seeds=(5, 6, 7), histories=4, reorderings=3):
        calls.clear()
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            record = run_game("pick3", 10, 150, list(seeds), True, histories, reorderings=reorderings)
        json.dumps(record, allow_nan=False)
        return record, said.getvalue()

    globals().update(control_draws=stand_in, classifiers=two_models, compare=counted)
    try:
        record, said = play()
        assert record["pipeline"] == 5 and record["repetitions"] == 3 and record["seeds"] == [5, 6, 7] and record["quantum"] is False
        assert record["histories"] == 4 and record["reorderings"] == 3, "each grid's own count is in the record"
        assert list(record["runs"]) == list(COMPARISONS) and record["direct_tests"] is None and "shape_mismatch" not in record, list(record)
        # 150 draws are 141 windows a class: 106 before the cut and 35 held out, both classes together 212 and 70
        assert record["shape"] == {"windows_train": 212, "windows_test": 70, "features": 39, "windows_purged": 18, "windows_fitted": 194, "independent_windows_test": 7.0}, record["shape"]
        real, null, reordered = (record["runs"][name] for name in COMPARISONS)
        assert len(real) == 3 and all(set(run) == {"logistic", "rbf_svm"} and set(run["logistic"]) == {"auc", "balanced_accuracy", "seconds"} for run in real)
        assert null["history_seeds"] == [1005, 1006, 1007, 1008] and reordered["history_seeds"] == [5, 6, 7] and null["models"] == ["logistic", "rbf_svm"]
        assert null["errors"] == reordered["errors"] == 0 and (len(null["auc"]), len(reordered["auc"])) == (4, 3) and all(len(row) == 3 for leg in (null, reordered) for row in leg["auc"])
        # THE GRID: the real history, the fair histories of seeds first + 1000 + m and the reorderings of seeds
        # first + m, each compared once with the fair history of EVERY seed, that seed being the classifiers'
        windows = lambda kind, seed: window_features("pick3", stand_in("pick3", kind, seed, 150)[1], 10).tobytes()
        positives = [("real", 0)] + [("synthetic", 1005 + m) for m in range(4)] + [("shuffled", 5 + m) for m in range(3)]
        assert calls == [(windows(kind, seed), windows("synthetic", fair), fair) for kind, seed in positives for fair in (5, 6, 7)], "not the grid"
        assert len({positive for positive, _, _ in calls}) == 8 and len({negative for _, negative, _ in calls}) == 3
        # seeds x (histories + reorderings + 1) comparisons
        assert "24 comparisons in" in said and "on 1 process" in said, said
        assert said.count("AUC") == 6 and "synthetic_vs_synthetic (4 histories x 3 seeds)" in said and "shuffled_vs_synthetic (3 reorderings x 3 seeds)" in said, said
        # run_game's own verdict is at 1 in RANK_ONE_IN, whatever the design: 4 fair histories are no rank there
        v = record["verdict"]
        assert v["version"] == 8 and v["rank_one_in"] == RANK_ONE_IN and v["status"] == "too few draws" and v["windows_test"] == 70, v
        assert v["histories_scored"] == {"null": 4, "shuffled": 3} and v["null_threshold"] is None and v["null_histories_above"] is None, v
        # the same record at 1 in 5, where 4 fair histories decide: the rank's numbers from run_game's own grids
        v = compute_verdict(record, one_in=5)
        assert v["version"] == 8 and v["rank_one_in"] == 5 and v["status"] == "too few draws" and v["rank_allowed"] == 0, v
        assert v["seeds_scored"] == {"real": 3, "null": 3, "shuffled": 3} and v["histories_scored"] == {"null": 4, "shuffled": 3} and v["null_threshold"] is not None, v
        assert v["per_seed_real"] == [round(max(folded_auc(round(entry["auc"], 4)) for entry in run.values()), 4) for run in real]
        by_hand = statistics.fmean(max(folded_auc(a) for a in cell) for cell in null["auc"][2])
        assert v["per_history_null"][2] == round(by_hand, 4), "a history is the mean of its runs' best over the seeds"
        fair_means = [statistics.fmean(max(folded_auc(a) for a in cell) for cell in row) for row in null["auc"]]
        real_mean = statistics.fmean(max(folded_auc(round(entry["auc"], 4)) for entry in run.values()) for run in real)
        assert v["null_threshold"] == round(max(fair_means), 4) and v["null_histories_above"] == sum(mean >= real_mean for mean in fair_means), v
        assert v["above_null_band"] == (v["null_histories_above"] == 0) and v["null_rank_p"] == round((1 + v["null_histories_above"]) / 5, 4) and v["shuffled_k"] == 5.227, v
        again, _ = play()
        strip = lambda rec: json.dumps({**rec, "generated_at": None, "runs": {**rec["runs"], "real_vs_synthetic": [
            {label: {k: x for k, x in entry.items() if k != "seconds"} for label, entry in run.items()} for run in rec["runs"]["real_vs_synthetic"]]}})
        assert strip(again) == strip(record), "the same seeds give the same record"
        # the fair history of seed 6, the second fair history and the third reordering cannot be built; the first
        # real comparison raises: the game goes on, and the record says what is missing
        broken.update({("synthetic", 6), ("synthetic", 1006), ("shuffled", 7), 1})
        hurt, said = play()
        assert said.count("could not be built") == 3 and "the synthetic history of seed 1006 could not be built: ValueError: no synthetic 1006" in said, said
        assert "failed: RuntimeError: boom" not in said and "24 comparisons in" in said, "a classifier that scored on another seed has its line"
        real, null, reordered = (hurt["runs"][name] for name in COMPARISONS)
        assert real[0]["logistic"] == {"error": "RuntimeError: boom"} and "no history to compare: ValueError: no synthetic 6" in real[1]["logistic"]["error"] and "auc" in real[2]["logistic"], real
        assert null["auc"][1] == [[None, None]] * 3 and [cell == [None, None] for cell in null["auc"][0]] == [False, True, False], null["auc"][:2]
        assert null["errors"] == 2 * (3 + 3) and reordered["errors"] == 2 * (3 + 2) and reordered["auc"][2] == [[None, None]] * 3, (null["errors"], reordered["errors"])
        assert all(seed != 6 for _, _, seed in calls) and len(calls) == 1 + 1 + 3 * 2 + 2 * 2, len(calls)
        v = hurt["verdict"]
        # the real history scored on seed 7 only, so the controls are read on that seed and no other (2026-12-31)
        assert v["status"] == "too few draws" and v["seeds_scored"] == {"real": 1, "null": 1, "shuffled": 1} and v["histories_scored"] == {"null": 3, "shuffled": 2}, v
        assert compute_verdict(hurt, few_windows=50)["status"] == "failed" and compute_verdict(hurt, few_windows=50, one_in=4)["status"] == "failed", "one real seed scored: no result, whatever the controls say"
        # a history is read on the seeds the real one scored on: the first fair history on seed 7, not on 5 and 7
        by_hand = statistics.fmean(max(folded_auc(a) for a in null["auc"][0][column]) for column in (2,))
        assert compute_verdict({**hurt, "pipeline": 4}, few_windows=50)["seeds_scored"] == {"real": 1, "null": 2, "shuffled": 2}, "version 7 reads every seed"
        assert len(v["per_history_null"]) == 3 and v["per_history_null"][0] == round(by_hand, 4) != record["verdict"]["per_history_null"][0], v["per_history_null"]
        # ONE GAME AT THE RUN'S OWN COUNT of fair histories (39, on two seeds and two reorderings): the rank is read
        # by run_game itself, at 1 in 40 - the real history's place among the 39, the bound their highest mean
        broken.clear()
        whole, said = play(seeds=(5, 6), histories=NULL_HISTORIES, reorderings=2)
        v, null = whole["verdict"], whole["runs"]["synthetic_vs_synthetic"]
        assert whole["histories"] == 39 and whole["reorderings"] == 2 and null["history_seeds"] == list(range(1005, 1044)) and "84 comparisons in" in said, said
        assert v["version"] == 8 and v["rank_one_in"] == 40 and v["histories_scored"] == {"null": 39, "shuffled": 2} and v["rank_allowed"] == 0, v
        fair_means = [statistics.fmean(max(folded_auc(a) for a in cell) for cell in row) for row in null["auc"]]
        real_mean = statistics.fmean(max(folded_auc(round(entry["auc"], 4)) for entry in run.values()) for run in whole["runs"]["real_vs_synthetic"])
        above = sum(mean >= real_mean for mean in fair_means)
        assert v["null_threshold"] == round(max(fair_means), 4) == max(v["per_history_null"]) and v["null_histories_above"] == above, v
        assert v["above_null_band"] == (above == 0) and v["null_rank_p"] == round((1 + above) / 40, 4) and v["band_k"] is None and v["null_threshold_se"] is None, v
        assert v["status"] == "too few draws" and f"above {39 - above} of 39 fair histories" in verdict_line(whole), verdict_line(whole)
    finally:
        globals().update(kept)


def _probe_task(task):
    """_self_check_lanes' task: what a process of the pool was started with; "boom" raises, "die" ends the process."""
    if task == "boom":
        raise ValueError("boom")
    if isinstance(task, tuple):
        # (word, ballast): a task as large as a comparison's; "wait" keeps its child busy while the next ones queue up
        task = task[0]
        if task == "wait":
            time.sleep(0.3)
    if task == "die":
        os._exit(3)
    import joblib
    return {"task": task, "pid": os.getpid(), "child": multiprocessing.parent_process() is not None,
            "limits": [os.environ.get(name) for name in THREAD_LIMITS], "cores": joblib.cpu_count()}


def _self_check_lanes():
    """
    The pool (2026-12-30): the results come back in the tasks' order, a child runs on one thread, a task that raises
    is that task's failure, a child that dies costs its own task and no other, and a comparison gives the same
    numbers in a child as in this process - a record does not depend on --jobs.
    """
    assert default_jobs() >= 1 and Lanes(0).jobs == 1 and Lanes(3).jobs == 3
    # the environment is changed for the children only, and put back
    os.environ["OMP_NUM_THREADS"], kept = "7", os.environ.get("OMP_NUM_THREADS")
    try:
        before = {name: os.environ.get(name) for name in THREAD_LIMITS}
        with one_thread_children():
            assert [os.environ[name] for name in THREAD_LIMITS] == ["1"] * 4
        assert {name: os.environ.get(name) for name in THREAD_LIMITS} == before and before["OMP_NUM_THREADS"] == "7"
        tasks = list(range(7)) + ["boom"] + list(range(7, 10))
        calls = []
        here = Lanes(1).run(_probe_task, tasks, calls.append)
        assert calls == list(range(1, 12)) and [state for state, _ in here] == ["ok"] * 7 + ["error"] + ["ok"] * 3, here
        assert here[7] == ("error", "ValueError: boom") and all(not value["child"] and value["pid"] == os.getpid() for state, value in here if state == "ok")
        # two games on small tables, the classical suite: this process first, then the pool
        rng = np.random.default_rng(30)
        tables = [window_features("pick3", planted_draws("pick3", "fair", 0, seed, 160), 10) for seed in (1, 2, 3)]
        compares = [(tables[0], tables[1], 10, 5, True), (tables[2], tables[1], 10, 6, True), (tables[0] + rng.random(tables[0].shape) / 50, tables[2], 10, 5, True)]
        plain = lambda found: [(state, {label: entry.get("auc") for label, entry in value[0].items()}, value[1]) for state, value in found]
        alone = plain(Lanes(1).run(_compare_task, compares))
        calls = []
        with Lanes(2) as lanes:
            there = lanes.run(_probe_task, tasks, calls.append)
            pool = lanes._pool
            together = plain(lanes.run(_compare_task, compares))
            assert lanes._pool is pool, "one pool for the run's games"
            # a child that dies breaks the pool: it is rebuilt for the tasks still out, and the one that kills is given up
            # (one rebuild here, to keep this check short; POOL_RESTARTS in a run)
            restarts = globals()["POOL_RESTARTS"]
            globals()["POOL_RESTARTS"] = 1
            said = io.StringIO()
            try:
                with contextlib.redirect_stdout(said):
                    deadly = lanes.run(_probe_task, [20, "die", 21, 22])
            finally:
                globals()["POOL_RESTARTS"] = restarts
            assert lanes._pool is None, "a broken pool is not kept"
            # and the log says so, both times: a pool that was rebuilt leaves no other trace (2026-12-30)
            assert said.getvalue().count("run again in a new pool") == 1 and said.getvalue().count("are given up") == 1, said.getvalue()
        # A pool that breaks while tasks as large as a comparison's wait to be handed in (0.8 MB each, a pipe holds
        # 64 kB) must not keep this process from ending: the broken pool's own thread ends (Lanes.close, broken;
        # 2026-12-30 - on Python 3.10 it waited for ever, and the run with it once its games were done).
        ballast = np.zeros(100_000)
        with Lanes(2) as lanes:
            lanes.run(_probe_task, [30, 31])
            queue = lanes._pool._call_queue
            manager = getattr(lanes._pool, "_executor_manager_thread", None) or getattr(lanes._pool, "_queue_management_thread", None)
            globals()["POOL_RESTARTS"] = 0
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    heavy = lanes.run(_probe_task, [("wait", ballast)] * 4 + [("die", ballast)] + [("wait", ballast)] * 6)
            finally:
                globals()["POOL_RESTARTS"] = restarts
        manager.join(30)
        stuck = manager.is_alive()
        if stuck:
            queue._reader.close()      # so that this check itself can end and say what it found
        assert not stuck, "a broken pool's thread is still writing a task no child reads: the run would never end"
        assert len(heavy) == 11 and heavy[4][0] == "error" and "pool broke 1 times" in heavy[4][1], heavy[4]
        assert sorted(calls) == list(range(1, 12)) and [state for state, _ in there] == ["ok"] * 7 + ["error"] + ["ok"] * 3, there
        assert [value["task"] for state, value in there if state == "ok"] == list(range(10)), "the tasks' order, whatever order they ended in"
        assert there[7] == ("error", "ValueError: boom"), there[7]
        children = {value["pid"] for state, value in there if state == "ok"}
        assert os.getpid() not in children and 1 <= len(children) <= 2 and all(value["child"] for state, value in there if state == "ok"), children
        assert all(value["limits"] == ["1"] * 4 and value["cores"] == 1 for state, value in there if state == "ok"), there[0]
        assert {name: os.environ.get(name) for name in THREAD_LIMITS} == before, "this process keeps its own threads"
        assert all(state == "ok" and all(v is not None for v in aucs.values()) and shape["windows_test"] > 0 for state, aucs, shape in alone), alone
        assert together == alone, "a comparison's AUCs do not depend on the process or its threads"
        assert [state for state, _ in deadly] == ["ok", "error", "ok", "ok"] and "pool broke 2 times" in deadly[1][1], deadly
        assert [value["task"] for state, value in deadly if state == "ok"] == [20, 21, 22]
    finally:
        if kept is None:
            os.environ.pop("OMP_NUM_THREADS", None)
        else:
            os.environ["OMP_NUM_THREADS"] = kept
    return "the comparisons give the same AUCs in a pool child (one thread) as in this process, in the tasks' order"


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


def _self_check_planted(seeds=(1, 2, 3), null_histories=3, reorderings=3):
    """
    The planted positive control, end to end on the lotto shape by the rule of pipeline 5 (1000 draws, window 10, the
    classical suite, three seeds, three fair histories and three reorderings - 36 comparisons, about a minute). A
    small design: three fair histories decide at 1 in 4 (one_in = null_histories + 1), where a run's 39 decide at 1 in
    40 - the same rule, a planted history must be above every one of them. A serial dependence Q2 must see AND tell
    from a marginal; a frequency bias it must see and must NOT call temporal; a fair history it must not see anything
    in. Pipeline 1 read this serial plant 0.69 - inside the shuffled control's bound, so never "above".
    """
    seeds = list(seeds)
    cache = {}
    one_in = null_histories + 1
    serial = planted_record("lotto", "serial", 0.35, seeds, null_runs=cache, null_histories=null_histories, reorderings=reorderings, one_in=one_in)
    v = serial["verdict"]
    json.dumps(serial, allow_nan=False)
    assert v["version"] == RANK_VERDICT_VERSION and v["status"] == "above" and v["above_null_band"] and v["survives_marginals_control"], verdict_line(serial)
    assert v["rank_one_in"] == one_in and v["rank_allowed"] == 0 and v["null_rank_p"] == round(1 / one_in, 4) and v["null_threshold"] == max(v["per_history_null"]), v
    # at the run's own level the same record is no rank: three fair histories where 1 in 40 needs 39
    assert compute_verdict(serial)["status"] == "failed" and compute_verdict(serial)["null_threshold"] is None
    assert v["real_max_of_suite_mean"] > 0.8 and v["shuffled_max_of_suite_mean"] < v["null_threshold"], verdict_line(serial)
    assert serial["shape"]["windows_purged"] == 18 and serial["shape"]["features"] == 48 and v["pipeline"] == PIPELINE_VERSION
    # the record is run_game's: the real side seed by seed, the two controls as grids of histories x seeds
    count = len(seeds)
    assert serial["histories"] == null_histories and serial["reorderings"] == reorderings and serial["repetitions"] == count and len(serial["runs"]["real_vs_synthetic"]) == count
    null, reordered = serial["runs"]["synthetic_vs_synthetic"], serial["runs"]["shuffled_vs_synthetic"]
    assert null["history_seeds"] == [seeds[0] + 1000 + m for m in range(null_histories)] and reordered["history_seeds"] == [seeds[0] + m for m in range(reorderings)]
    assert null["models"] == list(classifiers(skip_quantum=True)) == list(serial["runs"]["real_vs_synthetic"][0]) and null["errors"] == reordered["errors"] == 0
    assert all(len(leg["auc"]) == rows and all(len(row) == count and all(len(cell) == 5 for cell in row) for row in leg["auc"])
               for leg, rows in ((null, null_histories), (reordered, reorderings)))
    assert v["histories_scored"] == {"null": null_histories, "shuffled": reorderings} and v["seeds_scored"] == {"real": count, "null": count, "shuffled": count}, v
    assert v["null_histories_above"] == 0 and v["shuffled_histories_above"] == 0 and v["band_k"] is None and v["shuffled_k"] == round(band_factor(reorderings), 3), v
    # the null grid holds what its seeds say (2026-12-30: reorderings of the planted history in it passed every line
    # above): its first run is the fair history of seed first + 1000 against the first seed's fair history, that seed
    # the classifiers'
    again, _ = compare(*dataset_of("lotto", 10, planted_draws("lotto", "fair", 0, seeds[0] + 1000, 1000),
                                   planted_draws("lotto", "fair", 0, seeds[0], 1000)), 10, seeds[0], True)
    assert null["auc"][0][0] == [round(again[label]["auc"], 4) for label in null["models"]], "not the fair history its seed names"
    frequency = planted_record("lotto", "frequency", 2.0, seeds, null_runs=cache, null_histories=null_histories, reorderings=reorderings, one_in=one_in)
    f = frequency["verdict"]
    # never "above", whichever of the two the shuffled bound gives: on three reorderings (k 5.23) it can lie past 1
    assert f["status"] in ("above band, not shuffled", "cannot be decided") and f["above_null_band"], verdict_line(frequency)
    assert (f["status"] == "cannot be decided") == (f["shuffled_threshold"] >= 1) and not f["survives_marginals_control"], verdict_line(frequency)
    assert f["shuffled_max_of_suite_mean"] > f["null_threshold"], "a frequency bias survives the reordering"
    assert frequency["runs"]["synthetic_vs_synthetic"] is null and f["null_threshold"] == v["null_threshold"], "one null grid for both plants"
    # the negative control: a further fair history, read over the same seeds as the null histories were, is not above
    # all of them. By the rule itself 1 fair history in 4 is at this small design (and 1 in 40 at a run's 39): this
    # one, of seed 2001, is not, and that rate is what _self_check_rank_verdict's simulation checks
    table = lambda history: ("ok", window_features("lotto", history, 10))
    out = run_legs({"real_vs_synthetic": [table(planted_draws("lotto", "fair", 0, 2001, 1000))]},
                   [table(planted_draws("lotto", "fair", 0, seed, 1000)) for seed in seeds], seeds, 10, True, Lanes(1))
    fair = [_best_folded(results) for results, _ in out["real_vs_synthetic"][0]]
    assert statistics.fmean(fair) < v["null_threshold"], (fair, v["null_threshold"])
    # the plants of this check are at or above what the table says Q2 sees on this shape (once its row is measured)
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


def suite_lines(name, runs, log=print):
    """A comparison's lines in the log: per classifier its mean AUC and spread over the runs (the Jobs page shows the log)."""
    log(f"  {name}:")
    for label in (runs[0] if runs else {}):
        aucs = [run[label]["auc"] for run in runs if "auc" in run.get(label, {})]
        if not aucs:
            log(f"    {label:<20} failed: {runs[0][label].get('error')}")
            continue
        spread = f" +/- {statistics.stdev(aucs):.3f}" if len(aucs) > 1 else ""
        log(f"    {label:<20} AUC {statistics.fmean(aucs):.3f}{spread}")


def run_game(game, window, draws, seeds, skip_quantum, histories=NULL_HISTORIES, jobs=1, lanes=None, reorderings=REORDERINGS):
    """
    One game's record (pipeline 5): the real history against the fair history of every seed, then the two grids -
    `histories` fair histories (seeds first + 1000 + m) and `reorderings` reorderings of the real history (seeds
    first + m), each against every seed's fair history - and the verdict, always at 1 in RANK_ONE_IN. seeds x
    (histories + reorderings + 1) comparisons, on `jobs` processes (Lanes; 1 = in this process) or on the `lanes` of
    the caller, who then keeps one pool for its games. Every history is read and cut into windows once (histories +
    reorderings + seeds + 1 of them), not once per comparison.
    Writes nothing - main() does - so a check can run a game into a folder of its own. shape is the first scored
    real run's; every run of a game is cut from the same history, --draws and --window, so a run whose shape differs
    is a bug: it is recorded (shape_mismatch) and the run goes on, rather than an assert costing the rest of the
    Sunday's games over metadata (27 Oct 2026). A history that cannot be built or a comparison that raises is so many
    failed runs in the record, never a lost game (2026-12-30).
    """
    if lanes is None:
        with Lanes(jobs) as own:
            return run_game(game, window, draws, seeds, skip_quantum, histories, lanes=own, reorderings=reorderings)
    started = time.time()
    seeds = [int(seed) for seed in seeds]
    first, histories, reorderings = seeds[0], int(histories), int(reorderings)
    # "histories": the fair histories of the null grid; "reorderings": those of the shuffled grid, its own count since
    # pipeline 5 (a record of pipeline 4 has "histories" alone, for both)
    record = {"game": game, "window": window, "draws": draws,
              "repetitions": len(seeds), "seeds": seeds, "histories": histories, "reorderings": reorderings,
              "quantum": not skip_quantum,
              "pipeline": PIPELINE_VERSION, "generated_at": datetime.now().isoformat(timespec="seconds"), "runs": {}}
    null_seeds = [first + 1000 + m for m in range(histories)]
    shuffled_seeds = [first + m for m in range(reorderings)]
    # the histories, each cut into windows once: the real one in this process (which says what an earlier version of
    # the game lost, once), the generated ones on the lanes
    real = _guarded(_history_task, (game, "real", 0, window, draws))
    wanted = [("synthetic", seed) for seed in seeds + null_seeds] + [("shuffled", seed) for seed in shuffled_seeds]
    built = lanes.run(_history_task, [(game, kind, seed, window, draws) for kind, seed in wanted])
    for (kind, seed), (state, value) in zip([("real", 0)] + wanted, [real] + built):
        if state != "ok":
            print(f"  the {kind} history of seed {seed} could not be built: {value}")
    fair, null, shuffled = built[:len(seeds)], built[len(seeds):len(seeds) + histories], built[len(seeds) + histories:]
    legs = {"real_vs_synthetic": [real], "synthetic_vs_synthetic": null, "shuffled_vs_synthetic": shuffled}
    assert list(legs) == list(COMPARISONS)
    # the progress lines are flushed: the Jobs page reads the log while the game runs
    out = run_legs(legs, fair, seeds, window, skip_quantum, lanes, log=lambda line: print(line, flush=True))

    history_seeds = {"real_vs_synthetic": [None], "synthetic_vs_synthetic": null_seeds, "shuffled_vs_synthetic": shuffled_seeds}
    for name in legs:
        for history_seed, row in zip(history_seeds[name], out[name]):
            for seed, (_, shape) in zip(seeds, row):
                if shape is None:
                    continue
                if "shape" not in record:
                    record["shape"] = shape
                elif shape != record["shape"]:
                    record.setdefault("shape_mismatch", []).append(
                        {"comparison": name, "seed": seed, **({} if history_seed is None else {"history": history_seed}), **shape})
    models = list(classifiers(skip_quantum))
    record["runs"]["real_vs_synthetic"] = [results for results, _ in out["real_vs_synthetic"][0]]
    suite_lines("real_vs_synthetic", record["runs"]["real_vs_synthetic"])
    for name, count, what in (("synthetic_vs_synthetic", histories, "histories"), ("shuffled_vs_synthetic", reorderings, "reorderings")):
        rows = [[results for results, _ in row] for row in out[name]]
        record["runs"][name] = compact_grid(models, history_seeds[name], rows)
        # the lines from the runs themselves, so a failed classifier says why
        suite_lines(f"{name} ({count} {what} x {len(seeds)} seeds)", [results for row in rows for results in row])
    record["verdict"] = compute_verdict(record)
    # the direct tests beside Q2's verdict: the market games' clustering of the size of moves (None = not available)
    try:
        record["direct_tests"] = direct_tests(game, draws)
    except Exception as exc:
        # an hour of Q2 is not lost over it: the record says there is none
        record["direct_tests"] = None
        print(f"  the direct test failed: {type(exc).__name__}: {exc}")
    comparisons = len(seeds) * (histories + reorderings + 1)
    print(f"  {comparisons} comparisons in {time.time() - started:.0f} s on {lanes.jobs} process{'' if lanes.jobs == 1 else 'es'}")
    return record


def repetitions_error(games, repetitions, market_repetitions, histories=NULL_HISTORIES, reorderings=REORDERINGS):
    """
    Each game's own count of seeds (repetitions_for: --market-repetitions included) must be 2 to 999, --histories
    RANK_ONE_IN - 1 = 39 to 999 and --reorderings 2 to 999. One run has no spread and one reordering no bound; under
    39 fair histories the rank cannot decide at 1 in 40 and every game would read "failed" (2026-12-31). The seeds of
    a run are first .. first + n - 1 and its null histories first + 1000 .. first + 1000 + M - 1, inside the week's
    10,000-seed block (control_seed): from 1000 seeds on a seed's fair history would be a null history too, and 999
    histories keep the null side under first + 2000 (the reorderings take first .. first + R - 1, another generator).
    The message for the first count outside that, or None. main() checks it before the first game runs, not an hour in.
    """
    if not RANK_ONE_IN - 1 <= int(histories) <= 999:
        return (f"--histories {histories}: the rank among the fair histories needs {RANK_ONE_IN - 1} to 999 of them "
                f"(under {RANK_ONE_IN - 1} it cannot decide at 1 in {RANK_ONE_IN})")
    if not 2 <= int(reorderings) <= 999:
        return f"--reorderings {reorderings}: the shuffled bound needs 2 to 999 reorderings"
    for game in games:
        count = repetitions_for(game, repetitions, market_repetitions)
        if not 2 <= count <= 999:
            return f"{game} would run {count} repetitions: -n and --market-repetitions must give every game 2 to 999"
    return None


# What each status means, for the log under its numbers
MEANING = {
    "too few draws": "the history gives fewer held-out windows than the power rule asks for, so this record cannot "
                     "show evidence either way - fixed by the history's length before the run, not by these AUCs.",
    "failed": f"fewer than 2 seeds of the real history, {RANK_ONE_IN - 1} fair histories or 2 reorderings scored (see "
              f"the errors above), so there is no rank and no bound to read: not a negative result, no result.",
    "within": f"no evidence: the real history, read over the seeds, is not above enough of the fair histories read "
              f"over the same seeds - above all {RANK_ONE_IN - 1} at the default count, which 1 fair history in "
              f"{RANK_ONE_IN} is; one that ties counts against it. That rules out only what this experiment can see "
              f"(smallest_detected).",
    "above band, not shuffled": "the real draws differ from fair ones, but not clearly more than the same draws "
                                "reordered: frequencies or a rule may explain it, and whether the order adds to it "
                                "this test cannot tell - the reorderings' bound carries a margin, so an order pattern "
                                "that only just clears the band reads so too.",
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
                        help="Seeds, each with its own fair history that every comparison is made against, 2 to 999 "
                             "(default 20, the Sunday plan's since 1 Nov 2026)")
    parser.add_argument("--seed", default="1",
                        help='First seed; repetitions count up from it. "weekly" = a fresh block of seeds every ISO week '
                             '(the Sunday plan, since 13 Oct 2026); a number reproduces a run')
    parser.add_argument("--market-repetitions", type=int, default=0,
                        help="Repetitions for the market games (crypto, shares and their week games); 0 = -n")
    parser.add_argument("--histories", type=int, default=NULL_HISTORIES,
                        help=f"Fair histories the real one is ranked among, each compared with every seed's fair "
                             f"history: {RANK_ONE_IN - 1} to 999 (default {NULL_HISTORIES}: the real history must be above "
                             f"all of them, 1 in {RANK_ONE_IN}; from {2 * RANK_ONE_IN - 1} on one may be at or above it)")
    parser.add_argument("--reorderings", type=int, default=REORDERINGS,
                        help=f"Reorderings of the real history the shuffled bound is made from, each compared with "
                             f"every seed's fair history: 2 to 999 (default {REORDERINGS})")
    parser.add_argument("--jobs", type=int, default=None,
                        help="Processes the comparisons run on, one thread each (default: this machine's cores minus 2; "
                             "1 = in this process, no pool). The record does not depend on it")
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
    wrong = repetitions_error(games, args.repetitions, args.market_repetitions, args.histories, args.reorderings)
    if wrong:
        parser.error(wrong)
    jobs = default_jobs() if args.jobs is None else args.jobs
    if jobs < 1:
        parser.error("--jobs must be 1 or more")

    os.makedirs(RESULT_DIR, exist_ok=True)
    first_seed = control_seed(args.seed)
    failed = []
    with Lanes(jobs) as lanes:
        for game in games:
            if main_game(game, args, first_seed, lanes) == "failed":
                failed.append(game)
    print(f"\nRecords written to {os.path.relpath(RESULT_DIR)}/")
    if failed:
        # every game ran and every record is written; the scheduler hears that a record holds no result (2026-12-30:
        # a run whose game read "failed" ended with 0 and looked clean on the Jobs page)
        print(f"ERROR: no result for {', '.join(failed)} (failed): this run ends with exit code 1")
        return 1
    return 0


def main_game(game, args, first_seed, lanes):
    """
    One game of a run: its record written and its lines in the log. Returns the verdict's status, and "failed" for a
    record without a bound whatever its status says: a short game reads "too few draws" before anything else, also
    when its run broke.
    """
    repetitions = repetitions_for(game, args.repetitions, args.market_repetitions)
    seeds = list(range(first_seed, first_seed + repetitions))
    print(f"\n{game}: window {args.window} draws, newest {args.draws or 'all'} draws, "
          f"{repetitions} repetitions (seeds {seeds[0]}..{seeds[-1]}), {args.histories} fair histories and "
          f"{args.reorderings} reorderings: {repetitions * (args.histories + args.reorderings + 1)} comparisons on {lanes.jobs} "
          f"process{'' if lanes.jobs == 1 else 'es'}", flush=True)
    record = run_game(game, args.window, args.draws, seeds, args.skip_quantum, args.histories, lanes=lanes,
                      reorderings=args.reorderings)
    write_record(os.path.join(RESULT_DIR, f"{game}-w{args.window}.json"), record)

    verdict = record["verdict"]
    print(f"  best-of-suite per run, a history read on its mean over the seeds: {verdict_line(record)}")
    if record.get("shape_mismatch"):
        print(f"  WARNING: {len(record['shape_mismatch'])} runs were cut to another shape than the first "
              f"({record['shape']}): shape_mismatch in the record")
    print(f"  -> {verdict['status']}: {MEANING[verdict['status']]}")
    no_bound = verdict.get("null_threshold") is None
    if no_bound and verdict["status"] != "failed":
        print(f"  WARNING: this run failed as well - {MEANING['failed']}")
    scored, counted = verdict.get("seeds_scored") or {}, verdict.get("histories_scored") or {}
    if not no_bound and scored.get("real", 0) < repetitions:
        print(f"  WARNING: the real history scored on {scored.get('real')} of {repetitions} seeds; its mean is over those, and so are the controls' (the same seeds)")
    # the controls are read over the seeds the real history scored on (version 8): that is their full count
    read_on = scored.get("real", 0)
    if not no_bound and (min(scored.get("null", 0), scored.get("shuffled", 0)) < read_on
                         or counted.get("null", 0) < args.histories or counted.get("shuffled", 0) < args.reorderings):
        # a rank among fewer fair histories, a bound from fewer reorderings, or histories read on fewer seeds than the
        # real one are not quite like with like: said, not hidden
        print(f"  WARNING: part of the controls did not score - fair histories {counted.get('null')} of {args.histories} "
              f"(fewest seeds in one: {scored.get('null')} of {read_on}), reorderings {counted.get('shuffled')} of "
              f"{args.reorderings} (fewest seeds in one: {scored.get('shuffled')} of {read_on}); the rank and the "
              f"bound are made from what scored")
    if verdict["status"] == "within" and verdict.get("smallest_detected"):
        print(f"     {smallest_detected_line(verdict['smallest_detected'])}")
    for test in (record["direct_tests"] or {}).get("tests", []):
        print(f"  direct test, {test['name']}: {'clusters' if test['clusters'] else 'no clustering shown'}, size "
              f"{test['size']:+.3f} (p {test['p']:.4f}, seen from {test['smallest_detected']:.3f} on, blocks of "
              f"{test['block']}, {test['draws']} draws) - says nothing about up or down")
    sys.stdout.flush()
    return "failed" if no_bound else verdict["status"]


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
