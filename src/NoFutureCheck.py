"""
The no-future test (2 Jan 2027): the ticket a row gives for day t reads the draws before t and nothing else.

WHY. Every tuner window, every gate decision and every forward score rests on one sentence: "skipRows k hides the
newest k draws, so the row sees only earlier draws". The loaders were cleared by reading (code audit round 3,
28 Dec 2026), and the sweep of 2 Jan 2027 then found a place where skipRows on a long file and a physically shorter
file do not give the same thing (finding FUT-14, the window in years). Nothing asserted the sentence row by row
(finding GAP-3), so an edit to one row could read a later draw without a test failing - and a row that reads a later
draw gains on every history, planted or fair, which is exactly what a self-learning benchmark would book as
learning. Decision 2 Jan 2027: one check that asserts it for every row that can be built from a draw history alone,
before the benchmark replays anything.

WHAT. On a made-up history per game - pick3 (positional) and lotto (a set game with a bonus column), written to a
temporary folder with the game's real file naming, header, byte-order mark and line ends - and for every day t of
DAYS_BACK, each row is run four times, a fresh instance each time (so no fit cache of one case can serve another,
whatever that cache is keyed on: finding FUT-03 is about the boosting rows' key, and this check does not lean on it):

  the real code   Backtester._backtest_single_day(t) on the full folder, with scores and baselines
  full            this module's copy of that day (day) on the full folder: skipRows = draws - t, the Backtester's
                  seed (t * 1_000_003 + crc32(row name)), the Backtester's order of calls
  cut             the same on a folder cut before t with BacktestPin.cut_copy, skipRows 0, the same seed
  rewritten       the same as "full" on a folder in which every draw from t on has other numbers on the same dates

and then
  (pin)  full equals the real code: the copy in this module is the Backtester's day, or this check proves nothing.
         The Backtester's own baselines are built from a slice of the history it holds, not through a row: the real
         day is handed that history behind a counter (_Asked), and it may ask for the day's draw (the result) and
         for slices that end before the day, nothing else;
  (a)    cut equals full: hiding draws by a count from the end is the same as not having them;
  (b)    rewritten equals full: the later draws are not read. The cut of the rewritten folder is byte for byte the
         cut of the first one (asserted on cut_copy's fingerprint), so the cut ticket cannot move either;
  (c)    (a) and (b) hold for what lies under the ticket too: the raw scores - score_numbers on a set game,
         score_positions on a positional one, what the meta-learner tables are collected from, and on the first
         day the pooled score_numbers of a positional game, which the Backtester does not collect - for a
         boosting row the draws its fit was trained on (their count and checksum, read at fit()), and for every
         row the draws the loader handed it while it made the ticket and the scores (the count and checksum of
         every Helpers.load_data answer: "draws read"). Scores are compared exactly, not within a tolerance: a
         ticket is an argmax and hides a small leak, a score does not. And "draws read" holds what neither shows
         (review of 2 Jan 2027): the ticket of a frequency row is the most drawn value of hundreds of draws, and
         the one to seven later draws of a day of DAYS_BACK seldom move it. Planted in a scratch copy, the scores
         left honest, the whole self-check passed with the PoissonMonteCarlo ticket of pick3 read from the WHOLE
         file, and with the OrderStatistics Baseline's ticket read one draw too far on both games; the
         Backtester's baselines built one draw too far were caught by one ticket on one day of four.

ROWS. Every row src/ModelFactory.build_models builds for the game (an assertion holds the list against
ModelFactory.expected_model_names, so a row added there is checked or left out by name), the five other boosting
rows Predictor.py serves, the HybridStatisticalModel, the OrderStatistics Baseline and the Backtester's three
baselines. NOT_COVERED names what is left out and why. Beside the rows, three things every one of them stands on:
  - the loader itself, whole history (what the statistical and boosting rows and their tuners read) and with a
    window of one year (what the deep-learning rows read, which are too slow to run here);
  - a boosting row at the tuner's refit cadence (HyperoptBoost.REFIT_EVERY draws share a fit, the blocks counted
    from the newest draw) and at the backtest record's (counted from the oldest draw).

THAT IT BITES. Four toy rows inside the self-check, each honest but for one thing: one plays the newest draw of the
file (caught by a, b and c), one plays by the number of draws in the file (an index dependence: caught by a alone),
one gives an honest ticket and scores that carry the newest draw (caught by c alone), one loads the whole file for
its ticket and then plays the honest one (caught by c alone, on "draws read": the leak no ticket shows). The check
has to report each of them, with the right letters, on every day; a fifth, honest toy has to pass.

KNOWN_EXCEPTIONS holds what fails, with what was measured and where it is written up. The check asserts that an
exception still fails, and on no other letter than recorded, so a repaired one has to be taken out of the table,
one that gets worse fails, and the table cannot list something that passes (judge; the self-check runs judge on
the toys in every one of these directions). The measured draw counts of an exception are asserted too, day by
day (measured_counts), so a half repair or another cause behind the same letter does not pass as "still as recorded".

    python3 -m src.NoFutureCheck     # self-check, about a minute on one core
"""

import contextlib
import os
import random
import re
import sys
import tempfile
import time
import warnings
import zlib
from datetime import date, timedelta

import numpy as np

# The days checked, counted back from the newest draw of the made-up history (1 = the newest draw itself, the first
# day a tuner window scores). Four days, so four different numbers of hidden draws.
DAYS_BACK = (1, 2, 4, 7)

# The made-up histories: draws, the date of the newest one, the weekdays a draw falls on, the file header. Both are
# longer than a year, so the loader's window of one year cuts something, and their newest draws lie on both sides of
# a new year, so a cut drops a whole year file on some days.
HISTORIES = {
    "pick3": {"draws": 400, "end": date(2027, 1, 2), "weekdays": (0, 1, 2, 3, 4, 5, 6),
              "header": "Datum;Nummer 1;Nummer 2;Nummer 3"},
    "lotto": {"draws": 230, "end": date(2027, 1, 2), "weekdays": (2, 5),
              "header": "Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Nummer 6;Bonus"},
}

# Small fits for the boosting rows: the question is what a fit reads, not how well it learns.
SMALL_BOOSTING = {"Estimators": 4, "Maxdepth": 2, "PreviousDraws": 3, "LearningRate": 0.3}

# build_models is called with the two foundation rows switched off; they are named in NOT_COVERED.
NO_FOUNDATION = {"useChronosFeature": False, "useTimesFmFeature": False}

# The rows this check does not run, and why (2 Jan 2027). A name that ModelFactory builds and that is neither
# checked nor listed here fails the self-check.
NOT_COVERED = {
    "Chronos Model": "foundation row: needs its own library folder and pretrained weights; what its forecast cache is "
                     "keyed on is finding FUT-03",
    "TimesFM Model": "foundation row: as Chronos Model",
    "the deep-learning rows (LSTM, GRU, TCN, Transformer, GNN, Autoencoder and their variants)":
        "train on a GPU from random weights, minutes a fit; what they read is held at the loader here (the window "
        "of one year, finding FUT-14)",
    "the quantum rows (QuantumMetaLearner Model, QuantumVQC Model)":
        "meta-learners with a quantum classifier: need a trained artifact fitted on a stored score table of the game",
    "the Council rows": "language-model tickets: need the model machines and are not deterministic",
    "MetaLearner Model, MetaLearnerV2 Model": "need a trained artifact fitted on a stored score table of the game",
    "WeightedEnsemble Model, SubsetEnsemble Model, the positional vote":
        "built from the day's stored rows and the stored model scores, not from a draw history",
    "RL Ticket Model (and the market games' RL Position Model)":
        "train on the stored day files of the game (finding FUT-05: the live path reads that folder without a bound "
        "at the newest draw)",
    "the memorise and sampled variants of a row": "the same classes under other settings (src/RowVariants.py)",
    "the market rows (GARCH, Regime HMM and its ablations)": "built for the market games only; they read a returns "
                                                             "file, not draws",
}

# What every row stands on, checked beside the rows under these names.
LOADER_WHOLE = "the loader, whole history"
LOADER_YEAR = "the loader, window of one year (years_back 1)"
CADENCE_NEWEST = "LightGBM Model, a fit per 7 draws counted from the newest draw (the tuner's cadence)"
CADENCE_OLDEST = "LightGBM Model, a fit per 7 draws counted from the oldest draw (the backtest record's)"
BASELINES = "the Backtester's baselines"

# What fails, by (game, name), as measured on 2 Jan 2027 (commit cd2c8578). "fails": the letters it may fail on - it
# must fail on at least one of them and on no other (judge). "counts": {days back: (draws on the full folder, draws
# on the cut folder)} for the days on which the reading named by "on" differs - asserted as written
# (measured_counts), a day that is not listed has to be equal. Nothing here is changed by this module: the entries
# are a record, and the self-check fails when one of them stops being true.
#
# FUT-14, the loader with a window in years (Helpers.load_data): the window is cut from the newest draw of the FILE
# and skipRows is taken off afterwards. A day read through skipRows is therefore shown fewer draws than the same day
# from a folder cut before it - one draw fewer at the old end for each draw hidden at the new end, on both games and
# on all four days (day -7: pick3 359 draws against 366, lotto 98 against 105) - and its place in the loaded history,
# which is what the Backtester seeds a day with, is another. No later value is read (b holds). The deep-learning
# rows are the only ones served with a window; the statistical and boosting rows and their tuners pass none
# (LOADER_WHOLE holds). Fix proposed in the sweep: skipRows before the window.
#
# The tuner's refit cadence (not a sweep finding; by design, BoostingBase.setRefitEvery): with a fit per 7 draws
# counted from the newest draw, a day at skipRows 1-6 is fitted on the draws before the block, so on fewer draws than
# the cut folder's fit for that day (day -1: 6 draws fewer) and the scores differ; day -7 is a block's first day and
# equal. It errs to the old side and reads no later value (b holds), but the boosting tuner's ticket of a day is not
# the ticket a folder cut at that day gives, and it moves when a draw is added. Counted from the oldest draw
# (CADENCE_OLDEST, the backtest record since 2026-12-28) it holds.
KNOWN_EXCEPTIONS = {
    ("pick3", LOADER_YEAR): {"finding": "FUT-14", "fails": "a", "on": "draws shown",
                             "counts": {1: (365, 366), 2: (364, 366), 4: (362, 366), 7: (359, 366)}},
    ("lotto", LOADER_YEAR): {"finding": "FUT-14", "fails": "a", "on": "draws shown",
                             "counts": {1: (104, 105), 2: (103, 105), 4: (101, 105), 7: (98, 105)}},
    # day -7 is not listed: both folders fit on 393 (pick3) and 223 (lotto) draws there
    ("pick3", CADENCE_NEWEST): {"finding": "by design (src/BoostingBase.py setRefitEvery), not a sweep finding", "fails": "ac",
                                "on": "fitted on", "counts": {1: (393, 399), 2: (393, 398), 4: (393, 396)}},
    ("lotto", CADENCE_NEWEST): {"finding": "by design (src/BoostingBase.py setRefitEvery), not a sweep finding", "fails": "ac",
                                "on": "fitted on", "counts": {1: (223, 229), 2: (223, 228), 4: (223, 226)}},
}


# --- the made-up history ----------------------------------------------------------------------------------------------

def made_up_history(game, seed=20270102):
    """[(date, [values])] oldest first: pick3 three digits a day, lotto six sorted numbers of 1-45 and a bonus."""
    shape = HISTORIES[game]
    rng = np.random.default_rng([int(seed), len(game), shape["draws"]])
    days, day_ = [], shape["end"]
    while len(days) < shape["draws"]:
        if day_.weekday() in shape["weekdays"]:
            days.append(day_)
        day_ -= timedelta(days=1)
    rows = []
    for day_ in reversed(days):
        if game == "pick3":
            rows.append((day_, [int(v) for v in rng.integers(0, 10, size=3)]))
        else:
            picked = [int(v) for v in rng.choice(np.arange(1, 46), size=7, replace=False)]
            rows.append((day_, sorted(picked[:6]) + picked[6:]))
    return rows


def other_numbers(game, values, rng):
    """A draw with another value than `values` in every column (lotto: no value in common at all)."""
    if game == "pick3":
        return [(int(v) + 1 + int(rng.integers(0, 9))) % 10 for v in values]
    free = [n for n in range(1, 46) if n not in set(int(v) for v in values)]
    picked = [int(v) for v in rng.choice(free, size=7, replace=False)]
    return sorted(picked[:6]) + picked[6:]


def write_history(folder, game, rows):
    """One file a year, newest row first, CRLF, a byte-order mark before the header - as the real files are."""
    os.makedirs(folder, exist_ok=True)
    header = HISTORIES[game]["header"]
    for year in sorted({day_.year for day_, _ in rows}):
        lines = [f"{day_.isoformat()};{';'.join(str(int(v)) for v in values)}"
                 for day_, values in sorted((r for r in rows if r[0].year == year), reverse=True)]
        with open(os.path.join(folder, f"{game}-gamedata-NL-{year}.csv"), "wb") as handle:
            handle.write(b"\xef\xbb\xbf" + ("\r\n".join([header] + lines) + "\r\n").encode("utf-8"))
    return folder


# --- the rows ---------------------------------------------------------------------------------------------------------

def _boosting_rows():
    """(class, prefix, row name, multi-label) as Predictor.BOOSTING_MODELS lists them; XGBoost Model is ModelFactory's."""
    from src.XGBoost import XGBoostMultiLabelPredictor
    from src.LightGBM import LightGBMPredictor, LightGBMMultiLabelPredictor
    from src.CatBoost import CatBoostPredictor, CatBoostMultiLabelPredictor
    return [(XGBoostMultiLabelPredictor, "xgBoostMl", "XGBoostMultiLabel Model", True),
            (LightGBMPredictor, "lightGbm", "LightGBM Model", False),
            (LightGBMMultiLabelPredictor, "lightGbmMl", "LightGBMMultiLabel Model", True),
            (CatBoostPredictor, "catBoost", "CatBoost Model", False),
            (CatBoostMultiLabelPredictor, "catBoostMl", "CatBoostMultiLabel Model", True)]


BOOSTING_NAMES = ("XGBoost Model", "XGBoostMultiLabel Model", "LightGBM Model", "LightGBMMultiLabel Model",
                  "CatBoost Model", "CatBoostMultiLabel Model")


def served_boosting_rows():
    """
    [(prefix, row name, multi-label)] of Predictor.BOOSTING_MODELS, sorted, read from the text of Predictor.py:
    importing that file loads every library and builds its singletons. The self-check holds _boosting_rows and
    ModelFactory's XGBoost Model against it (2 Jan 2027), so a boosting row added to what is served is checked here
    or the self-check fails - the list above is written out by hand, and nothing else said when it fell behind.
    """
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Predictor.py")
    with open(path, encoding="utf-8") as handle:
        block = handle.read().split("\nBOOSTING_MODELS = [", 1)[1].split("\n]", 1)[0]
    return sorted((prefix, name, flag == "True")
                  for prefix, name, flag in re.findall(r'"(\w+)",\s*"([^"]+)",\s*"use\w+",\s*(True|False)\)', block))


def _small(prefix):
    return {f"{prefix}{suffix}": value for suffix, value in SMALL_BOOSTING.items()}


def _boosting_row(cls, prefix, folder, positional):
    """One boosting row as Predictor.boostingMethod sets it up, small, nothing saved."""
    from src.BoostingBase import apply_boosting_params
    model = apply_boosting_params(cls(), _small(prefix), prefix)
    model.setDataPath(folder)
    model.setSortedPrediction(not positional)
    model.setNumThreads(1)
    model.setSaveModels(False)
    return model


def build_rows(folder, game, only=None):
    """
    {name: a fresh instance} on `folder`: ModelFactory's rows at the served defaults (the boosting fits small), the
    other boosting rows as Predictor.boostingMethod sets them up (the multi-label ones not on a positional game),
    the HybridStatisticalModel on a set game and the OrderStatistics Baseline as Predictor.statisticalMethod does,
    and one boosting row at the two refit cadences. only: the names to keep (None = all).
    """
    from src import ModelFactory
    from src.Baselines import ColumnFrequencyBaseline
    from src.HybridStatisticalModel import HybridStatisticalModel
    from src.LightGBM import LightGBMPredictor
    from src.Helpers import is_positional_game

    positional = is_positional_game(game)
    rows = dict(ModelFactory.build_models(folder, {**NO_FOUNDATION, **_small("xgBoost")}, is_positional=positional, game=game))
    for cls, prefix, name, multi_label in _boosting_rows():
        if not (positional and multi_label):
            rows[name] = _boosting_row(cls, prefix, folder, positional)
    if not positional:
        served = ModelFactory.with_defaults({})
        hybrid = HybridStatisticalModel()
        hybrid.setDataPath(folder)
        hybrid.setSoftMaxTemperature(served["hybridStatisticalModelSoftMaxTemperature"])
        hybrid.setAlpha(served["hybridStatisticalModelAlpha"])
        hybrid.setMinOccurrences(served["hybridStatisticalModelMinOcurrences"])
        hybrid.setNumberOfSimulations(served["hybridStatisticalModelNumberOfSimulations"])
        hybrid.setSortedPrediction(True)
        rows["HybridStatisticalModel"] = hybrid
    baseline = ColumnFrequencyBaseline()
    baseline.setDataPath(folder)
    baseline.setSortedPrediction(not positional)
    rows["OrderStatistics Baseline"] = baseline
    # HyperoptBoost.make_boosting_objective: setRefitEvery(REFIT_EVERY, anchored=REFIT_ANCHORED), 7 and False there;
    # BacktestRecord sets the same 7 with anchored True
    for name, anchored in ((CADENCE_NEWEST, False), (CADENCE_OLDEST, True)):
        rows[name] = _boosting_row(LightGBMPredictor, "lightGbm", folder, positional)
        rows[name].setRefitEvery(7, anchored=anchored)
    return {name: model for name, model in rows.items() if only is None or name in only}


# --- one day ----------------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def _quiet():
    """The rows' own prints (the coverage line of a served day, a one-row year file) go nowhere."""
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        yield


def day_seed(index, name):
    """The Backtester's seed of one (day, row): src/Backtester.py _backtest_single_day."""
    key = name if isinstance(name, bytes) else name.encode()
    return (int(index) * 1_000_003 + zlib.crc32(key)) % (2 ** 32)


def _plain(scores):
    return {int(n): float(s) for n, s in scores.items()}


def _watch_fits(model):
    """For a boosting row: the list that fills with (draws, checksum of them) at every fit() of this instance."""
    seen = []
    if not hasattr(model, "_ensure_fitted"):
        return None
    plain = model.fit

    def fit(draws, unique_labels=None):
        seen.append([len(draws), zlib.crc32(repr([[int(n) for n in draw] for draw in draws]).encode())])
        return plain(draws, unique_labels=unique_labels)

    model.fit = fit
    return seen


def _shown(numbers):
    """[draws, checksum of them] of one loaded history."""
    return [len(numbers), zlib.crc32(np.ascontiguousarray(numbers, dtype=np.int64).tobytes())]


@contextlib.contextmanager
def _watch_loads():
    """
    The list that fills with [draws, checksum of them] at every Helpers.load_data answer while it is open: what a
    row is SHOWN, whatever it then makes of it (review of 2 Jan 2027; the module text says what passed without it).
    Every row reads its draws through that one method - of the class, so both copies of the module are watched:
    the rows import it as Helpers, this module's own imports as src.Helpers.
    """
    seen, undo = [], []
    for cls in {module.Helpers for module in (sys.modules.get("Helpers"), sys.modules.get("src.Helpers")) if module is not None}:
        plain = cls.load_data

        def load_data(self, *args, _plain=plain, **kwargs):
            loaded = _plain(self, *args, **kwargs)
            seen.append(_shown(loaded[5]))
            return loaded

        cls.load_data = load_data
        undo.append((cls, plain))
    try:
        yield seen
    finally:
        for cls, plain in undo:
            cls.load_data = plain


def day(model, name, index, skip, cfg, positional, pooled=False):
    """
    What the Backtester collects for one row on one day, in its order (src/Backtester.py _backtest_single_day):
    the seed of (index, name), the ticket through Helpers.run_model_with_special_column at skipRows `skip`, then
    score_numbers (a set game) or score_positions (a positional one) without a new seed. The ticket is kept in the
    order the row gives it (the Backtester sorts a set game's). pooled: a positional game's score_numbers too, read
    last so the calls before it stay the Backtester's. For a boosting row also what its fits were trained on, and
    for every row "draws read": the different histories the loader handed it during these calls, sorted (not the
    list of calls: how often a row asks for the same history is its own business).
    index is the day's place in the FULL history whatever the folder: it only seeds.
    """
    from src import Backtester as backtester
    fits = _watch_fits(model)
    seed = day_seed(index, name)
    np.random.seed(seed)
    random.seed(seed)
    special = int(cfg["special_column_count"])
    main_skip = special if special > 0 else int(cfg["skip_last_columns"])
    with _watch_loads() as loads:
        ticket, _ = backtester.helpers.run_model_with_special_column(
            model, generateSubsets=[], skipRows=skip, skipLastColumns=cfg["skip_last_columns"], specialColumnCount=special)
        seen = {"ticket": [int(v) for v in ticket]}
        if hasattr(model, "score_numbers") and not positional:
            seen["scores"] = _plain(model.score_numbers(skipRows=skip, skipLastColumns=main_skip))
        if positional and hasattr(model, "score_positions"):
            seen["position scores"] = [_plain(slot) for slot in
                                       model.score_positions(skipRows=skip, skipLastColumns=main_skip, specialColumnCount=0)]
        if pooled and positional and hasattr(model, "score_numbers"):
            seen["pooled scores"] = _plain(model.score_numbers(skipRows=skip, skipLastColumns=main_skip))
    if fits is not None:
        seen["fitted on"] = fits
    seen["draws read"] = [list(pair) for pair in sorted({tuple(pair) for pair in loads})]
    return seen


def _loader(folder, cfg=None):
    """The tuners' data source on `folder` (HyperoptStatistics.run_backtest): a DataLoader, with the game's range."""
    from src.DataLoader import DataLoader
    loader = DataLoader()
    loader.setDataPath(folder)
    if cfg is not None:
        loader.setGameRange(cfg["min"], cfg["max"])
        loader.setDrawSize(cfg["draw_size"])
    return loader


def baselines_day(folder, index, skip, cfg, positional):
    """The Backtester's three baselines for one day from the draws the folder shows at skipRows `skip`, its seed."""
    from src import Backtester as backtester
    train, _, _ = _loader(folder).load_numbers(skipRows=skip, skipLastColumns=cfg["skip_last_columns"])
    seed = day_seed(index, b"__baselines__")
    np.random.seed(seed)
    random.seed(seed)
    size = int(cfg["draw_size"])
    if positional:
        tickets = backtester._positional_baseline_tickets(train, cfg["min"], cfg["max"], size)
    else:
        tickets = (backtester.Baselines.random_ticket(cfg["min"], cfg["max"], size),
                   backtester.Baselines.global_frequency_ticket(train, size),
                   backtester.Baselines.column_frequency_ticket(train)[:size])
    return {"ticket": [[int(v) for v in ticket] for ticket in tickets]}


def loader_day(folder, skip, cfg, years_back):
    """What Helpers.load_data shows of `folder` at skipRows `skip`: how many draws, from when to when, their checksum."""
    from src import Backtester as backtester
    numbers = backtester.helpers.load_data(folder, skipRows=skip, skipLastColumns=cfg["skip_last_columns"], years_back=years_back)[5]
    dates = [d.date().isoformat() for d in backtester.helpers.last_loaded_dates]
    count, checksum = _shown(numbers)
    return {"draws shown": [count, dates[0], dates[-1], checksum]}


class _Asked:
    """
    The history a real Backtester day holds (its "numbers"), handed out as asked, every request noted. The
    Backtester builds its three baselines from a slice of this array and reads the day's result from it; neither
    goes through a row or the loader, so nothing else in this module sees what that code reads.
    """

    def __init__(self, numbers):
        self.numbers, self.asked = numbers, []

    def __len__(self):
        return len(self.numbers)

    def __getitem__(self, key):
        self.asked.append(key)
        return self.numbers[key]

    def __getattr__(self, name):
        # whatever else an array has (its shape, a sum over it): handed out and noted by name, which beyond() says
        if name in ("numbers", "asked"):
            raise AttributeError(name)
        self.asked.append(f".{name}")
        return getattr(self.numbers, name)


def beyond(asked, index):
    """
    The words for what a real day asked of its history that it may not: anything but the draw of the day itself
    (its result) and slices that end at the day or before it, counted from the start. No request at all is said
    too: the day then reads its history in a way this module does not see.
    """
    wrong = []
    for key in asked:
        if isinstance(key, slice):
            fine = key.step in (None, 1) and key.stop is not None and 0 <= key.stop <= index and (key.start or 0) >= 0
        else:
            fine = isinstance(key, (int, np.integer)) and int(key) == index
        if not fine:
            wrong.append(str(key))
    if not any(isinstance(key, slice) for key in asked):
        wrong.append("no slice at all")
    return f"the Backtester's day asked its history for {', '.join(wrong[:4])}: only the draws before draw {index} are its to read" if wrong else ""


def real_day(folder, game, index, cfg, positional, rows, payout_games):
    """
    Backtester._backtest_single_day(index) on `folder` for `rows`, scores and baselines collected: the real code.
    Returns its row and the words of beyond() for what it asked of its history.
    """
    from src import Backtester as backtester
    loader = _loader(folder, cfg)
    numbers, _, _ = loader.load_numbers(skipLastColumns=cfg["skip_last_columns"])
    numbers = _Asked(numbers)
    before = backtester._worker_ctx
    backtester._worker_ctx = {
        "data_loader_model": loader, "models": rows, "numbers": numbers, "generate_subsets": [],
        "skipLastColumns": cfg["skip_last_columns"], "include_baselines": True,
        # the tuners' rule (HyperoptStatistics.run_backtest): a game is named when it pays or is positional
        "game": game if (game in payout_games or positional) else None,
        "special_column_count": cfg["special_column_count"], "collect_scores": True}
    try:
        return backtester._backtest_single_day(index), beyond(numbers.asked, index)
    finally:
        backtester._worker_ctx = before


def _against_real(seen, real, name, positional, asked=""):
    """
    The words of what differs between this module's day of one row and the Backtester's own row of that day.
    asked: the words of beyond() for that day, said with the baselines - they are what is built from the history.
    """
    if name == BASELINES:
        got = [real.get(f"{key}_prediction") for key in ("random", "global_frequency", "column_frequency")]
        want = [ticket if positional else sorted(ticket) for ticket in seen["ticket"]]
        return "; ".join(words for words in ("" if got == want else f"baselines {want} against {got}", asked) if words)
    if f"{name}_error" in real:
        return f"the Backtester's day failed: {real[f'{name}_error']}"
    wrong = []
    if real.get(f"{name}_prediction") != (seen["ticket"] if positional else sorted(seen["ticket"])):
        wrong.append(f"ticket {seen['ticket']} against {real.get(f'{name}_prediction')}")
    if "scores" in seen and real.get(f"{name}_scores") != seen["scores"]:
        wrong.append("scores")
    if "position scores" in seen and real.get(f"{name}_position_scores") != seen["position scores"]:
        wrong.append("position scores")
    return "; ".join(wrong)


# What (a) and (b) are read on; every other key of a day is "what lies under it", (c).
FIRST_KEYS = ("ticket", "draws shown")
SCORE_KEYS = ("scores", "position scores", "pooled scores")


def _largest_difference(a, b):
    """The largest absolute difference between two score readings of one shape (inf when their keys differ)."""
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return float("inf")
        return max([_largest_difference(x, y) for x, y in zip(a, b)] or [0.0])
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return float("inf")
        return max([abs(a[key] - b[key]) for key in a] or [0.0])
    return float("inf")


def differences(first, second):
    """What is not exactly equal between two days: {key: largest difference} for scores, {key: (one, other)} else."""
    found = {}
    for key in sorted(set(first) | set(second)):
        if first.get(key) != second.get(key):
            found[key] = _largest_difference(first.get(key), second.get(key)) if key in SCORE_KEYS else (first.get(key), second.get(key))
    return found


def letters(cut, rewritten):
    """Which of (a), (b), (c) fail, as a sorted text, from the differences full-against-cut and full-against-rewritten."""
    failed = set()
    if any(key in FIRST_KEYS for key in cut):
        failed.add("a")
    if any(key in FIRST_KEYS for key in rewritten):
        failed.add("b")
    if any(key not in FIRST_KEYS for key in list(cut) + list(rewritten)):
        failed.add("c")
    return "".join(sorted(failed))


# --- the check of one game --------------------------------------------------------------------------------------------

def check_game(root, game, cfg, payout_games, extra_rows=None, only=None, days=DAYS_BACK, log=None):
    """
    Runs the four cases for everything of `game` on every day of `days` and returns
    {name: {days back: {"pin": words, "cut": differences, "rewritten": differences, "kinds": what was compared}}}
    - empty where everything is equal. extra_rows(folder) -> {name: instance} adds rows (the toys of the
    self-check); only = the names to run (None = all). Everything is written under `root`.
    """
    from src import BacktestPin
    from src.Helpers import is_positional_game

    positional = is_positional_game(game)
    history = made_up_history(game)
    count = len(history)
    full = write_history(os.path.join(root, "full", game), game, history)
    loader = _loader(full)
    with _quiet():
        loaded, _, _ = loader.load_numbers(skipLastColumns=cfg["skip_last_columns"])
    assert len(loaded) == count and [d.date() for d in loader.dates] == [d for d, _ in history], \
        f"{game}: the made-up history is not what the loader reads"

    def rows_on(folder, names=None):
        rows = build_rows(folder, game, only=only)
        rows.update({name: model for name, model in (extra_rows(folder) if extra_rows else {}).items()
                     if only is None or name in only})
        return {name: model for name, model in rows.items() if names is None or name in names}

    names = list(rows_on(full))
    beside = [name for name in (BASELINES, LOADER_WHOLE, LOADER_YEAR) if only is None or name in only]
    report = {name: {} for name in names + beside}
    for back in days:
        started = time.time()
        index, skip = count - back, back
        # the folder cut before day t, and the folder with other numbers on the same dates from day t on
        through = history[index - 1][0].isoformat()
        cut = os.path.join(root, f"cut-{back}", game)
        was_cut = BacktestPin.cut_copy(full, cut, through)
        rng = np.random.default_rng([back, len(game), 7])
        changed = history[:index] + [(d, other_numbers(game, values, rng)) for d, values in history[index:]]
        assert all(x != y for (_, new), (_, old) in zip(changed[index:], history[index:]) for x, y in zip(new, old)) \
            and changed[:index] == history[:index] and [d for d, _ in changed] == [d for d, _ in history], \
            "the rewritten folder holds other numbers from day t on, and nothing else is other"
        rewritten = write_history(os.path.join(root, f"rewritten-{back}", game), game, changed)
        recut = BacktestPin.cut_copy(rewritten, os.path.join(root, f"recut-{back}", game), through)
        assert was_cut["rows"] == index and was_cut["dropped"] == back and was_cut["newest"] == through, was_cut
        assert recut["sha256"] == was_cut["sha256"], f"{game}: rewriting the draws from day t on changed the cut before t"
        shown = _loader(cut)
        with _quiet():
            cut_numbers, _, _ = shown.load_numbers(skipLastColumns=cfg["skip_last_columns"])
            other, _, _ = _loader(rewritten).load_numbers(skipLastColumns=cfg["skip_last_columns"])
        assert np.array_equal(cut_numbers, loaded[:index]) and shown.dates[-1].date().isoformat() == through, \
            f"{game}: the cut folder does not hold the draws before day t"
        assert np.array_equal(other[:index], loaded[:index]) and not np.any(other[index:] == loaded[index:]), \
            f"{game}: the rewritten folder is not read as written"

        with _quiet():
            real, asked = real_day(full, game, index, cfg, positional, rows_on(full, names), payout_games)
            cases = {}
            for case, folder, case_skip in (("full", full, skip), ("cut", cut, 0), ("rewritten", rewritten, skip)):
                rows = rows_on(folder, names)
                cases[case] = {name: day(rows[name], name, index, case_skip, cfg, positional, pooled=back == days[0]) for name in names}
                if BASELINES in report:
                    cases[case][BASELINES] = baselines_day(folder, index, case_skip, cfg, positional)
                for name, years in ((LOADER_WHOLE, None), (LOADER_YEAR, 1)):
                    if name in report:
                        cases[case][name] = loader_day(folder, case_skip, cfg, years)
        for name in report:
            seen = cases["full"][name]
            # a row that was handed nothing by the loader reads its draws some other way, which "draws read" cannot hold
            assert seen.get("draws read", True), f"{game}: {name} made its ticket for day -{back} without a load through Helpers.load_data"
            report[name][back] = {"pin": "" if name in (LOADER_WHOLE, LOADER_YEAR) else _against_real(seen, real, name, positional, asked),
                                  "cut": differences(seen, cases["cut"][name]),
                                  "rewritten": differences(seen, cases["rewritten"][name]),
                                  "kinds": sorted(key for key in seen if key not in FIRST_KEYS)}
        if log:
            log(f"{game}: day -{back}, {len(report)} rows and readers, {time.time() - started:.1f} s")
    return report


def failing(report):
    """{name: {"fails": letters, "days": {days back: letters}, "measured": [words]}} for what has a difference."""
    found = {}
    for name, days in report.items():
        per_day = {back: letters(seen["cut"], seen["rewritten"]) for back, seen in days.items()}
        per_day = {back: text for back, text in per_day.items() if text}
        if not per_day:
            continue
        measured = []
        for back in sorted(per_day):
            for case in ("cut", "rewritten"):
                for key, value in days[back][case].items():
                    what = f"largest difference {value:.3g}" if key in SCORE_KEYS else f"{value[0]} -> {value[1]}"
                    measured.append(f"day -{back}, {case}, {key}: {what}")
        found[name] = {"fails": "".join(sorted(set("".join(per_day.values())))), "days": per_day, "measured": measured}
    return found


def judge(game, report, found, known):
    """
    The complaints, as a list of words, of what `found` (failing) holds against `known` - the entries of
    KNOWN_EXCEPTIONS for this game, {name: record}: something fails that is not recorded; a recorded one fails on a
    letter that is not recorded (it got worse, or it is another failure); a recorded one passes (take it out); a
    recorded name is not checked at all. No complaint = the table and the code say the same.
    """
    said = []
    for name, seen in found.items():
        if name not in known:
            said.append(f"{game}: {name} reads beyond day t ({seen['fails']}): " + "; ".join(seen["measured"][:6]))
        elif not set(seen["fails"]) <= set(known[name]["fails"]):
            said.append(f"{game}: {name} fails on '{seen['fails']}', recorded is '{known[name]['fails']}': " + "; ".join(seen["measured"][:6]))
    for name in known:
        if name not in report:
            said.append(f"{game}: KNOWN_EXCEPTIONS names {name}, which this check does not run")
        elif name not in found:
            said.append(f"{game}: {name} holds now - take it out of KNOWN_EXCEPTIONS")
    return said


def measured_counts(days, key):
    """
    {days back: (draws on the full folder, draws on the cut folder)} for the days on which the reading `key`
    ("draws shown" of a loader, "fitted on" of a boosting row) differs between the two: what KNOWN_EXCEPTIONS
    records under "counts". The count is the first number of either reading.
    """
    def first(reading):
        return first(reading[0]) if isinstance(reading, (list, tuple)) else int(reading)
    return {back: (first(seen["cut"][key][0]), first(seen["cut"][key][1])) for back, seen in days.items() if key in seen["cut"]}


# --- the self-check ---------------------------------------------------------------------------------------------------

class _ToyRow:
    """An honest row: the most frequent value of each column of the draws it is shown, and those counts as scores."""

    def __init__(self, folder):
        self.dataPath = folder

    def _draws(self, skipRows, skipLastColumns, specialColumnCount=0):
        from src import Backtester as backtester
        return backtester.helpers.load_data(self.dataPath, skipRows=skipRows, skipLastColumns=skipLastColumns,
                                            specialColumnCount=specialColumnCount)[5]

    def _ticket(self, draws, skipLastColumns):
        return [int(np.bincount(column).argmax()) for column in np.asarray(draws).T]

    def run(self, generateSubsets=None, skipRows=0, skipLastColumns=0, specialColumnCount=0):
        return self._ticket(self._draws(skipRows, skipLastColumns, specialColumnCount), skipLastColumns), {}

    def _counts(self, draws, skipLastColumns):
        values, counts = np.unique(np.asarray(draws), return_counts=True)
        return {int(v): float(c) for v, c in zip(values, counts)}

    def score_numbers(self, skipRows=0, skipLastColumns=0, specialColumnCount=0):
        return self._counts(self._draws(skipRows, skipLastColumns, specialColumnCount), skipLastColumns)

    def score_positions(self, skipRows=0, skipLastColumns=0, specialColumnCount=0):
        return [self._counts(column, skipLastColumns)
                for column in np.asarray(self._draws(skipRows, skipLastColumns, specialColumnCount)).T]


class _PeekingRow(_ToyRow):
    """Leaks values: it reads the file without skipRows, and its ticket is the newest draw of it."""

    def _draws(self, skipRows, skipLastColumns, specialColumnCount=0):
        return super()._draws(0, skipLastColumns, specialColumnCount)

    def _ticket(self, draws, skipLastColumns):
        return [int(v) for v in draws[-1]]


class _CountingRow(_ToyRow):
    """
    Leaks no value, but depends on the file: it plays the draw at (draws in the whole file) mod (draws shown). The
    draws of the file are counted as lines, not loaded: a row that loads them is the next toy but one.
    """

    def _ticket(self, draws, skipLastColumns):
        whole = 0
        for name in os.listdir(self.dataPath):
            with open(os.path.join(self.dataPath, name), "rb") as handle:
                whole += len(handle.read().splitlines()) - 1      # the header
        return [int(v) for v in draws[whole % len(draws)]]


class _ScoreLeakRow(_ToyRow):
    """An honest ticket, and scores that carry the newest draw of the file at a thousandth of a count."""

    def _counts(self, draws, skipLastColumns):
        counts = super()._counts(draws, skipLastColumns)
        for value in super()._draws(0, skipLastColumns)[-1]:
            counts[int(value)] = counts.get(int(value), 0.0) + 1e-3
        return counts


class _ReadsAheadRow(_ToyRow):
    """
    An honest ticket and honest scores, after a load of the whole file that it makes nothing of: the row whose
    run() reads too far and whose ticket does not show it - what a frequency row does with one to seven draws more.
    """

    def run(self, generateSubsets=None, skipRows=0, skipLastColumns=0, specialColumnCount=0):
        super()._draws(0, skipLastColumns, specialColumnCount)
        return super().run(generateSubsets, skipRows, skipLastColumns, specialColumnCount)


# the toys and the letters the check has to give each, on every day
TOYS = {"toy: honest": (_ToyRow, ""),
        "toy: plays the newest draw of the file": (_PeekingRow, "abc"),
        "toy: plays by the number of draws in the file": (_CountingRow, "a"),
        "toy: scores carry the newest draw of the file": (_ScoreLeakRow, "c"),
        "toy: loads the whole file for its ticket and plays the honest one": (_ReadsAheadRow, "c")}


def _self_check():
    from HyperoptStatistics import GAME_CONFIG, PAYOUT_GAMES
    from src import ModelFactory
    from src.Helpers import is_positional_game

    started = time.time()
    covered = {}
    # the boosting rows written out in this module are the ones Predictor.py serves
    here = sorted([("xgBoost", "XGBoost Model", False)] + [(prefix, name, multi) for _, prefix, name, multi in _boosting_rows()])
    assert served_boosting_rows() == here and sorted(BOOSTING_NAMES) == sorted(name for _, name, _ in here), \
        f"Predictor.BOOSTING_MODELS serves {served_boosting_rows()}, this check runs {here}"
    # beyond(), on what a day may and may not ask of its history
    assert beyond([5, slice(None, 5)], 5) == "" and beyond([5, slice(0, 3), slice(2, 5)], 5) == ""
    for asked in ([5, slice(None, 6)], [5, slice(None, None)], [6, slice(None, 5)], [5, slice(-2, 5)], [5, slice(None, -1)], [5], [0, 1, 2, 3, 4, 5],
                  [5, slice(None, 5), ".shape"], [5, slice(None, 5), (slice(None, None), 0)]):
        assert beyond(asked, 5), asked
    held = _Asked(np.arange(12).reshape(6, 2))
    assert len(held) == 6 and list(held[5]) == [10, 11] and len(held[:5]) == 5 and held.shape == (6, 2) \
        and held.asked == [5, slice(None, 5), ".shape"], held.asked
    quiet = warnings.catch_warnings()
    quiet.__enter__()
    warnings.simplefilter("ignore")
    try:
        with tempfile.TemporaryDirectory() as root:
            for game in HISTORIES:
                cfg, positional = GAME_CONFIG[game], is_positional_game(game)

                # every row ModelFactory builds here is checked or left out by name
                folder = os.path.join(root, "names", game)
                built = set(build_rows(folder, game))
                foundation = {name for name, _, _, _ in ModelFactory.FOUNDATION_MODELS}
                assert not built & foundation and foundation <= set(NOT_COVERED), "the foundation rows are left out, by name"
                for name in ModelFactory.expected_model_names(folder, {}, is_positional=positional, game=game) + sorted(foundation):
                    assert name in built or name in NOT_COVERED, \
                        f"{game}: ModelFactory builds {name}, which is neither checked nor left out by name"

                report = check_game(root, game, cfg, PAYOUT_GAMES, extra_rows=lambda path: {name: cls(path) for name, (cls, _) in TOYS.items()},
                                    log=print)
                covered[game] = report
                assert set(TOYS) | built | {BASELINES, LOADER_WHOLE, LOADER_YEAR} == set(report) and \
                    all(sorted(days) == sorted(DAYS_BACK) for days in report.values()), f"{game}: not everything ran on every day"

                # whatever exposes scores was compared on them; a boosting row also on what its fits read; every row
                # on the draws the loader handed it
                for name, days in report.items():
                    kinds = {kind for seen in days.values() for kind in seen["kinds"]}
                    if name in (BASELINES, LOADER_WHOLE, LOADER_YEAR):
                        assert not kinds, (game, name, kinds)      # a ticket or a count alone: nothing under it to read
                        continue
                    want = {"draws read"}
                    if name != "HybridStatisticalModel":           # a vote of tickets: it has no scores of its own
                        want = want | ({"position scores", "pooled scores"} if positional else {"scores"})
                    if name in BOOSTING_NAMES or name in (CADENCE_NEWEST, CADENCE_OLDEST):
                        want = want | {"fitted on"}
                    assert kinds == want, f"{game}: {name} was compared on {sorted(kinds)}, not on {sorted(want)}"
                    assert all("draws read" in seen["kinds"] for seen in days.values()), f"{game}: {name} was not compared on the draws it read on every day"

                found = failing(report)
                # the rows and readers: nothing fails but what KNOWN_EXCEPTIONS records, and that still fails as recorded
                real_found = {name: seen for name, seen in found.items() if name not in TOYS}
                known = {name: record for (known_game, name), record in KNOWN_EXCEPTIONS.items() if known_game == game}
                said = judge(game, report, real_found, known)
                # and the copy of the day in this module is the Backtester's, for every row and day
                said += [f"{game}: this module's day -{back} of {name} is not the Backtester's: {seen['pin']}"
                         for name, days in report.items() for back, seen in days.items() if seen["pin"]]
                # and a recorded exception still measures what was recorded, day by day
                for name, record in known.items():
                    if name in real_found and measured_counts(report[name], record["on"]) != record["counts"]:
                        said.append(f"{game}: {name} measures {measured_counts(report[name], record['on'])} on '{record['on']}' "
                                    f"(full folder, cut folder), recorded is {record['counts']}")
                assert not said, "\n".join(said)
                # the toys: each caught with its own letters on every day, the honest one not at all
                for name, (_, want) in TOYS.items():
                    got = found.get(name, {"days": {}})["days"]
                    assert got == ({back: want for back in DAYS_BACK} if want else {}), \
                        f"{game}: {name} should fail on '{want}' on every day, the check says {got}"

                # judge itself, on the toys: every direction in which the table and the code can disagree is said
                assert found[list(TOYS)[4]]["measured"] and all("draws read" in words for words in found[list(TOYS)[4]]["measured"]), \
                    f"{game}: the toy that loads the whole file is caught on the draws it read and on nothing else"
                peek, count_, honest = list(TOYS)[1], list(TOYS)[2], list(TOYS)[0]
                toys_found = {name: found[name] for name in (peek, count_)}
                as_found = {peek: {"fails": "abc"}, count_: {"fails": "a"}}
                assert judge(game, report, toys_found, as_found) == []
                assert len(judge(game, report, toys_found, {})) == 2 and "reads beyond day t" in judge(game, report, toys_found, {})[0]
                assert any("recorded is 'a'" in text for text in judge(game, report, toys_found, {**as_found, peek: {"fails": "a"}}))
                assert any("take it out" in text for text in judge(game, report, toys_found, {**as_found, honest: {"fails": "a"}}))
                assert any("does not run" in text for text in judge(game, report, toys_found, {**as_found, "no such row": {"fails": "a"}}))
            for known_game, name in KNOWN_EXCEPTIONS:
                assert known_game in covered, f"KNOWN_EXCEPTIONS names the game {known_game}, which is not checked"
    finally:
        quiet.__exit__(None, None, None)
    for game, report in covered.items():
        excepted = [name for known_game, name in KNOWN_EXCEPTIONS if known_game == game]
        holds = [name for name in report if name not in TOYS and name not in excepted]
        print(f"{game}: {len(holds)} hold on {len(DAYS_BACK)} days: " + "; ".join(holds))
        for name in excepted:
            record, seen = KNOWN_EXCEPTIONS[(game, name)], failing(report)[name]
            print(f"{game}: known exception ({record['finding']}), fails on {seen['days']}: {name}")
    leaks = [name for name, (_, want) in TOYS.items() if want]
    print(f"toy leaks caught on both games and every day: {len(leaks)} of {len(leaks)}; not covered: {len(NOT_COVERED)} groups (NOT_COVERED)")
    print(f"NoFutureCheck self-check OK ({time.time() - started:.0f} s)")


if __name__ == "__main__":
    _self_check()
