import os, argparse, contextlib, io, json, functools, hashlib, sys, platform
from importlib import metadata as importlib_metadata
import numpy as np
import joblib

from datetime import datetime, timezone

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import accuracy_score

from src.Backtester import Backtester
from src.DataLoader import DataLoader
from src.Helpers import Helpers
from src.ModelFactory import BASE_MODEL_NAMES, build_models, expected_model_names, prepare_foundation_scores
from src.QuantumModels import fit_quantum_kernel, fit_quantum_vqc, fit_classical_svm, ENCODING_SCALE_DEFAULT, SVM_GAMMA_DEFAULT
from src.Calibration import calibration_report, describe as describe_calibration
from src import ParamOverrides as paramOverrides
from src.Lockbox import load as load_lockbox, split_rows as lockbox_split, describe as describe_lockbox, as_json as lockbox_json
from src.Lockbox import iso_day, iso_days, place_history

from HyperoptStatistics import GAME_CONFIG, DEFAULT_DAYS as KENO_SUBSET_TUNING_DAYS, KENO_SUBSET_TUNING_GAMES, keno_subset_tuning_artifact_path

helpers = Helpers()

# The libraries a pickled meta-learner depends on, recorded in every artifact.
ARTIFACT_PACKAGES = ("numpy", "scikit-learn", "joblib")


def package_versions(packages=ARTIFACT_PACKAGES):
    """
    The interpreter and the libraries a meta-learner artifact was written
    with (README: "training metadata and package versions"). A joblib
    artifact is only as loadable as the scikit-learn that pickled it, and a
    metric that moved between two weeks reads differently when the library
    moved with it. None for a package that is not installed.
    """
    versions = {"python": platform.python_version()}
    for name in packages:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def build_training_table(rows, model_names, min_number, max_number, scores_suffix="_scores", actual_key="actual"):
    """
    Turns Backtester rows (from a collect_scores=True backtest) into a flat
    supervised table: one row per (backtest day, number in [min_number,
    max_number]), with a feature per base model's score for that number (0 if
    unscored) and a binary label for whether that number was actually drawn
    that day.

    scores_suffix / actual_key let the same function build either the main
    table (model_scores, actual_main) or the special-column table
    (model_special_scores, actual_special) for games with a special column -
    see Backtester.py's collect_scores split and actual_main/actual_special.
    Using the plain "actual" (sorted, main+special merged) here would be
    wrong for special-column games, since main and special ranges often
    overlap (e.g. Euromillions main 1-50 and star 1-12 both include values
    like 9) and merging them would mislabel a special-only number as drawn
    for the main table too.
    """
    features = []
    labels = []

    for row in rows:
        actual = set(row.get(actual_key, []))
        for number in range(min_number, max_number + 1):
            feature = [row.get(f"{name}{scores_suffix}", {}).get(number, 0.0) for name in model_names]
            features.append(feature)
            labels.append(1 if number in actual else 0)

    return np.array(features, dtype=float), np.array(labels, dtype=int)


# Positional table geometry: `positions` drawn slots x 10 digit classes, so
# every backtest day expands to exactly positions*10 rows of the positional
# table (Pick3: 3 x 10 = 30, Joker+: 6 x 10 = 60). The digit alphabet is the
# same 0-9 for every positional game (Helpers.POSITIONAL_GAMES), so only the
# slot count varies and it comes from the game's GAME_CONFIG draw_size (see
# positional_positions). One definition shared by the table builder, the
# per-position split, the argmax ticket and HyperoptQuantum's day split,
# because all of them reshape on this exact block size and a drift between
# them would silently pair the wrong rows with the wrong slot. PICK3_POSITIONS
# stays as the historical default so a caller that never passes `positions`
# keeps the Pick3 geometry it always had.
POSITIONAL_CLASSES = 10
PICK3_POSITIONS = 3
PICK3_CLASSES = POSITIONAL_CLASSES


def positional_positions(game_cfg):
    """
    Slot count of a positional game's table: its draw_size. Joker+'s
    GAME_CONFIG draw_size is the 6 digits only - the zodiac sign is its
    special column and is modeled by a separate special_model (like the
    Euromillions stars), never as a 7th digit slot.
    """
    return int(game_cfg["draw_size"])


def positional_profit(game, ticket, actual):
    """
    Net profit of one positional argmax ticket under the game's real payout
    table - the number the positional artifacts are judged on. Pick3 plays
    the ticket as-is (Helpers.pick3_ticket_profit). Joker+ is scored
    DIGITS-ONLY: the table only carries the 6 digit slots, so the ticket has
    no sign and Helpers.jokerplus_ticket_profit treats it as unknown (no
    sign refund, no 200,000 EUR jackpot tier - the 20,000 EUR all-digits tier
    is the ceiling). That is a deliberate lower bound: the sign is served by
    the separate special_model and is the only part a Joker+ player can even
    choose, so mixing it into a digit-slot objective would let the sign's
    1.50 EUR refund blur the per-slot signal being tuned.
    """
    if helpers.is_jokerplus(game):
        return helpers.jokerplus_ticket_profit(list(ticket), list(actual))
    if helpers.is_market_game(game):
        # bin-space direction P&L in units (Helpers.market_ticket_profit);
        # the euro P&L lives in the markets track, which has the returns
        return helpers.market_ticket_profit(list(ticket), list(actual))
    return helpers.pick3_ticket_profit(list(ticket), list(actual))


def build_positional_training_table(rows, model_names, positions=PICK3_POSITIONS, classes=POSITIONAL_CLASSES):
    """
    Positional-game counterpart of build_training_table (Pick3, Joker+ - see
    Helpers.is_positional_game). The flat table asks "was this number drawn
    at all", which for a positional game throws away exactly what the payout
    depends on (Pick3's straight/pair prizes and Joker+'s left/right runs are
    paid per slot, and a digit can occupy several slots at once). This table
    therefore has one row per (backtest day, position, digit) with the label
    "did THIS digit land in THIS slot", built from
    row[f"{name}_position_scores"][pos] (Backtester's per-slot {digit: score}
    dicts) and row["actual_ordered"] (the draw in drawn order - the sorted
    "actual" would misplace the slots). Only the leading `positions` values
    of actual_ordered are digit slots: Joker+'s row carries the zodiac code
    as a 7th value, which belongs to the special table, not to a slot.

    Row order is fixed and load-bearing: day-major, then position
    0..positions-1, then digit 0..9, so a day is a contiguous block of
    positions*classes rows. split_positional_table and
    positional_argmax_tickets reshape on that block, and HyperoptQuantum
    splits the flat table by whole days on it. A model missing its position
    scores for a day (or a digit missing from a slot's dict) contributes 0.0,
    mirroring build_training_table's unscored default.
    """
    features = []
    labels = []

    for row in rows:
        actual = [int(digit) for digit in (row.get("actual_ordered") or [])]
        # Normalized per slot (see Helpers.normalize_position_scores): keeps
        # the learned weights independent of the raw scale of a slot's scores
        # (MarkovMonteCarlo's score_positions are votes out of markovMcNumSimulations).
        position_scores = {name: helpers.normalize_position_scores(row.get(f"{name}_position_scores") or [])
                           for name in model_names}
        for pos in range(positions):
            actual_digit = actual[pos] if pos < len(actual) else None
            for digit in range(classes):
                feature = []
                for name in model_names:
                    scores = position_scores[name]
                    feature.append(float(scores[pos].get(digit, 0.0)) if pos < len(scores) else 0.0)
                features.append(feature)
                labels.append(1 if actual_digit == digit else 0)

    # an empty row list must still yield a 2-D matrix so callers can read
    # X.shape[1] and reshape without special-casing
    X = np.array(features, dtype=float) if features else np.zeros((0, len(model_names)), dtype=float)
    return X, np.array(labels, dtype=int)


def split_positional_table(X, y, positions=PICK3_POSITIONS, classes=POSITIONAL_CLASSES):
    """
    Cuts the day-major positional table into one (X_pos, y_pos) pair per
    position. The positional meta-learner is one binary classifier per slot
    (the same separation the special-column games get with their own
    special_model): "is the first digit a 7" and "is the last digit a 7" are
    different questions with different base-model evidence, and a single
    pooled classifier could not tell the slots apart from the features alone.
    """
    n_features = X.shape[1]
    n_days = len(y) // (positions * classes)
    X_days = X.reshape(n_days, positions, classes, n_features)
    y_days = y.reshape(n_days, positions, classes)
    return [(X_days[:, pos].reshape(-1, n_features), y_days[:, pos].reshape(-1)) for pos in range(positions)]


def fit_position_models(X, y, fit_func, positions=PICK3_POSITIONS, classes=POSITIONAL_CLASSES):
    """One fitted fit_func(X_pos, y_pos) per position, in position order."""
    return [fit_func(X_pos, y_pos) for X_pos, y_pos in split_positional_table(X, y, positions, classes)]


def positional_argmax_tickets(position_models, X, positions=PICK3_POSITIONS, classes=POSITIONAL_CLASSES):
    """
    The ticket a positional artifact actually plays, per day of the given
    table: each position's classifier scores its 10 digits and the slot takes
    the argmax. np.argmax returns the FIRST maximum, so ties resolve to the
    lowest digit deterministically - the same rule the serving side follows,
    so a profit measured here is the profit of the ticket that gets played.
    Digits stay in position order, unsorted, and may repeat (a [4, 4, 7]
    Pick3 ticket or a [1, 1, 8, 1, 1, 3] Joker+ ticket is a legitimate
    play). Returns an (n_days, positions) array.
    """
    n_features = X.shape[1]
    n_days = len(X) // (positions * classes)
    X_days = X.reshape(n_days, positions, classes, n_features)
    tickets = np.zeros((n_days, positions), dtype=int)
    for pos, model in enumerate(position_models):
        proba = model.predict_proba(X_days[:, pos].reshape(-1, n_features))[:, 1].reshape(n_days, classes)
        tickets[:, pos] = np.argmax(proba, axis=1)
    return tickets


def evaluate_positional_holdout(position_models, X_test, actual_ordered, positions=PICK3_POSITIONS,
                                classes=POSITIONAL_CLASSES, game="pick3"):
    """
    Scores fitted position models on a held-out positional table against the
    drawn-order results of the same days. Returns (mean profit per day of the
    argmax ticket under the game's real payout table - see positional_profit,
    Joker+ digits-only - per-position top-1 accuracy list, the tickets).
    Profit is the research metric that matters (README: profit per bet where
    a payout table exists); accuracy is the diagnostic - chance is 0.1 per
    slot - and doubles as HyperoptQuantum's smooth tie-breaker, since the
    ticket profit sits at -stake on most days (-4 for Pick3, -1.50 for Joker+)
    with rare large spikes and would otherwise tie almost every trial. Only
    the leading `positions` values of each actual_ordered row are digit
    slots (Joker+ appends the zodiac code as a 7th value).
    """
    tickets = positional_argmax_tickets(position_models, X_test, positions, classes)
    actual = np.array([[int(digit) for digit in day[:positions]] for day in actual_ordered], dtype=int).reshape(-1, positions)

    accuracies = [float(np.mean(tickets[:, pos] == actual[:, pos])) for pos in range(positions)]
    profits = [positional_profit(game, ticket.tolist(), day.tolist()) for ticket, day in zip(tickets, actual)]
    return float(np.mean(profits)), accuracies, tickets


def determine_special_range(dataPath, special_column_count):
    """
    Euromillions/EuroDreams/VikingLotto special columns (star numbers, dream
    number, super viking) don't have a hardcoded range anywhere in the repo -
    every model just works with whatever values occur in the data. Derive it
    empirically here so the meta-learner's special-column feature grid
    (range(special_min, special_max + 1)) covers the real range instead of
    guessing.

    Joker+'s special column is the zodiac sign as its 0..11 code (see
    Helpers.encode_zodiac) - a fixed 12-entry codebook, not an observed
    numeric range - so it is read from Helpers.SPECIAL_UNIQUE_LABELS, the
    same label set every base model's special-only score pass is scored
    over. An empirical min/max would give the identical 0..11 on the full
    history (verified), but a truncated data window missing a sign would
    silently shrink the grid the served special scores are matched against.
    """
    if helpers.is_jokerplus(dataPath):
        labels = helpers.get_unique_labels(dataPath, special=True)
        return int(np.min(labels)), int(np.max(labels))
    _, _, _, _, _, numbers, _, _ = helpers.load_data(dataPath, specialColumnCount=special_column_count)
    return int(numbers.min()), int(numbers.max())


def fit_logistic_regression(X, y):
    """
    The logistic meta-learner, standardized (21 Dec 2026): a StandardScaler fitted on the given (training) rows,
    then LogisticRegression(class_weight="balanced"). The base models' scores differ in scale by five orders of
    magnitude (PoissonMarkov's column std about 250, Chronos' 0.0026), and the default L2 penalty kept a column at
    Chronos' scale near zero whatever it carried: the served lotto artifact gave Chronos an effective weight of 0.0001
    against Markov's 0.05. The scaler travels inside the pickled model, so serving (predict_proba) is unchanged, and
    an older artifact - a bare LogisticRegression - still loads and serves as it is.
    """
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
    model.fit(X, y)
    return model


def logistic_step(model):
    """The LogisticRegression of a logistic meta-learner: the pipeline's last step (21 Dec 2026), or the bare model of an older artifact."""
    return model.steps[-1][1] if isinstance(model, Pipeline) else model


def standardized_weights(model, X):
    """
    A logistic meta-learner's coefficients per standard deviation of its features - what a column contributes,
    comparable across columns of any scale. The pipeline's coefficients already are (its scaler is fitted on the
    training rows); a bare older model's are multiplied by the column std of X.
    """
    coef = np.asarray(logistic_step(model).coef_, dtype=float).ravel()
    if isinstance(model, Pipeline):
        return coef
    return coef * np.asarray(X, dtype=float).std(axis=0)


def fit_gradient_boosting(X, y):
    """
    The "lens diversity" companion to fit_logistic_regression (see README's
    Ideas section) - a tree-based classifier sees nonlinear interactions
    between base models' scores a linear model can't, so its errors won't
    necessarily correlate with LogisticRegression's. GradientBoostingClassifier
    has no built-in class_weight, so class balance is applied via sample_weight
    instead, to match fit_logistic_regression's class_weight="balanced".
    """
    model = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.1)
    model.fit(X, y, sample_weight=compute_sample_weight(class_weight="balanced", y=y))
    return model


def fit_meta_model(results, model_names, min_number, max_number, scores_suffix, actual_key, label, fit_func,
                   draw_size=None):
    """
    Splits results into a walk-forward holdout (last 20% of days - Backtester
    preserves day order via pool.imap, not imap_unordered, so this is a
    genuine train-before/test-after split), fits+reports on that split for an
    honest sanity check, then refits on the full window before returning -
    standard practice once you're ready to persist, not a leakage shortcut.

    Returns (meta_model, metrics): the calibration and ranking report of the
    holdout (src/Calibration.py - Brier, log-loss, AUC, reliability bins and
    the top-draw_size hits per day the History page ranks on), None when the
    holdout is too small or single-class. The report is persisted in the
    artifact and in meta_learner_metrics.json, so a week's number can be read
    against last week's instead of scrolling a log for an accuracy line.
    """
    split_index = int(len(results) * 0.8)
    train_rows, test_rows = results[:split_index], results[split_index:]

    X_train, y_train = build_training_table(train_rows, model_names, min_number, max_number, scores_suffix, actual_key)
    X_test, y_test = build_training_table(test_rows, model_names, min_number, max_number, scores_suffix, actual_key)

    meta_model = fit_func(X_train, y_train)

    metrics = None
    if len(test_rows) > 0 and len(set(y_test.tolist())) > 1:
        y_proba = meta_model.predict_proba(X_test)[:, 1]
        metrics = calibration_report(y_test, y_proba, block=max_number - min_number + 1, draw_size=draw_size)
        metrics.update({"train_days": len(train_rows), "test_days": len(test_rows),
                        "accuracy": round(float(accuracy_score(y_test, meta_model.predict(X_test))), 4)})
        print(describe_calibration(metrics, f"{label}: held-out ({len(train_rows)} train / {len(test_rows)} test days)"))
    else:
        print(f"{label}: not enough held-out days/classes to report calibration "
              f"(train_days={len(train_rows)}, test_days={len(test_rows)})")

    X_full, y_full = build_training_table(results, model_names, min_number, max_number, scores_suffix, actual_key)
    meta_model = fit_func(X_full, y_full)

    return meta_model, metrics


def score_rows_with(meta_model, rows, model_names, min_number, max_number, scores_suffix, actual_key, draw_size=None):
    """The calibration report of a fitted model on other rows (the lockbox)."""
    X, y = build_training_table(rows, model_names, min_number, max_number, scores_suffix, actual_key)
    if len(y) == 0 or len(set(y.tolist())) < 2:
        return None
    report = calibration_report(y, meta_model.predict_proba(X)[:, 1], block=max_number - min_number + 1, draw_size=draw_size)
    report["days"] = len(rows)
    return report


def fit_positional_meta_model(results, model_names, label, fit_func, positions=PICK3_POSITIONS,
                              classes=POSITIONAL_CLASSES, game="pick3"):
    """
    Positional-game counterpart of fit_meta_model, same protocol:
    chronological 80/20 day split for an honest walk-forward sanity check
    (per-position top-1 accuracy against the 0.1 chance level, and the
    real-payout profit per day of the argmax ticket - the number the README
    actually cares about; Joker+ digits-only, see positional_profit), then a
    refit of every position on the full window before returning, because the
    persisted artifact should have seen every day. Returns [m0, ..., m(p-1)],
    one classifier per position, in position order.
    """
    split_index = int(len(results) * 0.8)
    train_rows, test_rows = results[:split_index], results[split_index:]

    metrics = None
    if len(train_rows) > 0 and len(test_rows) > 0:
        X_train, y_train = build_positional_training_table(train_rows, model_names, positions, classes)
        X_test, _ = build_positional_training_table(test_rows, model_names, positions, classes)

        position_models = fit_position_models(X_train, y_train, fit_func, positions, classes)
        mean_profit, accuracies, _ = evaluate_positional_holdout(
            position_models, X_test, [row["actual_ordered"] for row in test_rows], positions, classes, game)
        metrics = positional_metrics(mean_profit, accuracies, len(train_rows), len(test_rows))

        accuracy_text = " ".join(f"pos{pos}={accuracy:.3f}" for pos, accuracy in enumerate(accuracies))
        print(f"{label}: held-out per-position top-1 accuracy {accuracy_text} (chance 0.1) "
              f"argmax-ticket profit/day={mean_profit:.2f} EUR "
              f"(train_days={len(train_rows)}, test_days={len(test_rows)})")
    else:
        print(f"{label}: not enough held-out days to report positional accuracy/profit "
              f"(train_days={len(train_rows)}, test_days={len(test_rows)})")

    X_full, y_full = build_positional_training_table(results, model_names, positions, classes)
    return fit_position_models(X_full, y_full, fit_func, positions, classes), metrics


def positional_metrics(mean_profit, accuracies, train_days, test_days):
    """The positional games' held-out report, JSON-safe (per-slot top-1 vs chance 0.1, argmax-ticket profit)."""
    return {"per_position_top1": [round(float(a), 4) for a in accuracies], "chance_top1": 0.1,
            "mean_top1": round(float(np.mean(accuracies)), 4) if len(accuracies) else None,
            "argmax_profit_per_day": round(float(mean_profit), 4),
            "train_days": int(train_days), "test_days": int(test_days)}


# The backtest with collect_scores=True is the most expensive stage of the
# weekly pipeline (XGBoost genuinely retrains per day), and HyperoptQuantum.py
# runs the identical collection minutes before this script does in
# runHyperopt.sh. These helpers let whichever script collects first persist
# the table so the other reuses it instead of recomputing bit-identical rows
# (Backtester reseeds per (day index, model), so same data + same base params
# = same table).
#
# Validity is deliberately strict - all three must match, else recollect:
# - total_rows: any new draw shifts every per-day seed, so a single fresh
#   draw invalidates the cache (bounds staleness to same-data runs);
# - days: the cache must cover at least the requested window (the newest
#   days are a suffix slice);
# - base params: the subset of bestParams the base models are built from
#   (ModelFactory.build_models reads only markov*/poisson*/laplace*/xgBoost*
#   keys - and garch*/regimeHmm* for the market rows;
#   keys; quantum/meta/subset keys merged later in the pipeline don't touch
#   the base-model scores, so they must NOT invalidate the cache;
#   "foundation" covers foundationContext, which decides how much history
#   the foundation models are shown and therefore what their column holds).
BASE_PARAM_PREFIXES = ("markov", "poisson", "laplace", "xgBoost", "foundation", "garch", "regimeHmm")

# The cached tables' format: a table written under another one is recollected, whatever else matches. 2 (13 Oct
# 2026): HyperoptQuantum's builder gained the history floor below (it started at row 6 of eurodreams' and
# vikinglotto's 306 draws, where the XGBoost column was a constant 1/K), the XGBoost min_child_weight cap and
# eurodreams' 1-40 boosting labels. The cache otherwise checks only rows, days, model names and served params.
# 3 (21 Dec 2026): the code that writes the base models' columns changed without a parameter changing - the scores of
# MarkovBayesian, MarkovBayesianEnhanced, Hybrid, Markov and PoissonMarkov (score_numbers), LaplaceMonteCarlo
# (score_positions) were corrected after the code audit of 20 Dec 2026 - so a table collected before is the table of
# other base models. Every reader refuses it: the trainer and HyperoptQuantum.py recollect, the feature control (which
# never collects) skips the game until the chain has written a new one. (The quantum rows' ranking is not in the
# table: HyperoptQuantum.py scores its trials on the table in memory, every run.)
# 4 (22 Dec 2026): the Markov, MarkovMonteCarlo and PoissonMarkov columns changed again on the set games - their
# score_numbers is a per-number mass (the sorted-column tilt was removed), no longer votes out of sampled tickets -
# so a format-3 table written between the two changes holds the old scale.
# 5 (23 Dec 2026): columns changed again under format 4, without a parameter the cache compares changing - the
# foundation rows' score_positions and score_numbers (the forecast is read per label, no longer as the ordinal
# median: src/FoundationModel.py), PoissonMonteCarlo's (window shares in place of simulated counts, and the window of
# poissonMonteCarloNumberOfRecentDraws in place of 100) and PoissonMarkov's (the normalised blend), and what a key the
# file does not hold falls back to (src/ModelFactory.STATISTICAL_DEFAULTS). Production's code was at format 3 and its
# tables at 2 on 23 Dec, but format 4 is in a commit of 22 Dec from before these changes: a checkout that ran it has
# format-4 tables with the old columns.
# 6 (28 Dec 2026): columns changed under format 5 without a parameter changing - LaplaceMonteCarlo's score_numbers (the
# exact expectation in place of one simulation), Markov's score_positions (the pair term over ordered pairs: the games
# served with a pair weight) and MarkovMonteCarlo's (votes per 1,000 tickets whatever the number simulated). An artifact
# of before keeps serving until its game is trained again: every column kept its unit (Laplace still sums to 900 a
# position, the votes to 1,000 a ticket place, a slot's scores are normalised), so nothing is read on another scale.
META_TABLE_FORMAT = 6

# The label ranges a table's columns were collected under (2026-12-22). The base models take the game's label range
# from Helpers - get_unique_labels for the main numbers (the support of the Bayesian rows' Dirichlet prior, the keys
# of the positional score tables), special_rule_labels for the special columns - and such a range can change without
# a parameter changing: EuroDreams' main labels were 1-50 until 2026-12-22 and are 1-40 since (Helpers
# .MAIN_NUMBER_RANGES), which moves the MarkovBayesian, MarkovBayesianEnhanced and Hybrid columns. The writers stamp
# the ranges on the table ("label_ranges") and every reader refuses a table stamped with other ranges than the game
# has now, with one line that says so. A table without a stamp was written before 2026-12-22 and is read as stamped
# with the ranges of that day (UNSTAMPED_LABEL_RANGES over today's): the EuroDreams table is refused once, every other
# game's table is read as before. Decision 2026-12-22: a stamp and not a format number, so that the next change of a
# range refuses that game's table without anyone raising a number, and the other games keep theirs.
UNSTAMPED_LABEL_RANGES = {"eurodreams": {"main": [1, 50]}}


def table_label_ranges(dataset_name):
    """{"main": [lowest, highest], "special": [lowest, highest] or None}: the label ranges the game's base models read today."""
    span = lambda labels: [int(np.min(labels)), int(np.max(labels))]
    game = helpers.game_of(dataset_name) or str(dataset_name)
    special = span(helpers.special_rule_labels(game)) if game in helpers.SPECIAL_COLUMN_COUNTS else None
    return {"main": span(helpers.get_unique_labels(game)), "special": special}


def _ranges_text(ranges):
    """'main 1-40, special 1-5' of a label_ranges stamp, for a printed line; '?' where the stamp does not hold a range."""
    pair = lambda value: "{}-{}".format(*value) if isinstance(value, (list, tuple)) and len(value) == 2 else "?"
    return f"main {pair(ranges.get('main'))}" + (f", special {pair(ranges['special'])}" if ranges.get("special") is not None else "")


def stored_label_ranges(cache, dataset_name):
    """The label ranges a cached table was collected under: its stamp, or those of a table written before the stamp existed."""
    stamp = cache.get("label_ranges")
    if isinstance(stamp, dict):
        return stamp
    return {**table_label_ranges(dataset_name), **UNSTAMPED_LABEL_RANGES.get(helpers.game_of(dataset_name), {})}


def meta_table_history_floor(total_rows):
    """The oldest row a table may start at: 100 draws of history, or half the history of a game shorter than 200."""
    return min(100, total_rows // 2)


def meta_table_start_index(total_rows, days_back):
    """Where a table of the newest days_back days starts, never below the history floor (the trainer and the quantum tuner alike)."""
    return max(meta_table_history_floor(total_rows), total_rows - days_back)


def base_param_subset(bestParams):
    return {k: v for k, v in (bestParams or {}).items() if k.startswith(BASE_PARAM_PREFIXES)}


def meta_table_kind(dataset_name):
    """
    Which table a game's cache holds. Positional games' rows (Pick3, Joker+ -
    Helpers.is_positional_game) carry the per-slot "_position_scores" lists
    and are built with positional (is_positional=True) base models, so they live
    under their own per-game filename (meta_position_table_<game>.joblib) and
    can never be mistaken for - or overwrite - a flat per-number score table.
    """
    return "position" if helpers.is_positional_game(dataset_name) else "score"


def meta_table_cache_path(path, dataset_name, table_kind="score"):
    cacheDir = os.path.join(path, "data", "hyperOptCache")
    os.makedirs(cacheDir, exist_ok=True)
    return os.path.join(cacheDir, f"meta_{table_kind}_table_{dataset_name}.joblib")


# The dates a table is collected on (20 Dec 2026). A row carries "index", its position in the loader's history at
# collection time, and the readers date it by that position in the history AS LOADED NOW (src/Lockbox.split_rows).
# That holds only while draws are appended: on 20 Dec 2026 eight draws were inserted in the middle of the histories
# (the 31 December draws of 2024 and 2025), every cached row after one was dated a draw early, and one lockbox draw
# entered the feature control's fits. Since then the writers store the ISO day of every draw of the history the table
# was collected on ("history_dates", total_rows of them: a row's date is history_dates[its index]), and the readers
# that are given the current history's dates hold the two against each other:
# - the strict readers (the trainer, the quantum tuner) also refuse a table whose history differs from the current
#   one at an equal number of draws (one draw removed and one added passed the count);
# - the tolerant reader (the feature control) places every row in the current history BY DATE before anything dates
#   it by position, counts the draws inserted before the table's newest row in its tolerance together with the
#   appended ones (the rows after an inserted draw were fitted without it, and the table has no row for it: the same
#   staleness, so the tolerance stays the difference in draws it always was), and refuses a table whose history holds
#   a date the current history lacks - a removed or re-dated draw makes it the table of another history.
# The format number is not raised: a table without dates is read exactly as before, by position, and the tolerant
# reader says so in one line.
#
# The draws a table is collected on (2027-01-02). The dates say WHEN the history's draws fell, not WHAT was drawn: two
# histories on one calendar - a planted one and its fair twin (src/PlantedControl dates every history back from the
# same day), a shuffled control (src/ControlHistories keeps the real dates) - passed every check above, and the second
# one's trainer, quantum tuner and feature control were handed the first one's table, whose rows hold the first one's
# draws and the base rows' scores on them. Since that day the writers also store one short digest per draw
# ("history_draws", total_rows of them, history_draw_digests below) and a reader that hands in the digests of the
# history as loaded now (`draws`) gets a table only when every draw the table was collected on is the draw the data
# file holds in that place; a table without digests is then refused as well (it cannot be held against anything).
# Why this form:
# - per draw, not one hash of the whole history: the tolerant reader accepts a table that is some draws behind, and
#   one that had a draw inserted since, so it needs to hold each collected draw against the draw now in its place
#   (by date when both sides are dated, else by position); one hash would refuse every such table.
# - of the rows as the loader returns them with every column (main numbers and specials), not of the files' bytes
#   (src/BacktestPin.fingerprint): the table is made from what the loader returns (its era start, its codes), a year
#   file rewritten with the same draws keeps its table, and the file hash up to a date changes with an inserted draw.
# - exact for the purpose and cheap: 8 bytes of blake2b per draw (two different draws share one with a chance of
#   1 in 2^64), one more read of the data folder per game and run, 16 characters a draw in the table.
# The format number is not raised: a reader that hands in no draws (draws=None) reads a table exactly as before.
def history_draw_digests(dataPath, total_rows):
    """
    One digest per draw of the history at dataPath, in the loader's order: the whole row, special columns included.
    [] when the folder cannot be loaded or does not give total_rows draws - the caller's history is then not the one
    read here, and an empty list is a fingerprint no table is reused on and none is stored with. The loader's own
    lines are not printed a second time: the caller's load has said them.
    """
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            rows = helpers.load_data(dataPath)[5]
        if len(rows) != total_rows:
            # said once per call (2027-01-02): without this line a game whose table is saved without digests every
            # week, and skipped by the feature control every Sunday, would leave no reason in the log
            print(f"{dataPath}: the draws read for the table's digests are {len(rows)}, the history has {total_rows} - no digests")
            return []
        return [hashlib.blake2b(np.ascontiguousarray(row, dtype=np.int64).tobytes(), digest_size=8).hexdigest() for row in rows]
    except Exception as error:
        print(f"{dataPath}: the draws could not be read for the table's digests ({type(error).__name__}: {error}) - no digests")
        return []


def save_meta_score_table(path, dataset_name, results, model_names, days_back, total_rows, bestParams, table_kind="score",
                          dates=None, draws=None):
    try:
        table = {
            "results": results,
            "model_names": model_names,
            "days": days_back,
            "total_rows": total_rows,
            "base_params": base_param_subset(bestParams),
            "format": META_TABLE_FORMAT,
            "label_ranges": table_label_ranges(dataset_name),
        }
        if dates is not None:
            days = iso_days(dates)
            if days is not None and len(days) == total_rows:
                table["history_dates"] = days
            else:
                print(f"{dataset_name}: the {table_kind} table is saved without dates (the history's dates do not cover its "
                      f"{total_rows} draws) - its rows will be dated by position")
        if draws is not None:
            if isinstance(draws, list) and len(draws) == total_rows:
                table["history_draws"] = list(draws)
            else:
                print(f"{dataset_name}: the {table_kind} table is saved without the digests of its draws (they do not cover its "
                      f"{total_rows} draws) - it will be collected again at the next run")
        joblib.dump(table, meta_table_cache_path(path, dataset_name, table_kind))
    except Exception as e:
        print(f"Could not persist the {dataset_name} {table_kind}-table cache (continuing): {e}")


def _days_text(days, most=4):
    """The dates of a printed line, comma-separated: at most `most` of them, then how many more."""
    shown = ", ".join(days[:most])
    return shown + (f" and {len(days) - most} more" if len(days) > most else "")


def load_meta_score_table(path, dataset_name, days_back, total_rows, bestParams, table_kind="score",
                          model_names=None, tolerate_rows=0, dates=None, placement=None, draws=None):
    """
    Returns (results, model_names) sliced to the newest days_back days, or None.

    The cache is strict for the trainer and the tuner (a draw appended since
    it was collected means recollecting). `tolerate_rows` lets a reader that
    does not train - IrrelevantFeatureControl.py on Sunday, a day after the
    chain collected the table - accept a table that is at most that many
    draws behind the data file; the shortfall is printed so it is on record.

    `dates` (20 Dec 2026) are the loader's dates of the history as loaded
    now, total_rows of them. With them and a table that stores its own (see
    above save_meta_score_table) the strict readers refuse a table collected
    on another history of the same length, and the tolerant reader returns
    COPIES of the rows with "index" set to the position of each row's date in
    the current history, so that Lockbox.split_rows dates them right whatever
    was inserted since. `placement` is a dict the tolerant reader fills for
    its caller's record: "dated_by" ("date" or "position"), and for "date"
    the ISO days "appended" after the table's newest row and "inserted"
    before it.

    `draws` (2027-01-02) are the digests of the history as loaded now
    (history_draw_digests, total_rows of them). With them a table is returned
    only when every draw it was collected on is the draw the data file holds
    in that place - by date for the tolerant reader of a dated table, else by
    position - and a table that stores no digests is refused. None: the
    reader holds no draws, and nothing about them is checked.
    """
    cachePath = meta_table_cache_path(path, dataset_name, table_kind)
    if not os.path.exists(cachePath):
        return None
    try:
        cache = joblib.load(cachePath)
    except Exception:
        return None
    behind = total_rows - int(cache.get("total_rows") or 0)
    tolerant = int(tolerate_rows or 0) > 0

    # the table's history and the current one as ISO days, when both are known in full (else: by position, as before)
    collected = cache.get("history_dates")
    current = iso_days(dates) if dates is not None else None
    dated = (isinstance(collected, list) and len(collected) == int(cache.get("total_rows") or 0)
             and current is not None and len(current) == total_rows)
    placed = appended = inserted = None
    if dated and tolerant:
        placed = place_history(collected, current)
        if placed["missing"] is not None:
            print(f"{dataset_name}: the cached score table was collected on a history with a draw of {placed['missing']}, which the "
                  f"data file no longer holds (removed or re-dated) - not the table of this history, not used")
            return None
        if placed["duplicate"] is not None:
            print(f"{dataset_name}: two draws carry the date {placed['duplicate']}, so the cached score table's rows cannot be matched "
                  f"to the data file by date - not used")
            return None
        try:
            row_indexes = [row["index"] for row in cache.get("results") or []]
            newest_day = collected[max(row_indexes)]
            if not all(isinstance(index, int) and 0 <= index < len(collected) for index in row_indexes):
                raise IndexError
        except (AttributeError, KeyError, TypeError, ValueError, IndexError):
            print(f"{dataset_name}: the cached score table has no rows, or a row without a place in the history it was collected on - "
                  f"not used")
            return None
        # the history's beginning unchanged: whatever is new was appended; else the new draws lie on either side of
        # the table's newest row (no date occurs twice there, place_history saw to that)
        appended = [day for day in placed["added"] if placed["prefix"] or day > newest_day]
        inserted = [day for day in placed["added"] if not placed["prefix"] and day < newest_day]

    if behind != 0 and not (0 < behind <= int(tolerate_rows or 0)):
        if placed is not None:
            print(f"{dataset_name}: the cached score table is {behind} draw(s) behind the data file ({len(appended)} appended after its "
                  f"newest row, {len(inserted)} inserted before it) - more than the tolerance of {tolerate_rows}, not used")
        return None
    if dated and not tolerant and collected != current:
        differs = next(i for i, (was, now) in enumerate(zip(collected, current)) if was != now)
        print(f"{dataset_name}: the cached score table was collected on another history of the same {total_rows} draws (row "
              f"{differs} of the history was {collected[differs]}, it is {current[differs]} now) - not reused")
        return None
    # the draws themselves (2027-01-02, see above save_meta_score_table): after the count and the dates, so that the
    # table holds no more draws than the data file and the placed positions are known
    if draws is not None:
        count = int(cache.get("total_rows") or 0)
        stored = cache.get("history_draws")
        verdict = "not used" if tolerant else "not reused"
        if not (isinstance(draws, list) and len(draws) == total_rows):
            print(f"{dataset_name}: the draws of the data file could not be read as its {total_rows} draws, so the cached "
                  f"{table_kind} table cannot be held against them - {verdict}")
            return None
        if not (isinstance(stored, list) and len(stored) == count):
            print(f"{dataset_name}: the cached {table_kind} table does not say which draws it was collected on (the writers "
                  f"store that since 2 Jan 2027) - {verdict}")
            return None
        now_at = placed["positions"] if placed is not None else range(count)
        differs = next((index for index, at in enumerate(now_at) if stored[index] != draws[at]), None)
        if differs is not None:
            day = collected[differs] if isinstance(collected, list) and differs < len(collected) else None
            print(f"{dataset_name}: the cached {table_kind} table was collected on other draws than the data file holds (draw "
                  f"{differs} of its history{f', {day},' if day else ''} is another draw now) - the table of another "
                  f"history, {verdict}")
            return None
    if cache.get("days", 0) < days_back or len(cache.get("results") or []) == 0:
        return None
    # The base-model SET, not just their parameters: a table collected before
    # a foundation model was added (or on a machine where its libraries are
    # missing) has no column for it, and training on it would silently drop
    # the new feature instead of collecting it.
    if model_names is not None and list(cache.get("model_names") or []) != list(model_names):
        return None
    if cache.get("base_params") != base_param_subset(bestParams):
        return None
    if cache.get("format") != META_TABLE_FORMAT:
        return None
    # the label ranges the columns were collected under (2026-12-22, see UNSTAMPED_LABEL_RANGES)
    collected_ranges, ranges = stored_label_ranges(cache, dataset_name), table_label_ranges(dataset_name)
    if collected_ranges != ranges:
        print(f"{dataset_name}: the cached {table_kind} table was collected under other label ranges ({_ranges_text(collected_ranges)}; "
              f"the game's are {_ranges_text(ranges)}) - the table of other base models, not used")
        return None
    results = cache["results"]
    # a table that starts below the history floor (an old builder's) is recollected; the floor, not the full start
    # index, so a reader asking for fewer days than the table holds still reuses it
    try:
        if int(results[0].get("index", 0)) < meta_table_history_floor(int(cache.get("total_rows") or 0)):
            return None
    except (AttributeError, TypeError, ValueError):
        return None
    if placed is not None:
        # after the floor, which is about the positions at collection time: from here a row's index is its place in
        # the history as loaded now
        results = [{**row, "index": placed["positions"][row["index"]]} for row in results]
    sliced = results[-min(len(results), days_back):] if days_back else results
    # "accepted" only once every check has passed (20 Dec 2026): printed before the days, model set, parameter, format
    # and floor checks it left "accepted" in the log of a table that was then refused
    if behind and placed is not None:
        print(f"{dataset_name}: the cached score table is {behind} draw(s) behind the data file - {len(appended)} appended after its "
              f"newest row, {len(inserted)} inserted before it"
              + (f" ({_days_text(inserted)}; its rows are matched to the data file by date)" if inserted else "")
              + f" - accepted (tolerance {tolerate_rows})")
    elif behind:
        print(f"{dataset_name}: the cached score table is {behind} draw(s) behind the data file - accepted "
              f"(tolerance {tolerate_rows})")
    print(f"{dataset_name}: reusing the cached base-model score table "
          f"({len(sliced)} of {len(results)} cached days) - skipping the backtest")
    if tolerant and not dated:
        why = ("the table carries no dates (the writers store them since 20 Dec 2026)" if not isinstance(collected, list)
               else "the table's dates or the data file's are incomplete")
        print(f"{dataset_name}: {why} - its rows are dated by their position in the data file")
    if placement is not None:
        # a dated table that reaches this line strict was collected on this very history: nothing appended or inserted
        placement.clear()
        placement.update({"dated_by": "date", "appended": list(appended or []), "inserted": list(inserted or [])} if dated
                         else {"dated_by": "position"})
    return sliced, cache["model_names"]


VARIANT_KEYS = ("logistic", "gradient_boosting", "quantum_kernel", "quantum_vqc", "classical_svm")


def meta_learner_variants(dataset_name, bestParams):
    """
    The meta-learner variants a game trains, resolved from its bestParams:
    (fit_func, artifact filename, label, resolved params, key). One list for
    the trainer and for IrrelevantFeatureControl.py, so the control tests
    exactly the models that are served, with the parameters they are served
    with. Keys are VARIANT_KEYS.
    """
    # "Lens diversity" (see README's Ideas section): a second, independently
    # trained model class per game, added as its own MetaLearnerV2 Model row
    # in Predictor.py rather than replacing MetaLearner Model - both get
    # tracked side by side.
    variants = [
        (fit_logistic_regression, "meta_learner.joblib", dataset_name, {}, "logistic"),
        (fit_gradient_boosting, "meta_learner_v2.joblib", f"{dataset_name} (v2)", {}, "gradient_boosting"),
    ]

    # Quantum meta-learners (README's quantum research track): two more
    # lenses over the exact same training table - a quantum-kernel SVC and a
    # variational quantum circuit (see src/QuantumModels.py) - each its own
    # independently tracked Predictor row, never a replacement for the
    # classical rows. Appended to the SAME variants list so the expensive
    # backtest above still runs exactly once and every variant (special-column
    # models included, via the shared fit_meta_model path) fits from the one
    # shared `results`. The README suggested opt-in (default false) back when
    # it assumed a heavy quantum-framework simulation; the numpy 4-qubit
    # statevector implementation trains in minutes, so the flags default ON
    # and exist as an off-switch instead. Hyperparameters are resolved from
    # bestParams_<game>.json here (falling back to src/QuantumModels.py's
    # documented defaults) and bound with functools.partial because
    # fit_meta_model only ever calls fit_func(X, y); the resolved dict also
    # goes into the artifact so a saved model documents what trained it.
    if bestParams.get("useQuantumMetaLearner", True):
        quantum_kernel_params = {
            "quantumKernel_nQubits": bestParams.get("quantumKernel_nQubits", 4),
            "quantumKernel_encodingLayers": bestParams.get("quantumKernel_encodingLayers", 2),
            "quantumKernel_encodingScale": bestParams.get("quantumKernel_encodingScale", ENCODING_SCALE_DEFAULT),
            "quantumKernel_C": bestParams.get("quantumKernel_C", 1.0),
            "quantumKernel_maxTrainSamples": bestParams.get("quantumKernel_maxTrainSamples", 2000),
        }
        variants.append((
            functools.partial(fit_quantum_kernel, params=quantum_kernel_params),
            "quantum_meta_learner.joblib", f"{dataset_name} (quantum kernel)",
            quantum_kernel_params, "quantum_kernel",
        ))

    if bestParams.get("useQuantumVqcMetaLearner", True):
        quantum_vqc_params = {
            "quantumVqc_nQubits": bestParams.get("quantumVqc_nQubits", 4),
            "quantumVqc_numLayers": bestParams.get("quantumVqc_numLayers", 2),
            "quantumVqc_encodingScale": bestParams.get("quantumVqc_encodingScale", ENCODING_SCALE_DEFAULT),
            "quantumVqc_learningRate": bestParams.get("quantumVqc_learningRate", 0.05),
            "quantumVqc_epochs": bestParams.get("quantumVqc_epochs", 80),
            "quantumVqc_batchSize": bestParams.get("quantumVqc_batchSize", 128),
        }
        variants.append((
            functools.partial(fit_quantum_vqc, params=quantum_vqc_params),
            "quantum_vqc_meta_learner.joblib", f"{dataset_name} (quantum vqc)",
            quantum_vqc_params, "quantum_vqc",
        ))

    # The quantum kernel's classical control (README Q1: "compare with ...
    # classical-kernel SVM"): the same scaler and PCA to the same width, the
    # same class-balanced sample cap, the same calibrated SVC - only the
    # kernel differs (RBF instead of state overlap). Its own tracked row, so
    # the comparison is made by the History page over months rather than by
    # a printed line once; the metrics file below records both every week.
    if bestParams.get("useClassicalSvmMetaLearner", True):
        classical_svm_params = {
            "classicalSvm_nFeatures": bestParams.get("classicalSvm_nFeatures", 4),
            "classicalSvm_gamma": bestParams.get("classicalSvm_gamma", SVM_GAMMA_DEFAULT),
            "classicalSvm_C": bestParams.get("classicalSvm_C", 1.0),
            "classicalSvm_maxTrainSamples": bestParams.get("classicalSvm_maxTrainSamples", 2000),
        }
        variants.append((
            functools.partial(fit_classical_svm, params=classical_svm_params),
            "classical_svm_meta_learner.joblib", f"{dataset_name} (classical svm)",
            classical_svm_params, "classical_svm",
        ))
    return variants


# The fewest table days an out-of-sample copy for KenoSubsetTuning is fitted on (21 Dec 2026): below it no copy is
# written and the row is left out of that step (HyperoptStatistics.KENO_SUBSET_TUNING_DIR).
SUBSET_TUNING_MIN_DAYS = 30


def subset_tuning_rows(results, dates, total_rows, window_days=KENO_SUBSET_TUNING_DAYS):
    """
    (rows, days): the table rows that lie before the newest window_days draws of the history (the window
    KenoSubsetTuning scores), with the ISO day of each. A row whose index or date cannot be read is left out - its
    day could not be held against the window.
    """
    cut = total_rows - int(window_days)
    rows, days = [], []
    for row in results:
        try:
            index = int(row["index"])
        except (KeyError, TypeError, ValueError):
            continue
        day = iso_day(dates[index]) if 0 <= index < len(dates) else None
        if index >= cut or day is None:
            continue
        rows.append(row)
        days.append(day)
    return rows, days


def discard_subset_tuning_copies(path, dataset_name, keep=()):
    """Removes the out-of-sample copies of a game except the filenames in `keep`; returns the removed filenames."""
    folder = os.path.dirname(keno_subset_tuning_artifact_path(path, dataset_name, "x"))
    removed = []
    if os.path.isdir(folder):
        for name in sorted(os.listdir(folder)):
            if name.endswith(".joblib") and name not in keep:
                os.remove(os.path.join(folder, name))
                removed.append(name)
    return removed


def write_subset_tuning_copy(path, dataset_name, game_cfg, results, dates, total_rows, model_names, fit_func,
                             artifact_filename, label, variant_params, versions, lockbox, actual_key="actual",
                             window_days=KENO_SUBSET_TUNING_DAYS):
    """
    The meta row's out-of-sample copy for KenoSubsetTuning (21 Dec 2026): fit_func fitted on the table days before
    the newest window_days draws only (the lockbox days already left `results`), saved in the served artifact's shape
    under data/models/<game>/subset_tuning/ with the ISO days it was fitted on. The served artifact is refitted on
    the whole table, so the subset step ranked its own training days with it. Returns the copy, or None when there are
    too few days or one class only (an older copy of the row is then removed, so the step leaves the row out instead of
    tuning it on another week's fit).
    """
    out = keno_subset_tuning_artifact_path(path, dataset_name, artifact_filename)
    rows, days = subset_tuning_rows(results, dates, total_rows, window_days)
    X, y = build_training_table(rows, model_names, game_cfg["min"], game_cfg["max"], "_scores", actual_key)
    if len(rows) < SUBSET_TUNING_MIN_DAYS or len(set(y.tolist())) < 2:
        if os.path.exists(out):
            os.remove(out)
        print(f"{label}: {len(rows)} table day(s) before the newest {window_days} draws - too few for the subset-tuning copy, "
              f"none written (KenoSubsetTuning leaves the row out)")
        return None
    tuning_copy = {
        "model": fit_func(X, y),
        "feature_names": model_names,
        "min_number": game_cfg["min"],
        "max_number": game_cfg["max"],
        "draw_size": game_cfg["draw_size"],
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "params": variant_params,
        "versions": versions,
        "lockbox": lockbox_json(lockbox),
        "scope": "KenoSubsetTuning: fitted before the newest draws it is scored on",
        "window_days": int(window_days),
        "history_rows": int(total_rows),
        "train_dates": days,
        "trained_through": max(days),
    }
    os.makedirs(os.path.dirname(out), exist_ok=True)
    joblib.dump(tuning_copy, out)
    print(f"{label}: saved the subset-tuning copy ({len(rows)} days through {tuning_copy['trained_through']}, before the newest "
          f"{window_days} draws) to {out}")
    return tuning_copy


CALIBRATION_FLAG_KEYS = ("source", "rows", "positives", "fitted_slope", "inverted", "flat")


def svm_calibration_flags(model=None, special_model=None, position_models=None):
    """
    The kernel SVM rows' calibration flags for meta_learner_metrics.json (21 Dec 2026): what each fitted model's
    calibration() says (src/QuantumModels, the sigmoid its predict_proba applies to the decision values) - its
    source, slice rows and positives, the fitted slope and whether that slope came out inverted or flat (then
    replaced by the floor: the probabilities read as the base rate, the order stays the decision function's).
    {"main": ...} for a flat artifact, {"positions": [...]} one per slot for a positional one, plus "special" for
    the special column's model. None for a variant without calibration() (logistic, boosting, the VQC).
    """
    def flags(fitted):
        reader = getattr(fitted, "calibration", None)
        if not callable(reader):
            return None
        stored = reader() or {}
        out = {}
        for key in CALIBRATION_FLAG_KEYS:
            value = stored.get(key)
            if isinstance(value, (bool, np.bool_)):
                value = bool(value)
            elif isinstance(value, (int, float, np.integer, np.floating)):
                value = float(value) if np.isfinite(value) else None    # json.dump would write NaN, which JSON.parse refuses
                if value is not None and key in ("rows", "positives"):
                    value = int(value)
            elif value is not None:
                value = str(value)
            out[key] = value
        return out

    report = {}
    if position_models is not None:
        slots = [flags(m) for m in position_models]
        if any(slot is not None for slot in slots):
            report["positions"] = slots
    elif model is not None and flags(model) is not None:
        report["main"] = flags(model)
    if special_model is not None and flags(special_model) is not None:
        report["special"] = flags(special_model)
    return report or None


def variant_metrics_entry(artifact_filename, positional, metrics, calibration=None):
    """A variant's entry in meta_learner_metrics.json; "calibration" only for the kernel SVM rows (21 Dec 2026)."""
    entry = {"artifact": artifact_filename, "positional": bool(positional), "metrics": metrics}
    if calibration is not None:
        entry["calibration"] = calibration
    return entry


def train_meta_learner(dataset_name, game_cfg, path, days_back, lockbox_report=False, lockbox=None):
    # Positional games (Pick3: straight/pair payouts per slot; Joker+: prizes
    # on the leading/trailing runs of 6 digits - digits repeat in both) get
    # the positional table/artifact path below instead of the flat per-number
    # one - the flat ranking has no notion of digit order, which is why Pick3
    # used to be skipped here outright. positions = the game's draw_size.
    is_positional = helpers.is_positional_game(dataset_name)
    positions = positional_positions(game_cfg) if is_positional else None
    table_kind = meta_table_kind(dataset_name)

    dataPath = os.path.join(path, "data", "trainingData", dataset_name)
    bestParamsPath = os.path.join(path, f"bestParams_{dataset_name}.json")
    bestParams = {}
    if os.path.exists(bestParamsPath):
        with open(bestParamsPath, "r") as infile:
            bestParams = json.load(infile)
    # The served settings, as Predictor.py serves them (8 Nov 2026): the manual overrides of Admin >
    # Parameters on top of the tuned file, so the meta-learners are trained on the base rows the daily run uses. A
    # manual value of a base row changes base_param_subset, so the cached score table is recollected, not reused.
    bestParams, manualApplied = paramOverrides.apply_for_game(path, dataset_name, bestParams)
    manualRecord = {key: {"value": value, "tuned": tuned} for key, value, tuned in manualApplied}

    specialColumnCount = game_cfg["special_column_count"]

    loader = DataLoader()
    loader.setDataPath(dataPath)
    loader.setGameRange(game_cfg["min"], game_cfg["max"])
    loader.setDrawSize(game_cfg["draw_size"])

    numbers, _, _ = loader.load_numbers(skipLastColumns=game_cfg["skip_last_columns"])
    total_rows = len(numbers)
    if total_rows == 0:
        print(f"No data found for {dataset_name}, skipping.")
        return
    dates = list(getattr(loader, "dates", []))
    # which draws these are, for the cached table (2027-01-02: stored with it, and a table of other draws is refused)
    draws = history_draw_digests(dataPath, total_rows)

    # a game shorter than the window (a week game) keeps a history floor rather than starting at row 0 (8 Oct 2026)
    start_index = meta_table_start_index(total_rows, days_back)

    cached = load_meta_score_table(path, dataset_name, days_back, total_rows, bestParams, table_kind,
                                   model_names=expected_model_names(dataPath, bestParams, is_positional=is_positional, game=dataset_name),
                                   dates=dates, draws=draws)
    if cached is not None:
        results, model_names = cached
    else:
        # Positional base models (ModelFactory.build_models is_positional):
        # unsorted drawn-order tickets, pair-scored Markov, the three set-only
        # models left out - the same configuration Pick3 and Joker+ need.
        models = build_models(dataPath, bestParams, is_positional=is_positional, game=dataset_name)
        model_names = [name for name in BASE_MODEL_NAMES if name in models]

        # Foundation models (Chronos-2, TimesFM-3) cannot run inside the
        # Backtester's forked pool - one warm worker per child would cost
        # gigabytes - so every day they will be asked for is forecast here
        # first and the models then answer from that cache. Must stay before
        # the Backtester is run.
        prepare_foundation_scores(
            models, start_index, total_rows,
            skipLastColumns=game_cfg["skip_last_columns"],
            specialColumnCount=specialColumnCount,
            label=f"{dataset_name}: ")

        backtester = Backtester(loader)
        for name, model in models.items():
            backtester.add_model(name, model)

        print(f"\n{dataset_name}: backtesting {total_rows - start_index} days with {len(models)} base models to collect training data...")
        # Passing the positional game's name is what makes the Backtester
        # call each model's score_positions() and store the per-slot
        # "_position_scores" rows the positional table is built from (and,
        # for a special-column game like Joker+, the "_special_scores" the
        # special_model trains on come from the regular collect_scores path);
        # every other game keeps game=None
        results = backtester.backtest(
            start_index=start_index,
            end_index=total_rows,
            skipLastColumns=game_cfg["skip_last_columns"],
            special_column_count=specialColumnCount,
            include_baselines=False,
            collect_scores=True,
            verbose=True,
            game=dataset_name if is_positional else None
        )
        if results:
            save_meta_score_table(path, dataset_name, results, model_names, days_back, total_rows, bestParams, table_kind,
                                  dates=dates, draws=draws)

    if not results:
        print(f"No backtest rows produced for {dataset_name}, skipping.")
        return

    # The lockbox (src/Lockbox.py, lockbox.json at the root, loaded once in
    # __main__): its days leave the table before any split or fit. They are
    # scored once, on request, with the frozen artifacts below (--lockbox-report).
    results, locked_rows = lockbox_split(results, dates, lockbox)
    if lockbox:
        print(f"{dataset_name}: {describe_lockbox(lockbox)} - {len(locked_rows)} table day(s) withheld from fitting, "
              f"{len(results)} remain")
        if not results:
            print(f"{dataset_name}: nothing left to train on, skipping.")
            return
    metrics_out = {}
    lockbox_out = {}
    versions = package_versions()

    # Special-column games (Euromillions/EuroDreams/VikingLotto) need their
    # main numbers and special column(s) modeled - and scored - completely
    # separately (own range, own labels), the same way every individual
    # model already keeps them separate via Helpers.run_model_with_special_column.
    # A single flat model over the combined range would only ever have been
    # trained on whichever range collect_scores happened to score (see
    # Backtester.py's collect_scores fix) and couldn't produce a
    # correctly-ranged special-column prediction either way.
    main_actual_key = "actual_main" if specialColumnCount > 0 else "actual"

    special_min = special_max = None
    if specialColumnCount > 0:
        special_min, special_max = determine_special_range(dataPath, specialColumnCount)

    modelDir = os.path.join(path, "data", "models", dataset_name)
    os.makedirs(modelDir, exist_ok=True)

    variants = meta_learner_variants(dataset_name, bestParams)
    # KenoSubsetTuning's out-of-sample copies (21 Dec 2026): a flat game without a special column that has a subset
    # step; the copy of a variant no longer trained is removed, so that step does not tune a row that is not served
    subset_copies = dataset_name in KENO_SUBSET_TUNING_GAMES and not is_positional and specialColumnCount == 0
    if subset_copies:
        for gone in discard_subset_tuning_copies(path, dataset_name, keep={variant[1] for variant in variants}):
            print(f"{dataset_name}: removed the subset-tuning copy {gone} (its variant is not trained any more)")

    for fit_func, artifact_filename, label, variant_params, _variant_key in variants:
        # Training metadata (README's persistence requirement): when the
        # artifact was produced, the exact hyperparameters it was fitted
        # with ({} for the two classical variants - theirs are fixed in code
        # above) and the package versions that wrote it. Additive keys only,
        # so Predictor.py's runMetaLearnerVariant serves old and new
        # artifacts unchanged.
        trained_at = datetime.now(timezone.utc).isoformat()

        if is_positional:
            # Same variants, same filenames, but a different artifact
            # shape: one classifier per position (the main/special separation
            # pattern, applied per slot) instead of one flat "model". The
            # "positional" flag is what tells the serving side to build a
            # per-slot digit ticket in drawn order rather than a sorted
            # top-draw_size ranking, so it must never be dropped.
            position_models, metrics = fit_positional_meta_model(
                results, model_names, label, fit_func, positions, POSITIONAL_CLASSES, dataset_name)

            artifact = {
                "positional": True,
                "positions": positions,
                "classes": list(range(POSITIONAL_CLASSES)),
                "position_models": position_models,
                "feature_names": model_names,
                "draw_size": game_cfg["draw_size"],
                "min_number": game_cfg["min"],
                "max_number": game_cfg["max"],
                "trained_at": trained_at,
                "params": variant_params,
                "versions": versions,
            }

            if specialColumnCount > 0:
                # Joker+: the zodiac sign is the game's special column and
                # gets its own flat special_model exactly like the
                # Euromillions stars - fitted on the base models'
                # special-only score pass ("_special_scores" over the codes
                # 0..11, labeled by "actual_special"), the same keys and the
                # same fit_meta_model path the flat artifacts use. Serving
                # shape for Predictor.py: the 6 digit slots come from
                # position_models (argmax digit per slot, drawn order,
                # duplicates kept) and the 7th value is the special_model's
                # argmax over range(special_min_number, special_max_number+1)
                # - i.e. a zodiac CODE, decoded to its name only for display
                # (Helpers.decode_zodiac). The sign is the only part of a
                # Joker+ ticket a player can actually choose.
                special_meta_model, special_metrics = fit_meta_model(
                    results, model_names, special_min, special_max,
                    scores_suffix="_special_scores", actual_key="actual_special",
                    label=f"{label} (special column)", fit_func=fit_func, draw_size=specialColumnCount)

                artifact.update({
                    "special_model": special_meta_model,
                    "special_min_number": special_min,
                    "special_max_number": special_max,
                    "special_draw_size": specialColumnCount,
                    "special_metrics": special_metrics,
                })
                metrics = dict(metrics or {}, special=special_metrics)

            artifact["metrics"] = metrics
            artifact["lockbox"] = lockbox_json(lockbox)
            artifact["manualOverrides"] = manualRecord
            # the kernel SVM rows' calibration flags beside their metrics (21 Dec 2026, svm_calibration_flags)
            metrics_out[label] = variant_metrics_entry(artifact_filename, True, metrics, svm_calibration_flags(
                position_models=position_models, special_model=artifact.get("special_model")))
            if lockbox_report and locked_rows:
                X_lock, _ = build_positional_training_table(locked_rows, model_names, positions, POSITIONAL_CLASSES)
                mean_profit, accuracies, _ = evaluate_positional_holdout(
                    position_models, X_lock, [row["actual_ordered"] for row in locked_rows], positions,
                    POSITIONAL_CLASSES, dataset_name)
                lockbox_out[label] = positional_metrics(mean_profit, accuracies, len(results), len(locked_rows))
                print(f"{label}: LOCKBOX ({len(locked_rows)} days) per-position top-1 "
                      + " ".join(f"pos{pos}={a:.3f}" for pos, a in enumerate(accuracies))
                      + f" argmax-ticket profit/day={mean_profit:.2f} EUR")

            artifact_path = os.path.join(modelDir, artifact_filename)
            joblib.dump(artifact, artifact_path)
            print(f"{label}: saved positional meta-learner to {artifact_path}")
            continue

        meta_model, metrics = fit_meta_model(
            results, model_names, game_cfg["min"], game_cfg["max"],
            scores_suffix="_scores", actual_key=main_actual_key, label=label, fit_func=fit_func,
            draw_size=game_cfg["draw_size"])

        artifact = {
            "model": meta_model,
            "feature_names": model_names,
            "min_number": game_cfg["min"],
            "max_number": game_cfg["max"],
            "draw_size": game_cfg["draw_size"],
            "trained_at": trained_at,
            "params": variant_params,
            "versions": versions,
        }

        if specialColumnCount > 0:
            special_meta_model, special_metrics = fit_meta_model(
                results, model_names, special_min, special_max,
                scores_suffix="_special_scores", actual_key="actual_special",
                label=f"{label} (special column)", fit_func=fit_func, draw_size=specialColumnCount)

            artifact.update({
                "special_model": special_meta_model,
                "special_min_number": special_min,
                "special_max_number": special_max,
                "special_draw_size": specialColumnCount,
                "special_metrics": special_metrics,
            })
            metrics = dict(metrics or {}, special=special_metrics)

        artifact["metrics"] = metrics
        artifact["lockbox"] = lockbox_json(lockbox)
        artifact["manualOverrides"] = manualRecord
        # the kernel SVM rows' calibration flags beside their metrics (21 Dec 2026, svm_calibration_flags)
        metrics_out[label] = variant_metrics_entry(artifact_filename, False, metrics, svm_calibration_flags(
            model=meta_model, special_model=artifact.get("special_model")))
        if lockbox_report and locked_rows:
            report = score_rows_with(meta_model, locked_rows, model_names, game_cfg["min"], game_cfg["max"],
                                     "_scores", main_actual_key, draw_size=game_cfg["draw_size"])
            if specialColumnCount > 0 and report is not None:
                report["special"] = score_rows_with(special_meta_model, locked_rows, model_names, special_min, special_max,
                                                    "_special_scores", "actual_special", draw_size=specialColumnCount)
            lockbox_out[label] = report
            print(describe_calibration(report, f"{label}: LOCKBOX ({len(locked_rows)} days)"))

        artifact_path = os.path.join(modelDir, artifact_filename)
        joblib.dump(artifact, artifact_path)
        print(f"{label}: saved meta-learner to {artifact_path}")
        if subset_copies:
            # after the served artifact is saved: a copy that fails costs the subset step this row, never the serving
            try:
                write_subset_tuning_copy(path, dataset_name, game_cfg, results, dates, total_rows, model_names, fit_func,
                                         artifact_filename, label, variant_params, versions, lockbox, main_actual_key)
            except Exception as e:
                print(f"{label}: the subset-tuning copy failed ({e}) - none kept, KenoSubsetTuning leaves the row out")
                discard_subset_tuning_copies(path, dataset_name, keep={v[1] for v in variants if v[1] != artifact_filename})

    # The numbers next to the artifacts, one file per game: this week's
    # held-out calibration and ranking of every variant, readable against
    # last week's without a log.
    with open(os.path.join(modelDir, "meta_learner_metrics.json"), "w") as handle:
        json.dump({"game": dataset_name, "trained_at": datetime.now(timezone.utc).isoformat(), "days": days_back,
                   "table_days": len(results), "lockbox": lockbox_json(lockbox), "lockbox_days_withheld": len(locked_rows),
                   "manualOverrides": manualRecord, "versions": versions, "variants": metrics_out}, handle, indent=2)
    if lockbox_report:
        if not lockbox:
            print(f"{dataset_name}: --lockbox-report asked, but no lockbox is declared (lockbox.json)")
        elif not locked_rows:
            print(f"{dataset_name}: --lockbox-report: no table day falls inside the {describe_lockbox(lockbox)} "
                  f"(the table covers the newest {days_back} draws)")
        else:
            with open(os.path.join(modelDir, "lockbox_report.json"), "w") as handle:
                json.dump({"game": dataset_name, "evaluated_at": datetime.now(timezone.utc).isoformat(),
                           "lockbox": lockbox_json(lockbox), "lockbox_days": len(locked_rows), "fit_days": len(results),
                           "versions": versions, "variants": lockbox_out}, handle, indent=2)
            print(f"{dataset_name}: lockbox report written to {os.path.join(modelDir, 'lockbox_report.json')} - "
                  "this is the one look the design gets; changing it afterwards makes the lockbox development data")


LOCK_FILE = os.path.join(os.getcwd(), "process.lock")


def is_running():
    """
    Checks if another instance is running based on the lock file.

    Same shared lock every other entry point takes (Predictor.py, the five
    Hyperopt tuners): only one of them may touch the training data, the
    bestParams files and git at a time. This script used to take no lock at
    all, so a daily prediction run starting while the weekly chain was still
    training the meta-learner had both processes pushing to git and loading
    the same artifacts - the Sunday 09:00 predictor came within 2.5 hours of
    the 2026-09-20 retrain. The PID in the lock is verified to be alive, so a
    lock left by a crashed run is stale and removed.
    """
    if not os.path.exists(LOCK_FILE):
        return False
    try:
        with open(LOCK_FILE, "r") as f:
            pid = int(f.read().strip())
        os.kill(pid, 0)  # signal 0 = existence check only, nothing is sent
        return True
    except (ValueError, ProcessLookupError):
        print("Removing stale lock file (owner process no longer exists)")
        remove_lock()
        return False
    except PermissionError:
        # Process exists but belongs to another user - definitely running.
        return True


def create_lock():
    """Creates the lock file."""
    try:
        with open(LOCK_FILE, "x") as f:  # "x" creates the file, failing if it exists
            f.write(str(os.getpid()))
        return True
    except FileExistsError:
        return False


def remove_lock():
    """Removes the lock file."""
    try:
        os.remove(LOCK_FILE)
    except FileNotFoundError:
        pass



def _check_history(first, count, weekly=False):
    """Draw days for the self-checks: Wednesdays and Saturdays from `first` (a Wednesday), or one a week."""
    from datetime import timedelta
    days, day = [], first
    for i in range(count):
        days.append(day)
        day = day + timedelta(days=7 if weekly else (3 if i % 2 == 0 else 4))
    return days


def _check_write_history(root, game, days, columns, shift=0, last_shift=None):
    """
    One year file of a scratch game for the self-checks, newest first as the real files are: date;n;n;...
    shift moves every number of every draw (another history on the same dates); last_shift moves the last column
    alone, for a history that differs in its special number only.
    """
    folder = os.path.join(root, "data", "trainingData", game)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, f"{game}-gamedata-NL-2026.csv"), "w") as handle:
        handle.write("Datum;" + ";".join(f"Nummer {c + 1}" for c in range(columns)) + "\n")
        for i, day in sorted(enumerate(days), key=lambda item: item[1], reverse=True):
            moved = [shift + (last_shift if last_shift is not None and c == columns - 1 else 0) for c in range(columns)]
            handle.write(f"{day:%Y-%m-%d};" + ";".join(str((i + c + moved[c]) % 9 + 1) for c in range(columns)) + "\n")
    return folder


def _self_check():
    """
    The dated score tables (20 Dec 2026), on real joblib files in a temporary folder - no backtest, no fit:
    python3 -c 'import TrainMetaLearner; TrainMetaLearner._self_check()'
    A history of twelve draws, a table of its newest six, a lockbox on two of them. Each item is one situation:
    the writer; the same history; a draw appended (and a table refused after the count); a draw inserted (the 20 Dec case, by position and by date); two
    inserted and one appended; the tolerance; a date gone; the same count with another date; a date twice; a row
    without a place; the history floor; the market games' dates; and the trainer handing its dates to both sides.
    Then (2027-01-02) the draws a table was collected on: the same dates with other draws, through the trainer and
    reader by reader.
    """
    import contextlib
    import io
    import tempfile
    from src.Lockbox import parse as parse_lockbox, iso_day

    module = globals()
    names = ["A Model", "B Model"]
    params = {"markovOrder": 2, "quantumKernel_C": 1.0}
    history = _check_history(datetime(2026, 6, 3), 12)                 # 3 Jun ... 11 Jul 2026
    iso = [iso_day(d) for d in history]
    assert iso[6:] == ["2026-06-24", "2026-06-27", "2026-07-01", "2026-07-04", "2026-07-08", "2026-07-11"], iso
    box = parse_lockbox({"from": "2026-07-01", "to": "2026-07-05"})    # the draws of 1 and 4 July
    extra = {name: datetime.strptime(name, "%Y-%m-%d") for name in ("2026-06-04", "2026-06-30", "2026-07-15")}

    def table_rows(first=6, last=12):
        # "day" is the check's own note of the draw a row was scored on; the readers never look at it
        return [{"index": i, "day": iso[i], "actual": [i]} for i in range(first, last)]

    def with_days(*added, without=()):
        return sorted([d for d in history if iso_day(d) not in without] + [extra.get(a) or datetime.strptime(a, "%Y-%m-%d") for a in added])

    def read(root, now, tolerate=0, days=6, game="lotto", kind="score"):
        placement, said = {}, io.StringIO()
        with contextlib.redirect_stdout(said):
            out = load_meta_score_table(root, game, days, len(now), params, kind, model_names=names, tolerate_rows=tolerate,
                                        dates=now, placement=placement)
        return (out[0] if out else None), said.getvalue().splitlines(), placement

    def locked_days(rows, now):
        kept, locked = lockbox_split(rows, now, box)
        return [r["day"] for r in locked], [r["day"] for r in kept]

    reuse = "lotto: reusing the cached base-model score table (6 of 6 cached days) - skipping the backtest"
    by_position = "lotto: the table carries no dates (the writers store them since 20 Dec 2026) - its rows are dated by their position in the data file"

    with tempfile.TemporaryDirectory() as dated, tempfile.TemporaryDirectory() as undated, tempfile.TemporaryDirectory() as scratch:
        # --- the writer -------------------------------------------------------------------------------------------
        save_meta_score_table(undated, "lotto", table_rows(), names, 6, 12, params)
        was = os.path.join(scratch, "was.joblib")
        joblib.dump({"results": table_rows(), "model_names": names, "days": 6, "total_rows": 12,
                     "base_params": {"markovOrder": 2}, "format": META_TABLE_FORMAT,
                     "label_ranges": {"main": [1, 45], "special": None}}, was)
        with open(was, "rb") as a, open(meta_table_cache_path(undated, "lotto"), "rb") as b:
            assert a.read() == b.read(), "without dates the writer writes the file it always wrote, byte for byte"
        save_meta_score_table(dated, "lotto", table_rows(), names, 6, 12, params, dates=history)
        written = joblib.load(meta_table_cache_path(dated, "lotto"))
        assert written.pop("history_dates") == iso and written == joblib.load(was), "with dates: the same table plus the history's ISO days"
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            save_meta_score_table(scratch, "lotto", table_rows(), names, 6, 12, params, dates=history[:11])
            save_meta_score_table(scratch, "pick3", table_rows(), names, 6, 12, params, dates=history[:11] + ["soon"])
        assert "history_dates" not in joblib.load(meta_table_cache_path(scratch, "lotto")) and "history_dates" not in joblib.load(meta_table_cache_path(scratch, "pick3"))
        assert said.getvalue().count("is saved without dates") == 2, "dates that do not cover the history are not stored, and that is said"

        # --- the same history ---------------------------------------------------------------------------------------
        for root in (dated, undated):
            rows, lines, placement = read(root, history)
            assert rows == table_rows() and lines == [reuse], (root == dated, lines)
            assert placement == ({"dated_by": "date", "appended": [], "inserted": []} if root == dated else {"dated_by": "position"}), placement
            assert locked_days(rows, history) == (["2026-07-01", "2026-07-04"], ["2026-06-24", "2026-06-27", "2026-07-08", "2026-07-11"])
        rows, lines, placement = read(dated, history, tolerate=7)
        assert rows == table_rows() and lines == [reuse] and placement == {"dated_by": "date", "appended": [], "inserted": []}, (lines, placement)
        rows, lines, placement = read(undated, history, tolerate=7)
        assert rows == table_rows() and lines == [reuse, by_position] and placement == {"dated_by": "position"}, (lines, placement)

        # --- a draw appended ----------------------------------------------------------------------------------------
        now = with_days("2026-07-15")
        for root in (dated, undated):
            assert read(root, now) == (None, [], {}), "the strict readers recollect on a new draw, silently as before"
        rows, lines, placement = read(dated, now, tolerate=7)
        assert rows == table_rows() and placement == {"dated_by": "date", "appended": ["2026-07-15"], "inserted": []}, placement
        assert lines == ["lotto: the cached score table is 1 draw(s) behind the data file - 1 appended after its newest row, 0 inserted "
                         "before it - accepted (tolerance 7)", reuse], lines
        rows, lines, placement = read(undated, now, tolerate=7)
        assert rows == table_rows() and lines == ["lotto: the cached score table is 1 draw(s) behind the data file - accepted (tolerance 7)",
                                                  reuse, by_position], lines
        # within the tolerance but refused by a later check: nothing "accepted" in the log (20 Dec 2026)
        for root in (dated, undated):
            for days, model_set, game_params in ((6, names + ["C Model"], params), (7, names, params), (6, names, {"markovOrder": 3})):
                said = io.StringIO()
                with contextlib.redirect_stdout(said):
                    out = load_meta_score_table(root, "lotto", days, len(now), game_params, model_names=model_set, tolerate_rows=7, dates=now)
                assert out is None and said.getvalue() == "", (root == dated, days, said.getvalue())
            # and the two checks after those: another format, a first row below the history floor (20 Dec 2026)
            for change in ({"format": META_TABLE_FORMAT - 1}, {"results": table_rows(first=5)}):
                with tempfile.TemporaryDirectory() as altered:
                    table = joblib.load(meta_table_cache_path(root, "lotto"))
                    joblib.dump({**table, **change}, meta_table_cache_path(altered, "lotto"))
                    said = io.StringIO()
                    with contextlib.redirect_stdout(said):
                        out = load_meta_score_table(altered, "lotto", 6, len(now), params, model_names=names, tolerate_rows=7, dates=now)
                assert out is None and "accepted" not in said.getvalue(), (root == dated, sorted(change), said.getvalue())

        # --- a draw inserted before the lockbox edge: the 20 Dec case -------------------------------------------------
        now = with_days("2026-06-30")
        assert read(dated, now) == (None, [], {}) and read(undated, now) == (None, [], {}), "strict: another count, recollect"
        rows, lines, placement = read(undated, now, tolerate=7)
        assert locked_days(rows, now) == (["2026-07-04", "2026-07-08"], ["2026-06-24", "2026-06-27", "2026-07-01", "2026-07-11"]), \
            "a table without dates is dated by position as before: the lockbox draw of 1 July stays in the fits (the defect, said in a line)"
        assert lines[-1] == by_position and placement == {"dated_by": "position"}
        rows, lines, placement = read(dated, now, tolerate=7)
        assert [r["index"] for r in rows] == [6, 7, 9, 10, 11, 12] and [r["day"] for r in rows] == iso[6:], rows
        assert all(iso_day(now[r["index"]]) == r["day"] for r in rows), "every row sits on its own date in the history as loaded now"
        assert locked_days(rows, now) == (["2026-07-01", "2026-07-04"], ["2026-06-24", "2026-06-27", "2026-07-08", "2026-07-11"]), \
            "the lockbox withholds exactly the rows whose own dates it holds"
        assert placement == {"dated_by": "date", "appended": [], "inserted": ["2026-06-30"]}, placement
        assert lines == ["lotto: the cached score table is 1 draw(s) behind the data file - 0 appended after its newest row, 1 inserted "
                         "before it (2026-06-30; its rows are matched to the data file by date) - accepted (tolerance 7)", reuse], lines
        assert joblib.load(meta_table_cache_path(dated, "lotto"))["results"] == table_rows(), "the rows are placed in a copy, the file keeps its own"
        # inserted before the table's first row (a daily game's 31 December): every row moves, none is left behind
        now = with_days("2026-06-04")
        rows, _, placement = read(dated, now, tolerate=7)
        assert [r["index"] for r in rows] == [7, 8, 9, 10, 11, 12] and placement["inserted"] == ["2026-06-04"]
        assert locked_days(rows, now)[0] == ["2026-07-01", "2026-07-04"]

        # --- two inserted and one appended, and the tolerance ---------------------------------------------------------
        now = with_days("2026-06-04", "2026-06-30", "2026-07-15")
        rows, lines, placement = read(dated, now, tolerate=3)
        assert [r["index"] for r in rows] == [7, 8, 10, 11, 12, 13] and locked_days(rows, now)[0] == ["2026-07-01", "2026-07-04"]
        assert placement == {"dated_by": "date", "appended": ["2026-07-15"], "inserted": ["2026-06-04", "2026-06-30"]}, placement
        assert lines[0] == ("lotto: the cached score table is 3 draw(s) behind the data file - 1 appended after its newest row, 2 inserted "
                            "before it (2026-06-04, 2026-06-30; its rows are matched to the data file by date) - accepted (tolerance 3)"), lines
        rows, lines, placement = read(dated, now, tolerate=2)
        assert rows is None and placement == {} and lines == [
            "lotto: the cached score table is 3 draw(s) behind the data file (1 appended after its newest row, 2 inserted before it) - "
            "more than the tolerance of 2, not used"], "inserted draws count in the tolerance like appended ones"
        assert read(undated, now, tolerate=2) == (None, [], {}), "a table without dates over the tolerance: refused silently as before"

        # --- a date of the table's history that the file no longer holds ----------------------------------------------
        for gone, added in (("2026-07-04", "2026-07-05"), ("2026-06-13", "2026-06-14"), ("2026-07-11", None)):
            now = with_days(*([added] if added else []), without=(gone,))
            rows, lines, placement = read(dated, now, tolerate=7)
            assert rows is None and placement == {} and len(lines) == 1 and f"a draw of {gone}" in lines[0] and "not used" in lines[0], lines
        # --- the same count with another date: the strict readers --------------------------------------------------------
        now = with_days("2026-06-14", without=("2026-06-13",))
        rows, lines, _ = read(dated, now)
        assert rows is None and lines == ["lotto: the cached score table was collected on another history of the same 12 draws (row 3 of "
                                          "the history was 2026-06-13, it is 2026-06-14 now) - not reused"], lines
        rows, lines, _ = read(undated, now)
        assert rows == table_rows() and lines == [reuse], "a table without dates passes on the count alone, as before"
        with contextlib.redirect_stdout(io.StringIO()):
            assert load_meta_score_table(dated, "lotto", 6, 12, params, "score", model_names=names) is not None, \
                "a reader that gives no dates reads a dated table on the count, as before"

        # --- a date twice, a row without a place ------------------------------------------------------------------------
        now = sorted(with_days("2026-06-30") + [extra["2026-06-30"]])
        rows, lines, _ = read(dated, now, tolerate=7)
        assert rows is None and len(lines) == 1 and "two draws carry the date 2026-06-30" in lines[0], lines
        rows, _, placement = read(dated, history + [history[-1]], tolerate=7)
        assert rows == table_rows() and placement == {"dated_by": "date", "appended": ["2026-07-11"], "inserted": []}, \
            "while the history is only appended to, positions hold and a date twice is no obstacle"
        for stray in ({"day": iso[11], "actual": [11]}, {"index": -1, "actual": [11]}, {"index": 11.0, "actual": [11]}):
            save_meta_score_table(scratch, "lotto", table_rows()[:5] + [stray], names, 6, 12, params, dates=history)
            rows, lines, _ = read(scratch, with_days("2026-06-30"), tolerate=7)
            assert rows is None and len(lines) == 1 and "a row without a place" in lines[0], (stray, lines)

        # --- dates that do not cover the table's history are no dates ---------------------------------------------------------
        short = joblib.load(meta_table_cache_path(dated, "lotto"))
        short["history_dates"] = iso[:11]
        joblib.dump(short, meta_table_cache_path(scratch, "lotto"))
        rows, lines, placement = read(scratch, with_days("2026-07-15"), tolerate=7)
        assert rows == table_rows() and placement == {"dated_by": "position"}, placement
        assert lines[-1] == "lotto: the table's dates or the data file's are incomplete - its rows are dated by their position in the data file", lines
        assert read(scratch, with_days("2026-06-14", without=("2026-06-13",)))[1] == [reuse], "and the strict readers count, as before"

        # --- the history floor is about the positions at collection time ---------------------------------------------------
        save_meta_score_table(scratch, "lotto", table_rows(first=5), names, 7, 12, params, dates=history)
        assert read(scratch, with_days("2026-06-04"), tolerate=7, days=7)[0] is None, "a table that started below the floor is not saved by a shift"
        assert [r["index"] for r in read(dated, with_days("2026-06-04", "2026-06-30"), tolerate=7)[0]][0] == 7, "and one on the floor is not lost by it"

        # --- the market games: one draw a week, dates in every spelling ------------------------------------------------------
        weeks = _check_history(datetime(2026, 3, 1), 12, weekly=True)
        week_iso = [iso_day(d) for d in weeks]
        week_rows = [{"index": i, "day": week_iso[i], "actual_ordered": [i % 10] * 5} for i in range(6, 12)]
        save_meta_score_table(dated, "cryptoweek", week_rows, names, 6, 12, params, "position", dates=[np.datetime64(d) for d in weeks])
        assert joblib.load(meta_table_cache_path(dated, "cryptoweek", "position"))["history_dates"] == week_iso
        for spelling in (weeks, [d.date() for d in weeks], week_iso, [f"{d} 00:00:00" for d in week_iso], [np.datetime64(d, "ns") for d in weeks]):
            rows, lines, _ = read(dated, spelling, game="cryptoweek", kind="position")
            assert rows == week_rows and len(lines) == 1, lines
        late = weeks[:8] + [datetime(2026, 4, 29)] + weeks[8:]             # a week inserted before the table's third row
        rows, lines, placement = read(dated, [d.date() for d in late], tolerate=7, game="cryptoweek", kind="position")
        assert [r["index"] for r in rows] == [6, 7, 9, 10, 11, 12] and placement["inserted"] == ["2026-04-29"], (rows, placement)
        rows, lines, placement = read(dated, list(range(13)), tolerate=7, game="cryptoweek", kind="position")
        assert [r["index"] for r in rows] == [6, 7, 8, 9, 10, 11] and placement == {"dated_by": "position"}, placement
        assert lines[-1] == "cryptoweek: the table's dates or the data file's are incomplete - its rows are dated by their position in the data file", lines

    # --- the trainer hands the loader's dates to the writer and to the reader ------------------------------------------------
    # real year files and a real table; only the base models and the backtest are stand-ins, and a lockbox on the whole
    # history ends the run before any fit
    calls = []

    class Backtest:
        def __init__(self, loader):
            pass

        def add_model(self, name, model):
            pass

        def backtest(self, start_index, end_index, **_):
            calls.append((start_index, end_index))
            return [{"index": i, "actual": [i]} for i in range(start_index, end_index)]

    saved = {key: module[key] for key in ("build_models", "prepare_foundation_scores", "Backtester")}
    cfg = GAME_CONFIG["lotto"]
    whole = parse_lockbox({"from": "2026-01-01", "to": "2026-12-31"})
    try:
        module.update(build_models=lambda dataPath, bestParams, **k: dict.fromkeys(expected_model_names(dataPath, bestParams, **k)),
                      prepare_foundation_scores=lambda *a, **k: None, Backtester=Backtest)
        with tempfile.TemporaryDirectory() as root:
            _check_write_history(root, "lotto", history, 7)
            with contextlib.redirect_stdout(io.StringIO()):
                train_meta_learner("lotto", cfg, root, 6, lockbox=whole)
            table = joblib.load(meta_table_cache_path(root, "lotto"))
            assert calls == [(6, 12)] and table["history_dates"] == iso and table["total_rows"] == 12, (calls, table.get("history_dates"))
            with contextlib.redirect_stdout(io.StringIO()):
                train_meta_learner("lotto", cfg, root, 6, lockbox=whole)
            assert calls == [(6, 12)], "the same history: the table is reused"
            _check_write_history(root, "lotto", with_days("2026-06-14", without=("2026-06-13",)), 7)
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                train_meta_learner("lotto", cfg, root, 6, lockbox=whole)
            assert calls == [(6, 12), (6, 12)] and "collected on another history of the same 12 draws" in said.getvalue(), \
                "the same count with another date: the trainer recollects"
            assert joblib.load(meta_table_cache_path(root, "lotto"))["history_dates"][3] == "2026-06-14"

        # --- the draws a table was collected on (2027-01-02): the trainer stores their digests and hands them to the reader ---
        # another history on the same calendar - the same twelve dates, other numbers - is collected itself; until that
        # day it was handed the first one's table
        with tempfile.TemporaryDirectory() as root:
            def train():
                said = io.StringIO()
                with contextlib.redirect_stdout(said):
                    train_meta_learner("lotto", cfg, root, 6, lockbox=whole)
                return said.getvalue()

            del calls[:]
            folder = _check_write_history(root, "lotto", history, 7)
            train()
            table = joblib.load(meta_table_cache_path(root, "lotto"))
            assert calls == [(6, 12)] and table["history_draws"] == history_draw_digests(folder, 12) and len(table["history_draws"]) == 12 \
                and table["history_dates"] == iso, "the table says which draws it was collected on"
            assert "reusing the cached base-model score table" in train() and calls == [(6, 12)], "the same draws: the table is reused"
            _check_write_history(root, "lotto", history, 7)
            train()
            assert calls == [(6, 12)], "the same draws written again: still reused"
            _check_write_history(root, "lotto", history, 7, shift=1)
            said = train()
            assert calls == [(6, 12)] * 2 and "collected on other draws than the data file holds (draw 0 of its history, 2026-06-03, is another draw now)" in said, \
                f"the same dates, other draws: the trainer recollects ({calls}, {said[:300]})"
            assert joblib.load(meta_table_cache_path(root, "lotto"))["history_draws"] == history_draw_digests(folder, 12) != table["history_draws"]
            train()
            assert calls == [(6, 12)] * 2, "and the second history's own table is reused"
            _check_write_history(root, "lotto", history, 7, shift=1, last_shift=1)
            train()
            assert calls == [(6, 12)] * 3, "a history that differs in its special number alone is another history"
            # a table of before that day stores no digests: collected again once, then reused
            table = joblib.load(meta_table_cache_path(root, "lotto"))
            joblib.dump({key: value for key, value in table.items() if key != "history_draws"}, meta_table_cache_path(root, "lotto"))
            said = train()
            assert calls == [(6, 12)] * 4 and "does not say which draws it was collected on" in said, (calls, said[:300])
            train()
            assert calls == [(6, 12)] * 4
            # the control: a reader that hands in no draws, as every reader until that day, takes the table for the
            # other history's - the dates are the same
            _check_write_history(root, "lotto", history, 7, shift=3)
            table = joblib.load(meta_table_cache_path(root, "lotto"))
            with contextlib.redirect_stdout(io.StringIO()):
                assert load_meta_score_table(root, "lotto", 6, 12, table["base_params"], model_names=table["model_names"], dates=history) is not None, \
                    "the control: without the draws the first history's table is reused for the second"
                assert load_meta_score_table(root, "lotto", 6, 12, table["base_params"], model_names=table["model_names"], dates=history,
                                             draws=history_draw_digests(folder, 12)) is None
            assert history_draw_digests(folder, 11) == [] and history_draw_digests(os.path.join(root, "nowhere"), 12) == [], \
                "a history that is not the caller's, or cannot be read, has no digests"
    finally:
        module.update(saved)

    # --- the draws, reader by reader (2027-01-02): stand-in digests, one per draw of the twelve ----------------------------
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as scratch:
        digests = [f"{index:016x}" for index in range(12)]
        save_meta_score_table(root, "lotto", table_rows(), names, 6, 12, params, dates=history, draws=digests)
        assert joblib.load(meta_table_cache_path(root, "lotto"))["history_draws"] == digests

        def read_draws(now, now_draws, tolerate=0, folder=root):
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                out = load_meta_score_table(folder, "lotto", 6, len(now), params, model_names=names, tolerate_rows=tolerate,
                                            dates=now, draws=now_draws)
            return (out[0] if out else None), said.getvalue()

        def changed(at, inside=None):
            inside = list(digests) if inside is None else list(inside)
            return inside[:at] + ["f" * 16] + inside[at + 1:]

        for tolerate in (0, 7):
            verdict = "not used" if tolerate else "not reused"
            assert read_draws(history, list(digests), tolerate)[0] == table_rows(), "the same draws: the table"
            # draw 2 is not one of the table's rows; the base rows were fitted on it, so the table is another history's
            rows, said = read_draws(history, changed(2), tolerate)
            assert rows is None and f"(draw 2 of its history, {iso[2]}, is another draw now) - the table of another history, {verdict}" in said, said
            assert read_draws(history, changed(11), tolerate)[0] is None, "the newest draw is another one"
            rows, said = read_draws(history, [], tolerate)
            assert rows is None and "could not be read as its 12 draws" in said and verdict in said, said
            assert read_draws(history, None, tolerate)[0] == table_rows(), "a reader without draws reads the table as before"
        # the tolerant reader: a draw appended, a draw inserted (placed by date), and the history without dates (by position)
        appended = with_days("2026-07-15")
        assert read_draws(appended, digests + ["a" * 16], 7)[0] == table_rows(), "a draw appended: every collected draw is still in its place"
        assert read_draws(appended, changed(4, digests + ["a" * 16]), 7)[0] is None, "appended, and a collected draw is another one"
        inserted = with_days("2026-06-30")                                      # before the table's third row
        at = [iso_day(d) for d in inserted].index("2026-06-30")
        rows, _ = read_draws(inserted, digests[:at] + ["b" * 16] + digests[at:], 7)
        assert rows is not None and [r["index"] for r in rows] == [6, 7, 9, 10, 11, 12], "a draw inserted: the collected draws are found by their dates"
        assert read_draws(inserted, changed(at + 1, digests[:at] + ["b" * 16] + digests[at:]), 7)[0] is None, "inserted, and the draw after it is another one"
        assert read_draws(inserted, digests + ["b" * 16], 7)[0] is None, "the digests in the old order no longer match the dates"
        numbered = list(range(13))                                              # no dates: the collected draws are the beginning
        assert read_draws(numbered, digests + ["a" * 16], 7)[0] is not None and read_draws(numbered, changed(0, digests + ["a" * 16]), 7)[0] is None
        # a table without digests: refused by a reader that holds the draws, read as before by one that does not
        save_meta_score_table(scratch, "lotto", table_rows(), names, 6, 12, params, dates=history)
        for tolerate in (0, 7):
            rows, said = read_draws(history, list(digests), tolerate, folder=scratch)
            assert rows is None and "does not say which draws it was collected on (the writers store that since 2 Jan 2027)" in said, said
            assert read_draws(history, None, tolerate, folder=scratch)[0] == table_rows()
        # the writer: digests that do not cover the history are not stored, and that is said
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            save_meta_score_table(scratch, "lotto", table_rows(), names, 6, 12, params, dates=history, draws=digests[:11])
            save_meta_score_table(scratch, "pick3", table_rows(), names, 6, 12, params, dates=history, draws=[])
        assert "history_draws" not in joblib.load(meta_table_cache_path(scratch, "lotto")) and "history_draws" not in joblib.load(meta_table_cache_path(scratch, "pick3"))
        assert said.getvalue().count("saved without the digests of its draws") == 2, said.getvalue()

    # --- the format of 21 Dec 2026: a table of the base models' scores before the audit fixes is refused ---------------------
    with tempfile.TemporaryDirectory() as root:
        save_meta_score_table(root, "lotto", table_rows(), names, 6, 12, params, dates=history)
        table = joblib.load(meta_table_cache_path(root, "lotto"))
        assert META_TABLE_FORMAT >= 3 and table["format"] == META_TABLE_FORMAT
        joblib.dump({**table, "format": 2}, meta_table_cache_path(root, "lotto"))
        with contextlib.redirect_stdout(io.StringIO()):
            assert load_meta_score_table(root, "lotto", 6, 12, params, model_names=names, dates=history) is None, \
                "a format-2 table (collected before the scoring fixes) is recollected"
            assert load_meta_score_table(root, "lotto", 6, 12, params, model_names=names, tolerate_rows=7, dates=history) is None, \
                "and the feature control does not read it either"

    _self_check_label_ranges()
    _self_check_standardized()
    _self_check_subset_copies()
    _self_check_calibration_flags()
    print("TrainMetaLearner self-check OK: the score tables carry their history's dates; a table without them is read as before; "
          "an inserted draw no longer moves the lockbox, a removed or re-dated one refuses the table; a table says which "
          "draws it was collected on, and another history on the same dates, or a table that does not say, is collected "
          "again; a table written before the scoring fixes of 21 Dec 2026 is refused; the logistic meta-learner is standardized, so a column at "
          "Chronos' scale keeps its effect, and an older bare artifact still serves; keno writes out-of-sample copies "
          "whose training days precede every day KenoSubsetTuning ranks with them")


def _self_check_label_ranges():
    """
    The label ranges on the cached tables (2026-12-22). (1) The writer stamps the ranges the game's base models read
    today: EuroDreams main 1-40 and dream number 1-5, VikingLotto's viking 1-5, a market's ten bins. (2) A EuroDreams
    table without a stamp - every one written before 2026-12-22, when the game's main labels were 1-50 - is refused
    by the strict readers and by the feature control, with one line that says why; so is a table stamped with another
    range. (3) An unstamped table of any other game is read as before, and a stamped one of today's ranges is reused.
    """
    import contextlib, io, tempfile
    names, params = ["A Model", "B Model"], {"markovOrder": 2}
    history = _check_history(datetime(2026, 6, 3), 12)
    rows = [{"index": i, "actual": [i]} for i in range(6, 12)]

    assert table_label_ranges("eurodreams") == {"main": [1, 40], "special": [1, 5]}, table_label_ranges("eurodreams")
    assert table_label_ranges("vikinglotto") == {"main": [1, 48], "special": [1, 5]} and table_label_ranges("lotto") == {"main": [1, 45], "special": None}
    assert table_label_ranges("jokerplus") == {"main": [0, 9], "special": [0, 11]} and table_label_ranges("cryptoweek") == {"main": [0, 9], "special": None}
    for game, cfg in GAME_CONFIG.items():
        assert table_label_ranges(game)["main"] == [cfg["min"], cfg["max"]], f"{game}: the stamp's main range is GAME_CONFIG's"
        assert (table_label_ranges(game)["special"] is not None) == (cfg["special_column_count"] > 0), game

    def read(root, game, kind="score", tolerate=0):
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            out = load_meta_score_table(root, game, 6, 12, params, kind, model_names=names, tolerate_rows=tolerate, dates=history)
        return out, said.getvalue()

    with tempfile.TemporaryDirectory() as root:
        for game in ("eurodreams", "euromillions", "pick3"):
            kind = meta_table_kind(game)
            save_meta_score_table(root, game, rows, names, 6, 12, params, kind, dates=history)
            path = meta_table_cache_path(root, game, kind)
            table = joblib.load(path)
            assert table["label_ranges"] == table_label_ranges(game), table["label_ranges"]
            out, said = read(root, game, kind)
            assert out is not None and "label ranges" not in said, f"{game}: a table stamped with today's ranges is reused"

            # the table as it was written before the stamp existed
            joblib.dump({key: value for key, value in table.items() if key != "label_ranges"}, path)
            for tolerate in (0, 7):
                out, said = read(root, game, kind, tolerate)
                if game == "eurodreams":
                    assert out is None, "a EuroDreams table collected under labels 1-50 must not be reused"
                    assert said.strip() == ("eurodreams: the cached score table was collected under other label ranges (main 1-50, special 1-5; "
                                            "the game's are main 1-40, special 1-5) - the table of other base models, not used"), said
                else:
                    assert out is not None and "label ranges" not in said, f"{game}: a table without a stamp is read as before"

            # a table stamped with another range than the game has now
            joblib.dump({**table, "label_ranges": {"main": [table["label_ranges"]["main"][0], 99], "special": table["label_ranges"]["special"]}}, path)
            out, said = read(root, game, kind, tolerate=7)
            assert out is None and "collected under other label ranges (main" in said and "-99" in said, (game, said)
    print("TrainMetaLearner self-check OK: the cached tables carry the label ranges they were collected under; a EuroDreams "
          "table from before 22 Dec 2026 (main labels 1-50) is refused, every other game's unstamped table is read as before")


def _self_check_standardized():
    """
    The logistic meta-learner standardizes its columns (21 Dec 2026). A column planted at Chronos' scale (std 0.0026)
    with a real effect, next to columns at PoissonMarkov's (std 250) and MarkovBayesian's (0.074) scales without one:
    the pipeline gives it the largest effect per standard deviation, and ranks held-out rows by it; the bare
    LogisticRegression fitted until then holds it near zero. The scaler is fitted on the training rows only, an old
    bare artifact still loads and serves, and the positional games' per-slot fits serve through the pipeline too.
    """
    import tempfile
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(7)
    n, cut = 6000, 4800
    y = (rng.random(n) < 0.2).astype(int)
    X = np.column_stack([rng.normal(0.0, 250.0, n), rng.normal(0.3, 0.074, n),
                         0.022 + 0.0026 * (rng.normal(0.0, 1.0, n) + 0.8 * y)])
    model = fit_logistic_regression(X[:cut], y[:cut])
    bare = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X[:cut], y[:cut])
    weights, bare_weights = standardized_weights(model, X[:cut]), standardized_weights(bare, X[:cut])
    assert isinstance(model, Pipeline) and isinstance(logistic_step(model), LogisticRegression) and logistic_step(bare) is bare
    assert np.allclose(model.steps[0][1].mean_, X[:cut].mean(axis=0)), "the scaler is fitted on the training rows only"
    assert weights[2] > 0.3 and weights[2] > 5 * max(abs(weights[0]), abs(weights[1])), weights
    assert abs(bare_weights[2]) < 0.05, ("the bare fit holds the small column near zero", bare_weights)
    auc = roc_auc_score(y[cut:], model.predict_proba(X[cut:])[:, 1])
    bare_auc = roc_auc_score(y[cut:], bare.predict_proba(X[cut:])[:, 1])
    assert auc > 0.6 and auc > bare_auc + 0.05, (auc, bare_auc)

    # serving: Predictor.rankByModel and the keno day table call predict_proba on a list of rows, old and new artifacts alike
    with tempfile.TemporaryDirectory() as root:
        for fitted in (model, bare):
            joblib.dump({"model": fitted}, os.path.join(root, "a.joblib"))
            served = joblib.load(os.path.join(root, "a.joblib"))["model"]
            rows = X[cut:cut + 70].tolist()
            assert np.allclose(served.predict_proba(rows)[:, 1], fitted.predict_proba(X[cut:cut + 70])[:, 1])
    # the positional games: one pipeline per slot, argmax tickets in drawn order
    digits = rng.integers(0, 10, size=(40, 3))
    rows = [{"actual_ordered": d.tolist(), "A Model_position_scores": [{k: float(k == d[p]) + rng.random() for k in range(10)}
                                                                       for p in range(3)]} for d in digits]
    Xp, yp = build_positional_training_table(rows, ["A Model"], 3)
    slot_models = fit_position_models(Xp, yp, fit_logistic_regression, 3)
    assert all(isinstance(m, Pipeline) for m in slot_models)
    assert positional_argmax_tickets(slot_models, Xp, 3).shape == (40, 3)


def _self_check_subset_copies():
    """
    KenoSubsetTuning scores the keno meta rows out of sample (21 Dec 2026), from the trainer to the step's day table:
    260 daily draws, a 150-day table (rows 110..259), a lockbox on ten days before the step's 90-day window (rows
    170..259). The trainer writes the served artifacts on the whole table and, per variant, a copy fitted on the table
    days before the window minus the lockbox; a copy of a variant no longer trained is removed. The day table ranks
    every window day with the copies, and no day it ranks is a training day of the copy that ranked it - while every
    window day is a training day of the served artifact, the one the step ranked with until then.
    """
    import contextlib
    import io
    import tempfile
    from datetime import timedelta
    from src.Lockbox import parse as parse_lockbox
    import HyperoptStatistics as hs

    dates = [datetime(2026, 4, 1) + timedelta(days=i) for i in range(260)]
    iso = [iso_day(d) for d in dates]
    box = parse_lockbox({"from": iso[120], "to": iso[129]})
    seen = {}

    class Backtest:
        def __init__(self, loader):
            self.names = []

        def add_model(self, name, model):
            self.names.append(name)

        def backtest(self, start_index, end_index, **_):
            seen["names"] = list(self.names)
            return [{"index": i, "actual": [(3 * i + k) % 70 + 1 for k in range(20)],
                     **{f"{name}_scores": hs._check_keno_scores(i + j) for j, name in enumerate(self.names)}}
                    for i in range(start_index, end_index)]

    def two_variants(dataset_name, bestParams):
        return [(fit_logistic_regression, "meta_learner.joblib", dataset_name, {}, "logistic"),
                (fit_gradient_boosting, "meta_learner_v2.joblib", f"{dataset_name} (v2)", {}, "gradient_boosting")]

    module = globals()
    saved = {key: module[key] for key in ("build_models", "prepare_foundation_scores", "Backtester", "meta_learner_variants")}
    try:
        module.update(build_models=lambda dataPath, bestParams, **k: dict.fromkeys(expected_model_names(dataPath, bestParams, **k)),
                      prepare_foundation_scores=lambda *a, **k: None, Backtester=Backtest, meta_learner_variants=two_variants)
        with tempfile.TemporaryDirectory() as root:
            _check_write_history(root, "keno", dates, 20)
            stale = keno_subset_tuning_artifact_path(root, "keno", "quantum_meta_learner.joblib")
            os.makedirs(os.path.dirname(stale))
            joblib.dump({"model": None}, stale)
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                train_meta_learner("keno", GAME_CONFIG["keno"], root, 150, lockbox=box)
            names = seen["names"]
            served = joblib.load(os.path.join(root, "data", "models", "keno", "meta_learner.joblib"))
            assert isinstance(served["model"], Pipeline), "the served logistic artifact is the standardized pipeline"
            assert not os.path.exists(stale) and "removed the subset-tuning copy quantum_meta_learner.joblib" in said.getvalue()
            expected_days = [iso[i] for i in range(110, 170) if not 120 <= i <= 129]
            copies = {}
            for row, filename in (("meta", "meta_learner.joblib"), ("meta_v2", "meta_learner_v2.joblib")):
                copies[row] = joblib.load(keno_subset_tuning_artifact_path(root, "keno", filename))
                assert copies[row]["train_dates"] == expected_days and copies[row]["trained_through"] == iso[169], row
                assert copies[row]["feature_names"] == names and copies[row]["window_days"] == KENO_SUBSET_TUNING_DAYS
            # the step's day table on the same history: the newest 90 draws, ranked by the copies only
            table, _ = hs._check_keno_day_table(root, dates, names=names)
        days = table["days"]
        assert [day["day"] for day in days] == iso[170:] and table["meta_rows"] == ["meta", "meta_v2"], table["meta_rows"]
        for row, tuning_copy in copies.items():
            ranked = [day["day"] for day in days if day[f"{row}_ticket"] is not None]
            assert len(ranked) == 90 and not set(ranked) & set(tuning_copy["train_dates"]), row
            assert all(day > tuning_copy["trained_through"] for day in ranked), row
        # the served artifact's training days (the whole table outside the lockbox) hold every day the step scores
        served_days = {iso[i] for i in range(110, 260) if not 120 <= i <= 129}
        assert {day["day"] for day in days} <= served_days

        # too few days before the window: no copy, and last week's is removed
        with tempfile.TemporaryDirectory() as root:
            _check_write_history(root, "keno", dates, 20)
            old = keno_subset_tuning_artifact_path(root, "keno", "meta_learner.joblib")
            os.makedirs(os.path.dirname(old))
            joblib.dump({"model": None}, old)
            said = io.StringIO()
            with contextlib.redirect_stdout(said):
                train_meta_learner("keno", GAME_CONFIG["keno"], root, 110, lockbox=None)   # rows 150..259: 20 days before the window
            assert not os.path.exists(old) and "too few for the subset-tuning copy" in said.getvalue(), said.getvalue()[-400:]
            assert os.path.exists(os.path.join(root, "data", "models", "keno", "meta_learner.joblib")), "the served artifact is still written"
    finally:
        module.update(saved)


def _self_check_calibration_flags():
    """
    21 Dec 2026: meta_learner_metrics.json carries the kernel SVM rows' calibration flags. A ClassicalSVM fit's
    flags (main, the special column's, one per slot of a positional artifact) are calibration()'s, an inverted
    fit reads inverted, a non-finite slope is written as null so the entry stays valid JSON, and a logistic
    variant's entry has no calibration key. A few small SVM fits, nothing written.
    """
    rng = np.random.default_rng(3)
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] + rng.normal(scale=0.5, size=200) > 0.8).astype(int)
    svm = fit_classical_svm(X, y)
    flags = svm_calibration_flags(model=svm, special_model=svm)
    assert set(flags) == {"main", "special"} and set(flags["main"]) == set(CALIBRATION_FLAG_KEYS), flags
    assert flags["main"]["source"] == svm.calibration()["source"] and flags["main"]["inverted"] is False, flags
    assert flags["main"]["rows"] == svm.calibration()["rows"] == 40, flags
    inverted = fit_classical_svm(X, y)
    inverted.calibration_ = dict(inverted.calibration_, inverted=True, fitted_slope=-0.3)
    slots = svm_calibration_flags(position_models=[svm, inverted])
    assert [slot["inverted"] for slot in slots["positions"]] == [False, True] and "main" not in slots, slots
    nan_slope = fit_classical_svm(X, y)
    nan_slope.calibration_ = dict(nan_slope.calibration_, fitted_slope=float("nan"))
    entry = variant_metrics_entry("classical_svm.joblib", False, {"auc": 0.5}, svm_calibration_flags(model=nan_slope))
    assert entry["calibration"]["main"]["fitted_slope"] is None
    json.loads(json.dumps(entry, allow_nan=False))
    logistic = fit_logistic_regression(X, y)
    assert svm_calibration_flags(model=logistic) is None and svm_calibration_flags(position_models=[logistic]) is None
    assert "calibration" not in variant_metrics_entry("meta_learner.joblib", False, {"auc": 0.5}, svm_calibration_flags(model=logistic))
    # the trainer writes both kinds of entry through these two
    import inspect
    body = inspect.getsource(train_meta_learner)
    assert body.count("variant_metrics_entry(artifact_filename,") == 2 and body.count("svm_calibration_flags(") == 2, \
        "train_meta_learner no longer writes the calibration flags into meta_learner_metrics.json"


if __name__ == "__main__":
    if is_running():
        print("Another instance is already running. Exiting.")
        sys.exit(1)

    if not create_lock():
        print("Failed to create lock file. Exiting.")
        sys.exit(1)

    try:
        parser = argparse.ArgumentParser(
            prog="Train Meta-Learner",
            description="Trains a stacking meta-learner over each statistical model's per-number score, per game"
        )
        parser.add_argument(
            "-g", "--games",
            type=str,
            default=",".join(GAME_CONFIG.keys()),
            help='Comma-separated list of games, e.g. "lotto,keno,pick3,jokerplus"'
        )
        parser.add_argument(
            "-d", "--days",
            type=int,
            default=300,
            help="How many most-recent draws to backtest for training data"
        )
        parser.add_argument(
            "--lockbox-report", action="store_true",
            help="Score the freshly fitted artifacts once on the lockbox days (lockbox.json, README 'Lockbox "
                 "period') and write data/models/<game>/lockbox_report.json. The lockbox days are always "
                 "withheld from fitting; this flag only adds the evaluation - do not run it every week.")
        args = parser.parse_args()

        games = [g.strip() for g in args.games.split(",") if g.strip()]
        unknown_games = [g for g in games if g not in GAME_CONFIG]
        if unknown_games:
            print(f"Unknown game(s), ignoring: {unknown_games}")

        path = os.getcwd()
        # A malformed lockbox.json must stop the run here, before any backtest
        # is spent - not fail every game inside its own try and exit 0.
        try:
            lockbox = load_lockbox(path)
        except ValueError as e:
            print(f"LOCKBOX ERROR: {e}")
            sys.exit(1)
        if lockbox:
            print(f"Training under the {describe_lockbox(lockbox)}: its days are withheld from every table")

        for dataset_name in games:
            if dataset_name not in GAME_CONFIG:
                continue
            try:
                train_meta_learner(dataset_name, GAME_CONFIG[dataset_name], path, args.days,
                                   lockbox_report=args.lockbox_report, lockbox=lockbox)
            except Exception as e:
                print(f"Failed to train meta-learner for {dataset_name}: {e}")
    finally:
        remove_lock()
