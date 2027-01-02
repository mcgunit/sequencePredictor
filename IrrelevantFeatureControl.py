#!/usr/bin/env python3
"""
Irrelevant-feature control (README "Null controls", roadmap item 6): a random
column appended to the meta-learner table must not gain stable importance.

WHY. The meta-learner rows (MetaLearner, MetaLearnerV2, QuantumMetaLearner,
QuantumVQC, ClassicalSVM) are fitted on the base models' per-number scores.
Their held-out metrics say how well they rank; they do not say whether the
weights behind that ranking mean anything. A model that gives weight to a
column provably unrelated to the draw is fitting noise, and then its weights
on the real columns are noise too - the selection effect the null band
measures at the row level, one level down. This control asks each served
variant that question directly.

HOW. For every game, the variants TrainMetaLearner.py serves (the same list,
the same tuned parameters: TrainMetaLearner.meta_learner_variants) are
refitted on the table the Saturday chain cached, with K noise columns
appended: shuffled copies of real base-model columns, so each has exactly a
base model's marginal distribution and no relation to the label or the day.
The lockbox days (lockbox.json, src/Lockbox.py) leave the table first, exactly
as the trainer removes them, so this IS the trainer's table. R repeats with
fresh noise, the trainer's own chronological 80/20 day split, and permutation
importance (the ranking power lost when one column is scrambled: the drop in
|AUC - 0.5|, see src/FeatureControl.py) on both sides of the split:

  training rows   a variant FITS NOISE when a noise column matters at least a
                  tenth as much as an average real column and the pooled noise
                  importance is more than two standard errors above zero
  held-out days   the noise columns' importance is the band a real base model
                  must clear to count as carrying more than noise does

The rules are src/FeatureControl.py (self-check: python3 -m src.FeatureControl).

WHAT IT DOES NOT DO. It never recollects the table: a backtest costs hours,
and the control is a reading of the table the trainer used. It runs on Sunday,
a day after the chain, so a cache up to --tolerate-rows draws behind the data
file is accepted and the shortfall recorded. A game without a cached table is
skipped and says so.

THE ROWS' DATES (20 Dec 2026). A table stores the dates of the history it was
collected on, and its rows are placed in the data file as loaded now BY DATE
before the lockbox takes its days (TrainMetaLearner.load_meta_score_table): a
draw inserted in the middle of the history since the collection - the 31
December draws on 20 Dec 2026 - no longer dates every later row a draw early.
Inserted draws count in the tolerance like appended ones; a table whose
history holds a date the file no longer has is refused. A table written
before that day carries no dates: its rows are dated by position, as they
always were, and the run says so.

OUTPUT. data/controls/features/<game>.json, read by controls.js for the
History page's "Meta-learner feature control" card.

    python3 IrrelevantFeatureControl.py -g lotto,pick3 -r 3 -k 3
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np

from src.DataLoader import DataLoader
from src.Helpers import Helpers
from src.ControlHistories import CONTROL_ROOT, control_seed
from src.FeatureControl import (append_noise, noise_names, permutation_importance, flat_predict,
                                positional_predict, summarise, describe)
from src.HyperoptRunner import install_sigterm_handler
from src.Lockbox import (load as load_lockbox, split_rows as lockbox_split, describe as describe_lockbox, as_json as lockbox_json,
                         iso_day)
from src.ModelFactory import expected_model_names
from HyperoptStatistics import GAME_CONFIG, is_running, create_lock, remove_lock
from TrainMetaLearner import (VARIANT_KEYS, POSITIONAL_CLASSES, build_positional_training_table, build_training_table,
                              fit_position_models, history_draw_digests, load_meta_score_table, meta_learner_variants,
                              meta_table_kind, positional_positions)

helpers = Helpers()

RESULT_DIR = os.path.join(CONTROL_ROOT, "features")
TRAIN_FRACTION = 0.8          # fit_meta_model's own held-out rule
DEFAULT_DAYS = 300            # the trainer's window, so the cached table qualifies
DEFAULT_MAX_ROWS = 6000       # rows (whole days) the permutation importance is computed on, per side


def load_table(game, cfg, path, days, tolerate_rows):
    """The cached meta-learner table for the game, or None (with the reason printed)."""
    positional = helpers.is_positional_game(game)
    dataPath = os.path.join(path, "data", "trainingData", game)
    bestParamsPath = os.path.join(path, f"bestParams_{game}.json")
    bestParams = {}
    if os.path.exists(bestParamsPath):
        with open(bestParamsPath, "r") as infile:
            bestParams = json.load(infile)

    loader = DataLoader()
    loader.setDataPath(dataPath)
    loader.setGameRange(cfg["min"], cfg["max"])
    loader.setDrawSize(cfg["draw_size"])
    numbers, _, _ = loader.load_numbers(skipLastColumns=cfg["skip_last_columns"])
    total_rows = len(numbers)
    if total_rows == 0:
        print(f"{game}: no data, skipping")
        return None
    dates = list(getattr(loader, "dates", []))

    # the file's dates go in: a dated table's rows come back placed in this history by date (20 Dec 2026), and
    # `placement` says how - by date with the draws appended and inserted since, or by position (a table without dates)
    placement = {}
    # the draws go in too (2027-01-02): a table collected on other draws of the same calendar - another history under
    # this root - is refused, and so is a table that does not say which draws it was collected on (the writers store
    # that since 2 Jan 2027; the first Saturday retrain after that day rewrites every game's table)
    cached = load_meta_score_table(
        path, game, days, total_rows, bestParams, meta_table_kind(game),
        model_names=expected_model_names(dataPath, bestParams, is_positional=positional, game=game),
        tolerate_rows=tolerate_rows, dates=dates, placement=placement, draws=history_draw_digests(dataPath, total_rows))
    if cached is None:
        print(f"{game}: no usable cached meta-learner table (data/hyperOptCache/meta_{meta_table_kind(game)}_table_{game}.joblib) - "
              f"the control reads the table the Saturday chain collects and never recollects it; skipping")
        return None
    results, model_names = cached
    return results, list(model_names), bestParams, total_rows, positional, dates, placement


def table_lag(total_rows, newest_index, dates, placement):
    """
    How far the table lags the data file, for the record: (behind_file_by, inserted_before, rows_dated_by).

    newest_index is the newest row left after the lockbox split, as it always was. behind_file_by is the number of
    draws in the data file after that row - table rows the lockbox withholds after it included - plus, for a table
    placed by date, the draws inserted before that row since the collection (20 Dec 2026); it is what the pages print
    as "N draws behind the data file" (controls.js, web/src/pages/admin/bits.tsx). inserted_before is that
    last count; it is None (null in the record) for a table dated by position, where an inserted draw cannot be told
    from an appended one and the count is the distance to the end of the file alone.
    """
    if newest_index is None:
        return None, None, placement.get("dated_by")
    after = total_rows - 1 - newest_index
    if placement.get("dated_by") != "date":
        return after, None, placement.get("dated_by")
    newest_day = iso_day(dates[newest_index]) if 0 <= newest_index < len(dates) else None
    inserted = sum(1 for day in placement.get("inserted") or [] if newest_day is None or day < newest_day)
    return after + inserted, inserted, "date"


def split_by_days(X, y, block, fraction=TRAIN_FRACTION):
    """Chronological split on whole days (a day is `block` contiguous rows)."""
    n_days = len(y) // block
    cut = int(n_days * fraction) * block
    return X[:cut], y[:cut], X[cut:], y[cut:], cut // block, n_days - cut // block


def run_game(game, cfg, path, days, repeats, noise_count, seed, variant_keys, tolerate_rows, max_rows, lockbox=None):
    loaded = load_table(game, cfg, path, days, tolerate_rows)
    if loaded is None:
        return None
    results, model_names, bestParams, total_rows, positional, dates, placement = loaded
    special = int(cfg["special_column_count"])

    # The lockbox days leave before any split or fit, as in the trainer - the
    # cache is written before that split, so it still holds them. The
    # control's fits and held-out days are then the trainer's own.
    results, locked_rows = lockbox_split(results, dates, lockbox)
    if lockbox:
        print(f"{game}: {describe_lockbox(lockbox)} - {len(locked_rows)} table day(s) withheld, {len(results)} remain")
        if not results:
            print(f"{game}: nothing left outside the lockbox, skipping")
            return None

    if positional:
        positions = positional_positions(cfg)
        X, y = build_positional_training_table(results, model_names, positions, POSITIONAL_CLASSES)
        block = positions * POSITIONAL_CLASSES
    else:
        positions = None
        # main numbers only: the special column has its own table and model
        X, y = build_training_table(results, model_names, cfg["min"], cfg["max"], "_scores",
                                    "actual_main" if special > 0 else "actual")
        block = cfg["max"] - cfg["min"] + 1

    X_train, y_train, X_test, y_test, train_days, test_days = split_by_days(X, y, block)
    if test_days == 0 or len(set(y_train.tolist())) < 2 or len(set(y_test.tolist())) < 2:
        print(f"{game}: not enough days or classes for a split ({train_days} train / {test_days} test days), skipping")
        return None
    print(f"\n{game}: {len(results)} table days ({train_days} train / {test_days} held-out), {len(model_names)} base models, "
          f"{repeats} repeat(s) x {noise_count} noise column(s)")

    def fit_predict(fit_func, X_fit, y_fit):
        if positional:
            models = fit_position_models(X_fit, y_fit, fit_func, positions, POSITIONAL_CLASSES)
            return positional_predict(models, positions, POSITIONAL_CLASSES)
        return flat_predict(fit_func(X_fit, y_fit))

    newest_index = None
    try:
        newest_index = int(results[-1].get("index"))
    except (AttributeError, TypeError, ValueError):
        pass

    behind_file_by, inserted_before, rows_dated_by = table_lag(total_rows, newest_index, dates, placement)

    variants_out = {}
    for fit_func, _artifact, _label, params, key in meta_learner_variants(game, bestParams):
        if variant_keys and key not in variant_keys:
            continue
        started = time.time()
        try:
            rng = np.random.default_rng(seed)
            predict = fit_predict(fit_func, X_train, y_train)
            train_auc, train_imp = permutation_importance(predict, X_train, y_train, rng, max_rows, block)
            held_auc, held_imp = permutation_importance(predict, X_test, y_test, rng, max_rows, block)
            without = {"train_auc": train_auc, "heldout_auc": held_auc,
                       "train": train_imp.tolist(), "heldout": held_imp.tolist()}

            runs = []
            for r in range(repeats):
                rng_r = np.random.default_rng(seed + 1000 * (r + 1))
                # noise over the WHOLE table, then the same day split - a noise
                # column is a permutation of a real one across all rows
                X_with, sources = append_noise(X, rng_r, noise_count)
                Xw_train, _, Xw_test, _, _, _ = split_by_days(X_with, y, block)
                predict_r = fit_predict(fit_func, Xw_train, y_train)
                tr_auc, tr_imp = permutation_importance(predict_r, Xw_train, y_train, rng_r, max_rows, block)
                he_auc, he_imp = permutation_importance(predict_r, Xw_test, y_test, rng_r, max_rows, block)
                runs.append({"seed": seed + 1000 * (r + 1), "noise_sources": [model_names[j] for j in sources],
                             "train_auc": tr_auc, "heldout_auc": he_auc,
                             "train": tr_imp.tolist(), "heldout": he_imp.tolist()})

            summary = summarise(model_names, noise_count, runs, without)
            summary.update({"params": params, "seconds": round(time.time() - started, 1),
                            "columns_order": model_names + noise_names(noise_count), "runs": runs})
            variants_out[key] = summary
            print(describe(key, summary) + f" ({summary['seconds']}s)")
        except Exception as e:
            # one variant failing (a library missing, a degenerate fit) must
            # not cost the game its other verdicts
            print(f"{game} {key}: control failed - {e}")
            variants_out[key] = {"error": str(e), "seconds": round(time.time() - started, 1)}

    record = {
        "game": game,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "metric": "AUC",
        "table": {"days": len(results), "train_days": train_days, "test_days": test_days, "block_rows": block,
                  "draws_in_file": total_rows, "newest_index": newest_index,
                  "behind_file_by": behind_file_by, "inserted_before": inserted_before, "rows_dated_by": rows_dated_by,
                  "lockbox": lockbox_json(lockbox), "lockbox_days_withheld": len(locked_rows),
                  "model_names": model_names, "positional": positional,
                  "kind": "positional" if positional else "main numbers"},
        "repeats": repeats, "noise_columns": noise_count, "seed": seed, "max_importance_rows": max_rows,
        "variants": variants_out,
    }
    os.makedirs(RESULT_DIR, exist_ok=True)
    out = os.path.join(RESULT_DIR, f"{game}.json")
    with open(out, "w") as handle:
        json.dump(record, handle, indent=2)
    print(f"{game}: written to {out}")
    return record


def main():
    parser = argparse.ArgumentParser(
        prog="Irrelevant-feature control",
        description="Refit every served meta-learner variant with noise columns appended and report whether any gives them stable importance")
    parser.add_argument("-g", "--games", default="lotto",
                        help=f"Comma-separated games, from {','.join(GAME_CONFIG)}")
    parser.add_argument("-r", "--repeats", type=int, default=3, help="Fits with fresh noise columns per variant")
    parser.add_argument("-k", "--noise-columns", type=int, default=3, help="Noise columns appended per fit")
    parser.add_argument("-d", "--days", type=int, default=DEFAULT_DAYS, help="Table days to read (the cache must hold at least this many)")
    parser.add_argument("--variants", default="", help=f"Comma-separated subset of {','.join(VARIANT_KEYS)}; default all")
    parser.add_argument("--seed", default="1",
                        help='Seed of the noise columns and their sources. "weekly" = a fresh one every ISO week (the Sunday plan, '
                             'since 13 Oct 2026: with a fixed seed the same rows were drawn as noise sources every week); a number reproduces a run')
    parser.add_argument("--tolerate-rows", type=int, default=7,
                        help="Accept a cached table at most this many draws behind the data file (default 7: Sunday after a Saturday chain)")
    parser.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS,
                        help="Rows (whole days) the permutation importance is computed on, per side")
    args = parser.parse_args()

    games = [g.strip() for g in args.games.split(",") if g.strip()]
    unknown = [g for g in games if g not in GAME_CONFIG]
    if unknown:
        print(f"Unknown game(s), ignoring: {unknown}")
    games = [g for g in games if g in GAME_CONFIG]
    variant_keys = [v.strip() for v in args.variants.split(",") if v.strip()]
    unknown_variants = [v for v in variant_keys if v not in VARIANT_KEYS]
    if unknown_variants:
        print(f"Unknown variant(s), ignoring: {unknown_variants}")
    variant_keys = [v for v in variant_keys if v in VARIANT_KEYS]

    if is_running():
        print("Another instance is already running. Exiting.")
        sys.exit(1)
    if not create_lock():
        print("Failed to create lock file. Exiting.")
        sys.exit(1)
    install_sigterm_handler()

    path = os.getcwd()
    started = time.time()
    try:
        # A malformed lockbox.json stops the run here, as it stops the trainer
        # and the quantum tuner - a control that silently used the lockbox
        # would be worse than no control.
        try:
            lockbox = load_lockbox(path)
        except ValueError as e:
            print(f"LOCKBOX ERROR: {e}")
            sys.exit(1)
        if lockbox:
            print(f"Under the {describe_lockbox(lockbox)}: its days are withheld from every table")
        seed = control_seed(args.seed)      # once per run: a run past midnight keeps one week's seeds for every game
        written = 0
        for game in games:
            try:
                record = run_game(game, GAME_CONFIG[game], path, args.days, args.repeats, args.noise_columns, seed,
                                  variant_keys, args.tolerate_rows, args.max_rows, lockbox=lockbox)
                written += 1 if record else 0
            except Exception as e:
                print(f"{game}: control failed - {e}")
    finally:
        remove_lock()
    print(f"\nDone in {time.time() - started:.0f}s")
    # A run that wrote no game's record is a failed run, not a quiet one (15 Nov 2026: on the CPU worker every table
    # was refused - the worker had no Chronos, so it expected another set of models - and the job ended with status 0).
    if games and not written:
        print(f"NOTHING WRITTEN: none of the {len(games)} game(s) had a usable table - see the lines above")
        sys.exit(1)


def _self_check():
    """
    The control reads a table by its rows' dates (20 Dec 2026), from year files to the record, in a temporary folder:
    python3 -c 'import IrrelevantFeatureControl; IrrelevantFeatureControl._self_check()'
    Twelve draws, a table of the newest six, a lockbox on two of them; then a draw is inserted before the lockbox
    edge and one appended. One logistic fit per case, nothing else; the table's own rules are
    TrainMetaLearner._self_check.
    """
    import contextlib
    import io
    import tempfile
    from src.Lockbox import parse as parse_lockbox
    from TrainMetaLearner import _check_history, _check_write_history, meta_table_cache_path, save_meta_score_table
    import joblib

    # table_lag: the record's count, by date and by position
    days = ["2026-07-01", "2026-07-02", "2026-07-03", "2026-07-04", "2026-07-05"]
    assert table_lag(5, 3, days, {"dated_by": "position"}) == (1, None, "position"), "by position: the distance to the file's end, as before"
    assert table_lag(5, 3, days, {"dated_by": "date", "appended": ["2026-07-05"], "inserted": ["2026-07-02"]}) == (2, 1, "date")
    assert table_lag(5, 1, days, {"dated_by": "date", "appended": [], "inserted": ["2026-07-01", "2026-07-03"]}) == (4, 1, "date"), \
        "only the draws inserted before the newest row that is left are inserted before it; the later one is among those after it"
    assert table_lag(5, None, days, {"dated_by": "date", "appended": [], "inserted": []}) == (None, None, "date")

    module = globals()
    cfg = GAME_CONFIG["lotto"]
    history = _check_history(datetime(2026, 6, 3), 12)                 # 3 Jun ... 11 Jul 2026, rows 6-11 in the table
    box = parse_lockbox({"from": "2026-07-01", "to": "2026-07-05"})    # the draws of 1 and 4 July
    now = sorted(history + [datetime(2026, 6, 30), datetime(2026, 7, 15)])
    rng = np.random.default_rng(7)
    saved_dir = module["RESULT_DIR"]
    try:
        for stored_dates in (history, None):
            with tempfile.TemporaryDirectory() as root:
                module["RESULT_DIR"] = os.path.join(root, "features")
                dataPath = _check_write_history(root, "lotto", history, 7)
                names = expected_model_names(dataPath, {}, is_positional=False, game="lotto")
                rows = [{"index": i, "day": f"{history[i]:%Y-%m-%d}", "actual": sorted((i + c) % 9 + 1 for c in range(6)),
                         **{f"{name}_scores": {n: float(rng.random()) for n in range(cfg["min"], cfg["max"] + 1)} for name in names}}
                        for i in range(6, 12)]
                _check_write_history(root, "lotto", now, 7)
                # which draws the table was collected on (2027-01-02): the file's own draws of the table's twelve days,
                # found by date for the dated table and by place for the one without dates
                in_file = history_draw_digests(dataPath, 14)
                assert len(in_file) == 14 and len(set(in_file)) > 1, in_file
                collected_on = [in_file[now.index(day)] for day in history] if stored_dates else in_file[:12]
                save_meta_score_table(root, "lotto", rows, names, 6, 12, {}, dates=stored_dates, draws=collected_on)

                said = io.StringIO()
                with contextlib.redirect_stdout(said):
                    loaded = load_table("lotto", cfg, root, 6, 7)
                    kept, locked = lockbox_split(loaded[0], loaded[5], box)
                    record = run_game("lotto", cfg, root, 6, 1, 1, 1, ["logistic"], 7, DEFAULT_MAX_ROWS, lockbox=box)
                table = record["table"]
                assert table["draws_in_file"] == 14 and table["lockbox_days_withheld"] == 2 and table["days"] == 4, table
                assert "auc" in json.dumps(record["variants"]["logistic"]).lower() and "error" not in record["variants"]["logistic"], record["variants"]
                with open(os.path.join(root, "features", "lotto.json")) as handle:
                    assert json.load(handle)["table"] == table, "the record is written where RESULT_DIR says"
                if stored_dates:
                    assert [r["day"] for r in locked] == ["2026-07-01", "2026-07-04"], "the lockbox withholds its own two draws"
                    assert [r["day"] for r in kept] == ["2026-06-24", "2026-06-27", "2026-07-08", "2026-07-11"], kept
                    assert (table["newest_index"], table["behind_file_by"], table["inserted_before"], table["rows_dated_by"]) == (12, 2, 1, "date"), table
                    assert "1 appended after its newest row, 1 inserted before it (2026-06-30" in said.getvalue(), said.getvalue()
                else:
                    # a table written before 20 Dec 2026: by position, as it was - the draw of 1 July is kept, and the run says so
                    assert [r["day"] for r in locked] == ["2026-07-04", "2026-07-08"] and "2026-07-01" in [r["day"] for r in kept], locked
                    assert (table["newest_index"], table["behind_file_by"], table["inserted_before"], table["rows_dated_by"]) == (11, 2, None, "position"), table
                    assert "the table carries no dates" in said.getvalue() and "dated by their position" in said.getvalue(), said.getvalue()

                # a lockbox on the table's newest row (20 Dec 2026): the count starts at the newest row left after the split,
                # so the withheld rows after it count as behind; by position inserted_before is null in the record
                with contextlib.redirect_stdout(io.StringIO()):
                    record = run_game("lotto", cfg, root, 6, 1, 1, 1, ["logistic"], 7, DEFAULT_MAX_ROWS,
                                      lockbox=parse_lockbox({"from": "2026-07-08", "to": "2026-07-12"}))
                table = record["table"]
                lag = (table["newest_index"], table["lockbox_days_withheld"], table["behind_file_by"], table["inserted_before"])
                if stored_dates:
                    # 8 and 11 July withheld; from 4 July (row 10): 8 Jul, 11 Jul, 15 Jul after it, 30 Jun inserted before it
                    assert lag == (10, 2, 4, 1), table
                else:
                    # by position the table's rows are rows 6-11 of the file: 8 July (row 11) withheld; 11 and 15 July after row 10
                    assert lag == (10, 1, 3, None), table
                    with open(os.path.join(root, "features", "lotto.json")) as handle:
                        assert '"inserted_before": null' in handle.read()

                # the draws (2027-01-02). A table collected on one other draw - another history on the same days - gives
                # no record, and neither does a table that does not say which draws it was collected on; the reader
                # without the draws (the control until that day) took both
                cache_file = meta_table_cache_path(root, "lotto", meta_table_kind("lotto"))
                table_as_saved = joblib.load(cache_file)
                for label, stored, reason in (("another draw", collected_on[:3] + ["f" * 16] + collected_on[4:], "collected on other draws"),
                                              ("no digests", None, "does not say which draws it was collected on")):
                    other = {key: value for key, value in table_as_saved.items() if key != "history_draws"}
                    if stored is not None:
                        other["history_draws"] = stored
                    joblib.dump(other, cache_file)
                    said = io.StringIO()
                    with contextlib.redirect_stdout(said):
                        assert run_game("lotto", cfg, root, 6, 1, 1, 1, ["logistic"], 7, DEFAULT_MAX_ROWS, lockbox=box) is None, label
                        without = load_meta_score_table(root, "lotto", 6, 14, {}, meta_table_kind("lotto"), model_names=names,
                                                        tolerate_rows=7, dates=now)
                    assert reason in said.getvalue() and "no usable cached meta-learner table" in said.getvalue(), (label, said.getvalue())
                    assert without is not None, f"{label}: the control - a reader that holds no draws still takes this table"
                joblib.dump(table_as_saved, cache_file)

                if stored_dates:
                    # a draw of the table's history gone from the file: no record, and the reason is in the log
                    _check_write_history(root, "lotto", [d for d in now if f"{d:%Y-%m-%d}" != "2026-06-13"], 7)
                    said = io.StringIO()
                    with contextlib.redirect_stdout(said):
                        assert run_game("lotto", cfg, root, 6, 1, 1, 1, ["logistic"], 7, DEFAULT_MAX_ROWS, lockbox=box) is None
                    assert "a draw of 2026-06-13" in said.getvalue() and "no usable cached meta-learner table" in said.getvalue(), said.getvalue()
    finally:
        module["RESULT_DIR"] = saved_dir
    print("IrrelevantFeatureControl self-check OK: a dated table's rows are placed by date before the lockbox takes its days, "
          "the record counts the inserted draws, a table without dates reads as before, and a table of other draws "
          "or without its draws' digests gives no record")


if __name__ == "__main__":
    main()
