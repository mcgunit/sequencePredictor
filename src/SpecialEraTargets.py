"""
The deep-learning rows' special head under the special era (21 Dec 2026).

The seven deep-learning rows (LSTM, TCN, Transformer, GNN, UnifiedLstmTcn, UnifiedLstmGruTcn, Autoencoder) read
whole rows: the main numbers and the special column(s) of every draw in their window. The special column's rules
changed while the main numbers' did not (Helpers.SPECIAL_ERA_START): the VikingLotto viking was 1-8 until 2 Jun 2021
and is 1-5 since 9 Jun 2021, the Euromillions stars 1-9 and 1-11 before 27 Sep 2016. Until today the special head
trained on the special value of every window's target draw, so the pre-era vikings 6-8 were targets of three classes
that can no longer be drawn, and the head had eight classes.

Since 21 Dec 2026:

  special_head_labels   the head's classes are today's special range (Helpers.special_rule_labels): VikingLotto
                        five classes, Euromillions twelve, EuroDreams five, Joker+ twelve. Only VikingLotto
                        changes (8 -> 5), so its weights fingerprint (specialNumClasses) changes and every
                        VikingLotto deep-learning row trains fresh once.
  special_head_targets  the special head's one-hot targets, with an all-zero row for every window whose target
                        draw lies before the special era start (when the newest draw read lies inside the era - the
                        rule of Helpers.load_data for the special-only fits; a deep rebuild whose newest draw
                        predates the era keeps those windows) and for every window whose special value is not one
                        of the head's classes. Such a value never reaches a one-hot encoder. The main head keeps
                        every window.
  special_loss          the special head's loss: categorical cross-entropy (label smoothing as the row's) times 0
                        on an all-zero target row, so a masked window adds nothing to the loss, its gradient,
                        val_loss or the warm-start guard's evaluate. A masked window still counts in Keras'
                        sum_over_batch_size denominator, as a zero sample weight would.
  special_learning_check
                        src/LearningCheck.learning_check with the masked windows left out of the special head:
                        its training frequencies are those of the windows it trained on, and the validation
                        windows read are those whose special target counts, oldest first. So the reading of the
                        special numbers (specialReading, 2026-12-29) never scores a masked window; the main
                        numbers' own (inputReading) reads the same windows as before. Without masked windows it
                        is learning_check itself.

    python3 -m src.SpecialEraTargets     # self-check (TensorFlow on CPU, about a minute)
"""

import os
import sys

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.append(_here)

import keras
from keras import ops

from LearningCheck import (learning_check, facts_line, check_predictions, check_training, training_line, _split_heads,
                           _loss_smoothing, MIN_WINDOWS, UNCHECKED)

_REGISTERED_NAME = "sequencePredictor>MaskedCategoricalCrossentropy"


class MaskedCategoricalCrossentropy(keras.losses.Loss):
    """Categorical cross-entropy that is 0 on an all-zero target row (a masked window, 21 Dec 2026). label_smoothing
    is an attribute, as on keras' CategoricalCrossentropy: LearningCheck reads it to smooth the baseline alike."""

    def __init__(self, label_smoothing=0.0, name="masked_categorical_crossentropy", reduction="sum_over_batch_size",
                 dtype=None):
        super().__init__(name=name, reduction=reduction, dtype=dtype)
        self.label_smoothing = float(label_smoothing or 0.0)

    def call(self, y_true, y_pred):
        y_pred = ops.convert_to_tensor(y_pred)
        y_true = ops.cast(y_true, y_pred.dtype)
        loss = keras.losses.categorical_crossentropy(y_true, y_pred, label_smoothing=self.label_smoothing)
        present = ops.cast(ops.sum(y_true, axis=-1) > 0, loss.dtype)
        return loss * present

    def get_config(self):
        config = super().get_config()
        config.update({"label_smoothing": self.label_smoothing})
        return config


# One class whatever the import path (src.SpecialEraTargets or SpecialEraTargets): a model saved with either loads
# with load_model(compile=True) once this module is imported, which every deep-learning row file does.
_existing = keras.saving.get_registered_object(_REGISTERED_NAME)
if _existing is not None:
    MaskedCategoricalCrossentropy = _existing
else:
    keras.saving.register_keras_serializable(package="sequencePredictor", name="MaskedCategoricalCrossentropy")(
        MaskedCategoricalCrossentropy)


def special_loss(label_smoothing=0.0):
    """The special head's loss (21 Dec 2026): zero on the windows special_head_targets masks."""
    return MaskedCategoricalCrossentropy(label_smoothing=label_smoothing)


def special_head_labels(helpers, dataPath):
    """The special head's classes: today's special range (Helpers.special_rule_labels, 21 Dec 2026)."""
    return np.asarray(helpers.special_rule_labels(dataPath))


def draws_kept(helpers, dataPath, numbers, main_digits, num_classes, dates=None):
    """
    Per draw of `numbers` (0-based, as the row normalised them; dates aligned, Helpers.last_loaded_dates): whether
    its special value(s) may be a special-head target. False for a draw before the special era start when the newest
    draw lies inside the era, and for a special value outside 0..num_classes-1.
    """
    numbers = np.asarray(numbers)
    special = numbers[:, main_digits:]
    keep = np.all((special >= 0) & (special < num_classes), axis=1)
    era = helpers.special_era_start(dataPath)
    if era is not None and len(numbers):
        if dates is None or len(dates) != len(numbers):
            print(f"Special-era targets: {0 if dates is None else len(dates)} dates for {len(numbers)} draws - "
                  f"the special era cannot be applied, only the class range")
        elif dates[-1] >= era:
            keep &= np.array([d >= era for d in dates], dtype=bool)
    return keep


def special_head_targets(helpers, dataPath, numbers, y, y_val, main_digits, num_classes, window_size, dates=None,
                         label=""):
    """
    (y_special, y_val_special, train_keep, val_keep): the special head's one-hot targets for run()'s windows (y and
    y_val as validationSplit.split_sequences built them from `numbers`), all-zero on a masked window, and the masks.
    A training window's target is draw window_size + i; the validation windows' targets are always the newest
    len(y_val) draws (every branch of split_sequences) - checked against the targets themselves.
    """
    numbers = np.asarray(numbers)
    y = np.asarray(y)
    y_val = np.asarray(y_val)
    n = len(numbers)
    train_idx = window_size + np.arange(len(y))
    val_idx = n - len(y_val) + np.arange(len(y_val))
    if (len(y) and (train_idx[-1] >= n or not np.array_equal(numbers[train_idx], y))) or \
            (len(y_val) and not np.array_equal(numbers[val_idx], y_val)):
        raise ValueError("special-era targets: the windows' targets do not line up with the draws")
    keep = draws_kept(helpers, dataPath, numbers, main_digits, num_classes, dates)
    train_keep, val_keep = keep[train_idx], keep[val_idx]

    def one_hot(targets, kept):
        out = np.zeros((len(targets), targets.shape[1] - main_digits, num_classes), dtype="float32")
        if kept.any():
            out[kept] = np.eye(num_classes, dtype="float32")[targets[kept, main_digits:].astype(int)]
        return out

    y_special, y_val_special = one_hot(y, train_keep), one_hot(y_val, val_keep)
    masked, masked_val = int((~train_keep).sum()), int((~val_keep).sum())
    if masked or masked_val:
        era = helpers.special_era_start(dataPath)
        print(f"Special-era targets ({label}): {masked} of {len(y)} training and {masked_val} of {len(y_val)} "
              f"validation windows carry no special target (a draw before {era.date() if era else 'the era'} or a "
              f"special value outside the {num_classes} classes) - zero special loss there; the main head keeps "
              f"every window")
    return y_special, y_val_special, train_keep, val_keep


def special_learning_check(model, X_val, train_targets, val_targets, main_digits, train_keep=None, val_keep=None,
                           label="", X_train=None, served=None, offset=0):
    """
    learning_check (src/LearningCheck.py) with the masked windows left out of the special head (21 Dec 2026).
    Without a masked window, or without a special head, it is learning_check itself. Otherwise:

      validation windows  the windows whose special target counts are read, for both heads (one ticket per window);
                          the main head's training frequencies are those of every training window, the special
                          head's those of the windows it trained on
      no validation       (validation share 0) the training check reads the windows whose special target counts,
                          both heads' counts on those same windows (its margin stays 0)

    Returns None, with one log line, when it cannot be computed - as learning_check does.
    """
    train_targets = np.asarray(train_targets, dtype=int)
    val_targets = np.asarray(val_targets, dtype=int)
    special = train_targets.ndim == 2 and train_targets.shape[1] > main_digits
    if (not special or train_keep is None or val_keep is None
            or (np.all(train_keep) and np.all(val_keep))):
        return learning_check(model, X_val, train_targets, val_targets, main_digits, label=label, X_train=X_train,
                              served=served, offset=offset)
    train_keep = np.asarray(train_keep, dtype=bool)
    val_keep = np.asarray(val_keep, dtype=bool)
    note = (f" (special head on {int(train_keep.sum())} of {len(train_keep)} training windows, "
            f"{int(val_keep.sum())} of {len(val_keep)} validation windows: the rest carry no special target)")
    try:
        smooth_main, smooth_special = _loss_smoothing(model, "main_output"), _loss_smoothing(model, "special_output")
        if len(val_targets) == 0:
            if X_train is None or not train_keep.any():
                print(f"Learning check ({label}): no validation windows and no training window with a special "
                      f"target{note} - not checked")
                return dict(UNCHECKED)
            read = train_targets[train_keep]
            outputs = _split_heads(model.predict(np.asarray(X_train)[train_keep], verbose=0), main_digits)
            heads = [(outputs[0], read[:, :main_digits], read[:, :main_digits], smooth_main),
                     (outputs[1], read[:, main_digits:], read[:, main_digits:], smooth_special)]
            served_heads = None if served is None else _split_heads(served, main_digits)
            result = check_training(heads, served_heads, int(offset))
            print(training_line(label, result) + note)
            return result
        if not val_keep.any() or not train_keep.any():
            print(f"Learning check ({label}) skipped: no window with a special target on one side{note}")
            return None
        outputs = model.predict(np.asarray(X_val)[val_keep], verbose=0)
        if not isinstance(outputs, (list, tuple)):
            outputs = [outputs]
        read = val_targets[val_keep]
        heads = [(outputs[0], train_targets[:, :main_digits], read[:, :main_digits], smooth_main),
                 (outputs[1], train_targets[train_keep][:, main_digits:], read[:, main_digits:], smooth_special)]
        result = check_predictions(heads)
        if result["verdict"] == "unchecked":
            print(f"Learning check ({label}): only {result['windows']} validation windows (under {MIN_WINDOWS}) - "
                  f"unchecked; val_loss {result['valLoss']:.4f} against {result['baselineLoss']:.4f} for the training "
                  f"frequencies (margin {result['margin']:.4f}){note}")
            return result
        print(f"Learning check ({label}): val_loss {result['valLoss']:.4f} against {result['baselineLoss']:.4f} for the "
              f"training frequencies (margin {result['margin']:.4f}) - {result['verdict']}; the same argmax ticket on "
              f"{result['sameTicket']:.0%} of {result['windows']} validation windows"
              f"{' (input-blind)' if result['inputBlind'] else ''}{facts_line(result)}{note}")
        return result
    except Exception as e:
        print(f"Learning check ({label}) skipped: {e}")
        return None


def _write_vikinglotto(folder, draws=70, start=None):
    """A VikingLotto-like history: weekly draws from 24 Mar 2021, six mains of 1-48 and a viking of 6-8 before
    9 Jun 2021 (eleven draws), 1-5 since. Returns the rows (date, values)."""
    from datetime import date, timedelta
    start = start or date(2021, 3, 24)
    rng = np.random.default_rng(3)
    rows = []
    for i in range(draws):
        day = start + timedelta(days=7 * i)
        mains = sorted(int(v) for v in rng.choice(np.arange(1, 49), size=6, replace=False))
        viking = 6 + i % 3 if day < date(2021, 6, 9) else 1 + int(rng.integers(0, 5))
        rows.append((day, mains + [viking]))
    os.makedirs(folder, exist_ok=True)
    by_year = {}
    for day, values in rows:
        by_year.setdefault(day.year, []).append(";".join([day.isoformat()] + [str(v) for v in values]))
    for year, lines in by_year.items():
        with open(os.path.join(folder, f"vikinglotto-gamedata-NL-{year}.csv"), "w", encoding="utf-8") as handle:
            handle.write("Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Nummer 6;Viking\n" + "\n".join(lines) + "\n")
    return rows


def _self_check():
    import json
    import tempfile
    from datetime import date
    from Helpers import Helpers
    import ValidationSplit as validationSplit

    helpers = Helpers()
    # 1. the loss: zero on an all-zero target row, the plain cross-entropy elsewhere, smoothing kept and serialised
    rng = np.random.default_rng(0)
    probs = rng.random((6, 1, 5)).astype("float32")
    probs /= probs.sum(axis=-1, keepdims=True)
    targets = np.eye(5, dtype="float32")[rng.integers(0, 5, size=(6, 1))]
    targets[:2] = 0.0
    for smoothing in (0.0, 0.1):
        per = keras.losses.categorical_crossentropy(targets, probs, label_smoothing=smoothing).numpy()
        got = float(special_loss(smoothing)(targets, probs))
        want = float((per * (targets.sum(axis=-1) > 0)).mean())
        assert abs(got - want) < 1e-6, (smoothing, got, want)
        assert abs(float(special_loss(smoothing)(targets[:2], probs[:2]))) < 1e-9, "masked windows add no loss"
    loss = special_loss(0.05)
    assert loss.label_smoothing == 0.05
    again = keras.saving.deserialize_keras_object(keras.saving.serialize_keras_object(loss))
    assert isinstance(again, MaskedCategoricalCrossentropy) and again.label_smoothing == 0.05

    with tempfile.TemporaryDirectory() as root:
        folder = os.path.join(root, "vikinglotto")
        rows = _write_vikinglotto(folder, draws=120)   # 24 held back: under 20 nothing is (2026-12-28, src/ValidationSplit.py)
        # 2. the head's classes: today's 1-5 (SPECIAL_UNIQUE_LABELS keeps the 1-8 a whole-history load can hold)
        labels = special_head_labels(helpers, folder)
        assert list(labels) == [1, 2, 3, 4, 5], labels
        assert list(special_head_labels(helpers, os.path.join(root, "euromillions"))) == list(range(1, 13))

        # 3. the targets: the windows whose target draw predates 9 Jun 2021 are all-zero, the rest one-hot of 5
        numbers = helpers.load_data(folder)[5]
        dates = list(helpers.last_loaded_dates)
        assert numbers.shape == (120, 7) and int(numbers[:, -1].max()) == 8
        numbers = numbers - 1
        window = 5
        split = validationSplit.split_index(len(numbers), 0.2, window, False)
        X, y, X_val, y_val = validationSplit.split_sequences(helpers.create_sequences, numbers, split, window, False)
        y_special, y_val_special, train_keep, val_keep = special_head_targets(
            helpers, folder, numbers, y, y_val, 6, 5, window, dates, label="self-check")
        pre_era = np.array([d < date(2021, 6, 9) for d, _ in rows])[window:window + len(y)]
        assert pre_era.sum() == 6 and np.array_equal(~train_keep, pre_era), (pre_era, train_keep)
        assert y_special.shape == (len(y), 1, 5) and val_keep.all() and y_val_special.shape == (len(y_val), 1, 5)
        assert np.all(y_special[~train_keep] == 0) and np.all(y_special[train_keep].sum(axis=-1) == 1)
        assert np.array_equal(y_special[train_keep].argmax(axis=-1), y[train_keep, 6:])
        # a deep rebuild whose newest draw predates the era keeps its in-range windows; 6-8 never reach a class
        early = numbers[:11]
        Xe, ye = helpers.create_sequences(early, window_size=3)
        ys, _, kept, _ = special_head_targets(helpers, folder, early, ye, ye[:0], 6, 5, 3, dates[:11])
        assert not kept.any() and np.all(ys == 0), "a viking of 6-8 is no class of the 5"
        try:
            special_head_targets(helpers, folder, numbers, y[1:], y_val, 6, 5, window, dates)
            raise AssertionError("misaligned windows must fail")
        except ValueError:
            pass

        # 4. the learning check reads the special head on the windows it trained on: on the same predictions,
        #    check_predictions over the kept windows only, and no IndexError for a viking of 8
        class Fixed:
            loss = {"main_output": special_loss(0.0), "special_output": special_loss(0.05)}

            def predict(self, x, verbose=0):
                k = len(x)
                return [np.full((k, 6, 48), 1.0 / 48), np.full((k, 1, 5), 0.2)]
        mixed_val = np.concatenate([y[:3], y_val])            # three pre-era windows among the validation windows
        mixed_keep = np.concatenate([train_keep[:3], val_keep])
        X_mixed = np.concatenate([X[:3], X_val])
        got = special_learning_check(Fixed(), X_mixed, y, mixed_val, 6, train_keep, mixed_keep, label="self-check")
        want = check_predictions([(np.full((len(y_val), 6, 48), 1.0 / 48), y[:, :6], y_val[:, :6], 0.0),
                                  (np.full((len(y_val), 1, 5), 0.2), y[train_keep][:, 6:], y_val[:, 6:], 0.05)])
        assert got == want, (got, want)
        assert learning_check(Fixed(), X_mixed, y, mixed_val, 6) is None, "unmasked, a viking of 8 breaks the check"

        # 4b. the reading of the special numbers (2026-12-29) over masked windows among the validation windows: the same
        #     as with those windows never there - in their place in time, whatever the row said on them - and of the
        #     special head, the main one's staying what it is on the same windows
        import LearningCheck as lc
        rng = np.random.default_rng(5)
        vikings = np.zeros(400, dtype=int)
        for t in range(1, 400):
            vikings[t] = (vikings[t - 1] + 1) % 5 if rng.random() < 0.6 else rng.integers(0, 5)
        mains = np.sort(np.argsort(rng.random((400, 48)), axis=1)[:, :6], axis=1)
        rows_all = np.concatenate([mains, vikings[:, None]], axis=1)
        keep = np.ones(400, dtype=bool)
        keep[[3, 40, 310, 311, 333, 360]] = False
        rows_all[~keep, 6] = 7                       # a viking of 8: no class of the head
        special_out = np.full((400, 1, 5), 0.1)
        special_out[np.arange(1, 400), 0, (vikings[:-1] + 1) % 5] = 0.6
        special_out[~keep] = [0.96, 0.01, 0.01, 0.01, 0.01]
        main_out = np.exp(rng.normal(0, 0.3, (400, 6, 48)))
        main_out /= main_out.sum(axis=-1, keepdims=True)

        class Table:
            loss = {"main_output": special_loss(0.0), "special_output": special_loss(0.0)}

            def predict(self, x, verbose=0):
                return [main_out[np.asarray(x)[:, 0]], special_out[np.asarray(x)[:, 0]]]
        where = np.arange(400)[:, None]
        era = special_learning_check(Table(), where[300:], rows_all[:300], rows_all[300:], 6, keep[:300], keep[300:], label="self-check")
        kept = np.arange(300, 400)[keep[300:]]
        assert era["specialReading"] == lc.special_reading(special_out[kept], rows_all[:300][keep[:300]][:, 6:], rows_all[kept][:, 6:]), era
        assert era["specialReading"]["reads"] is True and era["specialReading"]["draws"] == len(kept) == 96, era
        assert era["inputReading"] == lc.input_reading(main_out[kept], rows_all[:300, :6], rows_all[kept, :6]) and era["inputReading"]["reads"] is False
        # another order of the windows is another reading: what a row said before a draw is what it is held against
        turned = lc.special_reading(special_out[kept[::-1]], rows_all[:300][keep[:300]][:, 6:], rows_all[kept[::-1]][:, 6:])
        assert turned["z"] != era["specialReading"]["z"], turned
        few = special_learning_check(Table(), where[300:], rows_all[:300], rows_all[300:], 6, keep[:300],
                                     keep[300:] & (np.arange(100) < 21), label="self-check")
        assert few["verdict"] == "unchecked" and few["specialReading"] is None, few
        assert got["specialReading"]["z"] == 0.0, "one output on every window reads exactly 0"
        trained = special_learning_check(Fixed(), X_val[:0], y, y_val[:0], 6, train_keep, val_keep[:0],
                                         label="self-check", X_train=X)
        assert trained["basis"] == "training" and trained["training"]["windows"] == int(train_keep.sum()), trained
        assert special_learning_check(Fixed(), X_val, y, y_val, 6, np.ones(len(y), bool), val_keep)["windows"] \
            == learning_check(Fixed(), X_val, y, y_val, 6)["windows"]

        # 5. a deep-learning row trains on it: no IndexError, a special head of 5 classes, zero special loss on the
        #    masked windows, the fingerprint says 5
        from LSTM import LSTMModel
        model_dir = os.path.join(root, "models")
        row = LSTMModel()
        row.setDataPath(folder)
        row.setModelPath(model_dir)
        row.setEpochs(2)
        row.setBatchSize(16)
        row.setWindowSize(window)
        row.setPredictionWindowSize(window)
        row.setLoadModelWeights(False)
        row.setApplyLabelSmoothing(True)
        prediction, combined = row.run(name="vikinglotto", specialColumnCount=1)
        assert len(combined) == 48 + 5 and combined[-5:] == [1, 2, 3, 4, 5], combined
        with open(os.path.join(model_dir, "model_vikinglotto.keras.fingerprint.json")) as handle:
            assert json.load(handle)["specialNumClasses"] == 5
        # the saved model compiled its special head with this loss (load_model(compile=True) itself stops at the
        # rows' bound-method metrics, as before today), so the loss is read from the saved config and recompiled
        import zipfile
        with zipfile.ZipFile(os.path.join(model_dir, "model_vikinglotto.keras")) as archive:
            saved = json.loads(archive.read("config.json"))["compile_config"]["loss"]["special_output"]
        assert saved["registered_name"] == _REGISTERED_NAME and saved["config"]["label_smoothing"] == row.labelSmoothing
        model = keras.saving.load_model(os.path.join(model_dir, "model_vikinglotto.keras"), compile=False)
        assert model.output_shape[1] == (None, 1, 5), model.output_shape
        model.compile(loss={"main_output": keras.losses.CategoricalCrossentropy(),
                            "special_output": keras.saving.deserialize_keras_object(saved)})
        main_part = np.eye(48, dtype="float32")[y[:, :6]]
        masked = model.evaluate(X[~train_keep], {"main_output": main_part[~train_keep],
                                                "special_output": y_special[~train_keep]},
                                verbose=0, return_dict=True)
        special_key = next(k for k in masked if k.startswith("special_output") and k.endswith("loss"))
        assert abs(masked[special_key]) < 1e-7, masked
        whole = model.evaluate(X[train_keep], {"main_output": main_part[train_keep],
                                              "special_output": y_special[train_keep]}, verbose=0, return_dict=True)
        assert whole[special_key] > 0.1, whole
    print("SpecialEraTargets self-check OK: VikingLotto special head of 5 classes; windows whose target draw predates "
          "9 Jun 2021 (vikings 6-8) carry an all-zero target and zero special loss, the main head keeps them; the "
          "learning check reads the special head on the windows it trained on")


if __name__ == "__main__":
    _self_check()
