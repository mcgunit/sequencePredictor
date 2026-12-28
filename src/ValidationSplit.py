"""
The validation share of a deep-learning row (15 Dec 2026).

Every deep-learning row held the newest 20% of its draws back from training: the validation draws, on which early
stopping, the learning-rate steps, the best-epoch weights, the warm-start guard and the learning check are read. The
share is now a setting of the row (bestParams "<prefix>_validationShare", the two LSTM rows "validationShare"),
from 0 to 0.5, 0.2 when not set:

  0.2   as before, to the draw (split_index keeps int(n * 0.8))
  0     no draw is held back: the row trains on every draw up to the newest one. Nothing is validated then, so
          - training is steered by the loss on the training draws (monitor(): "loss" instead of "val_loss"),
            which keeps falling as the row memorises: the patience rules end training when it stalls, else the
            epochs or the time budget do
          - the warm-start guard has nothing to compare on and is off (Helpers.fit_with_warm_start_guard)
          - the learning check cannot be made: the row carries UNCHECKED instead of a verdict, so that an older
            'counts-only' or 'learns' label does not stay on the pages as if it were still measured. Since
            20 Dec 2026 the row is read on its training draws instead (src/LearningCheck.check_training): that
            can say 'counts-only' (on its training draws), never 'learns'; else it stays 'unchecked' with the numbers
        This is asked for knowingly (flexibility over the overfitting risk). A backtest still measures such a row
        honestly: it predicts draws that came after everything it trained on.

One rule for every row, served, tuned and backtested alike (2026-12-28): the validation windows are the ones whose
TARGET is a held-back draw, one per held draw, with an input that reaches back into the training draws (strict_val
False). No target is ever trained on, and the inputs are draws the row would have at that moment anyway. Until then the
six rows but the LSTM were served on strict windows (inputs after the split as well) while the tuner, its gate and the
backtest read these: the same training draws, but other windows for early stopping, the best epoch, the warm-start guard
and the learning check (Vikinglotto's Transformer: 34 served, 64 in the tuner), so their numbers did not compare. The
strict windows can still be asked for (strict_val=True); nothing does.

When the split gives fewer than MIN_WINDOWS such windows (cryptomonth's ~57 draws: 12), or no training window before it,
nothing is held back (2026-12-28, split_index): the check reads nothing on so few, early stopping would follow noise, and
the newest draws would be missing from the training. The row then trains on every draw, as with a share of 0. The six
rows were already served that way on cryptomonth; the LSTM rows, the tuner and the backtest held the 12 back until then.

Strict validation windows under MIN_WINDOWS (21 Dec 2026), for a caller that asks for them: when the LSTM's windows - inputs reaching back into the training draws, targets at or after the split,
one per held draw - give MIN_WINDOWS or more, the row falls back to those (strict_windows; split_sequences logs it),
e.g. sharesmonth's 2 strict windows at window 20 become about 23. Early stopping, the best epoch and the warm-start
guard were read on 1-2 windows before, and the learning check stamped such a row counts-only and input-blind on them.
When the fallback too gives fewer than MIN_WINDOWS (a short history such as cryptomonth's ~57 draws: 12 held), the
strict split stays as it was (21 Dec 2026): with no strict window the row trains on every draw (split_index returns
n) and is read on its training draws; with 1 to MIN_WINDOWS - 1 strict windows it keeps them, and the learning check
gives no verdict on them ('unchecked', too few validation windows: src/LearningCheck.check_predictions). Falling back
there would hold the newest draws back from training for a check that reads nothing and early stopping on noise.

The deep-learning tuner (HyperoptDeepLearning.py) scores a trial on its validation windows, so its trials always
hold 20% back, whatever the row serves.

    python3 -m src.ValidationSplit     # self-check
"""

import numpy as np

DEFAULT_SHARE = 0.2
MAX_SHARE = 0.5
# what a row trained without validation draws carries in place of a learning check
UNCHECKED = {"verdict": "unchecked", "reason": "no validation draws: the row trains on every draw", "windows": 0}
# the fewest windows a check is read on (20 Dec 2026, the learning check on the training draws; 21 Dec 2026 also on the
# validation windows): the 95% ticket line cannot be resolved below it (one window is more than 5%). Strict validation
# windows fewer than this fall back to the LSTM's windows when those reach it (strict_windows)
MIN_WINDOWS = 20


def _strict_count(n, index, window_size):
    """Strict validation windows of draws [index, n): inputs and target all at or after index."""
    return max(0, (n - index) - window_size)


def _reaching_count(n, index, window_size):
    """The LSTM's validation windows of draws [index, n): one per target at or after index with a full window."""
    return max(0, n - max(index, window_size))


def clamp_share(value):
    """The share as a number from 0 to MAX_SHARE; DEFAULT_SHARE for anything that is not one."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        return DEFAULT_SHARE
    return float(min(MAX_SHARE, max(0.0, value)))


def strict_windows(n, index, window_size, strict_val):
    """Whether the validation windows of draws [index, n) are built strictly (inputs after the split too). Never
    when not asked for. When asked for (21 Dec 2026): strict when that gives MIN_WINDOWS windows or more; else the
    LSTM's windows when those give MIN_WINDOWS or more; else strict as before the fallback (1-19 strict windows kept,
    none: split_index trains on every draw), since the fallback would then only hold draws back for no reading."""
    if not strict_val:
        return False
    if _strict_count(n, index, window_size) >= MIN_WINDOWS:
        return True
    if index <= window_size:
        # no training window before the split (21 Dec 2026): falling back would leave the row nothing to fit, where
        # the strict split trains on every draw (split_index) as before - e.g. 116 draws, share 0.5, window 60
        return True
    return _reaching_count(n, index, window_size) < MIN_WINDOWS


def split_index(n, share=DEFAULT_SHARE, window_size=0, strict_val=False):
    """
    The index of the first validation draw among n draws in time order; n when no draw is held back.
    Draws are held back only when they give MIN_WINDOWS validation windows or more and leave a training window before
    them (2026-12-28); else every draw is trained on. strict_val (validation windows built from validation draws only)
    needs more than window_size held draws, unless it falls back to the windows reaching back into the training draws
    (strict_windows, 21 Dec 2026: only when those give MIN_WINDOWS or more); without either every draw is trained on.
    """
    share = clamp_share(share)
    if share <= 0 or n <= 0:
        return n
    # 0.2 keeps the expression every row has always used, so no split moves by a draw
    index = int(n * 0.8) if share == DEFAULT_SHARE else int(n * (1.0 - share))
    held = n - index
    if held < 1:
        return n
    if not strict_val and (_reaching_count(n, index, window_size) < MIN_WINDOWS or index <= window_size):
        return n
    if strict_val and strict_windows(n, index, window_size, strict_val) and _strict_count(n, index, window_size) < 1:
        return n
    return index


def split_sequences(create_sequences, numbers, index, window_size, strict_val):
    """
    (X, y, X_val, y_val) as every row's run() built them: training windows from the draws before `index`, and the
    validation windows either from the draws after it only (strict_val, when that gives MIN_WINDOWS windows:
    strict_windows) or with inputs reaching back into the training draws and targets at or after `index`. With
    index == len(numbers) the validation arrays are empty, shaped like the training ones.
    """
    n = len(numbers)
    if index >= n:
        X, y = create_sequences(numbers, window_size=window_size)
        return X, y, X[:0], y[:0]
    if strict_val and not strict_windows(n, index, window_size, strict_val):
        print(f"Validation split: {n - index} held draws give {_strict_count(n, index, window_size)} strict validation "
              f"windows of {window_size} (fewer than {MIN_WINDOWS}) - the validation windows reach back into the "
              f"training draws instead, {_reaching_count(n, index, window_size)} of them")
        strict_val = False
    if strict_val:
        X, y = create_sequences(numbers[:index], window_size=window_size)
        X_val, y_val = create_sequences(numbers[index:], window_size=window_size)
        return X, y, X_val, y_val
    X, y = create_sequences(numbers[:index], window_size=window_size)
    start = max(0, index - window_size)
    X_val, y_val = create_sequences(numbers[start:], window_size=window_size)
    keep = np.where(np.arange(start + window_size, start + window_size + len(y_val)) >= index)[0]
    return X, y, X_val[keep], y_val[keep]


def has_validation(val_data):
    return val_data is not None and len(val_data) > 0


def monitor(val_data):
    """What the training callbacks watch: the validation loss, or the training loss when nothing is held back."""
    return "val_loss" if has_validation(val_data) else "loss"


def validation_pair(val_data, val_labels):
    """model.fit's validation_data: the pair, or None when nothing is held back."""
    return (val_data, val_labels) if has_validation(val_data) else None


if __name__ == "__main__":
    def sequences(data, window_size=10):
        X, y = [], []
        for i in range(len(data) - window_size):
            X.append(data[i:i + window_size])
            y.append(data[i + window_size])
        return np.array(X), np.array(y)

    numbers = np.arange(300).reshape(100, 3)
    window = 10

    # 0.2 is the split as it always was, in both validation styles (300 draws: 60 held, 50 strict windows of 10)
    long_numbers = np.arange(900).reshape(300, 3)
    assert split_index(100) == 80 and split_index(300, 0.2, window, True) == 240 and split_index(3333, 0.2) == int(3333 * 0.8)
    for strict in (True, False):
        X, y, X_val, y_val = split_sequences(sequences, long_numbers, 240, window, strict)
        assert X.shape == (230, window, 3) and y.shape == (230, 3), (X.shape, y.shape)
        assert (len(y_val) == 50 if strict else len(y_val) == 60) and y_val[-1][0] == 897, (strict, y_val.shape)
        assert all(int(t[0]) // 3 >= 240 for t in y_val), "a validation target before the split"
        assert max(int(t[0]) // 3 for t in y) == 239, "a training target at or after the split"
        if strict:
            assert int(X_val[0][0][0]) // 3 == 240, "a strict validation input before the split"

    # strict windows under MIN_WINDOWS (21 Dec 2026): they fall back to windows reaching back into the training draws
    # only when those give MIN_WINDOWS or more; else the strict split stays as it was. Window 10, 200 draws:
    #   held  strict  reaching   result
    #    31     21      31       strict, 21
    #    30     20      30       strict, 20
    #    29     19      29       reaching back, 29
    #    21     11      21       reaching back, 21
    #    20     10      20       reaching back, 20
    #    19      9      19       strict, 9 (the learning check reads them 'unchecked')
    #    12      2      12       strict, 2
    for held, strict_count, stays_strict, expected in ((31, 21, True, 21), (30, 20, True, 20), (29, 19, False, 29),
                                                        (21, 11, False, 21), (20, 10, False, 20), (19, 9, True, 9),
                                                        (12, 2, True, 2)):
        total = 200
        index = total - held
        data = np.arange(total * 3).reshape(total, 3)
        assert _strict_count(total, index, window) == strict_count and _reaching_count(total, index, window) == held
        assert strict_windows(total, index, window, True) == stays_strict, (held, strict_count)
        assert not strict_windows(total, index, window, False), "never strict when not asked for"
        X, y, X_val, y_val = split_sequences(sequences, data, index, window, True)
        first = index + (window if stays_strict else 0)
        assert len(y_val) == expected and int(y_val[0][0]) // 3 == first and y_val[-1][0] == total * 3 - 3, (held, y_val.shape)
        assert (int(X_val[0][0][0]) // 3 >= index) == stays_strict, (held, X_val[0][0])
        assert len(y) == index - window and max(int(t[0]) // 3 for t in y) == index - 1, "the training windows do not move"
        assert split_index(total, held / total, window, True) == index, (held, "the split does not move")
    # no strict window at all: reaching back when that gives MIN_WINDOWS (22 held of window 25: 22 windows), else every
    # draw is trained on (10 held of window 10, 19 held of window 19)
    assert not strict_windows(200, 178, 25, True) and split_index(200, 0.11, 25, True) == 178
    assert len(split_sequences(sequences, np.arange(600).reshape(200, 3), 178, 25, True)[3]) == 22
    assert split_index(100, 0.1, window, True) == 100 and split_index(100, 0.19, 19, True) == 100
    assert split_index(100, 0.2, 20, True) == 80, "20 held of window 20: no strict window, 20 reaching back"
    # no training window before the split (21 Dec 2026): never a fallback - 116 draws at 0.5 and window 60 hold 58
    # back (56 reaching back) but leave no training window, so every draw is trained on as before
    assert strict_windows(116, 58, 60, True) and split_index(116, 0.5, 60, True) == 116
    X, y, X_val, y_val = split_sequences(sequences, np.arange(348).reshape(116, 3), split_index(116, 0.5, 60, True), 60, True)
    assert len(y) == 56 and len(y_val) == 0
    assert not strict_windows(116, 61, 60, True) and split_index(116, 0.474, 60, True) == 61, "one training window: falls back"
    # one rule for served, tuned and backtested rows (2026-12-28): every row class reads the windows reaching back unless
    # asked otherwise, and the tuner asks for nothing of its own
    import os
    import re
    here = os.path.dirname(os.path.abspath(__file__))
    for row in ("LSTM", "TCN", "TransformerModel", "GNN", "UnifiedLstmTcn", "UnifiedLstmGruTcn", "AutoencoderAnomaly"):
        with open(os.path.join(here, f"{row}.py")) as handle:
            asked = re.findall(r"def run\(self, .*strict_val=(\w+)", handle.read())
        assert asked == ["False"], (row, asked, "a row served on other validation windows than the tuner's")
    with open(os.path.join(os.path.dirname(here), "HyperoptDeepLearning.py")) as handle:
        assert "strict_val=" not in handle.read(), "the tuner and the backtest train a row on its own windows"
    # ... no leakage: no validation target is a training target, every input ends right before its target
    X, y, X_val, y_val = split_sequences(sequences, long_numbers, 240, window, False)
    targets = {int(t[0]) // 3 for t in y}
    assert not targets & {int(t[0]) // 3 for t in y_val} and len(y_val) == 60 and max(targets) == 239
    assert all(int(x[-1][0]) // 3 == int(t[0]) // 3 - 1 and len(x) == window for x, t in zip(X_val, y_val))
    # ... and the training windows are the strict split's, so only what is read after an epoch moved
    strict = split_sequences(sequences, long_numbers, 240, window, True)
    assert np.array_equal(strict[0], X) and np.array_equal(strict[1], y)
    # fewer than MIN_WINDOWS held draws: nothing is held back (19 held: every draw; 20 held: 20 windows), nor when no
    # training window would be left
    assert split_index(200, 0.095, window) == 200 and split_index(200, 0.1, window) == 180
    assert split_index(116, 0.5, 60) == 116 and split_index(116, 0.47, 60) == 61

    # cryptomonth's size (21 Dec 2026): ~57 draws at 0.2 and window 20 hold 12 back - no strict window, and 12 reaching
    # back are under MIN_WINDOWS, so the row trains on every draw as before (round 1 of 21 Dec held 12 back);
    # sharesmonth's ~116 hold 24 back: 4 strict windows, 24 reaching back
    # - since 2026-12-28 whichever windows are asked for: the LSTM rows, the tuner and the backtest as the served rows
    assert split_index(57, 0.2, 20, True) == split_index(57, 0.2, 20, False) == split_index(57, 0.2, 4) == 57
    assert split_index(116, 0.2, 20, True) == 92 and not strict_windows(116, 92, 20, True)
    assert len(split_sequences(sequences, np.arange(348).reshape(116, 3), 92, 20, True)[3]) == 24
    # 100 draws at 0.2 and window 10: 10 strict windows - the same 20 windows as the LSTM's
    X, y, X_val, y_val = split_sequences(sequences, numbers, 80, window, True)
    assert len(y_val) == 20 and int(y_val[0][0]) // 3 == 80 and int(X_val[0][0][0]) // 3 == 70, y_val.shape

    # 0: every draw is trained on, the validation arrays are empty and shaped like the training ones
    assert split_index(100, 0) == split_index(100, 0.0, window) == split_index(100, 0.0, window, True) == 100
    assert split_index(3000, 0, window) == 3000
    X, y, X_val, y_val = split_sequences(sequences, numbers, 100, window, True)
    assert X.shape == (90, window, 3) and y[-1][0] == 297 and X_val.shape == (0, window, 3) and y_val.shape == (0, 3)
    assert not has_validation(X_val) and monitor(X_val) == "loss" and validation_pair(X_val, y_val) is None
    assert has_validation(X) and monitor(X) == "val_loss" and validation_pair(X, y)[0] is X and monitor(None) == "loss"

    # other shares; one too small for a window counts as none rather than dropping draws
    assert split_index(100, 0.5) == 50 and split_index(1000, 0.1) == 900 and split_index(1000, 0.05) == 950
    assert split_index(100, 0.1) == 100 and split_index(1000, 0.015) == 1000, "10 and 15 held draws: too few to read"
    # 10 held draws give no strict window of 10, and 10 reaching back are under MIN_WINDOWS: every draw is trained on
    assert split_index(100, 0.1, window, True) == 100
    assert split_index(100, 0.11, window, True) == 89 and split_index(100, 0.001) == 100 and split_index(0, 0.2) == 0
    X, y, X_val, y_val = split_sequences(sequences, numbers, 95, window, False)
    assert len(y) == 85 and len(y_val) == 5 and int(y_val[0][0]) // 3 == 95

    # the setting as stored: clamped, and anything that is not a number is the default
    assert clamp_share(0) == 0.0 and clamp_share(0.35) == 0.35 and clamp_share(0.9) == MAX_SHARE and clamp_share(-1) == 0.0
    assert clamp_share(None) == DEFAULT_SHARE and clamp_share("0") == DEFAULT_SHARE and clamp_share(True) == DEFAULT_SHARE
    assert clamp_share(float("nan")) == DEFAULT_SHARE and split_index(100, "x") == 80

    print("ValidationSplit self-check OK: one rule for served, tuned and backtested rows (windows reaching back, one per "
          "held draw; under MIN_WINDOWS nothing is held back); strict windows, when asked for, under MIN_WINDOWS "
          "reach back into the training draws only when that gives MIN_WINDOWS (19 strict/29 held, 10/20 and 11/21 "
          "fall back; 20 and 21 strict stay; 2/12 and 9/19 stay strict; none and too few: every draw trained on, "
          "cryptomonth's size included); 0 trains on every draw with empty "
          "validation arrays and the training loss as monitor; a share too small for one window counts as none; "
          "the stored value is clamped to 0-0.5")
