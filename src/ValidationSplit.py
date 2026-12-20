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

A share too small to give one validation window counts as 0 (split_index): the draws after the split would
otherwise be neither trained on nor validated.

The deep-learning tuner (HyperoptDeepLearning.py) scores a trial on its validation windows, so its trials always
hold 20% back, whatever the row serves.

    python3 -m src.ValidationSplit     # self-check
"""

import numpy as np

DEFAULT_SHARE = 0.2
MAX_SHARE = 0.5
# what a row trained without validation draws carries in place of a learning check
UNCHECKED = {"verdict": "unchecked", "reason": "no validation draws: the row trains on every draw", "windows": 0}


def clamp_share(value):
    """The share as a number from 0 to MAX_SHARE; DEFAULT_SHARE for anything that is not one."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        return DEFAULT_SHARE
    return float(min(MAX_SHARE, max(0.0, value)))


def split_index(n, share=DEFAULT_SHARE, window_size=0, strict_val=False):
    """
    The index of the first validation draw among n draws in time order; n when no draw is held back.
    strict_val (validation windows built from validation draws only) needs more than window_size of them;
    otherwise one draw after the split gives a window.
    """
    share = clamp_share(share)
    if share <= 0 or n <= 0:
        return n
    # 0.2 keeps the expression every row has always used, so no split moves by a draw
    index = int(n * 0.8) if share == DEFAULT_SHARE else int(n * (1.0 - share))
    held = n - index
    if held < 1 or (strict_val and held <= window_size):
        return n
    return index


def split_sequences(create_sequences, numbers, index, window_size, strict_val):
    """
    (X, y, X_val, y_val) as every row's run() built them: training windows from the draws before `index`, and the
    validation windows either from the draws after it only (strict_val) or with inputs reaching back into the
    training draws and targets at or after `index`. With index == len(numbers) the validation arrays are empty,
    shaped like the training ones.
    """
    n = len(numbers)
    if index >= n:
        X, y = create_sequences(numbers, window_size=window_size)
        return X, y, X[:0], y[:0]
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

    # 0.2 is the split as it always was, in both validation styles
    assert split_index(100) == 80 and split_index(100, 0.2, window, True) == 80 and split_index(3333, 0.2) == int(3333 * 0.8)
    for strict in (True, False):
        X, y, X_val, y_val = split_sequences(sequences, numbers, 80, window, strict)
        assert X.shape == (70, window, 3) and y.shape == (70, 3), (X.shape, y.shape)
        assert (len(y_val) == 10 if strict else len(y_val) == 20) and y_val[-1][0] == 297, (strict, y_val.shape)
        assert all(int(t[0]) // 3 >= 80 for t in y_val), "a validation target before the split"
        assert max(int(t[0]) // 3 for t in y) == 79, "a training target at or after the split"

    # 0: every draw is trained on, the validation arrays are empty and shaped like the training ones
    assert split_index(100, 0) == 100 and split_index(100, 0.0, window, True) == 100
    X, y, X_val, y_val = split_sequences(sequences, numbers, 100, window, True)
    assert X.shape == (90, window, 3) and y[-1][0] == 297 and X_val.shape == (0, window, 3) and y_val.shape == (0, 3)
    assert not has_validation(X_val) and monitor(X_val) == "loss" and validation_pair(X_val, y_val) is None
    assert has_validation(X) and monitor(X) == "val_loss" and validation_pair(X, y)[0] is X and monitor(None) == "loss"

    # other shares; one too small for a window counts as none rather than dropping draws
    assert split_index(100, 0.5) == 50 and split_index(100, 0.1) == 90 and split_index(100, 0.05) == 95
    assert split_index(100, 0.1, window, True) == 100, "10 strict validation draws give no window of 10"
    assert split_index(100, 0.11, window, True) == 89 and split_index(100, 0.001) == 99 and split_index(0, 0.2) == 0
    X, y, X_val, y_val = split_sequences(sequences, numbers, 95, window, False)
    assert len(y) == 85 and len(y_val) == 5 and int(y_val[0][0]) // 3 == 95

    # the setting as stored: clamped, and anything that is not a number is the default
    assert clamp_share(0) == 0.0 and clamp_share(0.35) == 0.35 and clamp_share(0.9) == MAX_SHARE and clamp_share(-1) == 0.0
    assert clamp_share(None) == DEFAULT_SHARE and clamp_share("0") == DEFAULT_SHARE and clamp_share(True) == DEFAULT_SHARE
    assert clamp_share(float("nan")) == DEFAULT_SHARE and split_index(100, "x") == 80

    print("ValidationSplit self-check OK: 0.2 splits as before in both styles; 0 trains on every draw with empty "
          "validation arrays and the training loss as monitor; a share too small for one window counts as none; "
          "the stored value is clamped to 0-0.5")
