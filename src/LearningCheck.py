"""
The 'no better than the frequencies' label of a deep learning row (25 Oct
2026).

On a draw with nothing to learn, the network that minimises cross-entropy
ignores its input and outputs each position's class frequencies of its
training targets, and the argmax decode then serves the training split's
most common value per position: pick3's 604/504 from the Transformer, GNN,
Autoencoder and UnifiedLstmTcn rows, keno GNN = TCN Base, sharesweek GNN on
9909 every week (the 24 Oct investigation). Rows that memorise instead (pick3
LSTM Base, UnifiedLstmGruTcn) vary from day to day and do worse than the
frequencies on held-out draws. On the pages both look like a model at work.

check_predictions() reads one row on the validation windows it was early-
stopped on, head by head (the special head before combine_special_prediction
pads it into the main axis), summed over the heads the way Keras sums their
losses:

  valLoss       the row's cross-entropy: the data term of its val_loss,
                without the L2 penalty, so it compares with the next one
  baselineLoss  the cross-entropy of predicting each position's class
                frequencies of the training targets, label-smoothed the way
                the row's loss smooths its targets
  margin        how far below baselineLoss the validation windows' OWN
                frequencies (smoothed the same way) get on those windows
  verdict       'learns' when valLoss < baselineLoss - margin, else
                'counts-only' (also a row that does worse than the
                frequencies: it is no better than them either)
  excessLoss    valLoss minus baselineLoss with NO label smoothing on either
                (7 Nov 2026, the deep-learning tuner's score): the row's
                plain cross-entropy above the training frequencies', in nats.
                The smoothed pair moves with the smoothing itself - on
                lotto 0.05 against 0 shifts both by ~0.08 - so two rows
                trained with different smoothing compare only on this one.
                Below zero = the row beats the frequencies on its held-out
                windows (which, on a drifted draw, an input-blind output
                can also do: see margin)
  sameTicket    the share of the validation windows whose argmax ticket is
                the most common one; inputBlind when that is 95% or more
  windows       the number of validation windows
  spread        whether the PROBABILITIES move with the input (25 Dec 2026), over every head, position and value:
                max, the largest difference between one probability on any two validation windows, and mean, the
                average difference between two windows. sameTicket reads the argmax only, so a row that serves one
                ticket can still read its input: max 0 = the same output on every window, whatever its input. Null
                with fewer than two windows. A fact beside the verdict, like sameTicket
  bestCase      the smallest lag-1 pattern a perfect reader could show here (25 Dec 2026): rho where the pattern
                'the next value is the previous one plus 1 with probability rho' at every position brings the
                expected loss exactly to the verdict's bar, baselineLoss - margin: its gain on equally likely values
                (src/PlantedControl.achievable_gain) is ln K minus that bar. chance = rho + (1 - rho) / K is the
                share of the draws on which the planted value comes, fair = 1 / K the share without a pattern, both
                of the main head. A row that gives the true probabilities clears the bar on about half of such
                histories: a weaker pattern reads counts-only more often than not, whatever the row. (ln K minus the
                bar is a little less than the margin: the training frequencies' own sampling error puts baselineLoss
                above ln K.) Label smoothing s is in it: smoothed, the pattern of strength rho is the one of
                rho * (1 - s). Null on the set games (their positions are sorted distinct numbers, not one series
                each), when the values are not about equally likely (_best_case), when no rho gets there and under
                MIN_WINDOWS windows. It says what these windows could show, never what this row can: that is the
                planted control's (src/PlantedControl.py)
  inputReading  a second reading on the set games (2026-12-28), beside the verdict and never deciding it. The loss charges
                a row for every probability it moves without need, so a row that clearly reads its input can still read
                counts-only there: nine rows trained on made-up draws with a strong rule all did. This one asks
                only whether the numbers a row leans towards are the ones drawn. Per validation window from the second on: the sum
                over the drawn numbers of (the row's inclusion probability minus its own mean over the EARLIER windows);
                z is the mean of that over its standard error, the windows being separate draws. Centred on the row
                ITSELF, not on the counts: an output that ignores its input gives exactly 0, so draws whose frequencies
                drift cannot set it off, as they do set off a comparison with the counts' numbers. On the earlier
                windows only: a mean over all of them holds the later outputs, which have read the draw that is scored,
                and on fair draws gave a row that leans away from the last 30 draws' numbers a z of +4 on EuroDreams' 66
                windows and one that leans towards them -4. reads: z above READS_Z (3). On 166 trainings on fair Keno-
                and Lotto-shaped draws (five networks) 0 got there. rowHit and countsHit are the shares of the drawn numbers in the
                row's own top numbers and in the training frequencies' top numbers: the size of the effect, not the
                test. draws: the windows read. A pass says that the row reads its input, not that it earns anything;
                it is a claim to be confirmed on new draws (consecutive days share nearly all their windows, so the
                same z the next day confirms nothing). Main numbers only. Null on the positional games, where the loss
                has the power, and under MIN_WINDOWS windows
  specialReading  the same question on the special head (2026-12-29): EuroMillions' two stars, EuroDreams' dream number,
                VikingLotto's viking, Joker+'s sign. Until then a rule in the special numbers alone reached the networks and
                on the set games no check reported it: with the stars following the previous stars half of the time, 6 of 6 trainings
                read counts-only. The same keys and the same meaning, beside the verdict and never deciding it. The sum
                over the windows is the one of inputReading; its z is not mean over standard error but the exact law of
                fair specials (_fair_law_z), because the heads have 5 or 12 values and as few as about 64 windows: on fair
                draws an output that leans away from the last value got above 3 in 0.8% to 1.0% of the cases at
                EuroDreams' and VikingLotto's size that way, against 0.1% to 0.2% this way. It knows nothing of the main
                numbers. Trained rows on fair EuroDreams- and VikingLotto-shaped draws: 1 of 320 got above 3 (3.07). The weights a
                row keeps are the ones that did best on these same windows, so its z leans up a little: +0.27 (standard error
                0.09) from the first to the tenth warm-started day on 76 fair histories, none above 3. Null without a
                special head and under MIN_WINDOWS windows whose special target counts

With fewer than MIN_WINDOWS validation windows (21 Dec 2026) nothing is read: the verdict is 'unchecked' with
reason FEW_WINDOWS_REASON, inputBlind false and the numbers above kept. On 1-2 windows (sharesmonth's strict
windows before 21 Dec 2026) the margin, the validation windows' own hindsight fit, was 1.3-2.1 nats, so 'learns' was
out of reach, and one or two equal tickets made sameTicket 1.0: a row that beat the frequencies by 0.19 nats read
counts-only and input-blind. Since 21 Dec 2026 strict windows under MIN_WINDOWS fall back to windows reaching back
into the training draws when those give MIN_WINDOWS or more (src/ValidationSplit.strict_windows), so only a short
history still gets here: 1-19 strict windows the fallback cannot lift to MIN_WINDOWS, or a split with fewer than
MIN_WINDOWS held draws (the LSTM's windows, the tuner's 20% on a cryptomonth-sized history). Such a day is no
evidence for the deep-learning tuner either (src/DeepLearningTuning.day_excess, 21 Dec 2026).

Why that margin, and not zero or a fixed number: the frequencies drift
between the training years and the validation years (pick3's 2016-2024
frequencies score 2.3035 on its validation split, worse than uniform at
2.3026; the market bins drift with volatility), so an output that ignores
its input and only shrinks or tilts the frequencies already gets below the
baseline. The validation windows' own frequencies are the lowest loss any
input-blind output can reach on them - they are fitted to those very windows
- so a row below them has to be reading its input. How far below the
baseline they get depends on the game: on a fair draw about (K - 1) / 2n nats
per position with K classes and n windows for the hindsight fit, plus what
the training frequencies lose out of sample. On the production histories
(25 Oct 2026, window 20, smoothing 0.05) that is 0.004 for pick3, 0.014
jokerplus, 0.020 crypto, 0.025 keno, 0.029 shares, but 0.11-0.16 for lotto,
euromillions, cryptoweek and sharesweek (25-190 validation windows) - so one
fixed number would be too strict for one game and too loose for another.
On those small splits the bar is conservative: a row with a weak real signal
can still read 'counts-only' there, which is the side this label should err
on.

It is a label: nothing is dropped, hidden or reweighted on it (decided
25 Oct 2026). Predictor.py stores it on the row as learningCheck,
and Helpers.generate_model_performance_report carries each row's newest one
into modelPerformance.json for the admin pages.

The check on the training draws (20 Dec 2026). A row whose validation share
is 0 (src/ValidationSplit.py) has no validation windows. check_training()
reads it on ALL its training windows instead (in blocks of CHUNK windows, so
the memory stays small on keno). Evidence there is in-sample: a network can
fit or memorise the windows it was trained on, so it can never show that a
row learns. The verdict comes from one rule, the loss, and is 'counts-only'
or 'unchecked', never 'learns':

  loss    'counts-only' when the row's loss on its training windows is not
          below the loss of the training frequencies on them (smoothed as
          the row's loss; a float tolerance of 1e-9 nats, nothing more). On
          all the windows those frequencies are the lowest loss any output
          that ignores its input reaches there (margin 0), so a row below
          them reads its input - by memorising or by a signal, which in-sample
          cannot be told apart: 'unchecked', with its numbers

What 'counts-only' here does NOT say: that the row is no better than the
counts on new draws. The frequencies are fitted to the very draws they are
scored on, which puts their loss there about (K - 1) / 2n nats per position
below that of the true frequencies (K classes, n training windows); a row with a real
but weak signal that it does not fit to these draws (a regularised row) has
to gain more than that to get below them. That is the detection floor, from
the simulation of 20 Dec 2026 (through learning_check; the row given the true
conditional probabilities of next = previous + 1 with probability rho,
smoothing 0.02; a one-sided z-test on the same draws finds the signal in
every seed of every cell below; the gain is the signal's nats per position):
  pick3 sizes (K 10, 3 positions, 3,547 windows; floor ~0.0013 nats):
    rho 0.02 (gain 0.0017) reads counts-only in 15 of 60 seeds,
    rho 0.03 (gain 0.0038) in 1 of 60
  EuroDreams-like sizes (K 50, 6 positions, 320 windows; floor ~0.077):
    rho 0.05 (gain 0.038) in 60 of 60, rho 0.08 (gain 0.082) in 22 of 60
  keno-like sizes (K 70, 20 positions, 3,600 windows; floor ~0.0096):
    rho 0.02 (gain 0.010) in 9 of 20, rho 0.03 (gain 0.020) in 0 of 20
A 'counts-only' on the training draws is therefore as weak as that floor:
it says the row did not get below the counts on the draws it was fitted on.

Two facts are reported beside the verdict and never decide it: inputBlind
(the same argmax ticket on INPUT_BLIND_SHARE of the windows or more: it
serves one ticket whatever its input - while its probabilities can still
read the input, on a skewed game the argmax need not move) and near (on
every window and class within NEAR_SE standard errors of the training
frequencies, the counts' own sampling error sqrt(f(1-f)/n) per class - yet
an output that close can still be below them). With fewer than MIN_WINDOWS
windows nothing is read ('unchecked', both facts false). It carries, nested
under "training" so that no reader of the validation keys (valLoss,
excessLoss, sameTicket) can pick up an in-sample number:

  windows, draws   the windows read and the training draws the counts are on
  loss, baselineLoss, margin, sameTicket, inputBlind, near   as above
  countsTicket     the per-position argmax of the training frequencies
  servedTicket     the per-position argmax of the served output (the newest
                   window); servedIsCounts whether the two are equal, and
                   servedGap per position the draws by which the served value
                   trails the counts value in the training targets (0 when
                   equal). On the number games (lotto, euromillions,
                   eurodreams, vikinglotto, keno) this is not the ticket the
                   row plays: that is the top numbers by inclusion probability,
                   the probability summed over the main positions, most probable
                   first (2026-12-22, src/DeepLearningDecode.decode_ticket). The
                   page names this one as the per-position argmax there
  countsAgree      per position, the share of the windows whose argmax is
                   the counts ticket's value
  topGap           per position, the draws between the most frequent and
                   the second most frequent value in the training targets
  meanKl           mean KL(output || frequencies) per position, in nats
  maxDiff, maxSe   the largest absolute probability difference from the
                   frequencies, and the largest in standard errors

The tickets are drawn values (class index + the row's offset). The deep-
learning tuner never sees these numbers: its trials always hold 20% back,
and DeepLearningTuning.day_excess reads only the validation excessLoss.

    python3 -m src.LearningCheck     # self-check on synthetic data
"""

import itertools
import math
import statistics

import numpy as np

try:
    from ValidationSplit import UNCHECKED, MIN_WINDOWS
    from PlantedControl import achievable_gain
except ImportError:  # run as python3 -m src.LearningCheck
    from src.ValidationSplit import UNCHECKED, MIN_WINDOWS
    from src.PlantedControl import achievable_gain

# Keras' backend epsilon: categorical_crossentropy clips the probabilities to
# [EPS, 1 - EPS] before the log, so a class the training frequencies never
# saw costs the baseline what it would cost the row's own loss.
EPS = 1e-7
# share of the validation windows on one argmax ticket from which a row
# counts as ignoring its input ("~95%", 25 Oct 2026)
INPUT_BLIND_SHARE = 0.95
# the training-draws check reads every training window (20 Dec 2026: the newest 1000 alone gave the bar a hindsight
# allowance of (K - 1) / 2000 nats per position that swallowed real signals of pick3's size), in blocks of this many
# windows: on keno's whole history (6,300 windows x 20 positions x 80 classes) the check in one piece held ~400 MB
CHUNK = 1024
# 'near the frequencies' (20 Dec 2026): within two standard errors of the counts on every window and class - a fact
# beside the verdict, never the verdict
NEAR_SE = 2.0
# MIN_WINDOWS (src/ValidationSplit.py): fewer training windows than this and nothing is read (20 Dec 2026): the 95%
# ticket line cannot be resolved (one window is more than 5%) and the counts' standard errors are too wide to call
# anything near them. The same on the validation windows since 21 Dec 2026 (check_predictions), with this reason:
FEW_WINDOWS_REASON = "too few validation windows"
# the second reading's bar (2026-12-28): z above 3 - with about 35 rows and games on the set games roughly 0.05 false
# passes per independent look
READS_Z = 3.0
# an inclusion probability that moves less than this over the windows is the float noise of one constant output
STILL = 1e-6
# the special head's reading goes through every set of numbers a draw can give (_fair_law_z, 2026-12-29): 5 to 66 of them on
# today's games. A head with more than this is no special head and is not read
MOST_SETS = 10000
# the loss rule's allowance (20 Dec 2026): float noise only - an output equal to the frequencies sits on the bar
LOSS_TOLERANCE = 1e-9


def class_frequencies(targets, num_classes):
    """(positions, num_classes): each position's share of every class in the
    integer targets (windows, positions)."""
    targets = np.asarray(targets, dtype=int)
    counts = [np.bincount(targets[:, p], minlength=num_classes)[:num_classes] for p in range(targets.shape[1])]
    return np.stack(counts) / float(len(targets))


def smoothed_frequencies(targets, num_classes, smoothing):
    """The best prediction that ignores the input under label-smoothed
    targets: the frequencies smoothed the way Keras smooths a one-hot
    target, y * (1 - s) + s / K."""
    return class_frequencies(targets, num_classes) * (1.0 - smoothing) + smoothing / num_classes


def cross_entropy(probs, targets, smoothing=0.0):
    """
    Keras' categorical_crossentropy for integer targets (windows, positions):
    the probabilities renormalised and clipped, the one-hot targets smoothed,
    the mean over windows and positions (Keras' sum_over_batch_size). probs
    is (windows, positions, K), or (positions, K) for one prediction served
    to every window.
    """
    targets = np.asarray(targets, dtype=int)
    probs = np.asarray(probs, dtype=float)
    num_classes = probs.shape[-1]
    probs = probs / probs.sum(axis=-1, keepdims=True)
    log_probs = np.log(np.clip(probs, EPS, 1.0 - EPS))
    smoothed = np.eye(num_classes)[targets] * (1.0 - smoothing) + smoothing / num_classes
    return float(-(smoothed * log_probs).sum(axis=-1).mean())


def _spread(outputs):
    """
    How far the probabilities move between the validation windows (25 Dec 2026): {"max", "mean"} over every head,
    position and value - the largest difference between any two windows, and the mean absolute difference over all
    pairs of windows (from the sorted values: the k-th smallest of n counts 2k - n + 1 times, k from 0). None with
    fewer than two windows.
    """
    largest = total = 0.0
    cells = 0
    for probs in outputs:
        n = len(probs)
        if n < 2:
            return None
        q = np.sort(probs / probs.sum(axis=-1, keepdims=True), axis=0)
        largest = max(largest, float((q[-1] - q[0]).max()))
        weights = 2.0 * np.arange(n) - n + 1
        total += float(np.tensordot(weights, q, axes=(0, 0)).sum()) / (n * (n - 1) / 2.0)
        cells += q[0].size
    if not np.isfinite(largest) or not np.isfinite(total):
        return None
    return {"max": round(largest, 6), "mean": round(max(0.0, total / cells), 6)}


def is_set_draw(targets):
    """Whether targets (draws, positions) are sets of distinct numbers: two or more positions and not one repeated value
    in any draw (three digits repeat one in 28% of the draws, five of a market's ten bins in 70%)."""
    targets = np.asarray(targets, dtype=int)
    if targets.ndim != 2 or targets.shape[1] < 2 or not len(targets):
        return False
    ordered = np.sort(targets, axis=1)
    return not np.any(ordered[:, 1:] == ordered[:, :-1])


def _leaning(probs, val_targets):
    """
    What the two readings share (2026-12-28; one function for both heads since 2026-12-29): per window the row's inclusion
    probability of each value, which values were drawn, and from the second window on how far each inclusion probability
    lies from the row's own mean over the EARLIER windows (moved). probs (windows, positions, K).
    """
    probs = np.asarray(probs, dtype=float)
    windows, _, num_classes = probs.shape
    inclusion = (probs / probs.sum(axis=-1, keepdims=True)).sum(axis=1)
    drawn = np.zeros((windows, num_classes))
    np.put_along_axis(drawn, val_targets, 1.0, axis=1)
    # what the row said before each draw, never after it: on fair draws every term then has mean 0
    before = np.cumsum(inclusion, axis=0)[:-1] / np.arange(1, windows)[:, None]
    return inclusion, drawn, inclusion[1:] - before


def _standard_z(moved, drawn, size):
    """The main head's z: the mean over the windows over its standard error."""
    leaning = (moved * drawn[1:]).sum(axis=1)
    error = leaning.std(ddof=1) / np.sqrt(len(leaning))
    return float(leaning.mean() / error) if error > 0 else 0.0


def _fair_law_z(moved, drawn, size):
    """
    The special head's z (2026-12-29): how unlikely so high a sum is when the specials are fair, as the z of the normal
    law with that same chance. What the row said before a draw is fixed when the draw is made, and a fair draw takes
    every value (every set of `size` values) equally often, so the law of the sum is known: a sum of independent
    choices, one per window. Its tail by the saddlepoint formula (Barndorff-Nielsen's r*), which keeps the skew a normal
    law loses. At the very top or bottom of what the sum can be that formula has no value: there Chernoff's bound on the
    same chance, which is the chance itself at that point (three windows right out of three: 1 in 125 with five values).
    """
    # the sum a window would add, for every draw that can come: K values, or every set of `size` of them
    sets = np.array(list(itertools.combinations(range(moved.shape[1]), size)))
    could = moved[:, sets].sum(axis=-1)
    could = could - could.mean(axis=1, keepdims=True)      # 0 already: the inclusion probabilities sum to the head's width
    per_window = (could ** 2).mean(axis=1)
    if not per_window.sum() > 0:
        return 0.0
    scale = np.sqrt(per_window.sum())
    could, total = could / scale, float((moved * drawn[1:]).sum() / scale)

    def law(tilt):
        """the sum's log moment function at `tilt`, its slope and its curvature"""
        raised = tilt * could
        top = raised.max(axis=1, keepdims=True)
        weight = np.exp(raised - top)
        mass = weight.sum(axis=1, keepdims=True)
        mean = (weight * could).sum(axis=1) / mass[:, 0]
        square = (weight * could ** 2).sum(axis=1) / mass[:, 0]
        return float((np.log(mass / len(sets)) + top).sum()), float(mean.sum()), float((square - mean ** 2).sum())
    # the tilt under which the sum seen is the expected one: Newton steps, halved when they leave the bracket
    low, high, tilt = -100.0, 100.0, 0.0
    for _ in range(100):
        height, slope, curve = law(tilt)
        if abs(slope - total) < 1e-9 or high - low < 1e-9:
            break
        low, high = (tilt, high) if slope < total else (low, tilt)
        step = tilt + (total - slope) / curve if curve > 0 else low
        tilt = step if low < step < high else (low + high) / 2.0
    height, slope, curve = law(tilt)
    exponent = max(0.0, tilt * total - height)              # Chernoff: the chance is at most exp(-exponent)
    root = float(np.sign(tilt) * np.sqrt(2.0 * exponent))
    reach = tilt * np.sqrt(max(curve, 0.0))
    if abs(root) < 1e-3:                                    # the formula's own limit at the middle of the law
        return total + float((could ** 3).mean(axis=1).sum()) / 6.0
    chance = np.exp(-exponent)
    bound = float(np.sign(tilt) * -statistics.NormalDist().inv_cdf(max(chance, 1e-300)))
    if curve > 1e-6:
        # held to Chernoff's bound on its own side of the middle: where the law has gaps (a head that moves on one window and
        # hardly on the others) the formula alone can read a wrong guess as a z above 3
        z = float(root + np.log(reach / root) / root)
        return min(z, bound) if tilt < 0 else max(z, bound)
    return bound if chance < 0.5 else 0.0


def _head_reading(probs, train_targets, val_targets, z_of):
    """One head's reading: {"z", "reads", "rowHit", "countsHit", "draws"}. z_of(moved, drawn, size) is the head's test."""
    inclusion, drawn, moved = _leaning(probs, val_targets)
    windows, num_classes = drawn.shape
    size = val_targets.shape[1]
    moves = (inclusion.max(axis=0) - inclusion.min(axis=0)).max() > STILL
    z = z_of(moved, drawn, size) if moves else 0.0
    own = np.zeros_like(drawn)
    np.put_along_axis(own, np.argsort(-inclusion, axis=1, kind="stable")[:, :size], 1.0, axis=1)
    counts = np.bincount(train_targets.ravel(), minlength=num_classes)[:num_classes]
    top = np.argsort(-counts, kind="stable")[:size]
    return {"z": round(z, 2), "reads": bool(z > READS_Z), "rowHit": round(float((own * drawn).sum() / drawn.sum()), 4),
            "countsHit": round(float(drawn[:, top].sum() / drawn.sum()), 4), "draws": int(windows)}


def input_reading(probs, train_targets, val_targets):
    """
    The second reading of a set game's main head (2026-12-28, inputReading in the module text): {"z", "reads", "rowHit",
    "countsHit", "draws"}, or None on a positional game and under MIN_WINDOWS windows. probs (windows, positions, K),
    the targets 0-based.
    """
    train_targets, val_targets = np.asarray(train_targets, dtype=int), np.asarray(val_targets, dtype=int)
    if len(val_targets) < MIN_WINDOWS or not is_set_draw(np.concatenate([train_targets, val_targets])):
        return None
    return _head_reading(probs, train_targets, val_targets, _standard_z)


def special_reading(probs, train_targets, val_targets):
    """
    The same reading of the special head (2026-12-29, specialReading in the module text), on every game that has one: one
    value per draw, or two or more distinct ones. None under MIN_WINDOWS windows, for values that repeat within a draw
    and for an output of another width than the targets. The windows given are those whose special target counts, oldest
    first (src/SpecialEraTargets.special_learning_check leaves the others out).
    """
    train_targets, val_targets = np.asarray(train_targets, dtype=int), np.asarray(val_targets, dtype=int)
    if val_targets.ndim != 2 or train_targets.ndim != 2 or len(val_targets) < MIN_WINDOWS or not val_targets.shape[1]:
        return None
    if np.ndim(probs) != 3 or np.shape(probs)[:2] != val_targets.shape or train_targets.shape[1] != val_targets.shape[1]:
        return None
    if val_targets.shape[1] > 1 and not is_set_draw(np.concatenate([train_targets, val_targets])):
        return None
    if math.comb(np.shape(probs)[2], val_targets.shape[1]) > MOST_SETS:
        return None
    return _head_reading(probs, train_targets, val_targets, _fair_law_z)


def _best_case(heads, bar, margin):
    """
    The smallest lag-1 pattern a perfect reader could show under this bar (25 Dec 2026, bestCase in the module text),
    or None. heads: (train_targets, val_targets, num_classes, smoothing) per head; bar: the loss the verdict asks the
    row to get below, summed over the heads as the gains are. None on a set game: a head of two or more positions
    without one repeated value in any draw (three digits repeat one in 28% of the draws). None as well when the
    training frequencies are worth more than the margin against equally likely values (a market's skewed bins): the
    pattern's gain is known for equal values only.
    """
    if not margin > 0:
        return None
    uneven = 0.0
    sizes = []
    for train_targets, val_targets, num_classes, smoothing in heads:
        targets = np.concatenate([np.asarray(train_targets, dtype=int), np.asarray(val_targets, dtype=int)])
        if is_set_draw(targets):
            return None
        shares = class_frequencies(train_targets, num_classes)
        logs = np.log(np.where(shares > 0, shares, 1.0))
        uneven += float(np.log(num_classes) + (shares * logs).sum(axis=-1).mean())
        sizes.append((int(num_classes), 1.0 - smoothing))
    wanted = sum(float(np.log(k)) for k, _ in sizes) - bar
    if uneven > margin or not wanted > 0:
        return None
    gain = lambda rho: sum(achievable_gain(k, rho * keep) for k, keep in sizes)
    # rho 1 is the pattern on every draw; the entropy there has a term 0 * log 0, so stop just under it
    low, high = 0.0, 1.0 - 1e-9
    if gain(high) < wanted:
        return None
    for _ in range(60):
        middle = (low + high) / 2.0
        low, high = (middle, high) if gain(middle) < wanted else (low, middle)
    fair = 1.0 / sizes[0][0]
    return {"rho": round(high, 4), "chance": round(high + (1.0 - high) * fair, 4), "fair": round(fair, 4)}


def check_predictions(heads):
    """
    The label from the row's validation predictions. heads holds one
    (probs, train_targets, val_targets, smoothing) per output head: probs the
    row's softmax on the validation windows (windows, positions, K), the
    targets as 0-based class indices (windows, positions) - run()'s y and
    y_val sliced to the head's positions - and the head's label smoothing.
    """
    val_loss = baseline = floor = excess = 0.0
    tickets, outputs, sizes = [], [], []
    windows = 0
    for probs, train_targets, val_targets, smoothing in heads:
        probs = np.asarray(probs, dtype=float)
        val_targets = np.asarray(val_targets, dtype=int)
        smoothing = float(smoothing or 0.0)
        # finite weights can still overflow to a NaN/Inf output; its loss would be NaN, which json.dump writes as
        # a bare NaN into the day file and modelPerformance.json - invalid JSON for every Node reader of them
        if not np.all(np.isfinite(probs)):
            raise ValueError("the predictions hold NaN/Inf values")
        if probs.shape[:2] != val_targets.shape:
            raise ValueError(f"predictions {probs.shape} do not match the validation targets {val_targets.shape}")
        num_classes = probs.shape[-1]
        val_loss += cross_entropy(probs, val_targets, smoothing)
        baseline += cross_entropy(smoothed_frequencies(train_targets, num_classes, smoothing), val_targets, smoothing)
        floor += cross_entropy(smoothed_frequencies(val_targets, num_classes, smoothing), val_targets, smoothing)
        excess += (cross_entropy(probs, val_targets)
                   - cross_entropy(class_frequencies(train_targets, num_classes), val_targets))
        tickets.append(probs.argmax(axis=-1))
        outputs.append(probs)
        sizes.append((train_targets, val_targets, num_classes, smoothing))
        windows = len(val_targets)
    if not windows:
        raise ValueError("no validation windows")

    _, counts = np.unique(np.concatenate(tickets, axis=1), axis=0, return_counts=True)
    same_ticket = counts.max() / float(windows)
    # never negative: the validation frequencies are the best input-blind
    # output on those windows, the training frequencies one of the others
    margin = max(0.0, baseline - floor)
    result = {
        "valLoss": round(val_loss, 4),
        "baselineLoss": round(baseline, 4),
        "margin": round(margin, 4),
        "excessLoss": round(excess, 6),
        "verdict": "learns" if val_loss < baseline - margin else "counts-only",
        "sameTicket": round(float(same_ticket), 3),
        "inputBlind": bool(same_ticket >= INPUT_BLIND_SHARE),
        "windows": int(windows),
        # two facts beside the verdict (25 Dec 2026): neither is read by the rule above
        "spread": _spread(outputs),
        "bestCase": _best_case(sizes, floor, margin) if windows >= MIN_WINDOWS else None,
        # the second reading on the set games (2026-12-28), of the main head: beside the verdict as well
        "inputReading": input_reading(outputs[0], *sizes[0][:2]),
        # ... and the same of the special head, on the games that have one (2026-12-29)
        "specialReading": special_reading(outputs[1], *sizes[1][:2]) if len(sizes) > 1 else None,
    }
    if windows < MIN_WINDOWS:
        # too few windows to read (21 Dec 2026): the hindsight margin and the 95% ticket line cannot be resolved -
        # no verdict and no input-blind fact, the numbers kept
        result.update(verdict="unchecked", reason=FEW_WINDOWS_REASON, inputBlind=False)
    return result


def _blocks(length):
    """Slices of CHUNK windows over length windows."""
    return [slice(a, min(a + CHUNK, length)) for a in range(0, length, CHUNK)]


def check_training(heads, served=None, offset=0):
    """
    The label of a row without validation windows, from its own training windows (20 Dec 2026; the rule, the facts
    and the fields in the module docstring). heads holds one (probs, train_targets, window_targets, smoothing) per
    output head: probs the row's softmax on the windows read (windows, positions, K), train_targets every training
    target (the counts), window_targets the targets of the windows read (learning_check reads them all, so the two
    are the same and the margin is 0), both 0-based. served is the served output per head ((positions, K) each) or
    None; offset turns class indices into drawn values. 'counts-only' by the loss rule alone; never 'learns'.
    """
    loss = baseline = floor = 0.0
    tickets, counts_ticket, served_ticket, served_gap, agree, gaps = [], [], [], [], [], []
    kl_sum = 0.0
    kl_count = 0
    max_diff = max_se = 0.0
    windows = draws = 0
    if served is not None and len(served) != len(heads):
        raise ValueError(f"{len(served)} served heads for {len(heads)} heads")
    for i, (probs, train_targets, window_targets, smoothing) in enumerate(heads):
        probs = np.asarray(probs)
        train_targets = np.asarray(train_targets, dtype=int)
        window_targets = np.asarray(window_targets, dtype=int)
        smoothing = float(smoothing or 0.0)
        if not np.all(np.isfinite(probs)):
            raise ValueError("the predictions hold NaN/Inf values")
        if len(window_targets) == 0 or len(train_targets) == 0:
            raise ValueError("no training windows")
        if probs.shape[:2] != window_targets.shape or train_targets.shape[1] != window_targets.shape[1]:
            raise ValueError(f"predictions {probs.shape} do not match the training targets {window_targets.shape}")
        num_classes = probs.shape[-1]
        n, m = len(train_targets), len(window_targets)
        prior = smoothed_frequencies(train_targets, num_classes, smoothing)
        window_prior = smoothed_frequencies(window_targets, num_classes, smoothing)
        counts = np.stack([np.bincount(train_targets[:, p], minlength=num_classes)[:num_classes]
                           for p in range(train_targets.shape[1])])
        top = counts.argmax(axis=-1)
        # the counts' own sampling error per class; a class's share kept off 0 and 1 by one draw
        p_clip = np.clip(prior, 1.0 / n, 1.0 - 1.0 / n) if n > 1 else np.full_like(prior, 0.5)
        se = np.sqrt(p_clip * (1.0 - p_clip) / n)
        log_prior = np.log(np.clip(prior, EPS, 1.0))
        argmax = np.empty(window_targets.shape, dtype=int)
        for block in _blocks(m):
            part, targets = probs[block].astype(float), window_targets[block]
            # cross_entropy is a mean over windows and positions: weighted by the block's windows, the blocks add up
            share_of = len(targets) / float(m)
            loss += cross_entropy(part, targets, smoothing) * share_of
            baseline += cross_entropy(prior, targets, smoothing) * share_of
            floor += cross_entropy(window_prior, targets, smoothing) * share_of
            argmax[block] = part.argmax(axis=-1)
            q = part / part.sum(axis=-1, keepdims=True)
            diff = np.abs(q - prior[None])
            max_diff = max(max_diff, float(diff.max()))
            max_se = max(max_se, float((diff / se[None]).max()))
            qc = np.clip(q, EPS, 1.0)
            kl = (qc * (np.log(qc) - log_prior[None])).sum(axis=-1)
            kl_sum += float(kl.sum())
            kl_count += kl.size

        counts_ticket += [int(v) + offset for v in top]
        ranked = np.sort(counts, axis=-1)
        gaps += [int(ranked[p, -1] - ranked[p, -2]) if num_classes > 1 else int(ranked[p, -1]) for p in range(len(top))]
        tickets.append(argmax)
        agree += [float(v) for v in (argmax == top[None, :]).mean(axis=0)]

        if served is not None:
            out = np.asarray(served[i], dtype=float)
            if out.shape != (probs.shape[1], num_classes) or not np.all(np.isfinite(out)):
                raise ValueError(f"the served output {out.shape} does not match the head {probs.shape[1:]}")
            picked = out.argmax(axis=-1)
            served_ticket += [int(v) + offset for v in picked]
            # how far the served value trails the counts value, in draws of the training targets (0 when equal)
            served_gap += [int(counts[p, top[p]] - counts[p, picked[p]]) for p in range(len(top))]
        windows, draws = m, n

    _, ticket_counts = np.unique(np.concatenate(tickets, axis=1), axis=0, return_counts=True)
    same_ticket = ticket_counts.max() / float(windows)
    margin = max(0.0, baseline - floor)
    read = windows >= MIN_WINDOWS
    # the verdict is the loss rule's alone (20 Dec 2026): below the bar the row reads its input whatever its ticket
    # does, so the ticket and the distance are facts beside it, never the verdict
    counts_only = read and not loss < baseline - margin - LOSS_TOLERANCE
    served_ticket = served_ticket if served is not None else None
    return {
        "verdict": "counts-only" if counts_only else "unchecked",
        "basis": "training",
        "reason": UNCHECKED["reason"],
        "windows": 0,
        "training": {
            "windows": int(windows),
            "draws": int(draws),
            "loss": round(loss, 4),
            "baselineLoss": round(baseline, 4),
            "margin": round(margin, 4),
            "sameTicket": round(float(same_ticket), 3),
            "inputBlind": bool(read and same_ticket >= INPUT_BLIND_SHARE),
            "near": bool(read and max_se <= NEAR_SE),
            "countsTicket": counts_ticket,
            "servedTicket": served_ticket,
            "servedIsCounts": None if served_ticket is None else served_ticket == counts_ticket,
            "servedGap": served_gap if served is not None else None,
            "countsAgree": [round(v, 3) for v in agree],
            "topGap": gaps,
            "meanKl": round(kl_sum / kl_count, 5),
            "maxDiff": round(max_diff, 4),
            "maxSe": round(max_se, 2),
        },
    }


def training_line(label, result):
    """The one log line of the training-draws check."""
    t = result["training"]
    joined = lambda values: "-".join(str(v) for v in values)
    served = joined(t["servedTicket"]) if t["servedTicket"] is not None else "-"
    behind = (f" ({'/'.join(str(g) for g in t['servedGap'])} draws behind the counts value)"
              if t["servedGap"] and t["servedIsCounts"] is False else "")
    facts = [fact for fact, holds in (("one ticket whatever its input", t["inputBlind"]),
                                      ("within two standard errors of the frequencies", t["near"])) if holds]
    return (f"Learning check ({label}): no validation windows; on its {t['windows']} training windows "
            f"{result['verdict']}: loss {t['loss']:.4f} against {t['baselineLoss']:.4f} for the training frequencies "
            f"(bar {t['baselineLoss'] - t['margin']:.4f}){'; ' + ', '.join(facts) if facts else ''}; counts ticket "
            f"{joined(t['countsTicket'])}, per-position argmax served {served}{behind}; argmax on the counts value "
            f"{'/'.join(f'{v:.0%}' for v in t['countsAgree'])}; same ticket {t['sameTicket']:.0%}; mean KL {t['meanKl']:.4f}, "
            f"max diff {t['maxDiff']:.4f} ({t['maxSe']:.1f} SE); top-two gap {'/'.join(str(g) for g in t['topGap'])} "
            f"of {t['draws']} draws")


def facts_line(result):
    """What the log line says of the two facts of 25 Dec 2026: how far the probabilities move, and the smallest pattern
    these windows could show at all."""
    spread, best, reading = result.get("spread"), result.get("bestCase"), result.get("inputReading")
    said = ""
    if spread:
        said += (f"; a probability moves by at most {spread['max']:.4f} between two windows, {spread['mean']:.4f} on average"
                 if spread["max"] > 0 else "; the same output on every window")
    if best:
        said += (f"; a perfect reader needs, at every position, a value that follows the previous one on {best['chance']:.1%} of the draws "
                 f"instead of {best['fair']:.1%} to clear the bar half the time")
    if reading:
        said += (f"; {'reacts to the last draws, to be confirmed' if reading['reads'] else 'no reaction to the last draws shown'} "
                 f"(z {reading['z']:+.1f} over {reading['draws']} draws, bar {READS_Z:g}; its own top numbers held "
                 f"{reading['rowHit']:.1%} of the drawn ones, the most frequent numbers {reading['countsHit']:.1%})")
    special = result.get("specialReading")
    if special:
        said += (f"; the special numbers: {'reacts to the last draws, to be confirmed' if special['reads'] else 'no reaction to the last draws shown'} "
                 f"(z {special['z']:+.1f} over {special['draws']} draws, bar {READS_Z:g}; its own top values held "
                 f"{special['rowHit']:.1%} of the drawn ones, the most frequent {special['countsHit']:.1%})")
    return said


def _loss_smoothing(model, output_name):
    """The label smoothing of the row's compiled loss for one output (a dict
    of losses per output for the two-head rows, one loss otherwise)."""
    loss = getattr(model, "loss", None)
    if hasattr(loss, "keys"):
        loss = loss.get(output_name)
    return float(getattr(loss, "label_smoothing", 0.0) or 0.0)


def _split_heads(outputs, main_digits):
    """The row's output as a list of heads: one array, or main and special."""
    if not isinstance(outputs, (list, tuple)):
        outputs = [outputs]
    return list(outputs[:2])


# the memorise rows' check (2026-12-28): windows read, spread evenly over the training windows, and the share a row gives
# back in its worst position to have memorised - the boosting twins' two numbers (src/BoostingBase.py TRAINING_CHECK_DRAWS
# and MEMORISED_FROM), repeated so that this module loads no boosting library
MEMORISED_WINDOWS = 256
MEMORISED_FROM = 0.9


def memorised_share(model, X, targets, epochs=None, sample=MEMORISED_WINDOWS):
    """
    How much of its own training draws a "<row> · Memorise" network gives back (2026-12-28), as the boosting twins say
    of themselves (src/BoostingBase.py training_check, 25 Dec 2026): several did not memorise and nothing on the row
    said so. X and targets are what train_model got: the training windows and the one-hot targets, one array or a dict
    per output. A window whose special target is masked (all zero) is not read there. None without windows, else
      accuracy  the share of the drawn values that are the network's most probable value of their position
      lowest    the same in the worst position
      counts    the share that playing each position's most frequent value every time gives back on the same windows
      epochs    the epochs it trained
      ok        lowest is MEMORISED_FROM or more
    """
    heads = list(targets.values()) if isinstance(targets, dict) else [targets]
    if X is None or not len(X):
        return None
    rows = np.linspace(0, len(X) - 1, min(len(X), int(sample))).astype(int)
    outputs = _split_heads(model.predict(np.asarray(X)[rows], verbose=0), None)
    hits, frequent, tries = [], [], []
    for output, target in zip(outputs, heads):
        target = np.asarray(target)
        kept, drawn = target[rows].sum(axis=-1) > 0, target[rows].argmax(axis=-1)
        top = target.sum(axis=0).argmax(axis=-1)
        hits += list(((np.asarray(output).argmax(axis=-1) == drawn) & kept).sum(axis=0))
        frequent += list(((top[None, :] == drawn) & kept).sum(axis=0))
        tries += list(kept.sum(axis=0))
    shares = [h / t for h, t in zip(hits, tries) if t]
    if not shares:
        return None
    total = float(sum(tries))
    return {"accuracy": round(float(sum(hits)) / total, 3), "lowest": round(float(min(shares)), 3),
            "counts": round(float(sum(frequent)) / total, 3), "epochs": None if epochs is None else int(epochs),
            "ok": bool(min(shares) >= MEMORISED_FROM)}


def _training_check(model, X_train, train_targets, main_digits, label, served, offset):
    """learning_check without validation windows (20 Dec 2026): check_training on all the training windows. Anything
    that cannot be computed gives the bare UNCHECKED label, never None: no older verdict may stay on the row (the
    reason UNCHECKED exists)."""
    try:
        if X_train is None or len(train_targets) == 0:
            print(f"Learning check ({label}): no validation windows - the row trains on every draw and is not checked")
            return dict(UNCHECKED)
        if len(X_train) != len(train_targets):
            raise ValueError(f"{len(X_train)} training windows for {len(train_targets)} targets")
        outputs = _split_heads(model.predict(X_train, verbose=0), main_digits)
        heads = [(outputs[0], train_targets[:, :main_digits], train_targets[:, :main_digits],
                  _loss_smoothing(model, "main_output"))]
        if len(outputs) > 1:
            heads.append((outputs[1], train_targets[:, main_digits:], train_targets[:, main_digits:],
                          _loss_smoothing(model, "special_output")))
        served_heads = None if served is None else _split_heads(served, main_digits)
        result = check_training(heads, served_heads, int(offset))
        print(training_line(label, result))
        return result
    except Exception as e:
        print(f"Learning check ({label}): no validation windows; the check on its training draws failed ({e}) - not checked")
        return dict(UNCHECKED)


def learning_check(model, X_val, train_targets, val_targets, main_digits, label="", X_train=None, served=None, offset=0):
    """
    The label for a trained Keras row: predicts its validation windows and
    scores them per head with check_predictions. train_targets/val_targets
    are the 0-based next draws the row was trained and validated on (run()'s
    y and y_val), main_digits the main head's positions; the smoothing comes
    from the row's compiled loss, so the baseline is smoothed exactly as the
    row's targets are. Returns None, with one log line, when it cannot be
    computed: the label must never cost the row its prediction.

    Without validation windows (validation share 0) the row is read on all
    its training windows X_train instead (check_training, 20 Dec 2026); served is
    the row's served output (helpers.predict_numbers) and offset the value of
    class 0 (run()'s min_label), for the tickets on the label.
    """
    try:
        train_targets = np.asarray(train_targets, dtype=int)
        val_targets = np.asarray(val_targets, dtype=int)
        if len(val_targets) == 0:
            # the row holds no draw back (its validation share is 0, src/ValidationSplit.py, 15 Dec 2026): read on its
            # training draws, which can say counts-only but never learns (20 Dec 2026)
            return _training_check(model, X_train, train_targets, main_digits, label, served, offset)
        outputs = model.predict(X_val, verbose=0)
        if not isinstance(outputs, (list, tuple)):
            outputs = [outputs]
        heads = [(outputs[0], train_targets[:, :main_digits], val_targets[:, :main_digits],
                  _loss_smoothing(model, "main_output"))]
        if len(outputs) > 1:
            heads.append((outputs[1], train_targets[:, main_digits:], val_targets[:, main_digits:],
                          _loss_smoothing(model, "special_output")))
        result = check_predictions(heads)
        if result["verdict"] == "unchecked":
            print(f"Learning check ({label}): only {result['windows']} validation windows (under {MIN_WINDOWS}) - "
                  f"unchecked; val_loss {result['valLoss']:.4f} against {result['baselineLoss']:.4f} for the training "
                  f"frequencies (margin {result['margin']:.4f}), the same argmax ticket on {result['sameTicket']:.0%}")
            return result
        print(f"Learning check ({label}): val_loss {result['valLoss']:.4f} against {result['baselineLoss']:.4f} for the "
              f"training frequencies (margin {result['margin']:.4f}) - {result['verdict']}; the same argmax ticket on "
              f"{result['sameTicket']:.0%} of {result['windows']} validation windows"
              f"{' (input-blind)' if result['inputBlind'] else ''}{facts_line(result)}")
        return result
    except Exception as e:
        print(f"Learning check ({label}) skipped: {e}")
        return None


if __name__ == "__main__":
    import json
    import os

    failures = []

    def check(condition, message):
        if not condition:
            failures.append(message)

    rng = np.random.default_rng(7)
    K, positions, train_n, val_n, s = 10, 3, 2800, 700, 0.05
    # a fair 3-digit draw: nothing in the window says anything about the next draw
    train = rng.integers(0, K, size=(train_n, positions))
    val = rng.integers(0, K, size=(val_n, positions))

    # 1. the collapsed row: the smoothed training frequencies for every window
    prior = smoothed_frequencies(train, K, s)
    collapsed = check_predictions([(np.broadcast_to(prior, (val_n, positions, K)), train, val, s)])
    check(abs(collapsed["valLoss"] - collapsed["baselineLoss"]) < 1e-6, f"the frequencies score the baseline: {collapsed}")
    check(collapsed["verdict"] == "counts-only" and collapsed["inputBlind"] and collapsed["sameTicket"] == 1.0,
          f"the collapsed row is counts-only and input-blind: {collapsed}")
    check(0 < collapsed["margin"] < 0.05, f"the hindsight margin is small on a fair draw: {collapsed['margin']}")
    # excessLoss ignores the smoothing: the unsmoothed frequencies score exactly 0 whatever the row was trained with,
    # and the smoothed ones (what the collapsed row serves) only the small cost of the shrinkage
    raw = check_predictions([(np.broadcast_to(class_frequencies(train, K), (val_n, positions, K)), train, val, s)])
    check(raw["excessLoss"] == 0.0 and check_predictions([(np.broadcast_to(class_frequencies(train, K), (val_n, positions, K)),
                                                           train, val, 0.0)])["excessLoss"] == 0.0,
          f"the unsmoothed frequencies have no excess at any smoothing: {raw}")
    check(abs(collapsed["excessLoss"]) < 0.01, f"the collapsed row's excess is near zero: {collapsed}")

    # 2. an input-blind row that beats the training frequencies without reading anything: uniform, when the
    #    frequencies drifted (the pick3 case) - below the baseline, still counts-only
    drift_train = np.concatenate([np.zeros((400, positions), dtype=int), train])  # digit 0 over-represented in training
    uniform = np.full((val_n, positions, K), 1.0 / K)
    drifted = check_predictions([(uniform, drift_train, val, s)])
    check(drifted["valLoss"] < drifted["baselineLoss"] and drifted["verdict"] == "counts-only",
          f"beating drifted frequencies without the input is not learning: {drifted}")

    # 3. a row that reads its input: here the targets are visible to it (a learnable game), most of the mass on
    #    the drawn value - well below every input-blind output
    informative = np.full((val_n, positions, K), 0.3 / (K - 1))
    np.put_along_axis(informative, val[..., None], 0.7, axis=-1)
    learner = check_predictions([(informative, train, val, s)])
    check(learner["verdict"] == "learns" and not learner["inputBlind"], f"an informative row learns: {learner}")
    check(learner["excessLoss"] < -0.5, f"an informative row is far below the frequencies: {learner}")

    # 4. the memorising row: confident and wrong as often as chance - worse than the frequencies, counts-only
    noisy = rng.dirichlet(np.full(K, 0.2), size=(val_n, positions))
    memoriser = check_predictions([(noisy, train, val, s)])
    check(memoriser["valLoss"] > memoriser["baselineLoss"] and memoriser["verdict"] == "counts-only"
          and not memoriser["inputBlind"], f"a memorising row is counts-only and not input-blind: {memoriser}")

    # 5. two heads (Joker+: six digits + the 12-sign zodiac head) sum like Keras' two losses, each head against
    #    its own frequencies; the ticket covers both heads
    zodiac_train = rng.integers(0, 12, size=(train_n, 1))
    zodiac_val = rng.integers(0, 12, size=(val_n, 1))
    zprior = smoothed_frequencies(zodiac_train, 12, s)
    both = check_predictions([(np.broadcast_to(prior, (val_n, positions, K)), train, val, s),
                              (np.broadcast_to(zprior, (val_n, 1, 12)), zodiac_train, zodiac_val, s)])
    check(abs(both["baselineLoss"] - collapsed["baselineLoss"] - cross_entropy(zprior, zodiac_val, s)) < 1e-3,
          f"the heads' losses add up: {both} vs {collapsed}")
    check(both["inputBlind"] and both["verdict"] == "counts-only", f"a collapsed two-head row: {both}")
    flipped = np.broadcast_to(zprior, (val_n, 1, 12)).copy()
    flipped[::2, 0, :] = flipped[::2, 0, ::-1]  # the sign head changes its mind on every other window
    check(not check_predictions([(np.broadcast_to(prior, (val_n, positions, K)), train, val, s),
                                 (flipped, zodiac_train, zodiac_val, s)])["inputBlind"],
          "a head that follows the input breaks the shared ticket")

    # 6. Keras parity: smoothing and clipping as categorical_crossentropy does them (worked by hand)
    p = np.array([[[0.5, 0.5, 0.0]]])
    hand = -((1 - 0.1 + 0.1 / 3) * np.log(0.5) + 0.1 / 3 * np.log(0.5) + 0.1 / 3 * np.log(EPS))
    check(abs(cross_entropy(p, [[0]], 0.1) - hand) < 1e-9, f"smoothing and clipping: {cross_entropy(p, [[0]], 0.1)} vs {hand}")
    check(abs(cross_entropy(np.full((1, 1, 10), 0.1), [[3]]) - np.log(10)) < 1e-9, "uniform scores ln K")

    # 7. the compiled loss decides the smoothing; nothing computable -> None, never an exception
    class Loss:
        def __init__(self, label_smoothing):
            self.label_smoothing = label_smoothing

    class Model:
        def __init__(self, loss, outputs):
            self.loss, self.outputs = loss, outputs

        def predict(self, X, verbose=0):
            return self.outputs

    check(_loss_smoothing(Model({"main_output": Loss(0.06), "special_output": Loss(0.0)}, None), "main_output") == 0.06
          and _loss_smoothing(Model({"main_output": Loss(0.06), "special_output": Loss(0.0)}, None), "special_output") == 0.0
          and _loss_smoothing(Model(Loss(0.02), None), "main_output") == 0.02
          and _loss_smoothing(Model("categorical_crossentropy", None), "main_output") == 0.0,
          "the smoothing is read per output from the compiled loss")
    one_head = learning_check(Model(Loss(s), np.broadcast_to(prior, (val_n, positions, K))), None, train, val, positions, "synthetic")
    check(one_head == collapsed, f"learning_check on one head equals check_predictions: {one_head} vs {collapsed}")
    two_head = learning_check(Model({"main_output": Loss(s), "special_output": Loss(s)},
                                    [np.broadcast_to(prior, (val_n, positions, K)), np.broadcast_to(zprior, (val_n, 1, 12))]),
                              None, np.concatenate([train, zodiac_train], axis=1), np.concatenate([val, zodiac_val], axis=1),
                              positions, "synthetic two-head")
    check(two_head == both, f"learning_check splits the heads at main_digits: {two_head} vs {both}")
    check(learning_check(Model(Loss(s), np.zeros((0, positions, K))), None, train, val[:0], positions, "empty") == UNCHECKED,
          "no validation windows -> the unchecked label, not a verdict")
    check(learning_check(Model(Loss(s), np.zeros((5, positions, K))), None, train, val, positions, "mismatch") is None,
          "a shape mismatch -> None")
    # a NaN output (finite weights that overflow) is no label: a NaN loss would make the day file invalid JSON
    overflow = np.broadcast_to(prior, (val_n, positions, K)).copy()
    overflow[3, 1, :] = np.nan
    check(learning_check(Model(Loss(s), overflow), None, train, val, positions, "non-finite") is None,
          "non-finite predictions -> None")
    json.dumps(collapsed)

    # 7b. too few validation windows (21 Dec 2026): under MIN_WINDOWS no verdict and no input-blind fact, the numbers
    #     kept. The collapsed row (one ticket on every window) at 2, 19 and 20 windows: before, counts-only and
    #     input-blind at all three; and a row with 0.7 on the drawn value, which 2 windows cannot show
    def few(probs, w):
        return check_predictions([(np.broadcast_to(probs, (val_n, positions, K))[:w] if probs.ndim == 2 else probs[:w], train, val[:w], s)])
    # 9 and 12 (21 Dec 2026): strict windows the fallback cannot lift to 20, and the tuner's 12 on cryptomonth's size
    for w in (2, 9, 12, 19):
        short = few(prior, w)
        check(short["verdict"] == "unchecked" and short["reason"] == FEW_WINDOWS_REASON and short["inputBlind"] is False
              and short["windows"] == w and short["sameTicket"] == 1.0 and short["margin"] > 0
              and abs(short["valLoss"] - short["baselineLoss"]) < 1e-6 and "excessLoss" in short,
              f"{w} validation windows: unchecked with its numbers, not input-blind: {short}")
    enough = few(prior, MIN_WINDOWS)
    check(enough["verdict"] == "counts-only" and enough["inputBlind"] is True and enough["windows"] == MIN_WINDOWS and "reason" not in enough,
          f"{MIN_WINDOWS} validation windows: the verdict and the input-blind fact are read: {enough}")
    more = few(prior, MIN_WINDOWS + 1)
    check(more["verdict"] == "counts-only" and more["inputBlind"] is True and "reason" not in more,
          f"{MIN_WINDOWS + 1} validation windows: read as well: {more}")
    two_windows = few(informative, 2)
    check(two_windows["verdict"] == "unchecked" and not two_windows["inputBlind"] and two_windows["valLoss"] < two_windows["baselineLoss"],
          f"an informative row on 2 windows: unchecked, its losses kept: {two_windows}")
    check(few(informative, MIN_WINDOWS)["verdict"] == "learns", "the informative row on 20 windows learns")
    via = learning_check(Model(Loss(s), np.broadcast_to(prior, (val_n, positions, K))[:2]), None, train, val[:2], positions, "two windows")
    check(via == few(prior, 2), f"learning_check passes the unchecked result on: {via}")
    json.dumps([enough, two_windows])

    # 7c. whether the probabilities move with the input, and the smallest pattern these windows can show (25 Dec 2026)
    check(collapsed["spread"] == {"max": 0.0, "mean": 0.0}, f"one output on every window: no movement: {collapsed['spread']}")
    # one ticket on every window whose probabilities do follow the input: sameTicket 1.0 as the collapsed row's, and
    # the movement tells the two apart
    leaning = np.broadcast_to(prior, (val_n, positions, K)).copy()
    top = leaning.argmax(axis=-1)
    np.put_along_axis(leaning, top[..., None], 0.2 + 0.1 * (np.arange(val_n) % 2)[:, None, None], axis=-1)
    leaning /= leaning.sum(axis=-1, keepdims=True)
    leans = check_predictions([(leaning, train, val, s)])
    pairs = np.abs(leaning[:, None] - leaning[None, :])[np.triu_indices(val_n, 1)]
    check(leans["inputBlind"] and leans["sameTicket"] == 1.0 and abs(leans["spread"]["max"] - pairs.max()) < 1e-6
          and abs(leans["spread"]["mean"] - pairs.mean()) < 1e-6 and leans["spread"]["max"] > 0.05,
          f"one ticket, moving probabilities: {leans['spread']} vs {pairs.max()}, {pairs.mean()}")
    del pairs
    check(few(prior, 1)["spread"] is None and few(leaning, 2)["spread"]["max"] == leans["spread"]["max"]
          and few(prior, 2)["bestCase"] is None, "one window: no movement to read; under 20 windows: no smallest pattern")
    # two heads: the largest over both, the mean over all their cells
    check(check_predictions([(np.broadcast_to(prior, (val_n, positions, K)), train, val, s), (flipped, zodiac_train, zodiac_val, s)])["spread"]["max"]
          == round(float((flipped.max(axis=0) - flipped.min(axis=0)).max()), 6), "the spread covers the special head")
    # the smallest pattern: its gain, smoothed as the row's loss is, reaches from ln K to the bar
    best = collapsed["bestCase"]
    bar = collapsed["baselineLoss"] - collapsed["margin"]
    check(abs(np.log(K) - achievable_gain(K, best["rho"] * (1 - s)) - bar) < 2e-4 and best["fair"] == 0.1
          and abs(best["chance"] - (best["rho"] + (1 - best["rho"]) / K)) < 1e-4 and 0.02 < best["rho"] < 0.08,
          f"rho whose gain reaches the bar: {best} at bar {bar}")
    # ... and it is the bar in practice: the true conditional probabilities at the mean smallest rho of 40 histories
    # read 'learns' on about half of 40 others, at half that rho on few, at twice it on nearly all
    def perfect(rho, seed):
        r = np.random.default_rng(seed)
        x = np.zeros((train_n + val_n + 1, positions), dtype=int)
        follow, fresh = r.random(x.shape) < rho, r.integers(0, K, x.shape)
        for i in range(1, len(x)):
            x[i] = np.where(follow[i], (x[i - 1] + 1) % K, fresh[i])
        out = np.full((val_n, positions, K), (1 - rho) / K)
        np.put_along_axis(out, ((x[train_n:-1] + 1) % K)[..., None], rho + (1 - rho) / K, axis=-1)
        return check_predictions([(out * (1 - s) + s / K, x[1:train_n + 1], x[train_n + 1:], s)])
    typical = np.mean([perfect(0.0, 100 + i)["bestCase"]["rho"] for i in range(40)])
    cleared = {f: float(np.mean([perfect(f * typical, 200 + i)["verdict"] == "learns" for i in range(40)])) for f in (0.5, 1.0, 2.0)}
    print(f"bestCase on the synthetic digits: rho {typical:.4f}; a perfect reader reads 'learns' at 0.5, 1 and 2 times it on {cleared}")
    check(cleared[0.5] <= 0.25 and 0.25 <= cleared[1.0] <= 0.75 and cleared[2.0] >= 0.9, f"a perfect reader clears the bar around bestCase: {cleared}")
    # both heads carry the pattern: their gains add up; a set game and a skewed one have none
    reach = achievable_gain(K, both["bestCase"]["rho"] * (1 - s)) + achievable_gain(12, both["bestCase"]["rho"] * (1 - s))
    check(abs(np.log(K) + np.log(12) - reach - (both["baselineLoss"] - both["margin"])) < 2e-4,
          f"two heads: the gains add up to the bar: {both['bestCase']}")
    numbers = np.sort(np.argsort(rng.random((1000, 45)), axis=1)[:, :6], axis=1)
    flat = np.full((200, 6, 45), 1.0 / 45)
    check(check_predictions([(flat, numbers[:800], numbers[800:], s)])["bestCase"] is None, "a set game has no lag-1 series per position")
    bins = rng.choice(5, size=(1000, 4), p=[.05, .15, .50, .25, .05])
    check(check_predictions([(np.full((200, 4, 5), 0.2), bins[:800], bins[800:], s)])["bestCase"] is None, "skewed values: none")
    check(check_predictions([(np.broadcast_to(prior, (train_n, positions, K)), train, train, s)])["bestCase"] is None, "no margin: none")
    check("NaN" not in json.dumps([collapsed, leans, both, few(prior, 1)], allow_nan=False), "valid JSON")

    # 7d. the second reading on the set games (2026-12-28). A row that reads a rule the loss does not reward: made-up
    #     draws of 20 out of 70 where the numbers of the draw before are likelier, and an output that leans to them but
    #     carries so much noise of its own that its loss stays above the frequencies'
    def set_history(lift, draws, seed, size=20, numbers=70, drift=0.0):
        r = np.random.default_rng([seed, 28])
        own = r.normal(0, drift, numbers) if drift else np.zeros(numbers)
        out = np.zeros((draws, size), dtype=int)
        last = np.sort(r.choice(numbers, size, replace=False))
        for t in range(draws):
            score = r.gumbel(size=numbers) + (own * (t >= draws * 0.8))   # the numbers' own chances change at the split
            score[last] += lift
            last = out[t] = np.sort(np.argsort(-score)[:size])
        return out

    def set_output(draws, first, lean, noise, seed):
        """a row's (windows, 20, 70) output: every position the same tilt over the numbers, towards the last draw's"""
        r = np.random.default_rng([seed, 29])
        tilt = r.normal(0, noise, (len(draws) - first, 70)) if noise else np.zeros((len(draws) - first, 70))
        for w, t in enumerate(range(first, len(draws))):
            tilt[w, draws[t - 1]] += lean
        flat = np.exp(tilt) / np.exp(tilt).sum(axis=1, keepdims=True)
        return np.repeat(flat[:, None], 20, axis=1)

    ruled = set_history(1.0, 1500, 1)
    reader = check_predictions([(set_output(ruled, 1200, 0.25, 0.5, 1), ruled[1:1200], ruled[1200:], 0.0)])
    ir = reader["inputReading"]
    check(reader["verdict"] == "counts-only" and ir["reads"] is True and ir["z"] > READS_Z and ir["draws"] == 300
          and ir["rowHit"] > ir["countsHit"], f"a row that reads its input while its loss reads counts-only: {reader}")
    # the same rule and an output that does not look at it, or looks at nothing: no reading; one constant output is 0
    aside = check_predictions([(set_output(ruled, 1200, 0.0, 0.5, 2), ruled[1:1200], ruled[1200:], 0.0)])["inputReading"]
    check(aside["reads"] is False and abs(aside["z"]) < READS_Z, f"an output that moves without reading: {aside}")
    # drift: the numbers' own chances change where the validation windows begin. A constant output that happens to lean
    # to today's numbers beats the counts' numbers on them, and still reads exactly 0
    moved = set_history(0.0, 1500, 3, drift=0.6)
    lucky = smoothed_frequencies(moved[1200:], 70, 0.5)
    blind_set = check_predictions([(np.broadcast_to(lucky, (300, 20, 70)), moved[:1200], moved[1200:], 0.0)])["inputReading"]
    check(blind_set["z"] == 0.0 and blind_set["reads"] is False and blind_set["rowHit"] > blind_set["countsHit"] + 0.02,
          f"an output that ignores its input reads 0 under drift, whatever it hits: {blind_set}")
    # by hand: the statistic on a small case, and fair draws read as often as a z does
    p, v = set_output(ruled, 1475, 0.3, 0.3, 4), ruled[1475:]
    inc, hit = p.sum(axis=1), np.eye(70)[v].sum(axis=1)
    per = [sum((inc[t, j] - inc[:t, j].mean()) * hit[t, j] for j in range(70)) for t in range(1, 25)]
    check(input_reading(p, ruled[:1475], v)["z"] == round(float(np.mean(per) / (np.std(per, ddof=1) / np.sqrt(24))), 2), "worked by hand")
    fair_z = [input_reading(set_output(h, 300, 0.3, 0.3, i), h[:300], h[300:])["z"] for i, h in
              ((i, set_history(0.0, 500, 100 + i)) for i in range(120))]
    print(f"inputReading on 120 fair histories: mean z {np.mean(fair_z):+.2f}, SD {np.std(fair_z, ddof=1):.2f}, "
          f"above 2: {sum(z > 2 for z in fair_z)}, above 3: {sum(z > 3 for z in fair_z)}")
    check(0.8 < np.std(fair_z, ddof=1) < 1.25 and sum(z > READS_Z for z in fair_z) <= 2, "z is a z on fair draws")
    # a row that leans to, or away from, the numbers of the last 30 draws, on EuroDreams' size and fair draws: no lean
    # shows either way (centred on the mean over all windows: z about -4 and +4)
    def counting(sign, seed, windows=66, span=30, numbers=40):
        h = set_history(0.0, 328, 500 + seed, size=6, numbers=numbers)
        seen = np.cumsum(np.eye(numbers)[h].sum(axis=1), axis=0)
        recent = np.stack([seen[t - 1] - seen[t - 1 - span] for t in range(328 - windows, 328)]) / span
        lean = np.exp(sign * recent)
        return input_reading(np.repeat((lean / lean.sum(axis=1, keepdims=True))[:, None], 6, axis=1), h[:-windows], h[-windows:])["z"]
    for sign in (1, -1):
        leans_z = [counting(sign, seed) for seed in range(60)]
        check(abs(np.mean(leans_z)) < 0.5 and sum(z > READS_Z for z in leans_z) <= 2, f"lean {sign} on fair draws: mean z {np.mean(leans_z):+.2f}")
    # a positional game, and too few windows: no reading; a second head does not enter it
    check(collapsed["inputReading"] is None and few(prior, 5)["inputReading"] is None, "a positional game keeps the loss alone")
    check(input_reading(p[:19], ruled[:1475], v[:19]) is None and input_reading(p[:20], ruled[:1475], v[:20]) is not None,
          "under 20 windows nothing is read")
    stars = rng.integers(0, 12, size=(1500, 1))
    with_star = check_predictions([(set_output(ruled, 1200, 0.25, 0.5, 1), ruled[1:1200], ruled[1200:], 0.0),
                                   (np.full((300, 1, 12), 1 / 12), stars[1:1200], stars[1200:], 0.0)])
    check(with_star["inputReading"] == ir, "the main numbers only")
    check("reacts to the last draws" in facts_line(reader) and "no reaction" in facts_line({"inputReading": aside}), facts_line(reader))
    json.dumps([reader, blind_set], allow_nan=False)

    # 7e. the same reading of the special head (2026-12-29), on the games' own sizes: stars 2 of 12, dream number 1 of 5,
    #     sign 1 of 12. The specials follow the previous ones + 1 with probability rho, the main numbers know nothing
    def specials(rho, draws, count, values, seed):
        r = np.random.default_rng([seed, 31])
        rows = [sorted(r.choice(values, count, replace=False))]
        while len(rows) < draws:
            carried = {int(v + 1) % values for v in rows[-1] if r.random() < rho}
            rows.append(sorted(list(carried) + [int(v) for v in r.permutation(values) if v not in carried][:count - len(carried)]))
        return np.array(rows)

    def follower(rows, first, values, lean, step=1):
        """an output that leans to (or away from) the previous special numbers + step"""
        tilt = np.zeros((len(rows) - first, values))
        np.put_along_axis(tilt, (rows[first - 1:-1] + step) % values, float(lean), axis=1)
        flat = np.exp(tilt) / np.exp(tilt).sum(axis=1, keepdims=True)
        return np.repeat(flat[:, None], rows.shape[1], axis=1)
    fair_main = set_history(0.0, 1040, 77, size=5, numbers=50)
    flat_main = np.full((208, 5, 50), 1.0 / 50)
    ruled_main = set_output(ruled[:1040], 832, 0.25, 0.5, 5)
    for count, values, total, held in ((2, 12, 1040, 208), (1, 5, 328, 66), (1, 12, 1040, 208)):
        rows, first = specials(0.5, total, count, values, 9), total - held
        parts = lambda main, probs: check_predictions([main, (probs, rows[1:first], rows[first:], 0.05)])
        quiet_main = (flat_main[:held], fair_main[:first], fair_main[first:total], 0.0)
        seen = parts(quiet_main, follower(rows, first, values, 1.0))
        sr = seen["specialReading"]
        check(sr["reads"] is True and sr["z"] > READS_Z and sr["draws"] == held and sr["rowHit"] > sr["countsHit"] and set(sr) == set(ir)
              and seen["inputReading"]["z"] == 0.0, f"a rule in {count} of {values} specials is read, on the special head alone: {seen}")
        # a constant output is 0 whatever it hits, also while the MAIN head reads its input: the special reading that took
        # the main head by mistake would read there
        still = parts((ruled_main[:held], ruled[1:832], ruled[832:832 + held], 0.0), np.broadcast_to(smoothed_frequencies(rows[first:], values, 0.3), (held, count, values)))
        check(still["specialReading"]["z"] == 0.0 and still["specialReading"]["reads"] is False and still["inputReading"]["z"] > READS_Z,
              f"a constant special head reads 0 beside a main head that reads: {still}")
        other = parts(quiet_main, follower(specials(0.5, total, count, values, 10), first, values, 1.0))["specialReading"]
        check(other["reads"] is False, f"an output that follows another history: {other}")
    check("the special numbers: reacts to the last draws" in facts_line(seen) and "the special numbers" not in facts_line(reader), facts_line(seen))
    check(reader["specialReading"] is None and collapsed["specialReading"] is None and both["specialReading"]["z"] == 0.0,
          "no special head: no reading; Joker+'s sign has one beside a positional main head")
    # the guards: too few windows, another width than the targets, values that repeat within a draw
    stars12 = specials(0.0, 400, 2, 12, 11)
    lean12 = follower(stars12, 300, 12, 1.0)
    check(special_reading(lean12, stars12[:300], stars12[300:]) is not None and special_reading(lean12[:20], stars12[:300], stars12[300:320]) is not None
          and special_reading(lean12[:19], stars12[:300], stars12[300:319]) is None, "20 windows are read, 19 not")
    twice = stars12.copy()
    twice[5] = 3
    check(special_reading(lean12[:, :1], stars12[:300], stars12[300:]) is None and special_reading(lean12, stars12[:300, :1], stars12[300:]) is None
          and special_reading(lean12, stars12[:300], stars12[300:, 0]) is None and special_reading(lean12[1:], stars12[:300], stars12[300:]) is None
          and special_reading(lean12, twice[:300], twice[300:]) is None, "another width, or a repeated star: no reading")
    check(special_reading(ruled_main, ruled[1:832], ruled[832:1040]) is None, "20 of 70 is no special head")
    # z against the law it stands for: the same leanings and 400,000 fair sets of draws
    for count, values, windows in ((1, 5, 30), (2, 12, 40)):
        r = np.random.default_rng([count, 33])
        leans_of = np.exp(r.normal(0, 4.0, (windows, values)))
        leans_of = count * (leans_of / leans_of.sum(axis=1, keepdims=True) - 1.0 / values)
        sets = np.array(list(itertools.combinations(range(values), count)))
        could = leans_of[:, sets].sum(axis=-1)
        sums = np.zeros(400000)
        for row in could:
            sums += row[r.integers(0, len(sets), len(sums))]
        for share in (0.3, 0.02, 0.002):
            target = np.quantile(sums, 1.0 - share)
            # the draw per window (one set) whose sum is nearest the target: greedy from the best windows down
            pick = could.argmin(axis=1)
            for w in np.argsort(could.min(axis=1) - could.max(axis=1)):
                here = could[np.arange(windows), pick].sum() - could[w, pick[w]]
                pick[w] = int(np.abs(here + could[w] - target).argmin())
            drawn = np.zeros((windows + 1, values))
            np.put_along_axis(drawn[1:], sets[pick], 1.0, axis=1)
            total = could[np.arange(windows), pick].sum()
            wanted = -statistics.NormalDist().inv_cdf(float((sums >= total).mean()))
            check(abs(_fair_law_z(leans_of, drawn, count) - wanted) < 0.015, f"{count} of {values}: z {_fair_law_z(leans_of, drawn, count):.2f}, by simulation {wanted:.2f}")
    # an output that moves on three windows and is right on all three: 1 in 125, not more
    three = np.zeros((40, 5))
    three[[3, 9, 20]] = [0.8, -0.2, -0.2, -0.2, -0.2]
    first_drawn = np.concatenate([np.zeros((1, 5)), np.tile(np.eye(5)[0], (40, 1))])
    check(2.2 < _fair_law_z(three, first_drawn, 1) < 2.42, f"three lucky windows: {_fair_law_z(three, first_drawn, 1)}")
    # a head that stands still but for one window and is wrong there: nothing was seen. The formula alone gave up to 3.8
    once = np.full((300, 1, 12), 1.0 / 12)
    once[250, 0] = [0.945] + [0.005] * 11
    wrong = []
    for seed in range(300):
        rows = np.random.default_rng([seed, 35]).integers(0, 12, (300, 1))
        rows[250] = 1 + seed % 11
        wrong.append(special_reading(once, rows, rows)["z"])
    check(max(wrong) < 1.5, f"a head that moves once, and wrongly: z {max(wrong)}")
    # fair specials read as often as a z does, for an output that leans away from the last value: the case where the mean
    # over its standard error passes 3 in about 1% (EuroDreams' size)
    away = {"law": [], "plain": []}
    for seed in range(1500):
        rows = np.random.default_rng([seed, 34]).integers(0, 5, (66 + 1, 1))
        _, drawn, moved = _leaning(follower(rows, 1, 5, -3.0, step=0), rows[1:])
        away["law"].append(_fair_law_z(moved, drawn, 1)), away["plain"].append(_standard_z(moved, drawn, 1))
    check(special_reading(follower(rows, 1, 5, -3.0, step=0), rows, rows[1:])["z"] == round(away["law"][-1], 2) != round(away["plain"][-1], 2),
          "the special head is judged by the fair law, not by the mean over its standard error")
    shares = {k: float(np.mean(np.array(v) > READS_Z)) for k, v in away.items()}
    print(f"specialReading on 1500 fair histories of EuroDreams' size, an output that avoids the last value: mean z {np.mean(away['law']):+.2f}, "
          f"SD {np.std(away['law'], ddof=1):.2f}, above 3: {shares['law']:.2%} (mean over standard error: {shares['plain']:.2%})")
    check(abs(np.mean(away["law"])) < 0.1 and 0.9 < np.std(away["law"]) < 1.1 and shares["law"] <= 0.005 and shares["plain"] > shares["law"],
          f"the special head's z on fair draws: {shares}")
    json.dumps([seen, still], allow_nan=False)

    # 8. the check on the training draws (20 Dec 2026): a row with no validation windows. The fake row reads its
    #    input: X is the window's index, the output that window's row of a fixed table
    class TableModel:
        def __init__(self, loss, *tables):
            self.loss, self.tables = loss, tables

        def predict(self, X, verbose=0):
            rows = np.asarray(X)[:, 0]
            return self.tables[0][rows] if len(self.tables) == 1 else [t[rows] for t in self.tables]

    n = 3000
    X_all = np.arange(n)[:, None]
    fair = rng.integers(0, K, size=(n, positions))
    fprior = smoothed_frequencies(fair, K, s)
    fcounts = np.stack([np.bincount(fair[:, p], minlength=K) for p in range(positions)])
    fall = np.broadcast_to(fprior, (n, positions, K))

    def training(probs, targets=fair, served=None, offset=0, smoothing=s):
        return check_training([(probs, targets, targets, smoothing)], served, offset)

    def on_bar(result, probs, targets, smoothing=s):
        """the loss rule worked independently: counts-only exactly when the row's loss is not below the frequencies'"""
        below = cross_entropy(probs, targets, smoothing) < cross_entropy(smoothed_frequencies(targets, K, smoothing), targets, smoothing) - 1e-9
        return result["verdict"] == ("unchecked" if below else "counts-only")

    # 8a. a fair draw and the input-blind output (the training frequencies) on all its windows: counts-only by the
    #     loss, on the bar itself (margin 0); both facts hold
    blind = training(fall, served=[fprior])
    tb = blind["training"]
    check(blind["verdict"] == "counts-only" and blind["basis"] == "training" and tb["inputBlind"] and tb["near"]
          and tb["windows"] == n and tb["draws"] == n and tb["margin"] == 0 and tb["maxSe"] == 0 and tb["meanKl"] == 0
          and tb["servedIsCounts"] is True and tb["servedGap"] == [0] * positions and tb["countsAgree"] == [1.0] * positions
          and "countsBy" not in tb, f"the frequencies on a fair draw: counts-only on its training draws: {blind}")
    top_two = np.sort(fcounts, axis=-1)[:, -2:]
    check(tb["topGap"] == [int(b - a) for a, b in top_two], f"the gap between the two most frequent values: {tb['topGap']}")
    check(tb["countsTicket"] == [int(v) for v in class_frequencies(fair, K).argmax(axis=-1)]
          and abs(tb["loss"] - tb["baselineLoss"]) < 1e-6, f"the counts ticket, on the bar: {tb}")
    # no top-level validation key: a reader of valLoss / excessLoss / sameTicket gets nothing in-sample
    check(not {"valLoss", "excessLoss", "sameTicket", "baselineLoss", "margin"} & set(blind)
          and blind["windows"] == 0 and blind["reason"] == UNCHECKED["reason"], f"the training numbers are nested: {blind}")
    check(training(fall, served=[fprior], offset=1)["training"]["countsTicket"] == [v + 1 for v in tb["countsTicket"]],
          "the tickets are drawn values: class index + offset")
    # a served ticket that differs from the counts says so, and by how many draws its value trails the counts value
    other = fprior.copy()
    other[0] = other[0][::-1]
    od = training(fall, served=[other], offset=1)["training"]
    low = int(fprior[0][::-1].argmax())
    check(od["servedIsCounts"] is False and od["servedTicket"][0] == low + 1
          and od["servedGap"] == [int(fcounts[0].max() - fcounts[0, low]), 0, 0] and od["servedGap"][0] > 0,
          f"a served ticket that differs from the counts: servedIsCounts false, servedGap in draws: {od}")
    check(training(fall)["training"]["servedGap"] is None and training(fall)["training"]["servedTicket"] is None,
          "no served output: no served ticket and no gap")

    # 8b. a row that memorises its training targets: far below the frequencies, in-sample - unchecked, never learns
    memo = np.full((n, positions, K), 0.4 / (K - 1))
    np.put_along_axis(memo, fair[..., None], 0.6, axis=-1)
    memorised = training(memo)
    check(memorised["verdict"] == "unchecked" and not memorised["training"]["inputBlind"]
          and memorised["training"]["loss"] < memorised["training"]["baselineLoss"],
          f"a memorising row is unchecked on its training draws, never learns: {memorised}")

    # 8c. a row that reads a real signal (the next value is the previous one + 1 half of the time): in-sample it
    #     looks like the memoriser - unchecked, never learns
    sig = np.zeros((n, positions), dtype=int)
    sig[0] = fair[0]
    for i in range(1, n):
        sig[i] = np.where(rng.random(positions) < 0.5, (sig[i - 1] + 1) % K, rng.integers(0, K, positions))
    reader = np.full((n, positions, K), 0.5 / K)
    np.put_along_axis(reader, ((np.roll(sig, 1, axis=0) + 1) % K)[..., None], 0.5 + 0.5 / K, axis=-1)
    signal = training(reader, targets=sig)
    check(signal["verdict"] == "unchecked" and not signal["training"]["inputBlind"] and not signal["training"]["near"]
          and signal["training"]["maxSe"] > NEAR_SE, f"a row with a real signal is unchecked in-sample, never learns: {signal}")

    # 8d. near-tied counts (the pick3 504/604 case): two values 2 draws apart at position 1; the output is the
    #     frequencies plus noise well inside their standard error, so its argmax flips between them. near is a fact
    #     (and inputBlind is not); the verdict is the loss rule's, whatever near says
    tied = np.stack([np.repeat(np.arange(K), 360) for _ in range(positions)], axis=1)   # 3600 draws, 360 each
    tied[:2, 0] = 5   # value 5 two draws ahead of 6-9 (and 0 two behind) at position 1
    tied = rng.permuted(tied, axis=0)
    tprior = smoothed_frequencies(tied, K, s)
    tse = np.sqrt(tprior * (1 - tprior) / len(tied))
    wobble = tprior[None] + rng.uniform(-0.3, 0.3, size=(len(tied), positions, K)) * tse[None]
    near = check_training([(wobble, tied, tied, s)], [tprior + 0.3 * tse * (np.arange(K) == 6)])
    tn = near["training"]
    check(tn["near"] and not tn["inputBlind"] and tn["topGap"][0] == 2 and tn["countsTicket"][0] == 5 and tn["countsAgree"][0] < 0.5
          and tn["maxSe"] <= 0.5 and tn["servedIsCounts"] is False and tn["servedTicket"][0] == 6 and tn["servedGap"] == [2, 0, 0]
          and on_bar(near, wobble, tied), f"near-tied counts: near the frequencies as a fact, the verdict by the loss: {near}")
    # the same output pushed past the bar on one window and class: no longer near
    pushed = wobble.copy()
    pushed[7, 2, 3] = tprior[2, 3] + 2.5 * tse[2, 3]
    check(not check_training([(pushed, tied, tied, s)])["training"]["near"], "one window past two standard errors is not near")

    # 8d2. check_training on a subset of the windows (its API allows it; learning_check reads them all): the bar is
    #      what an input-blind output reaches on the windows read, their own frequencies - below the training
    #      frequencies' loss but on that bar is counts-only
    drift = np.concatenate([np.where(rng.random((2000, positions)) < 0.3, 0, rng.integers(0, K, (2000, positions))),
                            rng.integers(0, K, (1000, positions))])
    own = smoothed_frequencies(drift[-1000:], K, s)
    a, b = np.argsort(own[0])[-2:]
    swap = np.broadcast_to(own, (1000, positions, K)).copy()
    rows = np.where(~np.isin(drift[-1000:, 0], [a, b]))[0][::2]
    swap[rows, 0, a], swap[rows, 0, b] = own[0, b], own[0, a]
    bar = check_training([(swap, drift, drift[-1000:], s)])
    tr = bar["training"]
    check(bar["verdict"] == "counts-only" and tr["margin"] > 0.01 and tr["loss"] < tr["baselineLoss"] - 0.01
          and not tr["inputBlind"] and not tr["near"], f"on a subset: below the training frequencies, on the windows' own bar: {bar}")
    # the counts are every training target's, the loss the windows read: the older 2000 draws' zeros lead the counts
    check(tr["windows"] == 1000 and tr["draws"] == 3000 and tr["countsTicket"] == [0] * positions
          and own.argmax(axis=-1).tolist() != [0] * positions, f"on a subset: the counts ticket of all the training targets: {tr}")

    # 8e. through learning_check: no validation windows, every training window read, one head and two heads (the
    #     special head after main_digits), the served output split like the windows
    one = learning_check(TableModel(Loss(s), fall), X_all[:0], fair, fair[:0], positions, "synthetic", X_train=X_all, served=fprior)
    check(one == blind, f"learning_check on its training draws equals check_training: {one} vs {blind}")
    ztr = rng.choice(12, size=(n, 1), p=np.arange(1, 13) ** 2 / (np.arange(1, 13) ** 2).sum())   # skewed: smoothing shows
    zp = smoothed_frequencies(ztr, 12, s)
    two = learning_check(TableModel({"main_output": Loss(s), "special_output": Loss(0.0)}, fall,
                                    np.broadcast_to(smoothed_frequencies(ztr, 12, 0.0), (n, 1, 12))),
                         X_all[:0], np.concatenate([fair, ztr], axis=1), np.zeros((0, positions + 1), dtype=int), positions,
                         "synthetic two-head", X_train=X_all, served=[fprior, smoothed_frequencies(ztr, 12, 0.0)], offset=1)
    tt = two["training"]
    check(two["verdict"] == "counts-only" and len(tt["countsTicket"]) == positions + 1 and len(tt["topGap"]) == positions + 1
          and tt["countsTicket"][-1] == int(zp.argmax()) + 1 and tt["servedIsCounts"] is True and tt["servedGap"] == [0] * (positions + 1)
          and abs(tt["baselineLoss"] - tb["baselineLoss"] - cross_entropy(class_frequencies(ztr, 12), ztr)) < 1e-3,
          f"two heads: the special head with its own smoothing, ticket and gap: {two}")
    # the memoriser through learning_check; and a row that memorises its OLDEST windows only, frequencies on the rest:
    # read on all the windows it is below the bar (the newest 1000 alone would have called it counts-only)
    check(learning_check(TableModel(Loss(s), memo), X_all[:0], fair, fair[:0], positions, "memo", X_train=X_all) == memorised,
          "learning_check on the memoriser equals check_training")
    old_memo = np.array(fall)
    old_memo[: n - 1000] = memo[: n - 1000]
    every = learning_check(TableModel(Loss(s), old_memo), X_all[:0], fair, fair[:0], positions, "old memo", X_train=X_all)
    check(every["verdict"] == "unchecked" and every["training"]["windows"] == n, f"learning_check reads every training window: {every}")
    # blocks of CHUNK windows add up to the check in one piece (n is not a multiple of CHUNK)
    check(n % CHUNK and abs(memorised["training"]["loss"] - round(cross_entropy(memo, fair, s), 4)) < 1e-9
          and abs(signal["training"]["baselineLoss"] - round(cross_entropy(smoothed_frequencies(sig, K, s), sig, s), 4)) < 1e-9,
          "the blocks add up to the whole")

    # 8f. tiny n: every number, nothing read under MIN_WINDOWS windows (both facts false); at MIN_WINDOWS the rule applies
    tiny = training(np.broadcast_to(smoothed_frequencies(fair[:3], K, s), (3, positions, K)), targets=fair[:3])
    check(tiny["verdict"] == "unchecked" and tiny["training"]["windows"] == 3 and not tiny["training"]["inputBlind"]
          and not tiny["training"]["near"], f"three windows: unchecked with its numbers: {tiny}")
    edge = lambda w: training(np.broadcast_to(smoothed_frequencies(fair[:w], K, s), (w, positions, K)), targets=fair[:w])
    check(edge(20)["verdict"] == "counts-only" and edge(19)["verdict"] == "unchecked", "20 windows: the rule applies; 19: not")
    check(learning_check(TableModel(Loss(s), fall), X_all[:0], fair[:1], fair[:0], positions,
                         "one", X_train=X_all[:1])["verdict"] == "unchecked", "one training window: unchecked")
    json.dumps([blind, memorised, signal, near, two, tiny])

    # 8g. nothing computable on the training draws: the bare UNCHECKED label, never None (no older verdict may stay)
    bad = np.array(fall)
    bad[-5, 1, :] = np.nan
    check(learning_check(TableModel(Loss(s), bad), X_all[:0], fair, fair[:0], positions, "nan", X_train=X_all) == UNCHECKED,
          "non-finite outputs on the training windows -> UNCHECKED")
    check(learning_check(TableModel(Loss(s), fall), X_all[:0], fair, fair[:0], positions,
                         "served", X_train=X_all, served=np.zeros((positions + 1, K))) == UNCHECKED,
          "a served output of another shape -> UNCHECKED")
    check(learning_check(TableModel(Loss(s), fall), X_all[:0], fair, fair[:0], positions,
                         "windows", X_train=X_all[:-1]) == UNCHECKED, "windows and targets of different lengths -> UNCHECKED")
    check(learning_check(TableModel(Loss(s), fall), X_all[:0], fair, fair[:0], positions,
                         "no X") == UNCHECKED, "no training windows given -> UNCHECKED, as before")

    # 8h. one ticket whatever the input is a fact, not the verdict: a skewed 5-bin game with a real signal (a hidden
    #     state moves the bins, the middle bin stays the most probable in both states); the row gives the true
    #     conditional probabilities - its argmax never moves, its loss is far below the frequencies': unchecked
    p_a, p_b = np.array([.05, .15, .50, .25, .05]), np.array([.20, .25, .35, .10, .10])
    state = rng.random(n) < 0.5
    skew = np.array([rng.choice(5, p=p_a if st else p_b) for st in state])[:, None]
    skew_probs = np.where(state[:, None, None], p_a[None, None], p_b[None, None]) * (1 - s) + s / 5
    skewed = check_training([(skew_probs, skew, skew, s)])
    ts = skewed["training"]
    check(skewed["verdict"] == "unchecked" and ts["inputBlind"] and ts["sameTicket"] == 1.0 and ts["loss"] < ts["baselineLoss"] - 0.01,
          f"a constant argmax with a real signal is not counts-only: {skewed}")

    # 8i. the edges: 5e-4 nats below the bar is below it (the tolerance is float noise, not an allowance)
    def mixed(e):
        out = fall * (1 - e) + e * np.eye(K)[fair]
        return out / out.sum(axis=-1, keepdims=True)
    on = cross_entropy(fprior, fair, s)
    lo, hi = 0.0, 0.05
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if on - cross_entropy(mixed(mid), fair, s) < 5e-4 else (lo, mid)
    under = mixed(hi)
    gap = on - cross_entropy(under, fair, s)
    check(4.9e-4 < gap < 5.1e-4 and training(under)["verdict"] == "unchecked", f"5e-4 nats below the bar: unchecked ({gap})")
    # the same ticket on exactly 95% of the windows (19 of 20) is inputBlind; on 18 of 20 it is not
    p20 = smoothed_frequencies(fair[:20], K, s)
    flip = np.broadcast_to(p20, (20, positions, K)).copy()
    flip[0, 0] = flip[0, 0][::-1]
    check(training(flip, targets=fair[:20])["training"]["inputBlind"] is True, "the same ticket on 19 of 20 windows: one ticket")
    flip[1, 0] = flip[1, 0][::-1]
    check(training(flip, targets=fair[:20])["training"]["inputBlind"] is False, "18 of 20 windows: not one ticket")
    # meanKl is KL(output || frequencies), worked independently on a non-trivial output
    q = rng.dirichlet(np.ones(K), size=(n, positions))
    kl = float((q * (np.log(q) - np.log(fprior)[None])).sum(axis=-1).mean())
    check(abs(training(q)["training"]["meanKl"] - kl) < 1e-5 and kl > 0.1, f"meanKl is KL(q || f): {training(q)['training']['meanKl']} vs {kl}")
    # countsAgree: per position, the share of the windows whose argmax is the counts value - here every third window
    # (the newest among them) has another argmax at position 1
    third = np.array(fall)
    third[np.arange(n) % 3 == 2, 0] = third[np.arange(n) % 3 == 2, 0, ::-1]
    check(training(third)["training"]["countsAgree"] == [round(1 - np.mean(np.arange(n) % 3 == 2), 3), 1.0, 1.0],
          f"countsAgree, worked by hand: {training(third)['training']['countsAgree']}")
    json.dumps([skewed, training(q)])

    # 9. the memorise rows' share (2026-12-28): a network that knows its draws, one that sits on the frequencies, one that
    #    fails in one position only, and a masked special window that is not read
    onehot = np.eye(K)[fair]
    known = memorised_share(TableModel(Loss(0.0), memo), X_all, onehot, epochs=90)
    check(known == {"accuracy": 1.0, "lowest": 1.0, "counts": known["counts"], "epochs": 90, "ok": True} and 0.05 < known["counts"] < 0.2,
          f"a network that memorised: {known}")
    flat_row = memorised_share(TableModel(Loss(0.0), fall), X_all, onehot, epochs=8)
    check(flat_row["accuracy"] == flat_row["counts"] and flat_row["ok"] is False, f"a network on the frequencies: {flat_row}")
    part_row = np.array(memo)
    part_row[:, 2] = fall[:, 2]
    one_bad = memorised_share(TableModel(Loss(0.0), part_row), X_all, onehot)
    check(one_bad["ok"] is False and one_bad["accuracy"] > 0.6 and one_bad["lowest"] < 0.2 and one_bad["epochs"] is None, f"one position not known: {one_bad}")
    signs = np.eye(12)[ztr]
    signs[: n // 2] = 0.0
    never = np.eye(12)[np.where(np.arange(n)[:, None] < n // 2, 11, ztr)]
    both_heads = memorised_share(TableModel(None, memo, never), X_all, {"main_output": onehot, "special_output": signs})
    check(both_heads["accuracy"] == 1.0 and both_heads["ok"] is True, f"masked windows of the special head are not read: {both_heads}")
    check(memorised_share(TableModel(Loss(0.0), memo), X_all[:0], onehot[:0]) is None, "no windows: nothing")
    json.dumps([known, both_heads])
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "BoostingBase.py")) as handle:
            source = handle.read()
        check(f"TRAINING_CHECK_DRAWS = {MEMORISED_WINDOWS}\n" in source and f"MEMORISED_FROM = {MEMORISED_FROM}\n" in source,
              "the memorise rows of both families are read alike")
    except OSError as error:
        check(False, str(error))

    for message in failures:
        print("FAIL:", message)
    print(f"LearningCheck self-check: {'ok' if not failures else f'{len(failures)} failure(s)'}")
    for title, result in (("collapsed", collapsed), ("drifted+uniform", drifted), ("informative", learner),
                          ("memorising", memoriser), ("two heads", both)):
        print(f"   {title}: {result}")
    raise SystemExit(1 if failures else 0)
