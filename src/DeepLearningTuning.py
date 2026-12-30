"""
The run machinery of HyperoptDeepLearning.py that needs no TensorFlow (6 Nov 2026).

The deep-learning tuner is run by hand and takes days: on production's last study (Joker+ LSTM, 17 Sep 2026) a
trial took 41 minutes - eight trainings of up to 1,000 epochs, one per rebuilt draw - and the default run is
7 games x 7 model types x 15 trials. What this module adds, on the go-ahead for A-E and the gate:

  A  resume       a run keeps a marker (data/hyperOptCache/deeplearning-run.json) with its settings, per study the
                  trials that existed when the run first opened it, and the studies it finished. The same command
                  after a kill (Ctrl+C, OOM, reboot) skips the finished studies and runs only the trials a study
                  still lacks; --fresh starts over. Until then a rerun added --trials MORE trials to every study.
  B  save per study  the gate's decision is written to bestParams_<game>.json and committed when each study ends,
                  not once at the end of the run.
  C  progress     each rebuilt day's validation loss reaches the parent as it is trained (a progress file the
                  training child writes), one log line per day.
  D  pruning      the parent reports the running score to Optuna after each day; a MedianPruner stops a trial
                  whose score after --prune-after-days days is below the median of the earlier trials at that day.
  E  production's budget  every training run is capped at --train-seconds (default 240, Predictor.py's
                  --dl-model-seconds): the daily predictor trains each model for 240 s, the tuner used to train it
                  unlimited, so it chose parameters for a regime production never runs.

The gate (src/TuningGate.py) is the other tuners' champion/challenger: this round's best trial replaces the served
parameters only if it beats them and the untuned defaults - both re-scored on the same days with the same budget -
by GATE_SE_MARGIN standard errors of its own score; the defaults are served back when they score above the
incumbent. The defaults are what Predictor.py trains when a key is missing (PREDICTOR_DEFAULTS below, kept in step
with Predictor.runUnifiedDeepLearningModels and LSTMModel's constructor).

What the score is, and what it is not (7 Nov 2026, the go-ahead after the first production run): minus the
mean over the rebuilt days of the row's excess loss - its plain cross-entropy on its validation windows minus that
of the training frequencies, no label smoothing and no L2 on either (src/LearningCheck.py, excessLoss). 0 = as good
as serving the counts, above 0 = better. Until then it was minus the mean val_loss plus 0.05 x the hits (capped):
val_loss carries the smoothing and the L2 penalty, which are tuned knobs, so the first run (6 Nov, lotto) "won" by
lowering the smoothing - the transformer's 3.304 -> 3.241 and the GNN's 3.282 -> 3.210 are mostly the yardstick
moving (the counts-only baseline is ~3.27 at smoothing 0.05 and ~3.19 at 0), and every one of those rows still read
counts-only. The hits are on the record, not in the score: 0.05 a hit was ~100 standard errors. The old trials
live in the old studies (<game>-<model_type>); this score writes to <game>-<model_type>-skill (STUDY_SUFFIX), since
the sampler and the pruner's median would otherwise mix the two scales. Days default to 3 (DAYS): the 8 warm-started
days of the first run agreed to the third decimal. Still to know: on a game whose frequencies drift, an output that
only shrinks the counts toward uniform also gets above 0, without reading its input - so a positive score is not by
itself learning; the learning check's verdict, counted per day on the record (learns_days), is that test. Its
standard error is taken over those days, which are warm-started retrains on almost the same
history - strongly correlated, so it understates how much a retrain varies; one SE is a floor, not a test. The
validation split is the last 20% of each retrain's history (10 years), which contains the lockbox period
(src/Lockbox.py): this tuner does not withhold it, and its gate records say so (LOCKBOX_NOTE).

    python3 -m src.DeepLearningTuning     # self-check (in npm test)
"""

import json
from collections import Counter
import math
import os
import statistics
from datetime import datetime, timezone

try:
    from src import TuningResult as _tr
    from src import TuningScore as _ts
except ImportError:  # run as a script from src/
    import TuningResult as _tr
    import TuningScore as _ts

# Predictor.py's --dl-model-seconds default (DL_MODEL_SECONDS): the budget every DL training run gets in production
TRAIN_SECONDS = 240
# Prune after this many rebuilt days (the second day's report, step 1); the first PRUNE_STARTUP_TRIALS trials of a
# study are never pruned, so the median has something to stand on
PRUNE_AFTER_DAYS = 2
# 5 since 2026-12-22 (3 until then): on 6-7 Nov the pruner stopped 6, 6 and 9 of 15 trials on a median of three
PRUNE_STARTUP_TRIALS = 5
GATE_SE_MARGIN = 1.0
GATE_REVERT_MARGIN = 0.0
# rebuilt days per trial (-d): the warm-started days barely differ (the 6 Nov lotto run: 3.2917 .. 3.2907 over 8)
DAYS = 3
SCORE_KIND = "skill_vs_counts"
# the studies of this score (old trials scored minus val_loss + hits; their scale must not feed the sampler/pruner)
STUDY_SUFFIX = "skill"
# The aim of a run (14 Nov 2026: "the variety target in the score" - the pick3 UnifiedLstmGruTcn row, 47
# different tickets over 61 draws at about +0.02 nats over the counts, is how the other rows should predict, and the
# skill score pulls every row towards the flat counts and one ticket instead):
#   variety  how much the tickets follow the input - 1 minus the share of a draw's validation windows that got the
#            most common ticket - among candidates that stay within a tolerance of the counts' loss: every
#            tolerance's worth of excess loss above the tolerance costs one full point (the whole variety range)
#   skill    minus the excess loss over the counts (7 Nov 2026), as before
# Each aim has its own studies (study_name): their values are on different scales.
VARIETY_KIND = "variety_within_tolerance"
AIMS = {"variety": VARIETY_KIND, "skill": SCORE_KIND}
AIM = "variety"
# nats of mean excess validation loss over the counts a candidate may carry for free (the example carries
# about 0.020); --loss-tolerance, the page's field
LOSS_TOLERANCE = 0.025
LOSS_TOLERANCE_RANGE = (0.001, 1.0)
RUN_FILE = "deeplearning-run.json"
LOCKBOX_NOTE = ("not withheld: the score is the validation loss on the last 20% of each retrain's history, "
                "which contains the lockbox period")

# What Predictor.py trains a row with when bestParams_<game>.json lacks the key: the prefixed rows read
# bestParams.get(f"{prefix}_{name}", default) (Predictor.configureUnifiedModel: UNIFIED_DL_DEFAULTS with the row's own
# modelDefaults of UNIFIED_DL_MODELS over it - HyperoptDeepLearning._self_check_search holds the two tables
# together); the LSTM rows keep LSTMModel's constructor values for a missing bare key.
#
# The code defaults of 2026-12-23 (audit findings dl-core-and-fixes-1 and -2). Until then every prefixed row shared
# window 20, learning rate 0.001, L2 0.0005, batch 16, 64 units, 4 heads, keyDim 32 (the Transformer window 30) - and
# the planted control (src/PlantedControl.py: pick3 shape, a lag-1 dependency of rho 0.5, 3 seeds, a fresh and a
# warm-started day of 60 epochs) read the TCN, UnifiedLstmTcn, the GNN and the Autoencoder at those settings as blind:
# 0 of 3 seeds learned the plant (GNN 1 of 3 with one graph layer and the rest as it was). UnifiedLstmGruTcn was read
# as blind there by the audit's own runs (22 Dec 2026, one seed each on two histories). The defaults below are, per
# row, settings at which the control passed on 3 of 3 seeds:
#   shared (UnifiedLstmTcn, UnifiedLstmGruTcn; the GNN with its one graph layer): window 12, learning rate 0.0003,
#       L2 0.0001, dropout 0.3, batch 32, 32 units, 2 heads, keyDim 16
#   TCN: window 4, learning rate 0.001, L2 0.00001, and since 26 Dec 2026 the shared dropout of 0.3. Chosen with
#       dropout 0.1 (half of the achievable gain; a quarter at learning rate 0.003) on the network until 26 Dec 2026,
#       which averaged its window, so a dependency on the newest draw was diluted by the window's length: blind at
#       windows 12 and 20 at every setting tried, and at window 4 with learning rate 0.0003, dropout 0.3 and L2 0.0001.
#       The one since (src/TCN.READER_METHOD) gets 74% of the gain at dropout 0.1 and 80% at 0.3 (3 of 3 seeds each),
#       and at rho 0.2, which the old one missed, 16% (7 of 9 seeds) and 28% (9 of 9); hence 0.3
#   GNN: one graph layer - with two, the near-uniform co-occurrence graph of a dense game averages every number's
#       embedding into the same vector and the row cannot tell the numbers apart (blind at every setting tried). True of
#       the network until 25 Dec 2026; the one since keeps each number's own path and is not blind with two or three
#   Autoencoder: window 4, learning rate 0.001, dropout 0.1, L2 0.00001 (63% of the achievable gain, the cross plant
#       passed, a fair history clean, and it passes on the Joker+ shape; at window 12 it got 19%, was blind on the
#       Joker+ shape, and was blind on pick3 at learning rate 0.003)
#   Transformer: unchanged - its settings of before passed (window 30, learning rate 0.001, L2 0.0005, batch 16,
#       4 heads, keyDim 32), so they are now its own. Measured on the network until 25 Dec 2026; the one since
#       (src/TransformerModel.READER_METHOD) passed at them too, 3 of 3 seeds: 87% of the achievable gain against 47%
#       at rho 0.5, 66% at 0.2, which the old one missed, and no false alarm on fair draws
# Checked on the pick3 shape and - the strong plant only - on Joker+'s six digits, where all of them pass too. On the
# set games' own shapes (28 Dec 2026, with the learning check's second reading, one fresh day, 3 seeds): the TCN, the
# Transformer and the GNN pass at rho 0.5 and 0.3 on the Keno and Lotto shapes, the Transformer at 0.2 on both and at 0.1
# on Keno's. On the 66 and 64 validation windows of EuroDreams and Vikinglotto the TCN's window of 4 missed rho 0.5
# (1 of 3 on each); the Transformer (3 of 3) and the GNN (3 and 2 of 3) did not.
# A row without tuned keys trains from fresh weights once after this change (its window and sizes are in the weights
# fingerprint).
_PREFIXED_DEFAULTS = {
    "batchSize": 32, "epochs": 1000, "lstmUnits": 32, "tcnUnits": 32, "numTcnLayers": 2, "gruUnits": 32,
    "dModel": 64, "numLayers": 2, "ffnFactor": 4, "gcnUnits": 32, "numGcnLayers": 1, "embeddingDim": 16,
    "decay": 0.999, "latentDim": 16, "encoderUnits": 64, "numEncoderLayers": 2, "dropout": 0.3,
    "l2Regularization": 0.0001, "learningRate": 0.0003, "earlyStopPatience": 20, "reduceLearningRatePatience": 5,
    "reduceLearningRateFactor": 0.5, "windowSize": 12, "labelSmoothing": 0.05, "numHeads": 2, "keyDim": 16,
}
_MODEL_DEFAULTS = {
    "tcn": {"windowSize": 4, "learningRate": 0.001, "l2Regularization": 0.00001},
    "transformer": {"windowSize": 30, "learningRate": 0.001, "l2Regularization": 0.0005, "batchSize": 16, "numHeads": 4, "keyDim": 32},
    "autoencoder": {"labelSmoothing": 0.0, "windowSize": 4, "dropout": 0.1, "learningRate": 0.001, "l2Regularization": 0.00001},
}
_LSTM_DEFAULTS = {
    "epochs": 1000, "batchSize": 4, "num_lstm_layers": 1, "num_bidirectional_layers": 1, "lstm_units": 16,
    "bidirectional_lstm_units": 16, "dropout": 0.2, "l2Regularization": 0.0001, "earlyStopPatience": 20,
    "reduceLearningRatePatience": 5, "reduceLearningRateFactor": 0.9, "useFinalLSTMLayer": True,
    "outputActivation": "softmax", "optimizer_type": "adam", "learningRate": 0.005, "windowSize": 10,
    "useTopPrediction": False, "labelSmoothing": 0.1,
}


# --- The default search of 2026-12-22 (the evidence review of the past trials and the planted control) -----------
# Decided 2026-12-22. What a run searches when nothing else is asked for (-t, -d, --ranges and --choices stay
# overrides):
#   trials  TRIALS a study, a row or (row, game) with a count of its own in TRIALS_BY_ROW
#   days    3 rebuilt days under the skill aim, 5 under the variety aim (DAYS_BY_AIM; 15 days of variety scores had a
#           standard error of 0.0002 on 0.84 - the warm-started days are near-replicates), a (aim, game) with a count
#           of its own in DAYS_BY_GAME
#   scales  the learning rate (1e-4 to 3e-3) and the L2 penalty (1e-5 to 1e-2) on log scales: the code defaults sat on
#           or outside the old linear bounds (1e-5 to 1e-3 and 1e-4 to 1e-2), and keno served a learning rate of 1e-5,
#           which cannot move a row within its budget
#   steps   earlyStopPatience 10-40 by 10 (at the 51-77 epochs pick3, Joker+ and keno reach in 240 s a patience of 50
#           or more cannot fire), reduceLearningRatePatience 5-20 by 5, dropout 0.1 / 0.3 / 0.5, the window WINDOW
#           (window_for: the Transformer's and the TCN's are their own)
#   batch   16 / 32 / 64 on the games that reach few epochs in 240 s (FEW_EPOCH_GAMES), 4 / 8 / 16 elsewhere
#   fixed   reduceLearningRateFactor, every size knob but one per row, and - under the skill aim - the label
#           smoothing at the row's own default (the score is unsmoothed since 7 Nov 2026; the variety aim still
#           searches it). A fixed setting is a one-value range, so its key is still written and still scored.
#   design  the same points every run (src/HyperoptRunner.design_points), queued instead of sampled: a configuration
#           is then scored on new draws run after run, the one way a weak difference between two of them can add up
# A study from before SPACE_STAMP holds the two scales as linear ones, which Optuna refuses beside a log scale, and a
# size list with other choices: such a study is archived and started fresh (src/StudyArchive.ensure) by the tuner
# itself, whatever the run asked for.
SPACE_STAMP = "20261223T000000Z"
TRIALS = 12
TRIALS_BY_ROW = {}
DAYS_BY_AIM = {"skill": 3, "variety": 5}
DAYS_BY_GAME = {}
FEW_EPOCH_GAMES = ("pick3", "keno", "jokerplus")
# (low, high, step) of the window each row searches: 4, 12, 20 draws; the Transformer 10, 20, 30, 40; the TCN 2, 4,
# 6, 8 (2026-12-23) - until 26 Dec 2026 it averaged its window, and the planted control read it as blind at window 12
# while it passed on 3 of 3 seeds at 2, 4, 6 and 8 (59, 50, 43 and 17% of the achievable gain), so 12 and 20 would have
# spent two thirds of its design where it could not see a dependency on the newest draw. The network since is not blind
# at 12; the range has not been widened
WINDOW = (4, 20, 8)
WINDOW_TRANSFORMER = (10, 40, 10)
WINDOW_TCN = (2, 8, 2)
WINDOW_BY_PREFIX = {"transformer": WINDOW_TRANSFORMER, "tcn": WINDOW_TCN}


def window_for(prefix):
    """(low, high, step) of the window a row searches, by its bestParams prefix (None: the LSTM rows)."""
    return WINDOW_BY_PREFIX.get(prefix, WINDOW)
LEARNING_RATE = (1e-4, 3e-3)
L2 = (1e-5, 1e-2)
REDUCE_FACTOR = 0.5


def trials_for(model_type, game, asked=None):
    """Trials of one study in a run: -t when given, else the row's count in TRIALS_BY_ROW, else TRIALS."""
    if asked is not None:
        return max(1, int(asked))
    return int(TRIALS_BY_ROW.get((model_type, game), TRIALS_BY_ROW.get(model_type, TRIALS)))


def days_for(aim, game, asked=None):
    """Rebuilt days of one trial: -d when given, else DAYS_BY_GAME's (aim, game), else the aim's (DAYS_BY_AIM)."""
    if asked is not None:
        return max(1, int(asked))
    aim = "variety" if aim == "variety" else "skill"
    return int(DAYS_BY_GAME.get((aim, game), DAYS_BY_AIM[aim]))


def batch_sizes(game, lstm=False):
    """
    The batch sizes a row searches on a game. 16 / 32 / 64 on the games that reach 51-77 epochs in 240 s (pick3, Joker+,
    keno: 3,600 draws), 4 / 8 / 16 on the others (190-490 epochs). The LSTM rows searched 4 alone everywhere until
    2026-12-22 and still do on the games with many epochs. No game (a caller that names none: a backtest, which
    answers with the served value whatever the list): the small sizes.
    """
    if game in FEW_EPOCH_GAMES:
        return [16, 32, 64]
    return [4] if lstm else [4, 8, 16]


def predictor_defaults(prefix, served):
    """
    {tuner parameter name: what Predictor.py serves without it} for one model type (prefix None = the LSTM's bare
    keys). The LSTM rows read the bare yearsOfHistory; since 8 Nov 2026 every other row reads its own
    "<prefix>_yearsOfHistory" and falls back to the bare key without one (Predictor.rowYearsOfHistory), so a
    prefixed row's default is the served bare value: a revert of one study puts that row back on the shared history.
    """
    years = served.get("yearsOfHistory", 20)
    if prefix is None:
        return dict(_LSTM_DEFAULTS, yearsOfHistory=years)
    table = dict(_PREFIXED_DEFAULTS, **_MODEL_DEFAULTS.get(prefix, {}))
    out = {f"{prefix}_{name}": value for name, value in table.items()}
    out[f"{prefix}_yearsOfHistory"] = years
    return out


def study_name(game, model_type, aim="skill"):
    return f"{game}-{model_type}-{'variety' if aim == 'variety' else STUDY_SUFFIX}"


def clamp_tolerance(value):
    """The loss tolerance within its range; LOSS_TOLERANCE for None or anything that is not a number."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return LOSS_TOLERANCE
    if not math.isfinite(value):
        return LOSS_TOLERANCE
    return min(LOSS_TOLERANCE_RANGE[1], max(LOSS_TOLERANCE_RANGE[0], value))


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def day_value(excess, same_ticket, aim="skill", tolerance=None):
    """
    One rebuilt day's score, None when the day cannot be scored. skill: minus the excess loss. variety: the share of
    the day's validation windows NOT on the most common ticket, minus (excess - tolerance) / tolerance when the
    excess loss is above the tolerance - so a candidate at twice the tolerance has lost the whole variety range.
    """
    if aim != "variety":
        return -float(excess) if _finite(excess) else None
    if not (_finite(excess) and _finite(same_ticket)):
        return None
    tolerance = clamp_tolerance(tolerance)
    return (1.0 - float(same_ticket)) - max(0.0, float(excess) - tolerance) / tolerance


def few_windows(check):
    """True when the check was made on fewer than MIN_WINDOWS validation windows (21 Dec 2026); a check without a
    window count (stored before the count existed) is not judged by it."""
    windows = check.get("windows") if isinstance(check, dict) else None
    return isinstance(windows, int) and not isinstance(windows, bool) and windows < MIN_WINDOWS


def day_excess(check):
    """One rebuilt day's value from the row's learning check (src/LearningCheck.py): its excessLoss, None when the
    check was skipped or is not finite. A check on the training draws (basis 'training', 20 Dec 2026: a row with
    validation share 0) is in-sample and never a value: it carries no excessLoss, and it is refused here as well.
    A check on fewer than MIN_WINDOWS validation windows (verdict 'unchecked', too few validation windows) is no
    evidence either (21 Dec 2026): None, and day_score drops that day's sameTicket from the input-blind rule too."""
    if not isinstance(check, dict) or check.get("basis") == "training" or few_windows(check):
        return None
    value = check.get("excessLoss")
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def day_windows(check, share=0):
    """One rebuilt day's validation window count from its learning check (21 Dec 2026), for few_windows_reason: None
    for no check, a check on the training draws, or one without validation windows (the bare UNCHECKED, 0). share: the
    validation share the day was asked to hold back. Above 0, a day without validation windows counts 0 of them
    (2026-12-28): its history was too short to hold any back (src/ValidationSplit.split_index: under MIN_WINDOWS none
    is), which is the reason it has no score - at a share of 0 nothing was asked for."""
    if not isinstance(check, dict):
        return None
    windows = check.get("windows")
    if check.get("basis") != "training" and isinstance(windows, int) and not isinstance(windows, bool) and windows > 0:
        return windows
    return 0 if _finite(share) and share > 0 and (check.get("basis") == "training" or windows == 0) else None


def day_reading(check, key="inputReading"):
    """The z of one rebuilt day's second reading (src/LearningCheck.py inputReading, 2026-12-28; set games only), None
    without one; key "specialReading" (2026-12-29): that of the special head, on the games that have one. On the trial's
    record only: neither the score nor a trial's pass rule reads it."""
    reading = check.get(key) if isinstance(check, dict) else None
    z = reading.get("z") if isinstance(reading, dict) else None
    return float(z) if _finite(z) else None


def with_readings(tuning, readings, special=None):
    """The tuning record with the rebuilt days' second readings beside it: reading_z_mean, and reading_days, the days
    whose z passed the check's bar (READS_Z, repeated here so this module stays import-free). Left as it is without
    one (a positional game, a child of before 2026-12-28). special (2026-12-29): the special head's, under
    special_reading_z_mean and special_reading_days."""
    for name, zs in (("reading", readings), ("special_reading", special)):
        known = [float(z) for z in (zs or []) if _finite(z)]
        if known:
            tuning.update({f"{name}_z_mean": round(statistics.fmean(known), 2), f"{name}_days": sum(1 for z in known if z > READS_Z)})
    return tuning


def few_windows_reason(windows):
    """
    Why a trial or a backtest has no scored day, when that is the case (21 Dec 2026): every day's learning check was
    made on fewer than MIN_WINDOWS validation windows (day_windows per day; a day without a count is passed over, and
    at least one day must have one). None otherwise. On a cryptomonth-sized history (20% of ~57 draws is under
    MIN_WINDOWS: since 2026-12-28 nothing is held back there, 0 windows) no DL tuner trial and no DL backtest day has a
    value; this says so on the record instead of a bare score of minus infinity.
    """
    counts = [w for w in (windows or []) if isinstance(w, int) and not isinstance(w, bool) and w >= 0]
    if not counts or max(counts) >= MIN_WINDOWS:
        return None
    low, high = min(counts), max(counts)
    shown = f"{low}" if low == high else f"{low}-{high}"
    return f"{FEW_WINDOWS_REASON}: {shown} windows, need {MIN_WINDOWS}"


def study_few_windows_reason(trials, known=()):
    """
    The deep-learning tuner's study-level reason (21 Dec 2026): when every trial this run completed (state COMPLETE,
    number not in `known`) carries a tuning record with no finite score and a few_windows_reason, that reason - so
    the gate's 'no finitely scored trial' (or 'every trial is input-blind', from the draws rule on tickets no check
    could read) says why. None otherwise.
    """
    known = set(known or ())
    mine = [t for t in (trials or []) if getattr(t, "number", None) not in known
            and getattr(getattr(t, "state", None), "name", None) == "COMPLETE"]
    reasons = []
    for t in mine:
        tuning = (getattr(t, "user_attrs", None) or {}).get("tuning")
        score = tuning.get("score") if isinstance(tuning, dict) else None
        reason = tuning.get("reason") if isinstance(tuning, dict) else None
        if _finite(score) or not (isinstance(reason, str) and reason.startswith(FEW_WINDOWS_REASON)):
            return None
        reasons.append(reason)
    if not reasons:
        return None
    return reasons[0] if len(set(reasons)) == 1 else f"{FEW_WINDOWS_REASON} in every trial"


def _evidence_only(excess_losses, same_tickets):
    """same_tickets with the days the score refused (no finite excess loss: no check, a check on the training draws,
    or one on fewer than MIN_WINDOWS validation windows - day_excess) set to None, so that the input-blind rule reads
    the same days as the score (21 Dec 2026). Days past the end of excess_losses are kept as given."""
    if same_tickets is None:
        return None
    excess = list(excess_losses or [])
    return [None if i < len(excess) and not _finite(excess[i]) else v for i, v in enumerate(same_tickets)]


def day_verdict(check):
    """One rebuilt day's learning-check verdict for the record (None without a check); a verdict made on the
    training draws says so (20 Dec 2026), so that it never reads as one made on held-out draws."""
    if not isinstance(check, dict):
        return None
    verdict = check.get("verdict")
    return f"{verdict} (training draws)" if check.get("basis") == "training" and verdict else verdict


def day_score(excess_losses, hits=None, val_losses=None, verdicts=None, same_tickets=None, tickets=None,
              line=None, aim="skill", tolerance=None, windows=None, dates=None):
    """
    The trial's score and its diagnostics (the gate's "tuning" record): minus the mean finite excess loss over the
    rebuilt days (None or non-finite for a day without a learning check); score_se the standard error of that over
    the days (None with fewer than two). No finite day: score -inf, which the gate never writes. hits (the total of
    the days' tickets, each on the draw it was made for: src/BacktestBook.unit_total), the days' val_loss and the
    learning-check verdicts are on the record only.

    Variety (11 Nov 2026: a usable parameter set must predict new sequences, not one ticket whatever the
    input): same_tickets is each day's learning-check sameTicket - the share of its validation windows that got the
    most common argmax ticket - and tickets each day's predicted ticket. variety() turns them into same_ticket_mean,
    blind_days, input_blind (the gate's rule, TuningGate.challenge(variety=True)) and distinct_tickets; `line` is the
    variety line (12 Nov 2026: a setting, --variety-line; INPUT_BLIND_SHARE without one).

    aim "variety" (14 Nov 2026; day_value): the score is the mean over the days with both an excess loss and a
    sameTicket of the day's variety minus its loss penalty, score_se its standard error over those days; the record
    adds variety_mean, loss_penalty_mean, loss_tolerance and within_tolerance (the mean excess loss is at or under the
    tolerance). excess_mean stays the plain mean excess loss; the input-blind rule is unchanged.

    A day without a finite excess loss gives no sameTicket to the input-blind rule either (21 Dec 2026,
    _evidence_only): a check on fewer than MIN_WINDOWS validation windows is no evidence of being input-blind. The
    draws check (the tickets) still counts every day's ticket.

    windows (21 Dec 2026): each day's validation window count (day_windows). When no day is scored and every counted
    day had fewer than MIN_WINDOWS, the record carries "reason" (few_windows_reason) instead of a bare -inf.

    dates (2026-12-22): the rebuilt draws' dates, one per day. With them the record carries the per-day series of the
    scored quantity (src/TuningScore.day_series: day_keys, day_values, day_dates), which the gate pairs a challenger
    with its references on, day by day (src/TuningGate.comparison_se); without them, or when a date is missing or
    repeated, no series and the gate falls back to the scores' own standard errors.
    """
    same_tickets = _evidence_only(excess_losses, same_tickets)
    if aim == "variety":
        out = _variety_score(excess_losses, hits, val_losses, verdicts, same_tickets, tickets, line, tolerance)
    else:
        out = _skill_score(excess_losses, hits, val_losses, verdicts, same_tickets, tickets, line)
    reason = few_windows_reason(windows) if not out["days"] else None
    if reason:
        out["reason"] = reason
    out.update(_day_series(excess_losses, same_tickets, dates, aim, tolerance))
    return out


def _day_series(excess_losses, same_tickets, dates, aim, tolerance):
    """The scored days' values keyed by their draw dates (see day_score); {} when they cannot be keyed."""
    if not dates:
        return {}
    same = list(same_tickets or [])
    keys, values = [], []
    for i, excess in enumerate(excess_losses or []):
        value = day_value(excess, same[i] if i < len(same) else None, aim, tolerance)
        if value is None:
            continue
        key = _ts.iso_day(dates[i]) if i < len(dates) else None
        if key is None or key in keys:
            return {}
        keys.append(key)
        values.append(value)
    return _ts.day_series(keys, values, keys)


def _skill_score(excess_losses, hits, val_losses, verdicts, same_tickets, tickets, line):
    finite = [-float(v) for v in excess_losses if isinstance(v, (int, float)) and math.isfinite(v)]
    losses = [float(v) for v in (val_losses or []) if isinstance(v, (int, float)) and math.isfinite(v)]
    out = {"kind": SCORE_KIND, "score": float("-inf"), "score_se": None, "days": len(finite), "excess_mean": None,
           "hits": None if hits is None else float(hits),
           "val_loss_mean": statistics.fmean(losses) if losses else None,
           "learns_days": sum(1 for v in (verdicts or []) if v == "learns")}
    if finite:
        mean = statistics.fmean(finite)
        out.update(score=mean, excess_mean=-mean,
                   score_se=statistics.stdev(finite) / math.sqrt(len(finite)) if len(finite) > 1 else None)
    if same_tickets is not None or tickets is not None:
        out.update(variety(same_tickets or [], tickets or [], line))
    return out


def _variety_score(excess_losses, hits, val_losses, verdicts, same_tickets, tickets, line, tolerance):
    tolerance = clamp_tolerance(tolerance)
    same = list(same_tickets or [])
    pairs = [(float(e), float(same[i])) for i, e in enumerate(excess_losses)
             if i < len(same) and _finite(e) and _finite(same[i])]
    excess = [float(v) for v in excess_losses if _finite(v)]
    losses = [float(v) for v in (val_losses or []) if _finite(v)]
    values = [day_value(e, s, "variety", tolerance) for e, s in pairs]
    out = {"kind": VARIETY_KIND, "score": float("-inf"), "score_se": None, "days": len(values),
           "excess_mean": statistics.fmean(excess) if excess else None,
           "hits": None if hits is None else float(hits),
           "val_loss_mean": statistics.fmean(losses) if losses else None,
           "learns_days": sum(1 for v in (verdicts or []) if v == "learns"),
           "loss_tolerance": tolerance, "variety_mean": None, "loss_penalty_mean": None, "within_tolerance": None}
    if values:
        out.update(score=statistics.fmean(values),
                   score_se=statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None,
                   variety_mean=statistics.fmean(1.0 - s for _, s in pairs),
                   loss_penalty_mean=statistics.fmean(max(0.0, e - tolerance) / tolerance for e, _ in pairs),
                   within_tolerance=bool(statistics.fmean(e for e, _ in pairs) <= tolerance + 1e-12))
    out.update(variety(same, tickets or [], line))
    return out


# A day is input-blind when its learning check gave the same argmax ticket on this share of the validation windows
# or more (src/LearningCheck.INPUT_BLIND_SHARE, repeated here so this module stays import-free); a candidate is
# input-blind when at least half of its checked days are (11 Nov 2026: the 95% line; 12 Nov 2026: the line is
# the setting - config/tuning.json for the weekly chain, the page's field for a run - and this the default).
INPUT_BLIND_SHARE = 0.95
# the fewest validation windows a day's check is evidence on (21 Dec 2026; src/ValidationSplit.MIN_WINDOWS, repeated
# for the same reason): under it the learning check reads 'unchecked' and the 95% line cannot be resolved
MIN_WINDOWS = 20
# the second reading's bar (2026-12-28; src/LearningCheck.READS_Z, repeated for the same reason)
READS_Z = 3.0
# the record's reason when no day could be scored for that (21 Dec 2026, few_windows_reason)
FEW_WINDOWS_REASON = "too few validation windows on every day"


def variety(same_tickets, tickets, line=None):
    """
    How much a candidate's output depends on its input, over the rebuilt days:
      same_ticket_mean  mean share of validation windows given the most common ticket (1.0: always the same ticket)
      blind_days        days at the line (INPUT_BLIND_SHARE without one) or more, of variety_days days with a check
      input_blind       blind on at least half of the checked days (None: no day was checked)
      distinct_tickets  how many different tickets the rebuilt days predicted, of `tickets` predicted
    """
    line = INPUT_BLIND_SHARE if line is None else float(line)
    shares = [float(v) for v in same_tickets if isinstance(v, (int, float)) and math.isfinite(v)]
    blind = sum(1 for v in shares if v >= line - 1e-12)
    shown = [json.dumps(t, sort_keys=True, default=str) for t in tickets if t not in (None, [], "")]
    windows_blind = (2 * blind >= len(shares)) if shares else None
    # the draws check (13 Nov 2026): the 13 Nov pick3 LSTM run's winner gave the same ticket on 94% of its
    # windows on every draw - just under the line, so it passed - and the same ticket on all 10 draws. A candidate is
    # also input-blind when it gives the same ticket on the line's share of its rebuilt draws or more (the other
    # tuners' measure, src/TuningResult.variety_of_tickets; two draws at least, else nothing to judge).
    draws_same = (Counter(shown).most_common(1)[0][1] / len(shown)) if shown else None
    draws_blind = bool(draws_same >= line - 1e-12) if len(shown) >= 2 else None
    known = [b for b in (windows_blind, draws_blind) if b is not None]
    return {"variety_measure": "windows", "variety_line": line,
            "same_ticket_mean": round(statistics.fmean(shares), 3) if shares else None,
            "blind_days": blind, "variety_days": len(shares),
            "draws_same_ticket": round(draws_same, 3) if draws_same is not None else None,
            "blind_by": [m for m, b in (("windows", windows_blind), ("draws", draws_blind)) if b],
            "input_blind": any(known) if known else None,
            "distinct_tickets": len(set(shown)), "tickets": len(shown)}


def is_input_blind(tuning):
    """The gate's test (TuningGate.challenge(variety=True)): True only when the record says so."""
    return bool(isinstance(tuning, dict) and tuning.get("input_blind") is True)


def progress_day(entry):
    """(excess loss, sameTicket) of one progress entry: a number (excess only, the form until 14 Nov 2026) or a pair."""
    if isinstance(entry, (list, tuple)):
        excess = entry[0] if len(entry) > 0 else None
        same = entry[1] if len(entry) > 1 else None
    else:
        excess, same = entry, None
    return (float(excess) if _finite(excess) else None, float(same) if _finite(same) else None)


def running_value(entries, aim="skill", tolerance=None):
    """
    What the parent reports to Optuna after a day: the mean of the days' scores so far (day_value: minus the excess
    loss, or for the variety aim the variety minus the loss penalty); -1e9 when no day can be scored. `entries` are
    the progress file's: excess losses, or (excess loss, sameTicket) pairs.
    """
    values = [day_value(e, s, aim, tolerance) for e, s in (progress_day(v) for v in entries)]
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else -1e9


def write_progress(path, val_losses, same_tickets=None):
    """
    The child's per-day values, replaced atomically so the parent never reads half a file: the excess losses, or -
    with same_tickets, the learning check's sameTicket per day - [excess, sameTicket] pairs (the variety aim's
    running score needs both).
    """
    if not path:
        return
    tmp = path + ".tmp"
    clean = [v if _finite(v) else None for v in val_losses]
    if same_tickets is not None:
        same = list(same_tickets)
        clean = [[v, same[i] if i < len(same) and _finite(same[i]) else None] for i, v in enumerate(clean)]
    with open(tmp, "w") as f:
        json.dump(clean, f)
    os.replace(tmp, path)


def read_progress(path):
    """The losses the child has written so far; [] when there is no file yet or it does not read."""
    try:
        with open(path) as f:
            values = json.load(f)
        return values if isinstance(values, list) else []
    except (OSError, ValueError):
        return []


# --- A: the run marker ---

def run_settings(games, models, trials, days, train_seconds, gate, aim="skill", tolerance=None, ranges=None,
                 study_tag=None):
    """What makes two runs the same run: a resume only continues a run with these settings (its own search ranges
    and study tag among them, when it has any - 1 Dec 2026)."""
    # trials / days None (2026-12-22): the run names none and each study takes the code's own (trials_for, days_for)
    out = {"games": list(games), "models": list(models), "trials": None if trials is None else int(trials),
           "days": None if days is None else int(days),
           "trainSeconds": int(train_seconds or 0), "gate": bool(gate), "score": AIMS.get(aim, SCORE_KIND)}
    if aim == "variety":
        out["lossTolerance"] = clamp_tolerance(tolerance)
    if ranges:
        # a list knob held to some values (6 Dec 2026, SearchRanges.Choices) is kept as those values' names
        numbers = {key: [float(v[0]), float(v[1])] for key, v in sorted(ranges.items()) if not hasattr(v, "has")}
        lists = {key: [str(x) for x in v] for key, v in sorted(ranges.items()) if hasattr(v, "has")}
        if numbers:
            out["ranges"] = numbers
        if lists:
            out["choices"] = lists
    if study_tag:
        out["studyTag"] = str(study_tag)
    return out


def open_run(folder, settings, fresh=False, log=print, now=None):
    """
    (marker, resumed). An unfinished marker with the same settings is resumed; anything else - no marker, a
    finished one, other settings, --fresh - starts a new run (and says why when one was there).
    """
    path = os.path.join(folder, RUN_FILE)
    old = None
    try:
        with open(path) as f:
            old = json.load(f)
    except (OSError, ValueError):
        old = None
    if old and not old.get("finished") and not fresh and old.get("settings") == settings:
        log(f"Resuming the run started {old.get('started')}: {len(old.get('done', []))} of "
            f"{len(settings['games']) * len(settings['models'])} studies done")
        return old, True
    if old and not old.get("finished"):
        log("An unfinished run is on disk " + ("- --fresh: starting over" if fresh else
            f"with other settings ({old.get('settings')}) - starting a new run"))
    marker = {"started": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
              "settings": settings, "known": {}, "done": [], "finished": False}
    save_run(folder, marker)
    return marker, False


def save_run(folder, marker):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, RUN_FILE)
    with open(path + ".tmp", "w") as f:
        json.dump(marker, f, indent=2)
    os.replace(path + ".tmp", path)


def known_trials(folder, marker, key, numbers):
    """The study's trials before this run: recorded the first time the run opens the study, read back on a resume."""
    if key not in marker["known"]:
        marker["known"][key] = sorted(int(n) for n in numbers)
        save_run(folder, marker)
    return set(marker["known"][key])


def remaining_trials(trials, known, target):
    """
    How many trials the study still needs this run: `target` minus the trials this run finished (complete or
    pruned - a failed trial measured nothing and is retried). `trials` are (number, state name) pairs.
    """
    finished = sum(1 for number, state in trials if number not in known and state in ("COMPLETE", "PRUNED"))
    return max(0, int(target) - finished)


def mark_done(folder, marker, key):
    if key not in marker["done"]:
        marker["done"].append(key)
    save_run(folder, marker)


def finish_run(folder, marker):
    marker["finished"] = True
    marker["finishedAt"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    save_run(folder, marker)


# --- the result file (--result-file; a run started from the admin pages, 11 Nov 2026) ---
# The decision: a hyperopt started from the Hyperopts page runs on the GPU worker and writes nothing that is
# served - its copy of bestParams_<game>.json is thrown away - and the page shows this file instead: per study the
# trials done, the best of this run, and the gate's verdict with the parameters it would write (Apply on the page
# writes them on the main server). Replaced atomically, so a copy taken mid-write is never half a file.

# The shared implementation (src/TuningResult.py, 12 Nov 2026: every tuner writes the same file for the page).
write_result = _tr.write_result
_plain = _tr.plain
trial_progress = _tr.trial_progress


def _self_check():
    import tempfile
    lstm = predictor_defaults(None, {"yearsOfHistory": 10})
    assert lstm["batchSize"] == 4 and lstm["learningRate"] == 0.005 and lstm["yearsOfHistory"] == 10
    # the code defaults of 2026-12-23: per row, settings the planted control passed with on the pick3 shape
    tr = predictor_defaults("transformer", {})
    assert tr["transformer_windowSize"] == 30 and tr["transformer_batchSize"] == 16 and tr["transformer_yearsOfHistory"] == 20
    assert (tr["transformer_learningRate"], tr["transformer_l2Regularization"], tr["transformer_numHeads"], tr["transformer_keyDim"]) == (0.001, 0.0005, 4, 32), \
        "the Transformer's settings passed and are unchanged"
    ae = predictor_defaults("autoencoder", {"yearsOfHistory": 10})
    assert ae["autoencoder_labelSmoothing"] == 0.0 and ae["autoencoder_dropout"] == 0.1 and ae["autoencoder_yearsOfHistory"] == 10
    assert (ae["autoencoder_learningRate"], ae["autoencoder_l2Regularization"], ae["autoencoder_windowSize"], ae["autoencoder_batchSize"]) == (0.001, 0.00001, 4, 32)
    for prefix in ("unifiedLstmTcn", "unifiedLstmGruTcn"):
        row = predictor_defaults(prefix, {})
        assert (row[f"{prefix}_windowSize"], row[f"{prefix}_learningRate"], row[f"{prefix}_l2Regularization"], row[f"{prefix}_dropout"],
                row[f"{prefix}_batchSize"], row[f"{prefix}_lstmUnits"], row[f"{prefix}_tcnUnits"], row[f"{prefix}_numHeads"],
                row[f"{prefix}_keyDim"]) == (12, 0.0003, 0.0001, 0.3, 32, 32, 32, 2, 16), row
    tcn = predictor_defaults("tcn", {})
    assert (tcn["tcn_windowSize"], tcn["tcn_learningRate"], tcn["tcn_dropout"], tcn["tcn_l2Regularization"], tcn["tcn_tcnUnits"]) == (4, 0.001, 0.3, 0.00001, 32)
    gnn = predictor_defaults("gnn", {})
    assert gnn["gnn_numGcnLayers"] == 1 and (gnn["gnn_windowSize"], gnn["gnn_learningRate"], gnn["gnn_batchSize"]) == (12, 0.0003, 32)
    # ... and every default lies inside what the tuner searches (the old ones sat on or outside the bounds)
    for prefix in ("tcn", "unifiedLstmTcn", "unifiedLstmGruTcn", "transformer", "gnn", "autoencoder"):
        row = predictor_defaults(prefix, {})
        assert LEARNING_RATE[0] <= row[f"{prefix}_learningRate"] <= LEARNING_RATE[1], prefix
        assert L2[0] <= row[f"{prefix}_l2Regularization"] <= L2[1], prefix
        low, high, step = window_for(prefix)
        assert row[f"{prefix}_windowSize"] in range(low, high + 1, step), (prefix, row[f"{prefix}_windowSize"])
        assert row[f"{prefix}_batchSize"] in batch_sizes("pick3") and row[f"{prefix}_reduceLearningRateFactor"] == REDUCE_FACTOR
        assert row[f"{prefix}_dropout"] in (0.1, 0.3, 0.5) and row[f"{prefix}_earlyStopPatience"] in (10, 20, 30, 40)

    # the default search of 2026-12-22: trials and days per study (-t and -d stay overrides), batch sizes by game
    assert TRIALS == 12 and trials_for("gnn_model", "pick3") == 12 and trials_for("gnn_model", "pick3", 4) == 4 and trials_for("gnn_model", "pick3", 0) == 1
    TRIALS_BY_ROW[("gnn_model", "keno")] = 6
    TRIALS_BY_ROW["tcn_model"] = 8
    try:
        assert trials_for("gnn_model", "keno") == 6 and trials_for("gnn_model", "lotto") == 12 and trials_for("tcn_model", "lotto") == 8
        assert trials_for("gnn_model", "keno", 3) == 3, "-t wins over the table"
    finally:
        TRIALS_BY_ROW.clear()
    assert days_for("skill", "pick3") == 3 and days_for("variety", "pick3") == 5 and days_for(None, "pick3") == 3
    assert days_for("variety", "pick3", 2) == 2 and days_for("skill", None) == 3
    DAYS_BY_GAME[("variety", "keno")] = 4
    try:
        assert days_for("variety", "keno") == 4 and days_for("skill", "keno") == 3 and days_for("variety", "keno", 9) == 9
    finally:
        DAYS_BY_GAME.clear()
    assert batch_sizes("pick3") == batch_sizes("keno", lstm=True) == batch_sizes("jokerplus") == [16, 32, 64]
    assert batch_sizes("lotto") == [4, 8, 16] and batch_sizes("lotto", lstm=True) == [4] and batch_sizes(None) == [4, 8, 16]
    assert window_for("tcn") == (2, 8, 2) and window_for("transformer") == (10, 40, 10) and window_for("gnn") == window_for(None) == (4, 20, 8)
    assert PRUNE_STARTUP_TRIALS == 5 and SPACE_STAMP == "20261223T000000Z"
    assert run_settings(["pick3"], ["gnn_model"], None, None, 240, True)["trials"] is None, "a run that names no -t / -d"
    # the per-day series the gate pairs a challenger with its references on: the scored days keyed by their draw dates
    series = day_score([0.01, None, -0.02], dates=["2026-12-19", "2026-12-20", "2026-12-21 00:00:00"])
    assert series["day_keys"] == ["2026-12-19", "2026-12-21"] and series["day_values"] == [-0.01, 0.02], series
    assert "day_keys" not in day_score([0.01, -0.02]), "no dates: no series"
    assert "day_keys" not in day_score([0.01, -0.02], dates=["2026-12-19", "2026-12-19"]), "a repeated date cannot key a day"
    assert "day_keys" not in day_score([0.01, -0.02], dates=["2026-12-19"]), "a missing date"
    varied = day_score([0.01, 0.03], same_tickets=[0.4, 0.5], dates=["2026-12-19", "2026-12-20"], aim="variety", tolerance=0.025)
    assert varied["day_values"] == [round(day_value(0.01, 0.4, "variety", 0.025), 6), round(day_value(0.03, 0.5, "variety", 0.025), 6)], varied

    # the check on the training draws (20 Dec 2026) is never a day's value, and its verdict says on which draws
    trained = {"verdict": "counts-only", "basis": "training", "windows": 0, "excessLoss": -0.5, "sameTicket": 0.1,
               "training": {"loss": 0.1, "sameTicket": 1.0}}
    assert day_excess(trained) is None and day_excess({"excessLoss": 0.01}) == 0.01 and day_excess(None) is None
    assert day_verdict(trained) == "counts-only (training draws)" and day_verdict({"verdict": "learns"}) == "learns"
    assert day_verdict({"verdict": "unchecked"}) == "unchecked" and day_verdict(None) is None
    assert day_score([day_excess(trained)] * 3, verdicts=[day_verdict(trained)] * 3)["score"] == float("-inf")
    # too few validation windows (21 Dec 2026): a check on under MIN_WINDOWS windows is no evidence - no value, and its
    # sameTicket leaves the input-blind rule. Real checks of a collapsed row (one ticket on every window) at 19, 20, 21
    try:
        from src import LearningCheck as _lc, ValidationSplit as _vs
    except ImportError:  # run from src/
        import LearningCheck as _lc, ValidationSplit as _vs
    import numpy as np
    assert MIN_WINDOWS == _vs.MIN_WINDOWS == _lc.MIN_WINDOWS
    rng = np.random.default_rng(3)
    train_t, val_t = rng.integers(0, 10, size=(500, 3)), rng.integers(0, 10, size=(40, 3))
    prior = _lc.smoothed_frequencies(train_t, 10, 0.05)
    checks = {w: _lc.check_predictions([(np.broadcast_to(prior, (w, 3, 10)), train_t, val_t[:w], 0.05)])
              for w in (2, 12, 19, 20, 21)}
    for w, c in checks.items():
        read = w >= MIN_WINDOWS
        assert c["windows"] == w and c["sameTicket"] == 1.0 and _finite(c["excessLoss"]), c
        assert few_windows(c) is (not read) and (day_excess(c) is None) is (not read), (w, c)
        assert day_verdict(c) == ("counts-only" if read else "unchecked"), (w, c)
    assert day_excess(checks[20]) == checks[20]["excessLoss"] and not few_windows({"excessLoss": 0.01})
    assert not few_windows({"windows": True}) and not few_windows(None)
    # the input-blind rule reads the same days as the score: two days on 12 and 19 windows (one ticket each) and three
    # on 20+ windows (sameTicket 0.3, 0.3 and the collapsed 1.0). Before, 3 blind of 5 -> input-blind; now 1 of 3
    days = [checks[12], checks[19], dict(checks[20], sameTicket=0.3), dict(checks[21], sameTicket=0.3), checks[21]]
    for aim in ("skill", "variety"):
        mixed = day_score([day_excess(c) for c in days], same_tickets=[c["sameTicket"] for c in days],
                          tickets=[[1, 2, 3], [4, 5, 6], [7, 8, 9], [1, 5, 9], [3, 5, 7]], aim=aim)
        assert mixed["days"] == 3 and mixed["variety_days"] == 3 and mixed["blind_days"] == 1, (aim, mixed)
        assert mixed["input_blind"] is False and mixed["same_ticket_mean"] == round((0.3 + 0.3 + 1.0) / 3, 3), (aim, mixed)
    # cryptomonth's size in the tuner (20% of ~57 draws: 12 windows a day): no day is evidence - score -inf (the gate
    # never writes it), nothing for the windows rule, the draws rule still reads the tickets
    short = [checks[12]] * 3
    for aim in ("skill", "variety"):
        none = day_score([day_excess(c) for c in short], same_tickets=[c["sameTicket"] for c in short],
                         tickets=[[1, 2, 3]] * 3, aim=aim)
        assert none["score"] == float("-inf") and none["days"] == 0 and none["variety_days"] == 0, (aim, none)
        assert none["blind_by"] == ["draws"] and none["input_blind"] is True, (aim, none)
    varied = day_score([day_excess(c) for c in short], same_tickets=[1.0] * 3, tickets=[[1], [2], [3]])
    assert varied["input_blind"] is False and varied["blind_by"] == [] and varied["variety_days"] == 0, varied
    assert day_score([day_excess(c) for c in short], same_tickets=[1.0] * 3)["input_blind"] is None
    # ... and says why (21 Dec 2026): the reason on the record, not a silent -inf - in both aims, with the counts
    for aim in ("skill", "variety"):
        said = day_score([day_excess(c) for c in short], same_tickets=[c["sameTicket"] for c in short],
                         windows=[day_windows(c) for c in short], aim=aim)
        assert said["score"] == float("-inf") and said["reason"] == f"{FEW_WINDOWS_REASON}: 12 windows, need 20", said
        mixed_short = [checks[2], checks[19], None]
        said = day_score([day_excess(c) for c in mixed_short], windows=[day_windows(c) for c in mixed_short], aim=aim)
        assert said["reason"] == f"{FEW_WINDOWS_REASON}: 2-19 windows, need 20", said
        # one day read on 20 windows: scored, no reason; no counts at all (an older child): no reason
        scored = [checks[12], checks[20]]
        said = day_score([day_excess(c) for c in scored], same_tickets=[c["sameTicket"] for c in scored],
                         windows=[day_windows(c) for c in scored], aim=aim)
        assert said["days"] == 1 and "reason" not in said, said
        assert "reason" not in day_score([day_excess(c) for c in short], aim=aim)
        # a day of 20+ windows that still could not be scored (a non-finite loss) is not 'too few windows'
        assert "reason" not in day_score([None, None], windows=[12, 25], aim=aim)
    assert day_windows(trained) is None and day_windows(dict(_vs.UNCHECKED)) is None and day_windows(None) is None
    assert day_windows({"windows": True}) is None and day_windows(checks[19]) == 19
    assert few_windows_reason([]) is None and few_windows_reason([None]) is None
    # a history too short to hold anything back (2026-12-28): a day that was asked to hold a share back counts 0 windows
    # and says why it has no score; at a share of 0 there is nothing to say
    assert day_windows(trained, 0.2) == day_windows(dict(_vs.UNCHECKED), 0.2) == 0 and day_windows(trained, 0) is None
    assert day_windows(checks[21], 0.2) == 21 and day_windows(None, 0.2) is None and day_windows({"excessLoss": 0.1}, 0.2) is None
    unheld = day_score([day_excess(trained)] * 3, windows=[day_windows(trained, 0.2)] * 3)
    assert unheld["reason"] == f"{FEW_WINDOWS_REASON}: 0 windows, need 20", unheld
    assert "reason" not in day_score([day_excess(trained)] * 3, windows=[day_windows(trained, 0)] * 3)
    # the second reading (2026-12-28) is on the record and moves nothing else
    assert READS_Z == _lc.READS_Z and day_reading({"inputReading": {"z": 4.2, "reads": True}}) == 4.2
    assert day_reading(checks[21]) is None and day_reading(None) is None and day_reading({"inputReading": {"z": float("nan")}}) is None
    plain = day_score([0.01, 0.02], same_tickets=[0.4, 0.5], aim="variety")
    read = with_readings(dict(plain), [4.2, None, 1.0])
    assert read["reading_z_mean"] == 2.6 and read["reading_days"] == 1 and {k: v for k, v in read.items() if k in plain} == plain
    assert with_readings(dict(plain), [None, None]) == with_readings(dict(plain), None) == plain
    # ... the special head's the same, under its own names (2026-12-29)
    both = {"inputReading": {"z": 1.0}, "specialReading": {"z": 5.0}}
    assert (day_reading(both), day_reading(both, "specialReading"), day_reading({"specialReading": None}, "specialReading")) == (1.0, 5.0, None)
    assert with_readings(dict(plain), [4.2, None, 1.0], [None, None, None]) == read
    assert with_readings(dict(plain), None, [5.0, 1.0]) == dict(plain, special_reading_z_mean=3.0, special_reading_days=1)

    # the study's reason: every completed trial of this run carries it with no finite score
    class _State:
        def __init__(self, name):
            self.name = name

    class _Trial:
        def __init__(self, number, tuning, state="COMPLETE"):
            self.number, self.state, self.user_attrs = number, _State(state), {"tuning": tuning}
    few = {"score": None, "reason": f"{FEW_WINDOWS_REASON}: 12 windows, need 20"}
    assert study_few_windows_reason([_Trial(0, {"score": -0.1}), _Trial(1, few), _Trial(2, few),
                                     _Trial(3, None, "PRUNED")], known={0}) == few["reason"]
    assert study_few_windows_reason([_Trial(1, few), _Trial(2, {"score": -0.01})]) is None
    assert study_few_windows_reason([_Trial(1, few), _Trial(2, {"score": None})]) is None
    assert study_few_windows_reason([_Trial(1, few), _Trial(2, dict(few, reason=f"{FEW_WINDOWS_REASON}: 11 windows, need 20"))]) \
        == f"{FEW_WINDOWS_REASON} in every trial"
    assert study_few_windows_reason([]) is None and study_few_windows_reason([_Trial(1, few)], known={1}) is None
    assert running_value([[day_excess(checks[12]), 1.0], [0.02, 0.5]], "variety") == 0.5
    assert _evidence_only([0.1], [0.2, 0.3]) == [0.2, 0.3] and _evidence_only([None], None) is None
    s = day_score([0.02, -0.01, None, float("nan")], hits=4, val_losses=[3.2, 3.3, None],
                  verdicts=["counts-only", "learns", None])
    assert s["kind"] == SCORE_KIND and s["days"] == 2 and abs(s["excess_mean"] - 0.005) < 1e-12
    assert abs(s["score"] + 0.005) < 1e-12 and abs(s["score_se"] - 0.015) < 1e-12
    assert s["hits"] == 4.0 and abs(s["val_loss_mean"] - 3.25) < 1e-12 and s["learns_days"] == 1
    # the hits never move the score
    assert day_score([0.02, -0.01], hits=100)["score"] == day_score([0.02, -0.01], hits=0)["score"]
    assert day_score([0.01])["score_se"] is None and day_score([None])["score"] == float("-inf")
    # variety (11 Nov 2026): the 11 Nov pick3 LSTM defaults (blind on 9 of 10 days) and its trial 1 (8 of 10) are
    # input-blind, trial 0 (3 of 10) is not; the record keys only appear when the variety is given
    assert "input_blind" not in day_score([0.01])
    d = day_score([0.0] * 10, same_tickets=[0.86] + [1.0] * 9, tickets=[[8, 0, 4]] * 10)
    assert d["input_blind"] is True and d["blind_days"] == 9 and d["distinct_tickets"] == 1 and d["tickets"] == 10
    assert variety([0.98] * 8 + [0.21] * 2, [])["input_blind"] is True
    t0 = variety([0.97] * 3 + [0.33] * 7, [[1, 2, 3], [1, 2, 3], [4, 5, 6], None])
    assert t0["input_blind"] is False and t0["distinct_tickets"] == 2 and t0["tickets"] == 3
    assert variety([0.95, 0.5], [])["input_blind"] is True and variety([0.949, 0.5], [])["input_blind"] is False
    assert variety([0.85, 0.85, 0.5], [], 0.8)["input_blind"] is True and variety([0.85, 0.5, 0.5], [], 0.8)["input_blind"] is False
    assert variety([0.9], [], 0.8)["variety_line"] == 0.8 and variety([0.9], [])["variety_measure"] == "windows"
    assert variety([None, float("nan")], [])["input_blind"] is None and not is_input_blind({"input_blind": None})
    # the draws check (13 Nov 2026): the 13 Nov pick3 LSTM winner - 94% of its windows on every draw (windows: not
    # blind) and one ticket on all 10 draws (draws: blind); its incumbent (3 tickets over 10 draws) is not blind
    w13 = variety([0.941] * 10, [[7, 4, 1]] * 10)
    assert w13["input_blind"] is True and w13["blind_by"] == ["draws"] and w13["draws_same_ticket"] == 1.0
    i13 = variety([0.36] * 10, [[1, 2, 3]] * 5 + [[4, 5, 6]] * 3 + [[7, 8, 9]] * 2)
    assert i13["input_blind"] is False and i13["blind_by"] == [] and i13["draws_same_ticket"] == 0.5
    assert variety([0.5] * 20, [[1]] * 19 + [[2]])["input_blind"] is True        # 95% of 20 draws: at the line
    assert variety([0.5] * 20, [[1]] * 18 + [[2]] * 2)["input_blind"] is False   # 90%
    assert variety([0.5], [[1]])["input_blind"] is False                          # one draw: nothing to judge
    assert variety([], [[1], [1]])["input_blind"] is True and variety([], [])["input_blind"] is None
    assert variety([0.98] * 4, [[1], [2], [3], [4]])["blind_by"] == ["windows"]
    assert is_input_blind(d) and not is_input_blind(t0) and not is_input_blind(None)
    assert running_value([0.02, None, 0.04]) == -0.03 and running_value([]) == -1e9
    assert day_excess({"excessLoss": -0.004}) == -0.004 and day_excess(None) is None
    assert day_excess({"excessLoss": float("nan")}) is None and day_excess({}) is None
    assert study_name("lotto", "gnn_model") == "lotto-gnn_model-skill"
    # the variety aim (14 Nov 2026). The example - pick3 UnifiedLstmGruTcn, the same ticket on 12% of its
    # windows at +0.02 nats - scores its variety in full (inside the 0.025 tolerance); the 604 rows (one ticket, as
    # good as the counts) score about nothing; a candidate at twice the tolerance has lost the whole range
    assert study_name("lotto", "gnn_model", "variety") == "lotto-gnn_model-variety" and AIMS[AIM] == VARIETY_KIND
    example = day_score([0.0195, 0.0201], same_tickets=[0.12, 0.12], tickets=[[1, 2, 3], [4, 5, 6]], aim="variety")
    assert example["kind"] == VARIETY_KIND and abs(example["score"] - 0.88) < 1e-12 and example["within_tolerance"] is True
    assert example["loss_tolerance"] == LOSS_TOLERANCE and example["loss_penalty_mean"] == 0.0 and example["days"] == 2
    assert abs(example["excess_mean"] - 0.0198) < 1e-12 and abs(example["variety_mean"] - 0.88) < 1e-12
    flat = day_score([0.0, 0.0003], same_tickets=[1.0, 0.94], tickets=[[6, 0, 4]] * 2, aim="variety")
    assert abs(flat["score"] - 0.03) < 1e-12 and flat["input_blind"] is True and flat["score"] < example["score"]
    wild = day_score([0.05, 0.05], same_tickets=[0.1, 0.1], aim="variety")
    assert abs(wild["score"] - (0.9 - 1.0)) < 1e-12 and wild["within_tolerance"] is False and wild["score"] < flat["score"]
    assert abs(day_score([0.05], same_tickets=[0.1], aim="variety", tolerance=0.05)["score"] - 0.9) < 1e-12
    # a day without both values is not scored; none at all: -inf, which the gate never writes
    part = day_score([0.01, None, 0.01], same_tickets=[0.5, 0.5, None], aim="variety")
    assert part["days"] == 1 and part["score"] == 0.5 and part["score_se"] is None
    assert day_score([0.01], same_tickets=[None], aim="variety")["score"] == float("-inf")
    assert day_score([0.01], aim="variety")["score"] == float("-inf")
    assert day_value(0.02, 0.3) == -0.02 and day_value(None, 0.3) is None and day_value(0.02, None, "variety") is None
    assert abs(day_value(0.0375, 0.3, "variety") - 0.2) < 1e-12
    assert clamp_tolerance(None) == LOSS_TOLERANCE and clamp_tolerance(0) == 0.001 and clamp_tolerance(5) == 1.0
    assert abs(running_value([[0.01, 0.2], [None, 0.5], [0.05, 0.4]], "variety") - (0.8 + 0.6 - 1.0) / 2) < 1e-12
    assert running_value([[0.02, 0.9], 0.04]) == -0.03 and running_value([0.02, 0.04], "variety") == -1e9
    assert progress_day([0.1, 0.2]) == (0.1, 0.2) and progress_day(0.1) == (0.1, None) and progress_day(None) == (None, None)

    folder = tempfile.mkdtemp()
    progress = os.path.join(folder, "p.json")
    assert read_progress(progress) == []
    write_progress(progress, [2.5, float("inf")])
    assert read_progress(progress) == [2.5, None]
    write_progress(progress, [0.01, float("inf"), 0.02], [0.4, 0.5])
    assert read_progress(progress) == [[0.01, 0.4], [None, 0.5], [0.02, None]]

    settings = run_settings(["lotto"], ["gnn_model", "transformer_model"], 15, DAYS, 240, True)
    assert settings["score"] == SCORE_KIND and "lossTolerance" not in settings
    aimed = run_settings(["lotto"], ["gnn_model"], 15, DAYS, 240, True, "variety", 0.03)
    assert run_settings(["lotto"], ["gnn_model"], 15, DAYS, 240, True, "variety", 0.03, {}, None) == aimed
    boxed = run_settings(["lotto"], ["gnn_model"], 15, DAYS, 240, True, "variety", 0.03, {"gnn_dropout": (0.2, 0.3)}, "r1")
    assert boxed != aimed and boxed["ranges"] == {"gnn_dropout": [0.2, 0.3]} and boxed["studyTag"] == "r1"
    from src import SearchRanges as _sr
    listed = run_settings(["pick3"], ["lstm_model"], 15, DAYS, 240, True, "variety", 0.03, _sr.parse("dropout,0.2,0.3", "lstm_units,2,16,32"), "r2")
    assert listed["ranges"] == {"dropout": [0.2, 0.3]} and listed["choices"] == {"lstm_units": ["16", "32"]}
    assert aimed["score"] == VARIETY_KIND and aimed["lossTolerance"] == 0.03
    quiet = lambda message: None
    marker, resumed = open_run(folder, settings, log=quiet)
    assert not resumed and marker["done"] == []
    assert known_trials(folder, marker, "lotto-gnn_model", [0, 1, 2]) == {0, 1, 2}
    assert remaining_trials([(0, "COMPLETE"), (3, "COMPLETE"), (4, "PRUNED"), (5, "FAIL")], {0, 1, 2}, 15) == 13
    mark_done(folder, marker, "lotto-gnn_model")
    again, resumed = open_run(folder, settings, log=quiet)                        # the same command after a kill
    assert resumed and again["done"] == ["lotto-gnn_model"]
    assert known_trials(folder, again, "lotto-gnn_model", [0, 1, 2, 3, 4, 5]) == {0, 1, 2}   # not re-recorded
    other, resumed = open_run(folder, dict(settings, trials=5), log=quiet)         # other settings: a new run
    assert not resumed and other["done"] == []
    finish_run(folder, other)
    fresh, resumed = open_run(folder, dict(settings, trials=5), log=quiet)         # a finished run is not resumed
    assert not resumed and not fresh["finished"]
    forced, resumed = open_run(folder, dict(settings, trials=5), fresh=True, log=quiet)
    assert not resumed

    # The gate as HyperoptDeepLearning calls it: a real study, this module's defaults and score shape
    import optuna
    try:
        from src.TuningGate import challenge, make_defaults
        from src.TuningScore import attrs_for_trial
    except ImportError:
        from TuningGate import challenge, make_defaults
        from TuningScore import attrs_for_trial
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    from optuna.distributions import IntDistribution
    dist = {"gnn_gcnUnits": IntDistribution(16, 64), "gnn_yearsOfHistory": IntDistribution(10, 20)}

    def study_with(score, se):
        study = optuna.create_study(direction="maximize")
        old = optuna.trial.create_trial(value=9.0, params={"gnn_gcnUnits": 16, "gnn_yearsOfHistory": 10}, distributions=dist)
        new = optuna.trial.create_trial(value=score, params={"gnn_gcnUnits": 64, "gnn_yearsOfHistory": 10}, distributions=dist,
                                        user_attrs={"tuning": attrs_for_trial({"kind": SCORE_KIND, "score": score, "score_se": se, "days": DAYS})})
        study.add_trial(old)
        study.add_trial(new)
        return study

    served = {"yearsOfHistory": 10, "gnn_gcnUnits": 48}
    def gate(study, scores):
        return challenge(study, {0}, None, served, make_defaults(predictor_defaults("gnn", served), served), 10, "lotto-gnn_model",
                         evaluate=lambda params, role: (scores[role], {"score_se": 0.01}), se_margin=GATE_SE_MARGIN,
                         revert_margin=GATE_REVERT_MARGIN)
    out = gate(study_with(-2.00, 0.02), {"incumbent": -2.10, "default": -2.20})
    assert out["decision"] == "replaced" and out["params"]["gnn_gcnUnits"] == 64, out["reason"]   # the old 9.0 is history only
    assert out["params"]["gnn_yearsOfHistory"] == 10
    out = gate(study_with(-2.09, 0.02), {"incumbent": -2.10, "default": -2.20})
    assert out["decision"] == "kept", out["reason"]                                              # inside one SE
    out = gate(study_with(-2.30, 0.02), {"incumbent": -2.25, "default": -2.20})
    assert out["decision"] == "reverted" and out["params"]["gnn_gcnUnits"] == 32, out["reason"]  # Predictor's default
    assert out["params"]["gnn_yearsOfHistory"] == 10                                             # the shared value, not 20
    # the result file: merged per study, strict JSON, numpy-free
    with tempfile.TemporaryDirectory() as d:
        rf = os.path.join(d, "sub", "result.json")
        assert write_result(None, "x", a=1) is None
        write_result(rf, "lotto-gnn_model-skill", status="running", trials={"wanted": 5})
        write_result(rf, "lotto-gnn_model-skill", score=float("nan"), status="done")
        with open(rf) as f:
            got = json.load(f)["studies"]["lotto-gnn_model-skill"]
        assert got == {"status": "done", "trials": {"wanted": 5}, "score": None}, got

        class T:
            def __init__(self, number, state, value, params):
                self.number, self.value, self.params = number, value, params
                self.state = type("S", (), {"name": state})()
        prog = trial_progress([T(0, "COMPLETE", 9.0, {"a": 0}), T(1, "COMPLETE", -0.2, {"a": 1}), T(2, "PRUNED", None, {}),
                               T(3, "COMPLETE", -0.1, {"a": 3}), T(4, "FAIL", None, {})], {0})
        assert prog["done"] == 3 and prog["states"] == {"COMPLETE": 2, "PRUNED": 1, "FAIL": 1}, prog
        assert prog["best"] == {"trial": 3, "score": -0.1, "params": {"a": 3}}, prog   # trial 0 is from before
    print("DeepLearningTuning self-check OK")


if __name__ == "__main__":
    _self_check()
