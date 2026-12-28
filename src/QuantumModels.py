import os, sys
import numpy as np

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Dynamically adjust the import path (same bootstrap as the other src
# modules, so this file imports cleanly both as src.QuantumModels from the
# repo root and as QuantumModels from within src/)
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))
src_dir = os.path.join(parent_dir, 'src')

# Ensure sibling src modules can be imported
if current_dir not in sys.path:
    sys.path.append(current_dir)
if src_dir not in sys.path:
    sys.path.append(src_dir)


# ---------------------------------------------------------------------------
# Batched statevector simulator
#
# The README's quantum research track deliberately starts at 4 qubits
# (2^4 = 16 amplitudes), so a quantum framework dependency would be pure
# overhead - plain numpy simulates these circuits exactly. Everything below
# is vectorized over the SAMPLE batch (states has shape (batch, 2**n_qubits))
# because the meta-learner training tables have thousands of rows and a
# per-row Python loop would dominate the runtime. Qubit q owns bit weight
# 2**(n_qubits-1-q) of the basis index; that convention is what lets the
# reshape in the gate helpers put the target qubit on its own axis.
# ---------------------------------------------------------------------------

def _apply_ry(states, angles, qubit, n_qubits):
    """
    In-place RY(angle) on one qubit for the whole batch. `angles` is either a
    per-sample vector (feature encoding: every row rotates by its own feature
    value) or a scalar (variational layers: one trainable angle shared by the
    batch) - the broadcasting below covers both without separate code paths.
    """
    half = 0.5 * np.asarray(angles, dtype=float)
    cos = np.cos(half)
    sin = np.sin(half)
    if cos.ndim == 1:
        # per-sample angles: broadcast over the two basis-index axes the
        # reshape exposes on either side of the target qubit
        cos = cos[:, None, None]
        sin = sin[:, None, None]
    view = states.reshape(states.shape[0], 2 ** qubit, 2, 2 ** (n_qubits - qubit - 1))
    zero = view[:, :, 0, :]
    one = view[:, :, 1, :]
    new_zero = cos * zero - sin * one
    new_one = sin * zero + cos * one
    view[:, :, 0, :] = new_zero
    view[:, :, 1, :] = new_one


def _apply_rz(states, angles, qubit, n_qubits):
    """
    In-place RZ(angle) on one qubit for the whole batch - RZ is diagonal, so
    it is just two phase multiplies. Same scalar/per-sample angle handling
    as _apply_ry.
    """
    half = 0.5 * np.asarray(angles, dtype=float)
    phase = np.exp(1j * half)
    if phase.ndim == 1:
        phase = phase[:, None, None]
    view = states.reshape(states.shape[0], 2 ** qubit, 2, 2 ** (n_qubits - qubit - 1))
    view[:, :, 0, :] *= np.conj(phase)
    view[:, :, 1, :] *= phase


def _qubit_bits(n_qubits):
    # bit value of every qubit for every basis index, columns ordered by
    # qubit number so bits[:, q] matches the gate helpers' axis convention
    idx = np.arange(2 ** n_qubits)
    shifts = n_qubits - 1 - np.arange(n_qubits)
    return (idx[:, None] >> shifts[None, :]) & 1


def _ring_phases(n_qubits):
    """
    The CZ entangling ring collapsed into one diagonal. CZ only flips the
    sign of basis states where both of its qubits are 1, so the entire ring
    of CZs is a single precomputable vector of +-1 phases applied with one
    elementwise multiply per layer - far cheaper than gate-by-gate and
    mathematically identical (all CZs commute with each other).
    """
    bits = _qubit_bits(n_qubits)
    if n_qubits >= 3:
        pairs = [(q, (q + 1) % n_qubits) for q in range(n_qubits)]
    elif n_qubits == 2:
        # a 2-qubit "ring" would apply CZ twice on the same pair and cancel
        # itself out (CZ^2 = I), so keep a single CZ instead
        pairs = [(0, 1)]
    else:
        pairs = []
    phases = np.ones(2 ** n_qubits)
    for a, b in pairs:
        phases = phases * (1.0 - 2.0 * (bits[:, a] & bits[:, b]))
    return phases


def _readout_signs(n_qubits):
    """
    <Z> readout on the LAST qubit: +1 for basis states where its bit is 0,
    -1 where it is 1; <Z> = sum(|amplitude|^2 * sign). The last qubit and not
    qubit 0 because of the CNOT ring that precedes the readout
    (_cnot_ring_source_indices): its final CNOT has qubit 0 as TARGET, and Z
    on a CNOT's target pulls back through the ring to Z_1 Z_2 ... Z_{n-1} -
    an observable without qubit 0 - so with a qubit-0 readout the last
    layer's two rotations on qubit 0 could never change the output (their
    gradient is exactly zero; the module self-check shows it). The last
    qubit is the ring's final CONTROL, and Z on it pulls back to
    Z_0 Z_1 ... Z_{n-1}, which every qubit's rotations move. Until 28 Sept
    2026 the readout was qubit 0; artifacts carry their own sign vector, so
    models trained before then keep serving exactly as trained.
    """
    return 1.0 - 2.0 * _qubit_bits(n_qubits)[:, n_qubits - 1]


def _cnot_ring_source_indices(n_qubits):
    """
    The CNOT entangling ring collapsed into one basis-state permutation:
    every CNOT just relabels basis states (|c,t> -> |c, t xor c>), so the
    whole ring composes into a single index array applied as one gather,
    states[:, src]. The variational ansatz uses CNOTs instead of CZs on
    purpose: CZ (and RZ) are diagonal, so they never change |amplitude|^2 -
    a trailing CZ ring would be completely invisible to the Z-basis readout
    and its layer's parameters would train against a dead gradient. A CNOT
    ring moves probability between basis states and keeps every layer live -
    provided the readout qubit is the ring's final control, not its final
    target, whose Z pulls back past the last layer's gates on it (see
    _readout_signs).
    """
    dim = 2 ** n_qubits
    src = np.arange(dim)
    if n_qubits >= 3:
        pairs = [(q, (q + 1) % n_qubits) for q in range(n_qubits)]
    elif n_qubits == 2:
        # a 2-qubit "ring" would apply the same CNOT twice and cancel out
        pairs = [(0, 1)]
    else:
        pairs = []
    for control, target in pairs:
        j = np.arange(dim)
        control_bit = (j >> (n_qubits - 1 - control)) & 1
        # each CNOT is its own inverse, so amp_new[j] = amp_old[cnot(j)]
        src = src[j ^ (control_bit << (n_qubits - 1 - target))]
    return src


def _quantum_kernel(states_a, states_b):
    """
    Quantum kernel k(x, y) = |<phi(x)|phi(y)>|^2 (the state-overlap /
    fidelity kernel from the README's quantum-kernel candidate). For the
    train-vs-train case this is the Schur product of a PSD Gram matrix with
    its own conjugate, hence itself PSD - exactly what
    SVC(kernel='precomputed') requires to behave like a proper kernel method.
    """
    return np.abs(states_a @ states_b.conj().T) ** 2


def _sigmoid(x):
    # split by sign so neither tail overflows exp()
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    positive = x >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-x[positive]))
    ex = np.exp(x[~positive])
    out[~positive] = ex / (1.0 + ex)
    return out


# ---------------------------------------------------------------------------
# Ranking and calibration of the two kernel SVM rows (21 Dec 2026)
#
# Until 21 Dec 2026 both kernel rows were SVC(probability=True) and every
# consumer ranked the numbers by SVC.predict_proba. That is not a monotone
# recalibration of the SVM: libsvm fits its Platt sigmoid by an internal
# 5-fold CV over shuffled rows (on these grouped-by-day tables the slope came
# out flat or inverted - keno's quantum artifact gave exactly 0.5 for every
# number, pick3's slot models served the SVM's own argmin), and sklearn's
# vendored libsvm then runs its iterative pairwise coupling even for two
# classes, whose stopping error was as large as the whole probability spread.
# Since 21 Dec 2026 the rows rank, tune and gate on the SVM decision function
# (rank_scores), predict() is decision > 0, and predict_proba is this
# module's own sigmoid of the decision value, fitted on the newest
# CALIBRATION_SHARE of the rows fit() is given by a twin fitted on the older
# rows (chronological, no shuffle). A fitted slope that is not positive is
# flagged in calibration_ ("inverted") and replaced by a floor slope at the
# base rate: the probabilities then say "no information" and their order
# still follows the decision function, so every predict_proba consumer ranks
# as the SVM does. Artifacts trained before 21 Dec 2026 (probability=True, no
# calibration_) are served the same way from their stored libsvm sigmoid
# (calibration()), without the coupling.
# ---------------------------------------------------------------------------

# the newest share of fit()'s rows the sigmoid is fitted on (rows arrive in
# day order: TrainMetaLearner.build_training_table and its positional twin)
CALIBRATION_SHARE = 0.2
# below this many slice rows, or without both classes on either side, the
# sigmoid is not fitted (base-rate probabilities, floor slope)
CALIBRATION_MIN_ROWS = 20
# the slope that replaces a flat or inverted fit, per unit of the decision
# values' spread: small enough to read as the base rate (the probabilities
# move by well under 0.001), large enough that float64 keeps the decision
# function's order down to decision gaps of about 1e-11
CALIBRATION_SLOPE_FLOOR = 1e-4


# how many of the stored rows bandwidth() compares with each other
BANDWIDTH_ROWS = 600


def _logit(p):
    p = float(np.clip(p, 1e-12, 1.0 - 1e-12))
    return float(np.log(p / (1.0 - p)))


def _fit_decision_sigmoid(decision, y):
    """
    P(y=1 | decision) = sigmoid(slope * decision + intercept), fitted by
    Newton's method with a backtracking line search on the cross-entropy
    against Platt's smoothed targets ((N+ + 1)/(N+ + 2) and 1/(N- + 2), which
    keep a separable slice finite). The fitted slope is reported as it came
    out; a slope at or below the floor is replaced by the floor at the base
    rate (see the section comment) and flagged. Returns the calibration dict
    calibration_ holds.
    """
    f = np.asarray(decision, dtype=float).ravel()
    y = np.asarray(y, dtype=int).ravel()
    n_pos = int(np.sum(y == 1))
    n_neg = len(y) - n_pos
    target = np.where(y == 1, (n_pos + 1.0) / (n_pos + 2.0), 1.0 / (n_neg + 2.0))

    def loss(a, b):
        p = np.clip(_sigmoid(a * f + b), 1e-15, 1.0 - 1e-15)
        return float(-np.sum(target * np.log(p) + (1.0 - target) * np.log(1.0 - p)))

    a, b = 0.0, _logit((n_pos + 1.0) / (len(y) + 2.0))
    current = loss(a, b)
    for _ in range(100):
        p = _sigmoid(a * f + b)
        gradient = np.array([np.sum((p - target) * f), np.sum(p - target)])
        w = p * (1.0 - p)
        hessian = np.array([[np.sum(w * f * f) + 1e-12, np.sum(w * f)],
                            [np.sum(w * f), np.sum(w) + 1e-12]])
        step = np.linalg.solve(hessian, gradient)
        size = 1.0
        while size > 1e-10:
            na, nb = a - size * step[0], b - size * step[1]
            candidate = loss(na, nb)
            if candidate <= current + 1e-4 * size * float(gradient @ (-step)):
                break
            size *= 0.5
        if size <= 1e-10:
            break
        a, b, current = na, nb, candidate
        if np.max(np.abs(size * step)) < 1e-10:
            break

    spread = float(np.std(f)) if len(f) else 0.0
    floor = CALIBRATION_SLOPE_FLOOR / max(spread, 1e-12)
    calibration = {"source": "decision sigmoid", "rows": int(len(y)), "positives": n_pos,
                   "fitted_slope": float(a), "fitted_intercept": float(b),
                   "inverted": bool(a < 0), "flat": bool(0 <= a <= floor)}
    if np.isfinite(a) and np.isfinite(b) and a > floor:
        calibration.update(slope=float(a), intercept=float(b))
    else:
        base_rate = float(np.mean(target)) if len(target) else 0.5
        calibration.update(slope=float(floor), intercept=_logit(base_rate) - float(floor) * float(np.mean(f) if len(f) else 0.0))
    return calibration


def _base_rate_calibration(y, reason):
    """No sigmoid could be fitted: the base rate with the floor slope (decisions assumed of order one)."""
    y = np.asarray(y, dtype=int)
    return {"source": reason, "rows": 0, "positives": 0, "fitted_slope": None, "fitted_intercept": None,
            "inverted": False, "flat": True, "slope": CALIBRATION_SLOPE_FLOOR,
            "intercept": _logit(float(np.mean(y == 1)) if len(y) else 0.5)}


class _DecisionRankedSvm:
    """
    What the two kernel SVM rows share since 21 Dec 2026 (the section comment
    above): fit() fits a twin on the older rows to calibrate on the newest
    CALIBRATION_SHARE, then the model itself on every row; rank_scores is the
    decision function; predict_proba the own sigmoid; predict decision > 0.
    Subclasses provide _fit_svm(X, y) and decision_function(X).
    """

    def _twin(self):
        raise NotImplementedError

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        cut = int(len(y) * (1.0 - CALIBRATION_SHARE))
        older, newest = y[:cut], y[cut:]
        if (len(newest) >= CALIBRATION_MIN_ROWS and len(set(older.tolist())) == 2
                and len(set(newest.tolist())) == 2):
            twin = self._twin()._fit_svm(X[:cut], older)
            calibration = _fit_decision_sigmoid(twin.decision_function(X[cut:]), newest)
        else:
            calibration = _base_rate_calibration(y, "too few rows to calibrate")
        self._fit_svm(X, y)
        self.calibration_ = calibration
        return self

    def rank_scores(self, X):
        """The score the row ranks, tunes and gates on: the SVM decision function (monotone, no CV)."""
        return self.decision_function(X)

    def calibration(self):
        """
        The sigmoid predict_proba applies to the decision values. An artifact
        trained before 21 Dec 2026 has no calibration_: its stored libsvm
        sigmoid (P(class 1) = 1 / (1 + exp(A * decision - B)) in sklearn's
        sign convention) is used as is, a non-negative A (flat or inverted)
        flagged and replaced by the floor slope.
        """
        stored = getattr(self, "calibration_", None)
        if stored is not None:
            return stored
        probA = np.asarray(getattr(self._svc, "_probA", []), dtype=float).ravel()
        probB = np.asarray(getattr(self._svc, "_probB", []), dtype=float).ravel()
        if len(probA) == 0 or len(probB) == 0:
            return _base_rate_calibration([], "artifact without a sigmoid")
        slope, intercept = -float(probA[0]), float(probB[0])
        calibration = {"source": "libsvm sigmoid (artifact trained before 21 Dec 2026)", "rows": None,
                       "positives": None, "fitted_slope": slope, "fitted_intercept": intercept,
                       "inverted": bool(slope < 0), "flat": bool(0 <= slope <= CALIBRATION_SLOPE_FLOOR),
                       "slope": slope, "intercept": intercept}
        if not slope > CALIBRATION_SLOPE_FLOOR:
            calibration["slope"] = CALIBRATION_SLOPE_FLOOR
        return calibration

    def predict_proba(self, X):
        calibration = self.calibration()
        prob = _sigmoid(calibration["slope"] * self.decision_function(X) + calibration["intercept"])
        return np.column_stack([1.0 - prob, prob])

    def predict(self, X):
        return np.where(self.decision_function(X) > 0, self.classes_[1], self.classes_[0])

    def bandwidth(self):
        """
        {"width": the encoding scale or gamma, "median_kernel": the median kernel value between two different rows the
        SVM keeps} (2026-12-28): how much two rows overlap, 0.5-0.8 at the decided widths and under 0.2 at the ones
        that were blind. A help for reading an artifact, not a verdict - the planted check is that. Read from what
        the fitted model holds, so an artifact of any age answers.
        """
        width, kernel = self._kernel_sample(BANDWIDTH_ROWS)
        pairs = kernel[np.triu_indices(len(kernel), 1)]
        return {"width": width, "median_kernel": float(np.median(pairs)) if len(pairs) else None}


def ranking_scores(model, X):
    """
    The per-row score a meta-learner's numbers are ranked by (21 Dec 2026):
    rank_scores where the model has one (the kernel SVM rows: their decision
    function; the VQC: its logit), else predict_proba[:, 1] (LogisticRegression,
    GradientBoosting). Predictor.rankByModel and HyperoptQuantum.score_holdout
    both rank through this.
    """
    if hasattr(model, "rank_scores"):
        return np.asarray(model.rank_scores(X), dtype=float)
    return np.asarray(model.predict_proba(X)[:, 1], dtype=float)


def rank_numbers(model, featureMatrix, numberRange):
    """
    Predictor.rankByModel's body since 21 Dec 2026: (probabilities, the
    numbers ranked by ranking_scores). The probabilities stay
    predict_proba[:, 1] (subsets and row scores read them); the order is the
    model's own ranking score. Ties go to the higher number, as before.
    """
    probabilities = model.predict_proba(featureMatrix)[:, 1]
    scores = ranking_scores(model, featureMatrix)
    return probabilities, [n for _, n in sorted(zip(scores.tolist(), numberRange), reverse=True)]


# ---------------------------------------------------------------------------
# Shared preprocessing
# ---------------------------------------------------------------------------

def _fit_feature_reduction(X, n_qubits, random_state):
    """
    StandardScaler + PCA down to n_qubits features, fitted ON THE GIVEN
    TRAINING DATA ONLY - the README's leakage rule: fitting preprocessing on
    the full dataset would leak information from the holdout period into
    training. TrainMetaLearner's fit_meta_model only ever passes the
    walk-forward training partition to fit(), so the rule holds as long as
    the transforms are (re)fitted inside fit() and nowhere else.
    """
    scaler = StandardScaler().fit(X)
    # PCA cannot produce more components than features or samples; when the
    # input is narrower than the circuit, _reduce_features zero-pads instead
    n_components = min(n_qubits, X.shape[1], X.shape[0])
    pca = PCA(n_components=n_components, random_state=random_state).fit(scaler.transform(X))
    return scaler, pca


def _reduce_features(scaler, pca, X, n_qubits):
    feats = pca.transform(scaler.transform(np.asarray(X, dtype=float)))
    if feats.shape[1] < n_qubits:
        # RY(0) is the identity, so zero-padding keeps the circuit width
        # fixed without injecting information
        feats = np.hstack([feats, np.zeros((feats.shape[0], n_qubits - feats.shape[1]))])
    return feats


def _balanced_subsample_indices(y, max_samples, rng):
    """
    Class-balanced subsample of at most max_samples rows. The meta-learner
    labels are ~10% positive (draw_size hits out of the whole number range),
    so a uniform random subsample would starve the positive class; instead
    aim for a 50/50 split and let whichever class is scarcer keep all of its
    rows while the other class fills the remaining budget.
    """
    y = np.asarray(y)
    if len(y) <= max_samples:
        return np.arange(len(y))
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y != 1)
    half = max_samples // 2
    n_positive = min(len(positive), half)
    n_negative = min(len(negative), max_samples - n_positive)
    # backfill from positives if the negatives could not fill their share
    n_positive = min(len(positive), max_samples - n_negative)
    keep = np.concatenate([
        rng.choice(positive, size=n_positive, replace=False),
        rng.choice(negative, size=n_negative, replace=False),
    ])
    rng.shuffle(keep)
    return keep


# ---------------------------------------------------------------------------
# The kernel width (decided 2026-12-28)
#
# The encoding scale is the bandwidth of the quantum rows. At 1.0 and above two
# training rows hardly overlap (the median fidelity is under 0.2), every row is
# only like itself, and the classifier cannot carry a relation from the fitted
# days to a new one. Until 28 Dec 2026 the default was 1.0 and the served values
# 0.25-2.0: with outcomes redrawn from known scores on the score tables of all
# eleven games (two kinds of linear and two of non-linear signal), the kernel
# recovered 0.41 of the AUC the signal holds at 1.0 and 0.82 at 0.2, the VQC
# 0.39 and 0.79 (one linear, one non-linear signal); so the silence of these rows until then says nothing about
# the draws. No fair draw can tell a tuner so - without a signal every width
# scores the same - and therefore the width is a decided value, not a tuning
# result. The RBF control had the same fault in a milder form (gamma 0.05
# recovers 0.82, sklearn's "scale" 0.79, 0.25 0.75, 1.54 0.55): 0.05 is its
# default, which reads the planted tables as the quantum kernel at 0.2 does, so
# the control differs by the kernel and not by the width.
# _self_check_planted holds the defaults to it.
# ---------------------------------------------------------------------------

ENCODING_SCALE_DEFAULT = 0.2
SVM_GAMMA_DEFAULT = 0.05


# ---------------------------------------------------------------------------
# Feature map
# ---------------------------------------------------------------------------

class QuantumFeatureMap:
    """
    Angle-encoding feature map from the README's quantum section: each
    (already scaled/PCA-reduced) feature enters as an RY rotation angle times
    encoding_scale, followed by a CZ entangling ring, with the SAME features
    re-uploaded encoding_layers times. The re-uploading is what buys
    expressivity - a single RY+CZ layer produces states whose overlaps are
    still close to a simple trigonometric function of the features. Only
    plain numpy/python attributes, so instances pickle cleanly inside the
    joblib artifacts TrainMetaLearner persists.
    """

    def __init__(self, n_qubits=4, encoding_layers=2, encoding_scale=ENCODING_SCALE_DEFAULT):
        self.n_qubits = int(n_qubits)
        self.encoding_layers = int(encoding_layers)
        self.encoding_scale = float(encoding_scale)
        self.ring_phases = _ring_phases(self.n_qubits)

    def encode(self, features):
        """Returns the batch of encoded statevectors, shape (batch, 2**n_qubits)."""
        feats = np.asarray(features, dtype=float)
        states = np.zeros((feats.shape[0], 2 ** self.n_qubits), dtype=complex)
        states[:, 0] = 1.0  # every sample starts in |0...0>
        for _ in range(self.encoding_layers):
            for qubit in range(self.n_qubits):
                _apply_ry(states, self.encoding_scale * feats[:, qubit], qubit, self.n_qubits)
            states *= self.ring_phases
        return states


# ---------------------------------------------------------------------------
# Quantum-kernel classifier (README candidate 1)
# ---------------------------------------------------------------------------

class QuantumKernelClassifier(_DecisionRankedSvm):
    """
    Quantum-kernel classifier: encodes every row into a quantum state,
    measures similarity as the state-overlap kernel, and hands the
    precomputed kernel to a classical SVC - the README prefers this as the
    first prototype because it compares cleanly against a classical RBF SVM.
    sklearn-style fit/predict_proba API plus rank_scores (the decision
    function the row is ranked by since 21 Dec 2026, see _DecisionRankedSvm);
    only numpy/sklearn attributes, so joblib round-trips work.
    """

    def __init__(self, n_qubits=4, encoding_layers=2, encoding_scale=ENCODING_SCALE_DEFAULT, C=1.0,
                 max_train_samples=2000, random_state=0):
        self.n_qubits = int(n_qubits)
        self.encoding_layers = int(encoding_layers)
        self.encoding_scale = float(encoding_scale)
        self.C = float(C)
        self.max_train_samples = int(max_train_samples)
        self.random_state = int(random_state)

    def _twin(self):
        return QuantumKernelClassifier(self.n_qubits, self.encoding_layers, self.encoding_scale, self.C,
                                       self.max_train_samples, self.random_state)

    def _fit_svm(self, X, y):
        # scaler+PCA fitted on the given training data ONLY (README leakage
        # rule - see _fit_feature_reduction)
        self._scaler, self._pca = _fit_feature_reduction(X, self.n_qubits, self.random_state)
        feats = _reduce_features(self._scaler, self._pca, X, self.n_qubits)

        # kernel SVMs are O(n^2) in memory and worse in time, so cap the
        # training rows - class-balanced, because the labels are ~10% positive
        rng = np.random.default_rng(self.random_state)
        keep = _balanced_subsample_indices(y, self.max_train_samples, rng)

        self._feature_map = QuantumFeatureMap(self.n_qubits, self.encoding_layers, self.encoding_scale)
        # the retained training encodings are what inference computes kernel
        # columns against, so they are part of the fitted model
        self._train_states = self._feature_map.encode(feats[keep])

        kernel = _quantum_kernel(self._train_states, self._train_states)
        # no probability=True since 21 Dec 2026: the row ranks by the
        # decision function and calibrates it itself (_DecisionRankedSvm);
        # class_weight='balanced' mirrors the imbalance handling of the
        # existing classical meta-learners
        self._svc = SVC(kernel="precomputed", C=self.C, class_weight="balanced", random_state=self.random_state)
        self._svc.fit(kernel, y[keep])
        self.classes_ = self._svc.classes_
        return self

    def _encode(self, X):
        # np.asarray also accepts the plain nested list rankByModel passes
        feats = _reduce_features(self._scaler, self._pca, np.asarray(X, dtype=float), self.n_qubits)
        return self._feature_map.encode(feats)

    def _kernel_sample(self, rows):
        states = self._train_states[:rows]
        return self.encoding_scale, _quantum_kernel(states, states)

    def decision_function(self, X):
        # in blocks of rows: the kernel against up to maxTrainSamples training
        # states is a complex (rows x samples) matrix, and the calibration
        # slice of a keno table holds thousands of rows (21 Dec 2026)
        states = self._encode(X)
        return np.concatenate([
            self._svc.decision_function(_quantum_kernel(states[start:start + 1000], self._train_states))
            for start in range(0, len(states), 1000)
        ])


# ---------------------------------------------------------------------------
# Classical control for the quantum kernel (README Q1: "compare with ...
# classical-kernel SVM")
# ---------------------------------------------------------------------------

class RbfKernelClassifier(_DecisionRankedSvm):
    """
    The quantum-kernel classifier with the one quantum piece replaced: the
    same StandardScaler + PCA to the same width (n_features, the control's
    n_qubits), the same class-balanced subsampling, the same class-balanced
    SVC ranked by its decision function and calibrated by the same own
    sigmoid (_DecisionRankedSvm, 21 Dec 2026) - and a classical RBF kernel
    exp(-gamma |x - y|^2) where the quantum row measures the state overlap
    |<phi(x)|phi(y)>|^2. Same pipeline, same features, same evaluation; the
    kernel differs, and so do the SVC settings each row is tuned to (C, the
    sample cap, here the RBF width), because HyperoptQuantum tunes each row
    by its own study - a C chosen for the fidelity kernel is not the right C
    for an RBF. Same picklable sklearn-style API.
    """

    def __init__(self, n_features=4, gamma=SVM_GAMMA_DEFAULT, C=1.0, max_train_samples=2000, random_state=0):
        self.n_features = int(n_features)
        # a number (SVM_GAMMA_DEFAULT, or the tuned width), or sklearn's
        # "scale" = 1 / (n_features * X.var()), the default until 28 Dec 2026
        self.gamma = gamma if isinstance(gamma, str) else float(gamma)
        self.C = float(C)
        self.max_train_samples = int(max_train_samples)
        self.random_state = int(random_state)

    def _twin(self):
        return RbfKernelClassifier(self.n_features, self.gamma, self.C, self.max_train_samples, self.random_state)

    def _fit_svm(self, X, y):
        # fitted on the given training data ONLY - the same leakage rule as
        # the quantum classifiers (_fit_feature_reduction)
        self._scaler, self._pca = _fit_feature_reduction(X, self.n_features, self.random_state)
        feats = _reduce_features(self._scaler, self._pca, X, self.n_features)

        rng = np.random.default_rng(self.random_state)
        keep = _balanced_subsample_indices(y, self.max_train_samples, rng)

        # no probability=True since 21 Dec 2026 (_DecisionRankedSvm)
        self._svc = SVC(kernel="rbf", gamma=self.gamma, C=self.C, class_weight="balanced",
                        random_state=self.random_state)
        self._svc.fit(feats[keep], y[keep])
        self.classes_ = self._svc.classes_
        return self

    def _kernel_sample(self, rows):
        # the support vectors are the only rows an RBF SVC keeps; sklearn resolves "scale" into _gamma
        stored = self._svc.support_vectors_
        stored = stored[np.linspace(0, len(stored) - 1, min(rows, len(stored))).astype(int)]
        gamma = float(self._svc._gamma)
        square = np.sum(stored ** 2, axis=1)
        distance = np.maximum(square[:, None] + square[None, :] - 2.0 * stored @ stored.T, 0.0)
        return gamma, np.exp(-gamma * distance)

    def decision_function(self, X):
        feats = _reduce_features(self._scaler, self._pca, np.asarray(X, dtype=float), self.n_features)
        return self._svc.decision_function(feats)


# ---------------------------------------------------------------------------
# Variational quantum classifier (README candidate 2)
# ---------------------------------------------------------------------------

class VariationalQuantumClassifier:
    """
    Variational quantum classifier: the same angle-encoding feature map,
    followed by num_layers of [trainable RZ+RY on every qubit, CNOT
    entangling ring]. RZ comes BEFORE RY inside each layer and the entangler
    is a CNOT ring rather than CZ, both for the same reason: diagonal gates
    (RZ, CZ) don't change |amplitude|^2, so anything diagonal at the tail of
    the circuit is invisible to the Z-basis readout and its parameters would
    sit on an exactly-zero gradient - see _cnot_ring_source_indices. Readout
    is P(class 1) = (1 + <Z on the last qubit>) / 2 (the ring's final control;
    _readout_signs says why not qubit 0), squashed through a trainable
    affine + sigmoid so the raw expectation can calibrate itself to the class
    balance. Trained with class-weighted binary cross-entropy and Adam in
    numpy; circuit gradients come from the exact parameter-shift rule,
    evaluated over whole minibatches at once. Same picklable sklearn-style
    API as QuantumKernelClassifier.
    """

    def __init__(self, n_qubits=4, num_layers=2, encoding_scale=ENCODING_SCALE_DEFAULT,
                 learning_rate=0.05, epochs=80, batch_size=128, random_state=0):
        self.n_qubits = int(n_qubits)
        self.num_layers = int(num_layers)
        self.encoding_scale = float(encoding_scale)
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.random_state = int(random_state)
        # re-upload depth fixed to mirror QuantumKernelClassifier's default
        # feature map, so both quantum variants see the same encoding
        self.encoding_layers = 2

    def _expectation(self, encoded_states, thetas):
        """
        Runs the variational part of the circuit on already-encoded states
        and returns the raw P(class 1) readout per sample. Split from the
        encoding because the encoding does not depend on the trainable
        parameters - the training loop encodes each minibatch once and reuses
        it for every parameter-shift evaluation.
        """
        states = encoded_states.copy()
        for layer in range(self.num_layers):
            # RZ first, RY second: with RY last, every layer's rotations stay
            # visible to the Z readout (a trailing RZ would be diagonal = dead)
            for qubit in range(self.n_qubits):
                _apply_rz(states, thetas[layer, qubit, 0], qubit, self.n_qubits)
            for qubit in range(self.n_qubits):
                _apply_ry(states, thetas[layer, qubit, 1], qubit, self.n_qubits)
            states = states[:, self._ring_perm]
        return self._readout(states)

    def _readout(self, states):
        # raw P(class 1) = (1 + <Z on the last qubit>) / 2, before the trainable
        # affine + sigmoid calibration
        z = (np.abs(states) ** 2) @ self._z_signs
        return 0.5 * (1.0 + z)

    def _tail_readout(self, states, thetas, layer, kind, qubit):
        """
        Applies the variational circuit from just AFTER rotation (layer,
        kind, qubit) to the end, then reads out - the suffix walk of the
        prefix-cached parameter-shift evaluation in fit(). kind 0 is the RZ
        pass, kind 1 the RY pass, matching _expectation's gate order exactly.
        """
        if kind == 0:
            for q in range(qubit + 1, self.n_qubits):
                _apply_rz(states, thetas[layer, q, 0], q, self.n_qubits)
            for q in range(self.n_qubits):
                _apply_ry(states, thetas[layer, q, 1], q, self.n_qubits)
        else:
            for q in range(qubit + 1, self.n_qubits):
                _apply_ry(states, thetas[layer, q, 1], q, self.n_qubits)
        states = states[:, self._ring_perm]
        for l in range(layer + 1, self.num_layers):
            for q in range(self.n_qubits):
                _apply_rz(states, thetas[l, q, 0], q, self.n_qubits)
            for q in range(self.n_qubits):
                _apply_ry(states, thetas[l, q, 1], q, self.n_qubits)
            states = states[:, self._ring_perm]
        return self._readout(states)

    def _loss_and_gradient(self, params, encoded, y, pos_weight):
        """
        Class-weighted binary cross-entropy of the calibrated readout on one
        already-encoded minibatch, and its exact gradient with respect to
        every parameter: the rotation angles by the parameter-shift rule, the
        two readout parameters analytically. fit() calls this once per
        minibatch; the module self-check (python3 -m src.QuantumModels) calls
        it against central finite differences of the same loss, which is what
        makes the shift rule testable gate by gate instead of through a
        training curve. `params` is the flat vector fit() optimises: the
        (num_layers, n_qubits, 2) angles, then readout weight and bias.
        """
        n_theta = self.num_layers * self.n_qubits * 2
        thetas = params[:n_theta].reshape(self.num_layers, self.n_qubits, 2)
        readout_w = params[n_theta]
        readout_b = params[n_theta + 1]
        n_batch = len(y)

        # Forward pass in circuit order, caching the state right BEFORE every
        # rotation: each parameter-shift evaluation can then restart from its
        # own gate instead of re-running the whole circuit - roughly halves
        # the gate applications per optimizer step without changing the math.
        prefix_states = []
        states = encoded.copy()
        for layer in range(self.num_layers):
            for kind in (0, 1):  # RZ pass, then RY pass
                for qubit in range(self.n_qubits):
                    prefix_states.append((layer, kind, qubit, states.copy()))
                    if kind == 0:
                        _apply_rz(states, thetas[layer, qubit, 0], qubit, self.n_qubits)
                    else:
                        _apply_ry(states, thetas[layer, qubit, 1], qubit, self.n_qubits)
            states = states[:, self._ring_perm]
        praw = self._readout(states)
        prob = _sigmoid(readout_w * praw + readout_b)

        weights = np.where(y == 1, pos_weight, 1.0)
        # the loss itself is only reported (and differentiated numerically by
        # the self-check); the optimiser needs the gradient below
        clipped = np.clip(prob, 1e-12, 1.0 - 1e-12)
        loss = -np.sum(weights * (y * np.log(clipped) + (1 - y) * np.log(1.0 - clipped))) / np.sum(weights)
        # d(weighted BCE)/d(logit) for a sigmoid output collapses to
        # weight * (p - y); normalizing by the weight sum keeps step sizes
        # comparable across batches with different class mixes
        dlogit = weights * (prob - y) / np.sum(weights)

        grad = np.empty_like(params)
        for layer, kind, qubit, before in prefix_states:
            # parameter-shift rule: gates generated by a Pauli/2 have the
            # exact derivative (f(t + pi/2) - f(t - pi/2)) / 2. Both shifted
            # circuits are evaluated over the whole minibatch at once, stacked
            # into one array so the shared suffix is walked a single time.
            angle = thetas[layer, qubit, kind]
            both = np.concatenate([before, before])
            shifted_angles = np.concatenate([
                np.full(n_batch, angle + np.pi / 2),
                np.full(n_batch, angle - np.pi / 2),
            ])
            if kind == 0:
                _apply_rz(both, shifted_angles, qubit, self.n_qubits)
            else:
                _apply_ry(both, shifted_angles, qubit, self.n_qubits)
            praw_both = self._tail_readout(both, thetas, layer, kind, qubit)
            dpraw = 0.5 * (praw_both[:n_batch] - praw_both[n_batch:])
            grad[(layer * self.n_qubits + qubit) * 2 + kind] = readout_w * np.dot(dlogit, dpraw)
        grad[n_theta] = np.dot(dlogit, praw)
        grad[n_theta + 1] = np.sum(dlogit)
        return loss, grad

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)

        # scaler+PCA fitted on the given training data ONLY (README leakage
        # rule - see _fit_feature_reduction)
        self._scaler, self._pca = _fit_feature_reduction(X, self.n_qubits, self.random_state)
        feats = _reduce_features(self._scaler, self._pca, X, self.n_qubits)

        self._feature_map = QuantumFeatureMap(self.n_qubits, self.encoding_layers, self.encoding_scale)
        self._ring_perm = _cnot_ring_source_indices(self.n_qubits)
        self._z_signs = _readout_signs(self.n_qubits)

        rng = np.random.default_rng(self.random_state)
        # small init keeps the ansatz near the identity so early training is
        # driven by the encoded features instead of random circuit noise
        thetas = rng.normal(0.0, 0.1, size=(self.num_layers, self.n_qubits, 2))
        # w=4, b=-2 maps the raw readout's midpoint 0.5 to probability 0.5
        # with unit slope after the sigmoid - a neutral starting calibration
        n_theta = thetas.size
        params = np.concatenate([thetas.ravel(), [4.0, -2.0]])

        positives = int(np.sum(y == 1))
        negatives = len(y) - positives
        # class-weighted BCE: weight positives by the neg/pos ratio so the
        # ~10% positive labels aren't drowned out by the negatives
        pos_weight = (negatives / positives) if positives > 0 else 1.0

        # Adam state
        m = np.zeros_like(params)
        v = np.zeros_like(params)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0

        # Cost check: parameter-shift needs two evaluations per parameter per
        # step, but with the prefix cache below each one only re-runs the
        # circuit from its own gate onward, so a step costs about one forward
        # pass plus n_theta suffix walks over the (batch, 2**n_qubits) array -
        # milliseconds at the 4-qubit defaults, keeping epochs * batches
        # tractable on CPU.
        n_samples = len(feats)
        batch_size = min(self.batch_size, n_samples)
        for _ in range(self.epochs):
            order = rng.permutation(n_samples)
            for start in range(0, n_samples, batch_size):
                batch = order[start:start + batch_size]
                yb = y[batch]

                encoded = self._feature_map.encode(feats[batch])
                _, grad = self._loss_and_gradient(params, encoded, yb, pos_weight)

                step += 1
                m = beta1 * m + (1 - beta1) * grad
                v = beta2 * v + (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** step)
                v_hat = v / (1 - beta2 ** step)
                params = params - self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)

        self._thetas = params[:n_theta].reshape(self.num_layers, self.n_qubits, 2)
        self._readout_w = float(params[n_theta])
        self._readout_b = float(params[n_theta + 1])
        self.classes_ = np.array([0, 1])
        return self

    def rank_scores(self, X):
        """
        The logit the row ranks by (21 Dec 2026). The VQC does not share the
        kernel rows' fault: its probability is its own trained readout
        sigmoid, fitted jointly with the circuit by the loss (no internal CV,
        no coupling), so predict_proba is a strictly increasing function of
        this logit; ranking by the logit only avoids ties where the sigmoid
        saturates in float64.
        """
        # np.asarray also accepts the plain nested list rankByModel passes
        feats = _reduce_features(self._scaler, self._pca, np.asarray(X, dtype=float), self.n_qubits)
        praw = self._expectation(self._feature_map.encode(feats), self._thetas)
        return self._readout_w * praw + self._readout_b

    def predict_proba(self, X):
        prob = _sigmoid(self.rank_scores(X))
        return np.column_stack([1.0 - prob, prob])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


# ---------------------------------------------------------------------------
# Factory functions for TrainMetaLearner
# ---------------------------------------------------------------------------

def fit_quantum_kernel(X, y, params=None):
    """
    Factory matching the fit_logistic_regression(X, y) call convention -
    TrainMetaLearner's fit_meta_model only ever calls fit_func(X, y), so bind
    tuned hyperparameters with functools.partial(fit_quantum_kernel,
    params=bestParams) (params is keyword-friendly and last on purpose).

    bestParams keys (all optional, defaults in parentheses):
        quantumKernel_nQubits          -> n_qubits          (4)
        quantumKernel_encodingLayers   -> encoding_layers   (2)
        quantumKernel_encodingScale    -> encoding_scale    (0.2, ENCODING_SCALE_DEFAULT)
        quantumKernel_C                -> C                 (1.0)
        quantumKernel_maxTrainSamples  -> max_train_samples (2000)
    """
    params = params or {}
    model = QuantumKernelClassifier(
        n_qubits=int(params.get("quantumKernel_nQubits", 4)),
        encoding_layers=int(params.get("quantumKernel_encodingLayers", 2)),
        encoding_scale=float(params.get("quantumKernel_encodingScale", ENCODING_SCALE_DEFAULT)),
        C=float(params.get("quantumKernel_C", 1.0)),
        max_train_samples=int(params.get("quantumKernel_maxTrainSamples", 2000)),
    )
    return model.fit(X, y)


def fit_quantum_vqc(X, y, params=None):
    """
    Factory matching the fit_logistic_regression(X, y) call convention - see
    fit_quantum_kernel for the functools.partial binding pattern.

    bestParams keys (all optional, defaults in parentheses):
        quantumVqc_nQubits       -> n_qubits      (4)
        quantumVqc_numLayers     -> num_layers    (2)
        quantumVqc_encodingScale -> encoding_scale (0.2, ENCODING_SCALE_DEFAULT)
        quantumVqc_learningRate  -> learning_rate (0.05)
        quantumVqc_epochs        -> epochs        (80)
        quantumVqc_batchSize     -> batch_size    (128)
    """
    params = params or {}
    model = VariationalQuantumClassifier(
        n_qubits=int(params.get("quantumVqc_nQubits", 4)),
        num_layers=int(params.get("quantumVqc_numLayers", 2)),
        encoding_scale=float(params.get("quantumVqc_encodingScale", ENCODING_SCALE_DEFAULT)),
        learning_rate=float(params.get("quantumVqc_learningRate", 0.05)),
        epochs=int(params.get("quantumVqc_epochs", 80)),
        batch_size=int(params.get("quantumVqc_batchSize", 128)),
    )
    return model.fit(X, y)


def fit_classical_svm(X, y, params=None):
    """
    Factory for the classical RBF control row, same call convention as
    fit_quantum_kernel (bind tuned params with functools.partial).

    bestParams keys (all optional, defaults in parentheses):
        classicalSvm_nFeatures        -> n_features        (4, the quantum rows' qubit count)
        classicalSvm_gamma            -> gamma             (0.05, SVM_GAMMA_DEFAULT; "scale" is still taken)
        classicalSvm_C                -> C                 (1.0)
        classicalSvm_maxTrainSamples  -> max_train_samples (2000)
    """
    params = params or {}
    model = RbfKernelClassifier(
        n_features=int(params.get("classicalSvm_nFeatures", 4)),
        gamma=params.get("classicalSvm_gamma", SVM_GAMMA_DEFAULT),
        C=float(params.get("classicalSvm_C", 1.0)),
        max_train_samples=int(params.get("classicalSvm_maxTrainSamples", 2000)),
    )
    return model.fit(X, y)


# ---------------------------------------------------------------------------
# Self-check: python3 -m src.QuantumModels (part of npm test)
# ---------------------------------------------------------------------------

def _self_check():
    import pickle

    rng = np.random.default_rng(3)

    # 1. The parameter-shift gradient against central finite differences of
    #    the very loss fit() minimises, for every parameter: each RZ and RY
    #    angle in every layer (the shift rule is exact only for gates
    #    generated by a Pauli/2, so a wrong gate convention or a wrong suffix
    #    walk in _tail_readout shows up here as a mismatch) and the two
    #    readout parameters. Angles are drawn wide so the check does not sit
    #    in the near-identity region where every gradient is small.
    X = rng.normal(size=(48, 6))
    y = (rng.random(48) < 0.3).astype(int)
    vqc = VariationalQuantumClassifier(n_qubits=4, num_layers=2, encoding_scale=0.7)
    vqc._scaler, vqc._pca = _fit_feature_reduction(X, vqc.n_qubits, 0)
    feats = _reduce_features(vqc._scaler, vqc._pca, X, vqc.n_qubits)
    vqc._feature_map = QuantumFeatureMap(vqc.n_qubits, vqc.encoding_layers, vqc.encoding_scale)
    vqc._ring_perm = _cnot_ring_source_indices(vqc.n_qubits)
    vqc._z_signs = _readout_signs(vqc.n_qubits)
    encoded = vqc._feature_map.encode(feats)
    n_theta = vqc.num_layers * vqc.n_qubits * 2
    params = np.concatenate([rng.normal(0.0, 0.8, size=n_theta), [3.0, -1.0]])
    pos_weight = (len(y) - y.sum()) / y.sum()

    loss, grad = vqc._loss_and_gradient(params, encoded, y, pos_weight)
    eps = 1e-6
    numeric = np.empty_like(params)
    for i in range(len(params)):
        up, down = params.copy(), params.copy()
        up[i] += eps
        down[i] -= eps
        numeric[i] = (vqc._loss_and_gradient(up, encoded, y, pos_weight)[0]
                      - vqc._loss_and_gradient(down, encoded, y, pos_weight)[0]) / (2 * eps)
    worst = float(np.max(np.abs(numeric - grad)))
    largest = float(np.max(np.abs(grad)))
    smallest = float(np.min(np.abs(grad[:n_theta])))
    assert np.isfinite(loss) and largest > 1e-3, f"degenerate check point: loss={loss}, max|grad|={largest}"
    # every angle must be live, or the comparison below is 0 == 0 for it and
    # proves nothing about that gate
    assert smallest > 1e-5, f"an angle is dead at the check point: min |grad| = {smallest:.1e}"
    assert worst < 1e-6, f"parameter-shift gradient disagrees with finite differences by {worst:.2e}"
    kinds = ["RZ", "RY"]
    per_kind = {k: float(np.max(np.abs((numeric - grad)[[i for i in range(n_theta) if i % 2 == kinds.index(k)]])))
                for k in kinds}
    print(f"parameter-shift vs finite differences over {len(params)} parameters: worst |diff| = {worst:.1e} "
          f"(RZ {per_kind['RZ']:.1e}, RY {per_kind['RY']:.1e}, readout "
          f"{float(np.max(np.abs((numeric - grad)[n_theta:]))):.1e}); max |grad| = {largest:.3f}")

    # 1b. Why the readout is the last qubit: with Z on qubit 0 - the ring's
    #     final target - the last layer's two rotations on qubit 0 are inert
    #     for every input, and the comparison above would pass them as
    #     0 == 0. Shown here so the reason stays checked, not just written.
    vqc._z_signs = 1.0 - 2.0 * _qubit_bits(vqc.n_qubits)[:, 0]
    _, grad_qubit0 = vqc._loss_and_gradient(params, encoded, y, pos_weight)
    vqc._z_signs = _readout_signs(vqc.n_qubits)
    dead = [((vqc.num_layers - 1) * vqc.n_qubits + 0) * 2 + kind for kind in (0, 1)]
    assert np.max(np.abs(grad_qubit0[dead])) < 1e-12, "expected a qubit-0 readout to leave the last layer's qubit-0 angles dead"
    print(f"readout on qubit 0 would leave the last layer's two qubit-0 angles dead (|grad| < 1e-12); "
          f"on the last qubit every angle is live (min |grad| = {smallest:.1e})")

    # 1c. The training loop end to end on the refactored gradient step.
    trained = fit_quantum_vqc(X, y, {"quantumVqc_epochs": 3, "quantumVqc_batchSize": 16})
    proba_vqc = trained.predict_proba(X)
    assert proba_vqc.shape == (len(X), 2) and np.allclose(proba_vqc.sum(axis=1), 1.0)
    print("VQC fits end to end and returns calibrated two-column probabilities")

    # 2. A shift rule with the wrong shift would pass nothing above; make sure
    #    the check itself has teeth by breaking it on purpose.
    broken = grad.copy()
    broken[0] *= 1.01
    assert np.max(np.abs(numeric - broken)) > 1e-6 or abs(grad[0]) < 1e-4, "the check cannot tell a 1% error"
    print("a 1% error in one angle's gradient is detected")

    # 3. The fidelity kernel is a kernel: symmetric, unit diagonal, PSD.
    states = QuantumFeatureMap(4, 2, 0.7).encode(feats)
    kernel = _quantum_kernel(states, states)
    assert np.allclose(kernel, kernel.T) and np.allclose(np.diag(kernel), 1.0)
    assert np.min(np.linalg.eigvalsh(kernel)) > -1e-9, "quantum kernel is not PSD"
    print(f"quantum kernel on {len(feats)} rows: symmetric, unit diagonal, smallest eigenvalue "
          f"{np.min(np.linalg.eigvalsh(kernel)):.1e}")

    # 4. The classical control: fits, gives calibrated two-column
    #    probabilities, learns a separable toy problem, survives pickling
    #    (the joblib artifact), and takes a tuned numeric gamma.
    #    Four columns, so the PCA to four features is a rotation and keeps the
    #    two the label depends on (on wider isotropic noise it would not).
    X_toy = rng.normal(size=(400, 4))
    y_toy = (X_toy[:, 0] * X_toy[:, 1] > 0).astype(int)       # XOR-like: not linearly separable
    control = fit_classical_svm(X_toy[:300], y_toy[:300])
    proba = control.predict_proba(X_toy[300:])
    assert proba.shape == (100, 2) and np.allclose(proba.sum(axis=1), 1.0)
    accuracy = float(np.mean(control.predict(X_toy[300:]) == y_toy[300:]))
    assert accuracy > 0.75, f"RBF control only {accuracy:.2f} accurate on a separable toy problem"
    again = pickle.loads(pickle.dumps(control))
    assert np.array_equal(again.predict_proba(X_toy[300:]), proba)
    tuned = fit_classical_svm(X_toy[:300], y_toy[:300],
                              params={"classicalSvm_gamma": 0.5, "classicalSvm_C": 10.0,
                                      "classicalSvm_maxTrainSamples": 200})
    assert tuned._svc.gamma == 0.5 and len(tuned._svc.support_) <= 200
    print(f"RBF control: {accuracy:.2f} accurate on the XOR-like toy holdout, pickle round-trip exact, "
          f"tuned gamma/C/sample cap applied")

    # 5. Both kernel rows and the VQC share one preprocessing: the same
    #    scaler + PCA reduce to the same width on the same rows.
    quantum = QuantumKernelClassifier(max_train_samples=200).fit(X_toy[:300], y_toy[:300])
    assert np.allclose(quantum._pca.components_, control._pca.components_)
    print("quantum kernel row and its classical control reduce features identically")

    _self_check_decision_ranking(rng, X_toy, y_toy, control, quantum, trained, X)
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):                              # small matrices: more BLAS threads only slow it down
        _self_check_planted()
    print("QuantumModels self-check OK")


# The correlations of the nine base-model columns of the lotto score table (26 Dec 2026), rounded: what the PCA of a
# real table works on, so the planted check below runs on real-like columns without a real table.
REAL_LIKE_CORRELATION = np.array([
    [1.00, 0.74, 0.74, 0.31, 0.24, 0.67, 0.00, 0.13, 0.33],
    [0.74, 1.00, 0.37, 0.16, 0.12, 0.73, -0.02, 0.06, 0.15],
    [0.74, 0.37, 1.00, 0.40, 0.27, 0.41, -0.04, 0.14, 0.37],
    [0.31, 0.16, 0.40, 1.00, 0.74, 0.56, 0.02, 0.06, 0.42],
    [0.24, 0.12, 0.27, 0.74, 1.00, 0.69, 0.02, 0.04, 0.39],
    [0.67, 0.73, 0.41, 0.56, 0.69, 1.00, 0.01, 0.07, 0.33],
    [0.00, -0.02, -0.04, 0.02, 0.02, 0.01, 1.00, -0.07, -0.09],
    [0.13, 0.06, 0.14, 0.06, 0.04, 0.07, -0.07, 1.00, 0.07],
    [0.33, 0.15, 0.37, 0.42, 0.39, 0.33, -0.09, 0.07, 1.00],
])
# the share of the planted column's own AUC (above 0.5) a row must recover, and what a blind one stays under
PLANTED_FOUND = 0.70
PLANTED_BLIND = 0.60


def planted_reading(fit, column, seed=0, days=140, numbers=45, drawn=6, strength=0.8):
    """
    A held-out reading of `fit(X, y)` on a real-like table whose winning numbers are drawn from one column's scores
    (2026-12-28): (the row's AUC, the column's own AUC). The columns stay as they are, only the outcomes are redrawn -
    shifting one column instead would put the signal where the PCA drops it. column None: nothing planted, the
    outcomes are fair and the second number is 0.5. The first 60% of the days are fitted, the rest is scored.
    """
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    values, vectors = np.linalg.eigh(REAL_LIKE_CORRELATION)
    X = rng.normal(size=(days, numbers, len(values))) @ (vectors * np.sqrt(np.clip(values, 0.0, None))).T
    signal = strength * X[..., column] if column is not None else np.zeros((days, numbers))
    top = np.argsort(-(signal + rng.gumbel(size=(days, numbers))), axis=1)[:, :drawn]
    y = np.zeros((days, numbers), dtype=int)
    np.put_along_axis(y, top, 1, axis=1)
    cut = int(days * 0.6)
    model = fit(X[:cut].reshape(-1, X.shape[2]), y[:cut].ravel())
    truth = roc_auc_score(y[cut:].ravel(), signal[cut:].ravel()) if column is not None else 0.5
    return float(roc_auc_score(y[cut:].ravel(), ranking_scores(model, X[cut:].reshape(-1, X.shape[2])))), float(truth)


def planted_recovery(fit, columns=(0, 4), seeds=(0, 1), **table):
    """The mean share of the planted column's AUC above 0.5 that `fit` recovers, over the columns and the seeds."""
    readings = [planted_reading(fit, column, seed, **table) for column in columns for seed in seeds]
    return float(np.mean([(found - 0.5) / (truth - 0.5) for found, truth in readings]))


def _self_check_planted():
    """
    The rows find a signal that is there and nothing where there is none (2026-12-28, "The kernel width" above): on
    a real-like table with the winning numbers drawn from one column's scores, both quantum rows and the RBF control
    at their DEFAULTS recover at least PLANTED_FOUND of it, and the widths served until then (1.0 and 2.0 for the
    kernel, 1.0 for the VQC, gamma 1.54 for the control) stay under PLANTED_BLIND. On fair outcomes every row reads
    about 0.5. bandwidth() tells the two apart without a plant.
    """
    # the VQC gets four epochs on fewer days, not the served 60: the width decides, not the training length
    short = {"quantumVqc_epochs": 4}
    rows = {
        "quantum kernel": (fit_quantum_kernel, {}, "quantumKernel_encodingScale", (1.0, 2.0), {}),
        "VQC": (fit_quantum_vqc, short, "quantumVqc_encodingScale", (1.0,), {"columns": (0,), "days": 100}),
        "RBF control": (fit_classical_svm, {}, "classicalSvm_gamma", (1.54,), {}),
    }
    for name, (fit, params, key, old_widths, table) in rows.items():
        found = planted_recovery(lambda X, y: fit(X, y, params), **table)
        assert found >= PLANTED_FOUND, f"{name}: the default width recovers {found:.2f} of a planted column"
        old = [planted_recovery(lambda X, y: fit(X, y, {**params, key: width}), **table) for width in old_widths]
        assert max(old) < PLANTED_BLIND, f"{name}: the check does not see a blind width: {old}"
        fair = float(np.mean([planted_reading(lambda X, y: fit(X, y, params), None, seed, days=table.get("days", 140))[0]
                              for seed in ((0, 1) if name == "VQC" else range(4))]))
        # 1,800-2,520 scored rows a table, 240-336 of them drawn: the mean of 2-4 AUCs has a standard error of 0.01
        assert abs(fair - 0.5) < 0.04, f"{name}: reads {fair:.3f} on fair outcomes"
        print(f"planted column: {name} recovers {found:.2f} of it at the default width, "
              + ", ".join(f"{share:.2f} at {width}" for share, width in zip(old, old_widths)) + f"; {fair:.3f} on fair outcomes")

    X = np.random.default_rng(2).normal(size=(900, 9))
    y = (np.arange(900) % 8 == 0).astype(int)
    for fit, key, default, wide in ((fit_quantum_kernel, "quantumKernel_encodingScale", ENCODING_SCALE_DEFAULT, 2.0),
                                    (fit_classical_svm, "classicalSvm_gamma", SVM_GAMMA_DEFAULT, 3.0)):
        now, old = fit(X, y).bandwidth(), fit(X, y, {key: wide}).bandwidth()
        assert now["width"] == default and old["width"] == wide, (now, old)
        assert now["median_kernel"] > 0.5 and old["median_kernel"] < 0.2, (key, now, old)
    assert abs(fit_classical_svm(X, y, {"classicalSvm_gamma": "scale"}).bandwidth()["width"] - 0.25) < 0.15
    print("bandwidth(): two rows overlap by more than 0.5 at the default widths, by less than 0.2 at the old ones")


def _self_check_decision_ranking(rng, X_toy, y_toy, control, quantum, vqc, X_vqc):
    """
    The kernel rows rank by their decision function (21 Dec 2026, see the
    section comment above _DecisionRankedSvm):
    - an artifact trained before then whose libsvm sigmoid is flat (every
      predict_proba exactly 0.5, as keno's quantum artifact of 20 Dec 2026)
      or inverted (as pick3's slot models) still ranks by its decision
      values through rank_numbers (Predictor.rankByModel's body), and its
      predict_proba keeps that order with the flag set; the old ranking by
      libsvm's predict_proba served the highest numbers / the argmin;
    - the own sigmoid: an informative slice gives the right slope, an
      inverted one is flagged and floored at the base rate in decision order;
    - new fits carry calibration_, predict_proba follows the decision order,
      predict() is decision > 0, the pickle round trip keeps all of it.
    """
    import pickle

    numbers = list(range(1, 101))
    X_day = X_toy[300:]                                      # 100 "numbers" of one day
    for name, probA in (("flat", 0.0), ("inverted", 0.5)):
        old = pickle.loads(pickle.dumps(control))
        feats = _reduce_features(old._scaler, old._pca, X_toy[:300], old.n_features)
        keep = _balanced_subsample_indices(y_toy[:300], old.max_train_samples, np.random.default_rng(old.random_state))
        old._svc = SVC(kernel="rbf", gamma=old.gamma, C=old.C, probability=True, class_weight="balanced",
                       random_state=old.random_state).fit(feats[keep], y_toy[:300][keep])
        old._svc._probA = np.array([probA])
        old._svc._probB = np.array([0.0])
        del old.calibration_                                 # pickled before 21 Dec 2026: no own calibration
        old = pickle.loads(pickle.dumps(old))
        decision = old.decision_function(X_day)
        by_decision = [numbers[i] for i in np.argsort(-decision, kind="stable")]
        libsvm = old._svc.predict_proba(_reduce_features(old._scaler, old._pca, X_day, old.n_features))[:, 1]
        old_ranking = [n for _, n in sorted(zip(libsvm, numbers), reverse=True)]
        if name == "flat":
            assert np.ptp(libsvm) < 1e-12 and old_ranking == numbers[::-1], "the flat artifact is not flat"
        else:
            assert old_ranking[0] == by_decision[-1], "the inverted artifact does not serve the SVM's argmin"
        probabilities, ranked = rank_numbers(old, X_day.tolist(), numbers)
        assert ranked == by_decision, f"{name} artifact: rank_numbers does not follow the decision function"
        assert [numbers[i] for i in np.argsort(-np.asarray(probabilities), kind="stable")] == by_decision, \
            f"{name} artifact: predict_proba does not keep the decision order"
        flags = old.calibration()
        assert flags["flat"] is (name == "flat") and flags["inverted"] is (name == "inverted"), flags
        assert np.array_equal(old.predict(X_day), np.where(decision > 0, 1, 0))
    print("an artifact with a flat or inverted libsvm sigmoid ranks by its decision function (the old ranking served "
          "the highest numbers / the SVM's argmin), predict_proba keeps that order and the flag is set")

    d = rng.normal(size=4000)
    y_sig = (rng.random(4000) < _sigmoid(2.0 * d - 1.0)).astype(int)
    good = _fit_decision_sigmoid(d, y_sig)
    assert abs(good["slope"] - 2.0) < 0.3 and abs(good["intercept"] + 1.0) < 0.3 and not good["inverted"], good
    bad = _fit_decision_sigmoid(d, 1 - y_sig)
    p_bad = _sigmoid(bad["slope"] * d + bad["intercept"])
    assert bad["inverted"] and bad["fitted_slope"] < -1.0 and bad["slope"] > 0, bad
    assert abs(float(np.mean(p_bad)) - float(np.mean(1 - y_sig))) < 0.01 and np.ptp(p_bad) < 1e-3, bad
    assert np.array_equal(np.argsort(p_bad, kind="stable"), np.argsort(d, kind="stable")), "the floor lost the decision order"
    print(f"own sigmoid: slope {good['slope']:.2f} / intercept {good['intercept']:.2f} for a true 2 / -1; an inverted "
          f"slice ({bad['fitted_slope']:.2f}) is flagged and served at the base rate in decision order")

    for model in (control, quantum):
        assert model.calibration_["source"] == "decision sigmoid" and model.calibration_["rows"] == 60, model.calibration_
        decision = model.decision_function(X_day)
        proba = model.predict_proba(X_day)[:, 1]
        assert np.array_equal(np.argsort(-proba, kind="stable"), np.argsort(-decision, kind="stable"))
        assert np.array_equal(model.rank_scores(X_day), decision)
        assert np.array_equal(model.predict(X_day), np.where(decision > 0, model.classes_[1], model.classes_[0]))
        again = pickle.loads(pickle.dumps(model))
        assert again.calibration_ == model.calibration_ and np.array_equal(again.predict_proba(X_day), model.predict_proba(X_day))
        assert not model._svc.probability
    assert not control.calibration_["inverted"] and control.calibration_["slope"] > 0.1, control.calibration_
    logit = vqc.rank_scores(X_vqc)
    assert np.allclose(_sigmoid(logit), vqc.predict_proba(X_vqc)[:, 1])
    print("new kernel fits: calibration_ on the newest 20% of the rows, predict_proba in decision order, predict = "
          "decision > 0, pickle exact; the VQC ranks by its own logit, which its probability is the sigmoid of")


if __name__ == "__main__":
    _self_check()
