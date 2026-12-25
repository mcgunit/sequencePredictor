import os, sys
import numpy as np
import xgboost as xgb

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))
src_dir = os.path.join(parent_dir, 'src')

if current_dir not in sys.path:
    sys.path.append(current_dir)
if src_dir not in sys.path:
    sys.path.append(src_dir)

from BoostingBase import (
    BoostingPredictorBase,
    PerPositionBoostingPredictor,
    MultiLabelBoostingPredictor,
    helpers,
)


class XGBoostBackend(BoostingPredictorBase):
    """XGBoost-specific classifier construction. All shared logic is in BoostingBase."""

    library_name = "XGBoost"

    def _make_classifier(self, num_classes):
        params = dict(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            min_child_weight=self.min_child_weight,
            reg_lambda=self.reg_lambda,
            # 1 by default: Backtester/HyperoptBoost already run many days (or
            # trials) across a process Pool, and letting each of those spawn
            # cpu_count() library threads oversubscribes the machine badly.
            # Callers running single-process raise this via setNumThreads.
            n_jobs=self.num_threads,
        )

        if num_classes > 2:
            params.update(objective="multi:softprob", num_class=num_classes, eval_metric="mlogloss")
        else:
            params.update(objective="binary:logistic", eval_metric="logloss")

        return xgb.XGBClassifier(**params)

    def _fit_classifier(self, model, X, y, sample_weight=None):
        """
        Fits, with min_child_weight capped at what the history can carry (13
        Oct 2026). Under multi:softprob every class starts at p = 1/K, so each
        training row adds 2 x (1/K) x (1 - 1/K) to a node's Hessian sum, and a
        leaf whose sum stays under min_child_weight gets weight 0: with fewer
        rows than min_child_weight / (subsample x that) every tree is a single
        zero leaf and predict_proba is exactly 1/K. Vikinglotto's served 8.49
        needed about 396 rows of its 262 (306 draws): its XGBoost row scored
        every number 1/48 and played [1, 45, 46, 47, 48] for weeks, and short
        histories (the meta-learner tables' oldest days) hit the same wall.
        The cap is half the root's expected Hessian sum, so a first split is
        always possible; it never binds on the long games (lotto, keno,
        euromillions, eurodreams live). Padding rows carry a tiny sample
        weight, so the weight sum - not the row count - is what counts.

        The binary objective has the same wall, lower down (2026-12-22): see
        binary_min_child_weight_cap. Until then the cap covered the multiclass
        rows only, and the multi-label row's classifiers were constants on the
        short games.
        """
        num_class = int(model.get_params().get("num_class") or 0)
        if num_class > 2:
            rows = float(np.sum(sample_weight)) if sample_weight is not None else float(len(y))
            cap = 0.5 * rows * float(self.subsample) * 2.0 * (1.0 / num_class) * (1.0 - 1.0 / num_class)
            if self.min_child_weight > cap:
                model.set_params(min_child_weight=cap)
        else:
            cap = binary_min_child_weight_cap(y, self.subsample, sample_weight)
            if cap is not None and self.min_child_weight > cap:
                model.set_params(min_child_weight=cap)
        model.fit(X, y, sample_weight=sample_weight)
        return model

    def _rounds_kept(self, model):
        return int(model.get_booster().num_boosted_rounds())


def binary_min_child_weight_cap(y, subsample=1.0, sample_weight=None):
    """
    The largest min_child_weight a binary:logistic fit on the labels `y` can carry (2026-12-22), None when `y` has
    one class (nothing to split for). The multi-label row fits one classifier per number on 0/1 indicators "number x
    was drawn L draws ago". A split on such an indicator leaves about rows x q rows in its smaller child - q the
    share of the rows that carry the label, which is also about the share that carry any one indicator - and the fit
    starts every row at p = q (xgboost estimates the intercept from the labels), so each row adds q(1 - q) to a
    node's Hessian sum. That child's sum is rows x subsample x q x q(1 - q): about 4 on vikinglotto's 304 rows (6 of
    48), about 6 on eurodreams. The tuner searched MinChildWeight 1-10 on every game and the served values were 5.33
    (vikinglotto) and 6.40 (eurodreams): 25 of vikinglotto's 48 classifiers and 5 of eurodreams' 40 could split on
    nothing and answered the number's base rate whatever the last draws were - and on a planted "last draw + 1" rule
    the row found 1.0-1.1 hits a draw where the same parameters with MinChildWeight 1 found 2.4-3.6. The gate could
    not see it: on a fair game a constant classifier scores as a fitted one.

    The cap is half that child's expected sum, as the multiclass cap is half the root's: a split on a single
    indicator stays possible. q is the label's own (a hot number has a larger Hessian per row), by weight when the
    rows carry weights. On what was served on 22 Dec 2026 it binds on vikinglotto (5.33 to about 1.8), eurodreams
    (6.40 to about 2.3) and lotto (9.98 to about 8.3, at its subsample 0.68), not on euromillions or keno; at the
    MinChildWeight 1.0 the tuner holds since that day it binds on histories under about 150 draws only (the oldest
    days of a backtest).
    """
    labels = np.asarray(y, dtype=float).ravel()
    if labels.size == 0:
        return None
    weights = np.ones(labels.size, dtype=float) if sample_weight is None else np.asarray(sample_weight, dtype=float).ravel()
    rows = float(np.sum(weights))
    if not rows > 0:
        return None
    q = float(np.sum(weights * (labels > 0))) / rows
    if not 0.0 < q < 1.0:
        return None
    return 0.5 * rows * float(subsample) * min(q, 1.0 - q) * q * (1.0 - q)


class XGBoostPredictor(XGBoostBackend, PerPositionBoostingPredictor):
    """
    XGBoost, one multiclass classifier per draw position.

    This is the original formulation and keeps its existing "XGBoost Model"
    row, so its tracked history stays continuous.
    """


class XGBoostMultiLabelPredictor(XGBoostBackend, MultiLabelBoostingPredictor):
    """
    XGBoost, one binary "is this number drawn" classifier per number.
    Tracked separately as "XGBoostMultiLabel Model" so the two formulations
    can be compared on identical data with the same library.
    """


# Backwards-compatible alias: the class was named after Keno back when it only
# ever ran there. Existing imports keep working.
XGBoostKenoPredictor = XGBoostPredictor


def _planted_history(draws=300, pool=48, size=6, keep=0.6, seed=7):
    """A vikinglotto-shaped history with a lag-1 rule: each number of a draw moves up by one with chance `keep`."""
    import random
    rng = random.Random(seed)
    history = [sorted(rng.sample(range(1, pool + 1), size))]
    for _ in range(draws - 1):
        nxt = {(n % pool) + 1 for n in history[-1] if rng.random() < keep}
        while len(nxt) < size:
            nxt.add(rng.randint(1, pool))
        history.append(sorted(nxt))
    return history


def _constant_classifiers(model, draws, last=80):
    """How many of the fitted multi-label classifiers give one output over the last `last` feature rows."""
    window = model.fit(draws)
    X, _ = model._prepare_data(draws, window)
    constant = 0
    for classifier in model.models:
        if isinstance(classifier, float) or float(np.ptp(classifier.predict_proba(X[-last:])[:, 1])) == 0.0:
            constant += 1
    return constant


def _self_check():
    """
    The binary cap (2026-12-22), on a 300-draw history with a planted lag-1 rule:  python3 -m src.XGBoost
    For values the tuner's range allowed until then (MinChildWeight 1-10, Subsample 0.5-1.0) no classifier of the
    multi-label row is constant over the last 80 feature rows - and the same fits without the cap (the control: the
    backend's fit before 2026-12-22) are, so this check fails on that code.
    """
    class Uncapped(XGBoostMultiLabelPredictor):
        def _fit_classifier(self, model, X, y, sample_weight=None):
            return BoostingPredictorBase._fit_classifier(self, model, X, y, sample_weight)

    def row(cls, min_child_weight, subsample, window=1):
        model = cls()
        model.setMinChildWeight(min_child_weight)
        model.setSubsample(subsample)
        model.setPreviousDraws(window)
        model.setMaxDepth(3)
        model.setEstimators(20)
        model.setLearningRate(0.1)
        return model

    # 1. the cap itself: half the smaller child's expected Hessian sum for a split on one indicator
    y = np.array([1] * 38 + [0] * 266)                      # vikinglotto: 304 rows, a number drawn in 1 of 8
    q = 38 / 304
    cap = binary_min_child_weight_cap(y)
    assert abs(cap - 0.5 * 304 * q * q * (1 - q)) < 1e-9 and 2.0 < cap < 2.2, cap
    assert abs(binary_min_child_weight_cap(y, subsample=0.5) - cap / 2) < 1e-9, "the subsampled rows are what a tree sees"
    assert abs(binary_min_child_weight_cap(1 - y) - cap) < 1e-9, "the smaller child is the rarer side, whichever label it is"
    weights = np.array([2.0] * 38 + [1.0] * 266)            # by weight: 76 of 342
    qw = 76 / 342
    assert abs(binary_min_child_weight_cap(y, sample_weight=weights) - 0.5 * 342 * qw * qw * (1 - qw)) < 1e-9, \
        "the weight sum counts, as in the multiclass cap"
    hot = np.array([1] * 76 + [0] * 228)
    assert binary_min_child_weight_cap(hot) > 2 * cap, "q is the label's own: a hot number carries more per row"
    assert binary_min_child_weight_cap(np.zeros(50)) is None and binary_min_child_weight_cap(np.ones(50)) is None \
        and binary_min_child_weight_cap([]) is None, "one class: nothing to cap"

    # 2. the planted history: constant classifiers without the cap, none with it
    draws = _planted_history()
    for min_child_weight, subsample, window in ((10.0, 1.0, 1), (5.33, 1.0, 11), (5.33, 0.5, 1), (3.0, 0.5, 1), (10.0, 0.5, 5)):
        before = _constant_classifiers(row(Uncapped, min_child_weight, subsample, window), draws)
        after = _constant_classifiers(row(XGBoostMultiLabelPredictor, min_child_weight, subsample, window), draws)
        assert before > 0, f"the control: without the cap MinChildWeight {min_child_weight} at subsample {subsample} leaves constants ({before})"
        assert after == 0, f"MinChildWeight {min_child_weight}, subsample {subsample}, window {window}: {after} of 48 classifiers are constant"
    # the old range end to end (2026-12-23): Subsample 0.5, 0.75 and 1.0, MinChildWeight below, around and above the
    # caps (about 1.0, 1.6 and 2.1 for a number drawn in 1 of 8) - above a label's cap every value is the same fit
    for min_child_weight in (1.0, 1.5, 2.0, 3.0, 10.0):
        for subsample in (0.5, 0.75, 1.0):
            after = _constant_classifiers(row(XGBoostMultiLabelPredictor, min_child_weight, subsample), draws)
            assert after == 0, f"MinChildWeight {min_child_weight}, subsample {subsample}: {after} of 48 classifiers are constant"
    # a value the history carries is left alone
    model = row(XGBoostMultiLabelPredictor, 1.0, 1.0)
    classifier = model._fit_classifier(model._make_classifier(2), np.zeros((304, 2)) + np.arange(304)[:, None] % 2, y)
    assert classifier.get_params()["min_child_weight"] == 1.0, classifier.get_params()["min_child_weight"]
    model = row(XGBoostMultiLabelPredictor, 10.0, 1.0)
    classifier = model._fit_classifier(model._make_classifier(2), np.zeros((304, 2)) + np.arange(304)[:, None] % 2, y)
    assert abs(classifier.get_params()["min_child_weight"] - cap) < 1e-9, classifier.get_params()["min_child_weight"]

    # 3. what it is for: fitted on the first 220 draws, the rule is found on the next 80 at the range's old maximum
    def hits(cls):
        model = row(cls, 10.0, 1.0)
        window = model.fit(draws[:220])
        total = 0
        for day in range(220, 300):
            ticket, _ = model._predict(draws[:day], window)
            total += len(set(ticket) & set(draws[day]))
        return total / 80.0
    capped, uncapped = hits(XGBoostMultiLabelPredictor), hits(Uncapped)
    assert capped > uncapped + 1.0 and capped > 2.0, (capped, uncapped)

    # 4. the multiclass cap is as it was (13 Oct 2026)
    per_position = XGBoostPredictor()
    per_position.setMinChildWeight(8.49)
    multiclass = per_position._make_classifier(48)
    X = np.arange(262 * 6, dtype=float).reshape(262, 6)
    per_position._fit_classifier(multiclass, X, np.arange(262) % 48, sample_weight=np.ones(262))
    assert abs(multiclass.get_params()["min_child_weight"] - 0.5 * 262 * 2 * (1 / 48) * (47 / 48)) < 1e-9

    # 5. the memorise fit side by side (25 Dec 2026): the padded classes, depth 8 and no L2 of the memorise row, the
    #    same six models to the byte, and they do know their draws
    fits = []
    for width in (1, 3):
        model = row(XGBoostPredictor, 0.0, 1.0, window=5)
        for setter, value in (("setMaxDepth", 8), ("setEstimators", 40), ("setLearningRate", 0.3), ("setRegLambda", 0.0), ("setParallelFits", width)):
            getattr(model, setter)(value)
        history = draws[:120]
        window = model.fit(history, unique_labels=list(range(1, 51)))        # 49 and 50 never occur
        model._fit_cache["main"] = (history, window, model._fit_snapshot())
        fits.append(([bytes(c.get_booster().save_raw("ubj")) for c in model.models], model._predict(history, window), model.training_check()))
    assert fits[0] == fits[1], "side by side gave other models than one after the other"
    assert fits[0][2]["ok"] is True and fits[0][2]["rounds"] == fits[0][2]["asked"] == 40, fits[0][2]

    print(f"XGBoost self-check OK: the binary objective's min_child_weight is capped at half the smaller child's "
          f"expected Hessian sum for a split on one indicator ({cap:.2f} on 304 rows of a 6-of-48 game, by weight "
          f"when the rows carry weights, per label); on a 300-draw planted lag-1 history no multi-label classifier "
          f"is constant over the last 80 feature rows for MinChildWeight up to 10 and Subsample down to 0.5, where "
          f"the uncapped fit leaves constants; the rule is found at MinChildWeight 10 ({capped:.2f} hits a draw "
          f"against {uncapped:.2f} uncapped); the multiclass cap is unchanged; the memorise fits "
          f"side by side are the same models to the byte and give back {fits[0][2]['accuracy']:.0%} of their training draws")


if __name__ == "__main__":
    if "--demo" not in sys.argv:
        _self_check()
        sys.exit(0)
    print("Trying XGBoost")

    name = 'vikinglotto'
    generateSubsets = [6, 7] if "keno" in name else []
    specialColumnCount = {"euromillions": 2, "eurodreams": 1, "vikinglotto": 1}.get(name, 0)
    skipLastColumns = 1 if name == "lotto" else 0

    path = os.getcwd()
    dataPath = os.path.join(os.path.abspath(os.path.join(path, os.pardir)), "test", "trainingData", name)

    for label, model in [("per-position", XGBoostPredictor()), ("multi-label", XGBoostMultiLabelPredictor())]:
        model.setDataPath(dataPath)
        model.setSortedPrediction(not ("pick3" in name))
        model.setNumThreads(4)

        predicted_numbers, subsets = helpers.run_model_with_special_column(
            model, generateSubsets=generateSubsets,
            skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)

        print(f"{label}: {predicted_numbers}  subsets={subsets}")
