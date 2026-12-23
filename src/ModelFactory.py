from src.Markov import Markov
from src.MarkovMonteCarlo import MarkovMonteCarlo
from src.MarkovBayesian import MarkovBayesian
from src.MarkovBayesianEnhanched import MarkovBayesianEnhanced
from src.PoissonMonteCarlo import PoissonMonteCarlo, window_from, WINDOW_KEY, DEFAULT_RECENT_DRAWS
from src.PoissonMarkov import PoissonMarkov
from src.LaplaceMonteCarlo import LaplaceMonteCarlo
from src.XGBoost import XGBoostPredictor
from src.BoostingBase import apply_boosting_params
from src.ChronosModel import ChronosModel
from src.TimesFmModel import TimesFmModel
from src.MarketModels import MARKET_MODEL_NAMES, MARKET_DEFAULTS, build_market_models
from src.Helpers import is_market_game

# Ordered list of base-model display names fed into the meta-learner -
# HybridStatisticalModel is deliberately excluded: it's itself a vote-based
# ensemble of several of these models, so feeding it in too would be circular.
# The order here fixes the feature-vector column order persisted alongside
# the meta-learner, so Predictor.py must build vectors in this same order.
#
# XGBoost Model is appended last, deliberately: every meta-learner artifact
# stores its own feature_names and Predictor.py builds vectors from THAT list
# (skipping names it can't score), so an artifact trained before this change
# keeps working untouched - it simply never asks for the boosting feature.
# Appending rather than inserting also keeps the column order of every
# existing feature stable, so an old and a new artifact stay directly
# comparable. Re-run TrainMetaLearner.py to actually pick the new feature up.
BASE_MODEL_NAMES = [
    "Markov Model",
    "MarkovMonteCarlo Model",
    "MarkovBayesian Model",
    "MarkovBayesianEnhanched Model",
    "PoissonMonteCarlo Model",
    "PoissonMarkov Model",
    "LaplaceMonteCarlo Model",
    "XGBoost Model",
    "Chronos Model",
    "TimesFM Model",
    # The market rows (README roadmap item 4, M3 - src/MarketModels.py): built
    # for the market games only (build_models(..., game=)), appended last for
    # the same reason as the rows above, so no lottery artifact's column order
    # moves. GARCH first: it is the reference the Regime HMM row and its two
    # ablations are judged against.
    *MARKET_MODEL_NAMES,
]

# The foundation models (README roadmap item 5) are the only base models that
# are not always available: they need their own library directory, which a
# machine may not have, and their weights in that machine's local Hugging
# Face cache (18 Dec 2026: the worker never downloads them, see
# src/FoundationModel.py). They are also the only ones that cannot be run inside
# the Backtester's forked pool - see prepare_foundation_scores below, which
# every caller that collects a table must invoke. Chronos-2 is a feature by
# default; TimesFM-3 costs ~2.8 GB against Chronos's ~0.8 GB for a second
# reading of the same kind of signal, so it is opt-in per game.
FOUNDATION_MODELS = (
    ("Chronos Model", ChronosModel, "useChronosFeature", True),
    ("TimesFM Model", TimesFmModel, "useTimesFmFeature", False),
)

# Models with no per-position modeling of their own - excluded for the
# positional games (Pick3, Joker+: the draw is an ordered digit sequence, see
# Helpers.is_positional_game), matching HyperoptStatistics.py's
# DISABLED_FOR_PICK3 / Predictor.py's is_positional_game guards. The old
# name is kept as an alias so existing imports keep working.
DISABLED_FOR_POSITIONAL = {"MarkovBayesian Model", "MarkovBayesianEnhanched Model", "PoissonMarkov Model"}
DISABLED_FOR_PICK3 = DISABLED_FOR_POSITIONAL


# What a base row is built with for a key bestParams_<game>.json does not hold (decision 2026-12-23): ONE table, read
# by build_models below, by Predictor.py (its template of statisticalMethod starts from it) and by src/Backtester.py.
# Until then each of the three had its own literals, and they differed from what the tuner scores: a missing
# markovBayesianEnhancedMinOccurences was served at 19 - a frequency-only row since 21 Dec 2026 - while the gate's
# "default" reference and the search hold it at 0. The values are HyperoptStatistics.SERVED_DEFAULTS, which carries the
# settings the default search fixes (its FIXED_PARAMS); the self-check below holds the two against each other, so a
# value that is fixed there and not here fails. What the file holds (a tuned value, a manual override) always wins:
# with_defaults.
STATISTICAL_DEFAULTS = {
    "markovSoftMaxTemperature": 0.10002049510925136,
    "markovMinOccurences": 1,
    "markovAlpha": 0.20682688936213361,
    "markovRecencyWeight": 1.0,
    "markovRecencyMode": "constant",
    "markovPairDecayFactor": 0.34980042438509473,
    "markovSmoothingFactor": 0.6342058116675424,
    "markovSubsetSelectionMode": "softmax",
    "markovBlendMode": "linear",
    "markovOrder": 1,
    "markovPairScoringWeight": 0.0,
    "markovTransitionMode": "column",
    "markovMcSoftMaxTemperature": 0.1,
    "markovMcMinOccurences": 1,
    "markovMcAlpha": 0.2,
    "markovMcRecencyWeight": 1.0,
    "markovMcRecencyMode": "constant",
    "markovMcPairDecayFactor": 0.3,
    "markovMcSmoothingFactor": 0.6,
    "markovMcOrder": 1,
    "markovMcNumSimulations": 1000,
    "markovBayesianSoftMaxTemperature": 0.24235148017270242,
    "markovBayesianMinOccurences": 0,
    "markovBayesianAlpha": 0.1452615422969012,
    "markovBayesianEnhancedSoftMaxTemperature": 0.4244268734953605,
    "markovBayesianEnhancedAlpha": 0.4015984866176651,
    "markovBayesianEnhancedMinOccurences": 0,
    "poissonMonteCarloNumberOfSimulations": 600,
    "poissonMonteCarloWeightFactor": 1.0,
    WINDOW_KEY: DEFAULT_RECENT_DRAWS,
    "poissonMarkovWeight": 0.48068822894893704,
    "poissonMarkovNumberOfSimulations": 100,
    "laplaceMonteCarloNumberOfSimulations": 900,
    "hybridStatisticalModelSoftMaxTemperature": 0.918188590362822,
    "hybridStatisticalModelAlpha": 0.7874157368729954,
    "hybridStatisticalModelMinOcurrences": 1,
    "hybridStatisticalModelNumberOfSimulations": 900,
}
# The market rows' knobs that the default search fixes at another value than MarketModels.MARKET_DEFAULTS has (the
# expanding window, three features): a game without these keys is served what the tuner scores. The other market knobs
# fall back to MARKET_DEFAULTS inside build_market_models.
MARKET_FIXED_DEFAULTS = {"regimeHmmFeatures": "returns", "regimeHmmWindow": 1500}


def with_defaults(bestParams):
    """bestParams over the served defaults: the file's own values (tuned, or a manual override) win."""
    return {**STATISTICAL_DEFAULTS, **MARKET_FIXED_DEFAULTS, **(bestParams or {})}


def build_models(dataPath, bestParams, is_positional=False, is_pick3=None, game=None):
    """
    Instantiates the 7 base models configured with this game's already-tuned
    hyperopt params (bestParams_<game>.json), mirroring how Predictor.py's
    statisticalMethod() and Backtester.py's own __main__ configure the same
    models. A param the file does not hold falls back to STATISTICAL_DEFAULTS,
    the table Predictor.py's template starts from too. Shared by
    TrainMetaLearner.py and HyperoptStatistics.py's Keno subset-tuning
    objective, so both build these models identically instead of drifting
    apart over time.

    is_positional: True for a positional game (Pick3, Joker+ - see
    Helpers.is_positional_game): every model keeps the digits in drawn order
    (sorted False, duplicates allowed), Markov uses pair scoring, and the
    DISABLED_FOR_POSITIONAL models (no per-position modeling) are left out.
    is_pick3 is the historical name of the same flag, still accepted so
    callers written before Joker+ existed (TrainMetaLearner.py,
    HyperoptQuantum.py, HyperoptStatistics.py) keep working unchanged.

    game: the game's name; for a market game (crypto, shares) the market rows
    of src/MarketModels.py - GARCH, Regime HMM and its two ablations - are
    added, configured from the same bestParams (garch*/regimeHmm* keys). They
    read the returns file next to the game files, so a control history built
    by src/ControlHistories.py runs them too. Without a game name no market
    row is built, whatever the folder is called.
    """
    if is_pick3 is not None:
        is_positional = bool(is_pick3)
    is_positional = bool(is_positional)
    params = with_defaults(bestParams)

    models = {}

    markov = Markov()
    markov.setDataPath(dataPath)
    markov.setSoftMAxTemperature(params["markovSoftMaxTemperature"])
    markov.setMinOccurrences(params["markovMinOccurences"])
    markov.setAlpha(params["markovAlpha"])
    markov.setRecencyWeight(params["markovRecencyWeight"])
    markov.setRecencyMode(params["markovRecencyMode"])
    markov.setPairDecayFactor(params["markovPairDecayFactor"])
    markov.setSmoothingFactor(params["markovSmoothingFactor"])
    markov.setSubsetSelectionMode(params["markovSubsetSelectionMode"])
    markov.setBlendMode(params["markovBlendMode"])
    markov.setMarkovOrder(params["markovOrder"])
    markov.setTransitionMode(params["markovTransitionMode"])
    markov.setSortedPrediction(not is_positional)
    markov.setUsePairScoring(is_positional)
    markov.setPairScoringWeight(params["markovPairScoringWeight"])
    models["Markov Model"] = markov

    markovMcBase = Markov()
    markovMcBase.setDataPath(dataPath)
    markovMcBase.setSoftMAxTemperature(params["markovMcSoftMaxTemperature"])
    markovMcBase.setMinOccurrences(params["markovMcMinOccurences"])
    markovMcBase.setAlpha(params["markovMcAlpha"])
    markovMcBase.setRecencyWeight(params["markovMcRecencyWeight"])
    markovMcBase.setRecencyMode(params["markovMcRecencyMode"])
    markovMcBase.setPairDecayFactor(params["markovMcPairDecayFactor"])
    markovMcBase.setSmoothingFactor(params["markovMcSmoothingFactor"])
    markovMcBase.setMarkovOrder(params["markovMcOrder"])
    markovMcBase.setSortedPrediction(not is_positional)
    markovMonteCarlo = MarkovMonteCarlo(markovMcBase)
    markovMonteCarlo.setNumOfSimulations(params["markovMcNumSimulations"])
    models["MarkovMonteCarlo Model"] = markovMonteCarlo

    if not is_positional:
        markovBayesian = MarkovBayesian()
        markovBayesian.setDataPath(dataPath)
        markovBayesian.setSoftMAxTemperature(params["markovBayesianSoftMaxTemperature"])
        markovBayesian.setAlpha(params["markovBayesianAlpha"])
        markovBayesian.setMinOccurrences(params["markovBayesianMinOccurences"])
        markovBayesian.setSortedPrediction(True)
        models["MarkovBayesian Model"] = markovBayesian

        markovBayesianEnhanced = MarkovBayesianEnhanced()
        markovBayesianEnhanced.setDataPath(dataPath)
        markovBayesianEnhanced.setSoftMAxTemperature(params["markovBayesianEnhancedSoftMaxTemperature"])
        markovBayesianEnhanced.setAlpha(params["markovBayesianEnhancedAlpha"])
        markovBayesianEnhanced.setMinOccurrences(params["markovBayesianEnhancedMinOccurences"])
        markovBayesianEnhanced.setSortedPrediction(True)
        models["MarkovBayesianEnhanched Model"] = markovBayesianEnhanced

    poissonMonteCarlo = PoissonMonteCarlo()
    poissonMonteCarlo.setDataPath(dataPath)
    poissonMonteCarlo.setNumOfSimulations(params["poissonMonteCarloNumberOfSimulations"])
    poissonMonteCarlo.setWeightFactor(params["poissonMonteCarloWeightFactor"])
    poissonMonteCarlo.setRecentDraws(window_from(params))   # the row's one window key (2026-12-23)
    poissonMonteCarlo.setSortedPrediction(not is_positional)
    models["PoissonMonteCarlo Model"] = poissonMonteCarlo

    if not is_positional:
        poissonMarkovWeight = params["poissonMarkovWeight"]
        poissonMarkov = PoissonMarkov()
        poissonMarkov.setDataPath(dataPath)
        poissonMarkov.setWeights(poisson_weight=poissonMarkovWeight, markov_weight=1 - poissonMarkovWeight)
        poissonMarkov.setNumberOfSimulations(params["poissonMarkovNumberOfSimulations"])
        poissonMarkov.setSortedPrediction(True)
        models["PoissonMarkov Model"] = poissonMarkov

    laplaceMonteCarlo = LaplaceMonteCarlo()
    laplaceMonteCarlo.setDataPath(dataPath)
    laplaceMonteCarlo.setNumOfSimulations(params["laplaceMonteCarloNumberOfSimulations"])
    laplaceMonteCarlo.setSortedPrediction(not is_positional)
    models["LaplaceMonteCarlo Model"] = laplaceMonteCarlo

    # Gradient boosting as a meta-learner feature: a boosted-tree score is a
    # genuinely different signal from the Markov/Poisson family, which is the
    # whole point of stacking. Same tuned xgBoost* params Predictor.py's
    # boostingMethod reads, so the feature the meta-learner is trained on is
    # the same one it gets served at prediction time.
    #
    # Note the cost: unlike the models above (whose "fit" is a frequency or
    # transition count), every XGBoost score is a real training run, so a
    # backtest collecting scores over N days trains N times. src/XGBoost.py
    # caches its fit per (data slice, hyperparameters) so run() and
    # score_numbers() on the same day don't train twice, and threads stay at 1
    # because Backtester already parallelises across days.
    xgboost = XGBoostPredictor()
    xgboost.setDataPath(dataPath)
    apply_boosting_params(xgboost, bestParams, "xgBoost")
    xgboost.setSortedPrediction(not is_positional)
    xgboost.setNumThreads(1)
    xgboost.setSaveModels(False)
    models["XGBoost Model"] = xgboost

    # Foundation models as meta-learner features: a zero-shot per-position
    # distribution from a model that has never seen a lottery is a genuinely
    # different signal from the Markov/Poisson family and from boosting -
    # which is the whole point of stacking. Appended last for the same reason
    # XGBoost was: existing artifacts store their own feature_names and never
    # ask for a column they were not trained with, so every older artifact
    # keeps working and the column order of every existing feature is stable.
    # Re-run TrainMetaLearner.py to actually pick the new feature up.
    for name, cls, flag, default in FOUNDATION_MODELS:
        if not bestParams.get(flag, default) or not cls.installed():
            continue
        model = cls()
        model.setDataPath(dataPath)
        model.setSortedPrediction(not is_positional)
        model.setRecentDraws(bestParams.get("foundationContext", 512))
        models[name] = model

    if game and is_market_game(game):
        models.update(build_market_models(dataPath, params))

    return models


def expected_model_names(dataPath, bestParams, is_positional=False, is_pick3=None, game=None):
    """
    The names build_models() will produce here, without constructing
    anything. A cached score table is only reusable if it was collected from
    the same SET of base models, and the callers check that before deciding
    whether to collect - so this has to answer before the models exist.
    `python3 -m src.ModelFactory` pins it against build_models().
    """
    if is_pick3 is not None:
        is_positional = bool(is_pick3)
    names = [name for name in BASE_MODEL_NAMES
             if not (is_positional and name in DISABLED_FOR_POSITIONAL)
             and name not in {n for n, _, _, _ in FOUNDATION_MODELS}
             and name not in MARKET_MODEL_NAMES]
    for name, cls, flag, default in FOUNDATION_MODELS:
        if bestParams.get(flag, default) and cls.installed():
            names.append(name)
    if game and is_market_game(game):
        names.extend(MARKET_MODEL_NAMES)
    return names


def prepare_foundation_scores(models, start_index, total_rows, skipLastColumns=0,
                              specialColumnCount=0, label=""):
    """
    Forecast every day the backtest will ask for, here, in this process, and
    then put each foundation model into cache-only mode.

    src/Backtester.py forks its pool and shares the model objects
    copy-on-write. A forked child must not talk to the parent's worker (two
    conversations in one pipe) and must not start its own (fifteen children x
    0.8-2.8 GB is how a 16 GB box dies), so the parent does the work up front
    - one warm worker, 0.2 to 6 s per day - and the children then read an
    inherited dictionary. Returns {model name: days forecast}.

    The keys mirror exactly what Backtester._backtest_day asks for: the main
    (or positional) call with the special column(s) dropped, plus the
    special-only call for the games that have one.
    """
    foundation = {name: model for name, model in models.items()
                  if getattr(model, "IS_FOUNDATION_MODEL", False)}
    if not foundation:
        return {}

    mainSkip = specialColumnCount if specialColumnCount > 0 else skipLastColumns
    keys = []
    for index in range(start_index, total_rows):
        skipRows = total_rows - index
        keys.append((skipRows, mainSkip, 0))
        if specialColumnCount > 0:
            keys.append((skipRows, 0, specialColumnCount))

    done = {}
    for name, model in foundation.items():
        print(f"{label}{name}: forecasting {len(keys)} day-slices before the backtest forks...")
        done[name] = model.precompute(keys, label=f"{label}{name}")
        if done[name] == 0:
            print(f"{label}{name}: no forecast succeeded - the column will be all zeros "
                  f"(are the libraries and the weights of {name} on this machine? "
                  f"see docs/models.md 'Foundation models')")
    return done


if __name__ == "__main__":
    # expected_model_names() duplicates build_models()'s inclusion rules, and
    # a drift between them would silently reuse a score table collected from
    # a different set of base models. This is the check that they agree.
    #
    #   python3 -m src.ModelFactory
    import itertools
    import os

    dataPath = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "data", "trainingData", "lotto")
    cases = [dict(pair) for pair in itertools.product(
        [("useChronosFeature", True), ("useChronosFeature", False)],
        [("useTimesFmFeature", True), ("useTimesFmFeature", False)])]
    failures = 0
    # (positional flag, game name): the market games add the four market rows,
    # the folder name alone never does
    configurations = [(False, None), (True, None), (True, "pick3"), (True, "crypto"), (True, "shares")]
    for is_positional, game in configurations:
        for params in cases:
            built = list(build_models(dataPath, params, is_positional=is_positional, game=game).keys())
            expected = expected_model_names(dataPath, params, is_positional=is_positional, game=game)
            if built != expected:
                failures += 1
                print(f"MISMATCH positional={is_positional} game={game} {params}\n  built    {built}\n  expected {expected}")
            if game in ("crypto", "shares") and built[-4:] != MARKET_MODEL_NAMES:
                failures += 1
                print(f"the market rows must come last for {game}: {built}")
            if game not in ("crypto", "shares") and any(name in MARKET_MODEL_NAMES for name in built):
                failures += 1
                print(f"a market row was built for {game}: {built}")
    # A key the file does not hold (2026-12-23): what is served equals what HyperoptStatistics.py scores as the row's
    # default - which carries the settings its default search fixes - and a value the file does hold always wins.
    import HyperoptStatistics as tuner
    served = {**STATISTICAL_DEFAULTS, **MARKET_FIXED_DEFAULTS}
    wrong = {key: (value, tuner.SERVED_DEFAULTS.get(key)) for key, value in served.items() if tuner.SERVED_DEFAULTS.get(key) != value}
    market = {key: value for key, value in with_defaults({}).items() if key in MARKET_DEFAULTS}
    wrong.update({key: (value, tuner.SERVED_DEFAULTS[key]) for key, value in {**MARKET_DEFAULTS, **market}.items() if tuner.SERVED_DEFAULTS[key] != value})
    # every setting the search fixes has its default here: a statistical one in the table, a market one in one of the two,
    # a keno sub-selection temperature where Predictor.py reads it
    wrong.update({key: ("no default", None) for key in tuner.FIXED_PARAMS
                  if key not in served and key not in MARKET_DEFAULTS and not key.endswith("SubsetTemperature")})
    if wrong:
        failures += 1
        print(f"served defaults differ from what the tuner scores (served, scored): {wrong}")
    plain = build_models(dataPath, {}, game="cryptomonth", is_positional=True)
    own = build_models(dataPath, {"markovMinOccurences": 4, WINDOW_KEY: 37, "markovBayesianEnhancedMinOccurences": 19, "xgBoostMaxdepth": 7}, game="lotto")
    seen = {
        "window without the key": (plain["PoissonMonteCarlo Model"].recent_draws, 100),
        "window from the key": (own["PoissonMonteCarlo Model"].recent_draws, 37),
        "minimum without the key": (plain["Markov Model"].min_occurrences, 1),
        "minimum from the key": (own["Markov Model"].min_occurrences, 4),
        "enhanced minimum from the key": (own["MarkovBayesianEnhanched Model"].min_occurrences, 19),
        "blend mode without the key": (own["Markov Model"].blend_mode, "linear"),
        "boosting depth from the key": (own["XGBoost Model"].max_depth, 7),
        "boosting trees without the key": (own["XGBoost Model"].n_estimators, 200),
        "regime window without the key": (plain["Regime HMM Model"].window, 1500),
    }
    for what, (got, want) in seen.items():
        if got != want:
            failures += 1
            print(f"{what}: {got} instead of {want}")
    total = len(configurations) * len(cases)
    print(f"{max(0, total - failures)}/{total} configurations agree"
          + ("; served defaults OK" if not failures else " - see the lines above"))
    raise SystemExit(1 if failures else 0)
