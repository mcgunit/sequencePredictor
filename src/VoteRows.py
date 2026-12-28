"""
Who votes in the positional vote rows, and who still counts in a weighted
vote (25 Oct 2026).

POSITIONAL_VOTE_DEFAULT_ROWS lived in Predictor.py, where only the
WeightedEnsemble Model read it. The RL Position Model (src/RLPositionModel.py)
promised "the WeightedEnsemble recipe" for its ticket but voted over every
other row - the stuck deep-learning tickets, the constant OrderStatistics
Baseline, three near-identical Regime HMM rows and the aggregates - and fed
the same rows to its sizing features (upShare, consensus). The constant lives
here so the model itself, and with it HyperoptRLTicket.py, which runs the
model directly, votes over the same rows as the served vote: importing
Predictor from src/ is not an option.

effective_members() answers "is this weighted vote an ensemble at all": a
member whose weight is STRICTLY greater than the others' together outvotes
them on every slot (and every number) they disagree on, so the vote is that
member's ticket under the ensemble's name - pick3's SubsetEnsemble Model
(LaplaceMonteCarlo + Markov) served Markov's ticket on 35 of 35 days, the
eurodreams one (LSTM Base + LaplaceMonteCarlo) Laplace's. At exact equality
the tie-break still decides, so that is not a copy. The vote weights are
modelScores min-max mapped to [1, 2] (Helpers._build_model_weight_lookup), so
in practice only a two-member weighted subset can collapse - on the market
games also a trio holding XGBoost and LightGBM, which vote with half their
weight each there (below).

Two market rules live here too (25 Oct 2026), so every place that
votes or scores a market vote applies them alike: XGBoost and LightGBM count
as one voter (MARKET_SHARED_VOTE_ROWS, positional_vote), and the
SubsetEnsemble Model weighs its members by HyperoptEnsemble's own per-row
scores (SUBSET_WEIGHTS_KEY, subset_vote_scores).

The set games' vote (decided 2026-12-22, second audit) lives here too, so
Predictor.py and HyperoptEnsemble.py read the same things: who never votes
(VOTE_EXCLUDED_ROWS), what a member votes with (vote_ranks: its own ranking
of the whole range, read from the scores the row left), what the vote is
weighted with (weight_scores: an out-of-sample score or nothing) and the
stamp that says a day's rows were made under the current methods
(METHODS_SINCE, stamp_methods, made_under_current_methods). And for every
game: which members of a selection vote on a day some of them did not run
(present_members).

    python3 -m src.VoteRows         # self-check
"""

import math

try:
    from src.Helpers import Helpers, is_market_game, is_positional_game
    from src.RowVariants import SCORES_KEY, SAMPLED
except ImportError:  # imported from inside src/
    from Helpers import Helpers, is_market_game, is_positional_game
    from RowVariants import SCORES_KEY, SAMPLED

helpers = Helpers()

# The yardstick never votes (decided 2026-12-22): the OrderStatistics Baseline is what every row is measured
# against. On the set games Predictor.addWeightedEnsemblePrediction took every row of the day, the baseline with
# them; on the markets it was a SubsetEnsemble candidate. Leaving it out changes about 1 number in 20 of the keno
# vote on its own - the driver was the membership vote (Helpers.count_vote_scores) - but a vote that holds its own
# yardstick cannot be measured against it.
VOTE_EXCLUDED_ROWS = frozenset({"OrderStatistics Baseline"})

# The methods stamp (decided 2026-12-22). Both vote rows of a day carry METHODS_KEY = METHODS_SINCE: the day's rows
# were made by code that holds the methods of that date - the statistical rows' rewrite of 21-22 Dec 2026 and the
# vote on scores. A day file without it (or with an earlier date) holds tickets of the methods before: a selection
# made on those says nothing about the rows as they are now, so HyperoptEnsemble.py never scores such a day and
# serves the plain vote until the stamped days are METHODS_MIN_COVERAGE of its window - that is, until the day
# files are rebuilt (Predictor.py -r writes the stamp like a live run) or the window has filled with new days.
# A later change of method that makes the stored tickets stale again: move the date. Moved on 2026-12-28 (the third
# audit's fixes: the boosting ticket, three networks, the trained rows' columns): one to five days a game had the earlier
# date by then and the plain vote was served everywhere, so the move changed no selection.
METHODS_KEY = "methods"
METHODS_SINCE = "2026-12-28"
METHODS_MIN_COVERAGE = 0.8

# The gate record's out-of-sample score of what a row serves (src/TuningGate.py, the selection-aware gate of
# 2026-12-22): the only score a set game's vote is weighted with (weight_scores).
OOS_SCORE_KEY = "servedScoreOos"
# Gate records that are no voter (decided 2026-12-23): the vote rows themselves, the rows Predictor.py appends after
# the vote, and the keno step's record. Their scores stay out of oos_scores - the weights are min-max mapped over
# every score in the map (Helpers._build_model_weight_lookup), so a score of a row that never votes would move the
# weights of the rows that do.
NON_VOTING_RECORDS = frozenset({"WeightedEnsemble Model", "SubsetEnsemble Model", "RL Ticket Model", "RL Position Model",
                                "KenoSubsetTuning"}) | VOTE_EXCLUDED_ROWS
# ...and scores in another unit (decided 2026-12-23): the weights are one min-max over every score in the map, so only
# scores of one kind can share it. The gate records say what theirs is ("incumbent_tuning"."kind"): the statistical and
# the boosting rows carry the game's own objective - "hits" on lotto, euromillions, eurodreams and vikinglotto,
# "capped_profit" on keno - but a deep-learning record holds nats over the counts ("skill_vs_counts", about 0) and a
# quantum record hits on a holdout ("holdout_hits", about 5.7 on keno against capped profits below 1). Mixed, a row's
# weight said which tuner it belongs to, not how it scored. A record of another kind weighs 1.0, like one without a score.
KENO_SCORE_KIND, SET_SCORE_KIND = "capped_profit", "hits"

# A vote of many rows is not lost with one of them (decided 2026-12-23). Until then a day on which any selected member
# did not run had no SubsetEnsemble Model row; since 2026-12-22 the plain vote of every candidate row (8 to 26 of them)
# is what is served until enough days carry the methods stamp, so one failed foundation worker or deep-learning child
# would have taken the row off the day. The rule (present_members, the one place Predictor.py and HyperoptEnsemble.py
# read it, so a day is scored as it is served): a selection of BROAD_VOTE_MEMBERS rows or more votes with the members
# that ran while they are at least MIN_PRESENT_SHARE of it; a smaller selection was picked as that group and still
# needs every member. Half: a day without any deep-learning row leaves 60-70% of the candidates on keno and pick3.
BROAD_VOTE_MEMBERS = 5
MIN_PRESENT_SHARE = 0.5

# The untuned positional WeightedEnsemble Model (and the RL Position Model's
# ticket and features) vote per slot over the rows that own a model of their
# own only: the meta rows are aggregates of these and the DL research rows
# emit identical tickets day after day, so an all-rows vote double-counts.
# The tuned SubsetEnsemble Model may contain any row HyperoptEnsemble.py
# selected. Rows outside this set keep their own rows and their tracking -
# they just do not vote here.
POSITIONAL_VOTE_DEFAULT_ROWS = frozenset({"Markov Model", "MarkovMonteCarlo Model", "PoissonMonteCarlo Model",
                                          "LaplaceMonteCarlo Model", "XGBoost Model", "LightGBM Model", "CatBoost Model"})

# Rows that are one voter on the market games (25 Oct 2026): where two
# or more of a group vote together, each votes with 1/n of its weight, so the
# group weighs as one row. XGBoost and LightGBM run untuned on identical
# defaults there (HyperoptBoost.GAME_CONFIG covers the lotteries only; the
# market bestParams have no xgBoost*/lightGbm* key) and LightGBM's leaf cap is
# tied to 2**depth: the same depth-3 learner fitted twice on one feature
# matrix. They agree on 67-77% of market slots against 12-17% for independent
# rows, so every market vote counted one call twice - the WeightedEnsemble
# Model took their shared bin in 67-74% of the slots where they agreed. The
# lotteries tune each library on its own and keep two voters. Applied by
# positional_vote, member_weights and the RL Position Model's features.
MARKET_SHARED_VOTE_ROWS = (("XGBoost Model", "LightGBM Model"),)

# bestParams key of the SubsetEnsemble Model's own vote scores on the market
# games (25 Oct 2026), written by HyperoptEnsemble.py: each candidate
# row's own ticket scored by the tuner's objective over its evaluation window,
# mapped to [1, 2] like modelScores. On the markets modelScores hold only the
# four statistical rows - every other member weighed 1.0 and "weighted" was
# nearly the flat vote.
SUBSET_WEIGHTS_KEY = "subsetEnsembleWeights"


def vote_shares(names, game):
    """
    {name: the share of its weight the row votes with}: 1/n for each of n
    rows of one MARKET_SHARED_VOTE_ROWS group voting together on a market
    game, 1.0 for every other row and on every other game.
    """
    shares = {name: 1.0 for name in names}
    if not is_market_game(game):
        return shares
    for group in MARKET_SHARED_VOTE_ROWS:
        voting = [name for name in group if name in shares]
        if len(voting) > 1:
            for name in voting:
                shares[name] = 1.0 / len(voting)
    return shares


def positional_vote(rows, slot_count, model_scores=None, game=None):
    """
    The per-slot vote (Helpers.build_positional_vote_predictions) with the
    shares above - the one call through which the WeightedEnsemble and
    SubsetEnsemble rows (Predictor.py), the RL Position Model and
    HyperoptEnsemble.py vote, so serving and tuning count the same voters.
    """
    rows = list(rows or [])
    voting = [row.get("name") for row in rows if row.get("predictions") and row["predictions"][0]]
    return helpers.build_positional_vote_predictions(rows, slot_count, model_scores=model_scores, game=game,
                                                     shares=vote_shares(voting, game))


def voter_count(members, game=None):
    """How many voters the members are: a MARKET_SHARED_VOTE_ROWS group counts once on a market game."""
    members = list(dict.fromkeys(members or []))
    if not is_market_game(game):
        return len(members)
    grouped = sum(max(0, sum(name in members for name in group) - 1) for group in MARKET_SHARED_VOTE_ROWS)
    return len(members) - grouped


def is_set_game(game):
    """A lottery number game whose ticket is a set (lotto, euromillions, eurodreams, vikinglotto, keno): not positional."""
    return bool(game) and not is_positional_game(str(game))


def number_range(game):
    """(lowest, highest) main number of a set game (src/RowChance.GAMES through Helpers._fair_draw_spec), else None."""
    spec = Helpers._fair_draw_spec(game) if is_set_game(game) else None
    return (int(spec[1]), int(spec[2])) if spec and spec[0] == "set" else None


def voting_rows(rows):
    """The rows that may vote: every row but the yardstick (VOTE_EXCLUDED_ROWS)."""
    return [row for row in (rows or []) if not (isinstance(row, dict) and row.get("name") in VOTE_EXCLUDED_ROWS)]


def number_scores(rows):
    """
    {row name: {number: score}} for the rows of one day that left their own
    number scores, from either place they are kept:
    - a live day: the row's stash (RowVariants.SCORES_KEY, set by
      Predictor.applyMultiPick with the scores the ticket is ordered by),
      still on the row when the vote rows are assembled;
    - a stored day: the "<row> - Sampled" twin's "scores" (its "parent" names
      the row), which add_sampled_rows writes from that stash since 8 Nov
      2026, rounded to 6 decimals.
    Both are rounded alike here, so the tuner ranks a stored day exactly as
    the day was served. A row without scores (the HybridStatisticalModel, a
    day file from before 8 Nov 2026) has no entry.
    """
    out = {}
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        stashed, name = row.get(SCORES_KEY), row.get("name")
        if not (isinstance(stashed, dict) and stashed and name):
            stashed, name = row.get("scores"), row.get("parent")
            if row.get("variant") != SAMPLED or not (isinstance(stashed, dict) and stashed and name) or name in out:
                continue
        scores = {}
        for key, value in stashed.items():
            try:
                number, value = int(key), float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(value):
                scores[number] = round(value, 6)
        if scores:
            out[name] = scores
    return out


def vote_ranks(rows, game):
    """
    {row name: {number: rank share over the game's whole main range}} - what
    each row of the day votes with on a set game (Helpers.count_vote_scores):
    its own scores (number_scores), rank-normalised. {} for a positional or
    market game (they vote per slot) and for a day whose rows left no scores.
    """
    bounds = number_range(game)
    if not bounds:
        return {}
    return {name: helpers.rank_normalised_scores(scores, bounds[0], bounds[1])
            for name, scores in number_scores(rows).items() if name not in VOTE_EXCLUDED_ROWS}


def present_members(members, present, game=None):
    """
    The members of a selection that vote on a day whose rows are `present` (names), in the selection's order, or None
    when the selection does not vote that day: a selection under BROAD_VOTE_MEMBERS rows needs every member, a broader
    one at least MIN_PRESENT_SHARE of them - and two voters (voter_count).
    """
    members = list(members or [])
    present = set(present or ())
    here = [name for name in members if name in present]
    if len(here) < len(members) and (len(members) < BROAD_VOTE_MEMBERS or len(here) < MIN_PRESENT_SHARE * len(members)):
        return None
    return here if voter_count(here, game) >= 2 else None


def score_kind(record):
    """What a gate record's scores are of ("hits", "capped_profit", ...): its scored incumbent's "kind"; None without one."""
    tuning = record.get("incumbent_tuning") if isinstance(record, dict) else None
    return tuning.get("kind") if isinstance(tuning, dict) else None


def oos_scores(best_params, kind=None):
    """
    {row: its gate record's out-of-sample served score} for the voting rows
    whose record carries a finite one for the parameters the file still
    serves - the rule of src/TuningGate.served_score_oos, which the self-check
    compares this with (not imported here: Predictor.py and the RL Position
    Model read this module and never load Optuna): the record must name the
    parameters it left served ("served_params", since 2026-12-22) and none of
    them may differ in the file now (an applied run, a hand edit, a reset: the
    figure belongs to the parameters it was measured on). Never the in-sample
    served_score, and never a record of NON_VOTING_RECORDS. With `kind` only
    the records whose scores are of that kind (score_kind).
    """
    best_params = best_params if isinstance(best_params, dict) else {}
    gates = best_params.get("tuningGate")
    out = {}
    for name, record in (gates.items() if isinstance(gates, dict) else ()):
        if name in NON_VOTING_RECORDS or not isinstance(record, dict) or (kind and score_kind(record) != kind):
            continue
        value = record.get(OOS_SCORE_KEY)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            continue
        stored = record.get("served_params")
        if not isinstance(stored, dict) or not stored:
            continue
        if any(key in best_params and best_params[key] != served for key, served in stored.items()):
            continue
        out[name] = float(value)
    return out


def weight_scores(game, best_params, model_scores):
    """
    What a vote row's weighted vote is weighted with. On a set game (decided
    2026-12-22): the rows' out-of-sample scores (oos_scores) and nothing
    else - every row weighs 1.0 until its gate record carries one. modelScores
    are the tuners' own scores of what they selected, on the days they
    selected it on: weighting by them gave the most weight to the luckiest
    pick. Only scores of the game's own objective, the one kind the rows can
    be compared on (KENO_SCORE_KIND, SET_SCORE_KIND). The positional games (pick3, Joker+, the markets) keep model_scores:
    their per-slot vote was not part of this change.
    """
    if not is_set_game(game):
        return model_scores
    return oos_scores(best_params, KENO_SCORE_KIND if "keno" in str(game).lower() else SET_SCORE_KIND)


def subset_vote_scores(game, best_params, model_scores):
    """
    What the SubsetEnsemble Model's weighted vote is weighted with: on a
    market game the tuner's SUBSET_WEIGHTS_KEY once written, otherwise what
    every vote row is weighted with (weight_scores: model_scores on pick3,
    Joker+ and a market without written weights, the out-of-sample scores on
    a set game).
    """
    stored = (best_params or {}).get(SUBSET_WEIGHTS_KEY)
    # a hand-edited or half-written value that is not a {row: weight} map is no weights: modelScores, not a crash
    if is_market_game(game) and isinstance(stored, dict) and stored:
        return stored
    return weight_scores(game, best_params, model_scores)


def stamp_methods(row):
    """Marks a vote row as made under the current methods (METHODS_KEY) and returns it."""
    row[METHODS_KEY] = METHODS_SINCE
    return row


def made_under_current_methods(rows):
    """Whether a day's rows carry the stamp of the current methods (on a vote row; an ISO date, compared as text)."""
    for row in rows or []:
        stamp = row.get(METHODS_KEY) if isinstance(row, dict) else None
        if isinstance(stamp, str) and stamp >= METHODS_SINCE:
            return True
    return False


def member_weights(members, model_scores, game=None):
    """
    {member: vote weight} as the vote itself weighs them: the score lookup
    (model_scores None, a flat vote = 1.0 each) times the member's share
    (vote_shares - half each for XGBoost and LightGBM together on a market).
    """
    weight_for = helpers._build_model_weight_lookup(model_scores or {})
    shares = vote_shares(list(members), game)
    return {name: float(weight_for(name)) * shares[name] for name in members}


def effective_members(members, model_scores, game=None):
    """
    The members that can still change the vote's ticket: [the one member]
    when its weight is strictly greater than the sum of the others' weights,
    otherwise every member as given. model_scores is what the vote is
    weighted with - None for a flat vote, in which no member can dominate
    (the halved XGBoost and LightGBM only ever vote together, so they weigh
    1.0 between them). The weights are the vote's own (member_weights, with
    the market shares): together the pair weighs the mean of its two
    weights, so a market trio of XGBoost, LightGBM and a row weighted above
    that mean is that row's ticket, though the same trio on a lottery is
    not.

    Keno keeps every member: its 20-number ticket is the dominant member's,
    but the played 5-10 number sub-selections are drawn from the vote's own
    scores (Helpers.generate_subset_from_scores), where the numbers the other
    members agree on outrank the rest - an ensemble where the money is.
    """
    members = list(members or [])
    if len(members) < 2 or "keno" in str(game or "").lower():
        return members
    weights = member_weights(members, model_scores, game)
    total = sum(weights.values())
    for name in members:
        if weights[name] > total - weights[name]:
            return [name]
    return members


def weighted_is_flat(members, model_scores, game=None):
    """
    True when the weighted vote weighs every member as the flat vote does
    (every score weight 1.0: unscored rows, or scored at the minimum), so
    "weighted" is the flat vote; the market shares apply to both alike.
    """
    if not members:
        return False
    return member_weights(members, model_scores, game) == member_weights(members, None, game)


def _self_check():
    scores = {"Markov Model": 0.30, "LaplaceMonteCarlo Model": 0.10, "PoissonMonteCarlo Model": 0.20}
    pair = ["LaplaceMonteCarlo Model", "Markov Model"]
    # pick3's served pair: Markov 2.0 against Laplace 1.0 - Markov's ticket under the ensemble's name
    assert effective_members(pair, scores, "pick3") == ["Markov Model"]
    assert effective_members(pair, None, "pick3") == pair, "a flat vote has no dominant member"
    assert effective_members(pair, scores, "keno") == pair, "keno's played sub-selections still rank by agreement"
    # three members within [1, 2]: no one outweighs the other two
    trio = pair + ["PoissonMonteCarlo Model"]
    assert effective_members(trio, scores, "pick3") == trio
    # exact equality is not a copy: where the other two agree against it, the tie-break decides
    assert effective_members(["A Model", "B Model", "C Model"], {"A Model": 1.0, "B Model": 0.0, "C Model": 0.0}, "lotto") \
        == ["A Model", "B Model", "C Model"]
    assert effective_members(["Markov Model"], scores, "pick3") == ["Markov Model"] and effective_members([], scores) == []
    # the markets' served subsets: the members are unscored or scored at the minimum - weighted is flat
    market = {"PoissonMonteCarlo Model": 0.674, "Markov Model": 0.9}
    assert weighted_is_flat(["GNN Model", "PoissonMonteCarlo Model", "Transformer Model"], market)
    assert not weighted_is_flat(["GNN Model", "Markov Model"], market) and not weighted_is_flat([], market)
    assert "Markov Model" in POSITIONAL_VOTE_DEFAULT_ROWS and "OrderStatistics Baseline" not in POSITIONAL_VOTE_DEFAULT_ROWS
    # the vote's tie-break (Helpers.build_positional_vote_predictions): lottery ties go to the lowest value, market
    # ties to the tied bin nearest the middle of the bins, then the lower one
    rows = [{"name": "A Model", "predictions": [[1, 2, 4]]}, {"name": "B Model", "predictions": [[6, 7, 5]]}]
    assert helpers.build_positional_vote_predictions(rows, 3)["ticket"] == [1, 2, 4]
    assert helpers.build_positional_vote_predictions(rows, 3, game="pick3")["ticket"] == [1, 2, 4]
    assert helpers.build_positional_vote_predictions(rows, 3, game="cryptoweek")["ticket"] == [6, 2, 4], \
        helpers.build_positional_vote_predictions(rows, 3, game="cryptoweek")
    weighted = helpers.build_positional_vote_predictions(rows, 3, model_scores={"A Model": 1.0, "B Model": 0.0}, game="shares")
    assert weighted["ticket"] == [1, 2, 4], "a vote that is not tied keeps its winner"
    # XGBoost and LightGBM are one voter on a market (25 Oct 2026): half each when both vote, in full alone or elsewhere
    twins = ["XGBoost Model", "LightGBM Model"]
    assert vote_shares(twins + ["Markov Model"], "cryptoweek") == {"XGBoost Model": 0.5, "LightGBM Model": 0.5, "Markov Model": 1.0}
    assert set(vote_shares(twins, "pick3").values()) == {1.0} and vote_shares(["XGBoost Model", "Markov Model"], "crypto")["XGBoost Model"] == 1.0
    assert voter_count(twins, "shares") == 1 and voter_count(twins + ["Markov Model"], "shares") == 2 and voter_count(twins, "lotto") == 2
    # their [1, 7, 3] against Markov's [6, 2, 3] and Poisson's [8, 2, 0]: on pick3 the pair's two votes take slot 1;
    # on a market the pair weighs 1.0 there, a three-way tie that goes to 6, and on slot 3 its 3 with Markov's is 2.0
    # against 1.0 - the shares weigh in the confidence and the frequency too. Together the pair weighs what either
    # one alone does: the same vote without LightGBM.
    rows = [{"name": "XGBoost Model", "predictions": [[1, 7, 3]]}, {"name": "LightGBM Model", "predictions": [[1, 7, 3]]},
            {"name": "Markov Model", "predictions": [[6, 2, 3]]}, {"name": "PoissonMonteCarlo Model", "predictions": [[8, 2, 0]]}]
    assert positional_vote(rows, 3, game="pick3")["ticket"] == [1, 2, 3]
    market = positional_vote(rows, 3, game="crypto")
    assert market["ticket"] == [6, 2, 3] and market["frequency"][0] == {1: 1.0, 6: 1.0, 8: 1.0} and market["confidence"][2] == round(2 / 3, 3), market
    assert positional_vote(rows[:1] + rows[2:], 3, game="crypto") == market, "XGBoost alone votes in full"
    # ...and the weights effective_members reasons with are the vote's: under the same scores a market trio of the
    # twins and a row scored above both is that row's ticket (2.0 > 0.5 + 0.5), the lottery trio is not (2.0 < 1 + 1)
    trio_scores = {"Markov Model": 1.0, "XGBoost Model": 0.0, "LightGBM Model": 0.0}
    assert effective_members(twins + ["Markov Model"], trio_scores, "crypto") == ["Markov Model"]
    assert effective_members(twins + ["Markov Model"], trio_scores, "pick3") == twins + ["Markov Model"]
    assert effective_members(twins + ["Markov Model"], None, "crypto") == twins + ["Markov Model"], "a flat vote: 1.0 against 1.0"
    assert weighted_is_flat(twins + ["GNN Model"], {"Markov Model": 0.3}, "crypto"), "halved alike in both votes"
    # the SubsetEnsemble Model's weights: the tuner's on a market once written, modelScores otherwise
    stored = {"GNN Model": 2.0, "Markov Model": 1.0}
    assert subset_vote_scores("crypto", {SUBSET_WEIGHTS_KEY: stored}, scores) is stored
    assert subset_vote_scores("crypto", {}, scores) is scores and subset_vote_scores("pick3", {SUBSET_WEIGHTS_KEY: stored}, scores) is scores
    assert subset_vote_scores("crypto", {SUBSET_WEIGHTS_KEY: [2.0, 1.0]}, scores) is scores, "not a {row: weight} map"
    _self_check_present_members()
    _self_check_weights()
    _self_check_score_vote()
    _self_check_fair_history()
    print("VoteRows self-check OK: a dominant member is a copy, flat and three-member votes are not, keno keeps its "
          "members, weighted = flat when every weight is 1.0, market ties go to the middle; on a market XGBoost and "
          "LightGBM are one voter and the SubsetEnsemble weights are the tuner's; a set game's vote is weighted by "
          "out-of-sample scores of its own objective only and equal without one; a broad selection votes with the members "
          "that ran (half of them at least), one under five rows only whole; a row votes with its own ranking of the whole range, a "
          "row without scores with its ticket, the yardstick not at all; on a fair history the vote's 5-number "
          "sub-selection holds 1 or 70 at the fair rate and its 20 numbers share a chance number with the modes of "
          "the order statistics")


def _self_check_present_members():
    """
    Who votes when members did not run (2026-12-23): a broad selection votes with what is there while that is half of
    it or more, a small one only whole, and one voter is no vote.
    """
    plain = [f"Row {i} Model" for i in range(20)]
    assert present_members(plain, plain, "keno") == plain
    assert present_members(plain, plain[1:], "keno") == plain[1:], "one failed row does not take the vote off the day"
    assert present_members(plain, plain[8:], "keno") == plain[8:], "a day without the eight deep-learning rows"
    assert present_members(plain, plain[10:] + ["Another Model"], "keno") == plain[10:] and present_members(plain, plain[11:], "keno") is None
    # eight statistical rows (lotto), and drop-one of them
    assert present_members(plain[:8], plain[:7], "lotto") == plain[:7] and present_members(plain[1:8], plain[2:], "lotto") == plain[2:8]
    # a small group is that group or nothing
    assert present_members(plain[:4], plain[:4], "lotto") == plain[:4] and present_members(plain[:4], plain[:3], "lotto") is None
    assert present_members(plain[:1], plain, "lotto") is None and present_members([], plain) is None and present_members(None, None) is None
    # on a market XGBoost and LightGBM are one voter: two of them left are none
    twins = ["XGBoost Model", "LightGBM Model"]
    assert present_members(twins, twins, "crypto") is None and present_members(twins, twins, "pick3") == twins
    four = twins + ["GNN Model", "Markov Model"]
    assert present_members(four, four, "crypto") == four


def _self_check_weights():
    """
    What a set game's vote is weighted with (2026-12-22): the rows' out-of-sample scores and nothing else -
    never modelScores (the tuners' in-sample scores of what they picked), never the record's in-sample
    served_score, never a figure measured on parameters the file no longer serves, never a record of a row that
    does not vote. The positional games and the markets keep what they had.
    """
    model_scores = {"Markov Model": 0.30, "XGBoost Model": 0.10}
    hits, profit = {"kind": "hits"}, {"kind": "capped_profit"}
    record = lambda oos, **more: {"decision": "kept", "served_score": 9.9, OOS_SCORE_KEY: oos, "incumbent_tuning": hits,
                                  "served_params": {"markovOrder": 2}, **more}
    served = {"markovOrder": 2, "xgBoostDepth": 4, "modelScores": model_scores, "tuningGate": {
        "Markov Model": record(0.41),
        "XGBoost Model": {"decision": "kept", "served_score": 5.0, OOS_SCORE_KEY: None, "served_params": {"xgBoostDepth": 4}},
        "LightGBM Model": {"decision": "kept", "served_score": 5.0},                       # a record from before 2026-12-22
        "CatBoost Model": {OOS_SCORE_KEY: 0.2, "incumbent_tuning": hits, "served_params": {"catBoostDepth": 6}},   # served from its default: counts
        "PoissonMarkov Model": {OOS_SCORE_KEY: 0.7},                                       # no served_params: not counted
        "SubsetEnsemble Model": record(3.0), "RL Ticket Model": record(2.0), "KenoSubsetTuning": record(1.0),
        "OrderStatistics Baseline": record(1.0)}}
    assert oos_scores(served) == {"Markov Model": 0.41, "CatBoost Model": 0.2}, oos_scores(served)
    # one kind of score a game (2026-12-23): keno's rows are scored in capped profit, so scores in hits weigh nothing
    # there; a deep-learning record's nats and a quantum record's holdout hits weigh nothing anywhere
    mixed = {"tuningGate": {"Markov Model": record(0.8), "CatBoost Model": record(0.7), "GNN Model": record(-0.004, incumbent_tuning={"kind": "skill_vs_counts"}),
                            "QuantumVQC Model": record(5.7, incumbent_tuning={"kind": "holdout_hits"}), "LightGBM Model": record(-0.3, incumbent_tuning=profit),
                            "XGBoost Model": record(0.9, incumbent_tuning=None)}}
    assert weight_scores("lotto", mixed, model_scores) == {"Markov Model": 0.8, "CatBoost Model": 0.7}, weight_scores("lotto", mixed, model_scores)
    assert weight_scores("keno", mixed, model_scores) == {"LightGBM Model": -0.3}
    assert member_weights(["Markov Model", "CatBoost Model", "GNN Model"], weight_scores("lotto", mixed, None), "lotto") \
        == {"Markov Model": 2.0, "CatBoost Model": 1.0, "GNN Model": 1.0}, "0.8 hits against 0.7, not both against -0.004 nats"
    for game in ("lotto", "euromillions", "eurodreams", "vikinglotto"):
        assert weight_scores(game, served, model_scores) == {"Markov Model": 0.41, "CatBoost Model": 0.2}, game
        assert weight_scores(game, {"modelScores": model_scores}, model_scores) == {}, "no record: every row weighs 1.0"
        assert subset_vote_scores(game, {**served, SUBSET_WEIGHTS_KEY: {"Markov Model": 2.0}}, model_scores) == oos_scores(served)
    for game in ("pick3", "jokerplus", "crypto", "sharesweek"):
        assert weight_scores(game, served, model_scores) is model_scores, game
    # the parameters changed since the record was written (applied by hand, reset): the figure is not theirs
    assert oos_scores({**served, "markovOrder": 3}) == {"CatBoost Model": 0.2}
    assert oos_scores({}) == {} and oos_scores(None) == {} and oos_scores({"tuningGate": []}) == {}
    assert oos_scores({"tuningGate": {"Markov Model": record(float("nan")), "B Model": record(True), "C Model": "kept"}}) == {}
    # the same answer as the gate's own reader, row by row
    try:
        from src.TuningGate import served_score_oos
    except ImportError:
        from TuningGate import served_score_oos
    for changed in ({}, {"markovOrder": 3}, {"catBoostDepth": 6}, {"catBoostDepth": 7}):
        file = {**served, **changed}
        mine = oos_scores(file)
        for name in file["tuningGate"]:
            if name not in NON_VOTING_RECORDS:
                assert mine.get(name) == served_score_oos(file, name), (name, changed, mine.get(name), served_score_oos(file, name))
    # equal weights until then: with no out-of-sample score the weighted vote is the flat one
    members = ["Markov Model", "XGBoost Model", "GNN Model"]
    assert weighted_is_flat(members, weight_scores("lotto", {"modelScores": model_scores}, model_scores), "lotto")
    assert not weighted_is_flat(members, weight_scores("pick3", {}, model_scores), "pick3")
    assert not weighted_is_flat(["Markov Model", "CatBoost Model"], weight_scores("lotto", served, model_scores), "lotto")


def _self_check_score_vote():
    """
    What a member votes with (2026-12-22): rank_normalised_scores, number_scores (a live row's stash, a stored
    day's Sampled twin), vote_ranks, voting_rows and the vote itself (Helpers.count_vote_scores through
    build_vote_ensemble_predictions) on hand-made rows.
    """
    ranks = helpers.rank_normalised_scores({"1": 0.5, 2: 0.9, 3: 0.5, 4: float("nan"), "x": 1.0, 99: 5.0}, 1, 5)
    # 4 and 5 unscored: tied at the bottom (places 0 and 1 -> 0.5 of 4); 1 and 3 tied on places 2 and 3; 2 on top
    assert ranks == {1: 0.625, 2: 1.0, 3: 0.625, 4: 0.125, 5: 0.125}, ranks
    assert set(helpers.rank_normalised_scores({n: 1.0 for n in range(1, 8)}, 1, 7).values()) == {0.5}, "a flat row moves no vote"
    assert helpers.rank_normalised_scores({}, 3, 3) == {3: 0.5} and helpers.rank_normalised_scores({}, 5, 4) == {}
    # the scale does not count, only the order
    a = helpers.rank_normalised_scores({n: n * 0.001 for n in range(1, 46)}, 1, 45)
    b = helpers.rank_normalised_scores({n: 10.0 ** n for n in range(1, 46)}, 1, 45)
    assert a == b and a[1] == 0.0 and a[45] == 1.0 and abs(sum(a.values()) - 22.5) < 1e-9

    # a keno day: A and B are per-position rows - their tickets are the same order-statistics modes, their own
    # scores rank other numbers first; C left no scores; the baseline holds the modes too
    modes = [1, 4, 8, 11, 15, 18, 22, 25, 29, 32, 36, 39, 43, 46, 50, 53, 57, 60, 64, 70]
    high_a = {n: (2.0 if 21 <= n <= 40 else 1.0) + n * 1e-4 for n in range(1, 71)}
    high_b = {n: (2.0 if 31 <= n <= 50 else 1.0) + n * 1e-4 for n in range(1, 71)}
    live = [{"name": "A Model", "predictions": [list(modes)], SCORES_KEY: high_a},
            {"name": "B Model", "predictions": [list(modes)], SCORES_KEY: high_b},
            {"name": "C Model", "predictions": [list(range(31, 51))]},
            {"name": "OrderStatistics Baseline", "predictions": [list(modes)], SCORES_KEY: {n: 1.0 for n in modes}}]
    assert set(number_scores(live)) == {"A Model", "B Model", "OrderStatistics Baseline"}
    assert set(vote_ranks(live, "keno")) == {"A Model", "B Model"}, "the yardstick has no say"
    assert vote_ranks(live, "pick3") == {} and vote_ranks(live, "crypto") == {} and vote_ranks([], "keno") == {}
    assert [row["name"] for row in voting_rows(live)] == ["A Model", "B Model", "C Model"]
    assert number_range("keno") == (1, 70) and number_range("lotto") == (1, 45) and number_range("pick3") is None
    # a stored day: the twins carry the scores (rounded to 6 decimals, as strings), the rows themselves none
    stored = [{"name": row["name"], "predictions": row["predictions"]} for row in live] + [
        {"name": f"{row['name']} \u00b7 {SAMPLED}", "variant": SAMPLED, "parent": row["name"], "predictions": row["predictions"],
         "scores": {str(n): round(v, 6) for n, v in row[SCORES_KEY].items()}} for row in live if SCORES_KEY in row]
    assert vote_ranks(stored, "keno") == vote_ranks(live, "keno"), "a stored day is ranked as it was served"
    rows = voting_rows(live)
    by_ticket = helpers.build_vote_ensemble_predictions(rows, 20, 0, keno_subset_sizes=[5], subset_mode="top")
    by_score = helpers.build_vote_ensemble_predictions(rows, 20, 0, keno_subset_sizes=[5], subset_mode="top",
                                                       row_ranks=vote_ranks(live, "keno"))
    # membership (the vote until 2026-12-22): two of three tickets are the modes, so the vote is the modes
    assert sorted(by_ticket[0]) == modes and {1, 70} <= set(by_ticket[0]), by_ticket
    # on scores: A ranks 21..40 first, B 31..50, C's ticket is 31..50 - the vote is 31..50 without 1 or 70, and the
    # sub-selection is the top of the same vote: 31..40, where all three agree, the five A and B rank highest
    assert sorted(by_score[0]) == list(range(31, 51)), by_score[0]
    assert by_score[1] == [36, 37, 38, 39, 40] and set(by_score[1]) <= set(by_score[0]), by_score[1]
    counted, specials = helpers.count_vote_scores({"newPrediction": rows}, 20, row_ranks=vote_ranks(live, "keno"))
    assert set(counted) == set(range(1, 71)) and specials == {}, "every number of the range has a vote"
    assert helpers.count_vote_scores({"newPrediction": rows}, 20) == helpers.count_number_frequencies_by_position({"newPrediction": rows}, 20)
    # the weight multiplies what a row votes with - its ranking, or its ticket's membership: A 2.0, B and C 1.0
    ranks = vote_ranks(live, "keno")
    weighted, _ = helpers.count_vote_scores({"newPrediction": rows}, 20, row_ranks=ranks,
                                            model_scores={"A Model": 1.0, "B Model": 0.0, "C Model": 0.0})
    for number in (1, 25, 40, 45, 70):
        expected = 2.0 * ranks["A Model"][number] + ranks["B Model"][number] + (1.0 if 31 <= number <= 50 else 0.0)
        assert abs(weighted[number] - expected) < 1e-12 and abs(counted[number] - (expected - ranks["A Model"][number])) < 1e-12, number
    # the special column is voted by membership as before: the scores cover the main numbers
    euro = [{"name": "A Model", "predictions": [[1, 2, 3, 4, 5, 2, 9]], SCORES_KEY: {n: float(n) for n in range(1, 51)}},
            {"name": "B Model", "predictions": [[1, 2, 3, 4, 6, 2, 3]], SCORES_KEY: {n: float(n) for n in range(1, 51)}}]
    ticket = helpers.build_vote_ensemble_predictions(euro, 5, 2, row_ranks=vote_ranks(euro, "euromillions"))[0]
    assert sorted(ticket[:5]) == [46, 47, 48, 49, 50] and ticket[5] == 2 and ticket[6] in (3, 9), ticket
    # the stamp of the methods
    assert made_under_current_methods([stamp_methods({"name": "WeightedEnsemble Model"})])
    assert not made_under_current_methods(stored) and not made_under_current_methods([{METHODS_KEY: "2026-12-21"}, None])
    assert made_under_current_methods([{METHODS_KEY: "2027-02-01"}]), "a later date of method is current too"


def _self_check_fair_history():
    """
    The vote on a fair history (second audit, boost-foundation-ensemble-4). Keno, 400 independent fair histories of
    300 sorted draws (the game's own drawing rule, src/ControlHistories.synthetic_row). On each, seven per-position
    rows - a count table per sorted position over a trailing window of their own, the stand-in for the deep-learning
    argmax rows, the per-position boosting rows, PoissonMonteCarlo, Chronos and TimesFM - give a ticket (the most
    drawn number of each position, a duplicate replaced by the next one) and their own scores (the inclusion
    probability summed over the positions, Helpers.score_numbers_from_prediction); the OrderStatistics Baseline holds
    the most drawn number of each position over the whole history, as the served row does.

    The vote by ticket membership - the recipe until 2026-12-22 - holds 1 and 70 in its 20 numbers and one of them
    in its 5-number sub-selection on nearly every history, and shares most of its ticket with the baseline (15.8 of
    20). The vote on scores without the baseline: the share of 5-number sub-selections holding 1 or 70 lies in the
    binomial range around the fair 1 - C(68,5)/C(70,5) = 13.9%, 1 and 70 are each in 20/70 of the tickets, and the
    20-number ticket shares the 400/70 = 5.7 numbers with the modes of the order statistics that two unrelated
    tickets do.

    Against the baseline cut from the SAME draws the vote on scores still shares about 9 of 20 (7.9 on histories of
    3,000 and of 12,000 draws - measured 2026-12-23): in the middle of the range a position's mode is decided by a
    handful of draws, so it is a number that happened to be drawn more often, and the rows' counts hold the same
    draws. That is what the yardstick and its rows have in common on a fair history, not something the vote adds;
    it is asserted here only to stay well under the membership vote's.
    """
    import numpy as np
    try:
        from src.ControlHistories import GAME_CONFIG, synthetic_row
    except ImportError:
        from ControlHistories import GAME_CONFIG, synthetic_row
    cfg = GAME_CONFIG["keno"]
    labels = list(range(1, 71))
    windows = (60, 100, 140, 180, 220, 260, 300)
    runs = 400
    rng = np.random.default_rng(20261223)

    def table(draws):
        counts = np.zeros((20, 70))
        for position in range(20):
            counts[position] = np.bincount(draws[:, position] - 1, minlength=70)
        return counts / len(draws)

    def ticket_of(probabilities):
        ticket = []
        for position in range(20):
            for index in np.argsort(-probabilities[position], kind="stable"):
                if int(index) + 1 not in ticket:
                    ticket.append(int(index) + 1)
                    break
        return ticket

    fair = 1.0 - math.comb(68, 5) / math.comb(70, 5)
    assert abs(fair - 0.1388) < 5e-4, fair
    # the modes of the order statistics themselves: P(the k-th of 20 from 70 is x) = C(x-1, k-1) C(70-x, 20-k) / C(70, 20)
    modes = ticket_of(np.array([[math.comb(x - 1, k - 1) * math.comb(70 - x, 20 - k) for x in range(1, 71)]
                                for k in range(1, 21)], dtype=float))
    assert modes[0] == 1 and modes[-1] == 70 and len(set(modes)) == 20, modes
    # holds 1, holds 70, subset holds either, overlap with the baseline of the same draws, overlap with the modes
    found = {"membership": [0, 0, 0, 0.0, 0.0], "scores": [0, 0, 0, 0.0, 0.0]}
    for _ in range(runs):
        draws = np.array([sorted(synthetic_row(rng, cfg, False, [], cfg["special_column_count"], cfg["skip_last_columns"])[:20])
                          for _ in range(max(windows))])
        baseline = ticket_of(table(draws))
        rows = []
        for index, window in enumerate(windows):
            probabilities = table(draws[-window:])
            rows.append({"name": f"Position {index} Model", "predictions": [ticket_of(probabilities)],
                         SCORES_KEY: helpers.score_numbers_from_prediction(probabilities, labels)})
        day = rows + [{"name": "OrderStatistics Baseline", "predictions": [baseline]}]
        votes = {"membership": helpers.build_vote_ensemble_predictions(day, 20, 0, keno_subset_sizes=[5], subset_mode="top"),
                 "scores": helpers.build_vote_ensemble_predictions(voting_rows(day), 20, 0, keno_subset_sizes=[5],
                                                                   subset_mode="top", row_ranks=vote_ranks(day, "keno"))}
        for kind, (ticket, subset) in votes.items():
            assert len(set(ticket)) == 20 and len(subset) == 5 and set(subset) <= set(ticket), (kind, ticket, subset)
            found[kind][0] += 1 in ticket
            found[kind][1] += 70 in ticket
            found[kind][2] += bool({1, 70} & set(subset))
            found[kind][3] += len(set(ticket) & set(baseline))
            found[kind][4] += len(set(ticket) & set(modes))
    old, new = found["membership"], found["scores"]
    # the vote until 2026-12-22: the tickets' shared structure decides it
    assert old[0] >= 0.9 * runs and old[1] >= 0.9 * runs and old[2] >= 0.85 * runs, old
    assert old[3] / runs >= 12.0 and old[4] / runs - 400 / 70 > 0.6, old
    # the vote on scores: 400 fair histories give 39 to 73 sub-selections with 1 or 70 in 99% of the cases
    # (binomial, p 0.139: mean 55.5, sd 6.9), 1 and 70 each in 20/70 of the tickets (mean 114, sd 9.0), and the
    # overlap with the modes 5.71 with a standard error of 0.09 over 400 histories
    low, high = fair * runs - 2.576 * math.sqrt(runs * fair * (1 - fair)), fair * runs + 2.576 * math.sqrt(runs * fair * (1 - fair))
    assert low <= new[2] <= high, f"1 or 70 in {new[2]} of {runs} sub-selections, fair {fair * runs:.1f} ({low:.0f}..{high:.0f})"
    for count in new[:2]:
        assert abs(count - runs * 20 / 70) <= 2.576 * math.sqrt(runs * (20 / 70) * (50 / 70)), new
    assert abs(new[4] / runs - 400 / 70) <= 0.3, f"overlap with the modes {new[4] / runs:.2f} of 20, chance {400 / 70:.2f}"
    assert new[3] / runs <= 10.0 < old[3] / runs, (new[3] / runs, old[3] / runs)
    return {"runs": runs, "membership": old, "scores": new}


if __name__ == "__main__":
    _self_check()
