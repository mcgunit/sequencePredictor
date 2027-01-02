"""
One scoring fixture every Python scorer must answer (2027-01-02).

test/fixtures/scoring.json holds hand-computed cases for the seven lottery
games: a ticket, a drawn result, the draw's prize table where the game has
one, and the figures the game rules give (hits, digits in place, shared
digits, Joker+ runs, special hits, stake, profit). Until this check each
scorer was pinned on its own and never against the others. Here every
scorer answers the same cases:

  report                 Helpers.generate_model_performance_report
  backtester             Backtester._backtest_single_day (its per-row code)
  tuning.slot_hits       TuningScore.slot_hits       } on the Backtester's
  tuning.bet_profits     TuningScore.bet_profits     } row, as the tuners
  tuning.score_rows      TuningScore.score_rows      } read it
  ensemble.score_day     HyperoptEnsemble.score_day  (imported, never run)
  ensemble.score_votes   HyperoptEnsemble.score_votes
  prizes                 PrizeTables.ticket_profit, grid_price
  dayfile                Helpers.find_best_matching_prediction
  months                 BacktestMonths.draw_money
  book                   BacktestBook.draw_book
  rl.row_material        HyperoptRLTicket.rl_row_material

A scorer either gives the fixture's value for every field it states, or its
answer stands in the fixture's KNOWN_DIVERGENCES exactly as recorded:
{scorer, case, gives, expects, finding}. The table is not a list of accepted
behaviour. Its entries are differences of definition that wait for a
decision (which count is "hits" on Pick3, what a draw without a ticket is,
whether an illegal ticket is refused); no scorer is changed here. The check
fails on a divergence that is not recorded, on a recorded one that changed,
and on a recorded one no scorer gives any more - so the day a scorer is
changed its entries must be taken out.

The same file is answered by draws.js in test/scoring.test.js.

Also pinned here: the Backtester recognises Pick3 and Keno by
Helpers.game_of (finding SCO-ADD3), so a control folder of a Pick3 history
still gets a profit per scored draw, and the exact production names answer
as before. The scorers that read its rows still need the exact name (the
month count, the ensemble tuner's Keno branch): recorded in the table.

The fixture's "properties" hold what is not one ticket's figure: Pick3's
expected profit on a fair draw per ticket shape (SCO-01), the Joker+
baselines' ticket without a sign (SCO-08), a game named by its folder, and
Keno's whole payout table (every size and hit count, where the cases reach
seven cells).

    python3 -m src.ScoringFixture                  # the check
    python3 -m src.ScoringFixture --divergences    # what the scorers give today, as table entries (prints only)

Everything the check writes goes to a temporary folder.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURE = os.path.join(ROOT, "test", "fixtures", "scoring.json")
GAMES = ("pick3", "jokerplus", "keno", "lotto", "euromillions", "eurodreams", "vikinglotto")
PRIZE_GAMES = ("lotto", "euromillions", "eurodreams", "vikinglotto")
# the fields a scorer can state about a ticket; "scored" and "bet" are the two yes/no fields
FIGURES = ("hits", "digitsInPlace", "sharedDigits", "runs", "specialHits", "multiPickHits", "stake", "profit")
TOLERANCE = 1e-6


def load_fixture(path=FIXTURE):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


# --- comparing an answer with the fixture -------------------------------------------------------------------------------
def _same(a, b):
    """Two values of a field: numbers within TOLERANCE (3 and 3.0 are the same hit count), lists item by item."""
    if isinstance(a, bool) or isinstance(b, bool) or a is None or b is None:
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isfinite(a) and math.isfinite(b) and abs(float(a) - float(b)) <= TOLERANCE
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _plain(value):
    """A value as the table stores it: a whole number as an int, a float rounded, a tuple as a list."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    number = float(value)
    return int(round(number)) if abs(number - round(number)) <= TOLERANCE else round(number, 4)


def states_a_figure(answer):
    """True when an answer gives any score: a count, a stake, a profit, or a bet."""
    return answer.get("scored") is True or answer.get("bet") is True or any(answer.get(key) is not None for key in FIGURES)


def divergence(expected, answer):
    """
    None when the answer agrees with the fixture, else {"gives", "expects"} over the fields that differ.
    A case the fixture does not score (no ticket, an illegal ticket) is agreed with by an answer that states no
    figure; any figure there is a divergence and is recorded whole. On a scored case every field the scorer states
    must be the fixture's; a field the fixture has no value for (a profit where there is no bet) is a divergence too.
    """
    if answer is None:
        return None
    if expected.get("scored") is False:
        if not states_a_figure(answer):
            return None
        gives = {key: _plain(value) for key, value in answer.items() if key != "scored" and value is not None and value is not False}
        return {"gives": gives or {"scored": True}, "expects": {"scored": False}}
    gives, expects = {}, {}
    for key, value in answer.items():
        if value is None and key not in expected:
            continue
        if key not in expected or not _same(value, expected[key]):
            gives[key] = _plain(value)
            expects[key] = _plain(expected.get(key))
    return {"gives": gives, "expects": expects} if gives else None


# --- the scorers ----------------------------------------------------------------------------------------------------------
class _Ticket:
    """
    A model for the Backtester that returns the case's ticket: run() as Helpers.run_model_with_special_column calls
    it - the main numbers (with, on Keno, the ticket as the sub-selection of its own size), then the special
    column(s) in a second call. A case without a ticket raises, as a row that failed does.
    """
    min_number, max_number = 0, 9

    def __init__(self, ticket, main_count, special_count, keno=False):
        self.ticket, self.keno = ticket, keno
        if ticket is not None and special_count and len(ticket) > main_count:
            self.mains, self.specials = list(ticket[:-special_count]), list(ticket[-special_count:])
        else:
            self.mains, self.specials = list(ticket or []), []

    def run(self, generateSubsets=None, skipRows=0, skipLastColumns=0, specialColumnCount=0):
        if self.ticket is None:
            raise RuntimeError("no ticket")
        if specialColumnCount:
            return list(self.specials), {}
        subsets = {len(self.mains): list(self.mains)} if self.keno and 0 < len(self.mains) <= 10 else {}
        return list(self.mains), subsets


class Scorers:
    """The scorers, loaded once; each method answers one case with the fields that scorer states."""

    def __init__(self, fixture):
        if ROOT not in sys.path:
            sys.path.insert(0, ROOT)
        import numpy as np
        from src.Helpers import Helpers
        from src import Backtester as backtester
        from src import TuningScore, PrizeTables, BacktestMonths, BacktestBook
        import HyperoptEnsemble
        import HyperoptRLTicket
        import HyperoptStatistics
        self.np = np
        self.helpers = Helpers()
        self.backtester, self.tuning, self.prizes_module = backtester, TuningScore, PrizeTables
        self.months_module, self.book_module = BacktestMonths, BacktestBook
        self.ensemble, self.rl = HyperoptEnsemble, HyperoptRLTicket
        # what the tuners pass the Backtester per game: the columns it drops (Lotto's bonus) and the special columns
        self.config = HyperoptStatistics.GAME_CONFIG
        self.payout_games = HyperoptStatistics.PAYOUT_GAMES
        self.fixture = fixture
        self.tables = fixture.get("prizeTables") or {}
        self.typical = {game: PrizeTables.typical_amounts(table) for game, table in self.tables.items()}
        self._rows = {}

    # the game as the tuners name it for the Backtester: its name on a payout or positional game, else None
    def game_param(self, game):
        return game if (game in self.payout_games or self.helpers.is_positional_game(game)) else None

    def split(self, case):
        """(main count of the result, special column count) as the report splits a drawn row."""
        return self.helpers.main_special_split(case["game"], case["result"])

    def entry(self, case):
        return (self.tables.get(case["game"]) or {}).get(case["date"])

    # -- the Backtester's row of one case: what TuningScore and the month count then read
    def backtester_row(self, case, game=None, baselines=False):
        key = (case["id"], game, baselines)
        if key in self._rows:
            return self._rows[key]
        cfg = self.config[case["game"]]
        drawn = list(case["result"])
        if cfg["skip_last_columns"]:
            drawn = drawn[:-cfg["skip_last_columns"]]
        special = cfg["special_column_count"]
        model = _Ticket(case["ticket"], len(drawn) - special, special, keno=case["game"] == "keno")
        self.backtester._worker_ctx = {
            "data_loader_model": model, "models": {case["id"]: model}, "numbers": self.np.array([drawn]),
            "generate_subsets": [], "skipLastColumns": cfg["skip_last_columns"], "include_baselines": baselines,
            "game": self.game_param(case["game"]) if game is None else game,
            "special_column_count": special, "collect_scores": False,
        }
        row = self.backtester._backtest_single_day(0)
        self._rows[key] = row
        return row

    def _row_profit(self, case, row):
        name = case["id"]
        if case["game"] == "keno":
            size = len(case["ticket"] or [])
            return row.get(f"{name}_subset_{size}_profit")
        return row.get(f"{name}_profit")

    def backtester_answer(self, case):
        row = self.backtester_row(case)
        name = case["id"]
        if f"{name}_hits" not in row:
            return {"scored": False}
        answer = {"scored": True, "hits": row[f"{name}_hits"]}
        if case["game"] in self.payout_games:      # the Backtester writes a profit for Keno, Pick3 and Joker+ only
            profit = self._row_profit(case, row)
            answer.update(bet=profit is not None, profit=profit)
        if f"{name}_special_hits" in row:
            answer["specialHits"] = row[f"{name}_special_hits"]
        return answer

    def slot_hits_answer(self, case):
        # score_rows counts the slots itself for every positional game but Joker+ (counts_slots_itself): Pick3
        if case["game"] != "pick3":
            return None
        value = self.tuning.slot_hits(self.backtester_row(case), case["id"])
        return {"scored": False} if value is None else {"scored": True, "digitsInPlace": value}

    def bet_profits_answer(self, case):
        if case["game"] not in self.payout_games:
            return None
        bets = self.tuning.bet_profits(self.backtester_row(case), case["id"])
        return {"bet": bool(bets), "profit": sum(p for p, _ in bets) if bets else None}

    def score_rows_answer(self, case):
        game = case["game"]
        scored = self.tuning.score_rows([self.backtester_row(case)], case["id"], payout=game in self.payout_games,
                                        positional=self.helpers.is_positional_game(game), game=game)
        if not scored["days"]:
            return {"scored": False}
        answer = {"scored": True, "hits": scored["hits_mean"]}
        if game in self.payout_games:
            answer["bet"] = scored["bets"] > 0
            answer["profit"] = scored["profit_per_bet"] * scored["bets"] if scored["bets"] else None
        return answer

    # -- the ensemble tuner: the vote's ticket is the case's ticket
    def _vote(self, case):
        """(predictions, main count) as subset_votes hands a vote to the scorer; None for a row it never votes with."""
        ticket = case["ticket"]
        if not ticket:
            return None          # subset_votes keeps only rows with a first ticket
        game = case["game"]
        if self.helpers.is_positional_game(game):
            return [list(ticket)], len(ticket)      # the slot count is the stored ticket's length (7 with Joker+'s sign)
        if game == "keno":
            # the main ticket, then the playable sub-selections: here the ticket is both
            return ([list(ticket), list(ticket)] if len(ticket) <= 10 else [list(ticket)]), len(ticket)
        return [list(ticket)], self.split(case)[0]

    def score_day_answer(self, case):
        vote = self._vote(case)
        if vote is None:
            return None
        predictions, main_count = vote
        score, bets = self.ensemble.score_day(predictions, case["result"], case["game"], main_count)
        if case["game"] in self.payout_games:
            return {"bet": bets > 0, "profit": score if bets else None}
        return {"scored": bets > 0, "hits": score}

    def score_votes_answer(self, case):
        vote = self._vote(case)
        if vote is None:
            return None
        predictions, main_count = vote
        days = self.ensemble.MIN_EVALUATION_DAYS
        result = self.ensemble.score_votes([(i, predictions, main_count) for i in range(days)], [case["result"]] * days,
                                           case["game"], days)
        if case["game"] == "keno":
            # Keno's value is its bets alone (one sub-selection a day here): no bet, no day
            return {"bet": False} if result is None else {"bet": True, "profit": result["profit_per_bet"]}
        if result is None:
            return {"scored": False}
        if self.ensemble.objective_kind(case["game"]) == "positional":
            return {"scored": True, "hits": result["mean"], "bet": True, "profit": result["profit_per_bet"]}
        return {"scored": True, "hits": result["mean"]}

    def prizes_answer(self, case):
        if case["game"] not in PRIZE_GAMES or not case["ticket"]:
            return None
        main_count, special_count = self.split(case)
        mains, specials = self.helpers.split_ticket(case["ticket"], main_count, special_count)
        entry = self.entry(case)
        profit = self.prizes_module.ticket_profit(case["game"], mains, specials, case["result"][:main_count],
                                                  case["result"][main_count:], entry, self.typical.get(case["game"]))
        if profit is None:
            return {"bet": False}
        return {"bet": True, "profit": profit, "stake": self.prizes_module.grid_price(case["game"], entry)}

    def dayfile_answer(self, case):
        # the matcher answers for the best row of a day: a row without a ticket is not a question to it
        if not case["ticket"]:
            return None
        game = case["game"]
        # the arguments of Predictor.matchingSplitArgs: the special column count, and Lotto's six main numbers
        special = next((count for name, count in self.helpers.SPECIAL_COLUMN_COUNTS.items() if name in game), 0)
        main_count = len(case["result"]) - 1 if game == "lotto" else None
        best = self.helpers.find_best_matching_prediction(case["result"], [{"name": case["id"], "predictions": [case["ticket"]]}],
                                                          specialColumnCount=special, realMainCount=main_count, game=game)
        answer = {"hits": best["match_count"]}
        if special or game == "lotto":
            answer["specialHits"] = best["special_match_count"]
        if game == "jokerplus":
            answer["runs"] = [best["left_run"], best["right_run"]]
        return answer

    def months_answer(self, case):
        game = case["game"]
        bonus = case["result"][-1] if game == "lotto" else None
        money = self.months_module.draw_money(game, self.helpers, case["id"], self.backtester_row(case), self.entry(case),
                                              self.typical.get(game), bonus)
        if money is None:
            return {"bet": False}
        return {"bet": True, "stake": money[1], "profit": money[2]}

    def book_answer(self, case):
        ticket = case["ticket"]
        prediction = [{"name": case["id"], "predictions": [ticket] if ticket is not None else []}]
        book = self.book_module.draw_book(case["game"], prediction, case["result"], self.helpers)
        if book is None:
            return {"scored": False}
        answer = {"scored": True, "hits": book["hits"]}
        if case["game"] in self.payout_games:
            answer["bet"] = bool(book["bets"])
            answer["profit"] = book["profit"]
        return answer

    def rl_answer(self, case):
        game = case["game"]
        if game == "jokerplus":
            return None          # the RL ticket row does not run for Joker+
        ticket = case["ticket"]
        main_count, special_count = self.split(case)
        if ticket is None:
            row = None
        else:
            mains, _ = self.helpers.split_ticket(ticket, main_count, special_count)   # the tuner's row is main numbers only
            row = {"predictions": [list(mains), list(mains)] if game == "keno" and 0 < len(mains) <= 10 else [list(mains)]}
        bets, hits = self.rl.rl_row_material(row, case["result"], main_count, game == "pick3", game == "keno")
        if game == "keno":
            return {"bet": bool(bets), "profit": sum(p for p, _ in bets) if bets else None}
        if game == "pick3":
            return {"scored": True, "hits": hits, "digitsInPlace": hits, "bet": bool(bets), "profit": sum(bets) if bets else None}
        return {"scored": True, "hits": hits}

    # -- the report, run once on a temporary database that holds every case
    def report_answers(self, cases):
        root = tempfile.mkdtemp(prefix="scoring-fixture-")
        try:
            database = os.path.join(root, "data", "database")
            for game, table in self.tables.items():
                folder = os.path.join(root, "data", "trainingData", game)
                os.makedirs(folder, exist_ok=True)
                with open(os.path.join(folder, f"{game}-prizes.json"), "w", encoding="utf-8") as handle:
                    json.dump(table, handle)
            days = {}
            for case in cases:
                day = days.setdefault((case["game"], case["date"]), {"realResult": case["result"], "currentPrediction": [], "newPrediction": []})
                assert day["realResult"] == case["result"], f"{case['id']}: one draw a game and date in the fixture"
                ticket = case["ticket"]
                row = {"name": case["id"], "predictions": [] if ticket is None else [list(ticket)]}
                if case.get("multiPick"):
                    row["multiPick"] = list(case["multiPick"])
                day["currentPrediction"].append(row)
            for (game, date), day in days.items():
                folder = os.path.join(database, game)
                os.makedirs(folder, exist_ok=True)
                year, month, dayOfMonth = (int(part) for part in date.split("-"))
                with open(os.path.join(folder, f"{year}-{month}-{dayOfMonth}.json"), "w", encoding="utf-8") as handle:
                    json.dump(day, handle)
            with contextlib.redirect_stdout(io.StringIO()):
                self.helpers.generate_model_performance_report(database, combinationShuffles=0)
            with open(os.path.join(database, "modelPerformance.json"), "r", encoding="utf-8") as handle:
                report = json.load(handle)
        finally:
            shutil.rmtree(root, ignore_errors=True)
        answers = {}
        for case in cases:
            models = {m["name"]: m for m in ((report["games"].get(case["game"]) or {}).get("models") or [])}
            model = models.get(case["id"])
            if model is None:
                answers[case["id"]] = {"scored": False}
                continue
            assert model["draws"] == 1, f"{case['id']}: the report counted {model['draws']} draws for one case"
            answer = {"scored": True, "hits": model["avg_hits"], "bet": model["bets"] > 0, "profit": model["profit_total"]}
            # stated always (None where the report has none): a field the fixture expects and the report stops
            # writing is then a difference, not a comparison that silently no longer happens
            answer["specialHits"] = model.get("avg_special_hits")
            answer["sharedDigits"] = model.get("avg_digits_shared")
            answer["multiPickHits"] = (model.get("multi_pick") or {}).get("avg_hits")
            answers[case["id"]] = answer
        return answers

    def answers(self):
        """{scorer: {case id: answer}} over every case of the fixture."""
        cases = self.fixture["cases"]
        per_case = {
            "backtester": self.backtester_answer, "tuning.slot_hits": self.slot_hits_answer,
            "tuning.bet_profits": self.bet_profits_answer, "tuning.score_rows": self.score_rows_answer,
            "ensemble.score_day": self.score_day_answer, "ensemble.score_votes": self.score_votes_answer,
            "prizes": self.prizes_answer, "dayfile": self.dayfile_answer, "months": self.months_answer,
            "book": self.book_answer, "rl.row_material": self.rl_answer,
        }
        out = {"report": self.report_answers(cases)}
        for scorer, answer_of in per_case.items():
            out[scorer] = {case["id"]: answer_of(case) for case in cases}
        return out

    # -- the properties: a difference that is not one ticket's figure
    def pick3_fair_value(self):
        """helpers.pick3_ticket_profit over the 1,000 fair results, per ticket shape: the mean net profit."""
        spec = self.fixture["properties"]["pick3-fair-value"]
        means = {}
        for shape, ticket in spec["tickets"].items():
            total = sum(self.helpers.pick3_ticket_profit(ticket, [a, b, c]) for a in range(10) for b in range(10) for c in range(10))
            means[shape] = total / 1000.0
        for shape, value in spec["expectedNet"].items():
            assert abs(means[shape] - value) < 1e-9, f"pick3 fair value of a {shape} ticket: {means[shape]}, by hand {value}"
        answer = {"doubleMinusDistinct": round(means["double"] - means["distinct"], 6),
                  "tripleMinusDistinct": round(means["triple"] - means["distinct"], 6)}
        return answer, {"doubleMinusDistinct": 0, "tripleMinusDistinct": 0}

    def keno_payout_table(self):
        """
        helpers.keno_ticket_profit over every cell of the fixture's Keno table (2027-01-02): each size that is a bet,
        each hit count from none to all. Returns the number of cells asked.
        """
        spec = self.fixture["properties"]["keno-payout-table"]
        drawn, others = list(range(1, 21)), list(range(21, 71))
        asked = 0
        for size in range(5, 11):
            gross = spec["gross"][str(size)]
            for hits in range(size + 1):
                ticket = drawn[:hits] + others[:size - hits]
                wanted = gross.get(str(hits), 0) - spec["stake"]
                given = self.helpers.keno_ticket_profit(ticket, drawn)
                assert given == wanted, f"keno {hits} of {size}: keno_ticket_profit gives {given}, the fixture's table {wanted}"
                asked += 1
        assert set(spec["gross"]) == {str(size) for size in range(5, 11)}, "the fixture's Keno table holds the sizes 5 to 10"
        return asked

    def jokerplus_baseline_sign(self):
        """The Backtester's Joker+ baselines: how many values their ticket has, and that their profit is the sign-less one."""
        spec = self.fixture["properties"]["jokerplus-baseline-sign"]
        result = spec["result"]
        case = {"id": "probe", "game": "jokerplus", "date": "2026-12-01", "result": result, "ticket": list(result)}
        row = self.backtester_row(case, baselines=True)
        lengths = set()
        for name in ("random", "global_frequency", "column_frequency"):
            ticket = row[f"{name}_prediction"]
            lengths.add(len(ticket))
            assert row[f"{name}_profit"] == self.helpers.jokerplus_ticket_profit(ticket[:6], result), f"Joker+ baseline {name}: its profit"
        assert len(lengths) == 1, f"Joker+ baselines of different lengths: {lengths}"
        # the value of the sign, by hand: the 1.50 refund one draw in twelve
        digits = [1, 1, 1, 1, 0, 9]
        refund = (self.helpers.jokerplus_ticket_profit(digits + [result[6]], result)
                  - self.helpers.jokerplus_ticket_profit(digits, result))
        assert abs(refund / 12.0 - spec["signValue"]) < 1e-9, f"the sign's value on a fair draw: {refund / 12.0}"
        return {"ticketValues": lengths.pop()}, {"ticketValues": 7}

    def game_label(self):
        """
        The scorers next to the Backtester under a control folder's name (the rest of finding SCO-ADD3): the month
        count of a Pick3 draw and the ensemble tuner's day score of a Keno draw, against the profit the exact name gives.
        """
        spec = self.fixture["properties"]["game-label"]
        cases = {case["id"]: case for case in self.fixture["cases"]}
        pick3, keno = cases[spec["cases"]["pick3"]], cases[spec["cases"]["keno"]]
        row = self.backtester_row(pick3, game=spec["labels"]["pick3"])
        assert self._row_profit(pick3, row) == pick3["expected"]["profit"], "the Backtester lost the profit under a folder name"
        money = self.months_module.draw_money(spec["labels"]["pick3"], self.helpers, pick3["id"], row)
        score, _ = self.ensemble.score_day([list(keno["ticket"]), list(keno["ticket"])], keno["result"], spec["labels"]["keno"],
                                           len(keno["ticket"]))
        return {("months", "game-label"): ({"profit": money[2] if money else None}, {"profit": pick3["expected"]["profit"]}),
                ("ensemble.score_day", "game-label"): ({"profit": score}, {"profit": keno["expected"]["profit"]})}

    def properties(self):
        """{(scorer, property id): (answer, expected)}."""
        return {("helpers.pick3_ticket_profit", "pick3-fair-value"): self.pick3_fair_value(),
                ("backtester.baselines", "jokerplus-baseline-sign"): self.jokerplus_baseline_sign(),
                **self.game_label()}


def found_divergences(fixture, answers, properties):
    """
    {(scorer, case): {"gives", "expects"}} - every difference between a Python scorer and the fixture today, from
    Scorers.answers() and Scorers.properties().
    """
    expected = {case["id"]: case["expected"] for case in fixture["cases"]}
    found = {}
    for scorer, by_case in answers.items():
        for case_id, answer in by_case.items():
            diff = divergence(expected[case_id], answer)
            if diff:
                found[(scorer, case_id)] = diff
    for (scorer, name), (answer, wanted) in properties.items():
        diff = divergence(dict(wanted, scored=True), answer)
        if diff:
            found[(scorer, name)] = diff
    return found


def python_scorers(fixture):
    """The scorer names this runner answers for: the fixture's Python list and the two property scorers."""
    return set(fixture["scorers"]["python"]) | {"helpers.pick3_ticket_profit", "backtester.baselines"}


def check_table(fixture, found, mine):
    """
    The recorded table against what the scorers give: returns the list of problems (empty when it holds).
    `mine` are the scorer names of this runner; the other runner's entries are not judged here.
    """
    problems = []
    recorded = {}
    for entry in fixture.get("KNOWN_DIVERGENCES") or []:
        missing = [key for key in ("scorer", "case", "gives", "expects", "finding") if key not in entry]
        if missing:
            problems.append(f"a table entry lacks {missing}: {entry}")
            continue
        if entry["scorer"] not in mine:
            continue
        key = (entry["scorer"], entry["case"])
        if key in recorded:
            problems.append(f"recorded twice: {key}")
        recorded[key] = entry
    for key in sorted(set(found) - set(recorded)):
        problems.append(f"NOT RECORDED: {key[0]} on {key[1]} gives {found[key]['gives']}, the fixture expects {found[key]['expects']}")
    for key in sorted(set(recorded) - set(found)):
        problems.append(f"NO LONGER GIVEN: {key[0]} on {key[1]} now agrees with the fixture - take its entry out of KNOWN_DIVERGENCES")
    for key in sorted(set(recorded) & set(found)):
        if recorded[key]["gives"] != found[key]["gives"] or recorded[key]["expects"] != found[key]["expects"]:
            problems.append(f"CHANGED: {key[0]} on {key[1]} gives {found[key]['gives']} (expects {found[key]['expects']}), "
                            f"recorded {recorded[key]['gives']} (expects {recorded[key]['expects']})")
    return problems


def check_fixture_shape(fixture):
    """The fixture itself: every game present, ids unique, every table entry naming a known scorer and case."""
    ids = [case["id"] for case in fixture["cases"]]
    assert len(ids) == len(set(ids)), "a case id twice"
    assert {case["game"] for case in fixture["cases"]} == set(GAMES), "a game without a case"
    names = set(fixture["scorers"]["python"]) | set(fixture["scorers"]["node"]) | {
        "helpers.pick3_ticket_profit", "backtester.baselines", "draws.pick3Bets"}
    known = set(ids) | set(fixture["properties"])
    for entry in fixture.get("KNOWN_DIVERGENCES") or []:
        assert entry.get("scorer") in names, f"the table names a scorer no runner has: {entry.get('scorer')}"
        assert entry.get("case") in known, f"the table names a case the fixture does not have: {entry.get('case')}"
    for case in fixture["cases"]:
        wanted = case["expected"]
        if wanted["scored"] is False:
            assert set(wanted) == {"scored"} and case["legal"] is not True, f"{case['id']}: an unscored case states no figure"
        else:
            assert case["legal"] is True and "hits" in wanted and "bet" in wanted, f"{case['id']}: a scored case states hits and bet"
            assert ("profit" in wanted and "stake" in wanted) == wanted["bet"], f"{case['id']}: stake and profit go with a bet"


# --- finding SCO-ADD3: the Backtester's game label ---------------------------------------------------------------------
def check_game_label(scorers, fixture):
    """
    A Pick3 or Keno history passed by a control folder or a label still gets its profit per scored draw
    (Backtester._payout_game, 2027-01-02), the exact production names answer as the exact test did, and the pin
    fails on the exact test. Returns what it showed, for the closing line.
    """
    backtester = scorers.backtester
    cases = {case["id"]: case for case in fixture["cases"]}
    labels = {
        "pick3-straight": ["/root/controls/pick3/synthetic-seed2026420001", os.path.join("controls", "pick3", "shuffled-seed7"),
                           "pick3-planted-edge3"],
        "keno-5-all": ["/root/controls/keno/synthetic-seed2026420001", "keno-fair-2"],
    }

    def profit_under(label, case):
        scorers._rows.clear()
        return scorers._row_profit(case, scorers.backtester_row(case, game=label))

    def baselines_day(label, game):
        """The Backtester's day with its three baselines on a made-up history of `game`, the game passed as `label`."""
        if game == "pick3":
            history, low, high, sizes = [[1, 2, 3], [4, 5, 6], [7, 8, 9], [0, 1, 2], [3, 4, 5], [1, 2, 3]], 0, 9, []
        else:   # keno: 20 different numbers of 1-70 a draw, one playable size
            history = [[(7 * draw + 3 * k) % 70 + 1 for k in range(20)] for draw in range(6)]
            low, high, sizes = 1, 70, [5]
        loader = _Ticket(None, 0, 0)
        loader.min_number, loader.max_number = low, high
        backtester._worker_ctx = {
            "data_loader_model": loader, "models": {}, "numbers": scorers.np.array(history), "generate_subsets": sizes,
            "skipLastColumns": 0, "include_baselines": True, "game": label, "special_column_count": 0, "collect_scores": False,
        }
        return backtester._backtest_single_day(len(history) - 1)

    def pin():
        for case_id, names in labels.items():
            case = cases[case_id]
            for label in names:
                profit = profit_under(label, case)
                assert profit == case["expected"]["profit"], f"{label}: profit {profit} for {case_id}, expected {case['expected']['profit']}"
            # the baselines too (2027-01-02, review of this check): they are the arms a row is compared with, and
            # their profit is written on two lines of their own - a folder name must give the day the exact name gives
            game = case["game"]
            exact_day = baselines_day(game, game)
            paid = sorted(key for key in exact_day if key.endswith("_profit"))
            assert len(paid) == 3, f"{game}: the three baselines carry a profit under the exact name, found {paid}"
            for label in names:
                day = baselines_day(label, game)
                lost = [key for key in paid if key not in day]
                assert not lost, f"{label}: the baselines lost {lost}"
                assert day == exact_day, f"{label}: the baselines' day differs from the day under the exact name {game!r}"
        return True

    pin()
    # the exact names, and no name: what the production callers pass (the tuners' GAME_CONFIG, the market rows)
    exact = lambda game: game if game in ("pick3", "keno") else None      # the test until 2027-01-02
    production = sorted(scorers.config) + ["cryptomonth", "sharesmonth", None, ""]
    for name in production:
        assert backtester._payout_game(name) == exact(name), f"{name!r}: the label reading moved a production game"
    assert backtester._payout_game("vikinglotto") is None and backtester._payout_game("/x/keno_old/pick3") == "pick3"
    # the pin fails on the old behaviour: with the exact test put back, a control folder gets no profit
    kept = backtester._payout_game
    backtester._payout_game = exact
    try:
        failed = False
        try:
            pin()
        except AssertionError:
            failed = True
    finally:
        backtester._payout_game = kept
        scorers._rows.clear()
    assert failed, "the game-label pin passes on the exact test: it pins nothing"
    return f"{sum(len(v) for v in labels.values())} folder and label names, {len(production)} production names"


def _self_check(show=False):
    fixture = load_fixture()
    check_fixture_shape(fixture)
    scorers = Scorers(fixture)
    answers, properties = scorers.answers(), scorers.properties()
    found = found_divergences(fixture, answers, properties)
    if show:
        for (scorer, case_id), diff in sorted(found.items()):
            print(json.dumps({"scorer": scorer, "case": case_id, "gives": diff["gives"], "expects": diff["expects"]}))
        return
    mine = python_scorers(fixture)
    problems = check_table(fixture, found, mine)
    assert not problems, "the scoring fixture and the scorers:\n  " + "\n  ".join(problems)
    # a divergence taken out of the table fails, and so does one that changed: the table pins each exactly
    if found:
        key = sorted(found)[0]
        without = dict(fixture, KNOWN_DIVERGENCES=[e for e in fixture["KNOWN_DIVERGENCES"] if (e["scorer"], e["case"]) != key])
        assert any(p.startswith("NOT RECORDED") for p in check_table(without, found, mine)), "an unrecorded divergence passes"
        stale = {k: v for k, v in found.items() if k != key}
        assert any(p.startswith("NO LONGER GIVEN") for p in check_table(fixture, stale, mine)), "a stale entry passes"
    label = check_game_label(scorers, fixture)
    cells = scorers.keno_payout_table()
    stated = sum(1 for by_case in answers.values() for answer in by_case.values() if answer is not None) + len(properties)
    recorded = sum(1 for e in fixture["KNOWN_DIVERGENCES"] if e["scorer"] in mine)
    print(f"ScoringFixture self-check OK: {len(fixture['cases'])} cases, {len(answers)} scorers, {stated} answers, "
          f"{stated - len(found)} agree with the fixture, {len(found)} differ exactly as the "
          f"{recorded} recorded entries of KNOWN_DIVERGENCES say; the Backtester's game label holds ({label}); "
          f"Keno's payout table holds ({cells} cells)")


if __name__ == "__main__":
    _self_check(show="--divergences" in sys.argv[1:])
