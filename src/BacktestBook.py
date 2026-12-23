"""
The book of a deep-learning backtest (17 Dec 2026): what each retrain's ticket did on the draw it was made for.

A deep-learning backtest (RunBacktest.run_deep_learning) is scored on its validation loss. A row that trains on every
draw (validation share 0, src/ValidationSplit.py) has none: its tickets are then all there is to read, and a try can
only be set beside its reference (backtests.js) on them. Until this day the record held one total - the tuner's
Helpers.calculate_profit over the whole run - and nothing per draw.

THE PAIRING. The retrain of draw i is fitted on the draws before i (skipRows = draws - i,
HyperoptDeepLearning.process_single_history_entry) and its ticket is its forecast of draw i. The book sets that
ticket against draw i: N draws, N tickets - the walk-forward pairing, the statistical backtests' (src/Backtester.py).
The tuner's own total is on the same pairing since 17 Dec 2026 (unit_total, called by HyperoptDeepLearning.predict).
Until then the tuner linked each day file's ticket into the next day's file, as the pipeline's day files are, and
totalled that with Helpers.calculate_profit: the same tickets one draw late, N - 1 of them. Nothing leaked either
way. A record or a trial without hits_pairing = "same draw" holds that older total.

PER DRAW (draw_book), from the day's ticket rows and the drawn result:
  profit   euro, on the games with a payout table (keno, pick3, Joker+): the sum of Helpers' ticket profit over the
           rows that are a bet, exactly as calculate_profit adds them (keno: each subset of 5 to 10 numbers is a bet of
           1 EUR, the 20-number row is none; pick3: the four bet types on one ticket; Joker+: one ticket)
  hits     the numbers matched by the first row (the model's own ticket), main pool only, on the card's scale
           (src/RowChance.py): the numbers in common for the set games, keno's 20-number row and pick3 (a digit counts
           whichever its place, the report's separate digits-shared column), the leading plus the trailing run for Joker+
  numbers  the different numbers that row played that can be drawn - what hits can reach: a repeated number counts
           once, as it does in hits (Joker+: its positions)
  ticket, result  that row's main numbers and the drawn main numbers
OVER THE RUN (totals): the sums, and for the numbers matched what fair draws give these very tickets
(RowChance.draw_pmf): the expected total and the exact P(total >= the run's).

    python3 -m src.BacktestBook     # self-check
"""

import math

try:
    from src import RowChance as rowChance
except ImportError:      # imported from inside src/
    import RowChance as rowChance

PAIRING = "same draw"


def pays(game):
    """The games Helpers.calculate_profit books in euro, by its own tests on the name."""
    text = str(game or "").lower()
    return "keno" in text or "pick3" in text or "jokerplus" in text


def _rows(prediction):
    """The ticket rows of a day file's newPrediction ([{name, predictions: [row, ...]}])."""
    rows = []
    for model in prediction or []:
        if isinstance(model, dict):
            rows.extend(row for row in (model.get("predictions") or []) if row)
    return rows


def _row_value(game, row, real_result, helpers):
    """What Helpers.calculate_profit adds for one row: euro on a payout game (None: not a bet), else main-pool hits."""
    text = str(game or "").lower()
    if "keno" in text:
        return helpers.keno_ticket_profit(row, set(real_result))
    if "pick3" in text:
        return helpers.pick3_ticket_profit(row, real_result)
    if "jokerplus" in text:
        return helpers.jokerplus_ticket_profit(row, real_result)
    main_count, special_count = helpers.main_special_split(game, real_result)
    mains, _ = helpers.split_ticket(row, main_count, special_count)
    return len(set(map(int, mains)) & set(map(int, real_result[:main_count])))


def draw_book(game, prediction, real_result, helpers):
    """One draw: {"profit", "bets", "hits", "numbers", "ticket", "result", "pmf", "unit"} or None without a ticket or
    a result. unit is the amount calculate_profit adds for this ticket on this result; pmf the fair-draw distribution
    of hits for this ticket (None for a game RowChance does not know)."""
    rows = _rows(prediction)
    if not rows or not real_result:
        return None
    real = [int(v) for v in real_result]
    unit, bets = 0, 0
    for row in rows:
        value = _row_value(game, row, real, helpers)
        if value is not None:
            unit += value
            bets += 1
    main_count, special_count = helpers.main_special_split(game, real)
    mains, _ = helpers.split_ticket(rows[0], main_count, special_count)
    ticket = [int(v) for v in mains]
    drawn = real[:main_count]
    kind = rowChance.kind_of(game)
    if kind == "joker":
        hits, numbers = rowChance.joker_hits(ticket, drawn), len(ticket)
    else:
        hits = len(set(ticket) & set(drawn))
        # as RowChance.draw_pmf counts the ticket: its different numbers, inside the game's range on a set game
        low, high = rowChance.GAMES[game][1:3] if kind == "set" else (None, None)
        numbers = len({v for v in ticket if low is None or low <= v <= high})
    pmf = rowChance.draw_pmf(game, ticket, len(drawn)) if kind in ("set", "pick3", "joker") else None
    pay = pays(game)
    return {"profit": round(float(unit), 2) if pay and bets else None, "bets": bets if pay else None, "hits": hits,
            "numbers": numbers, "ticket": ticket, "result": drawn, "pmf": pmf, "unit": unit}


def book(game, tickets, results, helpers):
    """The run: draw i's ticket against draw i's result, one entry a draw (None where there is no ticket)."""
    return [draw_book(game, ticket, result, helpers) for ticket, result in zip(tickets, results)]


def unit_total(game, tickets, results, helpers):
    """The run's total as Helpers.calculate_profit counts a ticket - euro on a payout game, main-pool hits of every
    row elsewhere - with each draw's ticket on that draw (the deep-learning tuner's "hits")."""
    return sum(entry["unit"] for entry in book(game, tickets, results, helpers) if entry)


def line(entry):
    """What a day line of the record holds of a draw's book (RunBacktest.run_deep_learning)."""
    if not entry:
        return {"hits": None}
    out = {"hits": entry["hits"], "numbers": entry["numbers"], "ticket": entry["ticket"], "result": entry["result"]}
    if entry["profit"] is not None:
        out["profit"] = entry["profit"]
    return out


def totals(game, entries):
    """Over the draws given (the caller leaves the lockbox draws out): {"hits" (euro on a payout game, else the numbers
    matched), "hits_draws", "matched", "numbers", "matched_draws", "matched_chance", "matched_p"}; None without a
    booked draw."""
    booked = [e for e in entries if e]
    if not booked:
        return None
    out = {"matched": sum(e["hits"] for e in booked), "numbers": sum(e["numbers"] for e in booked),
           "matched_draws": len(booked), "matched_chance": None, "matched_p": None}
    if all(e["pmf"] is not None for e in booked):
        tail = rowChance.Tail()
        for e in booked:
            tail.add(e["pmf"], e["hits"])
        out["matched_chance"] = round(tail.mean, 2)
        out["matched_p"] = float(f"{tail.p():.3g}")
    if pays(game):
        profits = [e["profit"] for e in booked if e["profit"] is not None]
        out["hits"] = round(math.fsum(profits), 2) if profits else None
        out["hits_draws"] = len(profits)
    else:
        out["hits"] = float(out["matched"])
        out["hits_draws"] = len(booked)
    return out


def _self_check():
    import json
    import os
    import tempfile
    try:
        from src.Helpers import Helpers
    except ImportError:
        from Helpers import Helpers
    helpers = Helpers()

    def day(rows):
        return [{"name": "Model", "predictions": rows}]

    # pick3: a digit counts whichever its place; the profit is the four bet types on one ticket
    b = draw_book("pick3", day([[1, 2, 3]]), [3, 2, 1], helpers)
    assert b["hits"] == 3 and b["numbers"] == 3 and b["ticket"] == [1, 2, 3] and b["result"] == [3, 2, 1]
    assert b["profit"] == helpers.pick3_ticket_profit([1, 2, 3], [3, 2, 1]) == 76 and b["bets"] == 1
    assert draw_book("pick3", day([[7, 7, 7]]), [1, 2, 3], helpers)["profit"] == -3      # a triple cannot play box
    twice = draw_book("pick3", day([[1, 1, 2]]), [1, 5, 5], helpers)
    assert twice["hits"] == 1 and twice["numbers"] == 2 and twice["ticket"] == [1, 1, 2]      # a repeated digit counts once
    straight = draw_book("pick3", day([[7, 7, 7]]), [7, 7, 7], helpers)
    assert straight["hits"] == 1 and straight["numbers"] == 1 and len(straight["pmf"]) == 2
    # Joker+: the leading plus the trailing run, the sign apart
    j = draw_book("jokerplus", day([[1, 2, 3, 4, 5, 6, 3]]), [1, 2, 0, 0, 5, 6, 3], helpers)
    assert j["hits"] == 4 and j["numbers"] == 6 and j["ticket"] == [1, 2, 3, 4, 5, 6] and j["result"] == [1, 2, 0, 0, 5, 6]
    assert j["profit"] == helpers.jokerplus_ticket_profit([1, 2, 3, 4, 5, 6, 3], [1, 2, 0, 0, 5, 6, 3])
    # lotto: six numbers against the six drawn, the bonus is no hit; no payout table, so no profit
    lo = draw_book("lotto", day([[1, 2, 3, 4, 5, 45]]), [1, 2, 3, 10, 11, 12, 45], helpers)
    assert lo["hits"] == 3 and lo["numbers"] == 6 and lo["profit"] is None and lo["bets"] is None and lo["unit"] == 3
    assert lo["result"] == [1, 2, 3, 10, 11, 12]
    # euromillions: the stars are no main numbers
    em = draw_book("euromillions", day([[1, 2, 3, 4, 5, 1, 2]]), [1, 2, 30, 40, 50, 1, 2], helpers)
    assert em["hits"] == 2 and em["numbers"] == 5 and em["ticket"] == [1, 2, 3, 4, 5]
    # keno: the hits are the 20-number row's, the profit the subsets' (the 20-number row is no bet)
    drawn = list(range(1, 21))
    row20 = list(range(1, 11)) + list(range(41, 51))
    ke = draw_book("keno", day([row20, [1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 41]]), drawn, helpers)
    assert ke["hits"] == 10 and ke["numbers"] == 20 and ke["bets"] == 2
    # a number that cannot be drawn, or one played twice, is not a number played
    odd = draw_book("keno", day([[1, 1, 2, 75] + list(range(30, 46))]), drawn, helpers)
    assert odd["hits"] == 2 and odd["numbers"] == 18 and len(odd["pmf"]) == 19
    assert ke["profit"] == helpers.keno_ticket_profit([1, 2, 3, 4, 5], set(drawn)) + helpers.keno_ticket_profit([1, 2, 3, 4, 5, 41], set(drawn))
    assert draw_book("keno", day([row20]), drawn, helpers)["profit"] is None       # no subset: nothing was bet
    # no ticket or no result: not a zero
    assert draw_book("pick3", None, [1, 2, 3], helpers) is None and draw_book("pick3", day([]), [1, 2, 3], helpers) is None
    assert draw_book("pick3", day([[1, 2, 3]]), [], helpers) is None
    assert line(None) == {"hits": None} and "pmf" not in line(b) and line(b)["profit"] == 76 and "profit" not in line(lo)

    # totals: the sums and the fair-draw figures of these tickets
    run = book("pick3", [day([[1, 2, 3]]), None, day([[4, 4, 4]])], [[3, 2, 1], [0, 0, 0], [1, 2, 3]], helpers)
    assert run[1] is None
    t = totals("pick3", run)
    assert t["hits"] == 76 - 3 and t["hits_draws"] == 2 and t["matched"] == 3 and t["numbers"] == 4 and t["matched_draws"] == 2
    # three distinct digits expect 0.813 of three drawn, one digit 0.271
    assert abs(t["matched_chance"] - (0.813 + 0.271)) < 0.01 and 0 < t["matched_p"] < 0.2
    assert totals("pick3", [None, None]) is None
    tl = totals("lotto", [lo, lo])
    assert tl["hits"] == 6.0 and tl["hits_draws"] == 2 and abs(tl["matched_chance"] - 1.6) < 1e-9 and tl["numbers"] == 12
    assert totals("keno", [draw_book("keno", day([row20]), drawn, helpers)])["hits"] is None

    # unit_total is Helpers.calculate_profit with each ticket on its own draw: day files that hold a draw and the
    # ticket made for it give the same total. Linked as the tuner linked them until 17 Dec 2026 - each ticket in the
    # next day's file - calculate_profit gives the total of ticket i - 1 against draw i, another figure.
    cases = {
        "pick3": ([[[1, 2, 3]], [[3, 2, 1]], [[7, 7, 7]], [[1, 2, 9]]], [[9, 9, 9], [1, 2, 3], [3, 1, 2], [7, 7, 7]]),
        "jokerplus": ([[[1, 2, 3, 4, 5, 6, 3]], [[0, 0, 0, 0, 0, 0, 1]], [[1, 2, 3, 4, 5, 6, 2]]],
                      [[9, 9, 9, 9, 9, 9, 0], [1, 2, 3, 0, 5, 6, 3], [0, 0, 1, 1, 0, 0, 5]]),
        "keno": ([[row20, [1, 2, 3, 4, 5]], [row20, [1, 2, 3, 4, 5, 6, 7]], [row20]], [drawn, drawn, drawn]),
        "lotto": ([[[1, 2, 3, 4, 5, 6]], [[7, 8, 9, 10, 11, 12]], [[1, 2, 3, 4, 5, 6]]],
                  [[1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 20, 21, 22, 4], [7, 8, 9, 30, 31, 32, 10]]),
        "euromillions": ([[[1, 2, 3, 4, 5, 1, 2]], [[6, 7, 8, 9, 10, 3, 4]]], [[1, 2, 3, 4, 5, 1, 2], [1, 2, 30, 40, 50, 6, 7]]),
    }

    def files_total(game, results, ticket_of):
        with tempfile.TemporaryDirectory() as root:
            folder = os.path.join(root, "data", "hyperOptCache", game)
            os.makedirs(folder)
            for i, result in enumerate(results):
                with open(os.path.join(folder, f"2026-1-{i + 1}.json"), "w") as handle:
                    json.dump({"realResult": result, "currentPrediction": ticket_of(i)}, handle)
            return helpers.calculate_profit(name=game, path=root)

    for game, (rows, results) in cases.items():
        tickets = [day(r) for r in rows]
        same = unit_total(game, tickets, results, helpers)
        assert files_total(game, results, lambda i: tickets[i]) == same, game
        late = sum(draw_book(game, tickets[i - 1], results[i], helpers)["unit"] for i in range(1, len(results)))
        assert files_total(game, results, lambda i: tickets[i - 1] if i else []) == late, game
    pick3 = cases["pick3"]
    assert unit_total("pick3", [day(r) for r in pick3[0]], pick3[1], helpers) != sum(
        draw_book("pick3", day(pick3[0][i - 1]), pick3[1][i], helpers)["unit"] for i in range(1, 4))
    assert unit_total("pick3", [None, day([[1, 2, 3]])], [[1, 2, 3], [1, 2, 3]], helpers) == 676      # no ticket: no figure
    print("BacktestBook self-check OK")


if __name__ == "__main__":
    _self_check()
