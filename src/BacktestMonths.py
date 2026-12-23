"""
The backtest record's month arithmetic (roadmap item 13, decided 21 and 22 Nov 2026).

A row's record is: in how many of ten past calendar months did playing its ticket on every draw end in profit.
This module holds what needs no model and no backtest - which months, a backtested draw's stake and profit, a
month's totals, and the same months played with random tickets - so it can be checked on its own. BacktestRecord.py
runs the backtests and writes the files; backtestRecord.js reads them for the pages.

  the months      the ten newest complete calendar months that do not touch the lockbox (lockbox.json): its days
                  stay shut, so a month with one of them is left out and an older month takes its place.
  a draw's money  Keno: every playable sub-selection the row serves is one 1 EUR bet. Pick3: the ticket on all bet
                  types (4 EUR, 3 for a triple). Joker+: one 1.50 EUR ticket. Lotto, EuroMillions, EuroDreams,
                  Vikinglotto: one grid at the draw's price against the draw's own prize table (src/PrizeTables.py);
                  a draw without a table is not played (counted as `unscored`).
  random tickets  SIMS random players per kind of play (a game's one ticket; for Keno one per ticket size), each
                  month's total per player kept. A row's reference is the average number of months in profit over
                  those players; a combination's is the same over the sums of as many players as it has members.
                  One random ticket's own count would be luck (decided 22 Nov 2026).
  the clean months  a month counts only when the row's settings were not chosen on its draws (decision 2026-12-22,
                  "read forward only"; built 2026-12-23): choice_sources and month_marks below. The other months are
                  still backtested and shown, marked, and stay out of every count.

    python3 -m src.BacktestMonths      # self-check (in npm test)
"""

from __future__ import annotations

import zlib
from datetime import date

MONTHS = 10
SIMS = 400
KENO_SIZES = (5, 6, 7, 8, 9, 10)
PRIZE_GAMES = ("lotto", "euromillions", "eurodreams", "vikinglotto")
# the offsets that keep two plays of one member, and two members of one combination, on different random players
# (backtestRecord.js uses the same two numbers)
MEMBER_STEP, PLAY_STEP = 53, 17


def month_of(day):
    return str(day)[:7]


def previous_month(month):
    year, number = int(month[:4]), int(month[5:7])
    return f"{year - 1}-12" if number == 1 else f"{year}-{number - 1:02d}"


def month_span(month):
    """(first day, last day) of YYYY-MM, as ISO days."""
    year, number = int(month[:4]), int(month[5:7])
    following = date(year + 1, 1, 1) if number == 12 else date(year, number + 1, 1)
    return f"{month}-01", date.fromordinal(following.toordinal() - 1).isoformat()


def wanted_months(today, lockbox=None, count=MONTHS):
    """The `count` newest complete calendar months before `today` (ISO day) that hold no lockbox day, oldest first."""
    shut_from, shut_to = (lockbox or {}).get("from"), (lockbox or {}).get("to")
    months, month = [], previous_month(month_of(today))
    while len(months) < count:
        first, last = month_span(month)
        if not (shut_from and shut_to and first <= shut_to and last >= shut_from):
            months.append(month)
        month = previous_month(month)
    return months[::-1]


def segments(months):
    """Runs of months that follow each other: [(first day, last day, [months])] - one backtest each."""
    runs = []
    for month in sorted(months):
        if runs and previous_month(month) == runs[-1][-1]:
            runs[-1].append(month)
        else:
            runs.append([month])
    return [(month_span(run[0])[0], month_span(run[-1])[1], run) for run in runs]


def draw_money(game, helpers, name, row, prize=None, typical=None, bonus=None):
    """
    (bets, stake, profit, plays) of one backtested draw for the model `name` (a Backtester result row), or None when
    the draw cannot be played (no prize table, not a full grid, no playable keno sub-selection).
    `plays`: the kinds of play made - the keno ticket sizes as strings, else ["ticket"].
    """
    ticket = row.get(f"{name}_prediction")
    if game == "keno":
        sizes = [size for size in KENO_SIZES if isinstance(row.get(f"{name}_subset_{size}_profit"), (int, float))]
        if not sizes:
            return None
        return len(sizes), float(len(sizes)), float(sum(row[f"{name}_subset_{size}_profit"] for size in sizes)), [str(s) for s in sizes]
    if game == "pick3":
        profit = row.get(f"{name}_profit")
        if not isinstance(profit, (int, float)) or not ticket:
            return None
        cost = helpers.PAYOUT_TABLE_PICK3["bet_cost"]
        return 1, float((3 if len(set(ticket)) == 1 else 4) * cost), float(profit), ["ticket"]
    if game == "jokerplus":
        profit = row.get(f"{name}_profit")
        if not isinstance(profit, (int, float)):
            return None
        return 1, 1.5, float(profit), ["ticket"]
    if game in PRIZE_GAMES:
        from src import PrizeTables
        numbers, stars = PrizeTables.GRID[game]
        if not ticket or len(ticket) != numbers + stars:
            return None
        main_hits = row.get(f"{name}_hits")
        if game == "lotto":
            special_hits = int(bonus is not None and int(bonus) in set(map(int, ticket)))
        else:
            special_hits = row.get(f"{name}_special_hits")
        if main_hits is None or special_hits is None:
            return None
        profit = PrizeTables.hits_profit(game, int(main_hits), int(special_hits), prize, typical)
        if profit is None:
            return None
        return 1, PrizeTables.grid_price(game, prize), float(profit), ["ticket"]
    return None


def month_totals(lines, months):
    """{month: {draws, bets, stake, profit, unscored}} from [(day, money or None)], for the wanted months only."""
    out = {month: {"draws": 0, "bets": 0, "stake": 0.0, "profit": 0.0, "unscored": 0} for month in months}
    for day, money in lines:
        month = out.get(month_of(day))
        if month is None:
            continue
        if money is None:
            month["unscored"] += 1
            continue
        month["draws"] += 1
        month["bets"] += money[0]
        month["stake"] += money[1]
        month["profit"] += money[2]
    for month in out.values():
        month["stake"], month["profit"] = round(month["stake"], 2), round(month["profit"], 2)
    return out


def profit_months(months):
    """How many of the months ended in profit, among those with a played draw: (in profit, played)."""
    played = [m for m in months.values() if m.get("draws")]
    return sum(1 for m in played if m["profit"] > 0), len(played)


def next_month(month):
    return month_of(date.fromordinal(date.fromisoformat(month_span(month)[1]).toordinal() + 1))


# --- which months the settings were chosen on (decision 2026-12-22, built 2026-12-23) --------------------------------
# The tuners score a trial on up to 360 past draws, which covers the ten months of the record: a count over them says
# how well the settings fit those draws, not what the row would have earned. So every month is marked for the settings
# the row was backtested with:
#   clean    no value was chosen on its draws: the only months that count
#   tuned    the window of the gate decision that installed the settings holds one of its days
#   unknown  something was chosen up to a known day, on days nobody kept: counted as tuned on
# The rule per value a row's backtest used:
#   - a code default, and a value set by hand on Admin > Parameters, was not chosen on the draws: clean. Not so for a
#     value set after a try of it in a backtest (the override's note says so), nor for the values the default search
#     fixes: those were settled on SEARCH_REVIEWED from a review of the past trials, on windows that reached into these
#     months - both unknown up to that day;
#   - a value of the tuned file goes by the row's gate record. "replaced" and "reverted" chose it on that run's window.
#     Where the study also held trials of earlier runs the sampler had learned from their windows, which the record
#     does not name: the months before the window are unknown. "kept" chose nothing new: the choice is the install the
#     record follows ("installed", src/TuningGate.py), and without one the settings are older than the record: unknown
#     up to it. That a setting survived later tunings is not a choice on their days (the gate's servedScoreOos reads it
#     the same way), but it is said beside the count;
#   - a value of the file without a gate record, or not the one its record left served: unknown up to the day it was
#     first seen here.
# A row is judged by its worst value. The first clean month is the first one that starts after the newest choice.
CLEAN, TUNED, UNKNOWN = "clean", "tuned", "unknown"
SEARCH_REVIEWED = "2026-12-22"   # the day the default search's fixed values were settled from the past trials
TRIED_NOTE = "tried in backtest"   # how a manual value taken over from a backtest's try is noted (config/paramOverrides.json)


def _day(value):
    """The ISO day of a date or timestamp text, else None."""
    text = str(value or "")[:10]
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError:
        return None


def window_start(days, through, count):
    """The first of the `count` newest draw days up to `through`: where a tuning run's window began; None when unknown."""
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        return None
    before = sorted({d for d in days if d <= through})
    return before[-min(count, len(before))] if before else None


def choice_sources(values, from_default, tuned, gate, overrides, fixed, days, today, earlier=None):
    """
    What the settings a row was backtested with were chosen on: [{"kind": "tuned" | "unknown", "from": ISO day or None
    (as far back as the record goes), "through": ISO day, "why": text}], empty when nothing was chosen on the draws.

      values, from_default  the settings the backtest used, and the names it took from the code default
      tuned, gate           the game's bestParams file and the row's record in its tuningGate
      overrides             the game's manual values ({key: {"value", "at", "note"}})
      fixed                 {name: value} the default search fixes for this game
      days                  the game's draw days (ISO)
      earlier               the row's marks of the run before (its "tunedOn"), when they are of the same settings
    """
    gate = gate if isinstance(gate, dict) else {}
    defaults, sources, own = set(from_default or []), [], []
    reviewed = False
    for name, value in (values or {}).items():
        manual = (overrides or {}).get(name)
        if isinstance(manual, dict) and "value" in manual:
            if TRIED_NOTE in str(manual.get("note") or ""):
                sources.append({"kind": UNKNOWN, "from": None, "through": _day(manual.get("at")) or today,
                                "why": "a value was set by hand after a backtest of it"})
            continue
        if name in (fixed or {}) and fixed[name] == value:
            reviewed = True   # and, when the file holds it, its gate record still counts below
        if name not in defaults:
            own.append(name)
    if reviewed:
        sources.append({"kind": UNKNOWN, "from": None, "through": SEARCH_REVIEWED,
                        "why": f"a value was fixed on {SEARCH_REVIEWED} from a review of past tuning trials"})
    if not own:
        return sources
    decided, decision = _day(gate.get("date")), gate.get("decision")
    chosen = decision in ("replaced", "reverted")
    left = gate.get("served_params") if isinstance(gate.get("served_params"), dict) else {}
    # a run's best trial applied by hand carries the record of a gate that kept the others: its served_params are not it
    applied = gate.get("applied") if isinstance(gate.get("applied"), dict) else {}
    moved = applied.get("what") != "challenger" and any(name in left and left[name] != (tuned or {}).get(name) for name in own)
    if decided is None or moved:
        seen = _day((earlier or {}).get("firstSeen"))
        sources.append({"kind": UNKNOWN, "from": None, "through": seen or today, "firstSeen": seen or today,
                        "why": "the settings are not the ones the last tuning left" if moved else "there is no record of how the settings were chosen"})
        return sources
    if chosen:
        # the newest draw the run scored (this decision's own install carries it). The window is counted back from there:
        # by the time the marks are written the draw of the decision's own evening is in the history too, and counted
        # from the decision's day the window would begin a draw late - its oldest draw's month would pass for clean.
        last = _day((gate.get("installed") or {}).get("through_date")) if isinstance(gate.get("installed"), dict) else None
        ends = [decided] + [d for d in (_day(applied.get("at")), last) if d]
        start = window_start(days, min(decided, last or decided), gate.get("window_days"))
        if start is None:
            sources.append({"kind": UNKNOWN, "from": None, "through": max(ends), "why": f"the settings were chosen on {decided}, on a window the record does not give"})
            return sources
        # "decided" names the run whose window this is: a later record of the same install no longer carries it
        sources.append({"kind": TUNED, "from": start, "through": max(ends), "decided": decided,
                        "why": f"the settings were chosen on {decided} on the draws since {start}"})
        run, study = gate.get("run_trials"), gate.get("study_trials")
        alone = isinstance(gate.get("design"), dict) or (isinstance(run, int) and isinstance(study, int) and study <= run)
        if not alone:
            sources.append({"kind": UNKNOWN, "from": None, "through": start, "decided": decided,
                            "why": "the search had learned from earlier runs on older draws"})
        return sources
    installed = gate.get("installed") if isinstance(gate.get("installed"), dict) else {}
    on = _day(installed.get("date"))
    if on and installed.get("kind") == "installed":
        window = [dict(s) for s in (earlier or {}).get("window") or [] if s.get("decided") == on]
        return sources + (window or [{"kind": UNKNOWN, "from": None, "through": max(on, _day(installed.get("through_date")) or on),
                                      "why": f"the settings were chosen on {on}, on a window no longer on record"}])
    sources.append({"kind": UNKNOWN, "from": None, "through": max(on, _day(installed.get("through_date")) or on) if on else decided,
                    "why": f"the settings are from before {on or decided}, chosen on days not on record"})
    return sources


def month_marks(months, sources, lockbox=None):
    """({month: "clean" | "tuned" | "unknown"}, the first clean month - None when nothing was chosen on the draws)."""
    marks = {}
    for month in months:
        first, last = month_span(month)
        hit = {s["kind"] for s in sources if first <= s["through"] and (s.get("from") is None or last >= s["from"])}
        marks[month] = TUNED if TUNED in hit else UNKNOWN if hit else CLEAN
    if not sources:
        return marks, None
    shut_from, shut_to = (lockbox or {}).get("from"), (lockbox or {}).get("to")
    month = next_month(month_of(max(s["through"] for s in sources)))
    while shut_from and shut_to and month_span(month)[0] <= shut_to and month_span(month)[1] >= shut_from:
        month = next_month(month)
    return marks, month


def tuned_on(months, values, from_default, tuned, gate, overrides, fixed, days, today, lockbox=None, earlier=None):
    """A row's "tunedOn" in the record file: the mark of each month, the first clean month, and why."""
    sources = choice_sources(values, from_default, tuned, gate, overrides, fixed, days, today, earlier)
    marks, first = month_marks(months, sources, lockbox)
    out = {"marks": marks, "firstClean": first, "through": max((s["through"] for s in sources), default=None),
           "why": "; ".join(dict.fromkeys(s["why"] for s in sources)) or None}
    seen = [s["firstSeen"] for s in sources if s.get("firstSeen")]
    if seen:
        out["firstSeen"] = seen[0]
    window = [s for s in sources if s.get("decided")]
    if window:
        out["window"] = window
    return out


def clean_months(entry):
    """The totals of a row's months that count: {month: totals} - none for an entry without marks (written before 2026-12-23)."""
    marks = ((entry or {}).get("tunedOn") or {}).get("marks") or {}
    return {m: t for m, t in ((entry or {}).get("months") or {}).items() if marks.get(m) == CLEAN}


def special_range(draws, mains):
    """(lowest, highest) special value seen in the draws' columns after the first `mains` - the range a random special is drawn from."""
    values = [int(v) for draw in draws for v in draw[mains:]]
    return (min(values), max(values)) if values else None


def special_rule_range(game):
    """
    (lowest, highest) special value today's rules draw for a game with special column(s) - the range a random special is
    drawn from - or None for a game without one (21 Dec 2026: Helpers.special_rule_labels). Until then the range was
    special_range of the game's last 300 draws, which still held VikingLotto's vikings of 6-8 from before 9 Jun 2021:
    the random players picked their viking from 1-8 while the draws used 1-5, and the reference every VikingLotto row
    was compared with came out about a sixth too low.
    """
    from src.Helpers import Helpers
    helpers = Helpers()
    if game not in helpers.SPECIAL_COLUMN_COUNTS:
        return None
    labels = helpers.special_rule_labels(game)
    return int(min(labels)), int(max(labels))


def random_month(game, helpers, month, draws, config, prizes=None, typical=None, specials=None, sims=SIMS):
    """
    {play: [each random player's total for the month]} over the month's draws (each a full row in drawn order, with its
    ISO day first: (day, values)). Seeded by game and month, so a month is the same whenever it is simulated.
    `config`: the game's GAME_CONFIG entry; `specials`: special_rule_range of the game (today's rules).
    """
    import numpy as np
    rng = np.random.default_rng(zlib.crc32(f"{game}|{month}".encode()))
    low, high, size = int(config["min"]), int(config["max"]), int(config["draw_size"])
    plays = [str(s) for s in KENO_SIZES] if game == "keno" else ["ticket"]
    totals = {play: [0.0] * sims for play in plays}
    for day, values in draws:
        values = [int(v) for v in values]
        entry = (prizes or {}).get(day) if game in PRIZE_GAMES else None
        if game in PRIZE_GAMES and (not entry or not entry.get("price") or not entry.get("tiers")):
            continue   # not played by the rows either
        for sim in range(sims):
            if game == "keno":
                for play in plays:
                    ticket = rng.choice(np.arange(low, high + 1), size=int(play), replace=False)
                    totals[play][sim] += helpers.keno_ticket_profit([int(n) for n in ticket], values)
            elif game == "pick3":
                totals["ticket"][sim] += helpers.pick3_ticket_profit([int(n) for n in rng.integers(low, high + 1, size=3)], values)
            elif game == "jokerplus":
                sign = int(rng.integers(specials[0], specials[1] + 1))
                ticket = [int(n) for n in rng.integers(0, 10, size=6)] + [sign]
                totals["ticket"][sim] += helpers.jokerplus_ticket_profit(ticket, values)
            else:
                from src import PrizeTables
                numbers, stars = PrizeTables.GRID[game]
                mains = set(int(n) for n in rng.choice(np.arange(low, high + 1), size=numbers, replace=False))
                real_mains, real_specials = set(values[:size]), set(values[size:])
                if game == "lotto":
                    special_hits = len(mains & real_specials)
                else:
                    picked = set(int(n) for n in rng.choice(np.arange(specials[0], specials[1] + 1), size=stars, replace=False))
                    special_hits = len(picked & real_specials)
                totals["ticket"][sim] += PrizeTables.hits_profit(game, len(mains & real_mains), special_hits, entry, typical)
    return {play: [round(v, 2) for v in series] for play, series in totals.items()}


def random_count(random_months, members, months=None):
    """
    The average number of months in profit over the random players, for `members` = [[plays of member 1], ...]:
    player s of a month is the sum of each member's plays, every play on a player of its own (the offsets above).
    None when a month or a play has no simulation. backtestRecord.js computes the same.
    """
    months = sorted(months or random_months)
    if not months or not members:
        return None
    total, sims = 0, None
    for month in months:
        plays = random_months.get(month)
        if not plays:
            return None
        sims = min(len(series) for series in plays.values())
        for sim in range(sims):
            value = 0.0
            for m, member in enumerate(members):
                for p, play in enumerate(member):
                    series = plays.get(play)
                    if series is None:
                        return None
                    value += series[(sim + m * MEMBER_STEP + p * PLAY_STEP) % sims]
            total += value > 0
    return round(total / sims, 2) if sims else None


def _choice_check():
    """The months a row's settings were chosen on (2026-12-23): every origin of a setting, and what counts."""
    months = ["2025-11"] + [f"2026-{n:02d}" for n in range(3, 12)]
    box = {"from": "2025-12-01", "to": "2026-02-28"}
    start = date(2024, 1, 1).toordinal()
    days = [date.fromordinal(start + i).isoformat() for i in range(date(2026, 12, 19).toordinal() - start)]   # daily, to 18 Dec 2026
    today, mine = "2026-12-23", {"alpha": 0.4, "order": 2}

    def marks(gate, values=mine, default=(), tuned=mine, overrides=None, fixed=None, earlier=None, day=today):
        return tuned_on(months, values, default, tuned, gate, overrides, fixed, days, day, box, earlier)
    kinds = lambda got: "".join({CLEAN: "c", TUNED: "t", UNKNOWN: "u"}[got["marks"][m]] for m in months)
    run = {"date": "2026-12-19T12:00:00+00:00", "window_days": 360, "run_trials": 8, "study_trials": 8, "served_params": mine}

    # the search defaults' 360 draws reach back to 24 Dec 2025: every month of the record but November 2025 is tuned on
    new = {**run, "decision": "replaced", "installed": {"date": run["date"], "kind": "installed", "through_date": "2026-12-18"}}
    whole = marks(new)
    assert kinds(whole) == "cttttttttt" and whole["firstClean"] == "2027-01" and whole["through"] == "2026-12-19", whole
    assert window_start(days, "2026-12-19", 360) == "2025-12-24" and kinds(marks({**new, "window_days": 420})) == "t" * 10
    # a window of 90 draws: the months before it are clean for a study of this run alone, unknown when the sampler had
    # earlier runs to learn from (every record of before 22 Dec 2026)
    short = {**new, "window_days": 90}
    assert window_start(days, "2026-12-19", 90) == "2026-09-20" and kinds(marks(short)) == "ccccccc" + "ttt", kinds(marks(short))
    # the draw of the decision's own evening, in the history when the marks are written, is not one of the 90: counted
    # as one, the window would begin a draw late and the month of its oldest draw would pass for clean
    evening = [d for d in days if d != "2026-12-18"] + ["2026-12-18", "2026-12-19"]
    edge = {**short, "window_days": 80}
    assert window_start(evening, "2026-12-18", 80) == "2026-09-30" and window_start(evening, "2026-12-19", 80) == "2026-10-01"
    late = tuned_on(months, mine, (), mine, edge, None, None, evening, "2026-12-27", box)
    assert late["marks"]["2026-09"] == TUNED and late["window"][0]["from"] == "2026-09-30", late
    assert kinds(marks({**short, "study_trials": 240})) == "uuuuuuu" + "ttt"
    assert kinds(marks({**short, "study_trials": 240, "design": {"points": 8}})) == "ccccccc" + "ttt", "a fixed design samples nothing"
    assert kinds(marks({**short, "decision": "reverted"})) == "ccccccc" + "ttt", "the defaults, put back on this window's scores"
    assert kinds(marks({**short, "window_days": None})) == "u" * 10, "no window in the record: not known"
    # kept: the choice is the older one. Its days are not on record, so every month up to it stays out
    kept = marks({"date": run["date"], "window_days": 90, "decision": "kept", "run_trials": 15, "study_trials": 240})
    assert kinds(kept) == "u" * 10 and kept["firstClean"] == "2027-01" and "not on record" in kept["why"], kept
    # ... with the install on record, months after it count however often the settings are kept
    later = {**run, "date": "2026-12-19T12:00:00+00:00", "decision": "kept", "installed": {"date": "2026-08-29T12:00:00+00:00", "kind": "installed", "through_date": "2026-08-28"}}
    read = marks(later)
    assert kinds(read) == "uuuuuuu" + "ccc" and read["firstClean"] == "2026-09", read
    # ... and the install's own window is remembered from the run that saw it decided: the 90 draws of 31 May to 28 Aug
    seen = marks({**short, "date": "2026-08-29T12:00:00+00:00", "installed": later["installed"]})
    assert kinds(seen) == "cccttttccc" and kinds(marks(later, earlier=seen)) == "cccttttccc", (seen, marks(later, earlier=seen))
    assert kinds(marks(later, earlier=marks(later, earlier=seen))) == "cccttttccc", "and passed on"
    assert kinds(marks({**later, "installed": {**later["installed"], "date": "2026-10-03"}}, earlier=seen)) == "u" * 9 + "c", "another install"
    first = marks({**later, "installed": {"date": "2026-08-29", "kind": "first seen", "through_date": None}})
    assert kinds(first) == "uuuuuuu" + "ccc" and "from before 2026-08-29" in first["why"], first

    # never chosen on the draws: the code defaults, and values an administrator set
    assert marks({}, default=["alpha", "order"], tuned={}) == {"marks": {m: CLEAN for m in months}, "firstClean": None, "through": None, "why": None}
    by_hand = {"alpha": {"value": 0.4, "at": "2026-12-10T10:00:00Z"}, "order": {"value": 2, "at": "2026-12-10T10:00:00Z", "note": "an idea"}}
    assert kinds(marks(new, overrides=by_hand)) == "c" * 10, "every value set by hand: the tuned ones are not served"
    assert kinds(marks(new, overrides={"alpha": by_hand["alpha"]})) == "cttttttttt", "one of the two is still the tuner's"
    assert kinds(marks({}, default=["order"], overrides={"alpha": by_hand["alpha"]})) == "c" * 10, "by hand and default"
    tried = marks({}, default=["order"], overrides={"alpha": {**by_hand["alpha"], "note": "tried in backtest pick3-lstm-20261202151016"}})
    assert kinds(tried) == "u" * 10 and tried["firstClean"] == "2027-01", "a value taken over from a backtest was chosen on its draws"
    # the values the default search fixes were settled on the past trials: a default, but not one these months are clean for
    assert kinds(marks({}, default=["alpha", "order"], tuned={}, fixed={"alpha": 0.4})) == "u" * 10
    assert kinds(marks({}, default=["alpha", "order"], tuned={}, fixed={"alpha": 0.5})) == "c" * 10, "another value than the fixed one"

    # not known: a tuned value without a gate record, or not the one its record left - from the day it was first seen
    lost = marks({}, day="2026-09-10")
    assert kinds(lost) == "uuuuuuuu" + "cc" and lost["firstSeen"] == "2026-09-10" and lost["firstClean"] == "2026-10", lost
    assert marks({}, earlier=lost) == lost, "the day it was first seen stays"
    edited = marks({**new, "served_params": {"alpha": 0.9, "order": 2}})
    assert kinds(edited) == "u" * 10 and "not the ones the last tuning left" in edited["why"], edited
    applied = {**new, "served_params": {"alpha": 0.9}, "applied": {"at": "2026-12-21T09:00:00Z", "what": "challenger"}}
    assert kinds(marks(applied)) == "cttttttttt" and marks(applied)["through"] == "2026-12-21", "a run's best applied by hand"
    assert "not the ones" in marks({**applied, "applied": {"at": "2026-12-21T09:00:00Z", "what": "gate"}})["why"], "the gate's own write applied: its served values are on the record"
    assert kinds(marks("broken")) == "u" * 10

    # the first clean month is never one with a lockbox day, and only clean months count
    assert month_marks(["2025-10"], [{"kind": UNKNOWN, "from": None, "through": "2025-11-15", "why": ""}], box) == ({"2025-10": UNKNOWN}, "2026-03")
    assert next_month("2026-12") == "2027-01" and next_month("2026-02") == "2026-03"
    total = {"draws": 30, "profit": 1.0}
    entry = {"months": {"2026-08": total, "2026-10": total}, "tunedOn": {"marks": {"2026-08": TUNED, "2026-10": CLEAN}}}
    assert list(clean_months(entry)) == ["2026-10"] and clean_months({"months": entry["months"]}) == {} == clean_months(None), "no marks: none counts"


def _self_check():
    from src.Helpers import Helpers
    helpers = Helpers()
    box = {"from": "2025-12-01", "to": "2026-02-28"}
    months = wanted_months("2026-11-22", box)
    assert months == ["2025-10", "2025-11", "2026-03", "2026-04", "2026-05", "2026-06", "2026-07", "2026-08", "2026-09", "2026-10"], months
    assert wanted_months("2026-11-01", None, 3) == ["2026-08", "2026-09", "2026-10"]
    assert wanted_months("2026-03-15", {"from": "2026-02-27", "to": "2026-02-28"}, 2) == ["2025-12", "2026-01"], "a month with one lockbox day is out"
    assert month_span("2026-02") == ("2026-02-01", "2026-02-28") and month_span("2025-12") == ("2025-12-01", "2025-12-31")
    runs = segments(months)
    assert [(a, b, len(c)) for a, b, c in runs] == [("2025-10-01", "2025-11-30", 2), ("2026-03-01", "2026-10-31", 8)], runs

    # a draw's money per game family
    keno = {"m_subset_5_profit": -1, "m_subset_7_profit": 2, "m_subset_4_profit": None}
    assert draw_money("keno", helpers, "m", keno) == (2, 2.0, 1.0, ["5", "7"])
    assert draw_money("keno", helpers, "m", {}) is None
    assert draw_money("pick3", helpers, "m", {"m_prediction": [1, 2, 3], "m_profit": -4.0}) == (1, 4.0, -4.0, ["ticket"])
    assert draw_money("pick3", helpers, "m", {"m_prediction": [7, 7, 7], "m_profit": -3.0})[1] == 3.0, "a triple cannot play box"
    assert draw_money("jokerplus", helpers, "m", {"m_prediction": [1] * 7, "m_profit": 0.5}) == (1, 1.5, 0.5, ["ticket"])
    table = {"price": 1.5, "jackpot": 1000000.0, "tiers": [
        {"name": "6", "mains": 6, "special": 0, "amount": 0.0}, {"name": "3+1", "mains": 3, "special": 1, "amount": 11.5},
        {"name": "3", "mains": 3, "special": 0, "amount": 6.25}]}
    lotto = {"m_prediction": [1, 2, 3, 4, 5, 6], "m_hits": 3}
    assert draw_money("lotto", helpers, "m", lotto, table, {}, bonus=40) == (1, 1.5, 4.75, ["ticket"])
    assert draw_money("lotto", helpers, "m", lotto, table, {}, bonus=6)[2] == 10.0, "one of the six is the bonus number"
    assert draw_money("lotto", helpers, "m", lotto, None, {}) is None, "no table: not played"
    assert draw_money("lotto", helpers, "m", {"m_prediction": [1, 2, 3], "m_hits": 3}, table, {}) is None, "not a full grid"
    assert draw_money("euromillions", helpers, "m", {"m_prediction": [1, 2, 3, 4, 5, 6, 7], "m_hits": 0, "m_special_hits": 0},
                      {"price": 2.5, "tiers": [{"name": "5+2", "mains": 5, "special": 2, "amount": 1.0}]}, {}) == (1, 2.5, -2.5, ["ticket"])

    # months
    lines = [("2026-10-01", (1, 4.0, -4.0)), ("2026-10-02", (1, 4.0, 76.0)), ("2026-09-30", (1, 4.0, -4.0)), ("2026-09-29", None), ("2025-12-05", (1, 4.0, 500.0))]
    totals = month_totals(lines, ["2026-08", "2026-09", "2026-10"])
    assert totals["2026-10"] == {"draws": 2, "bets": 2, "stake": 8.0, "profit": 72.0, "unscored": 0}
    assert totals["2026-09"] == {"draws": 1, "bets": 1, "stake": 4.0, "profit": -4.0, "unscored": 1}
    assert profit_months(totals) == (1, 2), "a month without a played draw is not a month played"

    # random players: the same whenever simulated, one series per play, the house wins on average
    config = {"min": 0, "max": 9, "draw_size": 3}
    draws = [(f"2026-10-{d:02d}", [d % 10, (d * 3) % 10, (d * 7) % 10]) for d in range(1, 31)]
    first = random_month("pick3", helpers, "2026-10", draws, config, sims=60)
    assert first == random_month("pick3", helpers, "2026-10", draws, config, sims=60) and list(first) == ["ticket"] and len(first["ticket"]) == 60
    assert first != random_month("pick3", helpers, "2026-09", draws, config, sims=60), "another month, other players"
    assert sum(first["ticket"]) / 60 < 0, "random Pick3 tickets lose on average"
    kcfg = {"min": 1, "max": 70, "draw_size": 20}
    kdraws = [("2026-10-01", list(range(1, 21))), ("2026-10-02", list(range(11, 31)))]
    krand = random_month("keno", helpers, "2026-10", kdraws, kcfg, sims=40)
    assert sorted(krand) == sorted(str(s) for s in KENO_SIZES) and all(len(v) == 40 for v in krand.values())
    prand = random_month("lotto", helpers, "2026-10", [("2026-10-03", [1, 2, 3, 4, 5, 6, 7]), ("2026-10-07", [1, 2, 3, 4, 5, 6, 7])],
                         {"min": 1, "max": 45, "draw_size": 6}, prizes={"2026-10-03": table}, typical={}, sims=40)
    assert min(prand["ticket"]) >= -1.5, "the draw without a table is not played"
    # a random special comes from today's rules (21 Dec 2026), whatever the recent draws held: VikingLotto's viking
    # is 1-5 since 9 Jun 2021, though draws until 2 Jun 2021 had 6-8 and special_range of them says 1-8
    assert special_rule_range("vikinglotto") == (1, 5) and special_range([[1, 2, 3, 4, 5, 6, 8], [1, 2, 3, 4, 5, 6, 3]], 6) == (3, 8)
    assert special_rule_range("euromillions") == (1, 12) and special_rule_range("eurodreams") == (1, 5)
    assert special_rule_range("jokerplus") == (0, 11)
    assert all(special_rule_range(g) is None for g in ("lotto", "keno", "pick3")), "no special column, no special range"

    # the count over random players
    sims = {"2026-09": {"ticket": [1.0, -1.0, -1.0, -1.0]}, "2026-10": {"ticket": [1.0, 1.0, -1.0, -1.0]}}
    assert random_count(sims, [["ticket"]]) == 0.75, random_count(sims, [["ticket"]])
    assert random_count(sims, [["ticket"]], ["2026-10"]) == 0.5
    assert random_count(sims, [["other"]]) is None and random_count(sims, [["ticket"]], ["2026-08"]) is None and random_count({}, [["ticket"]]) is None
    two = random_count(sims, [["ticket"], ["ticket"]])
    assert two is not None and 0 <= two <= 2
    _choice_check()
    print("BacktestMonths self-check OK")


if __name__ == "__main__":
    _self_check()
