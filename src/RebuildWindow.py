"""
What a rebuilt day may see (17 Dec 2026).

A day file holds the draw of its date (realResult), the tickets that were played on it (currentPrediction) and the
tickets for the NEXT draw (newPrediction). A live run makes that newPrediction with every draw known, the day's own
included. A rebuild - a gap recovery, a game's first build, -r - makes the files of past days again, and until this
day it fitted day i on the draws BEFORE i (skipRows = draws - i): a rebuilt day's ticket for the next draw was one
draw older than a live one. After a rebuild the ticket played next was fitted without the newest draw (measured on
production: after the gap recovery of 30-31 Oct 2026 the tickets played on 31 Oct for keno, pick3, Joker+ and crypto
were fitted through 29 Oct; after their first build the two month games' November tickets were fitted through
September). No draw leaked; the ticket was stale.

The rule now, the live day's: day i is fitted on the draws up to and including i.

  skip_rows(total, index)       how many of the newest draws day `index` does not see: those after it. 0 for the
                                newest day, as a live run (Helpers.load_data drops that many rows from the end).
  cutoff_date(history, index)   the date from which stored day files are hidden from the rows that learn from them
                                (the RL rows drop every file dated on or after it): the next draw's date, so the
                                day's own file - its played tickets against its own draw, known on a live day -
                                is kept. None for the newest day, as a live run.
  fitted_through(history, index) the date of the newest draw in the fit, as the day file records it
                                (Predictor.stampTicket "fittedThrough"): the day's own date. A file without the
                                field was written before this day; a rebuilt one among them was fitted through the
                                draw before.

history is Helpers.getLatestPrediction(dataPath, dateRange=...): every draw, oldest first, as (date, result).

What a rebuild still cannot give back: the values, weights and artifacts of the day itself (it runs with today's),
the rows a rebuild never makes (the foundation rows), and, for a day that is not the newest, the history window of
the deep-learning rows (years back from the newest draw of the file, not from that day).

    python3 -m src.RebuildWindow     # self-check
"""


def skip_rows(total, index):
    """The newest draws day `index` of `total` does not see: the draws after it."""
    if not 0 <= index < total:
        raise ValueError(f"day {index} is not one of {total} draws")
    return total - index - 1


def cutoff_date(history, index):
    """The next draw's date - stored days on or after it are hidden from day `index` - or None for the newest day."""
    if not 0 <= index < len(history):
        raise ValueError(f"day {index} is not one of {len(history)} draws")
    return history[index + 1][0] if index + 1 < len(history) else None


def fitted_through(history, index):
    """The date (YYYY-MM-DD) of the newest draw day `index` is fitted on: its own."""
    if not 0 <= index < len(history):
        raise ValueError(f"day {index} is not one of {len(history)} draws")
    return str(history[index][0])[:10]


def _self_check():
    import os
    import tempfile
    from datetime import date, timedelta
    try:
        from src.Helpers import Helpers
    except ImportError:
        from Helpers import Helpers

    assert skip_rows(10, 9) == 0 and skip_rows(10, 8) == 1 and skip_rows(10, 0) == 9
    for bad in ((10, 10), (10, -1), (0, 0)):
        try:
            skip_rows(*bad)
            raise AssertionError(f"{bad}: no error")
        except ValueError:
            pass

    # On real loading (Helpers.load_data, as the statistical, deep-learning and boosting rows read their draws; the
    # market rows take the same count in MarketModels.MarketHistory.visible, the RL rows the cutoff date): the newest
    # draw a rebuilt day sees is its own, for the newest day and for older ones, and the newest day sees what a live
    # run sees.
    helpers = Helpers()
    with tempfile.TemporaryDirectory() as root:
        folder = os.path.join(root, "pick3")
        os.makedirs(folder)
        first = date(2026, 1, 1)
        draws = [(first + timedelta(days=i), [i % 10, (i * 3) % 10, (i * 7) % 10]) for i in range(60)]
        with open(os.path.join(folder, "pick3-gamedata-NL-2026.csv"), "w", encoding="utf-8") as handle:
            handle.write("Datum;Nummer 1;Nummer 2;Nummer 3\n")
            for day, numbers in reversed(draws):
                handle.write(f"{day.isoformat()};{numbers[0]};{numbers[1]};{numbers[2]}\n")
        history = helpers.getLatestPrediction(folder, dateRange=10 ** 9)
        assert len(history) == 60 and str(history[0][0])[:10] == "2026-01-01" and str(history[-1][0])[:10] == "2026-03-01"
        live = helpers.load_data(folder, 0)
        live_last = str(helpers.last_loaded_dates[-1])[:10]
        assert live_last == "2026-03-01"
        for index in (59, 58, 40):
            helpers.load_data(folder, 0, skipRows=skip_rows(len(history), index))
            seen = str(helpers.last_loaded_dates[-1])[:10]
            assert seen == fitted_through(history, index) == str(history[index][0])[:10], (index, seen)
            # the rule until 17 Dec 2026 ended one draw earlier
            helpers.load_data(folder, 0, skipRows=len(history) - index)
            assert str(helpers.last_loaded_dates[-1])[:10] == str(history[index - 1][0])[:10]
        assert cutoff_date(history, 59) is None and str(cutoff_date(history, 58))[:10] == "2026-03-01"
        assert str(cutoff_date(history, 40))[:10] == str(history[41][0])[:10]
        del live
    print("RebuildWindow self-check OK")


if __name__ == "__main__":
    _self_check()
