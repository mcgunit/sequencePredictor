"""
The rows of one year file (18 Dec 2026).

A game's history is one file a year, data/trainingData/<game>/<game>-gamedata-NL-<year>.csv: a header line, then one
row per draw, 'YYYY-MM-DD;n;n;...', newest first. Four readers of src/Helpers.py walk a game's folder file by file
(getLatestPrediction, load_data, load_prediction_data, count_number_frequencies) and all four read a file through
read_rows below: the rows as a 2-D array of strings, one row per draw, whatever the file holds.

WHY ONE READER. numpy.genfromtxt answers with another shape for a small file, and until 18 Dec 2026 each reader
handled that by itself ("if not isinstance(csvData[0], (list, np.ndarray)): csvData = [csvData.tolist()]"):

  - a file with exactly ONE row - a new year between its first and its second draw, a file read with max_rows=1, a
    backtest's cut copy pinned on the first draw of a year (src/BacktestPin.py) - comes back as a 1-D array. The old
    rule made a Python list of it, and the next line, 'csvData[:, :-skipLastColumns]', raised for skipLastColumns > 0
    (a list takes no such index). The reader's "Error processing file" swallowed it and the file was dropped: the
    newest draw was missing from load_data and load_prediction_data for Lotto (its bonus column is cut off) and for
    the main numbers of EuroMillions, EuroDreams, Vikinglotto and Joker+ (their special columns are cut off, the
    special pass reads them with skipLastColumns=0), while getLatestPrediction still counted it;
  - a file with only its header (the year file exists before the year's first draw) comes back empty, and
    'csvData[0]' raised. In getLatestPrediction one try wrapped the whole folder: the files listed after such a
    file were never read (os.listdir has no order), so it returned a shorter history, an older "latest" draw, or
    nothing at all.

THE RULE. read_rows returns (rows, columns) strings for every file with rows - one row for a one-row file - and no
rows, with one printed line, for a file without rows or one that cannot be read. It never raises: a bad file costs
that file, never the folder. A file with two or more rows is read exactly as before (the same numpy.genfromtxt
call), so nothing changes for the files that worked.

    python3 -m src.YearFiles     # self-check, on synthetic files only
"""

import os

import numpy as np

DELIMITER = ";"


def no_rows():
    """What a file without rows gives: an array with no rows, which every reader's loop and column cut accept."""
    return np.empty((0, 0), dtype=str)


def _data_lines(file_path):
    """
    The lines numpy.genfromtxt would read as rows: everything after the first line (the header), without what follows
    a '#', without blank lines.
    """
    with open(file_path, "rb") as handle:
        lines = handle.read().splitlines()[1:]
    stripped = (line.split(b"#")[0].strip(b" \r\n") for line in lines)
    return [line for line in stripped if line]


def _header_columns(file_path):
    """The number of columns of the header line; None when the file has none to compare with."""
    with open(file_path, "rb") as handle:
        first = handle.readline().strip(b" \r\n")
    return len(first.split(DELIMITER.encode())) if first else None


def read_rows(file_path, max_rows=0, one_row_message=None, log=print):
    """
    The rows of one year file as a 2-D array of strings (rows, columns), in the file's order; with max_rows > 0 its
    first max_rows rows only. no_rows() - and one line through `log` - for a file with only a header, an empty file
    and a file that cannot be read (missing, rows of unequal length, rows without a value column). `one_row_message`
    is printed when the file gave a single row: the line the readers printed under the old rule, kept for the logs.
    """
    name = os.path.basename(file_path)
    try:
        lines = _data_lines(file_path)
        if not lines:
            log(f"Skipping file {name}: no draw in it (only a header, or empty)")
            return no_rows()
        if max_rows > 0:
            rows = np.genfromtxt(file_path, delimiter=DELIMITER, dtype=str, skip_header=1, max_rows=max_rows)
        else:
            rows = np.genfromtxt(file_path, delimiter=DELIMITER, dtype=str, skip_header=1)
    except Exception as e:
        log(f"Error processing file {name}: {e}")
        return no_rows()
    if rows.ndim == 2:
        return rows
    # A 1-D answer is one row of several columns, or several rows of one column: the first row says which.
    columns = len(lines[0].split(DELIMITER.encode()))
    if rows.ndim == 1 and columns >= 2 and rows.size == columns:
        # A single row with another number of columns than the header (a bonus number the lottery has not given yet,
        # a trailing ';') is an unreadable file, as rows of unequal length are in a longer file: with a column cut
        # the readers would otherwise hand a short row on and fail for the whole folder (18 Dec 2026).
        expected = _header_columns(file_path)
        if expected is not None and expected != columns:
            log(f"Error processing file {name}: its one row has {columns} columns, the header {expected}")
            return no_rows()
        if one_row_message:
            log(one_row_message)
        return rows.reshape(1, columns)
    if rows.size == 0:
        log(f"Skipping file {name}: no draw in it (only a header, or empty)")
    else:
        log(f"Error processing file {name}: its rows hold a date and no numbers")
    return no_rows()


def _old_rule(file_path, skip_last_columns=0, max_rows=0):
    """
    The rule of the four readers until 18 Dec 2026, kept for the self-check only: what they did with a file before
    walking its rows. Raises where they raised.
    """
    if max_rows > 0:
        csvData = np.genfromtxt(file_path, delimiter=";", dtype=str, skip_header=1, max_rows=max_rows)
    else:
        csvData = np.genfromtxt(file_path, delimiter=";", dtype=str, skip_header=1)
    if not isinstance(csvData[0], (list, np.ndarray)):
        csvData = [csvData.tolist()]
    if skip_last_columns > 0:
        csvData = csvData[:, :-skip_last_columns]
    return csvData


def _self_check():
    import contextlib
    import io
    import tempfile
    import warnings
    try:
        from src.Helpers import Helpers
    except ImportError:
        from Helpers import Helpers
    helpers = Helpers()
    bom = "\ufeff"

    # the shapes of the games: no special column, a bonus column that is cut off (Lotto), two special columns
    # (EuroMillions), six digits and a zodiac sign (Joker+). (header, row of draw i, columns cut off for the main
    # numbers, special columns)
    signs = ["Ram", "Stier", "Tweeling", "Leeuw"]
    games = {
        "pick3": ("Datum;Nummer 1;Nummer 2;Nummer 3", lambda i: [i % 10, (i * 3) % 10, (i * 7) % 10], 0, 0),
        "lotto": ("Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Nummer 6;Bonus",
                  lambda i: [((i * k) % 45) + 1 for k in (1, 2, 3, 4, 5, 6)] + [(i % 45) + 1], 1, 0),
        "euromillions": ("Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Ster 1;Ster 2",
                         lambda i: [((i * k) % 50) + 1 for k in (1, 2, 3, 4, 5)] + [(i % 12) + 1, ((i * 5) % 12) + 1], 2, 2),
        "jokerplus": ("Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Nummer 6;Sterrenbeeld",
                      lambda i: [(i * k) % 10 for k in (1, 2, 3, 4, 5, 6)] + [signs[i % 4]], 1, 1),
    }

    def write(folder, game, year, draws, header=True):
        """One year file as the real ones are: a byte-order mark before the header, CRLF, newest row first."""
        os.makedirs(folder, exist_ok=True)
        lines = [bom + games[game][0]] if header else []
        lines += [";".join([day] + [str(v) for v in games[game][1](i)]) for i, day in draws]
        path = os.path.join(folder, f"{game}-gamedata-NL-{year}.csv")
        with open(path, "w", encoding="utf-8", newline="") as handle:
            handle.write("".join(line + "\r\n" for line in lines))
        return path

    def said(call, *args, **kwargs):
        """(what the call returned or the exception it raised, what it printed)."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                result = call(*args, **kwargs)
            except Exception as exc:
                result = exc
        return result, out.getvalue()

    def ints(game, i, cut=0):
        """Draw i of the game as the readers return it: ints, the zodiac sign as its code, `cut` last columns off."""
        values = games[game][1](i)
        values = [signs.index(v) if isinstance(v, str) else v for v in values]
        return values[:len(values) - cut] if cut else values

    def same(a, b):
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return np.array_equal(np.asarray(a), np.asarray(b))
        return a == b

    december = [(i, f"2026-12-{31 - i:02d}") for i in range(20)]        # draw 0 on 31 Dec ... draw 19 on 12 Dec
    year_before = [(i + 30, f"2025-12-{31 - i:02d}") for i in range(20)]
    listdir = os.listdir
    quiet = warnings.catch_warnings()
    quiet.__enter__()
    warnings.simplefilter("ignore")          # numpy's "Empty input file", which the old rule still meets below
    try:
        with tempfile.TemporaryDirectory() as root:
            # --- read_rows on one file -----------------------------------------------------------------------------
            folder = os.path.join(root, "files", "lotto")
            many = write(folder, "lotto", 2026, december)
            rows, text = said(read_rows, many)
            assert rows.shape == (20, 8) and text == "" and rows[0, 0] == "2026-12-31" and rows[-1, 0] == "2026-12-12"
            assert np.array_equal(rows, np.genfromtxt(many, delimiter=";", dtype=str, skip_header=1)), "a file with rows is read as before"
            assert np.array_equal(rows, _old_rule(many)) and np.array_equal(rows[:, :-1], _old_rule(many, 1))
            rows, text = said(read_rows, many, max_rows=3)
            assert rows.shape == (3, 8) and np.array_equal(rows, _old_rule(many, 0, 3)) and text == ""
            rows, text = said(read_rows, many, max_rows=1, one_row_message="one row")
            assert rows.shape == (1, 8) and rows[0, 0] == "2026-12-31" and text == "one row\n"
            one = write(folder, "lotto", 2027, [(77, "2027-01-02")])
            rows, text = said(read_rows, one, one_row_message="one row")
            assert rows.shape == (1, 8) and list(rows[0]) == ["2027-01-02"] + [str(v) for v in games["lotto"][1](77)] and text == "one row\n"
            assert rows[:, :-1].shape == (1, 7) and said(read_rows, one)[1] == ""
            header_only = write(folder, "lotto", 2028, [])
            empty = os.path.join(folder, "lotto-gamedata-NL-2029.csv")
            open(empty, "w").close()
            blank = os.path.join(folder, "lotto-gamedata-NL-2030.csv")
            with open(blank, "w", newline="") as handle:
                handle.write(games["lotto"][0] + "\r\n\r\n   \r\n")
            for path in (header_only, empty, blank):
                rows, text = said(read_rows, path)
                assert rows.shape == (0, 0) and rows[:, :-1].shape[0] == 0 and [r for r in rows] == [], path
                assert text == f"Skipping file {os.path.basename(path)}: no draw in it (only a header, or empty)\n", text
            ragged = os.path.join(folder, "lotto-gamedata-NL-2031.csv")
            with open(ragged, "w", newline="") as handle:
                handle.write(games["lotto"][0] + "\r\n2031-01-08;1;2;3;4;5;6;7\r\n2031-01-04\r\n")
            dates_only = os.path.join(folder, "lotto-gamedata-NL-2032.csv")
            with open(dates_only, "w", newline="") as handle:
                handle.write("Datum\r\n2032-01-07\r\n2032-01-03\r\n")
            one_date = os.path.join(folder, "lotto-gamedata-NL-2033.csv")
            with open(one_date, "w", newline="") as handle:
                handle.write("Datum\r\n2033-01-05\r\n")
            for path in (ragged, dates_only, one_date, os.path.join(folder, "lotto-gamedata-NL-2034.csv"), folder):
                rows, text = said(read_rows, path)
                assert isinstance(rows, np.ndarray) and rows.shape == (0, 0), (path, rows)
                assert text.startswith(f"Error processing file {os.path.basename(path)}: ") and "Skipping" not in text, text
            # one row with another number of columns than the header (the bonus number not given yet): unreadable, as
            # a ragged longer file is - not a short row handed on to a reader that cuts columns
            short = os.path.join(folder, "lotto-gamedata-NL-2035.csv")
            with open(short, "w", newline="") as handle:
                handle.write(bom + games["lotto"][0] + "\r\n2035-01-06;1;2;3;4;5;6\r\n")
            rows, text = said(read_rows, short)
            assert rows.shape == (0, 0), rows
            assert text == f"Error processing file {os.path.basename(short)}: its one row has 7 columns, the header 8\n", text
            # the fetcher (src/DataFetcher.update_game, 19 Dec 2026) makes a new year's file on its first draw, or puts
            # that draw under a header that stood alone: the one-row file this reader is for. With the API stubbed,
            # what the fetcher writes is one row with every column, and the newest draw for the reader of the folder.
            try:
                from src.DataFetcher import DataFetcher
            except ImportError:
                from DataFetcher import DataFetcher
            import calendar
            from datetime import datetime
            values = games["lotto"][1](77)
            first_draw = {"drawTime": calendar.timegm((2027, 1, 2, 19, 0, 0)) * 1000,
                          "results": [{"drawType": "normal", "primary": [str(v) for v in values[:6]]},
                                      {"drawType": "bonus", "primary": [str(values[6])]}]}
            for kind in ("missing", "header", "empty"):
                fetched = os.path.join(root, "fetched", kind, "lotto")
                write(fetched, "lotto", 2026, december)
                made = os.path.join(fetched, "lotto-gamedata-NL-2027.csv")
                if kind == "header":
                    write(fetched, "lotto", 2027, [])
                elif kind == "empty":
                    open(made, "w").close()
                fetcher = DataFetcher()
                fetcher.fetch_json = lambda url, headers, game: {"draws": [first_draw]}
                summary, _ = said(fetcher.update_game, "lotto", fetched, now=datetime(2027, 1, 3, 5, 0))
                assert summary["added"] == [("2027-01-02", "lotto-gamedata-NL-2027.csv")], (kind, summary)
                rows, text = said(read_rows, made, one_row_message="one row")
                assert rows.shape == (1, 8) and list(rows[0]) == ["2027-01-02"] + [str(v) for v in values] and text == "one row\n", (kind, rows, text)
                (latest, previous), _ = said(helpers.getLatestPrediction, fetched)
                assert str(latest[0])[:10] == "2027-01-02" and str(previous[0])[:10] == "2026-12-31", (kind, latest, previous)

            # --- the old rule on the same files: the row of a one-row file was lost, a file without rows raised ----
            assert _old_rule(one) == [["2027-01-02"] + [str(v) for v in games["lotto"][1](77)]]      # a list: fine uncut
            for cut, rows_asked in ((1, 0), (2, 0), (1, 1)):
                target = one if not rows_asked else many
                try:
                    _old_rule(target, cut, rows_asked)
                    raise AssertionError("the old rule must fail on one row with columns to cut off")
                except TypeError:
                    pass                    # "list indices must be integers or slices, not tuple": the file was dropped
            for path in (header_only, empty):
                try:
                    _old_rule(path)
                    raise AssertionError("the old rule must fail on a file without rows")
                except IndexError:
                    pass                    # raised inside getLatestPrediction's one try: the rest of the folder unread

            # --- the four readers, per game shape ------------------------------------------------------------------
            for game, (_, _, main_cut, special) in games.items():
                # (1) a new year with one draw: 2026 holds draws 0-19, 2027 the draw 77 of 2 Jan
                folder = os.path.join(root, "one", game)
                write(folder, game, 2026, december)
                one = write(folder, game, 2027, [(77, "2027-01-02")])
                (latest, previous), text = said(helpers.getLatestPrediction, folder)
                assert str(latest[0])[:10] == "2027-01-02" and latest[1] == ints(game, 77) and str(previous[0])[:10] == "2026-12-31", game
                assert "Need to reform loaded latest prediction data" in text and "Error processing" not in text
                history, _ = said(helpers.getLatestPrediction, folder, dateRange=10 ** 9)
                assert len(history) == 21 and str(history[-1][0])[:10] == "2027-01-02" and history[-1][1] == ints(game, 77)
                for cut in sorted({0, main_cut}):
                    loaded, text = said(helpers.load_data, folder, skipLastColumns=cut)
                    numbers = loaded[5]
                    assert numbers.shape == (21, len(ints(game, 77, cut))) and list(numbers[-1]) == ints(game, 77, cut), (game, cut, numbers[-1])
                    assert str(helpers.last_loaded_dates[-1])[:10] == str(latest[0])[:10] == "2027-01-02", "load_data and getLatestPrediction agree"
                    assert len(numbers) == len(history) and "Need to reform loaded csv data" in text and "Error processing" not in text
                    # a rebuilt day hides rows by a count from the end: the count is that of getLatestPrediction
                    hidden, _ = said(helpers.load_data, folder, skipLastColumns=cut, skipRows=1)
                    assert list(hidden[5][-1]) == ints(game, 0, cut) and str(helpers.last_loaded_dates[-1])[:10] == "2026-12-31"
                    predicted, text = said(helpers.load_prediction_data, folder, skipLastColumns=cut)
                    assert predicted.shape == numbers.shape and list(predicted[-1]) == ints(game, 77, cut) and "Error processing" not in text
                    # max_rows=1: the newest row of every file
                    for reader in (helpers.load_prediction_data, lambda *a, **k: helpers.load_data(*a, **k)[5]):
                        newest, text = said(reader, folder, skipLastColumns=cut, maxRows=1)
                        assert same(newest, np.array([ints(game, 0, cut), ints(game, 77, cut)])), (game, cut, newest)
                        assert "Error processing" not in text
                    # the old rule on this very file: fine uncut, the row lost with columns to cut off
                    if cut:
                        try:
                            _old_rule(one, cut)
                            raise AssertionError(f"{game}: the old rule must drop the one-row file")
                        except TypeError:
                            pass
                    else:
                        assert len(_old_rule(one)) == 1
                if special:
                    loaded, text = said(helpers.load_data, folder, specialColumnCount=special)
                    assert loaded[5].shape == (21, special) and list(loaded[5][-1]) == ints(game, 77)[-special:] and "Error processing" not in text
                with_new, _ = said(helpers.count_number_frequencies, folder)
                os.remove(one)
                without, _ = said(helpers.count_number_frequencies, folder)
                assert with_new != without and abs(sum(with_new.values()) - 1) < 1e-9, "the frequency reader counts the one row"

                # (2) a new year without a draw: nothing changes, wherever the folder lists the file
                folder = os.path.join(root, "header", game)
                write(folder, game, 2025, year_before)
                write(folder, game, 2026, december)

                def read_all():
                    out = [said(helpers.getLatestPrediction, folder)[0], said(helpers.getLatestPrediction, folder, dateRange=10 ** 9)[0],
                           said(helpers.getLatestPrediction, folder, dateRange=30)[0], said(helpers.count_number_frequencies, folder)[0]]
                    for cut in sorted({0, main_cut}):
                        out.append(said(helpers.load_data, folder, skipLastColumns=cut)[0])
                        out.append(said(helpers.load_data, folder, skipLastColumns=cut, skipRows=3, years_back=1)[0])
                        out.append(said(helpers.load_prediction_data, folder, skipLastColumns=cut)[0])
                    if special:
                        out.append(said(helpers.load_data, folder, specialColumnCount=special)[0])
                    assert not any(isinstance(item, Exception) for item in out), out
                    return out

                before = read_all()
                assert len(before[1]) == 40 and str(before[0][0][0])[:10] == "2026-12-31"
                for kind in ("header", "empty"):
                    path = write(folder, game, 2027, [], header=kind == "header")
                    for order in (lambda names: sorted(names), lambda names: sorted(names, reverse=True),
                                  lambda names: [sorted(names)[1], sorted(names)[2], sorted(names)[0]]):
                        os.listdir = lambda path, order=order: order(listdir(path))
                        try:
                            assert os.listdir(folder) == order(listdir(folder)) and len(os.listdir(folder)) == 3
                            assert same(read_all(), before), f"{game}: a {kind} file changed what the readers return"
                            # one line for the file from each of the four readers, and no error
                            for reader, arguments in ((helpers.getLatestPrediction, {}), (helpers.count_number_frequencies, {}),
                                                      (helpers.load_data, {"skipLastColumns": main_cut}),
                                                      (helpers.load_prediction_data, {"skipLastColumns": main_cut})):
                                _, text = said(reader, folder, **arguments)
                                assert text.count("Skipping file") == 1 and "Error processing" not in text, text
                        finally:
                            os.listdir = listdir
                    # the old rule raised on it, inside the try that wrapped getLatestPrediction's whole folder
                    try:
                        _old_rule(path)
                        raise AssertionError(f"{game}: the old rule must fail on a {kind} file")
                    except IndexError:
                        pass
                    os.remove(path)

                # (3) a file that cannot be read costs that file, never the folder
                with open(os.path.join(folder, f"{game}-gamedata-NL-2027.csv"), "w", newline="") as handle:
                    handle.write(games[game][0] + "\r\n2027-01-05;1;2\r\n2027-01-02\r\n")
                os.listdir = lambda path: sorted(listdir(path), reverse=True)        # the bad file first
                try:
                    (latest, _), text = said(helpers.getLatestPrediction, folder)
                    assert str(latest[0])[:10] == "2026-12-31" and text.count("Error processing file") == 1, text
                    assert same(read_all(), before)
                finally:
                    os.listdir = listdir
    finally:
        os.listdir = listdir
        quiet.__exit__(None, None, None)
    print("YearFiles self-check OK: a one-row year file is one row for every reader and every column cut (the old rule dropped it); "
          "a file without rows or one that cannot be read is skipped and the folder is read on")


if __name__ == "__main__":
    _self_check()
