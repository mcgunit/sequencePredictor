"""
The pin of a repeated backtest (18 Dec 2026): the same draws again.

A deep-learning backtest retrains from a random initialisation, so two runs of the same settings differ. To read that
spread, Run again on the Backtests page (backtests.js) repeats a finished run - and a repeat only says something
when it walks the very same draws. A backtest walks "the newest N draws of the data it is given"
(Helpers.getLatestPrediction(path, dateRange=N); each retrain hides the newest rows by a count from the end,
skipRows in Helpers.load_data), so once a draw has come in, the same N is other draws.

THE PIN. A repeated run's record carries through = "YYYY-MM-DD", the newest draw the run may see. RunBacktest.py
then runs on a copy of the game's training data cut at that date (cut_copy): every *.csv of
data/trainingData/<game>, the first line (the header, with its byte-order mark) kept as it is, every row dated after
`through` dropped, every other byte untouched. The files grow at the top (newest row first), so the copy is byte for
byte the folder as it was on the day of the pin, and every reader that counts rows from the end of the data returns
what it returned then.

THE FINGERPRINT (18 Dec 2026). "Grow at the top" is the rule, not a guarantee: rows below the pin have been
rewritten before (duplicate rows removed on 27 Aug 2026, a row first stored without its numbers). The number of
draws and the newest date (check) do not see a draw's numbers corrected in place, nor a row changed in the history
the retrains learn from. So every deep-learning result carries dataSha256 = fingerprint(folder, newest draw): the
sha256 of the files as cut_copy writes them. Run again hands it to the repeat (replay.dataSha256) and the pinned run
compares it with that of its own cut copy before it trains (check_fingerprint): other data fails in words instead
of counting as the same draws. A first run without one (written before that day) is repeated unchecked.

A REFERENCE TAKEN AT A REPEAT (20 Dec 2026). An unchecked repeat is not on proven ground: draws were added to the
middle of a history after such first runs were made. The repeat's own result still carries the fingerprint of its
cut copy, marked as unchecked (dataChecked false), and Run again hands that one to the later repeats of the same
first run with where it was taken (replay.dataSha256From = {run, at}). They are checked against it like any other,
and a mismatch says that the reference is that repeat's (check_fingerprint's `taken`), not the first run's.

A file with no row left is not written: a pin in December replayed in January would otherwise leave next year's
file with a header alone, which the readers skip (src/YearFiles.py; until 18 Dec 2026 Helpers.getLatestPrediction
stopped reading the folder at such a file). Only the *.csv files are copied: the prize tables beside them (<game>-prizes.json) are not read by a
deep-learning backtest.

THE FOLDER. data/hyperOptCache/pinned/<game> (pinned_path): gitignored, never copied to or from a worker
(worker/remote-backtest.sh leaves data/ alone but for data/trainingData), and its last folder is the game's name,
which is what Helpers reads the game from (era_start and main_number_labels on a whole folder name,
get_unique_labels and is_jokerplus on the text of the path). One name for every run: a lane runs one backtest at a
time under process.lock, and a copy left behind by a killed run is replaced by the next one.

    python3 -m src.BacktestPin     # self-check
"""

import hashlib
import os
import re
import shutil
from datetime import datetime

FOLDER = "pinned"
_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def day(value):
    """'YYYY-MM-DD' of a pin, or ValueError: a real date in exactly that form."""
    text = str(value or "")
    if not _DAY.match(text):
        raise ValueError(f"a pin is a date as YYYY-MM-DD, not {value!r}")
    datetime.strptime(text, "%Y-%m-%d")
    return text


def pinned_path(root, game):
    """Where the cut copy of a game's training data lives while a pinned run uses it."""
    return os.path.join(root, "data", "hyperOptCache", FOLDER, game)


def remove(root):
    """Removes every cut copy (after a run, also a failed or a stopped one)."""
    shutil.rmtree(os.path.join(root, "data", "hyperOptCache", FOLDER), ignore_errors=True)


def cut_rows(data, through, name="the file"):
    """
    (the bytes of one CSV file without the rows dated after `through`, rows kept, rows dropped, newest date kept).
    The first line is kept whatever it holds (every reader skips it), a blank line too; a row whose first field does
    not start with a date as YYYY-MM-DD is an error rather than a guess.
    """
    lines = data.splitlines(keepends=True)
    kept, dropped, newest = 0, 0, None
    out = lines[:1]
    for line in lines[1:]:
        if not line.strip():
            out.append(line)
            continue
        first = line.split(b";", 1)[0].strip()[:10].decode("ascii", "replace")
        if not _DAY.match(first):
            raise ValueError(f"{name}: a row's date cannot be read ({first!r})")
        if first > through:
            dropped += 1
            continue
        out.append(line)
        kept += 1
        if newest is None or first > newest:
            newest = first
    return b"".join(out), kept, dropped, newest


def _cut_files(source_dir, through):
    """(name, cut bytes, rows kept, rows dropped, newest date kept) of every *.csv of source_dir, in name order."""
    for name in sorted(os.listdir(source_dir)):
        if not name.endswith(".csv") or not os.path.isfile(os.path.join(source_dir, name)):
            continue
        with open(os.path.join(source_dir, name), "rb") as handle:
            yield (name,) + cut_rows(handle.read(), through, name)


def _feed(digest, name, data):
    """One written file into the fingerprint: its name and its bytes, each with its length so that nothing runs together."""
    label = name.encode("utf-8")
    digest.update(b"%d:" % len(label) + label + b"%d:" % len(data) + data)


def fingerprint(source_dir, through):
    """
    The sha256 (hex) of the training data up to `through`: of every file cut_copy would write, name and bytes, in
    name order. The same for the uncut folder and for its cut copy, and unchanged by any row dated after `through`;
    another one as soon as a kept row, a header or a file's name differs. Nothing is written.
    """
    through = day(through)
    digest = hashlib.sha256()
    for name, data, kept, _, _ in _cut_files(source_dir, through):
        if kept:
            _feed(digest, name, data)
    return digest.hexdigest()


def has_fingerprint(expected):
    """Whether `expected` is a fingerprint to check a pinned run's data against: a text that is not empty."""
    return isinstance(expected, str) and bool(expected)


def check_fingerprint(found, expected, through, taken=None):
    """
    ValueError when the first run's fingerprint (`expected`) is not that of the data this run reads (`found`): a
    pinned run walks the same data or none. Nothing to check without an expected one (a first run written before
    18 Dec 2026).
    taken (20 Dec 2026): {"run", "at"} when `expected` is not the first run's but was taken at an unchecked repeat
    of it (the first run holds none). The check is the same; the words then name that repeat and its day.
    """
    if not has_fingerprint(expected):
        return
    if found != expected:
        if isinstance(taken, dict):
            at = str(taken.get("at") or "")[:10]
            which = f"the repeat of {at}" if _DAY.match(at) else "an earlier repeat"
            raise ValueError(f"the training data up to {through} is not what {which} read (the first run holds no fingerprint, so "
                             "this one was taken at that repeat, and it differs: a row was changed, added or removed since) - "
                             "the same draws cannot be walked again: start a new backtest")
        raise ValueError(f"the training data up to {through} is not what the first run read (its fingerprint differs: a row was "
                         "changed, added or removed since) - the same draws cannot be walked again: start a new backtest")


def cut_copy(source_dir, target_dir, through):
    """
    Copies every *.csv of source_dir to target_dir, cut at `through` (cut_rows); target_dir is emptied first. A file
    with no row left is not written. Returns {"files", "rows", "dropped", "newest", "sha256"}: the files written, the
    rows kept and dropped, the newest date kept (None without a row), the fingerprint of what was written
    (fingerprint).
    """
    through = day(through)
    source = os.path.realpath(source_dir)
    target = os.path.realpath(target_dir)
    if target == source or source.startswith(target + os.sep) or target.startswith(source + os.sep):
        raise ValueError("the cut copy is made beside the training data, never inside it")
    shutil.rmtree(target_dir, ignore_errors=True)
    os.makedirs(target_dir)
    files, rows, gone, newest = 0, 0, 0, None
    digest = hashlib.sha256()
    for name, data, kept, dropped, last in _cut_files(source_dir, through):
        gone += dropped
        if not kept:
            continue
        with open(os.path.join(target_dir, name), "wb") as handle:
            handle.write(data)
        _feed(digest, name, data)
        files += 1
        rows += kept
        if newest is None or last > newest:
            newest = last
    return {"files": files, "rows": rows, "dropped": gone, "newest": newest, "sha256": digest.hexdigest()}


def check(history, days, through):
    """
    ValueError unless `history` - Helpers.getLatestPrediction(path, dateRange=days) on the cut copy, oldest first -
    is exactly `days` draws that end on the draw of `through`: a pinned run walks those draws or none.
    """
    through = day(through)
    newest = str(history[-1][0])[:10] if history else None
    if newest != through:
        raise ValueError(f"the run is pinned on the draw of {through}, but the newest draw the training data holds up to that day is "
                         f"{newest or 'none'}: it cannot walk the same draws")
    if len(history) != days:
        raise ValueError(f"the training data holds {len(history)} draws up to {through}, the run walks {days}: it cannot walk the same draws")


def _self_check():
    import json
    import tempfile
    import warnings
    from datetime import date, timedelta

    import numpy as np
    try:
        from src import Helpers as helpersModule
    except ImportError:
        import Helpers as helpersModule
    helpers = helpersModule.Helpers()
    bom = b"\xef\xbb\xbf"

    def same(a, b):
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return np.array_equal(np.asarray(a), np.asarray(b))
        return a == b

    def write(folder, game, draws, header, no_bom=()):
        """One file a year, newest row first, CRLF, a byte-order mark before the header - as the real files are."""
        os.makedirs(folder, exist_ok=True)
        years = sorted({d.year for d, _ in draws})
        for year in years:
            rows = sorted(((d, r) for d, r in draws if d.year == year), reverse=True)
            text = header + "\r\n" + "".join(f"{d.isoformat()};{';'.join(map(str, r))}\r\n" for d, r in rows)
            with open(os.path.join(folder, f"{game}-gamedata-NL-{year}.csv"), "wb") as handle:
                handle.write((b"" if year in no_bom else bom) + text.encode("utf-8"))

    def read_all(folder):
        return {name: open(os.path.join(folder, name), "rb").read() for name in sorted(os.listdir(folder))}

    quiet = warnings.catch_warnings()
    quiet.__enter__()
    warnings.simplefilter("ignore")
    try:
        with tempfile.TemporaryDirectory() as root:
            # --- pick3: a draw a day; the pin is 14 Dec 2026, the replay happens on 5 Jan 2027 ---------------------
            first, pin, today = date(2025, 11, 20), date(2026, 12, 14), date(2027, 1, 5)
            every = [(first + timedelta(days=i), [(i * 7) % 10, (i * 3 + 1) % 10, (i * i) % 10]) for i in range((today - first).days + 1)]
            before = os.path.join(root, "before", "pick3")
            after = os.path.join(root, "data", "trainingData", "pick3")
            header = "Datum;Nummer 1;Nummer 2;Nummer 3"
            write(before, "pick3", [e for e in every if e[0] <= pin], header, no_bom=(2025,))
            write(after, "pick3", every, header, no_bom=(2025,))
            with open(os.path.join(after, "pick3-prizes.json"), "w") as handle:
                json.dump({"2026-12-15": {"price": 1}}, handle)
            with open(os.path.join(after, "notes.txt"), "w") as handle:
                handle.write("not data")
            target = pinned_path(root, "pick3")
            assert target.endswith(os.path.join("data", "hyperOptCache", "pinned", "pick3"))
            out = cut_copy(after, target, pin.isoformat())
            n_before = sum(1 for e in every if e[0] <= pin)
            mark = out.pop("sha256")
            assert out == {"files": 2, "rows": n_before, "dropped": len(every) - n_before, "newest": "2026-12-14"}, out
            # the fingerprint: 64 hex digits, the same for the folder of that day, the uncut folder of today and the
            # cut copy - the later draws, the prize table and the notes are not in it
            assert re.match(r"^[0-9a-f]{64}$", mark)
            assert mark == fingerprint(before, pin.isoformat()) == fingerprint(after, pin.isoformat()) == fingerprint(target, pin.isoformat())
            assert fingerprint(after, today.isoformat()) != mark and fingerprint(after, "2026-12-13") != mark
            assert sorted(os.listdir(target)) == sorted(os.listdir(before)), "the fingerprint writes nothing"
            check_fingerprint(mark, mark, "2026-12-14")
            check_fingerprint(mark, None, "2026-12-14")       # a first run without one: unchecked
            check_fingerprint(mark, "", "2026-12-14")
            try:
                check_fingerprint(mark, "0" * 64, "2026-12-14")
                raise AssertionError("another fingerprint must fail")
            except ValueError as error:
                assert "is not what the first run read" in str(error) and "2026-12-14" in str(error)
                first_run_words = str(error)
            # a reference taken at a repeat (20 Dec 2026): the same check, and the words name that repeat and its day
            assert has_fingerprint(mark) and not has_fingerprint(None) and not has_fingerprint("") and not has_fingerprint(7)
            at_repeat = {"run": "pick3-lstm-base-model-20261220101500", "at": "2026-12-20T10:20:00+00:00"}
            check_fingerprint(mark, mark, "2026-12-14", at_repeat)
            check_fingerprint(mark, None, "2026-12-14", at_repeat)
            for taken, which in ((at_repeat, "the repeat of 2026-12-20 read"), ({"run": "x"}, "an earlier repeat read"), ({"at": "20 Dec"}, "an earlier repeat read")):
                try:
                    check_fingerprint(mark, "0" * 64, "2026-12-14", taken)
                    raise AssertionError("another fingerprint must fail, whoever the reference is from")
                except ValueError as error:
                    assert f"the training data up to 2026-12-14 is not what {which}" in str(error), error
                    assert "the first run holds no fingerprint" in str(error) and "the first run read" not in str(error)
                    assert str(error).endswith("the same draws cannot be walked again: start a new backtest")
            for taken in (None, "2026-12-20", ["run"]):
                try:
                    check_fingerprint(mark, "0" * 64, "2026-12-14", taken)
                    raise AssertionError("another fingerprint must fail")
                except ValueError as error:
                    assert str(error) == first_run_words, "without a repeat to name, the first run's words as they were"
            # what the count of draws and the newest date (check) do not see: a walked draw's numbers corrected in
            # place, a row removed from the history, a header rewritten - each is another fingerprint
            year_file = os.path.join(after, "pick3-gamedata-NL-2026.csv")
            whole = open(year_file, "rb").read()
            lines = whole.splitlines(keepends=True)
            at = next(i for i, line in enumerate(lines) if line.startswith(b"2026-12-10;"))
            later = next(i for i, line in enumerate(lines) if line.startswith(b"2026-12-20;"))
            old = next(i for i, line in enumerate(lines) if line.startswith(b"2026-03-03;"))
            corrected = lines[:at] + [b"2026-12-10;9;9;9\r\n"] + lines[at + 1:]
            for changed, differs in ((corrected, True), (lines[:old] + lines[old + 1:], True), ([b"Date;A;B;C\r\n"] + lines[1:], True),
                                     (lines[:later] + [b"2026-12-20;9;9;9\r\n"] + lines[later + 1:], False), (lines, False)):
                with open(year_file, "wb") as handle:
                    handle.write(b"".join(changed))
                assert (fingerprint(after, pin.isoformat()) != mark) is differs
            with open(year_file, "wb") as handle:
                handle.write(b"".join(corrected))
            was_cut = cut_copy(after, target, pin.isoformat())
            history = helpers.getLatestPrediction(target, dateRange=30)
            check(history, 30, "2026-12-14")                  # the same count and the same newest date: check passes
            assert was_cut["sha256"] != mark and [9, 9, 9] in [list(numbers) for _, numbers in history]
            with open(year_file, "wb") as handle:
                handle.write(whole)
            assert cut_copy(after, target, pin.isoformat())["sha256"] == mark
            # byte for byte the folder as it was on the day of the pin: no file of 2027, nothing but the csv files
            assert read_all(target) == read_all(before)
            assert not os.path.exists(os.path.join(target, "pick3-gamedata-NL-2027.csv")) and sorted(os.listdir(target))[0].endswith("2025.csv")
            # the readers of a deep-learning backtest give what the uncut data gave before the later draws came in
            for n in (1, 2, 30, 31, 365, 5000):
                was = helpers.getLatestPrediction(before, dateRange=n)
                now = helpers.getLatestPrediction(target, dateRange=n)
                assert was == now and len(now) == min(n, n_before) and str(now[-1][0])[:10] == "2026-12-14", n
                assert helpers.getLatestPrediction(after, dateRange=n) != was, "the uncut data must differ, or this check shows nothing"
            assert helpers.getLatestPrediction(target) == helpers.getLatestPrediction(before)
            assert str(helpers.getLatestPrediction(target)[0][0])[:10] == "2026-12-14" and str(helpers.getLatestPrediction(after)[0][0])[:10] == "2027-01-05"
            for skip, years in ((0, None), (1, None), (30, None), (0, 1), (7, 1)):
                was = helpers.load_data(before, skipRows=skip, years_back=years)
                was_dates = list(helpers.last_loaded_dates)
                now = helpers.load_data(target, skipRows=skip, years_back=years)
                assert same(was, now) and was_dates == list(helpers.last_loaded_dates), (skip, years)
                assert str(was_dates[-1])[:10] == (pin - timedelta(days=skip)).isoformat()
            assert helpers.count_number_frequencies(target) == helpers.count_number_frequencies(before)
            check(helpers.getLatestPrediction(target, dateRange=30), 30, "2026-12-14")
            for days, through, word in ((5000, "2026-12-14", "holds"), (30, "2026-12-13", "pinned on the draw of 2026-12-13")):
                try:
                    check(helpers.getLatestPrediction(target, dateRange=days), days, through)
                    raise AssertionError("a pinned run on other draws must fail")
                except ValueError as error:
                    assert word in str(error), error
            try:
                check([], 3, "2026-12-14")
                raise AssertionError("no draw at all must fail")
            except ValueError as error:
                assert "none" in str(error)

            # --- a year file that holds a header alone, and one whose every row is later: neither is written ------
            with open(os.path.join(after, "pick3-gamedata-NL-2028.csv"), "wb") as handle:
                handle.write(bom + (header + "\r\n").encode())
            assert cut_copy(after, target, pin.isoformat())["files"] == 2 and read_all(target) == read_all(before)
            assert helpers.getLatestPrediction(target, dateRange=30) == helpers.getLatestPrediction(before, dateRange=30)
            # a pin before the first draw: nothing is written, and the run fails in words instead of on other draws
            assert cut_copy(after, target, "2001-01-01") == {"files": 0, "rows": 0, "dropped": len(every), "newest": None,
                                                             "sha256": hashlib.sha256().hexdigest()}
            assert os.listdir(target) == []
            os.remove(os.path.join(after, "pick3-gamedata-NL-2028.csv"))

            # --- the rows are judged one by one, whatever their order; a date with a time; a date that is none -----
            data = (bom + b"Datum;N1\r\n2026-12-16;1\r\n2026-12-12 00:00:00.0000000;2\r\n\r\n2026-12-15;3\r\n2026-12-14;4\r\n")
            cut, kept, dropped, newest = cut_rows(data, "2026-12-14")
            assert cut == bom + b"Datum;N1\r\n2026-12-12 00:00:00.0000000;2\r\n\r\n2026-12-14;4\r\n" and (kept, dropped, newest) == (2, 2, "2026-12-14")
            assert cut_rows(b"", "2026-12-14") == (b"", 0, 0, None) and cut_rows(b"2026-12-20;9\n", "2026-12-14")[0] == b"2026-12-20;9\n"
            for bad in (b"Datum;N1\n16/12/2026;1\n", b"Datum;N1\ntotal;1\n"):
                try:
                    cut_rows(bad, "2026-12-14", "x.csv")
                    raise AssertionError("a row without a date must fail")
                except ValueError as error:
                    assert "x.csv" in str(error)
            for bad in ("2026-13-40", "14/12/2026", "", None, "2026-12-14T00:00"):
                try:
                    day(bad)
                    raise AssertionError(f"{bad!r} is no pin")
                except ValueError:
                    pass
            try:
                cut_copy(after, os.path.join(after, "cut"), "2026-12-14")
                raise AssertionError("never inside the training data")
            except ValueError:
                pass
            assert sorted(os.listdir(after)) == sorted(set(os.listdir(after)) - {"cut"})

            # --- Joker+: the sign's name is read through the path, as in the real folder ---------------------------
            signs = helpersModule.ZODIAC_CSV
            joker = [(first + timedelta(days=i), [i % 10, (i + 1) % 10, (i + 2) % 10, (i + 3) % 10, (i + 4) % 10, (i + 5) % 10, signs[i % 12]])
                     for i in range((today - first).days + 1)]
            j_before, j_after = os.path.join(root, "before", "jokerplus"), os.path.join(root, "data", "trainingData", "jokerplus")
            j_header = "Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Nummer 6;Sterrenbeeld"
            write(j_before, "jokerplus", [e for e in joker if e[0] <= pin], j_header)
            write(j_after, "jokerplus", joker, j_header)
            cut_copy(j_after, pinned_path(root, "jokerplus"), pin.isoformat())
            assert os.path.isdir(target), "a second game's copy leaves the first alone"
            j_now = helpers.getLatestPrediction(pinned_path(root, "jokerplus"), dateRange=10)
            assert j_now == helpers.getLatestPrediction(j_before, dateRange=10) and len(j_now) == 10 and len(j_now[-1][1]) == 7
            assert all(isinstance(v, int) for v in j_now[-1][1]), "the sign is a code in the cut copy too"

            # --- lotto: the era rule (no draw before 1 Oct 2011) reads the game from a whole folder name -----------
            lotto = [(date(2011, 9, 1) + timedelta(days=3 * i), sorted({1 + (i * k) % 45 for k in (1, 2, 3, 5, 7, 11)}) + [1 + i % 45]) for i in range(60)]
            lotto = [(d, r[:6] + r[-1:]) for d, r in lotto if len(r) >= 7]
            l_pin = lotto[-10][0]
            l_before, l_after = os.path.join(root, "before", "lotto"), os.path.join(root, "data", "trainingData", "lotto")
            l_header = "Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Nummer 6;Bonus"
            write(l_before, "lotto", [e for e in lotto if e[0] <= l_pin], l_header)
            write(l_after, "lotto", lotto, l_header)
            cut_copy(l_after, pinned_path(root, "lotto"), l_pin.isoformat())
            was = helpers.load_data(l_before, skipLastColumns=1, skipRows=2)
            was_dates = list(helpers.last_loaded_dates)
            now = helpers.load_data(pinned_path(root, "lotto"), skipLastColumns=1, skipRows=2)
            assert same(was, now) and was_dates == list(helpers.last_loaded_dates) and min(was_dates).date() >= date(2011, 10, 1)
            # a pin on a day without a draw: the newest draw is another day, so the run fails
            try:
                check(helpers.getLatestPrediction(pinned_path(root, "lotto"), dateRange=3), 3, (l_pin + timedelta(days=1)).isoformat())
                raise AssertionError("a pin on a day without a draw must fail")
            except ValueError:
                pass

            # --- what Helpers reads from the path is the same for the cut copy, for every lottery game -----------
            for game in ("lotto", "euromillions", "eurodreams", "vikinglotto", "jokerplus", "pick3", "keno"):
                real, cut = os.path.join(root, "data", "trainingData", game), pinned_path(root, game)
                assert same(helpers.get_unique_labels(real), helpers.get_unique_labels(cut)), game
                assert same(helpers.get_unique_labels(real, special=True), helpers.get_unique_labels(cut, special=True)), game
                assert same(helpers.main_number_labels(real, np.arange(1, 51)), helpers.main_number_labels(cut, np.arange(1, 51))), game
                assert helpers.era_start(real) == helpers.era_start(cut), game
                assert helpersModule.is_jokerplus(real) == helpersModule.is_jokerplus(cut) and not helpersModule.is_market_game(cut), game

            remove(root)
            assert not os.path.exists(os.path.join(root, "data", "hyperOptCache", FOLDER)) and os.path.isdir(after)
            remove(root)      # nothing there: no error
    finally:
        quiet.__exit__(None, None, None)
    print("BacktestPin self-check OK")


if __name__ == "__main__":
    _self_check()
