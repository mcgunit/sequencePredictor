import os, sys, time, re, stat, tempfile
from datetime import datetime, timezone
from html import unescape
import requests


def zodiac_codec():
    """
    (encode_zodiac, decode_zodiac) from Helpers, imported lazily: Helpers
    pulls in optuna/sklearn/scipy, which the fetcher only needs for Joker+
    draws (the API appends the English sign name to the digits, the CSVs
    carry the Dutch spelling - the codec is the single source of truth for
    that mapping). Callers run from the repo root import Helpers as
    `src.Helpers`; a standalone `python src/DataFetcher.py` run only has the
    src directory on sys.path, hence the fallback.
    """
    try:
        from src.Helpers import encode_zodiac, decode_zodiac
    except ImportError:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        if current_dir not in sys.path:
            sys.path.append(current_dir)
        from Helpers import encode_zodiac, decode_zodiac
    return encode_zodiac, decode_zodiac


def prize_tables():
    """src/PrizeTables, imported the way zodiac_codec imports Helpers (from the repo root or from within src/)."""
    try:
        from src import PrizeTables
    except ImportError:
        import PrizeTables
    return PrizeTables



# What a reply that is not JSON says, for the log. The API's failures of 9 and 16 Nov 2026 were web pages (HTTP 200),
# and the first 160 characters of a page are its doctype and style sheet: nothing of what it says. So a page is
# reduced to its title and its visible text (scripts, styles and tags left out, white space collapsed); any other
# reply is kept as it is. At most `limit` characters.
PAGE_TEXT_LIMIT = 400

def page_text(body, limit=PAGE_TEXT_LIMIT):
    text = str(body or "")
    if re.search(r"<\s*(!doctype|html|head|body|title)\b", text, re.I):
        title = re.search(r"<title[^>]*>(.*?)</title\s*>", text, re.I | re.S)
        visible = re.sub(r"<(script|style|noscript|head|svg)\b.*?</\1\s*>", " ", text, flags=re.I | re.S)
        # a page cut off inside its style sheet or script (no closing tag) has no visible text after it
        visible = re.sub(r"<(script|style|noscript|svg)\b.*\Z", " ", visible, flags=re.I | re.S)
        visible = re.sub(r"<!--.*?-->", " ", visible, flags=re.S)
        visible = re.sub(r"<[^>]*>", " ", visible)
        parts = []
        if title:
            parts.append("title: " + re.sub(r"<[^>]*>", " ", title.group(1)))
        parts.append("text: " + visible)
        text = unescape("; ".join(parts))
        text = re.sub(r"\s+", " ", text).strip()
        if text in ("text:", "title: ; text:"):
            text = "a web page without visible text"
    else:
        text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[:limit - 3] + "..."



# A run that fetched nothing is a failed run (16 Nov 2026): when the fetch failed for every lottery game the run
# asked for, the predictor ends with this status instead of 0, and the scheduler (jobs.js) starts it again an hour
# later. Not for a run where at least one game answered: its failed games are a draw behind and catch up on the next
# run. 74 is sysexits' EX_IOERR; 75 is taken by a control that could not start on the CPU worker.
NO_DATA_EXIT = 74

def no_data_status(attempted, failed):
    """NO_DATA_EXIT when every game whose draws were asked for failed (and at least one was asked), else 0."""
    attempted, failed = list(attempted), set(failed)
    return NO_DATA_EXIT if attempted and all(g in failed for g in attempted) else 0

# A game whose prediction raised is a failed run too (16 Nov 2026, with a predictor job per lottery game): the run
# finishes what follows and ends with GAME_FAILED_EXIT, so the schedule records it as failed and says so, where
# "Failed to predict" was one line in a log of a run that ended with status 0. A run without data keeps its own
# status: that one is started again.
GAME_FAILED_EXIT = 1

def run_status(noData, crashed):
    """The run's exit status: the no-data status when it has one, else GAME_FAILED_EXIT when a game's prediction raised, else 0."""
    return noData or (GAME_FAILED_EXIT if list(crashed) else 0)


# The year files of a lottery game and the one writer of their rows (19 Dec 2026).
#
# A game's draws live in data/trainingData/<game>/<game>-gamedata-NL-<year>.csv: a header line, then one row per draw,
# 'YYYY-MM-DD;n;...', newest first. Until 19 Dec 2026 four entry points each fetched only when the CURRENT year's file
# existed, started from that file's newest row and wrote every fetched draw into that file. After a year turned
# nothing was fetched until a file of the new year existed, and the draw of 31 December was never asked for (missing:
# 2024-12-31 for EuroMillions, Joker+, Keno, Pick3; 2025-12-31 for Lotto, Vikinglotto, Keno, Pick3).
# Decided 19 Dec 2026: one function, DataFetcher.update_game, for all four. It starts at the newest row of the game's
# whole folder, writes each draw to the file of the year of its own date, writes a date once whatever the stored
# string looks like, makes a new year's file on its first draw and touches no file that gains no row.

# game folder -> the API's game-names parameter (the one table: the entry points carry no copy)
GAME_NAMES = {
    "euromillions": "Euro+Millions",
    "lotto": "Lotto",
    "eurodreams": "EuroDreams",
    "jokerplus": "Joker%2B",
    "keno": "Keno",
    "pick3": "Pick3",
    "vikinglotto": "Viking+Lotto",
}

API_URL = "https://apim.prd.natlot.be/api/v4/draw-games/draws"
PAGE_SIZE = 62          # the API's page; the answer is not paged
WINDOW_DAYS = 45        # one request covers at most this many days: 46 draws of a daily game, under the page
EMPTY_FOLDER_DAYS = 30  # a folder without a single row asks for the last 30 days
DAY_MS = 24 * 3600 * 1000


def year_files(folder, dataset_name):
    """
    {year: path} of a game's year files: the names that are exactly '<game>-gamedata-NL-<4 digits>.csv'. The folder
    also holds '<game>-prizes.json' and, for a moment, temporary files: never '*.csv' alone. {} for a missing folder.
    """
    pattern = re.compile(re.escape(str(dataset_name)) + r"-gamedata-NL-(\d{4})\.csv")
    try:
        names = os.listdir(folder)
    except (FileNotFoundError, NotADirectoryError):
        return {}
    found = {}
    for name in names:
        match = pattern.fullmatch(name)
        if match and os.path.isfile(os.path.join(folder, name)):
            found[int(match.group(1))] = os.path.join(folder, name)
    return found


def _line_ending(line):
    for ending in (b"\r\n", b"\n", b"\r"):
        if line.endswith(ending):
            return ending
    return b""


def _row_date(line):
    """
    'YYYY-MM-DD' of a row line (bytes): the first 10 characters of its first ';' field, so the long form of the
    EuroMillions export ('YYYY-MM-DD 00:00:00.0000000') reads as the same date. None when they are not a date.
    """
    text = line.split(b";", 1)[0][:10].decode("ascii", "replace")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return None
    try:
        datetime.strptime(text, "%Y-%m-%d")
    except ValueError:
        return None
    return text


def _same_numbers(stored, fetched):
    """Whether two rows' fields after the date say the same: numbers as numbers ('03' is 3), anything else as text."""
    if len(stored) != len(fetched):
        return False
    for a, b in zip(stored, fetched):
        a, b = a.strip(), b.strip()
        if a.isdigit() and b.isdigit():
            if int(a) != int(b):
                return False
        elif a != b:
            return False
    return True


def read_year_files(folder, dataset_name, log=print):
    """
    The game's folder, read as bytes: ({year: file}, {date: (file name, fields after the date)}). A file is {"path",
    "name", "lines" (bytes, line endings kept), "dates" (per line: its date; None for the header, a blank line and a
    line without a date), "ending" (the header's line ending, CRLF when it has none), "columns" (the header's number
    of fields)}. A 0-byte file is a missing file: it is not in the answer. A line that is not blank and has no date
    is left alone, with one line through `log`.
    """
    files, stored = {}, {}
    for year, path in sorted(year_files(folder, dataset_name).items()):
        with open(path, "rb") as handle:
            lines = handle.read().splitlines(keepends=True)
        if not lines:
            continue
        name = os.path.basename(path)
        dates = [None]
        for line in lines[1:]:
            date = None
            if line.strip():
                date = _row_date(line)
                if date is None:
                    log(f"{name}: a line without a date is left as it is ({line.strip()[:40]!r})")
                elif date not in stored:
                    stored[date] = (name, line.decode("utf-8", "replace").rstrip("\r\n").split(";")[1:])
            dates.append(date)
        files[year] = {"path": path, "name": name, "lines": lines, "dates": dates,
                       "ending": _line_ending(lines[0]) or b"\r\n",
                       "columns": len(lines[0].rstrip(b"\r\n").split(b";"))}
    return files, stored


def _insert_row(lines, dates, row, ending):
    """
    Puts the row in its place among a file's lines, newest first: above the first row older than it, else under the
    last row (under the header in a file without rows). No existing line changes, but a last line without a line
    ending, which gets one before the row goes under it.
    """
    date = row[:10]
    last = 0
    for index in range(1, len(lines)):
        if dates[index] is None:
            continue
        if dates[index] < date:
            position = index
            break
        last = index
    else:
        position = last + 1
        if not _line_ending(lines[last]):
            lines[last] = lines[last] + ending
    lines.insert(position, row.encode("utf-8") + ending)
    dates.insert(position, date)


def _replace_file(path, data, mode):
    """
    The file written whole: to a temporary file in the same folder (a hidden '.tmp' name, which no reader of '*.csv'
    takes), then renamed over it, so a reader sees the old file or the new one. The temporary file is removed on any
    failure.
    """
    stem = os.path.basename(path)[:-len(".csv")]
    handle, temp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=f".{stem}-", suffix=".tmp")
    try:
        with os.fdopen(handle, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.chmod(temp, mode)
        os.replace(temp, path)
    except BaseException:
        try:
            os.remove(temp)
        except OSError:
            pass
        raise


def _utc_day(text, what):
    try:
        return datetime.strptime(str(text), "%Y-%m-%d").replace(tzinfo=timezone.utc)
    except ValueError:
        raise ValueError(f"{what} must be a date YYYY-MM-DD, not {text!r}")


def _ms(moment):
    """Milliseconds since 1970 of a datetime, to the second; one without a time zone is read as UTC, never as local time."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return int(moment.timestamp()) * 1000


def _utc_text(ms):
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def request_windows(start_ms, end_ms, days=WINDOW_DAYS):
    """[(from, to)] in ms, oldest first: each at most `days` long and starting 1 ms after the one before. [] when the start is after the end."""
    windows, begin = [], start_ms
    while begin <= end_ms:
        finish = min(begin + days * DAY_MS, end_ms)
        windows.append((begin, finish))
        begin = finish + 1
    return windows


class DataFetcher():
    HEADERS = {
        "User-Agent": "wget/1.21.4",
        "Accept": "*/*",
        "Accept-Encoding": "identity",
        "Connection": "Keep-Alive"
    }

    # Joker+ draws carry exactly six digits in front of the sign name.
    JOKERPLUS_DIGIT_COUNT = 6

    def parse_primary_string(self, primary_string):
        """
        (digits, sign) of a single-string "primary" result. Pick3 publishes
        its draw as one string of digits ('998'), Joker+ as the six digits
        immediately followed by the ENGLISH zodiac name ('430109Scorpio').
        Digits are split per character so leading zeros survive ('000123'
        -> [0, 0, 0, 1, 2, 3]); the trailing alphabetic part is the sign
        (None when absent - Pick3). Anything that is not "digits then
        letters" falls back to the historical per-character int conversion,
        so the other games' parsing is unchanged (including how it fails).
        """
        text = str(primary_string).strip()
        match = re.fullmatch(r"(\d+)([A-Za-z]*)", text)
        if not match:
            return [int(char) for char in text], None
        digits = [int(char) for char in match.group(1)]
        sign = match.group(2) or None
        return digits, sign

    # A failed answer is tried again before the caller falls back to the CSV on disk: on 9 Nov 2026, at 00:30 UTC, the
    # API answered every game with a reply that was not JSON, and the day's lottery predictions were skipped (the run
    # moved to 06:00 Brussels). Each failure is logged with its HTTP status and the start of the reply, so the next one
    # says what the API sent - for a web page its title and visible text (page_text). RETRY_WAITS: the seconds before
    # the second and third attempt.
    RETRY_WAITS = (30, 120)

    def fetch_json(self, url, headers, game, sleep=time.sleep, get=None):
        get = get or requests.get
        waits = list(self.RETRY_WAITS)
        attempt = 0
        while True:
            attempt += 1
            try:
                response = get(url=url, headers=headers, timeout=(10, 120))
                try:
                    return response.json()
                except ValueError as e:
                    body = page_text(getattr(response, "text", "") or "")
                    raise ValueError(f"HTTP {getattr(response, 'status_code', '?')}, not JSON ({e}): {body!r}")
            except Exception as e:
                if not waits:
                    raise
                wait = waits.pop(0)
                print(f"Data fetch for {game} failed (attempt {attempt}): {e} - trying again in {wait} s")
                sleep(wait)

    def rows_of(self, draws):
        """
        The rows of an API answer, one 'YYYY-MM-DD;n;...' string per draw with numbers, in the answer's order: the UTC
        date of drawTime, the primary numbers, then the secondary or bonus ones; Joker+ with its sign in Dutch. A draw
        without numbers is skipped with its line. (The parsing of getLatestData until 19 Dec 2026, unchanged.)
        """
        rows = []
        for draw in draws:
            draw_date = datetime.utcfromtimestamp(draw["drawTime"] / 1000).strftime("%Y-%m-%d")

            # Initialize
            primary = []
            bonus = None
            malformed = False

            # Look through results to separate primary and bonus
            for result in draw.get("results", []):
                
                if result.get("drawType") == "normal":
                    primary_raw = result.get("primary", [])
                    if len(primary_raw) == 1:
                        primary, sign = self.parse_primary_string(primary_raw[0])
                        if sign is not None:
                            # Joker+: the sign is stored in the CSV as its
                            # Dutch spelling (the 7th field, after the six
                            # digits) - encoding the API's English name and
                            # decoding it back yields exactly that spelling,
                            # so the row dedupes against the historical
                            # exports. An unrecognized sign or a wrong digit
                            # count is a malformed draw: skip it (the next
                            # run retries from the latest CSV date) rather
                            # than write a row every loader would reject.
                            encode_zodiac, decode_zodiac = zodiac_codec()
                            try:
                                if len(primary) != self.JOKERPLUS_DIGIT_COUNT:
                                    raise ValueError(f"expected {self.JOKERPLUS_DIGIT_COUNT} digits, got {len(primary)}")
                                primary = primary + [decode_zodiac(encode_zodiac(sign))]
                            except ValueError as ve:
                                print(f"Skipping {draw_date}: malformed Joker+ draw '{primary_raw[0]}' ({ve})")
                                primary = []
                                malformed = True
                    else: 
                        primary = [int(n) for n in result.get("primary", [])]

                    if result.get("secondary", []):
                        bonus = [int(n) for n in result.get("secondary", [])]
                
                elif result.get("drawType") == "bonus":
                    bonus_list = result.get("primary", [])
                    if bonus_list:
                        bonus = [int(n) for n in bonus_list]

            # Skip draws with no published numbers yet (e.g. today's draw is
            # scheduled but hasn't happened/been published) - writing a
            # date-only row (no numbers) corrupts the CSV's column count for
            # every downstream numpy.genfromtxt load.
            if not primary:
                if not malformed:
                    print(f"Skipping {draw_date}: no numbers published yet")
                continue

            # Compose the line
            numbers_string = ";".join(map(str, primary))
            if bonus:
                numbers_string = ";".join(map(str, primary + bonus))
            rows.append(f"{draw_date};{numbers_string}")
            print(f"{draw_date};{numbers_string}")

        return rows

    def update_game(self, dataset_name, folder, dryRun=False, now=None, since=None, until=None):
        """
        Fetches a lottery game's new draws and writes each to the year file of its own date (19 Dec 2026, see the
        note above GAME_NAMES). `folder` is data/trainingData/<game>, `dataset_name` its name.

        The window asked starts at the newest date of the WHOLE folder, 00:00 UTC - that day's draw is asked again
        and dropped by its date - and ends now; a folder without a row asks for the last 30 days. Every moment is
        UTC: scheduled runs have TZ=UTC, a run by hand Europe/Brussels, and the result is the same. `since` and
        `until` (YYYY-MM-DD, whole UTC days, both inclusive) replace the window for a run by hand: the only way a
        draw older than the newest row is ever asked for. A window longer than WINDOW_DAYS is asked in consecutive
        windows, oldest first.

        A failed fetch raises (after fetch_json's three attempts) and nothing is written. A fetched row is kept
        only when its date has no row in any year file of the folder. Only files that gain a row are written, through
        a temporary file: their existing lines stay byte for byte. dryRun writes and creates nothing.

        Returns {"game", "from", "to", "windows", "draws", "rows", "added": [(date, file name)], "created": [file
        name], "older": [date of an added row older than the newest row the folder held], "leftOut": [(date, why)],
        "dryRun"}; from/to in ms. ValueError for a name outside GAME_NAMES and for a folder without a year file to
        take a header from.
        """
        if dataset_name not in GAME_NAMES:
            raise ValueError(f"{dataset_name!r} is not a lottery game of the draw API ({', '.join(GAME_NAMES)})")
        game = GAME_NAMES[dataset_name]
        # a first reading for the window only (its lines about the files come with the second one, after the fetch)
        files, stored = read_year_files(folder, dataset_name, log=lambda line: None)
        if not files:
            raise ValueError(f"{dataset_name}: no year file ({dataset_name}-gamedata-NL-<year>.csv) with a header line in {folder}")

        # the window, in ms and in UTC
        now_ms = _ms(now if now is not None else datetime.now(timezone.utc))
        if since is not None:
            start_ms = _ms(_utc_day(since, "since"))
            # `since` moves the start back, never forward: a start after the newest stored row would write rows
            # beyond a gap, and every later run starts at the newest row and never asks for the gap (19 Dec 2026)
            if stored and start_ms > _ms(_utc_day(max(stored), "the newest row's date")):
                print(f"{dataset_name}: since ({since}) is after the newest stored draw ({max(stored)}) - asked from that draw on, so that no draw in between is skipped")
                start_ms = _ms(_utc_day(max(stored), "the newest row's date"))
        elif stored:
            start_ms = _ms(_utc_day(max(stored), "the newest row's date"))
        else:
            start_ms = now_ms - EMPTY_FOLDER_DAYS * DAY_MS
        end_ms = _ms(_utc_day(until, "until")) + DAY_MS - 1 if until is not None else now_ms
        if since is not None and until is not None and _ms(_utc_day(since, "since")) > end_ms:
            raise ValueError(f"since ({since}) is after until ({until})")
        windows = request_windows(start_ms, end_ms)
        summary = {"game": dataset_name, "from": start_ms, "to": end_ms, "windows": len(windows), "draws": 0, "rows": 0,
                   "added": [], "created": [], "older": [], "leftOut": [], "dryRun": bool(dryRun)}
        if not windows:
            print(f"{dataset_name}: nothing to ask, the window starts ({_utc_text(start_ms)} UTC) after its end ({_utc_text(end_ms)} UTC)")
            return summary

        # Every window is fetched before anything is written: a failed fetch writes nothing. Connect/read timeouts
        # (fetch_json): without them a stalled API hangs the caller forever - for the daily Predictor that means
        # holding process.lock indefinitely (observed 2026-09-08: a tuning run sat 9+ minutes in this call). A
        # timeout raises, and every caller falls back to the CSV already on disk.
        answers = []
        for begin, finish in windows:
            print(f"Asking {game} for the draws from {_utc_text(begin)} to {_utc_text(finish)} UTC")
            url = f"{API_URL}?status=PAYABLE&date-from={begin}&size={PAGE_SIZE}&date-to={finish}&game-names={game}"
            data = self.fetch_json(url, self.HEADERS, game)
            draws = data.get("draws", [])
            if len(draws) >= PAGE_SIZE:
                print(f"WARNING {dataset_name}: the answer holds {len(draws)} draws and the API's page is {PAGE_SIZE} - draws of this window may be missing")
            answers.append(draws)

        # Lotto, EuroMillions, EuroDreams and Vikinglotto: the same answer carries each draw's prize tiers - kept
        # next to the CSV for the profit of their tickets (src/PrizeTables.py, 3 Nov 2026). A table that cannot be
        # kept costs the profit of that draw, never its numbers.
        prizeGame = prize_tables().game_of(dataset_name)
        rows = []
        for draws in answers:
            summary["draws"] += len(draws)
            if prizeGame and not dryRun:
                try:
                    prize_tables().record(folder, prizeGame, draws)
                except Exception as e:
                    print(f"Prize tables for {prizeGame} could not be kept: {e}")
            rows += self.rows_of(draws)
        summary["rows"] = len(rows)

        # The folder is read again now that the answers are in, and the rows are planned from that reading: a fetch
        # can last minutes (three attempts, their waits), and a row another process wrote meanwhile - a tuner, a run
        # by hand - would be lost when a file is written from the reading made before it (19 Dec 2026).
        files, stored = read_year_files(folder, dataset_name)
        if not files:
            raise ValueError(f"{dataset_name}: no year file ({dataset_name}-gamedata-NL-<year>.csv) with a header line in {folder}")

        # A date is written once: a row is kept only when no year file holds its date, whatever the stored string
        # looks like (the export's long date, zero-padded numbers). Until 19 Dec 2026 whole strings were compared,
        # which wrote 2025-06-10 and 2026-01-13 of EuroMillions twice. A stored row is never replaced.
        newest = max(files)
        newest_stored = max(stored) if stored else None
        plan, kept = {}, set()
        first_day, last_day = _utc_text(start_ms)[:10], _utc_text(end_ms)[:10]
        for row in rows:
            date, fields = row[:10], row.split(";")[1:]
            # A draw dated outside the days asked is left out (19 Dec 2026): an answer wider than its question must
            # not write a row older than the newest one (only a run by hand does that, with since), nor a row dated
            # after now, from which every later run would start.
            if not first_day <= date <= last_day:
                print(f"{dataset_name}: {row} is left out, its date is outside the days asked ({first_day} to {last_day})")
                summary["leftOut"].append((date, "outside the days asked"))
                continue
            if date in stored:
                name, old = stored[date]
                if _same_numbers(old, fields):
                    summary["leftOut"].append((date, "already stored"))
                else:
                    print(f"{dataset_name}: {date} is stored in {name} with other numbers ({';'.join(old)}), the API gives {';'.join(fields)} - the stored row is kept")
                    summary["leftOut"].append((date, "already stored with other numbers"))
                continue
            if date in kept:
                print(f"{dataset_name}: a second draw dated {date} in the answer ({row}) - the first is kept")
                summary["leftOut"].append((date, "a second draw of its date"))
                continue
            # A row with another number of fields than its file's header is refused: the readers drop a whole year
            # file for one short row (src/YearFiles.py).
            year = int(date[:4])
            columns = files[year]["columns"] if year in files else files[newest]["columns"]
            if len(fields) + 1 != columns:
                print(f"{dataset_name}: {row} is refused, it has {len(fields) + 1} fields and the header of its year file {columns}")
                summary["leftOut"].append((date, f"{len(fields) + 1} fields, the header has {columns}"))
                continue
            kept.add(date)
            plan.setdefault(year, []).append(row)

        # Each row goes to the file of the year of its own date; the oldest year first, so that a failure half-way
        # leaves the newest row of the folder before whatever is still missing.
        for year in sorted(plan):
            created = year not in files
            if created:
                # a new year's file is made on its first draw, with the header line of the newest year file as it is
                source = files[newest]
                path = os.path.join(folder, f"{dataset_name}-gamedata-NL-{year}.csv")
                header = source["lines"][0]
                lines, dates, ending = [header if _line_ending(header) else header + source["ending"]], [None], source["ending"]
                mode = stat.S_IMODE(os.stat(source["path"]).st_mode)
            else:
                path, ending = files[year]["path"], files[year]["ending"]
                lines, dates = list(files[year]["lines"]), list(files[year]["dates"])
                mode = stat.S_IMODE(os.stat(path).st_mode)
            for row in plan[year]:
                _insert_row(lines, dates, row, ending)
            name = os.path.basename(path)
            if not dryRun:
                _replace_file(path, b"".join(lines), mode)
            if created:
                summary["created"].append(name)
            for row in plan[year]:
                summary["added"].append((row[:10], name))
                if newest_stored and row[:10] < newest_stored:
                    summary["older"].append(row[:10])
                print(f"{dataset_name}: {row} {'would be added' if dryRun else 'added'} to {name}{' (a new file)' if created else ''}")
        if not summary["added"]:
            print(f"{dataset_name}: no new draw")
        return summary



def _self_check():
    # page_text: a page is its title and visible text, never its style sheet
    page = ('<!doctype html> <html lang="en"> <head><meta charset="utf-8"><title>Site  Maintenance</title>'
            '<style>body { font: 20px Helvetica } h1 { font-size: 50px }</style><script>var a = "<b>x</b>";</script></head>'
            '<body><!-- hidden --><h1>We&rsquo;ll be back soon!</h1><p>Sorry for the\n inconvenience &amp; thanks.</p></body></html>')
    text = page_text(page)
    assert text == "title: Site Maintenance; text: We\u2019ll be back soon! Sorry for the inconvenience & thanks.", text
    assert "font" not in text and "var a" not in text and "hidden" not in text
    # the reply of 16 Nov as the old log kept it: cut off inside the style sheet
    assert page_text('<!doctype html> <html lang="en"> <head> <style> body { text-align: center') == "a web page without visible text"
    assert page_text('<html><head><title>502 Bad Gateway</title></head><body><center>nginx</center></body></html>') == "title: 502 Bad Gateway; text: nginx"
    assert page_text("upstream  connect error\n or disconnect") == "upstream connect error or disconnect"
    assert page_text("") == "" and page_text(None) == ""
    long = page_text("<html><body>" + "word " * 500 + "</body></html>")
    assert len(long) == PAGE_TEXT_LIMIT and long.endswith("...")

    # fetch_json: three attempts, and the error of the last one carries the page's text
    class Reply:
        status_code = 200
        def __init__(self, text): self.text = text
        def json(self):
            import json
            return json.loads(self.text)
    fetcher = DataFetcher()
    waits, calls = [], []
    def bad(url, headers, timeout):
        calls.append(url)
        return Reply(page)
    try:
        import io, contextlib
        with contextlib.redirect_stdout(io.StringIO()) as out:
            fetcher.fetch_json("u", {}, "Lotto", sleep=waits.append, get=bad)
        raise AssertionError("a page must not pass as JSON")
    except ValueError as e:
        assert "HTTP 200, not JSON" in str(e) and "Site Maintenance" in str(e) and "back soon" in str(e), str(e)
        assert "font" not in str(e)
    assert len(calls) == 3 and waits == list(DataFetcher.RETRY_WAITS), (calls, waits)
    assert out.getvalue().count("trying again") == 2 and "Site Maintenance" in out.getvalue()
    answers = [Reply(page), Reply('{"draws": []}')]
    with contextlib.redirect_stdout(io.StringIO()):
        assert fetcher.fetch_json("u", {}, "Lotto", sleep=lambda s: None, get=lambda url, headers, timeout: answers.pop(0)) == {"draws": []}

    # no_data_status: only a run where every asked game failed
    assert no_data_status(["lotto", "keno"], ["lotto", "keno"]) == NO_DATA_EXIT == 74
    assert no_data_status(["lotto", "keno"], ["lotto"]) == 0
    assert no_data_status(["lotto"], []) == 0
    assert no_data_status([], []) == 0          # a market-only run asks the lottery API nothing
    # run_status: no data first (it is retried), then a game that raised
    assert run_status(0, []) == 0
    assert run_status(0, ["keno"]) == GAME_FAILED_EXIT == 1
    assert run_status(NO_DATA_EXIT, ["keno"]) == NO_DATA_EXIT
    assert run_status(NO_DATA_EXIT, []) == NO_DATA_EXIT
    _self_check_update_game()
    print("DataFetcher self-check OK")


def _self_check_update_game():
    """update_game, year_files and the hand tool on synthetic folders with the API stubbed: no network, no real data."""
    import calendar, contextlib, io, json

    bom = b"\xef\xbb\xbf"
    headers = {
        "pick3": b"Datum;Nummer 1;Nummer 2;Nummer 3",
        "lotto": b"Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Nummer 6;Bonus",
        "euromillions": b"Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Ster 1;Ster 2",
    }
    head = {game: bom + line + b"\r\n" for game, line in headers.items()}

    def put(folder, game, year, rows, ending=b"\r\n", mark=bom, last=True):
        """One year file, as bytes: the header, then the rows as given; `last` False leaves the last line without its ending."""
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{game}-gamedata-NL-{year}.csv")
        with open(path, "wb") as handle:
            handle.write(ending.join([mark + headers[game]] + [row.encode() for row in rows]) + (ending if last else b""))
        return path

    def at(day, hour=0, minute=0):
        """ms since 1970 of a moment in UTC."""
        d = datetime.strptime(day, "%Y-%m-%d")
        return calendar.timegm((d.year, d.month, d.day, hour, minute, 0)) * 1000

    def draw(day, numbers, bonus=None, secondary=None, hour=19, minute=0, tiers=False):
        """A draw as the API gives it; `numbers` a list, or the one string of Pick3 and Joker+."""
        normal = {"drawType": "normal", "primary": [str(n) for n in numbers] if isinstance(numbers, list) else [numbers]}
        if secondary:
            normal["secondary"] = [str(n) for n in secondary]
        results = [normal] + ([{"drawType": "bonus", "primary": [str(n) for n in bonus]}] if bonus else [])
        out = {"drawTime": at(day, hour, minute), "results": results}
        if tiers:
            out["prizeTiers"] = [{"drawType": "Regular", "name": "6", "shareAmount": 100000000, "shareCount": 1, "prizeType": "CASH"}]
        return out

    def state(folder):
        """{name: (bytes, time of change in ns, inode)} of everything in the folder, hidden files too."""
        out = {}
        for name in sorted(os.listdir(folder)):
            path = os.path.join(folder, name)
            if os.path.isfile(path):
                with open(path, "rb") as handle:
                    out[name] = (handle.read(), os.stat(path).st_mtime_ns, os.stat(path).st_ino)
            else:
                out[name] = None
        return out

    def read(path):
        with open(path, "rb") as handle:
            return handle.read()

    def stubbed(answer, asked):
        """A fetcher whose API is `answer`: the draws of every request, a function of the URL, or an exception to raise."""
        def fetch(url, request_headers, game):
            asked.append(url)
            assert request_headers == DataFetcher.HEADERS
            if isinstance(answer, Exception):
                raise answer
            return {"draws": answer(url) if callable(answer) else answer}
        fetcher = DataFetcher()
        fetcher.fetch_json = fetch
        return fetcher

    def update(game, folder, answer, **arguments):
        """(the summary or the exception raised, what was printed, the URLs asked)."""
        asked, out = [], io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                result = stubbed(answer, asked).update_game(game, folder, **arguments)
            except Exception as exc:
                result = exc
        return result, out.getvalue(), asked

    def asked_from(url):
        return int(re.search(r"date-from=(\d+)&", url).group(1))

    def asked_to(url):
        return int(re.search(r"date-to=(\d+)&", url).group(1))

    six = lambda first: list(range(first, first + 6))
    lotto_row = lambda day, first: f"{day};" + ";".join(str(n) for n in six(first) + [first + 6])
    lotto_draw = lambda day, first, **more: draw(day, six(first), bonus=[first + 6], **more)

    with tempfile.TemporaryDirectory() as root:
        # --- the year turn: the draw of 31 December goes on top of the old year's file ------------------------------
        folder = os.path.join(root, "turn", "pick3")
        old = put(folder, "pick3", 2026, ["2026-12-30;1;2;3", "2026-12-29;4;5;6", "2026-12-28;7;8;9"])
        os.chmod(old, 0o640)
        before = read(old)
        result, text, urls = update("pick3", folder, [draw("2026-12-30", "123"), draw("2026-12-31", "098", hour=18)],
                                    now=datetime(2027, 1, 1, 5, 0, tzinfo=timezone.utc))
        assert result["added"] == [("2026-12-31", "pick3-gamedata-NL-2026.csv")] and result["created"] == [], result
        assert result["leftOut"] == [("2026-12-30", "already stored")] and result["draws"] == 2 and result["older"] == []
        assert os.listdir(folder) == ["pick3-gamedata-NL-2026.csv"], "no file of the new year for a draw of the old one"
        assert read(old) == head["pick3"] + b"2026-12-31;0;9;8\r\n" + before[len(head["pick3"]):]
        assert urls == ["https://apim.prd.natlot.be/api/v4/draw-games/draws?status=PAYABLE"
                        f"&date-from={at('2026-12-30')}&size=62&date-to={at('2027-01-01', 5)}&game-names=Pick3"], urls
        assert "2026-12-31;0;9;8 added to pick3-gamedata-NL-2026.csv" in text and "new file" not in text
        # the next day: the draw of 1 January makes the new year's file, with the old file's header bytes and one row
        kept = state(folder)
        new = os.path.join(folder, "pick3-gamedata-NL-2027.csv")
        result, text, urls = update("pick3", folder, [draw("2027-01-01", "555"), draw("2026-12-31", "098")],
                                    now=datetime(2027, 1, 2, 5, 0, tzinfo=timezone.utc))
        assert result["added"] == [("2027-01-01", "pick3-gamedata-NL-2027.csv")] and result["created"] == ["pick3-gamedata-NL-2027.csv"]
        assert read(new) == head["pick3"] + b"2027-01-01;5;5;5\r\n" and "(a new file)" in text
        assert state(folder)["pick3-gamedata-NL-2026.csv"] == kept["pick3-gamedata-NL-2026.csv"], "the old year's file is not touched"
        assert asked_from(urls[0]) == at("2026-12-31")
        assert stat.S_IMODE(os.stat(old).st_mode) == 0o640 == stat.S_IMODE(os.stat(new).st_mode), "the file mode is kept"
        # the day after: the newest row of the folder is in the new year's file
        result, text, urls = update("pick3", folder, [draw("2027-01-02", "777"), draw("2027-01-01", "555")],
                                    now=datetime(2027, 1, 3, 5, 0, tzinfo=timezone.utc))
        assert asked_from(urls[0]) == at("2027-01-01") and read(new) == head["pick3"] + b"2027-01-02;7;7;7\r\n2027-01-01;5;5;5\r\n"
        assert state(folder)["pick3-gamedata-NL-2026.csv"] == kept["pick3-gamedata-NL-2026.csv"]
        assert sorted(os.listdir(folder)) == ["pick3-gamedata-NL-2026.csv", "pick3-gamedata-NL-2027.csv"], "no temporary file stays"

        # --- a new year's file with only its header, of 0 bytes, or missing: December never goes into it, and the ----
        # --- start is the newest row of the folder, not of the current year's file (and not 30 days back) -----------
        for kind in ("header", "empty", "missing"):
            folder = os.path.join(root, kind, "lotto")
            old = put(folder, "lotto", 2026, [lotto_row("2026-12-26", 1), lotto_row("2026-12-23", 8)])
            new = os.path.join(folder, "lotto-gamedata-NL-2027.csv")
            if kind == "header":
                put(folder, "lotto", 2027, [])
            elif kind == "empty":
                open(new, "wb").close()
            answer = [lotto_draw("2026-12-23", 8), lotto_draw("2026-12-26", 1), lotto_draw("2027-01-02", 21), lotto_draw("2026-12-30", 11)]
            result, text, urls = update("lotto", folder, answer, now=datetime(2027, 1, 3, 5, 0))
            assert len(urls) == 1 and asked_from(urls[0]) == at("2026-12-26") and asked_to(urls[0]) == at("2027-01-03", 5), (kind, urls)
            assert "game-names=Lotto" in urls[0]
            assert result["added"] == [("2026-12-30", "lotto-gamedata-NL-2026.csv"), ("2027-01-02", "lotto-gamedata-NL-2027.csv")], (kind, result)
            assert result["created"] == ([] if kind == "header" else ["lotto-gamedata-NL-2027.csv"]), (kind, result)
            assert read(new) == head["lotto"] + (lotto_row("2027-01-02", 21) + "\r\n").encode(), (kind, read(new))
            assert read(old) == head["lotto"] + "".join(lotto_row(day, first) + "\r\n" for day, first in
                                                        (("2026-12-30", 11), ("2026-12-26", 1), ("2026-12-23", 8))).encode()
            # nothing new: no file is touched, not even its time of change
            kept = state(folder)
            result, text, urls = update("lotto", folder, answer, now=datetime(2027, 1, 3, 9, 0))
            assert result["added"] == [] and state(folder) == kept and "no new draw" in text and asked_from(urls[0]) == at("2027-01-02")

        # --- a date is written once: the export's long date, zero-padded numbers, other numbers ---------------------
        folder = os.path.join(root, "long", "euromillions")
        put(folder, "euromillions", 2026, ["2026-01-13 00:00:00.0000000;6;10;18;44;47;2;10", "2026-01-09 00:00:00.0000000;03;09;21;30;41;01;12"])
        kept = state(folder)
        stars = lambda day, numbers, pair: draw(day, numbers, secondary=pair, hour=20)
        result, text, urls = update("euromillions", folder, [stars("2026-01-13", [6, 10, 18, 44, 47], [2, 10])], now=datetime(2026, 1, 14, 5, 0))
        assert result["added"] == [] and result["leftOut"] == [("2026-01-13", "already stored")] and state(folder) == kept
        assert "other numbers" not in text and asked_from(urls[0]) == at("2026-01-13") and "game-names=Euro+Millions" in urls[0]
        result, text, urls = update("euromillions", folder, [stars("2026-01-09", [3, 9, 21, 30, 41], [1, 12])], since="2026-01-09", until="2026-01-09")
        assert result["leftOut"] == [("2026-01-09", "already stored")] and state(folder) == kept and "other numbers" not in text
        result, text, urls = update("euromillions", folder, [stars("2026-01-13", [6, 10, 18, 44, 48], [2, 10])], now=datetime(2026, 1, 14, 5, 0))
        assert result["added"] == [] and result["leftOut"] == [("2026-01-13", "already stored with other numbers")] and state(folder) == kept
        assert text.count("the stored row is kept") == 1 and "6;10;18;44;47;2;10" in text and "6;10;18;44;48;2;10" in text, text
        # two draws of one date in an answer: the first is kept
        result, text, urls = update("euromillions", folder, [stars("2026-01-16", [1, 2, 3, 4, 5], [1, 2]), stars("2026-01-16", [6, 7, 8, 9, 10], [3, 4])],
                                    now=datetime(2026, 1, 17, 5, 0))
        assert result["added"] == [("2026-01-16", "euromillions-gamedata-NL-2026.csv")] and text.count("the first is kept") == 1
        assert read(os.path.join(folder, "euromillions-gamedata-NL-2026.csv")).startswith(head["euromillions"] + b"2026-01-16;1;2;3;4;5;1;2\r\n2026-01-13 00:00")

        # --- a file without a byte-order mark stays without, a file with LF stays LF --------------------------------
        folder = os.path.join(root, "lf", "pick3")
        path = put(folder, "pick3", 2026, ["2026-12-29;4;5;6", "2026-12-27;7;8;9"], ending=b"\n", mark=b"", last=False)
        update("pick3", folder, [draw("2026-12-30", "111")], now=datetime(2026, 12, 31, 5, 0))
        assert read(path) == b"Datum;Nummer 1;Nummer 2;Nummer 3\n2026-12-30;1;1;1\n2026-12-29;4;5;6\n2026-12-27;7;8;9"
        # by hand, between two rows; then under the last row, which has no line ending and gets one
        result, text, urls = update("pick3", folder, [draw("2026-12-28", "222")], since="2026-12-28", until="2026-12-28")
        assert read(path) == b"Datum;Nummer 1;Nummer 2;Nummer 3\n2026-12-30;1;1;1\n2026-12-29;4;5;6\n2026-12-28;2;2;2\n2026-12-27;7;8;9"
        assert result["older"] == ["2026-12-28"] and len(urls) == 1
        assert asked_from(urls[0]) == at("2026-12-28") and asked_to(urls[0]) == at("2026-12-29") - 1, "since and until are whole UTC days, both inclusive"
        update("pick3", folder, [draw("2026-12-26", "333")], since="2026-12-26", until="2026-12-26")
        assert read(path) == b"Datum;Nummer 1;Nummer 2;Nummer 3\n2026-12-30;1;1;1\n2026-12-29;4;5;6\n2026-12-28;2;2;2\n2026-12-27;7;8;9\n2026-12-26;3;3;3\n"

        # --- by hand into an older year: the row at its place, every other byte as it was ---------------------------
        folder = os.path.join(root, "hand", "lotto")
        older = put(folder, "lotto", 2025, [lotto_row("2025-12-27", 1), lotto_row("2025-12-24", 2), lotto_row("2025-12-20", 3)])
        put(folder, "lotto", 2026, [lotto_row("2026-01-03", 4)])
        kept, before = state(folder), read(older)
        result, text, urls = update("lotto", folder, [lotto_draw("2025-12-31", 30, hour=18)], since="2025-12-31", until="2025-12-31")
        cut = len(head["lotto"])
        assert read(older) == before[:cut] + (lotto_row("2025-12-31", 30) + "\r\n").encode() + before[cut:]
        assert result["added"] == [("2025-12-31", "lotto-gamedata-NL-2025.csv")] and result["older"] == ["2025-12-31"]
        assert asked_from(urls[0]) == at("2025-12-31") and asked_to(urls[0]) == at("2026-01-01") - 1
        before = read(older)
        result, text, urls = update("lotto", folder, [lotto_draw("2025-12-22", 31)], since="2025-12-21", until="2025-12-23")
        cut = before.index(b"2025-12-20;")
        assert read(older) == before[:cut] + (lotto_row("2025-12-22", 31) + "\r\n").encode() + before[cut:]
        assert asked_from(urls[0]) == at("2025-12-21") and asked_to(urls[0]) == at("2025-12-24") - 1
        assert state(folder)["lotto-gamedata-NL-2026.csv"] == kept["lotto-gamedata-NL-2026.csv"]
        for bad in ({"since": "2026-01-02", "until": "2026-01-01"}, {"since": "31-12-2025"}, {"until": "2025-12-32"}):
            result, text, urls = update("lotto", folder, [], **bad)
            assert isinstance(result, ValueError) and urls == [], (bad, result)

        # --- a row with another number of fields than the header is refused -----------------------------------------
        folder = os.path.join(root, "short", "lotto")
        put(folder, "lotto", 2026, [lotto_row("2026-12-26", 1)])
        kept = state(folder)
        result, text, urls = update("lotto", folder, [draw("2026-12-30", six(11)), draw("2027-01-02", six(21), bonus=[27, 28])], now=datetime(2027, 1, 3, 5, 0))
        assert result["added"] == [] and state(folder) == kept and text.count("is refused") == 2, text
        assert result["leftOut"] == [("2026-12-30", "7 fields, the header has 8"), ("2027-01-02", "9 fields, the header has 8")]

        # --- a window of 100 days is asked in three, oldest first; an answer of a full page says so ------------------
        folder = os.path.join(root, "windows", "pick3")
        path = put(folder, "pick3", 2026, ["2026-09-01;1;2;3"])
        day_after = lambda url: datetime.fromtimestamp(asked_from(url) / 1000 + 24 * 3600, tz=timezone.utc).strftime("%Y-%m-%d")
        result, text, urls = update("pick3", folder, lambda url: [draw(day_after(url), "456")], now=datetime(2026, 12, 10, 0, 0))
        spans = [(asked_from(url), asked_to(url)) for url in urls]
        assert len(spans) == 3 == result["windows"] and spans[0][0] == at("2026-09-01") and spans[2][1] == at("2026-12-10"), spans
        assert all(b - a <= WINDOW_DAYS * DAY_MS for a, b in spans) and all(spans[i + 1][0] == spans[i][1] + 1 for i in (0, 1)), spans
        assert read(path) == head["pick3"] + b"2026-12-01;4;5;6\r\n2026-10-17;4;5;6\r\n2026-09-02;4;5;6\r\n2026-09-01;1;2;3\r\n"
        assert request_windows(0, WINDOW_DAYS * DAY_MS) == [(0, WINDOW_DAYS * DAY_MS)] and request_windows(5, 4) == []
        assert "WARNING" not in text
        result, text, urls = update("pick3", folder, [draw("2026-12-01", "456")] * PAGE_SIZE, now=datetime(2026, 12, 2, 5, 0))
        assert text.count("WARNING") == 1 and "62 draws" in text and result["added"] == []
        # a row dated after now: nothing is asked
        result, text, urls = update("pick3", folder, [], now=datetime(2026, 11, 1, 5, 0))
        assert urls == [] and result["windows"] == 0 and "nothing to ask" in text

        # --- a dry run writes and creates nothing, a prize table neither --------------------------------------------
        folder = os.path.join(root, "dry", "lotto")
        put(folder, "lotto", 2026, [lotto_row("2026-12-26", 1)])
        answer = [lotto_draw("2026-12-30", 11, tiers=True), lotto_draw("2027-01-02", 21, tiers=True)]
        kept = state(folder)
        result, text, urls = update("lotto", folder, answer, dryRun=True, now=datetime(2027, 1, 3, 5, 0))
        assert state(folder) == kept and result["dryRun"] and text.count("would be added") == 2 and "added to" not in text.replace("would be added to", "")
        assert result["added"] == [("2026-12-30", "lotto-gamedata-NL-2026.csv"), ("2027-01-02", "lotto-gamedata-NL-2027.csv")]
        assert result["created"] == ["lotto-gamedata-NL-2027.csv"]
        result, text, urls = update("lotto", folder, answer, now=datetime(2027, 1, 3, 5, 0))
        assert sorted(os.listdir(folder)) == ["lotto-gamedata-NL-2026.csv", "lotto-gamedata-NL-2027.csv", "lotto-prizes.json"]
        with open(os.path.join(folder, "lotto-prizes.json")) as handle:
            assert sorted(json.load(handle)) == ["2026-12-30", "2027-01-02"], "the prize tables are kept as before"

        # --- the prize table, a temporary file and other names in the folder are not year files ---------------------
        stray = head["lotto"] + (lotto_row("2027-06-01", 30) + "\r\n").encode()
        for name in (".lotto-gamedata-NL-2027-abc.tmp", "lotto-gamedata-NL-2027.csv.1", "lotto-gamedata-NL-20271.csv", "lotto-gamedata-NL-2028.csv.tmp",
                     "vikinglotto-gamedata-NL-2027.csv", "xlotto-gamedata-NL-2028.csv", "lotto-gamedata-nl-2028.csv", "notes.csv"):
            with open(os.path.join(folder, name), "wb") as handle:
                handle.write(stray)
        os.makedirs(os.path.join(folder, "lotto-gamedata-NL-2029.csv"))
        assert year_files(folder, "lotto") == {year: os.path.join(folder, f"lotto-gamedata-NL-{year}.csv") for year in (2026, 2027)}
        assert year_files(os.path.join(root, "absent"), "lotto") == {} and year_files(folder, "pick3") == {}
        kept = state(folder)
        result, text, urls = update("lotto", folder, [lotto_draw("2027-01-06", 5)], now=datetime(2027, 1, 7, 5, 0))
        assert asked_from(urls[0]) == at("2027-01-02") and result["added"] == [("2027-01-06", "lotto-gamedata-NL-2027.csv")]
        after = state(folder)
        assert sorted(after) == sorted(kept) and all(after[name] == kept[name] for name in kept if name != "lotto-gamedata-NL-2027.csv")

        # --- a failed fetch raises and writes nothing; a failed write leaves no temporary file ----------------------
        kept = state(folder)
        result, text, urls = update("lotto", folder, ConnectionError("no route"), now=datetime(2027, 1, 10, 5, 0))
        assert isinstance(result, ConnectionError) and len(urls) == 1 and state(folder) == kept
        folder = os.path.join(root, "fail", "lotto")
        put(folder, "lotto", 2026, [lotto_row("2026-06-03", 1)])
        kept, count = state(folder), []
        def second_fails(url):
            count.append(url)
            if len(count) == 2:
                raise ConnectionError("no route")
            return [lotto_draw("2026-06-06", 2, tiers=True)]
        result, text, urls = update("lotto", folder, second_fails, now=datetime(2026, 12, 1, 5, 0))
        assert isinstance(result, ConnectionError) and len(urls) == 2 and state(folder) == kept, "one failed window: nothing of the others is written"
        replace = os.replace
        def no_replace(source, target):
            assert os.path.dirname(source) == folder and not source.endswith(".csv") and os.path.exists(source)
            raise OSError("disk full")
        os.replace = no_replace
        try:
            result, text, urls = update("lotto", folder, [lotto_draw("2026-06-06", 2)], now=datetime(2026, 6, 7, 5, 0))
        finally:
            os.replace = replace
        assert isinstance(result, OSError) and state(folder) == kept, (result, os.listdir(folder))

        # --- what is not a lottery game's folder raises before anything is asked ------------------------------------
        for name in ("crypto", "Lotto", "", None):
            result, text, urls = update(name, folder, [])
            assert isinstance(result, ValueError) and "not a lottery game" in str(result) and urls == [], (name, result)
        folder = os.path.join(root, "none", "lotto")
        os.makedirs(folder)
        with open(os.path.join(folder, "lotto-prizes.json"), "w") as handle:
            handle.write("{}")
        result, text, urls = update("lotto", folder, [])
        assert isinstance(result, ValueError) and "no year file" in str(result) and urls == []
        open(os.path.join(folder, "lotto-gamedata-NL-2027.csv"), "wb").close()        # 0 bytes: a missing file
        kept = state(folder)
        result, text, urls = update("lotto", folder, [lotto_draw("2027-01-02", 21)])
        assert isinstance(result, ValueError) and "no year file" in str(result) and urls == [] and state(folder) == kept
        # a line without a date is left where it is, and said
        folder = os.path.join(root, "odd", "pick3")
        path = put(folder, "pick3", 2026, ["2026-12-29;4;5;6", "", "total;3", "2026-12-27;7;8;9"])
        result, text, urls = update("pick3", folder, [draw("2026-12-28", "222")], since="2026-12-28", until="2026-12-28")
        assert read(path) == head["pick3"] + b"2026-12-29;4;5;6\r\n\r\ntotal;3\r\n2026-12-28;2;2;2\r\n2026-12-27;7;8;9\r\n"
        assert text.count("a line without a date is left as it is") == 1

        # --- the same under TZ=UTC (the schedule) and TZ=Europe/Brussels (a run by hand) -----------------------------
        zone, seen = os.environ.get("TZ"), []
        try:
            for tz in ("UTC", "Europe/Brussels"):
                os.environ["TZ"] = tz
                time.tzset()
                folder = os.path.join(root, "tz-" + tz.replace("/", "-"), "pick3")
                put(folder, "pick3", 2026, ["2026-12-30;1;2;3"])
                # 23:30 UTC on 31 December is 00:30 on 1 January in Brussels: the draw of 31 December, in the 2026 file
                result, text, urls = update("pick3", folder, [draw("2026-12-31", "098", hour=23, minute=30)], now=datetime(2027, 1, 1, 0, 10))
                seen.append((result["added"], result["created"], result["from"], result["to"], urls, {name: value[0] for name, value in state(folder).items()}))
                # the clock of the call, a folder without a row: the last 30 days up to now
                empty = os.path.join(root, "tz-" + tz.replace("/", "-"), "lotto")
                put(empty, "lotto", 2026, [])
                result, text, urls = update("lotto", empty, [])
                assert abs(asked_to(urls[0]) - time.time() * 1000) < 120000 and asked_to(urls[0]) - asked_from(urls[0]) == EMPTY_FOLDER_DAYS * DAY_MS, (tz, urls)
        finally:
            if zone is None:
                os.environ.pop("TZ", None)
            else:
                os.environ["TZ"] = zone
            time.tzset()
        assert seen[0] == seen[1], "the result must not depend on TZ"
        assert seen[0][0] == [("2026-12-31", "pick3-gamedata-NL-2026.csv")] and seen[0][1] == []
        assert seen[0][2] == at("2026-12-30") and seen[0][3] == at("2027-01-01", 0, 10)

        # --- the rows of an answer: as getLatestData made them --------------------------------------------------------
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rows = DataFetcher().rows_of([
                lotto_draw("2026-12-30", 11), draw("2026-12-29", [3, 9, 21, 30, 41], secondary=[1, 12]), draw("2026-12-31", "098"),
                draw("2026-12-31", "430109Scorpio"), {"drawTime": at("2027-01-01", 19), "results": []}, draw("2027-01-02", "4301Scorpio")])
        assert rows == ["2026-12-30;11;12;13;14;15;16;17", "2026-12-29;3;9;21;30;41;1;12", "2026-12-31;0;9;8", "2026-12-31;4;3;0;1;0;9;Schorpioen"], rows
        assert "Skipping 2027-01-01: no numbers published yet" in out.getvalue() and "Skipping 2027-01-02: malformed Joker+ draw" in out.getvalue()

        # --- a date is written once over the WHOLE folder: a row of 2027 that sits in the 2026 file is not written -----
        # --- again into the 2027 file ------------------------------------------------------------------------------
        folder = os.path.join(root, "misfiled", "pick3")
        put(folder, "pick3", 2026, ["2027-01-01;5;5;5", "2026-12-31;0;9;8"])
        kept = state(folder)
        result, text, urls = update("pick3", folder, [draw("2027-01-01", "555")], now=datetime(2027, 1, 2, 5, 0))
        assert result["added"] == [] and result["leftOut"] == [("2027-01-01", "already stored")] and state(folder) == kept, result

        # --- a new year's file takes the header of the NEWEST year file, bytes as they are: no BOM and LF when that ---
        # --- file has none (Keno's 2025 file has no BOM), and CRLF after a header that has no line ending -----------
        folder = os.path.join(root, "headers", "pick3")
        put(folder, "pick3", 2025, ["2025-12-30;1;1;1"])                                    # BOM, CRLF
        put(folder, "pick3", 2026, ["2026-12-31;2;2;2"], ending=b"\n", mark=b"")            # no BOM, LF: the newest
        result, text, urls = update("pick3", folder, [draw("2027-01-01", "333")], now=datetime(2027, 1, 2, 5, 0))
        assert result["created"] == ["pick3-gamedata-NL-2027.csv"], result
        assert read(os.path.join(folder, "pick3-gamedata-NL-2027.csv")) == headers["pick3"] + b"\n2027-01-01;3;3;3\n"
        folder = os.path.join(root, "bare-header", "pick3")
        bare = put(folder, "pick3", 2026, [], last=False)                                   # only a header, no line ending
        assert read(bare) == bom + headers["pick3"]
        result, text, urls = update("pick3", folder, [draw("2027-01-01", "333"), draw("2026-12-31", "444")], now=datetime(2027, 1, 2, 5, 0))
        assert read(os.path.join(folder, "pick3-gamedata-NL-2027.csv")) == head["pick3"] + b"2027-01-01;3;3;3\r\n"
        assert read(bare) == head["pick3"] + b"2026-12-31;4;4;4\r\n"

        # --- the number of fields is that of the header of the row's OWN year file, not of the newest file ----------
        folder = os.path.join(root, "columns", "pick3")
        put(folder, "pick3", 2026, ["2026-12-30;1;2;3"])
        wide = os.path.join(folder, "pick3-gamedata-NL-2025.csv")
        with open(wide, "wb") as handle:
            handle.write(bom + b"Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4\r\n2025-12-30;1;2;3;4\r\n")
        kept = state(folder)
        result, text, urls = update("pick3", folder, [draw("2025-12-31", "123")], since="2025-12-31", until="2025-12-31")
        assert result["added"] == [] and result["leftOut"] == [("2025-12-31", "4 fields, the header has 5")] and state(folder) == kept, result
        result, text, urls = update("pick3", folder, [draw("2025-12-31", "1234")], since="2025-12-31", until="2025-12-31")
        assert result["added"] == [("2025-12-31", "pick3-gamedata-NL-2025.csv")] and read(wide).endswith(b"\r\n2025-12-31;1;2;3;4\r\n2025-12-30;1;2;3;4\r\n")

        # --- a draw dated outside the days asked is left out: neither an older one in an ordinary run, nor one -------
        # --- dated after now (every later run would start from it) --------------------------------------------------
        folder = os.path.join(root, "outside", "pick3")
        put(folder, "pick3", 2026, ["2026-12-18;1;2;3", "2026-12-15;4;5;6"])
        kept = state(folder)
        result, text, urls = update("pick3", folder, [draw("2026-12-16", "111"), draw("2027-06-01", "222"), draw("2026-12-19", "333")],
                                    now=datetime(2026, 12, 20, 5, 0))
        assert result["added"] == [("2026-12-19", "pick3-gamedata-NL-2026.csv")] and result["created"] == [] and result["older"] == [], result
        assert sorted(result["leftOut"]) == [("2026-12-16", "outside the days asked"), ("2027-06-01", "outside the days asked")]
        assert text.count("is left out, its date is outside the days asked (2026-12-18 to 2026-12-20)") == 2
        assert sorted(os.listdir(folder)) == ["pick3-gamedata-NL-2026.csv"]

        # --- since moves the start back, never forward: by hand from 25 December on a folder that ends on the 18th ---
        # --- is asked from the 18th, so no draw in between is skipped for good ---------------------------------------
        folder = os.path.join(root, "since-late", "pick3")
        put(folder, "pick3", 2026, ["2026-12-18;1;2;3"])
        answer = lambda url: [draw(f"2026-12-{day}", "777") for day in range(18, 28) if asked_from(url) <= at(f"2026-12-{day}", 19) <= asked_to(url)]
        result, text, urls = update("pick3", folder, answer, since="2026-12-25", until="2026-12-27")
        assert asked_from(urls[0]) == at("2026-12-18") and asked_to(urls[0]) == at("2026-12-28") - 1, urls
        assert [date for date, name in result["added"]] == [f"2026-12-{day}" for day in range(19, 28)] and result["older"] == [], result
        assert "since (2026-12-25) is after the newest stored draw (2026-12-18)" in text
        result, text, urls = update("pick3", folder, [], since="2026-12-27", until="2026-12-25")
        assert isinstance(result, ValueError) and urls == []

        # --- a row another process writes while the fetch is under way is kept: the folder is read again after it ---
        folder = os.path.join(root, "meanwhile", "pick3")
        path = put(folder, "pick3", 2026, ["2026-12-30;1;2;3", "2026-12-28;7;8;9"])
        def other_process(url):
            with open(path, "wb") as handle:        # a run by hand puts 29 December in while this one waits for its answer
                handle.write(head["pick3"] + b"2026-12-30;1;2;3\r\n2026-12-29;4;5;6\r\n2026-12-28;7;8;9\r\n")
            return [draw("2026-12-31", "098"), draw("2026-12-29", "456")]
        result, text, urls = update("pick3", folder, other_process, now=datetime(2027, 1, 1, 5, 0))
        assert read(path) == head["pick3"] + b"2026-12-31;0;9;8\r\n2026-12-30;1;2;3\r\n2026-12-29;4;5;6\r\n2026-12-28;7;8;9\r\n", read(path)
        assert result["added"] == [("2026-12-31", "pick3-gamedata-NL-2026.csv")], result

        # --- 'now' is the moment of the call, not of the import: one fetcher, two calls, the clock moved in between ---
        folder = os.path.join(root, "clock", "pick3")
        put(folder, "pick3", 2026, ["2026-12-30;1;2;3"])
        real, clock = globals()["datetime"], []
        class Clock(real):
            @classmethod
            def now(cls, tz=None):
                return clock[-1].astimezone(tz) if tz else clock[-1].replace(tzinfo=None)
        asked = []
        fetcher = stubbed([], asked)
        globals()["datetime"] = Clock
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                for moment in (real(2026, 12, 31, 5, 0, tzinfo=timezone.utc), real(2026, 12, 31, 9, 30, tzinfo=timezone.utc)):
                    clock.append(moment)
                    fetcher.update_game("pick3", folder)
        finally:
            globals()["datetime"] = real
        assert [asked_to(url) for url in asked] == [at("2026-12-31", 5), at("2026-12-31", 9, 30)], asked

        # --- the hand tool: a dry run unless --write, and nothing at all without a game -----------------------------
        folder = os.path.join(root, "data", "trainingData", "pick3")
        path = put(folder, "pick3", 2026, ["2026-12-29;4;5;6", "2026-12-27;7;8;9"])
        kept, asked = state(folder), []
        def tool(*arguments):
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                status = main(list(arguments), fetcher=stubbed([draw("2026-12-28", "222")], asked), root=root)
            return status, out.getvalue()
        status, text = tool()
        assert status == 2 and "usage:" in text and "--write" in text and asked == [] and state(folder) == kept
        status, text = tool("crypto")
        assert status == 2 and "not a lottery game" in text and asked == []
        status, text = tool("lotto")
        assert status == 2 and "no year file" in text and asked == [] and not os.path.exists(os.path.join(root, "data", "trainingData", "lotto"))
        status, text = tool("pick3", "--since", "2026-12-28", "--until", "2026-12-28")
        assert status == 0 and len(asked) == 1 and state(folder) == kept and "would be added" in text and "nothing is written" in text
        assert "would no longer match their fingerprint" in text
        status, text = tool("pick3", "--since", "2026-12-28", "--until", "2026-12-28", "--write")
        assert status == 0 and read(path) == head["pick3"] + b"2026-12-29;4;5;6\r\n2026-12-28;2;2;2\r\n2026-12-27;7;8;9\r\n"
        assert "older than the newest stored draw" in text and "no longer match their fingerprint and cannot be run again" in text


def main(argv=None, fetcher=None, root=None):
    """
    The hand tool (19 Dec 2026), run from the repo root on data/trainingData/<game>:

        python3 src/DataFetcher.py <game> [--since YYYY-MM-DD] [--until YYYY-MM-DD] [--write]

    A dry run unless --write: it prints what it would add and writes or creates nothing. Without a game it prints
    its usage and asks nothing. --since/--until are the only way to ask for a draw older than the newest stored one.
    Returns the exit status: 0, 1 when the fetch failed, 2 for a wrong call.
    """
    import argparse
    parser = argparse.ArgumentParser(
        prog="python3 src/DataFetcher.py",
        description="Fetches a lottery game's draws into data/trainingData/<game> (run it from the repo root). "
                    "A dry run unless --write.")
    parser.add_argument("game", nargs="?", help="one of: " + ", ".join(GAME_NAMES))
    parser.add_argument("--since", metavar="YYYY-MM-DD", help="the first day asked (UTC), in place of the day of the newest stored draw")
    parser.add_argument("--until", metavar="YYYY-MM-DD", help="the last day asked (UTC), in place of now")
    parser.add_argument("--write", action="store_true", help="write the new rows; without it nothing is written or created")
    args = parser.parse_args(argv)
    if not args.game:
        parser.print_help()
        return 2
    folder = os.path.join(root or os.getcwd(), "data", "trainingData", args.game)
    if args.game not in GAME_NAMES:
        print(f"{args.game!r} is not a lottery game of the draw API ({', '.join(GAME_NAMES)})")
        return 2
    if not year_files(folder, args.game):
        print(f"{args.game}: no year file in {folder} - run this from the repo root")
        return 2
    try:
        summary = (fetcher or DataFetcher()).update_game(args.game, folder, dryRun=not args.write, since=args.since, until=args.until)
    except Exception as e:
        print(f"Data fetch failed for {args.game}: {e}")
        return 1
    print(f"{args.game}: {summary['draws']} draw(s) in the answer, {len(summary['added'])} new row(s)"
          + (" written" if args.write else " - a dry run, nothing is written (--write writes)"))
    if summary["older"]:
        print(f"Note: {', '.join(summary['older'])} older than the newest stored draw - "
              + ("once written, deep-learning backtests pinned on or after such a date would no longer match their fingerprint "
                 "and could not be run again (src/BacktestPin.py)" if not args.write else
                 "deep-learning backtests pinned on or after such a date no longer match their fingerprint and cannot be "
                 "run again (src/BacktestPin.py)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
