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


def _holds_header(data):
    """Whether a year file's bytes hold a header line: anything but no byte at all or white space only (20 Dec 2026)."""
    return bool(data.strip())


def year_files_with_header(folder, dataset_name):
    """
    year_files without the files that hold no header line: 0 bytes, or white space only (20 Dec 2026). Such a file
    gives update_game no header to copy and the readers no row; a folder with nothing else is a folder without a
    year file for the daily run's download of the export (daily_fetch). A file that cannot be read stays in the
    answer: it is not known to be empty, and update_game says what is wrong with it.
    """
    found = {}
    for year, path in year_files(folder, dataset_name).items():
        try:
            with open(path, "rb") as handle:
                held = _holds_header(handle.read())
        except OSError:
            held = True
        if held:
            found[year] = path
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
    of fields)}. A file without a header line - 0 bytes, or white space only (_holds_header; white space since 20 Dec
    2026, until then its blank first line was read as a header of one field and every fetched row was refused) - is a
    missing file: it is not in the answer. A line that is not blank and has no date is left alone, with one line
    through `log`.
    """
    files, stored = {}, {}
    for year, path in sorted(year_files(folder, dataset_name).items()):
        with open(path, "rb") as handle:
            data = handle.read()
        if not _holds_header(data):
            continue
        lines = data.splitlines(keepends=True)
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


# The fetch blocks of the four entry points (20 Dec 2026). Until then Predictor.py and the three tuners each held a
# block of their own around update_game, and no test in the chain ran them. They are the two functions below, which
# the entry points call and the self-check runs with the API and the download stubbed; the self-check also reads the
# four files and fails when one of them calls update_game or lists the year files by itself again.

EXPORT_COMMAND = "wget -P {folder} https://prdlnboppreportsst.blob.core.windows.net/legal-reports/{file}"


def _put_back_set_aside(folder, dataset_name):
    """
    A '<file>.empty' that daily_fetch set aside and that is still there when a run starts (20 Dec 2026): the run that
    set it aside was ended during the download (the Stop button's SIGTERM, a SIGKILL: its finally did not run). With no
    '<file>' beside it, it is put back, so the game is asked and fails as before. Beside a '<file>', it is removed when
    it holds no header line; one that holds rows is never removed: both are left and a line says so.
    """
    pattern = re.compile(re.escape(str(dataset_name)) + r"-gamedata-NL-\d{4}\.csv\.empty")
    try:
        names = sorted(name for name in os.listdir(folder) if pattern.fullmatch(name))
    except OSError:
        return
    for name in names:
        aside, file = os.path.join(folder, name), name[:-len(".empty")]
        target = os.path.join(folder, file)
        try:
            if not os.path.exists(target):
                os.replace(aside, target)
                print(f"{dataset_name}: {name} was left by a run stopped during the download - put back as {file}")
                continue
            with open(aside, "rb") as handle:
                rows = _holds_header(handle.read())
            if rows:
                print(f"{dataset_name}: {name} holds rows beside {file} - both are left alone")
            else:
                os.remove(aside)
                print(f"{dataset_name}: {name} was left by a run stopped during the download - removed, {file} is there")
        except OSError as e:
            print(f"{dataset_name}: {name} could not be put back or removed: {e}")


def daily_fetch(fetcher, dataset_name, path, current_year, asked, failed, run, is_market_game, market_refresh):
    """
    A game's data before its prediction in the daily run (Predictor.py). `path` is the repo root; `asked` and
    `failed` are the run's lists of the lottery games whose draws were asked for and whose fetch failed (the run's
    status at its end: no_data_status), filled here; `run` executes a shell command (Command.run), `is_market_game`
    and `market_refresh` are Helpers.is_market_game and MarketGame.daily_refresh. Returns False when the game is to
    be skipped (a market game without history), else True.
    """
    dataPath = os.path.join(path, "data", "trainingData", dataset_name)
    file = f"{dataset_name}-gamedata-NL-{current_year}.csv"

    kwargs_wget = {
        "folder": dataPath,
        "file": file
    }

    if not is_market_game(dataset_name):
        _put_back_set_aside(dataPath, dataset_name)    # a '<file>.empty' left by a stopped run (20 Dec 2026)
    if is_market_game(dataset_name):
        # A market game's history is cut from the bars in
        # data/markets.sqlite3 (src/MarketGame.py): fetch the
        # newest bars and rewrite the yearly CSV here, where a
        # lottery game downloads its CSV. A source that does
        # not answer leaves the CSV a day short, and the run
        # predicts from what is on disk - as for the lottery.
        try:
            market_refresh(path, dataset_name)
        except Exception as e:
            print(f"{dataset_name}: market refresh failed - continuing with the existing history: {e}")
        if not os.path.exists(dataPath) or not any(f.endswith(".csv") for f in os.listdir(dataPath)):
            print(f"{dataset_name}: no market history yet - skipping")
            return False
    elif not year_files_with_header(dataPath, dataset_name):
        # A lottery game without any year file (a game on its first run): the export of the current
        # year is downloaded, the only case left for it (19 Dec 2026). Until then it was downloaded
        # whenever the current year's file was missing, and that day nothing was asked of the API.
        # A folder that holds only year files without a header line (0 bytes, or white space only) is such a folder
        # too (20 Dec 2026): until then it was a failed fetch on every run - no header to copy - until the file was
        # removed by hand. wget never writes over a file (it would save the export as '<file>.1', which is no year
        # file), so the empty file of the current year is set aside for the download ('<file>.empty', no year file
        # either) and put back when no export arrives: the folder is then as it was found, the fetch below fails
        # as it did before and the run's status still says the game has no data. A file of another year is left
        # alone. A set-aside or a download that raises OSError is one line and the fetch below (20 Dec 2026): the
        # game is asked and fails as before, never a crash of the game's prediction.
        headerless = sorted(os.path.basename(empty) for empty in year_files(dataPath, dataset_name).values())
        target, aside = os.path.join(dataPath, file), None
        others = [name for name in headerless if name != file]
        try:
            if file in headerless and not os.path.exists(target + ".empty"):    # never over a '.empty' with rows
                os.replace(target, target + ".empty")
                aside = target + ".empty"
                print(f"{dataset_name}: {file} holds no header line (0 bytes or white space only) - it is set aside and the export of {current_year} is downloaded in its place")
            if others:
                print(f"{dataset_name}: {', '.join(others)} without a header line (0 bytes or white space only) - left alone, only the file of {current_year} is downloaded")
            run(EXPORT_COMMAND.format(**kwargs_wget), verbose=False)
        except OSError as e:
            print(f"{dataset_name}: the export of {current_year} could not be downloaded: {e}")
        finally:
            try:
                if aside and os.path.exists(target):
                    os.remove(aside)
                elif aside:
                    os.replace(aside, target)
                    print(f"{dataset_name}: the export of {current_year} did not arrive - {file} is put back as it was")
            except OSError as e:
                print(f"{dataset_name}: {file}.empty could not be put back or removed: {e}")
    if not is_market_game(dataset_name) and year_files(dataPath, dataset_name):
        print("Starting data fetcher")
        # The draws are asked from the newest row of the game's whole folder on and each goes to the
        # file of its own year (DataFetcher.update_game, 19 Dec 2026): the game counts as asked
        # whether or not a file of the current year exists.
        # A failed/stalled fetch must not cost the day's
        # prediction for this game: the CSV on disk is at
        # worst one draw behind (the next run catches up via
        # the completeness-aware rebuild).
        asked.append(dataset_name)
        try:
            fetcher.update_game(dataset_name, dataPath)
        except Exception as e:
            failed.append(dataset_name)
            print(f"Data fetch failed for {dataset_name} - continuing with the existing CSV: {e}")
        # The prize tables of every draw this game has scored
        # tickets for (src/PrizeTables.py, 3 Nov 2026): the
        # fetch above keeps the new draws' tables, this fills
        # in the older ones once - a few requests the first
        # time, none after. A failure costs profit, never the run.
        prizeGame = prize_tables().game_of(dataset_name)
        if prizeGame:
            try:
                ticketDays = [f for f in os.listdir(os.path.join(path, "data", "database", dataset_name))
                              if f.endswith(".json") and f[:4].isdigit()]
                prize_tables().backfill(dataPath, prizeGame, ticketDays)
            except Exception as e:
                print(f"Prize tables for {dataset_name} could not be filled in: {e}")
    return True


def tuner_fetch(fetcher, dataset_name, dataPath, is_market_game=None, contained=True):
    """
    A game's new draws before its tuning (HyperoptBoost.py, HyperoptStatistics.py, HyperoptDeepLearning.py).
    `dataPath` is data/trainingData/<game>. `is_market_game` (Helpers.is_market_game) is given by the tuner that
    names the market games itself (HyperoptStatistics): they are not fetched. `contained` False lets anything that
    is not a failed fetch raise to the caller, as HyperoptDeepLearning's block did. A tuner downloads no export: a
    folder without a year file is not fetched, and one that holds only year files without a header line is a failed
    fetch with its line, until the daily run has downloaded the export. Returns "market", "fetched", "failed" or
    None (nothing to fetch).
    """
    try:
        if is_market_game is not None and is_market_game(dataset_name):
            # the market history is cut from the bars store by
            # Predictor.py / MarketsDaily.py; the lottery fetcher
            # has nothing to add to it (an empty game name would
            # hit the all-games endpoint and append every
            # lottery's draws to the file)
            print(f"{dataset_name}: market history, no lottery fetch")
            return "market"
        # any year file, not the current year's: each draw goes to the file of its own year (19 Dec 2026)
        elif year_files(dataPath, dataset_name):
            print("Starting data fetcher")
            # A failed/stalled fetch must not abort this game's
            # tuning - the CSV on disk is at worst one draw behind.
            # (Observed 2026-08-30 in the deep-learning tuner: the
            # autoencoder study for pick3 never ran because this
            # fetch - the THIRD one of the same run, the CSV already
            # fresh from the transformer/gnn entries seconds earlier -
            # threw into the per-dataset except.)
            try:
                fetcher.update_game(dataset_name, dataPath)
            except Exception as e:
                print(f"Data fetch failed for {dataset_name} - continuing with the existing CSV: {e}")
                return "failed"
            return "fetched"
    except Exception as e:
        if not contained:
            raise
        print("Failed to fetch data: ", e)
    return None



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
    _self_check_callers()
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


class _CallerScene:
    """
    A synthetic repo root for the self-check of daily_fetch, tuner_fetch and the hand tool's notes: year files as
    bytes, and the API, the download of the export, the market refresh and the prize backfill stubbed. No network,
    no real data. The clock stands at NOW (_self_check_callers), so every printed line is the same on every day.
    """
    BOM = b"\xef\xbb\xbf"
    HEADERS = {"pick3": b"Datum;Nummer 1;Nummer 2;Nummer 3",
               "lotto": b"Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Nummer 6;Bonus",
               "crypto": b"Datum;Nummer 1;Nummer 2;Nummer 3"}
    YEAR = 2026
    NOW = (2026, 12, 20, 5, 0)
    EXPORT_ROWS = ("2026-12-17;7;7;7", "2026-12-16;6;6;6")      # the rows of the export the stubbed download brings
    ASKING = "Asking Pick3 for the draws from {} 00:00:00 to 2026-12-20 05:00:00 UTC\n"

    def __init__(self, root):
        self.root = root
        self.urls, self.commands, self.refreshed, self.backfilled = [], [], [], []

    def folder(self, game):
        return os.path.join(self.root, "data", "trainingData", game)

    def file(self, game, year=YEAR):
        return f"{game}-gamedata-NL-{year}.csv"

    def content(self, game, rows):
        """A year file's bytes as the real ones are: a byte-order mark, the header, CRLF, the rows as given."""
        return b"".join(line + b"\r\n" for line in [self.BOM + self.HEADERS[game]] + [row.encode() for row in rows])

    def put(self, game, year, rows=(), raw=None):
        """One year file: the header and the rows, or the bytes of `raw` as they are (b"" for a file of 0 bytes)."""
        os.makedirs(self.folder(game), exist_ok=True)
        with open(os.path.join(self.folder(game), self.file(game, year)), "wb") as handle:
            handle.write(self.content(game, rows) if raw is None else raw)

    def state(self, game):
        """{name: bytes} of the game's folder; None when it does not exist."""
        folder, out = self.folder(game), {}
        if not os.path.isdir(folder):
            return None
        for name in sorted(os.listdir(folder)):
            with open(os.path.join(folder, name), "rb") as handle:
                out[name] = handle.read()
        return out

    @staticmethod
    def draw(day, numbers, bonus=None):
        """A draw as the API gives it, at 19:00 UTC; `numbers` a list, or the one string of Pick3."""
        results = [{"drawType": "normal", "primary": [str(n) for n in numbers] if isinstance(numbers, list) else [numbers]}]
        if bonus:
            results.append({"drawType": "bonus", "primary": [str(n) for n in bonus]})
        return {"drawTime": _ms(_utc_day(day, "day")) + 19 * 3600 * 1000, "results": results}

    def fetcher(self, answer=()):
        """A fetcher whose API holds the draws of `answer` and gives those inside the window asked, or raises `answer`."""
        def fetch(url, headers, game):
            self.urls.append(url)
            if isinstance(answer, Exception):
                raise answer
            first, last = (int(re.search(key + r"=(\d+)&", url).group(1)) for key in ("date-from", "date-to"))
            return {"draws": [d for d in answer if first <= d["drawTime"] <= last]}
        fetcher = DataFetcher()
        fetcher.fetch_json = fetch
        return fetcher

    def wget(self, export):
        """
        Command.run with wget stubbed. `export`: "arrives", "fails" (nothing is written, as for a 404 or no network)
        or "empty" (an answer without a body: a file of 0 bytes). As wget does, it never writes over a file: the
        export is saved as '<file>.1' beside one that exists (measured 20 Dec 2026 with GNU Wget 1.21.2).
        """
        def run(cmd, verbose=False):
            self.commands.append((cmd, verbose))
            match = re.fullmatch(r"wget -P (\S+) https://prdlnboppreportsst\.blob\.core\.windows\.net/legal-reports/(\S+)", cmd)
            assert match, cmd
            folder, name = match.groups()
            if export == "fails":
                return
            os.makedirs(folder, exist_ok=True)
            target = os.path.join(folder, name)
            if os.path.exists(target):
                target += ".1"
            with open(target, "wb") as handle:
                handle.write(b"" if export == "empty" else self.content(name.split("-")[0], self.EXPORT_ROWS))
        return run

    def backfill(self, dataPath, game, dates):
        """PrizeTables.backfill, stubbed: what it was asked."""
        self.backfilled.append((dataPath, game, sorted(dates)))

    def daily(self, game, answer=(), export="arrives", refresh=None):
        """daily_fetch as Predictor.py calls it: (its answer, the games asked, the games failed, what it printed)."""
        import contextlib, io
        def market_refresh(path, name):
            self.refreshed.append((path, name))
            if refresh is not None:
                raise refresh
        asked, failed, out = [], [], io.StringIO()
        with contextlib.redirect_stdout(out):
            go = daily_fetch(self.fetcher(answer), game, self.root, self.YEAR, asked, failed, run=self.wget(export),
                             is_market_game=lambda name: "crypto" in name, market_refresh=market_refresh)
        return go, asked, failed, out.getvalue()

    def tuner(self, game, answer=(), **arguments):
        """tuner_fetch as the tuners call it: (its answer or the exception it raised, what it printed)."""
        import contextlib, io
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            try:
                result = tuner_fetch(self.fetcher(answer), game, self.folder(game), **arguments)
            except Exception as exc:
                result = exc
        return result, out.getvalue()

    def tool(self, *arguments, answer=()):
        """The hand tool on this root: (its exit status, what it printed)."""
        import contextlib, io
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            status = main(list(arguments), fetcher=self.fetcher(answer), root=self.root)
        return status, out.getvalue()


# --- the daily run ---------------------------------------------------------------------------------------------------

def _check_daily_market_game_is_refreshed_not_fetched(scene):
    scene.put("crypto", 2026, ["2026-12-19;1;2;3"])
    before = scene.state("crypto")
    assert scene.daily("crypto") == (True, [], [], "")
    assert scene.refreshed == [(scene.root, "crypto")] and scene.state("crypto") == before
    assert scene.commands == [] and scene.urls == [] and scene.backfilled == [], "no download, no API, no prize table"


def _check_daily_market_refresh_failure_goes_on(scene):
    scene.put("crypto", 2026, ["2026-12-19;1;2;3"])
    go, asked, failed, text = scene.daily("crypto", refresh=RuntimeError("no bars"))
    assert go is True and asked == [] and failed == []
    assert text == "crypto: market refresh failed - continuing with the existing history: no bars\n", text


def _check_daily_market_game_without_history_is_skipped(scene):
    # no folder; a folder without a csv
    os.makedirs(scene.folder("cryptomonth"))
    with open(os.path.join(scene.folder("cryptomonth"), "cryptomonth-returns.tsv"), "w") as handle:
        handle.write("x")
    for game in ("cryptoweek", "cryptomonth"):
        go, asked, failed, text = scene.daily(game)
        assert go is False and asked == [] and failed == [] and text == f"{game}: no market history yet - skipping\n", (game, go, text)
    assert scene.commands == [] and scene.urls == [] and len(scene.refreshed) == 2


def _check_daily_first_run_downloads_the_export(scene):
    go, asked, failed, text = scene.daily("pick3", answer=[scene.draw("2026-12-18", "888"), scene.draw("2026-12-17", "777")])
    assert scene.commands == [(f"wget -P {scene.folder('pick3')} https://prdlnboppreportsst.blob.core.windows.net/legal-reports/pick3-gamedata-NL-2026.csv", False)], scene.commands
    assert (go, asked, failed) == (True, ["pick3"], []) and scene.refreshed == []
    assert text == ("Starting data fetcher\n" + scene.ASKING.format("2026-12-17") + "2026-12-18;8;8;8\n2026-12-17;7;7;7\n"
                    "pick3: 2026-12-18;8;8;8 added to pick3-gamedata-NL-2026.csv\n"), text
    assert scene.state("pick3") == {"pick3-gamedata-NL-2026.csv": scene.content("pick3", ("2026-12-18;8;8;8",) + scene.EXPORT_ROWS)}


def _check_daily_first_run_without_export_asks_nothing(scene):
    assert scene.daily("pick3", answer=[scene.draw("2026-12-18", "888")], export="fails") == (True, [], [], "")
    assert len(scene.commands) == 1 and scene.urls == [] and scene.state("pick3") is None


def _check_daily_fetch_adds_the_new_draw(scene):
    scene.put("pick3", 2026, ["2026-12-18;8;8;8"])
    go, asked, failed, text = scene.daily("pick3", answer=[scene.draw("2026-12-19", "999"), scene.draw("2026-12-18", "888")])
    assert (go, asked, failed) == (True, ["pick3"], []) and no_data_status(asked, failed) == 0
    assert text == ("Starting data fetcher\n" + scene.ASKING.format("2026-12-18") + "2026-12-19;9;9;9\n2026-12-18;8;8;8\n"
                    "pick3: 2026-12-19;9;9;9 added to pick3-gamedata-NL-2026.csv\n"), text
    assert scene.state("pick3") == {"pick3-gamedata-NL-2026.csv": scene.content("pick3", ["2026-12-19;9;9;9", "2026-12-18;8;8;8"])}
    assert scene.commands == [] and scene.backfilled == [], "no download beside a year file, no prize table for Pick3"


def _check_daily_prize_tables_are_filled_in(scene):
    scene.put("lotto", 2026, ["2026-12-16;1;2;3;4;5;6;7"])
    days = os.path.join(scene.root, "data", "database", "lotto")
    os.makedirs(days)
    for name in ("2026-12-16.json", "2026-12-2.json", "notes.json", "2026-12-12.txt"):
        open(os.path.join(days, name), "w").close()
    go, asked, failed, text = scene.daily("lotto")
    assert (go, asked, failed) == (True, ["lotto"], []) and text.endswith("lotto: no new draw\n"), text
    assert scene.backfilled == [(scene.folder("lotto"), "lotto", ["2026-12-16.json", "2026-12-2.json"])], scene.backfilled


def _check_daily_failed_fetch_is_counted_and_goes_on(scene):
    scene.put("lotto", 2026, ["2026-12-16;1;2;3;4;5;6;7"])
    before = scene.state("lotto")
    go, asked, failed, text = scene.daily("lotto", answer=ConnectionError("no route"))
    assert (go, asked, failed) == (True, ["lotto"], ["lotto"]) and no_data_status(asked, failed) == NO_DATA_EXIT
    lines = text.splitlines()
    assert lines[0] == "Starting data fetcher" and lines[2] == "Data fetch failed for lotto - continuing with the existing CSV: no route", lines
    # the prize tables are tried all the same; without the game's day files that costs one line, never the run
    assert len(lines) == 4 and lines[3].startswith("Prize tables for lotto could not be filled in: "), lines
    assert scene.state("lotto") == before and scene.backfilled == [] and scene.commands == []


# --- a folder that holds only year files without a header line (20 Dec 2026) ----------------------------------------

def _check_daily_empty_file_is_replaced_by_the_export(scene):
    for raw in (b"", b" \r\n\t\n"):          # 0 bytes; white space only
        scene.put("pick3", 2026, raw=raw)
        scene.urls.clear(), scene.commands.clear()
        go, asked, failed, text = scene.daily("pick3", answer=[scene.draw("2026-12-18", "888")])
        assert (go, asked, failed) == (True, ["pick3"], []) and len(scene.commands) == 1 and len(scene.urls) == 1, (raw, asked, failed)
        assert text == ("pick3: pick3-gamedata-NL-2026.csv holds no header line (0 bytes or white space only) - it is set aside "
                        "and the export of 2026 is downloaded in its place\n"
                        "Starting data fetcher\n" + scene.ASKING.format("2026-12-17") + "2026-12-18;8;8;8\n"
                        "pick3: 2026-12-18;8;8;8 added to pick3-gamedata-NL-2026.csv\n"), text
        # the export under the year file's own name (not '<file>.1'), the fetched draw on top of it, nothing else left
        assert scene.state("pick3") == {"pick3-gamedata-NL-2026.csv": scene.content("pick3", ("2026-12-18;8;8;8",) + scene.EXPORT_ROWS)}, raw
        os.remove(os.path.join(scene.folder("pick3"), "pick3-gamedata-NL-2026.csv"))


def _check_daily_empty_file_without_export_fails_as_before(scene):
    scene.put("pick3", 2026, raw=b" \n")
    path = os.path.join(scene.folder("pick3"), "pick3-gamedata-NL-2026.csv")
    before = (scene.state("pick3"), os.stat(path).st_mtime_ns)
    for run in (1, 2):
        go, asked, failed, text = scene.daily("pick3", answer=[scene.draw("2026-12-18", "888")], export="fails")
        # asked and failed on every run, as before 20 Dec 2026: a run with nothing but this game ends with status 74
        assert (go, asked, failed) == (True, ["pick3"], ["pick3"]) and no_data_status(asked, failed) == NO_DATA_EXIT, (run, asked, failed)
        assert text.splitlines() == [
            "pick3: pick3-gamedata-NL-2026.csv holds no header line (0 bytes or white space only) - it is set aside and the export of 2026 is downloaded in its place",
            "pick3: the export of 2026 did not arrive - pick3-gamedata-NL-2026.csv is put back as it was",
            "Starting data fetcher",
            f"Data fetch failed for pick3 - continuing with the existing CSV: pick3: no year file (pick3-gamedata-NL-<year>.csv) with a header line in {scene.folder('pick3')}"], text
        # the folder is as it was found: the same file, the same bytes, nothing beside it
        assert (scene.state("pick3"), os.stat(path).st_mtime_ns) == before and scene.urls == [] and len(scene.commands) == run
    # a download that raises OSError puts the file back too, and the game is asked and fails as above (20 Dec 2026:
    # until then the OSError reached Predictor, a crash with status 1 and the game not asked)
    def raising(cmd, verbose=False):
        raise OSError("no shell")
    scene.wget = lambda export: raising
    go, asked, failed, text = scene.daily("pick3")
    assert (go, asked, failed) == (True, ["pick3"], ["pick3"]) and (scene.state("pick3"), os.stat(path).st_mtime_ns) == before, (asked, failed)
    assert text.splitlines()[1:4] == ["pick3: the export of 2026 could not be downloaded: no shell",
                                      "pick3: the export of 2026 did not arrive - pick3-gamedata-NL-2026.csv is put back as it was",
                                      "Starting data fetcher"], text
    del scene.wget
    # a set-aside that raises OSError: nothing moved, the same line, asked and failed
    replace = os.replace
    def no_replace(source, target):
        raise OSError("read-only file system")
    os.replace = no_replace
    try:
        go, asked, failed, text = scene.daily("pick3")
    finally:
        os.replace = replace
    assert (go, asked, failed) == (True, ["pick3"], ["pick3"]) and (scene.state("pick3"), os.stat(path).st_mtime_ns) == before, (asked, failed)
    assert text.splitlines()[:2] == ["pick3: the export of 2026 could not be downloaded: read-only file system", "Starting data fetcher"], text
    assert len(scene.commands) == 2, "no download without the set-aside"
    # a put-back that raises OSError (20 Dec 2026): one line, no exception; the '.empty' stays for the next run to put back
    calls = []
    def put_back_fails(source, target):
        calls.append(target)
        if len(calls) == 2:
            raise OSError("read-only file system")
        replace(source, target)
    os.replace = put_back_fails
    try:
        go, asked, failed, text = scene.daily("pick3", export="fails")
    finally:
        os.replace = replace
    assert len(calls) == 2 and text.count("could not be put back or removed") == 1, (calls, text)
    assert "pick3: pick3-gamedata-NL-2026.csv.empty could not be put back or removed: read-only file system" in text.splitlines(), text
    assert scene.state("pick3") == {"pick3-gamedata-NL-2026.csv.empty": before[0]["pick3-gamedata-NL-2026.csv"]}, scene.state("pick3")
    replace(path + ".empty", path)
    assert (scene.state("pick3"), os.stat(path).st_mtime_ns) == before
    # the run on which the export arrives: the game is back
    go, asked, failed, text = scene.daily("pick3", answer=[scene.draw("2026-12-18", "888")])
    assert (asked, failed) == (["pick3"], []) and "did not arrive" not in text
    assert scene.state("pick3") == {"pick3-gamedata-NL-2026.csv": scene.content("pick3", ("2026-12-18;8;8;8",) + scene.EXPORT_ROWS)}


def _check_daily_empty_file_of_another_year_is_left(scene):
    scene.put("pick3", 2025, raw=b"\n")
    scene.put("pick3", 2026, raw=b"")
    scene.put("pick3", 2027, raw=b"")
    go, asked, failed, text = scene.daily("pick3")
    assert text.splitlines()[:2] == [
        "pick3: pick3-gamedata-NL-2026.csv holds no header line (0 bytes or white space only) - it is set aside and the export of 2026 is downloaded in its place",
        "pick3: pick3-gamedata-NL-2025.csv, pick3-gamedata-NL-2027.csv without a header line (0 bytes or white space only) - left alone, "
        "only the file of 2026 is downloaded"], text
    assert (asked, failed) == (["pick3"], []) and text.endswith("pick3: no new draw\n")
    assert scene.state("pick3") == {"pick3-gamedata-NL-2025.csv": b"\n", "pick3-gamedata-NL-2026.csv": scene.content("pick3", scene.EXPORT_ROWS),
                                    "pick3-gamedata-NL-2027.csv": b""}
    # only a file of another year: nothing is set aside; without an export the fetch fails as before, with one the game is back
    other = _CallerScene(os.path.join(scene.root, "other"))
    other.put("pick3", 2025, raw=b"")
    go, asked, failed, text = other.daily("pick3", export="fails")
    assert (asked, failed) == (["pick3"], ["pick3"]) and other.state("pick3") == {"pick3-gamedata-NL-2025.csv": b""} and other.urls == []
    assert text.count("left alone") == 1 and "set aside" not in text and "put back" not in text and "no year file" in text, text
    go, asked, failed, text = other.daily("pick3")
    assert (asked, failed) == (["pick3"], []) and text.count("left alone") == 1 and "set aside" not in text
    assert other.state("pick3") == {"pick3-gamedata-NL-2025.csv": b"", "pick3-gamedata-NL-2026.csv": other.content("pick3", other.EXPORT_ROWS)}


def _check_daily_empty_new_year_file_beside_rows_is_as_before(scene):
    # NOT the case above: good older files and a file of 0 bytes for the current year (18-19 Dec 2026). No download,
    # nothing removed; printed lines and files are those of update_game alone on the same folder.
    twin = _CallerScene(os.path.join(scene.root, "twin"))
    answer = [scene.draw("2025-12-31", "111"), scene.draw("2026-01-01", "222")]
    for one in (scene, twin):
        one.put("pick3", 2025, ["2025-12-30;3;3;3"])
        one.put("pick3", 2026, raw=b"")
    go, asked, failed, text = scene.daily("pick3", answer=answer)
    import contextlib, io
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        twin.fetcher(answer).update_game("pick3", twin.folder("pick3"))
    assert text == "Starting data fetcher\n" + out.getvalue() and "(a new file)" in text, text
    assert scene.commands == [] and (go, asked, failed) == (True, ["pick3"], [])
    assert scene.state("pick3") == twin.state("pick3") == {"pick3-gamedata-NL-2025.csv": scene.content("pick3", ["2025-12-31;1;1;1", "2025-12-30;3;3;3"]),
                                                           "pick3-gamedata-NL-2026.csv": scene.content("pick3", ["2026-01-01;2;2;2"])}


def _check_daily_export_without_a_body_recovers_on_the_next_run(scene):
    # a first run whose download brings a file of 0 bytes: asked and failed, as before 20 Dec 2026
    go, asked, failed, text = scene.daily("pick3", export="empty")
    assert (asked, failed) == (["pick3"], ["pick3"]) and scene.state("pick3") == {"pick3-gamedata-NL-2026.csv": b""}
    assert text.splitlines()[0] == "Starting data fetcher" and "no year file" in text and scene.urls == []
    # until 20 Dec 2026 every later run failed the same way; now the next one downloads the export again - an export
    # without a body once more is the same failure, one with rows brings the game back
    go, asked, failed, text = scene.daily("pick3", export="empty")
    assert (asked, failed) == (["pick3"], ["pick3"]) and scene.state("pick3") == {"pick3-gamedata-NL-2026.csv": b""} and "put back" not in text, text
    go, asked, failed, text = scene.daily("pick3")
    assert (asked, failed) == (["pick3"], []) and scene.state("pick3") == {"pick3-gamedata-NL-2026.csv": scene.content("pick3", scene.EXPORT_ROWS)}


def _check_daily_set_aside_file_left_by_a_stopped_run(scene):
    # a run stopped during the download (SIGTERM, SIGKILL: its finally did not run) left only '<file>.empty' (20 Dec
    # 2026): the next run puts it back, so the game is asked and fails as before - not a silent run with status 0
    name = "pick3-gamedata-NL-2026.csv"
    os.makedirs(scene.folder("pick3"))
    def leave(raw=b"", file=name):
        with open(os.path.join(scene.folder("pick3"), file + ".empty"), "wb") as handle:
            handle.write(raw)
    leave()
    go, asked, failed, text = scene.daily("pick3", export="fails")
    assert (go, asked, failed) == (True, ["pick3"], ["pick3"]) and no_data_status(asked, failed) == NO_DATA_EXIT, (asked, failed, text)
    assert text.splitlines()[:2] == [f"pick3: {name}.empty was left by a run stopped during the download - put back as {name}",
                                     f"pick3: {name} holds no header line (0 bytes or white space only) - it is set aside and the export of 2026 is downloaded in its place"], text
    assert "Data fetch failed for pick3" in text and scene.state("pick3") == {name: b""}, scene.state("pick3")
    # with an export that arrives: the game is back, no '.empty' is left
    os.remove(os.path.join(scene.folder("pick3"), name))
    leave()
    go, asked, failed, text = scene.daily("pick3")
    assert (asked, failed) == (["pick3"], []) and scene.state("pick3") == {name: scene.content("pick3", scene.EXPORT_ROWS)}, text
    # beside a year file: removed when it holds no header line, left with a line when it holds rows
    leave(b" \n")
    go, asked, failed, text = scene.daily("pick3")
    assert (asked, failed) == (["pick3"], []) and scene.state("pick3") == {name: scene.content("pick3", scene.EXPORT_ROWS)}, text
    assert text.splitlines()[0] == f"pick3: {name}.empty was left by a run stopped during the download - removed, {name} is there", text
    kept = scene.content("pick3", ["2026-12-01;1;1;1"])
    leave(kept)
    go, asked, failed, text = scene.daily("pick3")
    assert text.splitlines()[0] == f"pick3: {name}.empty holds rows beside {name} - both are left alone", text
    assert scene.state("pick3") == {name: scene.content("pick3", scene.EXPORT_ROWS), name + ".empty": kept}
    # ... and a year file without a header line is not set aside over it
    scene.put("pick3", 2026, raw=b"")
    go, asked, failed, text = scene.daily("pick3", export="fails")
    assert (asked, failed) == (["pick3"], ["pick3"]) and scene.state("pick3") == {name: b"", name + ".empty": kept}, text
    # one of another year (a run stopped on 31 Dec) is put back too
    os.remove(os.path.join(scene.folder("pick3"), name + ".empty"))
    leave(file="pick3-gamedata-NL-2025.csv")
    go, asked, failed, text = scene.daily("pick3", export="fails")
    assert sorted(os.listdir(scene.folder("pick3"))) == ["pick3-gamedata-NL-2025.csv", name] and "put back as pick3-gamedata-NL-2025.csv" in text, text
    # a '<file>.1' (wget's name beside an existing file) is no year file: never read as one
    with open(os.path.join(scene.folder("pick3"), name + ".1"), "wb") as handle:
        handle.write(scene.content("pick3", ["2026-12-05;5;5;5"]))
    assert sorted(year_files(scene.folder("pick3"), "pick3").values()) == [os.path.join(scene.folder("pick3"), n) for n in ("pick3-gamedata-NL-2025.csv", name)]
    # nor is a '<file>.empty.1' a set-aside file: left alone, without a line (20 Dec 2026)
    import contextlib, io
    with open(os.path.join(scene.folder("pick3"), name + ".empty.1"), "wb") as handle:
        handle.write(b"")
    before, said = scene.state("pick3"), io.StringIO()
    with contextlib.redirect_stdout(said):
        _put_back_set_aside(scene.folder("pick3"), "pick3")
    assert scene.state("pick3") == before and name + ".empty.1" in before and said.getvalue() == "", (sorted(scene.state("pick3")), said.getvalue())


def _check_a_file_without_a_header_line_is_a_missing_file(scene):
    folder = scene.folder("pick3")
    assert year_files_with_header(folder, "pick3") == {}, "a missing folder"
    scene.put("pick3", 2023, raw=b"")
    scene.put("pick3", 2024, raw=b" \r\n\t\n")
    assert sorted(year_files(folder, "pick3")) == [2023, 2024] and year_files_with_header(folder, "pick3") == {}
    assert read_year_files(folder, "pick3") == ({}, {})
    # update_game refuses to invent a header, and asks nothing
    before = scene.state("pick3")
    try:
        scene.fetcher([scene.draw("2026-12-18", "888")]).update_game("pick3", folder)
        raise AssertionError("a folder without a header line must not be fetched")
    except ValueError as refused:
        assert "no year file" in str(refused) and scene.urls == [] and scene.state("pick3") == before
    # a header alone is a header; a file that cannot be read is not known to be empty
    scene.put("pick3", 2025)
    scene.put("pick3", 2026, ["2026-12-18;8;8;8"])
    assert sorted(year_files_with_header(folder, "pick3")) == [2025, 2026]
    def denied(path, *arguments):
        raise PermissionError(13, "Permission denied", path)
    globals()["open"] = denied
    try:
        assert sorted(year_files_with_header(folder, "pick3")) == [2023, 2024, 2025, 2026]
    finally:
        del globals()["open"]
    # beside a file with rows, a file of white space only is a missing file as one of 0 bytes is: the first draw of
    # its year makes it, with the header of the newest file (until 20 Dec 2026 that draw was refused: 1 field)
    scene.put("pick3", 2027, raw=b"\r\n")
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        summary = scene.fetcher([scene.draw("2027-01-01", "555")]).update_game("pick3", folder, now=datetime(2027, 1, 2, 5, 0, tzinfo=timezone.utc))
    assert summary["added"] == [("2027-01-01", "pick3-gamedata-NL-2027.csv")] and summary["created"] == ["pick3-gamedata-NL-2027.csv"], summary
    assert scene.state("pick3")["pick3-gamedata-NL-2027.csv"] == scene.content("pick3", ["2027-01-01;5;5;5"])


# --- the tuners ------------------------------------------------------------------------------------------------------

def _check_tuner_fetch_adds_the_new_draw(scene):
    scene.put("pick3", 2026, ["2026-12-18;8;8;8"])
    result, text = scene.tuner("pick3", answer=[scene.draw("2026-12-19", "999")])
    assert result == "fetched" and text == ("Starting data fetcher\n" + scene.ASKING.format("2026-12-18") + "2026-12-19;9;9;9\n"
                                            "pick3: 2026-12-19;9;9;9 added to pick3-gamedata-NL-2026.csv\n"), text
    assert scene.state("pick3") == {"pick3-gamedata-NL-2026.csv": scene.content("pick3", ["2026-12-19;9;9;9", "2026-12-18;8;8;8"])}
    assert scene.backfilled == [], "a tuner fills in no prize table"


def _check_tuner_without_a_year_file_fetches_nothing(scene):
    assert scene.tuner("pick3", answer=[scene.draw("2026-12-19", "999")]) == (None, "")
    os.makedirs(scene.folder("lotto"))
    with open(os.path.join(scene.folder("lotto"), "lotto-prizes.json"), "w") as handle:
        handle.write("{}")
    assert scene.tuner("lotto") == (None, "") and scene.urls == []
    assert scene.state("pick3") is None and scene.state("lotto") == {"lotto-prizes.json": b"{}"}, "a tuner downloads nothing"


def _check_tuner_failed_fetch_goes_on(scene):
    scene.put("pick3", 2026, ["2026-12-18;8;8;8"])
    before = scene.state("pick3")
    for contained in (True, False):
        result, text = scene.tuner("pick3", answer=ConnectionError("no route"), contained=contained)
        assert result == "failed" and scene.state("pick3") == before, result
        assert text == ("Starting data fetcher\n" + scene.ASKING.format("2026-12-18")
                        + "Data fetch failed for pick3 - continuing with the existing CSV: no route\n"), text


def _check_tuner_market_game(scene):
    scene.put("crypto", 2026, ["2026-12-19;1;2;3"])
    before = scene.state("crypto")
    # the tuner that names the market games (HyperoptStatistics): one line, no fetch
    result, text = scene.tuner("crypto", is_market_game=lambda name: "crypto" in name)
    assert (result, text) == ("market", "crypto: market history, no lottery fetch\n")
    result, text = scene.tuner("pick3", is_market_game=lambda name: "crypto" in name)
    assert (result, text) == (None, ""), "a lottery game goes on to its year files"
    # the two that do not: the fetcher refuses the name before anything is asked, as it did in their blocks
    result, text = scene.tuner("crypto")
    assert result == "failed" and text == ("Starting data fetcher\nData fetch failed for crypto - continuing with the existing CSV: 'crypto' is "
                                           f"not a lottery game of the draw API ({', '.join(GAME_NAMES)})\n"), text
    assert scene.urls == [] and scene.state("crypto") == before


def _check_tuner_empty_file_is_a_failed_fetch(scene):
    # a tuner has no download: a folder with only a year file without a header line fails with its line, as before
    for year, raw in ((2026, b""), (2025, b" \n")):
        one = _CallerScene(os.path.join(scene.root, str(year)))
        one.put("pick3", year, raw=raw)
        result, text = one.tuner("pick3", answer=[scene.draw("2026-12-19", "999")])
        assert result == "failed" and text == ("Starting data fetcher\nData fetch failed for pick3 - continuing with the existing CSV: pick3: no year file "
                                               f"(pick3-gamedata-NL-<year>.csv) with a header line in {one.folder('pick3')}\n"), text
        assert one.urls == [] and one.state("pick3") == {one.file("pick3", year): raw}, "nothing asked, removed or downloaded"


def _check_tuner_contains_what_is_not_a_failed_fetch(scene):
    def broken(name):
        raise RuntimeError("boom")
    result, text = scene.tuner("pick3", is_market_game=broken)
    assert (result, text) == (None, "Failed to fetch data:  boom\n"), (result, text)
    # HyperoptDeepLearning's block had no such line: it raises into the tuner's per-dataset except
    result, text = scene.tuner("pick3", is_market_game=broken, contained=False)
    assert isinstance(result, RuntimeError) and text == "", (result, text)


# --- the four entry points call these functions and hold no block of their own ---------------------------------------

ENTRY_POINTS = {
    # file: (the function it calls once, the statement that calls it - as ast.unparse writes it)
    "Predictor.py": ("daily_fetch", "if not daily_fetch(dataFetcher, dataset_name, path, current_year, fetchAsked, fetchFailed, run=command.run, "
                                    "is_market_game=Helpers.is_market_game, market_refresh=market_refresh):\n    continue"),
    "HyperoptBoost.py": ("tuner_fetch", "tuner_fetch(dataFetcher, dataset_name, dataPath)"),
    "HyperoptStatistics.py": ("tuner_fetch", "tuner_fetch(dataFetcher, dataset_name, dataPath, is_market_game=helpers.is_market_game)"),
    "HyperoptDeepLearning.py": ("tuner_fetch", "tuner_fetch(dataFetcher, dataset_name, dataPath, contained=False)"),
}


def _entry_point_problems(source, function, statement):
    """
    What is wrong with an entry point's source: [] when it calls `function` once, in the statement expected - the
    arguments, their order, and for the daily run what is done with the answer - and fetches nothing by itself.
    """
    import ast
    problems, calls, statements = [], 0, 0
    for node in ast.walk(ast.parse(source)):
        used = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else node.name if isinstance(node, ast.alias) else None
        if used in ("update_game", "year_files", "year_files_with_header", "read_year_files", "fetch_json", "rows_of"):
            problems.append(f"line {getattr(node, 'lineno', '?')} uses {used} itself")
        if used in ("daily_fetch", "tuner_fetch") and used != function:
            problems.append(f"line {getattr(node, 'lineno', '?')} uses {used}, not {function}")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and "legal-reports" in node.value:
            problems.append(f"line {node.lineno} holds the address of the export itself")
        if isinstance(node, ast.Call) and isinstance(node.func, (ast.Name, ast.Attribute)):
            calls += (node.func.id if isinstance(node.func, ast.Name) else node.func.attr) == function
        if isinstance(node, ast.stmt) and not isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.For, ast.While, ast.Try, ast.With)):
            statements += ast.unparse(node) == statement
    if calls != 1:
        problems.append(f"calls {function} {calls} times, not once")
    if statements != 1:
        problems.append(f"does not call it as expected ({statement!r})")
    return problems


def _check_entry_points_call_these_functions(scene):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for name, expected in ENTRY_POINTS.items():
        with open(os.path.join(root, name), encoding="utf-8") as handle:
            problems = _entry_point_problems(handle.read(), *expected)
        assert not problems, f"{name}: {'; '.join(problems)}"
    # the reading itself: a call as expected passes; a block of its own, a second call, another call fail
    good = "from src.DataFetcher import DataFetcher, tuner_fetch\nfor dataset_name in games:\n    tuner_fetch(dataFetcher, dataset_name, dataPath,\n                contained=False)\n"
    assert _entry_point_problems(good, *ENTRY_POINTS["HyperoptDeepLearning.py"]) == []
    for bad in (good + "dataFetcher.update_game(dataset_name, dataPath)\n",
                good + "if year_files(dataPath, dataset_name):\n    pass\n",
                good + "from src.DataFetcher import update_game as fetch\n",
                good + "tuner_fetch(dataFetcher, dataset_name, dataPath, contained=False)\n",
                good + "tuner_fetch(dataFetcher, 'keno', dataPath)\n",
                good + "command.run('wget -P x https://prdlnboppreportsst.blob.core.windows.net/legal-reports/y')\n",
                good + "daily_fetch()\n",
                good.replace("contained=False", "contained=True"), good.replace(",\n                contained=False", ""),
                good.replace("dataset_name, dataPath", "dataPath, dataset_name"), "from src.DataFetcher import DataFetcher, tuner_fetch\n"):
        assert _entry_point_problems(bad, *ENTRY_POINTS["HyperoptDeepLearning.py"]), bad
    # the daily run: the two lists in their order, and the answer skips the game
    daily = "for dataset_name in games:\n    " + ENTRY_POINTS["Predictor.py"][1].replace("\n", "\n    ") + "\n    predict(dataset_name)\n"
    assert _entry_point_problems(daily, *ENTRY_POINTS["Predictor.py"]) == [], _entry_point_problems(daily, *ENTRY_POINTS["Predictor.py"])
    for bad in (daily.replace("fetchAsked, fetchFailed", "fetchFailed, fetchAsked"), daily.replace("if not daily_fetch", "if daily_fetch"),
                daily.replace("continue", "pass"), daily.replace("run=command.run, ", "")):
        assert bad != daily and _entry_point_problems(bad, *ENTRY_POINTS["Predictor.py"]), bad


# --- the hand tool's notes for a row older than the newest stored draw (20 Dec 2026) ---------------------------------

def _check_hand_tool_notes_for_an_older_row(scene):
    scene.put("pick3", 2026, ["2026-12-18;8;8;8", "2026-12-16;6;6;6"])
    before = scene.state("pick3")
    older = ("pick3", "--since", "2026-12-17", "--until", "2026-12-17")
    # a dry run: what would follow, once written
    status, text = scene.tool(*older, answer=[scene.draw("2026-12-17", "777")])
    assert status == 0 and scene.state("pick3") == before and text.splitlines()[-3:] == [
        "Note: 2026-12-17 older than the newest stored draw - once written, deep-learning backtests pinned on or after such a date would no longer "
        "match their fingerprint and could not be run again (src/BacktestPin.py)",
        "Note: once written, tickets already made for the next draw would not be made again - the game's models would read the row from its next draw on",
        "Note: once written, cached meta-learner score tables would be recollected, with their dates, by the next weekly chain; until then the "
        "Sunday feature control dates the rows of a table without dates (written before 20 Dec 2026) by position",
    ], text
    # written: what follows
    status, text = scene.tool(*older, "--write", answer=[scene.draw("2026-12-17", "777")])
    assert status == 0 and scene.state("pick3") != before and text.splitlines()[-3:] == [
        "Note: 2026-12-17 older than the newest stored draw - deep-learning backtests pinned on or after such a date no longer match their "
        "fingerprint and cannot be run again (src/BacktestPin.py)",
        "Note: tickets already made for the next draw are not made again - the game's models read the row from its next draw on",
        "Note: cached meta-learner score tables are recollected, with their dates, by the next weekly chain; until then the Sunday feature "
        "control dates the rows of a table without dates (written before 20 Dec 2026) by position",
    ], text
    assert "once written" not in text and "reads them by date" not in text
    # a row newer than every stored one, dry and written: no note
    for write in ((), ("--write",)):
        status, text = scene.tool("pick3", *write, answer=[scene.draw("2026-12-19", "999")])
        assert status == 0 and "2026-12-19;9;9;9 " + ("added" if write else "would be added") in text and "Note" not in text, text
    assert scene.state("pick3") == {"pick3-gamedata-NL-2026.csv": scene.content("pick3", ["2026-12-19;9;9;9", "2026-12-18;8;8;8", "2026-12-17;7;7;7", "2026-12-16;6;6;6"])}
    # --since the newest stored draw, the answer holding only a newer draw beside it, dry and written: no note either
    for write in ((), ("--write",)):
        status, text = scene.tool("pick3", "--since", "2026-12-19", "--until", "2026-12-20", *write,
                                  answer=[scene.draw("2026-12-20", "000"), scene.draw("2026-12-19", "999")])
        assert status == 0 and "2026-12-20;0;0;0 " + ("added" if write else "would be added") in text and "Note" not in text, text
    assert scene.state("pick3") == {"pick3-gamedata-NL-2026.csv": scene.content("pick3", ["2026-12-20;0;0;0", "2026-12-19;9;9;9", "2026-12-18;8;8;8", "2026-12-17;7;7;7", "2026-12-16;6;6;6"])}


_CALLER_CHECKS = (
    _check_daily_market_game_is_refreshed_not_fetched,
    _check_daily_market_refresh_failure_goes_on,
    _check_daily_market_game_without_history_is_skipped,
    _check_daily_first_run_downloads_the_export,
    _check_daily_first_run_without_export_asks_nothing,
    _check_daily_fetch_adds_the_new_draw,
    _check_daily_prize_tables_are_filled_in,
    _check_daily_failed_fetch_is_counted_and_goes_on,
    _check_daily_empty_file_is_replaced_by_the_export,
    _check_daily_empty_file_without_export_fails_as_before,
    _check_daily_empty_file_of_another_year_is_left,
    _check_daily_empty_new_year_file_beside_rows_is_as_before,
    _check_daily_export_without_a_body_recovers_on_the_next_run,
    _check_daily_set_aside_file_left_by_a_stopped_run,
    _check_a_file_without_a_header_line_is_a_missing_file,
    _check_tuner_fetch_adds_the_new_draw,
    _check_tuner_without_a_year_file_fetches_nothing,
    _check_tuner_failed_fetch_goes_on,
    _check_tuner_market_game,
    _check_tuner_empty_file_is_a_failed_fetch,
    _check_tuner_contains_what_is_not_a_failed_fetch,
    _check_entry_points_call_these_functions,
    _check_hand_tool_notes_for_an_older_row,
)


def _self_check_callers(only=None):
    """
    daily_fetch, tuner_fetch and the hand tool's notes (20 Dec 2026): one small check per rule, each on a synthetic
    root of its own (_CallerScene), the clock standing at _CallerScene.NOW and the prize backfill stubbed. A check
    that fails is named in the error. `only`: the name of one check, to run it alone.
    """
    real, tables = globals()["datetime"], prize_tables()
    backfill = tables.backfill

    class Clock(real):
        @classmethod
        def now(cls, tz=None):
            moment = real(*_CallerScene.NOW, tzinfo=timezone.utc)
            return moment.astimezone(tz) if tz else moment.replace(tzinfo=None)

    listed = {check.__name__ for check in _CALLER_CHECKS}
    written = {name for name, value in globals().items() if name.startswith("_check_") and callable(value)}
    assert listed == written and len(listed) == len(_CALLER_CHECKS), f"not run, or run twice: {sorted(listed ^ written)}"
    ran = 0
    globals()["datetime"] = Clock
    try:
        for check in _CALLER_CHECKS:
            if only and check.__name__ != only:
                continue
            with tempfile.TemporaryDirectory() as root:
                scene = _CallerScene(root)
                tables.backfill = scene.backfill
                try:
                    check(scene)
                except AssertionError as failure:
                    raise AssertionError(f"{check.__name__}: {failure}") from failure
            ran += 1
    finally:
        globals()["datetime"] = real
        tables.backfill = backfill
    assert ran == (1 if only else len(_CALLER_CHECKS)), f"{ran} check(s) ran"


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
        # What the eight rows added on 20 Dec 2026 showed, said with the same note and only for such a row.
        if not args.write:
            print("Note: once written, tickets already made for the next draw would not be made again - the game's models "
                  "would read the row from its next draw on")
            print("Note: once written, cached meta-learner score tables would be recollected, with their dates, by the next "
                  "weekly chain; until then the Sunday feature control dates the rows of a table without dates "
                  "(written before 20 Dec 2026) by position")
        else:
            print("Note: tickets already made for the next draw are not made again - the game's models read the row "
                  "from its next draw on")
            print("Note: cached meta-learner score tables are recollected, with their dates, by the next weekly chain; "
                  "until then the Sunday feature control dates the rows of a table without dates (written before "
                  "20 Dec 2026) by position")
    return 0


if __name__ == "__main__":
    sys.exit(main())
