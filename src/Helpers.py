import os, json, math, subprocess, optuna, argparse
import numpy as np
import scipy.special
import asciichartpy

from dateutil.parser import parse
from dateutil.relativedelta import relativedelta
from datetime import date, datetime
from sklearn.preprocessing import OneHotEncoder
try:
    from src.MultiPick import config_for as multi_pick_config, hits as multi_pick_hits, chance_table as multi_pick_chance_table
except ImportError:  # imported from within src/
    from MultiPick import config_for as multi_pick_config, hits as multi_pick_hits, chance_table as multi_pick_chance_table
try:
    from src import PrizeTables
except ImportError:  # imported from within src/
    import PrizeTables
# One reader for a year file's rows (src/YearFiles.py, 18 Dec 2026): a file with a single row is one row, a file
# with only its header gives none - each reader below handled numpy's answer for such a file by itself until then,
# and lost the newest draw of a new year.
try:
    from src.YearFiles import read_rows as read_year_rows
except ImportError:  # imported from within src/
    from YearFiles import read_rows as read_year_rows


# ---------------------------------------------------------------------------
# Joker+ zodiac codec
# ---------------------------------------------------------------------------
# Joker+ draws six single digits (0-9, WITH replacement, drawn order matters)
# plus one of 12 zodiac signs. Everything downstream of a CSV parse works on
# ints (numpy arrays, one-hot label ranges, set intersections, JSON rows), so
# the Sterrenbeeld column is encoded to a 0..11 code the moment a CSV row is
# read and only decoded back to a name when writing files or rendering the
# UI. Codes follow the regulation's own listing order (Reglement Joker+,
# Sept 2023) so the code is meaningful outside this codebase too.
ZODIAC_CANONICAL = ["Ram", "Stier", "Tweelingen", "Kreeft", "Leeuw", "Maagd",
                    "Weegschaal", "Schorpioen", "Boogschutter", "Steenbok", "Waterman", "Vissen"]
# The live draw API (game-names=Joker%2B) appends the ENGLISH sign name to the
# six digits ('430109Scorpio'); same regulation order as the Dutch list.
ZODIAC_ENGLISH = ["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo",
                  "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces"]
# The National Lottery's CSV exports spell code 2 'Tweeling' where the
# regulation says 'Tweelingen' - files and UI keep the CSV spelling so the
# fetcher's appended rows stay byte-comparable with the historical exports.
ZODIAC_CSV = ["Tweeling" if name == "Tweelingen" else name for name in ZODIAC_CANONICAL]

# name (any spelling variant, lowercased) -> code
_ZODIAC_LOOKUP = {}
for _code, _names in enumerate(zip(ZODIAC_CANONICAL, ZODIAC_CSV, ZODIAC_ENGLISH)):
    for _name in _names:
        _ZODIAC_LOOKUP[_name.lower()] = _code


def encode_zodiac(value):
    """
    Zodiac sign -> code 0..11. Accepts the regulation's Dutch names, the CSV
    variant 'Tweeling', the API's English names (any casing/whitespace), an
    int code (returned as is) or a numeric string holding a code - the last
    two so a row that already went through the codec (JSON round trip,
    numpy str_ from genfromtxt) can be passed through again harmlessly.
    Raises ValueError for anything unrecognized: a silently invented code
    would poison the one-hot ranges downstream, better to fail at the parse
    site where the offending row is skipped with a message.
    """
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Unknown zodiac sign: {value!r}")
    if isinstance(value, (int, np.integer)):
        code = int(value)
    elif isinstance(value, (float, np.floating)) and float(value).is_integer():
        code = int(value)
    else:
        text = str(value).strip()
        if text.lstrip("-").isdigit():
            code = int(text)
        else:
            code = _ZODIAC_LOOKUP.get(text.lower())
            if code is None:
                raise ValueError(f"Unknown zodiac sign: {value!r}")
            return code
    if not 0 <= code < len(ZODIAC_CANONICAL):
        raise ValueError(f"Zodiac code out of range 0..{len(ZODIAC_CANONICAL) - 1}: {value!r}")
    return code


def decode_zodiac(code):
    """
    Code 0..11 -> the CSV spelling of the sign (Dutch, 'Tweeling' for code
    2), for writing CSV rows and UI display. A name is accepted too (it is
    normalized to the CSV spelling), so callers rendering legacy rows that
    still carry a name need no special case.
    """
    return ZODIAC_CSV[encode_zodiac(code)]


# ---------------------------------------------------------------------------
# Positional games
# ---------------------------------------------------------------------------
# Games whose draw is an ORDERED sequence of digits (duplicates allowed,
# drawn order kept, never sorted) rather than a set of distinct numbers:
# Pick3 (3 digits) and Joker+ (6 digits + zodiac). Every "is this a
# positional game" branch in the code base should ask is_positional_game()
# instead of testing the literal 'pick3', with positions = the game's draw
# size. Checks that are genuinely pick3-only (its payout table) stay pick3.
POSITIONAL_GAMES = {"pick3", "jokerplus", "crypto", "shares"}
# The market games (README roadmap item 4): instrument = position, the next
# day's return bin = digit 0..9, cut by src/MarketGame.py. Positional like
# pick3, scored on exact slot hits (a bin in the right instrument's slot).
# The week games (one draw per ISO week, src/MarketGame.py) are market games too:
# the tuners and the controls list them from this set (8 Oct 2026).
MARKET_GAMES = {"crypto", "shares", "cryptoweek", "sharesweek", "cryptomonth", "sharesmonth"}
MARKET_BINS = 10


def is_market_game(name):
    """True for a game name / data path / folder of a market game (crypto, shares)."""
    text = str(name or "").lower()
    return any(game in text for game in MARKET_GAMES)


def market_ticket_profit(prediction, real_result, k=MARKET_BINS, fee=0.1):
    """
    The fixed rule of README item 4 in BIN space, in units: per instrument,
    long when the predicted bin lies in the upper half (>= k/2), flat
    otherwise; a long pays +1 when the actual bin is in the upper half, -1
    when not, minus `fee` per position taken. This is the "profit" the
    positional machinery needs where it asks for one (the positional
    meta-learner's holdout, the quantum tuner's objective); the euro paper
    P&L with real returns and a real fee is settled from the bars by the
    markets track itself, never here - the machinery only ever sees bins.
    """
    if not prediction or not real_result or len(prediction) != len(real_result):
        return None
    half = k / 2
    total = 0.0
    for predicted, actual in zip(prediction, real_result):
        if int(predicted) >= half:
            total += (1.0 if int(actual) >= half else -1.0) - fee
    return total


def is_positional_game(name):
    """True for a game name / data path / folder of a positional game."""
    text = str(name or "").lower()
    return any(game in text for game in POSITIONAL_GAMES)


def is_jokerplus(name):
    """True when a game name / data path / folder denotes Joker+."""
    return "jokerplus" in str(name or "").lower()


try:
    from Since import on_or_after as since_on_or_after
except ImportError:  # imported as src.Helpers from the repository root
    from src.Since import on_or_after as since_on_or_after



def _variant_row(name):
    """A model's variant row ("<row> · Sampled" / "<row> · Memorise", src/RowVariants.py, 8 Nov 2026)."""
    try:
        from src.RowVariants import is_variant
    except ImportError:
        from RowVariants import is_variant
    return is_variant(name)


def _council_row(name):
    """A Council row (src/CouncilTicket.py, 17 Nov 2026): scored and ranked, never an input of another row."""
    try:
        from src.CouncilTicket import is_council
    except ImportError:
        from CouncilTicket import is_council
    return is_council(name)


def variants_last(ranked):
    """
    A ranking with the variant rows after every other row, each order kept, and those rows marked "variant": they
    are scored and shown to the admins, but never the best model, the users' top five, a member of the per-row
    chance test's family or of the combination search (8 Nov 2026: they join only through the gate).
    """
    variants = [m for m in ranked if _variant_row(m.get("name"))]
    for m in variants:
        m["variant"] = True
    return [m for m in ranked if not _variant_row(m.get("name"))] + variants

class Helpers():

    # Module-level codec/predicates exposed on the class as well, so both
    # `Helpers.encode_zodiac(...)` and `helpers.encode_zodiac(...)` work
    # (callers hold either the class or an instance).
    ZODIAC_CANONICAL = ZODIAC_CANONICAL
    ZODIAC_ENGLISH = ZODIAC_ENGLISH
    ZODIAC_CSV = ZODIAC_CSV
    POSITIONAL_GAMES = POSITIONAL_GAMES
    encode_zodiac = staticmethod(encode_zodiac)
    decode_zodiac = staticmethod(decode_zodiac)
    is_positional_game = staticmethod(is_positional_game)
    is_jokerplus = staticmethod(is_jokerplus)
    MARKET_GAMES = MARKET_GAMES
    is_market_game = staticmethod(is_market_game)
    market_ticket_profit = staticmethod(market_ticket_profit)

    # The first draw under today's rules, per game whose rules once differed;
    # the draws before it reach no model (load_data) and no control
    # (src/ControlHistories.current_era). Keno drew 20 of 1-80 until 8 March
    # 2008 and 20 of 1-70 since. Lotto drew 6 of 42 until 1 October 2011 and
    # 6 of 45 since (added 13 Oct 2026: 1747 of its 3315 draws, half the
    # history the whole-history lotto rows read, came from a game in which
    # 43, 44 and 45 could not be drawn).
    GAME_ERA_START = {"keno": "2008-03-09", "lotto": "2011-10-01"}

    # The first draw under today's rules for a game's special column(s), where
    # those changed while the main numbers' did not (21 Dec 2026). The draws
    # before it keep their main numbers everywhere; their special values reach
    # no special-only fit (load_data with specialColumnCount > 0), no synthetic
    # control (src/ControlHistories) and no random reference of the backtest
    # record (BacktestRecord.game_context). Euromillions drew its two stars
    # from 1-9 until 10 May 2011, from 1-11 until 23 Sep 2016 and from 1-12
    # since 27 Sep 2016 (the first 12 in the data); VikingLotto drew its viking
    # from 1-8 until 2 Jun 2021 and from 1-5 since 9 Jun 2021 (no viking above
    # 5 since then). The whole-history star counts put 12 at 46% of a fair
    # share and served the OrderStatistics star 9 where today's draws say 12.
    SPECIAL_ERA_START = {"euromillions": "2016-09-27", "vikinglotto": "2021-06-09"}

    PAYOUT_TABLE_KENO = {
        10: { 0: 3, 5: 1, 6: 4, 7: 10, 8: 200, 9: 2000, 10: 250000 },
        9: { 0: 3, 5: 2, 6: 5, 7: 50, 8: 500, 9: 50000 },
        8: { 0: 3, 5: 4, 6: 10, 7: 100, 8: 10000 },
        7: { 0: 3, 5: 3, 6: 30, 7: 3000 },
        6: { 3: 1, 4: 4, 5: 20, 6: 200 },
        5: { 3: 2, 4: 5, 5: 150 },
        4: { 2: 1, 3: 2, 4: 30 },
        3: { 2: 1, 3: 16 },
        2: { 2: 6.50 },
        "lost": -1  # Because it cost 1 euro
    }

    # Official Belgian Pick-3 payouts per 1 EUR bet (Reglement Pick-3, juli
    # 2024, Art. 6/7/14). The tracked ticket plays every bet type at once
    # (straight + box + front pair + back pair, 1 EUR each) and the bets are
    # evaluated independently, so prizes cumulate - e.g. an exact match also
    # collects the box and both pair prizes on top of the straight prize.
    PAYOUT_TABLE_PICK3 = {
        "straight": 500,             # all 3 digits in exact order
        "straight_consolation": 1,   # straight bet's consolation: units digit (position 3) matches
        "box_with_doubles": 160,     # any order, prediction contains a doubled digit (3 ways to win)
        "box_no_doubles": 80,        # any order, 3 distinct digits (6 ways to win)
        "front_pair": 50,            # positions 1-2 in exact order
        "back_pair": 50,             # positions 2-3 in exact order
        "bet_cost": 1,               # stake per bet type
    }

    # Official Joker+ payouts per 1.50 EUR ticket (Reglement Joker+, Sept
    # 2023). Winning is positional by CONSECUTIVE runs counted from the LEFT
    # end and from the RIGHT end of the six digits: L leading positions
    # match and R trailing positions match (see jokerplus_runs). Both runs
    # pay, and cumulate ("runs"[L] + "runs"[R]); all six digits matching is
    # its own tier ("full", or "full_with_sign" - the fixed minimum jackpot -
    # when the zodiac sign matches too, which then replaces the sign prize
    # rather than adding to it). A matching sign alone refunds the stake
    # ("sign"). The digits are system-generated; only the sign is chosen by
    # the player.
    PAYOUT_TABLE_JOKERPLUS = {
        "runs": {0: 0, 1: 2, 2: 5, 3: 20, 4: 200, 5: 2000},  # per run length, left and right each
        "full": 20000,             # all 6 digits in exact order
        "full_with_sign": 200000,  # all 6 digits + zodiac sign (minimum jackpot)
        "sign": 1.50,              # zodiac sign matches (without a full match)
        "bet_cost": 1.50,          # stake per ticket
    }

    # The main numbers of every lottery game under today's rules, (lowest,
    # highest): the ONE table of the main range (2026-12-22). get_unique_labels
    # reads it - the classes of every deep-learning head, the label range of
    # the statistical rows (the support of the Dirichlet priors, the keys of
    # the positional score tables) - main_number_labels reads it (the boosting
    # rows), and the self-check (_label_range_check) holds every other copy of
    # a range in the repository to it and to the draws of the current era in
    # data/trainingData. Until 2026-12-22 it held EuroDreams alone, an
    # override for the boosting rows, and get_unique_labels had no branch for
    # the game: it answered 1-50 for a game that draws 6 of 1-40, so every
    # deep-learning head carried ten classes no draw can show (the sampled
    # rows played 41-50 on 5 of 117 days) and the Bayesian rows put prior
    # pseudo-counts on ten impossible numbers. Decision 2026-12-22: corrected
    # at the source; the weight fingerprints carry the class count, so the
    # EuroDreams deep-learning weights train fresh once.
    # A market game has no entry: its labels are the return bins 0..MARKET_BINS-1.
    MAIN_NUMBER_RANGES = {
        "lotto": (1, 45),
        "euromillions": (1, 50),
        "eurodreams": (1, 40),
        "vikinglotto": (1, 48),
        "keno": (1, 70),
        "pick3": (0, 9),
        "jokerplus": (0, 9),
    }

    # The trailing special/bonus column(s)' own number range - distinct from
    # the main numbers' range (Euromillions stars 1-12, EuroDreams dream
    # number 1-5, VikingLotto viking number 1-8; observed directly from the
    # training CSVs). Lotto's bonus column isn't included here because it's
    # dropped entirely via skipLastColumns rather than modeled. Joker+'s
    # special is the zodiac sign, stored as its 0..11 code (see
    # encode_zodiac) - note this range is NOT a subset of the game's 0-9
    # digit range, unlike the other games' specials.
    # This is the label set of a whole-history special load: VikingLotto keeps
    # 1-8 here (21 Dec 2026) because a special-only fit whose newest draw
    # predates 9 Jun 2021 (load_data) still reads vikings 6-8. Today's range
    # is SPECIAL_ERA_LABELS / special_rule_labels; the deep-learning rows'
    # special heads take their classes from there (src/SpecialEraTargets.py,
    # 21 Dec 2026: five viking classes, windows before the era carry no
    # special target).
    SPECIAL_UNIQUE_LABELS = {
        "euromillions": np.arange(1, 13),
        "eurodreams": np.arange(1, 6),
        "vikinglotto": np.arange(1, 9),
        "jokerplus": np.arange(0, 12),
    }

    # Today's special range where it differs from SPECIAL_UNIQUE_LABELS (21 Dec
    # 2026): what a special-only fit inside the game's SPECIAL_ERA_START is
    # scored over, what a synthetic control draws, what a random ticket of
    # the backtest record picks from and the deep-learning rows' special-head
    # classes (special_rule_labels).
    SPECIAL_ERA_LABELS = {"vikinglotto": np.arange(1, 6)}

    # Mirror of Predictor.py's / HyperoptDeepLearning.py's SPECIAL_COLUMN_COUNTS:
    # how many trailing values of a row belong to the special pool. Needed here
    # because scoring functions below (performance report, lag analysis,
    # randomness watch, hyperopt profit) must never pool special hits with main
    # hits - the specials are drawn from their own, much smaller range, so a
    # pooled set intersection systematically inflates hit counts.
    SPECIAL_COLUMN_COUNTS = {"euromillions": 2, "eurodreams": 1, "vikinglotto": 1, "jokerplus": 1}

    def main_special_split(self, game, real_result):
        """
        (realMainCount, specialColumnCount) for a game name/folder: how many
        leading values of real_result count as the main-pool hit targets, and
        how many trailing special columns the game models. Lotto follows the
        real game's tier rules: a play is 6 numbers compared against the 6
        drawn mains, and the 7th (bonus) value only ever supplements a
        partial match ("5 (1)" is a high tier, "6 (0)" the jackpot) - so
        lotto's realMainCount is 6 and the bonus is handled as a separate
        supplement pool by the consumers, never as a 7th main
        ("vikinglotto" contains "lotto" but its viking is a dedicated
        special column, hence the exclusion).
        """
        specialColumnCount = next(
            (count for g, count in self.SPECIAL_COLUMN_COUNTS.items() if g in game), 0)
        if "lotto" in game and "vikinglotto" not in game:
            return len(real_result) - 1, 0
        return len(real_result) - specialColumnCount, specialColumnCount

    def normalize_position_scores(self, slots):
        """
        Per-slot normalization of a score_positions() result (list of
        {digit: score} dicts) so every slot sums to 1. The positional
        meta-learners consume these as features, and the base models emit
        them on wildly different scales - MarkovMonteCarlo returns raw vote
        COUNTS summing to markovMcNumSimulations, the others probabilities -
        so without this a retune of that simulation count (a weekly hyperopt
        event) would silently shift a trained artifact's feature scale under
        it. An all-zero slot (no information) is left as is. Applied
        identically at training (TrainMetaLearner) and serving (Predictor).
        """
        normalized = []
        for slot in slots or []:
            total = float(sum(slot.values())) if slot else 0.0
            if total > 0:
                normalized.append({int(k): float(v) / total for k, v in slot.items()})
            else:
                normalized.append({int(k): float(v) for k, v in (slot or {}).items()})
        return normalized

    def split_ticket(self, ticket, realMainCount, specialColumnCount):
        """
        (mains, specials) of one prediction row. A row longer than the real
        main count carries its specials appended at the end (the normal
        statistical/DL/boosting rows); a row of main-count length or shorter
        is mains-only (RL Ticket Model rows, Keno subset tickets) and has no
        specials to slice off.
        """
        if specialColumnCount > 0 and len(ticket) > realMainCount:
            return ticket[:-specialColumnCount], ticket[-specialColumnCount:]
        return list(ticket), []

    def get_unique_labels(self, dataPath, special=False):
        """
        Fixed one-hot label range for a game - kept constant regardless of
        which data window a given call loads, so a model's Dense/Embedding
        output shapes never change between training calls and saved weights
        can always be reloaded (see e.g. the `Numclasses:` prints staying
        identical across HyperoptDeepLearning.py's history-rebuild loop).

        special=True returns the trailing special/bonus column(s)' own
        (smaller) range instead of the main-number range - see
        SPECIAL_UNIQUE_LABELS. Falls back to the main range if dataPath
        doesn't match a known special-column game (shouldn't happen in
        practice - callers only pass special=True for those games).
        """
        game = self.game_of(dataPath)
        if special:
            if game in self.SPECIAL_UNIQUE_LABELS:
                return self.SPECIAL_UNIQUE_LABELS[game]
            return np.arange(1, 51)

        # The main range comes from the one table (MAIN_NUMBER_RANGES,
        # 2026-12-22; branches on the text of the path until then, with none
        # for EuroDreams, which fell through to 1-50). Keno is 20 of 1-70
        # since 9 March 2008 (the 58 earlier draws of the 1-80 game never
        # reach a model: load_data drops them, GAME_ERA_START; until 7 Oct
        # 2026 this said 1-80, Markov's old default). Joker+'s six digits are
        # 0-9; its zodiac sign is the special column (SPECIAL_UNIQUE_LABELS,
        # codes 0-11), not a main label.
        if game in self.MAIN_NUMBER_RANGES:
            low, high = self.MAIN_NUMBER_RANGES[game]
            return np.arange(low, high + 1)
        if game in MARKET_GAMES:
            # return bins 0..9 per instrument (src/MarketGame.K_BINS)
            return np.arange(0, MARKET_BINS)
        # No game in the path (a temporary folder of a self-check): 1-50, as before.
        return np.arange(1, 51)

    def game_of(self, dataPath):
        """
        The game behind a data path or a bare game name (2026-12-22): the last
        folder name of the path that is a game - a lottery game of
        MAIN_NUMBER_RANGES or a market game - else the game name that ends
        last in the text (the longest of those that end there), else None.
        The folder name comes first, and the end of the text after it,
        because a path may hold another game's name higher up (a scratch
        copy, a worker's folder); the longest name wins at one place because
        "vikinglotto" contains "lotto" and "cryptoweek" contains "crypto".
        """
        text = str(dataPath or "")
        games = set(self.MAIN_NUMBER_RANGES) | set(MARKET_GAMES)
        for part in reversed(os.path.normpath(text).split(os.sep)):
            if part.lower() in games:
                return part.lower()
        lowered = text.lower()
        found = [(lowered.rfind(game) + len(game), len(game), game) for game in games if game in lowered]
        return max(found)[2] if found else None

    def run_model_with_special_column(self, model, generateSubsets=None, skipRows=0, skipLastColumns=0, specialColumnCount=0):
        """
        Runs a statistical model's run() for games with trailing special/bonus
        columns (Euromillions has 2 star columns, EuroDreams 1 dream number,
        VikingLotto 1 super viking). Those columns have their own, smaller
        number range, so they're modeled completely independently from the
        main numbers (own transition matrix/frequencies/range) as a single
        group and simply appended to the main-number prediction afterwards -
        never merged or re-sorted together with it.

        For games without a special column (specialColumnCount=0), this is
        equivalent to a plain model.run(...) call, using skipLastColumns as-is
        (e.g. Lotto passes skipLastColumns=1 to drop its unplayed bonus number).
        """
        if generateSubsets is None:
            generateSubsets = []

        main_prediction, subsets = model.run(
            generateSubsets=generateSubsets,
            skipRows=skipRows,
            skipLastColumns=specialColumnCount if specialColumnCount > 0 else skipLastColumns
        )

        if specialColumnCount <= 0:
            return main_prediction, subsets

        special_prediction, _ = model.run(
            generateSubsets=[],
            skipRows=skipRows,
            skipLastColumns=0,
            specialColumnCount=specialColumnCount
        )

        combined_prediction = list(main_prediction) + list(special_prediction)

        return combined_prediction, subsets

    def keno_ticket_profit(self, prediction, real_result):
        """
        Net profit (in euro) for a single Keno subset ticket: official payout
        minus the 1 EUR stake on a win, -1 on a loss. Net convention matches
        pick3_ticket_profit so profit_per_bet is comparable across games (the
        old version returned the gross payout on wins and double-counted the
        stake on losses).
        Only subsets of 5-10 numbers have real payouts; below that, profit is not tracked.
        """
        played = len(prediction)
        if played < 5 or played > 10:
            return None

        table = self.PAYOUT_TABLE_KENO
        # The table's payout entries are gross winnings for a 1 EUR ticket;
        # "lost" is already the NET result of that losing ticket (-stake).
        stake = -table["lost"]
        matches = len(set(map(int, prediction)) & set(map(int, real_result)))
        payout = table.get(played, {}).get(matches)

        if payout is None:
            return table["lost"]
        return payout - stake

    def pick3_ticket_profit(self, prediction, real_result):
        """
        Net profit (in euro) for a single Pick3 ticket under the official
        cumulative model (Reglement Pick-3, juli 2024, Art. 6/7/14): the
        tracked ticket plays all bet types at 1 EUR each and each bet is
        evaluated independently, so prizes cumulate. Order matters
        (straight/pair payouts). A triple prediction [x,x,x] cannot play box
        (it has no distinct orderings), so its stake is 3 instead of 4.
        """
        if len(prediction) != 3 or len(real_result) != 3:
            return None

        table = self.PAYOUT_TABLE_PICK3
        pred = [int(p) for p in prediction]
        actual = [int(a) for a in real_result]
        is_triple = len(set(pred)) == 1

        stake = (3 if is_triple else 4) * table["bet_cost"]
        payout = 0

        # Straight bet: exact order wins the full prize; otherwise a matching
        # units digit (position 3) alone pays the 1 EUR consolation.
        if pred == actual:
            payout += table["straight"]
        elif pred[2] == actual[2]:
            payout += table["straight_consolation"]

        # Box bet (non-triples only): sorted equality. It is an independent
        # bet, so it also pays on an exact-order match - no elif with straight.
        if not is_triple and sorted(pred) == sorted(actual):
            if len(set(pred)) == 2:
                payout += table["box_with_doubles"]
            else:
                payout += table["box_no_doubles"]

        # Pair bets: two positions in exact order, each its own 1 EUR bet.
        if pred[0:2] == actual[0:2]:
            payout += table["front_pair"]
        if pred[1:3] == actual[1:3]:
            payout += table["back_pair"]

        return payout - stake

    def jokerplus_runs(self, ticket_digits, real_digits):
        """
        (L, R) for a Joker+ ticket against the drawn digits: L = number of
        LEADING positions that match consecutively from the left end, R =
        number of TRAILING positions that match consecutively from the right
        end - the two quantities the game actually pays on (see
        PAYOUT_TABLE_JOKERPLUS). Compared positionally in drawn order, never
        as sets: digits repeat within a draw, so set logic is meaningless
        here. When every position matches (L == 6) the match is full and R is
        reported as 0 so the two runs never double-count the same positions;
        otherwise the mismatching position separates the runs and L + R <= 5.
        Only the leading min(len) positions are compared, so a mains-only
        6-digit ticket and a 7-value [digits + sign] row both work.
        """
        n = min(len(ticket_digits), len(real_digits))
        left = 0
        while left < n and int(ticket_digits[left]) == int(real_digits[left]):
            left += 1
        if left == n:
            return n, 0
        right = 0
        while right < n - left and int(ticket_digits[n - 1 - right]) == int(real_digits[n - 1 - right]):
            right += 1
        return left, right

    def _zodiac_code_or_none(self, value):
        """
        Best-effort sign code of a ticket/result value (int code, numeric
        string or a sign name), None when absent or unrecognizable - a
        missing/unknown sign simply cannot match, it must not abort scoring.
        """
        if value is None:
            return None
        try:
            return encode_zodiac(value)
        except (ValueError, TypeError):
            return None

    def jokerplus_ticket_profit(self, ticket, real_result):
        """
        Net profit (in euro) of a single Joker+ ticket under the official
        rules (Reglement Joker+, Sept 2023 - see PAYOUT_TABLE_JOKERPLUS):
        left run prize + right run prize, or the full-match tier when all six
        digits match (the jackpot tier when the sign matches as well), plus
        the sign refund when the sign matches without a full match; minus
        the 1.50 EUR stake. Net convention matches keno_/pick3_ticket_profit
        so profit_per_bet is comparable across games.

        ticket and real_result use the 7-int shape [d1..d6, zodiacCode]. A
        ticket (or result) carrying only the 6 digits is scored with the
        sign unknown (no sign match possible) - mains-only rows and the
        digits-only hyperopt objective use this. None for invalid shapes.
        """
        if ticket is None or real_result is None:
            return None
        if len(ticket) not in (6, 7) or len(real_result) not in (6, 7):
            return None

        table = self.PAYOUT_TABLE_JOKERPLUS
        try:
            ticket_digits = [int(d) for d in ticket[:6]]
            real_digits = [int(d) for d in real_result[:6]]
        except (ValueError, TypeError):
            return None

        ticket_sign = self._zodiac_code_or_none(ticket[6]) if len(ticket) > 6 else None
        real_sign = self._zodiac_code_or_none(real_result[6]) if len(real_result) > 6 else None
        sign_match = ticket_sign is not None and ticket_sign == real_sign

        left, right = self.jokerplus_runs(ticket_digits, real_digits)
        if left == 6:
            # The jackpot tier already prices the sign in - it replaces the
            # sign refund instead of adding to it.
            payout = table["full_with_sign"] if sign_match else table["full"]
        else:
            payout = table["runs"][left] + table["runs"][right]
            if sign_match:
                payout += table["sign"]

        return payout - table["bet_cost"]

    def csv_values_to_ints(self, values, dataPath=""):
        """
        The value columns of one CSV row (everything after the date) as
        ints. For Joker+ the trailing Sterrenbeeld column holds a zodiac
        name, which is encoded to its 0..11 code first (see encode_zodiac)
        so every parse site hands ints downstream. Only a non-numeric last
        value is encoded: when a caller already sliced the zodiac column off
        (skipLastColumns), the last value is a plain digit and stays one.
        Raises ValueError like int() does, so the parse sites' existing
        "skip the row with a message" handling covers an unknown sign too.
        """
        values = list(values)
        if values and is_jokerplus(dataPath):
            last = str(values[-1]).strip()
            if not last.lstrip("-").isdigit():
                values[-1] = encode_zodiac(last)
        return list(map(int, values))

    @staticmethod
    def _day_key(value):
        """A stored day's date as 'YYYY-MM-DD' from a date, a datetime or a day-file name ('2026-10-9')."""
        if isinstance(value, datetime):
            return value.date().isoformat()
        if isinstance(value, date):
            return value.isoformat()
        parts = str(value).replace(".json", "").split("-")
        try:
            return date(int(parts[0]), int(parts[1]), int(parts[2])).isoformat()
        except (ValueError, IndexError):
            return str(value)

    @staticmethod
    def _days_predicted_before_draw(game, root):
        """
        For a market game, the stored days whose ticket was made before the
        day's close (MarketSettle.ticket_times against close_instant), as
        'YYYY-MM-DD' strings - the days that belong in the forward record.
        The back-built history the market games started with (1 and 5 Oct
        2026) and a missed run's day rebuilt the morning after were predicted
        after their draw: a since.json date before them would count them as
        the frozen design's record, which they are not (14 Oct 2026). None
        for a lottery game: its draws are judged row by row, not by the day
        (src/Liveness.py, 27 Oct 2026 - until then this said every stored
        lottery day was predicted before its draw, and 2,851 of 12,170 scored
        rows were back-built or late). `root` is the data/database folder.
        """
        if not is_market_game(game):
            return None
        try:
            from src.MarketSettle import ticket_times, close_instant
        except ImportError:
            from MarketSettle import ticket_times, close_instant
        repo = os.path.dirname(os.path.dirname(os.path.abspath(root)))
        return {day for day, stamp in ticket_times(repo, game).items() if stamp < close_instant(game, day)}

    @staticmethod
    def _profit_bound(bets_by_day):
        """
        The payout games' ranking value: src/TuningScore.score_bets_by_day's
        capped profit bound over a row's draws (each bet capped at the 20 EUR
        lucky-strike threshold; a keno (profit, size) bet against a fair ticket
        of its size; mean minus one standard error over the draws), rounded -
        None without a bet or with a single draw.
        """
        try:
            from src.TuningScore import score_bets_by_day
        except ImportError:  # imported from within src/
            from TuningScore import score_bets_by_day
        days = [d for d in (bets_by_day or []) if d]
        if len(days) < 2:
            return None
        score = score_bets_by_day(days, payout=True).get("score")
        return round(float(score), 3) if score is not None and math.isfinite(score) else None

    def generate_model_performance_report(self, databaseDir, outputFileName="modelPerformance.json",
                                          combinationShuffles=100, since=None, rankOnLive=True):
        """
        Scans every game folder under databaseDir and writes a per-game,
        per-model performance summary over ALL scored history (each file's
        currentPrediction vs its realResult), for the web UI's History page.

        The live record (27 Oct 2026, src/Liveness.py): a lottery row's draw
        counts in it when its ticket was saved before the draw's sales close
        (stamped or committed before it), and a ticket rewritten after the
        draw is scored as it stood at the close (recovered); back-built and
        late tickets, and a second row of one name on a draw, are left out.
        Per model "live_draws" and "live" (the same aggregates over the live
        record), per game "live" (its ranking, the shape of "since"),
        "liveness" (how it was judged, the counts, the rewrite audit) and,
        with rankOnLive, "rankedOn": "live" - the models are then ORDERED by
        the live block (same metric, the 10-draw guard on live draws), so
        the users' Top 5 (ranking.js) and the point-in-time History ranking
        (rankhistory.js) follow it; every pre-existing per-model field stays
        the all-draws figure, and the combination search keeps the all-draws
        order. A game whose liveness could not be judged at all ("unchecked":
        no git, no stamp, no previous verdict) is never ranked on it, so a
        one-day git failure never becomes the users' point-in-time history;
        a game whose judging failed loses its live blocks, never the report.
        Market games keep their day-level check (live_draws, below). The
        per-draw verdicts go to data/database/lotteryLiveness.json
        (Liveness.write_detail), one log line per game says what was found.

        `since` (src/Since.py, since.json at the repository root) adds a
        second ranking per game under "since": the same aggregates over the
        stored days on or after the declared date only - the forward record
        of a frozen design, ranked with the same metric and the same
        minimum-draws guard. Nothing is rebuilt; the date is a filter over the
        live record (the tickets that stood at their close: lottery row by
        row, a market day by its ticket time).

        Q0, the per-row chance test (src/RowChance.py, 27 Oct 2026): per model
        "chance" - its live draws and the rest (notLive), its hits per draw on
        them against the fair draw's (lottery, exact) or its own tickets
        shuffled within blocks of 7 live days (markets), p and Holm's
        corrected p over the game's family (the rows with minDrawsForRanking
        live draws), and for a followed row its "fresh" record and verdict -
        per game "chance" (method, family, under, the count chance puts
        there, holds, followed, confirmed); the followed rows and verdicts are
        kept in data/database/rowChance.json (first write wins). A lottery
        game whose liveness could not be judged gets a "chance" with an error
        and no row test; a failure costs these fields, never the report.

        dayTable (in memory, for the combination search and the row tests):
        each scored day's "rows" are the stored tickets as scored; its
        "liveRows" the live record's - {name: the row as the live record
        scored it: the stored ticket, or for a recovered one the ticket that
        stood at the close} - or None when the game's liveness could not be
        judged. Each stored row carries "live" (in the live record; None when
        not judged), "liveness" ('live', 'recovered', 'late', 'duplicate',
        'unchecked'; markets 'live' / 'late'; None when not judged) and, when
        recovered, "atClose" (that row's live entry: ticket, hits, profit).
        A name with two rows on one draw keeps the LAST in "rows" (as before)
        while the live record scored the FIRST (the second is a duplicate):
        its flags are the first's, so the ticket the live record scored is
        always liveRows[name], never rows[name] (euromillions 16 Jan 2026).

        Next to the single-row ranking, each game gets a "combinations"
        section (_build_combination_report): the best SET of established
        rows to play together, with a control run combinationShuffles times
        (0 disables the control): fresh fair draws for a lottery game (since
        21 Dec 2026), the days' own outcomes shuffled for a market game.

        Ranking metric per game:
        - keno/pick3/jokerplus (real payout tables exist): the profit bound
          ("profit_bound", since 13 Oct 2026, _profit_bound -
          src/TuningScore.score_bets_by_day's capped bound): per draw the
          profit per bet with every bet capped at the 20 EUR lucky-strike
          threshold (a keno bet measured against a fair ticket of its size),
          then the mean minus one standard error over the draws with bets;
          None (ranked last) for a row with fewer than two such draws. Until
          13 Oct 2026 the ranking was the raw profit per bet, which one
          winning ticket decides; "profit_per_bet" stays in the record.
          Per-bet rather than total, because models joined at different times
          (the boosting rows are weeks old, the statistical rows months) and
          bet different numbers of Keno subsets, so totals aren't comparable.
          Joker+ bets its 7-value main ticket once per draw.
        - lotto/euromillions/eurodreams (3 Nov 2026) and vikinglotto (5 Nov 2026, src/PrizeTables.py): the
          same profit bound, each row's one grid scored against its draw's
          own prize table from the draw API; a draw without a table has no
          bet, a game without any table ranks on average hits as below. The
          combination search stays on hits for these four.
        - every other game: average MAIN-number hits of the model's main
          ticket. avg_hits/best_hits/hits_total count main hits only - the
          special columns (stars/dream/viking) live in their own smaller range
          and lotto's bonus isn't played at all, so pooling them inflated the
          averages. Games with special columns additionally get a per-model
          "avg_special_hits" (None for the other games). Joker+ "hits" are
          L + R (leading + trailing consecutive positional matches, the
          quantities the game pays on - see jokerplus_runs), and its special
          hit is the zodiac sign (0/1). Pick3 "hits" are digits in place
          (22 Dec 2026, is_positional_game; a series break for its avg_hits
          and best_hits, which until then counted the distinct digits shared
          whichever their place); that count stays as "avg_digits_shared".

        The full ranking is stored per game (not just the winner) so the UI
        can grow without regenerating anything; "draws" is included so small
        sample sizes are visible instead of masquerading as strong averages.
        """
        report = {
            "generatedAt": datetime.now().isoformat(timespec="seconds"),
            "games": {},
        }
        if since:
            # The declaration itself, so the page can tell "declared, no scored
            # day on or after the date yet" from "not declared"; the per-game
            # "since" blocks below need at least one such day.
            report["since"] = {"date": since["since"].isoformat(), "label": since["label"]}

        # The lottery liveness scan (src/Liveness.py): git checked once, one deadline for every game. A failure here
        # costs the live blocks, never the report.
        livenessScan, livenessFailure, livenessJudged, livenessErrors = None, None, {}, {}
        try:
            try:
                from src import Liveness
            except ImportError:  # imported from within src/
                import Liveness
            report["liveness"] = {"rule": Liveness.RULE, "schedule": "src/drawClose.json",
                                  "file": f"data/database/{Liveness.DETAIL_FILE}"}
            livenessScan = Liveness.Scan(databaseDir)
        except Exception as e:
            livenessFailure = f"the liveness scan could not start ({e.__class__.__name__}: {e})"
            print(f"liveness: {livenessFailure}")
        # Q0, the per-row chance test (src/RowChance.py, 27 Oct 2026): the followed rows and their verdicts kept in
        # data/database/rowChance.json, read once here and written after the last game. A file that cannot be read is
        # never written over: that run tests the rows and keeps nothing (None).
        chanceStore, chanceFailure = None, None
        try:
            try:
                from src import RowChance
            except ImportError:  # imported from within src/
                import RowChance
            chanceStore = RowChance.read_store(databaseDir)
            if chanceStore is None:
                print(f"row chance: {RowChance.FILE_NAME} is there but cannot be read - nothing is kept this run")
        except Exception as e:
            chanceFailure = f"{e.__class__.__name__}: {e}"
            print(f"row chance: could not start ({chanceFailure})")
        chanceToday = date.today()
        chanceDirty = False

        # Every lottery game judged here, before any game is scored, so the scan's one deadline covers the git reading
        # alone (27 Oct 2026 review: judged game by game in the loop below, the deadline also ran through the scoring
        # and combination search of the games before - 13 s of its 60 on production's history before vikinglotto's
        # turn, so a slow day would have sent the last games to "stamp only" with git working).
        if livenessScan is not None:
            for game in sorted(os.listdir(databaseDir)):
                if is_market_game(game) or not os.path.isdir(os.path.join(databaseDir, game)):
                    continue
                try:
                    livenessJudged[game] = livenessScan.judge(game)
                except Exception as e:
                    livenessErrors[game] = f"{e.__class__.__name__}: {e}"

        for game in sorted(os.listdir(databaseDir)):
            gameDir = os.path.join(databaseDir, game)
            if not os.path.isdir(gameDir):
                continue

            # This game's live record. Markets: the days whose ticket was out before the close
            # (_days_predicted_before_draw). Lottery: the verdict per (draw, row), judged above - None and an error
            # when it could not be judged.
            judged, liveError, liveDays = None, None, None
            if is_market_game(game):
                liveDays = self._days_predicted_before_draw(game, databaseDir)
            elif livenessScan is None:
                liveError = livenessFailure
            else:
                judged = livenessJudged.get(game)
                liveError = livenessErrors.get(game)
            liveStats = {}                      # the live record's per-row aggregates (lottery)
            liveTally = {"draws": 0, "allLive": 0, "allCounted": 0, "live": 0, "recovered": 0, "notLive": 0,
                         "newestNotLive": None, "auditRows": 0, "hitsAtClose": 0, "hitsStored": 0}
            recoveredDraws = {}                 # name -> recovered draws in the live record

            hasPayout = "keno" in game or "pick3" in game or is_jokerplus(game)
            # Lotto, EuroMillions, EuroDreams, Vikinglotto (5 Nov): each draw's own prize table
            # (src/PrizeTables.py, 3 Nov 2026). With tables the game ranks on
            # the profit bound like the payout games (moneyRank); a draw
            # without one is scored on hits only, a game without any keeps
            # average hits. The combination search stays on hits for them
            # (hasPayout): on profit its control would need every fair draw
            # scored against that day's prize table (not built; 21 Dec 2026).
            prizeGame = None if is_market_game(game) else PrizeTables.game_of(game)
            prizes = (PrizeTables.load(os.path.join(os.path.dirname(os.path.abspath(databaseDir)), "trainingData", game), prizeGame)
                      if prizeGame else {})
            prizeTypical = PrizeTables.typical_amounts(prizes)
            moneyRank = hasPayout or any(entry.get("tiers") for entry in prizes.values())
            # Games with a modeled special pool get their own special-hit
            # average; for every other game the field stays None.
            gameSpecialCount = next(
                (count for g, count in self.SPECIAL_COLUMN_COUNTS.items() if g in game), 0)
            stats = {}
            # Per scored day: the real result plus every row's ticket(s) and
            # its hits/profit that day - the table the portfolio search in
            # _build_combination_report works from.
            dayTable = []
            # Each DL row's newest learningCheck ('no better than the
            # frequencies', src/LearningCheck.py, 25 Oct 2026) with the date of
            # the day file that carries it - the newest draw the check's data
            # runs to, the run itself came after it - for the admin pages:
            # name -> (date, label).
            learningChecks = {}
            # Each DL row's newest trainingRecord (src/WeightsStamp.py, 2026-12-22: the epochs its weights were
            # trained since their last fresh start, that start's date, the newest draw fitted on), read and dated the
            # same way: name -> (date, record).
            trainingRecords = {}

            # One model row of one draw, scored: its hits, special and bonus hits, lotto multi-pick, the payout
            # games' bets - added to statsTable[name] (the per-row aggregates) and kept in rowsTable[name] (the day's
            # row record). The all-history record and the live record (27 Oct 2026: the recovered tickets swapped in,
            # the late ones left out) are both scored here, so they cannot drift apart.
            def scoreRow(model, realResult, statsTable, rowsTable, prize=None):
                name = model.get("name")
                predictions = model.get("predictions") or []
                entry = statsTable.setdefault(name, {
                    "draws": 0, "hits_total": 0, "best_hits": 0,
                    "special_hits_total": 0,
                    "profit_total": 0.0, "bets": 0,
                    "by_size": {},          # keno: {ticket size: {"bets", "profit_total"}}
                    "bets_by_day": [],      # payout games: per scored draw the row's bets, for the ranking bound
                })

                mainTicket = predictions[0]
                # Main hits only: slicing both ticket and realResult keeps
                # star/dream/viking hits from inflating the average -
                # those come from a much smaller special range and aren't
                # comparable. Lotto's bonus follows the real tier rules:
                # it supplements a partial match ("5 (1)"), so it counts
                # into special_hits by matching the ticket itself, never
                # into the main average.
                realMainCount, specialCount = self.main_special_split(game, realResult)
                ticketMains, ticketSpecials = self.split_ticket(mainTicket, realMainCount, specialCount)
                ticketMainSet = set(map(int, ticketMains))
                if is_jokerplus(game):
                    # Positional runs, not a set intersection: digits
                    # repeat within a Joker+ draw and only the leading/
                    # trailing consecutive matches pay.
                    leftRun, rightRun = self.jokerplus_runs(ticketMains, realResult[:realMainCount])
                    hits = leftRun + rightRun
                elif is_positional_game(game):
                    # a bin in the right instrument's slot; a bin is not a
                    # number, so a set intersection would count noise.
                    # Pick3 too (22 Dec 2026): a digit in its place, as the
                    # draw pages, the tuners and the lag analysis count it.
                    # Until then its hits here were the distinct digits
                    # shared, whichever their place: "3 hits" was no
                    # straight, and the row test ran on a count that a
                    # digit drawn in another position diluted (a +0.03 per
                    # position edge: found in 45% of 100-draw records in
                    # place, in 23% on the shared digits). A series break
                    # for pick3's avg_hits and best_hits; the shared digits
                    # stay beside them as digits_shared.
                    hits = sum(1 for p, a in zip(ticketMains, realResult[:realMainCount]) if int(p) == int(a))
                else:
                    hits = len(ticketMainSet & set(map(int, realResult[:realMainCount])))
                digitsShared = (len(ticketMainSet & set(map(int, realResult[:realMainCount])))
                                if "pick3" in game else None)
                entry["draws"] += 1
                entry["hits_total"] += hits
                entry["best_hits"] = max(entry["best_hits"], hits)
                if digitsShared is not None:
                    entry["digits_shared_total"] = entry.get("digits_shared_total", 0) + digitsShared
                if specialCount > 0:
                    realSpecials = set(map(int, realResult[realMainCount:realMainCount + specialCount]))
                    entry["special_hits_total"] += len(set(map(int, ticketSpecials)) & realSpecials)
                realBonus = set(map(int, realResult[realMainCount + specialCount:]))
                if realBonus:
                    entry["special_hits_total"] += len(ticketMainSet & realBonus)

                # Lotto multi-pick (src/MultiPick.py): the row's 7th-9th
                # numbers, scored as a system play - hits among all nine
                # against the six drawn mains, a "win" being 3 or more of
                # them (the smallest prize that needs no bonus number; the
                # bonus ranks are not scored), per extra number whether it
                # hit - next to the same for the six alone over the SAME
                # draws, so the arithmetic rise and the model's share of
                # it can be told apart.
                multiCfg = multi_pick_config(game)
                extras = [int(v) for v in (model.get("multiPick") or [])] if multiCfg else []
                if multiCfg and extras:
                    realMainSet = set(map(int, realResult[:realMainCount]))
                    allHits = len((ticketMainSet | set(extras)) & realMainSet)
                    multi = entry.setdefault("multi_pick", {"draws": 0, "hits_total": 0, "base_hits_total": 0, "wins": 0, "base_wins": 0,
                                                            "extra_hits": [0] * multiCfg["extra"]})
                    multi["draws"] += 1
                    multi["hits_total"] += allHits
                    multi["base_hits_total"] += hits        # the six's main hits on the same draw
                    multi["wins"] += int(allHits >= multiCfg["min_hits"])
                    multi["base_wins"] += int(hits >= multiCfg["min_hits"])
                    for index, number in enumerate(extras[:multiCfg["extra"]]):
                        multi["extra_hits"][index] += int(number in realMainSet)

                rowProfit, rowBets, playable, betList = 0.0, 0, [], []
                if "keno" in game:
                    # Profit exists only for playable 5-10-number subsets,
                    # not the full 20-number ticket.
                    for ticket in predictions:
                        profit = self.keno_ticket_profit(ticket, realResult)
                        if profit is not None:
                            entry["profit_total"] += profit
                            entry["bets"] += 1
                            rowProfit += profit
                            rowBets += 1
                            betList.append((float(profit), len(ticket)))
                            playable.append([int(n) for n in ticket])
                            bySize = entry["by_size"].setdefault(len(ticket), {"bets": 0, "profit_total": 0.0})
                            bySize["bets"] += 1
                            bySize["profit_total"] += profit
                elif "pick3" in game:
                    profit = self.pick3_ticket_profit(mainTicket, realResult)
                    if profit is not None:
                        entry["profit_total"] += profit
                        entry["bets"] += 1
                        rowProfit += profit
                        rowBets += 1
                        betList.append(float(profit))
                elif is_jokerplus(game):
                    # One 1.50 EUR ticket per draw on the 7-value row
                    # (digits + sign); a 6-digit row scores sign-unknown.
                    profit = self.jokerplus_ticket_profit(mainTicket, realResult)
                    if profit is not None:
                        entry["profit_total"] += profit
                        entry["bets"] += 1
                        rowProfit += profit
                        rowBets += 1
                        betList.append(float(profit))
                elif prize is not None:
                    # One grid of the row's own ticket against its draw's table (lotto: the six, never the extras)
                    profit = PrizeTables.ticket_profit(prizeGame, ticketMains, ticketSpecials, realResult[:realMainCount],
                                                       realResult[realMainCount:], prize, prizeTypical)
                    if profit is not None:
                        entry["profit_total"] += profit
                        entry["bets"] += 1
                        rowProfit += profit
                        rowBets += 1
                        betList.append(float(profit))
                if betList:
                    entry["bets_by_day"].append(betList)

                # Same numbers again, per (row, day) for the portfolio
                # search. Two rows sharing a name on one day (euromillions
                # 16 Jan 2026 has one) keep the last one here while the
                # totals above count both; the live record counts the first
                # only (Liveness: "duplicate row").
                rowsTable[name] = rowRecord = {
                    "mainTicket": list(mainTicket),
                    # a market ticket keeps its slot order: the portfolio
                    # control scores it slot by slot (a set would lose the
                    # slots and fail the identity check)
                    "mains": [int(v) for v in ticketMains] if is_market_game(game) else sorted(ticketMainSet),
                    # the ticket as scored, in order and with its repeats (the Q0 row test's fair-draw null: Joker+'s
                    # positions, lotto's 6 or 7 numbers; src/RowChance.py, 27 Oct 2026)
                    "ticketMains": [int(v) for v in ticketMains],
                    "hits": hits,
                    # pick3: the distinct digits shared, whichever their place (None for every other game)
                    "digits_shared": digitsShared,
                    "profit": rowProfit if rowBets else None,
                    "bets": rowBets,
                    "bet_list": betList,
                    "playable": playable,
                }
                return rowRecord

            for fileName in os.listdir(gameDir):
                if not fileName.endswith(".json"):
                    continue
                try:
                    with open(os.path.join(gameDir, fileName), "r") as infile:
                        dayData = json.load(infile)
                except Exception:
                    continue

                # The label rides on the rows the day made (newPrediction), so
                # it is read before the scored-day filter below: the newest day
                # file is the one that holds it, scored or not.
                try:
                    madeOn = datetime.strptime(fileName[:-5], "%Y-%m-%d")
                except ValueError:
                    madeOn = None
                for row in (dayData.get("newPrediction") or []) if madeOn else []:
                    label = row.get("learningCheck") if isinstance(row, dict) else None
                    # a dict or nothing: the entry below copies it with its date
                    if isinstance(label, dict) and row.get("name") and (row["name"] not in learningChecks
                                                      or learningChecks[row["name"]][0] < madeOn):
                        learningChecks[row["name"]] = (madeOn, label)
                    trained = row.get("trainingRecord") if isinstance(row, dict) else None
                    if isinstance(trained, dict) and row.get("name") and (row["name"] not in trainingRecords
                                                        or trainingRecords[row["name"]][0] < madeOn):
                        trainingRecords[row["name"]] = (madeOn, trained)

                realResult = dayData.get("realResult")
                scoredModels = dayData.get("currentPrediction") or []
                if not realResult or not scoredModels:
                    continue

                try:
                    dayDate = datetime.strptime(fileName[:-5], "%Y-%m-%d")
                except ValueError:
                    dayDate = None
                dayMainCount, _ = self.main_special_split(game, realResult)
                dayRecord = {
                    "file": fileName, "date": dayDate, "realResult": realResult,
                    "resultMains": [int(v) for v in realResult[:dayMainCount]], "rows": {},
                }
                dayTable.append(dayRecord)

                seen, statuses, dayStatuses = {}, {}, []
                dayKey = self._day_key(dayDate) if dayDate is not None else None
                dayPrize = prizes.get(dayKey) if dayKey else None
                # the live record's rows of this day; None when the game's liveness could not be judged
                liveRows = {} if judged is not None else None
                for model in scoredModels:
                    name = model.get("name")
                    predictions = model.get("predictions") or []
                    if not name or not predictions or not predictions[0]:
                        continue
                    scoreRow(model, realResult, stats, dayRecord["rows"], dayPrize)
                    occurrence = seen.get(name, 0)
                    seen[name] = occurrence + 1
                    if liveRows is None:
                        continue
                    try:
                        status, liveModel = Liveness.ticket_for(judged, dayKey, name, occurrence, model)
                        if liveModel is not None:
                            liveRow = scoreRow(liveModel, realResult, liveStats, liveRows, dayPrize)
                            if status == "recovered":
                                recoveredDraws[name] = recoveredDraws.get(name, 0) + 1
                                liveTally["auditRows"] += 1
                                liveTally["hitsAtClose"] += liveRow["hits"]
                                liveTally["hitsStored"] += dayRecord["rows"][name]["hits"]
                        statuses.setdefault(name, status)
                        dayStatuses.append(status)
                    except Exception as e:
                        # one ticket that cannot be scored costs this game's live blocks, never the report
                        liveError = f"{e.__class__.__name__}: {e}"
                        judged, liveRows = None, None
                        print(f"liveness {game}: the live record could not be scored ({liveError})")
                if liveDays is not None:
                    # a market day is live as a whole (its ticket time against the close)
                    liveRows = dayRecord["rows"] if dayKey in liveDays else {}
                    statuses = {name: ("live" if liveRows else "late") for name in dayRecord["rows"]}
                elif liveRows is not None and dayStatuses:
                    liveTally["draws"] += 1
                    liveTally["live"] += dayStatuses.count("live")
                    liveTally["recovered"] += dayStatuses.count("recovered")
                    notLive = len(dayStatuses) - dayStatuses.count("live") - dayStatuses.count("recovered")
                    liveTally["notLive"] += notLive
                    liveTally["allLive"] += int(all(x == "live" for x in dayStatuses))
                    liveTally["allCounted"] += int(not notLive)
                    if notLive and dayKey and (liveTally["newestNotLive"] is None or dayKey > liveTally["newestNotLive"]):
                        liveTally["newestNotLive"] = dayKey
                dayRecord["liveRows"] = liveRows
                # the stored rows' verdicts, for the row tests (one entry per name, as "rows" keeps them)
                for name, row in dayRecord["rows"].items():
                    row["live"] = (name in liveRows) if liveRows is not None else None
                    row["liveness"] = statuses.get(name) if liveRows is not None else None
                    if row["liveness"] == "recovered":
                        row["atClose"] = liveRows[name]

            if not is_market_game(game) and judged is None:
                # the judging or the live scoring failed: no live record for this game at all, never half of one
                for day in dayTable:
                    day["liveRows"] = None
                    for row in day["rows"].values():
                        row["live"] = row["liveness"] = None
                        row.pop("atClose", None)

            # Lotto counts here too: its bonus supplements land in
            # special_hits_total, so the "(M)" average exists for it.
            hasSupplement = gameSpecialCount > 0 or ("lotto" in game and "vikinglotto" not in game)

            def aggregate(entry):
                """A row's figures over the draws in entry (the all-history record or the live one), in the report's
                field order."""
                avgHits = entry["hits_total"] / entry["draws"] if entry["draws"] else 0.0
                profitPerBet = entry["profit_total"] / entry["bets"] if entry["bets"] else None
                avgSpecialHits = None
                if hasSupplement and entry["draws"]:
                    avgSpecialHits = round(entry["special_hits_total"] / entry["draws"], 3)
                return {
                    "draws": entry["draws"],
                    "avg_hits": round(avgHits, 3),
                    # payout games: what the ranking reads (profit_bound, 13 Oct 2026)
                    "profit_bound": self._profit_bound(entry["bets_by_day"]) if moneyRank else None,
                    "avg_special_hits": avgSpecialHits,
                    "best_hits": entry["best_hits"],
                    "profit_total": round(entry["profit_total"], 2) if entry["bets"] else None,
                    "profit_per_bet": round(profitPerBet, 3) if profitPerBet is not None else None,
                    "bets": entry["bets"],
                    # pick3 (22 Dec 2026): avg_hits and best_hits are digits in place; the distinct digits shared
                    # per draw - what avg_hits was until then - under its own name. Left out for every other game,
                    # and absent from a report written before: such a pick3 report's avg_hits is still the shared count.
                    **({"avg_digits_shared": round(entry["digits_shared_total"] / entry["draws"], 3)}
                       if entry.get("digits_shared_total") is not None and entry["draws"] else {}),
                }

            models = []
            for name, entry in stats.items():
                multi = entry.get("multi_pick")
                multiOut = None
                if multi and multi["draws"]:
                    multiOut = {
                        "draws": multi["draws"],
                        "avg_hits": round(multi["hits_total"] / multi["draws"], 3),
                        "base_avg_hits": round(multi["base_hits_total"] / multi["draws"], 3),
                        "win_rate": round(multi["wins"] / multi["draws"], 4),
                        "base_win_rate": round(multi["base_wins"] / multi["draws"], 4),
                        "extra_hit_rates": [round(h / multi["draws"], 4) for h in multi["extra_hits"]],
                    }
                models.append({
                    "name": name,
                    **aggregate(entry),
                    # keno: the same two numbers per ticket size the row played, so the sizes can be read apart (7 Oct 2026)
                    "profit_by_size": ({str(size): {"bets": v["bets"], "profit_total": round(v["profit_total"], 2),
                                                    "profit_per_bet": round(v["profit_total"] / v["bets"], 3)}
                                        for size, v in sorted(entry["by_size"].items())} if entry.get("by_size") else None),
                    "multi_pick": multiOut,
                    # DL rows: the newest 'no better than the frequencies' label as the day file stores it, plus that
                    # file's date (25 Oct 2026); a label only - the ranking above does not read it
                    "learning_check": (dict(learningChecks[name][1], date=learningChecks[name][0].strftime("%Y-%m-%d"))
                                       if name in learningChecks else None),
                    # DL rows: the newest training record as the day file stores it, plus that file's date
                    # (2026-12-22); a record only - nothing ranks on it. None before that day and for every other row
                    "training_record": (dict(trainingRecords[name][1], date=trainingRecords[name][0].strftime("%Y-%m-%d"))
                                        if name in trainingRecords else None),
                })

            if not models:
                continue

            if moneyRank:
                # The capped-profit bound of src/TuningScore.score_bets_by_day (keno's tuning objective; pick3's and Joker+'s
                # tuning scores slot hits first and uses it as a tie-breaker): per draw the capped profit
                # per bet - each bet capped at the 20 EUR lucky-strike threshold, a keno bet against a fair ticket of
                # its size - and its mean minus one standard error over the draws. Until 13 Oct 2026 the ranking was
                # the raw profit per bet, which one winning ticket decides: a 65-bet keno row (one 9-ticket at 7 of 9)
                # ranked above a 513-bet one, a pick3 row on one straight above all. Profit per bet stays in the record.
                sortKey = lambda m: (m["profit_bound"] if m.get("profit_bound") is not None else float("-inf"))
                metric = "profit_bound"
            else:
                sortKey = lambda m: m["avg_hits"]
                metric = "avg_hits"

            # A model scored on 1-2 draws can top an average-based ranking on
            # a single lucky day (models join at different times - boosting
            # rows are much younger than the statistical ones). Rank models
            # with a reasonable sample first; the rest keep their stats but
            # sort below, and the UI shows the draw count either way.
            maxDraws = max(m["draws"] for m in models)
            minDraws = min(10, maxDraws)
            established = sorted([m for m in models if m["draws"] >= minDraws], key=sortKey, reverse=True)
            young = sorted([m for m in models if m["draws"] < minDraws], key=sortKey, reverse=True)
            models = established + young
            # the order every stored draw gives: the combination search keeps it whatever the ranking reads
            allDrawsOrder = models

            # A market row's live draws over its whole record: the days whose
            # ticket was out before the close (_days_predicted_before_draw),
            # counted without the since date, so declaring a later freeze does
            # not turn earlier live days into "back-built or late" ones on the
            # admin pages (admin.js reads it; 21 Oct 2026).
            if liveDays is not None:
                liveCounts = {}
                for day in dayTable:
                    if self._day_key(day["date"]) in liveDays:
                        for name in day["rows"]:
                            liveCounts[name] = liveCounts.get(name, 0) + 1
                for m in models:
                    m["live_draws"] = liveCounts.get(m["name"], 0)

            # A lottery row's live record (src/Liveness.py, 27 Oct 2026): the draws whose ticket was saved before
            # the sales close, a rewritten ticket scored as it stood at the close. live_draws = live + recovered;
            # draws - live_draws = the back-built or late draws (and a duplicate row's second ticket), so the admin
            # draw pages' markers add up to it.
            liveBlock = livenessBlock = None
            rankedOn = None
            if judged is not None:
                liveModels = []
                for m in models:
                    entry = liveStats.get(m["name"])
                    figures = aggregate(entry) if entry and entry["draws"] else {
                        "draws": 0, "avg_hits": None, "profit_bound": None, "avg_special_hits": None, "best_hits": None,
                        "profit_total": None, "profit_per_bet": None, "bets": 0}
                    m["live_draws"] = figures["draws"]
                    m["live"] = {"draws": figures["draws"], "recovered": recoveredDraws.get(m["name"], 0),
                                 "not_live": m["draws"] - figures["draws"],
                                 **{k: v for k, v in figures.items() if k != "draws"}}
                    if figures["draws"]:
                        liveModels.append({"name": m["name"], **{k: m["live"][k] for k in (
                            "draws", "recovered", "avg_hits", "best_hits", "profit_total", "profit_per_bet", "profit_bound", "bets")}})
                liveValue = lambda m: (m.get(metric) if m.get(metric) is not None else float("-inf"))
                if liveModels:
                    # the same shape and order rule as "since": the 10-draw guard on live draws, then the metric
                    liveMinDraws = min(10, max(m["draws"] for m in liveModels))
                    liveModels = (sorted([m for m in liveModels if m["draws"] >= liveMinDraws], key=liveValue, reverse=True)
                                  + sorted([m for m in liveModels if m["draws"] < liveMinDraws], key=liveValue, reverse=True))
                    liveModels = variants_last(liveModels)
                    liveBlock = {"metric": metric, "minDrawsForRanking": liveMinDraws, "bestModel": liveModels[0]["name"],
                                 "models": liveModels}
                livenessBlock = {
                    "checked": judged["checked"], "error": judged["error"],
                    "draws": liveTally["draws"], "allLive": liveTally["allLive"], "allCounted": liveTally["allCounted"],
                    "rowsLive": liveTally["live"], "rowsRecovered": liveTally["recovered"], "rowsNotLive": liveTally["notLive"],
                    "newestNotLive": liveTally["newestNotLive"],
                    # the rewritten rows: the hits of the ticket that stood at the close against the stored ticket's
                    # (rows of one draw share its result: read it per draw, not per row)
                    "rewriteAudit": {"rows": liveTally["auditRows"], "hitsAtClose": liveTally["hitsAtClose"],
                                     "hitsStored": liveTally["hitsStored"]},
                    "unscheduled": judged["unscheduled"],
                }
                print(f"liveness {game}: {liveTally['draws']} draws, {liveTally['allLive']} fully live; "
                      f"{liveTally['recovered']} rows recovered, {liveTally['notLive']} back-built or late; "
                      f"newest not live {liveTally['newestNotLive'] or 'none'} ({judged['checked']}"
                      f"{'; ' + judged['error'] if judged['error'] else ''})")
                if judged["unscheduled"]:
                    print(f"liveness {game}: {len(judged['unscheduled'])} draw(s) on a weekday src/drawClose.json does not "
                          f"list ({', '.join(judged['unscheduled'][-3:])}): the earliest close was used - check the schedule")
                # Decision 1 (27 Oct 2026): rank on the live record - never on an unchecked one, which would
                # freeze a one-day git failure into the users' point-in-time ranking
                if rankOnLive and liveBlock and judged["checked"] != "unchecked":
                    liveOrder = lambda m: (m["live"].get(metric) if m["live"].get(metric) is not None else float("-inf"))
                    models = (sorted([m for m in models if m["live"]["draws"] >= liveBlock["minDrawsForRanking"]], key=liveOrder, reverse=True)
                              + sorted([m for m in models if m["live"]["draws"] < liveBlock["minDrawsForRanking"]], key=liveOrder, reverse=True))
                    rankedOn = "live"
                elif rankOnLive:
                    print(f"liveness {game}: the ranking stays on every stored draw ("
                          f"{'liveness unchecked: ' + (judged['error'] or 'no evidence') if judged['checked'] == 'unchecked' else 'no live draw yet'})")
            elif not is_market_game(game):
                livenessBlock = {"checked": "unchecked", "error": liveError or "not judged"}
                print(f"liveness {game}: not judged ({livenessBlock['error']}) - no live record; the ranking stays on every stored draw")

            models = variants_last(models)
            report["games"][game] = {
                "metric": metric,
                "minDrawsForRanking": minDraws,
                "bestModel": models[0]["name"],
                "models": models,
            }
            if rankedOn:
                # models and bestModel follow the live block; minDrawsForRanking stays the all-draws guard
                report["games"][game]["rankedOn"] = rankedOn
            if liveBlock:
                report["games"][game]["live"] = liveBlock
            if livenessBlock:
                report["games"][game]["liveness"] = livenessBlock
            multiCfg = multi_pick_config(game)
            if multiCfg:
                # the chance levels every multi-pick figure above is read against
                table = multi_pick_chance_table(multiCfg)
                report["games"][game]["multi_pick"] = {
                    "extra": multiCfg["extra"], "draw": multiCfg["draw"], "min_hits": multiCfg["min_hits"],
                    "grid_price": multiCfg["grid_price"], "per_extra_chance": table["per_extra"],
                    "chance": {str(size): {"expected_hits": round(c["expected_hits"], 4), "win": round(c["win"], 5), "grids": c["grids"], "price": c["price"]}
                               for size, c in table["per_size"].items()},
                    "rows_with_extras": sum(1 for m in models if m.get("multi_pick")),
                }

            # The forward record: the same per-row aggregates over the days
            # on or after the declared date, from the day table just built -
            # over the live record (27 Oct 2026: every game; until then the
            # market games' days predicted before their draw only, lottery
            # every stored row): a market day whose ticket was out before its
            # close (the back-built history the market games started with sits
            # after the declared date), a lottery row whose ticket stood at
            # the close. A lottery game whose liveness could not be judged
            # (or reads "unchecked") keeps every stored row here, as before.
            if since:
                sinceStats = {}
                liveSince = liveDays is not None or (judged is not None and judged["checked"] != "unchecked")
                for day in dayTable:
                    if not since_on_or_after(since, day["date"]):
                        continue
                    for name, row in (day["liveRows"] if liveSince else day["rows"]).items():
                        entry = sinceStats.setdefault(name, {"draws": 0, "hits_total": 0, "best_hits": 0,
                                                             "profit_total": 0.0, "bets": 0, "bets_by_day": []})
                        entry["draws"] += 1
                        entry["hits_total"] += row["hits"]
                        entry["best_hits"] = max(entry["best_hits"], row["hits"])
                        if row["bets"]:
                            entry["profit_total"] += row["profit"]
                            entry["bets"] += row["bets"]
                            entry["bets_by_day"].append(row.get("bet_list") or [])
                if sinceStats:
                    sinceModels = [{
                        "name": name,
                        "draws": entry["draws"],
                        "avg_hits": round(entry["hits_total"] / entry["draws"], 3),
                        "best_hits": entry["best_hits"],
                        "profit_total": round(entry["profit_total"], 2) if entry["bets"] else None,
                        "profit_per_bet": round(entry["profit_total"] / entry["bets"], 3) if entry["bets"] else None,
                        "profit_bound": self._profit_bound(entry["bets_by_day"]) if moneyRank else None,
                        "bets": entry["bets"],
                    } for name, entry in sinceStats.items()]
                    sinceMinDraws = min(10, max(m["draws"] for m in sinceModels))
                    sinceModels = variants_last(
                        sorted([m for m in sinceModels if m["draws"] >= sinceMinDraws], key=sortKey, reverse=True)
                        + sorted([m for m in sinceModels if m["draws"] < sinceMinDraws], key=sortKey, reverse=True))
                    report["games"][game]["since"] = {
                        "date": since["since"].isoformat(),
                        "label": since["label"],
                        "metric": metric,
                        "minDrawsForRanking": sinceMinDraws,
                        "bestModel": sinceModels[0]["name"],
                        "models": sinceModels,
                    }

            # Q0, the per-row chance test (src/RowChance.py, 27 Oct 2026): each row on its live draws - the live
            # record just built (liveRows: a lottery ticket saved before the sales close, a rewritten one as it stood
            # then; a market day out before its close) - against the exact fair-draw null (lottery) or its own tickets
            # shuffled within blocks of 7 live days (markets); Holm over the rows with minDrawsForRanking live draws;
            # the followed rows and their verdicts read from and kept in rowChance.json. Per model "chance", per game
            # "chance". A lottery game whose liveness could not be judged is not tested (no live record to test on);
            # one judged without git is tested and keeps nothing. A failure here costs these fields, never the report.
            if chanceFailure is None and game in RowChance.GAMES:
                started = datetime.now()
                try:
                    if liveDays is None and (judged is None or judged["checked"] == "unchecked"):
                        why = liveError or (judged or {}).get("error") or "no evidence"
                        gameChance, rowsChance, keep = RowChance.unchecked(game, f"liveness not checked: {why}"), {}, None
                    else:
                        chanceDays = [{"date": day["date"], "result": day["resultMains"],
                                       "live": {name: {"ticket": row["ticketMains"], "hits": row["hits"]} for name, row in day["liveRows"].items()}}
                                      for day in dayTable if day["date"] is not None and day["liveRows"] is not None]
                        persist = chanceStore is not None and (liveDays is not None or judged["checked"] == "stamp+git")
                        rowsChance, gameChance, keep = RowChance.game_chance(
                            game, chanceDays, [{"name": m["name"], "draws": m["draws"]} for m in models if not m.get("variant")],
                            max(minDraws, RowChance.MIN_DRAWS), chanceToday,
                            stored=(chanceStore or {}).get("games", {}).get(game), freeze=since["since"] if since else None, persist=persist)
                        if persist and keep is not None:
                            chanceStore["games"][game] = keep
                            chanceDirty = True
                        elif not persist:
                            # why nothing was kept: the page says so next to the tests
                            gameChance["stored"] = ("read only: liveness judged without git" if chanceStore is not None
                                                    else f"read only: {RowChance.FILE_NAME} could not be read")
                    for m in models:
                        if m["name"] in rowsChance:
                            m["chance"] = rowsChance[m["name"]]
                    report["games"][game]["chance"] = gameChance
                    print(f"row chance {game}: " + (gameChance["error"] if gameChance.get("error") else
                          f"{gameChance['family']} rows tested on live draws ({gameChance['method']}), {gameChance['under']} under "
                          f"{RowChance.ALPHA} (about {gameChance['expected']} by chance), {gameChance['holds']} hold, "
                          f"{gameChance['followed']} followed, {gameChance['confirmed']} confirmed, {gameChance['notConfirmed']} not "
                          f"({gameChance['stored']}, {(datetime.now() - started).total_seconds():.1f} s)"))
                except Exception as e:
                    for m in models:
                        m.pop("chance", None)
                    report["games"][game].pop("chance", None)
                    print(f"row chance {game}: the test failed ({e.__class__.__name__}: {e}) - no chance fields for this game")

            # Portfolio search over the established rows (roadmap item 2):
            # which SET of rows is worth playing together, with a control
            # against the multiple-comparisons effect (fair draws for a
            # lottery game since 21 Dec 2026, shuffled days for a market).
            try:
                report["games"][game]["combinations"] = self._build_combination_report(
                    game, dayTable, allDrawsOrder, hasPayout, minDraws, shuffles=combinationShuffles)
            except Exception as e:
                print(f"Combination report failed for {game}: {e}")

        # The followed rows and their verdicts (src/RowChance.py): written only when one changed, like the liveness file.
        if chanceDirty and chanceStore is not None:
            try:
                if RowChance.write_store(databaseDir, chanceStore):
                    print(f"row chance: {RowChance.FILE_NAME} updated")
            except Exception as e:
                print(f"row chance: {RowChance.FILE_NAME} could not be written ({e.__class__.__name__}: {e})")

        # The per-draw verdicts the admin draw pages and the users' history read (src/Liveness.write_detail): written
        # only when a verdict changed, so a rerun without a new draw leaves the file - and git - as it was.
        if livenessJudged:
            try:
                if Liveness.write_detail(databaseDir, livenessJudged, previous=livenessScan.previous):
                    print(f"liveness: {Liveness.DETAIL_FILE} updated")
            except Exception as e:
                print(f"liveness: {Liveness.DETAIL_FILE} could not be written ({e.__class__.__name__}: {e})")

        # ------------------------------------------------------------------
        # Phase-shift (lag) analysis: score each file's newPrediction not only
        # against the draw it was made for (lag 1) but against the K draws
        # after that. A model whose signal is real but time-shifted would
        # peak at some lag > 1; an aligned model peaks at lag 1; a model with
        # no temporal information shows a flat line across all lags (its hits
        # are draw-independent frequency structure). Uses the main ticket
        # only. Positional games are scored positionally - set intersection
        # is the wrong question for a game with repeated digits: Pick3 by
        # digit-in-right-place count, Joker+ by L + R (the leading/trailing
        # consecutive runs it pays on, see jokerplus_runs).
        #
        # Only the single best peak of this run is kept per model - the full
        # 30-column table was mostly noise, and one run's table says nothing
        # about whether a lag is real. Instead each run's peak is appended to
        # a persisted history (lagPeakHistory.json) keyed by game/model, so a
        # lag that keeps winning across runs (e.g. pick3 peaking near 30 on
        # run after run) becomes visible as a recurring peak, while a peak
        # that wanders every run is exposed as noise.
        # ------------------------------------------------------------------
        MAX_LAG = 30
        HISTORY_RUNS = 60  # keep roughly two months of daily runs per model
        # The nulls of the three watches below (src/WatchNulls.py, 2026-12-22): the phase-shift z among flat
        # profiles, the dated crossings of the autoencoder's watch, the fair-count tests of the randomness watch.
        try:
            from src import WatchNulls
        except ImportError:  # imported from within src/
            import WatchNulls

        historyPath = os.path.join(databaseDir, "lagPeakHistory.json")
        try:
            with open(historyPath, "r") as infile:
                peakHistory = json.load(infile)
        except Exception:
            peakHistory = {}

        # One-time self-migration: run entries persisted before the
        # mains/specials split measured POOLED hits (special columns and
        # lotto's bonus included), an incompatible metric - mixing them into
        # the consensus trails would poison every lag vote with numbers
        # counted under different rules. Entries carrying the "main_hits"
        # marker written below are the only comparable ones; everything else
        # is dropped.
        for gameHistory in peakHistory.values():
            for modelName in list(gameHistory.keys()):
                gameHistory[modelName] = [
                    r for r in gameHistory[modelName] if r.get("metric") == "main_hits"]
                if not gameHistory[modelName]:
                    del gameHistory[modelName]
        runDate = report["generatedAt"][:10]

        for game in list(report["games"].keys()):
            gameDir = os.path.join(databaseDir, game)
            isPositional = is_positional_game(game)
            isJokerplus = is_jokerplus(game)

            def dayHits(prediction, realResult):
                # Main columns only, both sides: a star/dream/viking (or lotto
                # bonus - or Joker+'s zodiac code) "hit" comes from a
                # different number range and would blur the lag signal the
                # analysis is hunting for.
                realMainCount, specialCount = self.main_special_split(game, realResult)
                mains, _ = self.split_ticket(prediction, realMainCount, specialCount)
                realMains = realResult[:realMainCount]
                if isJokerplus:
                    leftRun, rightRun = self.jokerplus_runs(mains, realMains)
                    return leftRun + rightRun
                if isPositional:
                    return sum(1 for p, r in zip(mains, realMains) if int(p) == int(r))
                return len(set(map(int, mains)) & set(map(int, realMains)))

            # Chronologically ordered (date, realResult, {model: mainTicket})
            days = []
            anomalyDays = []  # (date, the day's autoencoder anomalyWatch without its score series)
            for fileName in os.listdir(gameDir):
                if not fileName.endswith(".json"):
                    continue
                try:
                    fileDate = datetime.strptime(fileName.replace(".json", ""), "%Y-%m-%d")
                except ValueError:
                    continue
                try:
                    with open(os.path.join(gameDir, fileName), "r") as infile:
                        dayData = json.load(infile)
                except Exception:
                    continue
                tickets = {
                    model.get("name"): model["predictions"][0]
                    for model in (dayData.get("newPrediction") or [])
                    if model.get("name") and model.get("predictions") and model["predictions"][0]
                }
                days.append((fileDate, dayData.get("realResult") or [], tickets))
                if isinstance(dayData.get("anomalyWatch"), dict):
                    anomalyDays.append((fileDate, {k: v for k, v in dayData["anomalyWatch"].items() if k != "scores"}))
            days.sort(key=lambda d: d[0])

            lagStats = {}  # model -> lag -> [hits_total, count]
            for i, (_, _, tickets) in enumerate(days):
                for lag in range(1, MAX_LAG + 1):
                    j = i + lag - 1  # file i's newPrediction targets file i+1's draw = lag 1
                    if j + 1 > len(days) - 1:
                        break
                    realResult = days[j + 1][1]
                    if not realResult:
                        continue
                    for name, ticket in tickets.items():
                        perLag = lagStats.setdefault(name, {})
                        bucket = perLag.setdefault(lag, [0, 0])
                        bucket[0] += dayHits(ticket, realResult)
                        bucket[1] += 1

            lagAnalysis = {}
            gameHistory = peakHistory.setdefault(game, {})

            for name, perLag in lagStats.items():
                lags = []
                for lag in range(1, MAX_LAG + 1):
                    total, count = perLag.get(lag, (0, 0))
                    lags.append({"lag": lag, "avg_hits": round(total / count, 3) if count else None, "n": count})

                scored = [l for l in lags if l["avg_hits"] is not None and l["n"] >= 10]
                if not scored:
                    continue

                peak = max(scored, key=lambda l: l["avg_hits"])
                values = [l["avg_hits"] for l in scored]
                mean = sum(values) / len(values)
                variance = sum((v - mean) ** 2 for v in values) / len(values)
                std = variance ** 0.5
                # How far the peak sticks out of its own lag profile: the z of
                # the HIGHEST of the scored lags, so a flat profile (no timing
                # information) gives about 2 for 30 lags and 1.8 for 15,
                # whatever lag happens to win - not "about 1", as this comment
                # and the pages said until 2026-12-22. "z_quantile" is where
                # the z falls among flat profiles of as many lags
                # (WatchNulls.flat_peak, simulated once per lag count) and
                # "z_flat" their median; a shifted signal sits in the top
                # percent. An entry written before that date has neither.
                zScore = round((peak["avg_hits"] - mean) / std, 2) if std > 0 else None
                flat = WatchNulls.flat_peak(zScore, len(scored))

                thisRun = {
                    "run": runDate,
                    "lag": peak["lag"],
                    "avg_hits": peak["avg_hits"],
                    "n": peak["n"],
                    "z": zScore,
                    "lags": len(scored),
                    "z_flat": flat["flat"] if flat else None,
                    "z_quantile": flat["quantile"] if flat else None,
                    "profile_mean": round(mean, 3),
                    # Marks which counting rule produced this entry - the
                    # migration on load drops anything without it.
                    "metric": "main_hits",
                }

                # One entry per run date: a second run on the same day replaces
                # the first (it scored strictly more history) instead of
                # double-counting that day's vote.
                runs = [r for r in gameHistory.get(name, []) if r.get("run") != runDate]
                # Only record a run whose peak sample size differs from the
                # last recorded entry: consecutive daily runs re-scan 97-100%
                # identical history (measured over 5 runs), so an unchanged n
                # means the run added zero new draws for this model - counting
                # it as a fresh "vote" would certify stable noise as consensus.
                # The kept history carries each run's quantile and not the
                # two figures it follows from (the lag count and a flat
                # profile's median stay on the report's peak): 60 runs of
                # every row are stored twice, here and in the report
                # (2026-12-22).
                if not runs or runs[-1].get("n") != thisRun["n"]:
                    runs.append({k: v for k, v in thisRun.items() if k not in ("lags", "z_flat")})
                runs.sort(key=lambda r: r.get("run") or "")
                gameHistory[name] = runs[-HISTORY_RUNS:]

                lagCounts = {}
                for r in gameHistory[name]:
                    key = str(r.get("lag"))
                    lagCounts[key] = lagCounts.get(key, 0) + 1
                consensusLag, consensusRuns = max(
                    lagCounts.items(), key=lambda kv: (kv[1], -abs(int(kv[0]) - peak["lag"]))
                )

                lagAnalysis[name] = {
                    "peak": thisRun,
                    "history": gameHistory[name],
                    "runs": len(gameHistory[name]),
                    "lag_counts": lagCounts,
                    # The lag that has peaked most often across runs, and how
                    # many of the kept runs voted for it - that ratio, not any
                    # single run, is the evidence a shift is real.
                    "consensus_lag": int(consensusLag),
                    "consensus_runs": consensusRuns,
                    "best_lag": peak["lag"],
                }

            report["games"][game]["lagAnalysis"] = lagAnalysis

            # Autoencoder security layer (README "Unsupervised Anomaly
            # Detection"): surface the newest day's reconstruction-NLL watch.
            # Summary only - the full score series stays in that day's json.
            # Since 2026-12-22 (WatchNulls.anomaly_record) a rule-2 watch
            # also carries its calibrated thresholds and the dated record of
            # its crossings: each draw judged once, on the day it was the
            # newest, the count restarted where the history was re-cut. A
            # day file of the old rule (lowest z of the last 30 draws under
            # -3) gives date, latest_z, min_z_recent and alert as before.
            if anomalyDays:
                anomalyDays.sort(key=lambda d: d[0])
                try:
                    report["games"][game]["anomalyWatch"] = WatchNulls.anomaly_record(
                        [(d.strftime("%Y-%m-%d"), watch) for d, watch in anomalyDays])
                except Exception as e:
                    anomalyDate, watch = anomalyDays[-1]
                    report["games"][game]["anomalyWatch"] = {
                        "date": anomalyDate.strftime("%Y-%m-%d"), "latest_z": watch.get("latest_z"),
                        "min_z_recent": watch.get("min_z_recent"), "alert": bool(watch.get("alert"))}
                    print(f"anomaly watch {game}: the dated record failed ({e.__class__.__name__}: {e}) - the newest day only")

            # --------------------------------------------------------------
            # Randomness watch (README "Entropy & Divergence Analysis"): the
            # drawing process itself should be stationary and near-uniform.
            # Monitored per game over the scored history collected above:
            # - KL(recent window || full history): a drift in which numbers
            #   come up. Near 0 = stationary.
            # - KL(recent window || uniform) and normalized entropy: how far
            #   the recent process is from a fair draw. Entropy near 1 =
            #   healthy randomness; a sustained drop = structure appearing.
            # - a trend series (checkpoints every 10 draws) so the UI can
            #   show movement instead of a single point.
            # - per model: KL(predicted numbers || real numbers) over the
            #   same recent days - a model whose output distribution drifts
            #   far from the real process is betting on structure that is
            #   not there (or has found some).
            # Positional games (Pick3, Joker+) are scored per digit position
            # (10 classes each, positions = the game's main draw size) and
            # averaged - pooling positions would mask a single-position
            # anomaly.
            # All distributions use add-0.5 smoothing so unseen numbers do
            # not blow KL up to infinity on small windows.
            #
            # Since 2026-12-22 (second audit; src/WatchNulls.py) the figures
            # above are figures and no tripwire: "entropy under 0.95" and
            # "KL above 0.1" were the same for every game and out of reach
            # on the set games (a fair Lotto window sits 13 sd from 0.95).
            # What rings instead, under "tests", each on "false_alarm" of
            # the fair looks, for a lottery game:
            # - window_vs_fair: the window's counts against the fair
            #   expectation (per digit position on pick3 and Joker+);
            # - history_vs_fair: the game's whole training history of
            #   today's rules against it - the standing bias a comparison
            #   with the game's own history cannot see;
            # - window_vs_before: the window against the training history
            #   BEFORE it.
            # kl_vs_history is measured against that same base from this
            # date on ("base": 'training'; 'stored' = the stored draws before
            # the window when the training folder cannot be read; None and no
            # KL when fewer than 30 draws precede the window) - until then
            # the base was every stored draw, the window included (half of
            # Lotto's 116). The labels of a lottery game are its range, not
            # the numbers the stored draws happened to show. A market game
            # has no fair draw and its days hang together: figures only
            # ("no_test" says why). A failure here costs the tests, never
            # the figures.
            # --------------------------------------------------------------
            WINDOW = 60
            MIN_WINDOW = 30

            # Number of digit positions for a positional game (3 for Pick3,
            # 6 for Joker+ - its main count, the zodiac column excluded); 0
            # means pooled counting. Resolved from the first scored result
            # below once the days are known.
            positionCount = 0

            def drawDistributions(results):
                """List of per-position (positional games) or single pooled count dicts."""
                if positionCount:
                    dists = [{} for _ in range(positionCount)]
                    for res in results:
                        for pos, v in enumerate(res[:positionCount]):
                            dists[pos][int(v)] = dists[pos].get(int(v), 0) + 1
                    return dists
                dist = {}
                for res in results:
                    for v in res:
                        dist[int(v)] = dist.get(int(v), 0) + 1
                return [dist]

            def klAndEntropy(recentDists, baseDists, labelSets):
                """Mean over positions of (KL(recent||base), KL(recent||uniform),
                normalized entropy of recent). Add-0.5 smoothed."""
                kls, klUs, ents = [], [], []
                for recent, base, labels in zip(recentDists, baseDists, labelSets):
                    k = len(labels)
                    if k < 2:
                        continue
                    rTot = sum(recent.values()) + 0.5 * k
                    bTot = sum(base.values()) + 0.5 * k
                    kl = klU = ent = 0.0
                    for lbl in labels:
                        pr = (recent.get(lbl, 0) + 0.5) / rTot
                        pb = (base.get(lbl, 0) + 0.5) / bTot
                        kl += pr * math.log(pr / pb)
                        klU += pr * math.log(pr * k)
                        ent -= pr * math.log(pr)
                    kls.append(kl)
                    klUs.append(klU)
                    ents.append(ent / math.log(k))
                if not kls:
                    return None, None, None
                mean = lambda xs: sum(xs) / len(xs)
                return mean(kls), mean(klUs), mean(ents)

            # Main columns only for every distribution: the special columns
            # (and lotto's bonus) come from their own, smaller ranges, so
            # pooling them skews every KL/entropy figure and - for lotto -
            # leaked bonus values into a label set that should be the played
            # 1-45 mains. Pick3 passes through untouched (no special
            # columns); Joker+ keeps its six digits and drops the zodiac.
            def resultMains(res):
                realMainCount, _ = self.main_special_split(game, res)
                return [int(v) for v in res[:realMainCount]]

            def ticketMains(ticket, res):
                realMainCount, specialCount = self.main_special_split(game, res)
                mains, _ = self.split_ticket(ticket, realMainCount, specialCount)
                return [int(v) for v in mains]

            realDays = [(d, res) for d, res, _ in days if res]
            if len(realDays) >= MIN_WINDOW * 2:
                allResults = [resultMains(res) for _, res in realDays]
                if isPositional:
                    positionCount, _ = self.main_special_split(game, realDays[0][1])
                    labelSets = [sorted({int(res[pos]) for res in allResults if len(res) > pos})
                                 for pos in range(positionCount)]
                else:
                    labelSets = [sorted({int(v) for res in allResults for v in res})]

                # The game's fair draw (None for a market) and the dated
                # history the base is cut from: the training folder's draws
                # of today's rules, else the stored draws themselves.
                fairSpec = self._fair_draw_spec(game)
                countSpec = fairSpec
                if fairSpec is not None:
                    labelSets = [list(range(fairSpec[1], fairSpec[2] + 1)) for _ in labelSets]
                elif isPositional and positionCount and all(labelSets):
                    countSpec = ("market", min(min(s) for s in labelSets), max(max(s) for s in labelSets), positionCount)
                tally, baseSource = None, None
                if countSpec is not None:
                    try:
                        trainingFolder = os.path.join(os.path.dirname(os.path.abspath(databaseDir)), "trainingData", game)
                        dated = WatchNulls.read_history(trainingFolder, countSpec[3], self.era_start(trainingFolder))
                        if dated:
                            tally, baseSource = WatchNulls.Tally(dated, countSpec), "training"
                        if tally is None or tally.before(realDays[-WINDOW][0]) < WatchNulls.MIN_BASE:
                            tally, baseSource = WatchNulls.Tally([(d, resultMains(res)) for d, res in realDays], countSpec), "stored"
                    except Exception as e:
                        tally, baseSource = None, None
                        print(f"randomness watch {game}: no base ({e.__class__.__name__}: {e})")

                def baseBefore(firstDay):
                    """(counts, draws) of the history dated before the window's first day; None under MIN_BASE draws."""
                    if tally is None:
                        return None
                    held = tally.before(firstDay)
                    return tally.counts(0, held) if held >= WatchNulls.MIN_BASE else None

                def windowFigures(end):
                    """KL against the draws before the window, KL against uniform, entropy, and the window's base."""
                    windowDists = drawDistributions(allResults[end - WINDOW:end])
                    base = baseBefore(realDays[end - WINDOW][0])
                    wKl, wKlU, wEnt = klAndEntropy(
                        windowDists, WatchNulls.as_dists(base[0], countSpec) if base else windowDists, labelSets)
                    return (wKl if base else None), wKlU, wEnt, base

                def fairTests(end, base, whole=False):
                    """The fair-count tests of the window ending at `end` (WatchNulls); with whole, the history's too."""
                    windowCounts, windowDraws, _ = WatchNulls.counts_of(allResults[end - WINDOW:end], fairSpec)
                    found = {"window_vs_fair": WatchNulls.fair_test(windowCounts, windowDraws, fairSpec)}
                    if whole:
                        found["window_vs_before"] = (WatchNulls.drift_test(windowCounts, windowDraws, base[0], base[1], fairSpec)
                                                     if base else None)
                        found["history_vs_fair"] = None
                        if tally is not None:
                            # every draw of the history up to the window's last day, the window included
                            held = tally.before(realDays[end - 1][0] + relativedelta(days=1))
                            history = WatchNulls.fair_test(*tally.counts(0, held), fairSpec) if held else None
                            if history:
                                history.update({"source": baseSource, "from": tally.dates[0].strftime("%Y-%m-%d"),
                                                "skipped": tally.skipped})
                            found["history_vs_fair"] = history
                    return found

                rounded = lambda value: round(value, 4) if value is not None else None
                kl, klU, ent, base = windowFigures(len(allResults))
                tests, noTest = None, None
                if fairSpec is None:
                    noTest = "no fair draw: a market's bins are cut from its own returns" if is_market_game(game) else "no fair-draw rule for this game"
                else:
                    try:
                        tests = fairTests(len(allResults), base, whole=True)
                        rings = [key for key, t in tests.items() if t and t.get("p") is not None and t["p"] < WatchNulls.FALSE_ALARM]
                        if rings:
                            print(f"randomness watch {game}: " + ", ".join(f"{key} p={tests[key]['p']}" for key in rings)
                                  + f" (each rings on {WatchNulls.FALSE_ALARM:.0%} of fair looks)")
                    except Exception as e:
                        tests, noTest = None, f"the tests failed ({e.__class__.__name__}: {e})"
                        print(f"randomness watch {game}: {noTest}")

                # Trend: same stats for windows ending 10, 20, ... draws ago,
                # up to 12 checkpoints, oldest first; "p_fair" is that
                # window's own test against the fair expectation.
                trend = []
                for back in range(110, -1, -10):
                    end = len(allResults) - back
                    if end < WINDOW:
                        continue
                    tKl, tKlU, tEnt, tBase = windowFigures(end)
                    point = {
                        "end_date": realDays[end - 1][0].strftime("%Y-%m-%d"),
                        "kl_vs_history": rounded(tKl),
                        "kl_vs_uniform": rounded(tKlU),
                        "entropy_norm": rounded(tEnt),
                    }
                    if tests is not None:
                        try:
                            point["p_fair"] = (fairTests(end, tBase)["window_vs_fair"] or {}).get("p")
                        except Exception:
                            point["p_fair"] = None
                    trend.append(point)

                # Per model: predicted-number distribution over the recent
                # days it actually predicted, against the real draws of those
                # same days.
                modelKl = {}
                recentDays = [d for d in days if d[1]][-WINDOW:]
                for _, res, tickets in recentDays:
                    resMains = resultMains(res)
                    for modelName, ticket in tickets.items():
                        entry = modelKl.setdefault(modelName, {"pred": [], "real": []})
                        entry["pred"].append(ticketMains(ticket, res))
                        entry["real"].append(resMains)
                perModel = {}
                for modelName, entry in modelKl.items():
                    if len(entry["pred"]) < MIN_WINDOW:
                        continue
                    mKl, _, _ = klAndEntropy(drawDistributions(entry["pred"]),
                                             drawDistributions(entry["real"]), labelSets)
                    if mKl is not None:
                        perModel[modelName] = round(mKl, 4)

                report["games"][game]["randomnessWatch"] = {
                    "window": WINDOW,
                    "draws_total": len(allResults),
                    "kl_vs_history": round(kl, 4) if kl is not None else None,
                    "kl_vs_uniform": round(klU, 4) if klU is not None else None,
                    "entropy_norm": round(ent, 4) if ent is not None else None,
                    # what kl_vs_history is measured against, and the tests that ring (2026-12-22)
                    "base": baseSource if base else None,
                    "base_draws": int(base[1]) if base else None,
                    "false_alarm": WatchNulls.FALSE_ALARM if tests is not None else None,
                    "tests": tests,
                    "no_test": noTest,
                    "trend": trend,
                    "model_kl_vs_real": perModel,
                }
            elif self._fair_draw_spec(game) is not None:
                # Fewer stored draws than a window (2026-12-22): there is no
                # window to test and no figure to show, but the game's whole
                # training history of today's rules is there - a bias that is
                # always there does not wait for 60 day files (Viking Lotto:
                # one draw a week). history_vs_fair alone, the window's two
                # tests None, "window" None.
                try:
                    fairSpec = self._fair_draw_spec(game)
                    trainingFolder = os.path.join(os.path.dirname(os.path.abspath(databaseDir)), "trainingData", game)
                    dated = WatchNulls.read_history(trainingFolder, fairSpec[3], self.era_start(trainingFolder))
                    tally = WatchNulls.Tally(dated, fairSpec) if dated else None
                    history = WatchNulls.fair_test(*tally.counts(0, tally.draws), fairSpec) if tally is not None and tally.draws else None
                    if history:
                        history.update({"source": "training", "from": tally.dates[0].strftime("%Y-%m-%d"), "skipped": tally.skipped})
                        if history.get("p") is not None and history["p"] < WatchNulls.FALSE_ALARM:
                            print(f"randomness watch {game}: history_vs_fair p={history['p']}"
                                  f" (rings on {WatchNulls.FALSE_ALARM:.0%} of fair looks)")
                        report["games"][game]["randomnessWatch"] = {
                            "window": None,
                            "draws_total": len(realDays),
                            "kl_vs_history": None,
                            "kl_vs_uniform": None,
                            "entropy_norm": None,
                            "base": None,
                            "base_draws": None,
                            "false_alarm": WatchNulls.FALSE_ALARM,
                            "tests": {"window_vs_fair": None, "window_vs_before": None, "history_vs_fair": history},
                            "no_test": None,
                            "trend": [],
                            "model_kl_vs_real": {},
                        }
                except Exception as e:
                    print(f"randomness watch {game}: no history test ({e.__class__.__name__}: {e})")

        try:
            with open(historyPath, "w") as outfile:
                json.dump(peakHistory, outfile, indent=2)
        except Exception as e:
            print(f"Failed to write lag peak history to {historyPath}: {e}")

        outputPath = os.path.join(databaseDir, outputFileName)
        with open(outputPath, "w") as outfile:
            json.dump(report, outfile, indent=2)
        print(f"Model performance report written to {outputPath}")
        return report

    def build_vote_ensemble_predictions(self, rows, main_count, special_count, model_scores=None,
                                        keno_subset_sizes=(), subset_mode="softmax", subset_temperature=0.5,
                                        row_ranks=None):
        """
        The one vote-ensemble recipe shared by the served `WeightedEnsemble
        Model` / `SubsetEnsemble Model` rows (Predictor.py) and the subset
        tuner (HyperoptEnsemble.py), so a tuned subset is scored exactly the
        way it will later be played: the weighted vote over the given rows
        (count_vote_scores - mains and special columns voted separately),
        top-main_count numbers as the ticket, the special column(s) appended
        from their own vote, and for Keno the playable sub-selections sliced
        from the same main vote with generate_subset_from_scores.

        row_ranks ({row name: {number: rank share}}, src/VoteRows.vote_ranks;
        decided 2026-12-22): a row named there votes with its own ranking of
        the whole range instead of its ticket's membership - see
        count_vote_scores. None, or a row without an entry: membership, the
        vote until that day.

        rows: prediction entries ({"name", "predictions"}) that take part in
        the vote. Returns [main_ticket, *keno_subsets] or None when no ticket
        can be built (no rows, too few distinct numbers for a full ticket).
        """
        rows = [row for row in (rows or []) if row.get("predictions") and row["predictions"][0]]
        if not rows or main_count <= 0:
            return None

        main_frequencies, special_frequencies = self.count_vote_scores(
            {"newPrediction": rows}, main_count, model_scores=model_scores, row_ranks=row_ranks)

        main_ticket = self.build_weighted_ensemble_prediction(main_frequencies, main_count)
        if not main_ticket:
            return None
        ticket_numbers = main_ticket["predictions"][0]

        predictions = [ticket_numbers] + [
            self.generate_subset_from_scores(
                main_frequencies, ticket_numbers, subset_size,
                mode=subset_mode, temperature=subset_temperature)
            for subset_size in (keno_subset_sizes or [])
        ]

        if special_count > 0:
            special_ticket = self.build_weighted_ensemble_prediction(special_frequencies, special_count)
            if not special_ticket:
                return None
            predictions[0] = ticket_numbers + special_ticket["predictions"][0]

        return predictions

    def count_position_votes(self, rows, slot_count, model_scores=None):
        """
        Per-slot weighted vote for the positional games (pick3, Joker+):
        returns slot_count dicts {value: weighted votes}, one per drawn
        position, built from each row's main ticket (predictions[0]) - the
        digit a model put in slot k votes for that digit in slot k only, so
        exact order and repeated digits (28% of pick3 draws, 86% of Joker+
        draws) can be expressed. Weights are the pooled vote's
        (_build_model_weight_lookup: modelScores min-max mapped to [1, 2],
        unscored rows 1). A ticket shorter than slot_count votes only for the
        slots it has; Joker+ tickets carry the zodiac code as slot 7, which
        is voted like any other slot. The pooled counters stay untouched -
        Keno subset generation and its tuning depend on them - this is new
        code beside them (README roadmap item 7).
        """
        weight_for = self._build_model_weight_lookup(model_scores or {})
        votes = [dict() for _ in range(slot_count)]
        for row in rows or []:
            predictions = row.get("predictions") or []
            if not predictions or not predictions[0]:
                continue
            weight = weight_for(row.get("name"))
            for slot, value in enumerate(predictions[0][:slot_count]):
                # A non-integral value is not a digit and casts no vote: a
                # few stored Markov pick3 tickets leaked probabilities
                # (0.16...), and int() would silently turn those into a vote
                # for 0 - which then also wins every tie.
                try:
                    number = float(value)
                except (TypeError, ValueError):
                    continue
                if not number.is_integer():
                    continue
                value = int(number)
                votes[slot][value] = votes[slot].get(value, 0.0) + weight
        return votes

    def build_positional_vote_predictions(self, rows, slot_count, model_scores=None, game=None, shares=None):
        """
        The per-slot vote as a ticket: for every slot the value with the most
        weighted votes, ties to the lowest value (the rule the positional
        meta-learner uses), in drawn order, duplicates across slots allowed.
        On a market game (is_market_game(game)) a tie goes to the tied bin
        nearest the middle of the bin range, then the lower one (25 Oct 2026):
        the lowest bin is the most bearish call, so the old rule pushed every
        tied slot towards "no long" - a direction no member gave. Ties are
        common there: the unscored market rows all weigh 1.0, and the
        tie-break alone decided 42 of 70 crypto SubsetEnsemble slots.
        shares ({row name: factor}, missing = 1.0) scales a row's weight:
        XGBoost and LightGBM vote with half each on the markets
        (src/VoteRows.positional_vote, which every vote row goes through).
        Returns {"ticket": [...], "confidence": [winning vote share per
        slot], "frequency": [{value: votes} per slot]}, or None when no row
        could vote for some slot.
        """
        if shares and any(float(share) != 1.0 for share in shares.values()):
            # count_position_votes weighs every row in full: count each row on its own, scaled by its share
            votes = [dict() for _ in range(slot_count)]
            for row in rows or []:
                share = float(shares.get(row.get("name"), 1.0))
                for slot, counted in zip(votes, self.count_position_votes([row], slot_count, model_scores=model_scores)):
                    for value, weight in counted.items():
                        slot[value] = slot.get(value, 0.0) + share * weight
        else:
            votes = self.count_position_votes(rows, slot_count, model_scores=model_scores)
        middle = (MARKET_BINS - 1) / 2.0 if is_market_game(game) else None
        ticket, confidence = [], []
        for slot in votes:
            if not slot:
                return None
            best = min(slot, key=lambda value: (-slot[value], abs(value - middle) if middle is not None else 0, value))
            total = sum(slot.values())
            ticket.append(int(best))
            confidence.append(round(slot[best] / total, 3) if total else 0.0)
        return {
            "ticket": ticket,
            "confidence": confidence,
            "frequency": [{int(k): round(float(v), 4) for k, v in sorted(slot.items())} for slot in votes],
        }

    def _keno_profit_lookup(self):
        """
        {played: [net profit for 0..played matches]} for the playable 5-10
        number Keno tickets, probed from keno_ticket_profit itself with
        synthetic tickets - so the vectorized fair-draw control in
        _build_combination_report never carries a second copy of the payout
        table that could drift from the scalar function.
        """
        reference = list(range(1, 21))
        lookup = {}
        for played in range(5, 11):
            values = []
            for matches in range(0, played + 1):
                ticket = reference[:matches] + list(range(21, 21 + played - matches))
                values.append(float(self.keno_ticket_profit(ticket, reference)))
            lookup[played] = np.array(values)
        return lookup

    def _jokerplus_profit_lookup(self):
        """
        [left run, right run, sign matched] -> net profit of one Joker+
        ticket, probed from jokerplus_ticket_profit itself (21 Dec 2026, for
        the fair-draw control): a ticket of zeros against a result whose
        matching positions are 0 and the others 1, so the vectorized control
        never carries a second copy of the Joker+ payout table. A run pair
        that cannot occur (left + right > 5 below a full match) stays NaN,
        which the control's check on the real draws would catch.
        """
        lookup = np.full((7, 7, 2), np.nan)
        ticket = [0] * 6 + [0]
        for left in range(7):
            for right in range(7):
                if (left == 6 and right != 0) or (left < 6 and left + right > 5):
                    continue
                digits = [0 if (i < left or i >= 6 - right) else 1 for i in range(6)]
                for sign in (0, 1):
                    lookup[left, right, sign] = float(self.jokerplus_ticket_profit(ticket, digits + [0 if sign else 1]))
        return lookup

    @staticmethod
    def _fair_draw_spec(game):
        """
        (kind, lowest, highest, numbers drawn) of a lottery game's fair draw:
        src/RowChance.GAMES (whose self-check holds it to
        HyperoptStatistics.GAME_CONFIG), the exact folder name first, else the
        longest name inside it (vikinglotto is never lotto). None for a market
        game, which has no fair draw, and for a game the table does not know.
        """
        try:
            from src import RowChance
        except ImportError:  # imported from within src/
            import RowChance
        text = str(game or "").lower()
        spec = RowChance.GAMES.get(text)
        if spec is None:
            spec = next((RowChance.GAMES[name] for name in sorted(RowChance.GAMES, key=len, reverse=True) if name in text), None)
        if spec is None or spec[0] == "market":
            return None
        return spec

    def _combination_fair_scores(self, game, days, rowIndex, hasPayout, valid):
        """
        The fair-draw control of the combination search (21 Dec 2026), for a
        lottery game: (real, draw, score).

        - draw(rng): one fresh result per scored day under the game's own
          rules and nothing else - the main numbers without replacement from
          the game's range (as many as that day's real result had), pick3's
          and Joker+'s digits uniform and independent, Joker+'s sign uniform
          over Helpers.SPECIAL_UNIQUE_LABELS - the rule
          src/ControlHistories.synthetic_row draws by, vectorized over the
          days. The specials of the other games are not drawn: the search
          scores their main hits only.
        - score(results): the (rows x days) value matrix the search would see
          with every stored ticket scored against `results`: main hits, or
          for the payout games net profit (Keno by (played, matches),
          Joker+ by (left run, right run, sign) - both probed from the scalar
          payout functions - and Pick3 by pick3_ticket_profit itself against
          all 1000 outcomes, once per distinct ticket).
        - real: the real results in the same form; score(real) must
          reproduce the observed matrix, checked by the caller.

        Why not the real results shuffled across days (the control until
        21 Dec 2026): a shuffle keeps every draw in the record, so a row that
        keeps playing numbers the drum favours scores the same under every
        shuffle - that control could see timing only, never the one edge a
        lottery could have (src/RowChance.py rejected a permutation null for
        the same reason). None when the game has no fair-draw rule.
        """
        spec = self._fair_draw_spec(game)
        if spec is None:
            return None
        kind, low, high, _ = spec
        R, D = valid.shape
        cells = [(rowIndex[name], d, row) for d, day in enumerate(days) for name, row in day["rows"].items()
                 if name in rowIndex and valid[rowIndex[name], d]]
        if not cells:
            return None
        rIdx = np.array([r for r, _, _ in cells])
        dIdx = np.array([d for _, d, _ in cells])

        if kind == "pick3":
            # pick3_ticket_profit itself against every outcome 000-999, once per distinct ticket
            uniqueTickets = {}
            ticketOf = np.zeros((R, D), dtype=int)
            for r, d, row in cells:
                ticketOf[r, d] = uniqueTickets.setdefault(tuple(int(v) for v in row["mainTicket"]), len(uniqueTickets))
            outcomes = [[o // 100, (o // 10) % 10, o % 10] for o in range(1000)]
            table = np.zeros((len(uniqueTickets), 1001))     # column 1000: no valid result, scores 0
            for key, t in uniqueTickets.items():
                ticket = list(key)
                table[t, :1000] = [self.pick3_ticket_profit(ticket, outcome) or 0.0 for outcome in outcomes]

            def outcome_of(result):
                digits = [int(v) for v in result]
                return digits[0] * 100 + digits[1] * 10 + digits[2] if len(digits) == 3 and all(0 <= v <= 9 for v in digits) else 1000

            real = np.array([outcome_of(day["realResult"]) for day in days])

            def draw(rng):
                return rng.integers(0, 1000, size=D)

            def score(results):
                return np.where(valid, table[ticketOf, results[None, :]], 0.0)
            return real, draw, score

        if kind == "joker":
            lookup = self._jokerplus_profit_lookup()
            signs = np.asarray(self.SPECIAL_UNIQUE_LABELS["jokerplus"], dtype=int)
            ticketDigits = np.array([[int(v) for v in row["mainTicket"][:6]] for _, _, row in cells])
            ticketSign = np.array([self._zodiac_code_or_none(row["mainTicket"][6]) if len(row["mainTicket"]) > 6 else None
                                   for _, _, row in cells], dtype=object)
            ticketSign = np.array([-1 if s is None else int(s) for s in ticketSign])
            realDigits = np.full((D, 6), -1)
            realSign = np.full(D, -2)               # never equal to a ticket's -1 (no sign)
            for d, day in enumerate(days):
                result = day["realResult"]
                if len(result) in (6, 7):
                    realDigits[d] = [int(v) for v in result[:6]]
                    if len(result) == 7:
                        sign = self._zodiac_code_or_none(result[6])
                        realSign[d] = -2 if sign is None else int(sign)
            real = (realDigits, realSign)

            def draw(rng):
                return rng.integers(low, high + 1, size=(D, 6)), rng.choice(signs, size=D)

            def score(results):
                digits, sign = results
                match = ticketDigits == digits[dIdx]
                left = np.cumprod(match, axis=1).sum(axis=1)
                right = np.cumprod(match[:, ::-1], axis=1).sum(axis=1)
                right = np.where(left == 6, 0, right)
                vals = lookup[left, right, (ticketSign == sign[dIdx]).astype(int)]
                scored = np.zeros((R, D))
                scored[rIdx, dIdx] = vals
                return scored
            return real, draw, score

        # The set games (lotto, EuroMillions, EuroDreams, Vikinglotto, Keno): a ticket's numbers as column indexes
        # into a drawn/not-drawn table, padded with an always-empty column; Keno plays its 5-10 number subsets.
        tickets, tRows, tDays, played = [], [], [], []
        for r, d, row in cells:
            for ticket in (row["playable"] if hasPayout else [row["mains"]]):
                tickets.append(sorted({int(v) for v in ticket}))
                tRows.append(r)
                tDays.append(d)
                played.append(len(ticket))
        if not tickets:
            return None
        width = max([high] + [max(t) for t in tickets if t] + [max(day["resultMains"]) for day in days if day["resultMains"]]) + 1
        index = np.full((len(tickets), max(len(t) for t in tickets) or 1), width)
        for i, t in enumerate(tickets):
            index[i, :len(t)] = t
        tRows, tDays, played = np.array(tRows), np.array(tDays), np.array(played)
        drawnPerDay = np.array([len(day["resultMains"]) for day in days])
        span = high - low + 1
        real = np.zeros((D, width + 1), dtype=bool)
        for d, day in enumerate(days):
            real[d, day["resultMains"]] = True
        payout = self._keno_profit_lookup() if hasPayout else None

        def draw(rng):
            # a uniformly random subset of drawnPerDay[d] numbers per day: the ranks of iid uniform keys
            ranks = rng.random((D, span)).argsort(axis=1).argsort(axis=1)
            results = np.zeros((D, width + 1), dtype=bool)
            results[:, low:high + 1] = ranks < drawnPerDay[:, None]
            return results

        def score(results):
            matches = results[tDays[:, None], index].sum(axis=1)
            if payout is not None:
                vals = np.zeros(len(matches))
                for size, values in payout.items():
                    sel = played == size
                    if sel.any():
                        vals[sel] = values[np.clip(matches[sel], 0, size)]
            else:
                vals = matches.astype(float)
            scored = np.zeros((R, D))
            np.add.at(scored, (tRows, tDays), vals)
            return scored
        return real, draw, score

    def _combination_cross_scores(self, game, days, rowIndex, hasPayout, valid, value, betCount):
        """
        Builds `score_under(perm)` for a MARKET game's shuffled control (the
        lottery games are held to fair draws since 21 Dec 2026,
        _combination_fair_scores): the (rows x days) value/bet matrices the
        portfolio search would see if day d's tickets were scored against the
        real result of day perm[d]. A market has no fair draw - its bins are
        expanding-window deciles and a stretch's bin mix is not uniform - so
        the days' own outcomes, reordered, are its null: bins a stretch
        favours are not skill (src/RowChance.py holds the market rows to the
        same kind of null). Every ticket-vs-result score is computed once up
        front (slot equality), so each shuffle is an index lookup. The
        identity permutation must reproduce the observed matrices - checked
        by the caller. None for a lottery game or when no ticket fits.
        """
        if not is_market_game(game):
            return None
        R, D = valid.shape
        # The market games' currency is the bin in the right slot, so the
        # cross table is slot equality, never a one-hot intersection - the
        # observed per-row hits were counted the same way, and the caller's
        # identity check holds only when this agrees.
        slots = max((len(day["resultMains"]) for day in days), default=0)
        resultDigits = np.full((D, max(slots, 1)), -1, dtype=int)
        for d, day in enumerate(days):
            mains = list(day["resultMains"])
            if len(mains) == slots:
                resultDigits[d, :] = mains
        ticketRows, rIdx, dIdx = [], [], []
        for d, day in enumerate(days):
            for name, row in day["rows"].items():
                r = rowIndex.get(name)
                if r is None or not valid[r, d]:
                    continue
                ticket = [int(v) for v in row["mains"]]
                if len(ticket) != slots:
                    continue
                ticketRows.append(ticket)
                rIdx.append(r)
                dIdx.append(d)
        if not ticketRows:
            return None
        ticketMatrix = np.array(ticketRows, dtype=int)
        rIdx, dIdx = np.array(rIdx), np.array(dIdx)
        # cross[t, e] = slots of ticket t equal to the real result of day e
        cross = (ticketMatrix[:, None, :] == resultDigits[None, :, :]).sum(axis=2).astype(float)
        ticketIds = np.arange(len(rIdx))

        def score_under(perm):
            vals = cross[ticketIds, perm[dIdx]]
            permuted = np.zeros((R, D))
            np.add.at(permuted, (rIdx, dIdx), vals)
            return permuted, betCount
        return score_under

    def _build_combination_report(self, game, dayTable, models, hasPayout, minDraws,
                                  shuffles=100, topN=10, maxRows=32, seed=20260914):
        """
        Roadmap item 2, "portfolio of rows": which SET of tracked rows is
        worth playing together. Every pair and triple of the established rows
        (draws >= minDraws, and a real stake for the payout games) is scored
        on the draws all of its members were scored on:

        - payout games (keno/pick3/jokerplus): `profit_per_draw`, the net
          result of playing every member's tickets each draw. Profit is
          additive, so a set only beats its best member when at least two
          rows are positive on the shared draws - `beatsBestSingle` says
          whether that is the case. A greedy build-up beyond the best triple
          adds rows while profit per draw keeps improving. (Profit per BET,
          the single-row metric, is a stake-weighted mean of the members and
          therefore can never beat the best member - it is reported, not
          ranked on.)
        - hit-scored games: `avg_best_hits`, the average over shared draws of
          the best line held that draw - the quantity a player with several
          lines cares about, and the one that rewards rows whose good days
          do NOT coincide. It grows with every extra line, so pairs and
          triples are ranked within their size and no greedy build-up is run.

        Multiple comparisons: with ~20 rows there are ~1500 combinations, so
        a "best" one always exists by luck. `evaluated` is the number of
        combinations scored and `control` re-runs the identical search
        `shuffles` times (the replicate count; the name is kept for the
        callers) and reports where the observed best sits in that
        best-by-luck distribution (`p_value` = share of replicates that did
        at least as well, with +1 smoothing; `null` says against what):
        - lottery games, "fair" (21 Dec 2026): every stored ticket scored
          against a fresh fair draw per day under the game's rules
          (_combination_fair_scores). A p-value that is not small means no
          edge over a fair draw - neither timing nor numbers that come up
          more often; the card shows the winner of a lottery among
          combinations. Until 21 Dec 2026 the real results were permuted
          across days instead, which keeps every draw in the record and so
          could see timing only: a row playing the numbers the drum favours
          read as luck (a 1-6 row against draws favouring 1-6 two to one:
          p 0.56).
        - market games, "shuffled": the real outcomes permuted across days
          (_combination_cross_scores) - a market has no fair draw, and the
          bins a stretch favours are not skill.
        """
        metric = "profit_per_draw" if hasPayout else "avg_best_hits"
        base = {
            "metric": metric,
            "minDrawsForRanking": minDraws,
            "candidateRows": [],
            "evaluated": 0,
            "best": None,
            "ranking": [],
            "bestSingle": None,
            "beatsBestSingle": None,
            "control": None,
        }

        established = [m for m in models if m["draws"] >= minDraws and (m["bets"] > 0 if hasPayout else True)
                       and not _variant_row(m.get("name")) and not _council_row(m.get("name"))]
        # `models` is ranked best-first, so the cap keeps the strongest rows.
        established = established[:maxRows]
        names = sorted(m["name"] for m in established)
        base["candidateRows"] = names
        if len(names) < 2 or not dayTable:
            base["note"] = "fewer than two established rows"
            return base

        days = sorted(dayTable, key=lambda d: (d["date"] is None, d["date"] or datetime.min, d["file"]))
        R, D = len(names), len(days)
        rowIndex = {name: i for i, name in enumerate(names)}
        valid = np.zeros((R, D), dtype=bool)
        value = np.zeros((R, D))      # profit (payout games) or main hits
        hitsM = np.zeros((R, D))      # main hits, for the descriptive columns
        betCount = np.zeros((R, D))
        for d, day in enumerate(days):
            for name, row in day["rows"].items():
                r = rowIndex.get(name)
                if r is None:
                    continue
                if hasPayout:
                    if row["bets"] <= 0:
                        continue  # no playable ticket that day (e.g. a Keno row without subsets)
                    value[r, d] = row["profit"]
                    betCount[r, d] = row["bets"]
                else:
                    value[r, d] = row["hits"]
                hitsM[r, d] = row["hits"]
                valid[r, d] = True

        V = valid.astype(float)

        def evaluate_all(val, bets):
            """All pairs and triples at once: [(metric, members, how, shared, total, bets)]."""
            VV = val * V
            BB = bets * V
            found = []
            shared2 = V @ V.T
            with np.errstate(divide="ignore", invalid="ignore"):
                if hasPayout:
                    tot2 = VV @ V.T + V @ VV.T
                    bet2 = BB @ V.T + V @ BB.T
                    met2 = tot2 / shared2
                else:
                    mask2 = V[:, None, :] * V[None, :, :]
                    tot2 = VV @ V.T + V @ VV.T
                    bet2 = 2 * shared2
                    met2 = (np.maximum(VV[:, None, :], VV[None, :, :]) * mask2).sum(-1) / shared2
            for a in range(R):
                for b in range(a + 1, R):
                    if shared2[a, b] >= minDraws:
                        found.append((float(met2[a, b]), (a, b), "pair", int(shared2[a, b]),
                                      float(tot2[a, b]), float(bet2[a, b])))
            for a in range(R):
                Va = V[a]
                VbA = V * Va                      # rows masked by a's scored days
                shared3 = VbA @ V.T               # [b, c] -> days where a, b, c all scored
                with np.errstate(divide="ignore", invalid="ignore"):
                    if hasPayout:
                        tot3 = (V * (VV[a] * Va)) @ V.T + (VV * Va) @ V.T + VbA @ VV.T
                        bet3 = (V * (BB[a] * Va)) @ V.T + (BB * Va) @ V.T + VbA @ BB.T
                        met3 = tot3 / shared3
                    else:
                        mask3 = Va[None, None, :] * V[:, None, :] * V[None, :, :]
                        tot3 = (V * (VV[a] * Va)) @ V.T + (VV * Va) @ V.T + VbA @ VV.T
                        bet3 = 3 * shared3
                        best3 = np.maximum(np.maximum(VV[a][None, None, :], VV[:, None, :]), VV[None, :, :])
                        met3 = (best3 * mask3).sum(-1) / shared3
                for b in range(a + 1, R):
                    for c in range(b + 1, R):
                        if shared3[b, c] >= minDraws:
                            found.append((float(met3[b, c]), (a, b, c), "triple", int(shared3[b, c]),
                                          float(tot3[b, c]), float(bet3[b, c])))
            return found

        def metric_of(members, val):
            mask = valid[list(members)].all(0)
            shared = int(mask.sum())
            if shared < minDraws:
                return None
            sub = val[list(members)][:, mask]
            if hasPayout:
                return float(sub.sum() / shared)
            return float(sub.max(0).mean())

        def greedy(val, bets, start):
            """Adds rows to `start` while profit per draw improves (payout games)."""
            members = list(start)
            current = metric_of(members, val)
            tries = 0
            while current is not None:
                bestAdd = None
                for r in range(R):
                    if r in members:
                        continue
                    tries += 1
                    m = metric_of(members + [r], val)
                    if m is not None and (bestAdd is None or m > bestAdd[0]):
                        bestAdd = (m, r)
                if bestAdd is None or bestAdd[0] <= current:
                    break
                members.append(bestAdd[1])
                current = bestAdd[0]
            return sorted(members), current, tries

        def headline(found, val, bets):
            """(best metric, candidates incl. greedy, evaluated) of one search run."""
            evaluated = len(found)
            candidates = list(found)
            if hasPayout:
                triples = [c for c in candidates if c[2] == "triple"]
                if triples:
                    startMembers = max(triples, key=lambda c: c[0])[1]
                    gMembers, gMetric, tries = greedy(val, bets, startMembers)
                    evaluated += tries
                    if gMetric is not None and len(gMembers) > 3:
                        mask = valid[gMembers].all(0)
                        candidates.append((gMetric, tuple(gMembers), "greedy", int(mask.sum()),
                                           float(val[gMembers][:, mask].sum()), float(bets[gMembers][:, mask].sum())))
                best = max((c[0] for c in candidates), default=None)
            else:
                best = max((c[0] for c in candidates if c[2] == "pair"), default=None)
            return best, candidates, evaluated

        def describe(candidate):
            metricValue, members, how = candidate[0], list(candidate[1]), candidate[2]
            mask = valid[members].all(0)
            shared = int(mask.sum())
            sub = value[members][:, mask]
            hitsSub = hitsM[members][:, mask]
            entry = {"members": [names[i] for i in members], "size": len(members), "how": how, "draws": shared}
            if hasPayout:
                bets = float(betCount[members][:, mask].sum())
                total = float(sub.sum())
                daily = sub.sum(0)
                entry.update({
                    "profit_total": round(total, 2),
                    "bets": int(bets),
                    "profit_per_bet": round(total / bets, 3) if bets else None,
                    "profit_per_draw": round(total / shared, 3),
                    "win_day_rate": round(float((daily > 0).mean()), 3),
                    "daily_std": round(float(daily.std()), 3),
                })
            else:
                entry.update({
                    "profit_total": None, "bets": shared * len(members), "profit_per_bet": None,
                    "profit_per_draw": None, "win_day_rate": None, "daily_std": None,
                })
            entry.update({
                "avg_hits": round(float(hitsSub.mean()), 3),
                "avg_best_hits": round(float(hitsSub.max(0).mean()), 3),
                "best_hits": int(hitsSub.max()),
            })
            entry["value"] = round(float(metricValue), 3)
            return entry

        found = evaluate_all(value, betCount)
        observedBest, candidates, evaluated = headline(found, value, betCount)
        base["evaluated"] = int(evaluated)
        if observedBest is None:
            base["note"] = f"no combination shares at least {minDraws} scored draws"
            return base

        if hasPayout:
            ranked = sorted(candidates, key=lambda c: c[0], reverse=True)[:topN]
        else:
            pairs = sorted((c for c in candidates if c[2] == "pair"), key=lambda c: c[0], reverse=True)
            triples = sorted((c for c in candidates if c[2] == "triple"), key=lambda c: c[0], reverse=True)
            ranked = pairs[:max(1, topN // 2)] + triples[:max(1, topN // 2)]
        base["ranking"] = [describe(c) for c in ranked]
        best = base["ranking"][0]
        base["best"] = best

        # The best single established row on the SAME draws, same metric
        # (profit per draw / average hits of its one line).
        bestMembers = [rowIndex[n] for n in best["members"]]
        sharedMask = valid[bestMembers].all(0)
        singles = []
        for r in range(R):
            if not valid[r][sharedMask].all():
                continue
            sub = value[r][sharedMask]
            singles.append((float(sub.sum() / sharedMask.sum()) if hasPayout else float(sub.mean()), names[r]))
        if singles:
            singleValue, singleName = max(singles)
            base["bestSingle"] = {"name": singleName, "value": round(singleValue, 3), "draws": int(sharedMask.sum())}
            if hasPayout:
                base["beatsBestSingle"] = bool(best["value"] > round(singleValue, 3))

        if shuffles and shuffles > 0:
            try:
                rng = np.random.default_rng(seed)
                if is_market_game(game):
                    null = "shuffled"
                    score_under = self._combination_cross_scores(game, days, rowIndex, hasPayout, valid, value, betCount)
                    if score_under is None:
                        raise ValueError("no tickets to shuffle")
                    identity, _ = score_under(np.arange(D))
                    if not np.allclose(identity, value):
                        raise ValueError("identity permutation does not reproduce the observed scores")

                    def replicate():
                        return score_under(rng.permutation(D))[0]
                else:
                    # a fresh fair draw per day (21 Dec 2026): sees an edge in the numbers as well as in the timing
                    null = "fair"
                    fair = self._combination_fair_scores(game, days, rowIndex, hasPayout, valid)
                    if fair is None:
                        raise ValueError(f"no fair-draw rule or no ticket for {game}")
                    real, draw, score = fair
                    if not np.allclose(score(real), value):
                        raise ValueError("the fair-draw scorer does not reproduce the observed scores on the real draws")

                    def replicate():
                        return score(draw(rng))
                replicateBest = []
                for _ in range(int(shuffles)):
                    val_s = replicate()
                    best_s, _, _ = headline(evaluate_all(val_s, betCount), val_s, betCount)
                    if best_s is not None:
                        replicateBest.append(best_s)
                if replicateBest:
                    arr = np.array(replicateBest)
                    base["control"] = {
                        "null": null,
                        "replicates": int(len(arr)),
                        "observed": round(float(observedBest), 3),
                        "best_mean": round(float(arr.mean()), 3),
                        "best_p95": round(float(np.percentile(arr, 95)), 3),
                        "p_value": round(float((1 + (arr >= observedBest).sum()) / (len(arr) + 1)), 3),
                    }
            except Exception as e:
                print(f"Combination control for {game} skipped: {e}")
                base["control"] = {"error": str(e)}

        return base

    # Stored in every weights fingerprint next to the architecture keys: saved
    # weights of another version train fresh once (the mismatch path below)
    # and are saved with this one. 2 (25 Oct 2026): the warm-start guard
    # (fit_with_warm_start_guard) keeps loaded weights that no epoch beats,
    # which would freeze two months of daily full-rate drift in place (pick3
    # UnifiedLstmGruTcn val_loss 3.52, crypto Transformer 3.06, both worse
    # than uniform at 2.30) - so every DL row in every game starts once from
    # scratch and is guarded from there on.
    WEIGHTS_VERSION = 2

    def _versioned_fingerprint(self, fingerprint):
        if not isinstance(fingerprint, dict):
            return fingerprint
        return {**fingerprint, "weightsVersion": self.WEIGHTS_VERSION}

    def load_weights_if_fingerprint_matches(self, model, model_path, fingerprint):
        """
        Loads saved .weights.h5 into `model` only if the fingerprint stored
        next to it matches `fingerprint` (the architecture-shaping parameters
        the weights were trained under, plus WEIGHTS_VERSION). Returns True if
        weights were loaded, and marks the model for fit_with_warm_start_guard.

        Why: warm-starting from saved weights saves real training time, but
        after a hyperopt run changes an architecture parameter (units, layers,
        window size, ...) the saved weights either fail to load (shape
        mismatch, killing that model's prediction row until someone manually
        deletes the file) or - worse - load silently when shapes happen to
        match, so the newly tuned parameters never actually take effect.
        Weights without a fingerprint file (saved before this existed) are
        treated as mismatched: one fresh retrain, after which the fingerprint
        is written by save_weights_with_fingerprint.

        Only include parameters that change weight SHAPES or input semantics
        in the fingerprint (units, layers, window size, heads, class counts) -
        not dropout rate/learning rate/l2 etc., for which warm-starting stays
        valid and desirable.
        """
        weights_path = f"{model_path}.weights.h5"
        fingerprint_path = f"{model_path}.fingerprint.json"

        if not os.path.exists(weights_path):
            return False

        stored = None
        if os.path.exists(fingerprint_path):
            try:
                with open(fingerprint_path, "r") as infile:
                    stored = json.load(infile)
            except Exception:
                stored = None

        fingerprint = self._versioned_fingerprint(fingerprint)
        if stored != fingerprint:
            unversioned = lambda f: {k: v for k, v in f.items() if k != "weightsVersion"} if isinstance(f, dict) else f
            if isinstance(stored, dict) and unversioned(stored) == unversioned(fingerprint):
                print(f"Saved weights at {weights_path} predate weights version {self.WEIGHTS_VERSION} "
                      f"(the warm-start guard, 25 Oct 2026) - training fresh once")
            else:
                print(f"Saved weights at {weights_path} were trained with different "
                      f"architecture parameters (or predate fingerprinting) - training fresh")
            return False

        # a row that has stood above the frequencies for a week tries a fresh start this run (2026-12-28,
        # challenge_with_fresh_weights): the initialisation the loaded weights replace is that start
        fresh_weights = None
        try:
            try:
                import WeightsStamp as weightsStamp
            except ImportError:  # imported as src.Helpers from the repository root
                from src import WeightsStamp as weightsStamp
            if weightsStamp.challenge_due(weightsStamp.read(model_path)):
                fresh_weights = model.get_weights()
        except Exception as e:
            print(f"Could not read the weights stamp of {model_path}: {e}")

        try:
            model.load_weights(weights_path)
            print(f"Loading weights from {weights_path}")
            model._fresh_weights = fresh_weights
            # read by fit_with_warm_start_guard: only loaded weights are a
            # state worth keeping, a fresh initialisation is not
            model._loaded_weights_from = weights_path
            return True
        except Exception as e:
            print(f"Failed to load weights from {weights_path}, training fresh: {e}")
            return False

    def save_weights_with_fingerprint(self, model, model_path, fingerprint, row=None, history=None):
        """Counterpart of load_weights_if_fingerprint_matches: persists the
        weights together with the architecture fingerprint they were trained
        under (and WEIGHTS_VERSION).

        row and history (2026-12-22, src/WeightsStamp.py): the deep-learning
        row that trained them and its fit's History. The weights then get a
        stamp beside the fingerprint - the newest draw they were fitted on,
        the epochs trained since their last fresh start and that start's
        date - and the row its last_training_record. In a run for a day at or
        before the stored weights' stamp, model_path is in the temporary
        folder WeightsStamp.begin gave the row, so nothing stored is written
        over. A caller without a row writes no stamp, as before."""
        model.save_weights(f"{model_path}.weights.h5")
        try:
            with open(f"{model_path}.fingerprint.json", "w") as outfile:
                json.dump(self._versioned_fingerprint(fingerprint), outfile, indent=2)
        except Exception as e:
            print(f"Failed to write weights fingerprint for {model_path}: {e}")
        if row is not None:
            try:
                try:
                    import WeightsStamp as weightsStamp
                except ImportError:  # imported as src.Helpers from the repository root
                    from src import WeightsStamp as weightsStamp
                weightsStamp.record(row, model, model_path, history)
            except Exception as e:
                print(f"Failed to write the weights stamp for {model_path}: {e}")

    @staticmethod
    def val_loss_callbacks(row, early_stopping, reduce_lr):
        """
        The callbacks that steer training by val_loss - EarlyStopping (restore_best_weights) and ReduceLROnPlateau -
        for a deep-learning row, none for its memorise variant (row.memorise, src/RowVariants.py, 8 Nov 2026): that
        row trains until its time budget or its epochs run out and keeps its last weights, so it fits the training
        draws as far as it can. Patience alone would not do: Keras 3.7's EarlyStopping puts the best val_loss
        weights back at the end of every run, stopped early or not.
        """
        return [] if getattr(row, "memorise", False) else [early_stopping, reduce_lr]

    def fit_with_warm_start_guard(self, model, fit, val_data, val_labels, batch_size=None, label=""):
        """
        Runs fit() - a zero-argument callable around the row's model.fit that
        returns its History - and returns (history, val_loss), val_loss being
        the validation loss of the weights the model holds afterwards.

        Why (25 Oct 2026): every DL row warm-starts from its saved weights
        (load_weights_if_fingerprint_matches) but compiles a fresh optimiser
        at the full learning rate, and Keras 3.7's EarlyStopping takes the
        weights after epoch 1 as its first 'best' - the loaded state was
        never a candidate. Every daily run therefore added at least one
        full-rate epoch that val_loss could not veto, and the rows that can
        memorise drifted further each day (crypto Transformer val_loss 2.70
        on 11 Oct to 3.06 on 24 Oct, pick3 UnifiedLstmGruTcn 3.27 to 3.52).
        So the loaded weights are scored on the validation split before fit
        and put back when the best epoch does not beat them. Both numbers
        include the L2 term (Keras adds the model's regularisation losses to
        evaluate's loss and to val_loss alike), so they compare.

        Only loaded weights are guarded (the loader marks the model): a fresh
        initialisation is no state worth keeping. One log line says which way
        it went.

        What this never asks is how good the kept weights are. Weights that
        have stood above the plain frequencies for a week meet one fresh start
        on the same budget after the day's training (2026-12-28, the loader
        gives the model its _fresh_weights then): challenge_with_fresh_weights.
        """
        # No validation draws (the row's validation share is 0, src/ValidationSplit.py, 15 Dec 2026): there is
        # nothing to score the loaded weights on, and the training loss would always prefer the newer weights - so
        # the row trains unguarded and has no validation loss.
        if val_data is None or len(val_data) == 0:
            print(f"Warm-start guard ({label}): no validation draws - training unguarded on every draw")
            return fit(), float("inf")

        loaded_loss, loaded_weights = None, None
        if getattr(model, "_loaded_weights_from", None):
            try:
                loaded_loss = float(model.evaluate(val_data, val_labels, batch_size=batch_size,
                                                   verbose=0, return_dict=True)["loss"])
                loaded_weights = model.get_weights()
            except Exception as e:
                print(f"Warm-start guard ({label}): could not score the loaded weights, training unguarded: {e}")

        fresh_weights = getattr(model, "_fresh_weights", None)
        started = self._starting_rate(model) if fresh_weights is not None else None
        history, val_loss = self._guarded_fit(model, fit, loaded_loss, loaded_weights, label)
        if fresh_weights is None:
            return history, val_loss
        return self.challenge_with_fresh_weights(model, fit, fresh_weights, started, val_data, val_labels, batch_size,
                                                 label, history, val_loss)

    @staticmethod
    def _guarded_fit(model, fit, loaded_loss, loaded_weights, label):
        """fit() and the guard's decision (fit_with_warm_start_guard): (history, the val_loss of the weights kept)."""
        history = fit()
        # a NaN epoch is never the best one (TerminateOnNaN can end a run on it)
        finite = [float(v) for v in history.history.get("val_loss", []) if np.isfinite(v)]
        best = min(finite) if finite else float("inf")

        if loaded_weights is None or not np.isfinite(loaded_loss):
            return history, best
        if best < loaded_loss:
            print(f"Warm-start guard ({label}): training beat the loaded weights "
                  f"(val_loss {loaded_loss:.4f} -> {best:.4f}) - keeping the trained weights")
            return history, best
        model.set_weights(loaded_weights)
        # read by src/WeightsStamp.record (2026-12-22): this run's epochs were discarded, so the weights' epoch
        # count does not grow
        model._warm_start_restored = True
        print(f"Warm-start guard ({label}): no epoch beat the loaded weights (best val_loss {best:.4f}, "
              f"loaded {loaded_loss:.4f}) - restored the loaded weights")
        return history, loaded_loss

    @staticmethod
    def _starting_rate(model):
        """The learning rate compile set, read before training steps it down."""
        return float(np.asarray(model.optimizer.learning_rate))

    @staticmethod
    def _plain_loss(model, val_data, val_labels, batch_size=None):
        """(the validation loss, the same without the regularisation terms) of the weights the model holds."""
        total = float(model.evaluate(val_data, val_labels, batch_size=batch_size, verbose=0, return_dict=True)["loss"])
        return total, total - sum(float(np.asarray(v)) for v in (model.losses or []))

    @staticmethod
    def _mark_fresh_try(weights_path):
        """The try is in the stored weights' stamp before it is trained: a run killed in the middle of it saves nothing, and
        would try again every day (2026-12-28, src/WeightsStamp.mark_tried)."""
        if not weights_path:
            return
        try:
            import WeightsStamp as weightsStamp
        except ImportError:  # imported as src.Helpers from the repository root
            from src import WeightsStamp as weightsStamp
        weightsStamp.mark_tried(str(weights_path)[:-len(weightsStamp.WEIGHTS_SUFFIX)])

    def challenge_with_fresh_weights(self, model, fit, fresh_weights, learning_rate, val_data, val_labels, batch_size,
                                     label, history, val_loss):
        """
        One fresh start for a row that has stood above the frequencies (2026-12-28; when: src/WeightsStamp.challenge_due,
        seven runs in a row, at most once in 30 days). The weights the day's guarded run kept are set aside, the network
        trains once from the initialisation the loaded weights had replaced, with a new optimizer state and the full
        budget (fit() again), and the weights with the lower validation cross-entropy without the L2 term stay. Without
        it, because the L2 term says how large the weights are, not how well they predict: weights that were trained for
        weeks and fresh ones differ in it. Not a restart whenever a row stands high: some settings land as high from
        fresh weights, and such a row would start over every day.

        Returns (history, val_loss) of the weights kept; the outcome is on the model as _challenge, for the stamp. A try
        that cannot be made or measured leaves the kept weights in place.
        """
        kept = model.get_weights()
        said = {"kept": "stored", "stored": None, "fresh": None}
        # the day counts as tried whatever comes of it: a try that fails would fail again tomorrow (set again below: Keras
        # keeps its own copy of a dict given to a model)
        model._challenge = said
        try:
            _, stored_loss = self._plain_loss(model, val_data, val_labels, batch_size)
            self._mark_fresh_try(getattr(model, "_loaded_weights_from", None))
            model.set_weights(fresh_weights)
            # a new optimizer: every slot zero, as Adam starts, and the learning rate compile set
            for variable in model.optimizer.variables:
                variable.assign(np.zeros(variable.shape, dtype=np.asarray(variable).dtype))
            model.optimizer.learning_rate = learning_rate
            fresh_history = fit()
            fresh_total, fresh_loss = self._plain_loss(model, val_data, val_labels, batch_size)
        except Exception as e:
            model.set_weights(kept)
            print(f"Fresh challenger ({label}): could not be made, the stored weights stay: {e}")
            return history, val_loss
        said["stored"] = round(stored_loss, 4) if np.isfinite(stored_loss) else None
        said["fresh"] = round(fresh_loss, 4) if np.isfinite(fresh_loss) else None
        better = np.isfinite(fresh_loss) and self.model_weights_are_finite(model) and not fresh_loss >= stored_loss
        print(f"Fresh challenger ({label}): validation cross-entropy without the L2 term {stored_loss:.4f} for the stored "
              f"weights, {fresh_loss:.4f} for a fresh start - keeping the {'fresh' if better else 'stored'} ones")
        said["kept"] = "fresh" if better else "stored"
        model._challenge = said
        if better:
            return fresh_history, fresh_total
        model.set_weights(kept)
        return history, val_loss

    def getLatestPrediction(self, csvPath, dateRange=None):
        """
            Get latest result from csv file.
            If dateRange is provided it will return a list containing multiple results
            If dateRange is None (default) it will return the current and previous result

            @param csvFile: The csv file to get the latest prediction from
            @param dateRange: The numbers of days to get the predictions from
            
        """
        # Initialize an empty list to hold the data
        data = []

        print(f"Getting latest prediction from folder: {csvPath}")
        try:
            for csvFile in os.listdir(csvPath):
                if csvFile.endswith(".csv"):
                    # Construct full file path
                    file_path = os.path.join(csvPath, csvFile)
                    
                    # Load data from the file: its rows, 2-D whatever it holds. A file without rows or one
                    # that cannot be read is reported there and gives none, so the folder is read on (18 Dec
                    # 2026: until then such a file ended this loop, and the files listed after it were not read).
                    csvData = read_year_rows(file_path, one_row_message="Need to reform loaded latest prediction data")

                    #print("Reading CSV: ", csvFile)
                    
                    # Append each entry to the data list
                    for entry in csvData:
                        # Attempt to parse the date
                        date_str = entry[0]
                        try:
                            # Use dateutil.parser to parse the date
                            date = parse(date_str)
                        except Exception as e:
                            print(f"Date parsing error for entry '{date_str}': {e}")
                            continue  # Skip this entry if date parsing fails
                        
                        # Convert the rest to integers (Joker+'s zodiac name -> code)
                        try:
                            numbers = self.csv_values_to_ints(entry[1:], csvPath)
                        except ValueError as ve:
                            print(f"Number conversion error for entry '{entry[1:]}': {ve}")
                            continue  # Skip this entry if number conversion fails
                        
                        data.append((date, numbers))  # Store as a tuple (date, number1, number2, ...)

        except Exception as e:
            print(f"Error processing file {csvFile}: {e}")

        #print("Data: ", data)

        # If data is not empty, find the most recent entry
        if data:
            if dateRange is None:
                if len(data) == 1:
                    # Sort data by date (the first element of the tuple)
                    data.sort(key=lambda x: x[0], reverse=True)  # Sort in descending order
                    previous_entry = None
                    latest_entry = data[0]  # Get the most recent entry
                    return (latest_entry, previous_entry)  # Return the most recent entry
                else:
                    # Sort data by date (the first element of the tuple)
                    data.sort(key=lambda x: x[0], reverse=True)  # Sort in descending order
                    previous_entry = data[1] # needed to find the previous prediction to compare with the latest entry
                    latest_entry = data[0]  # Get the most recent entry
                    return (latest_entry, previous_entry)  # Return the most recent entry
            else:
                data.sort(key=lambda x: x[0], reverse=False)  # Sort in ascending order
                # dateRange counts actual draw rows, not calendar days - a
                # calendar cutoff (datetime.now() - relativedelta(days=...))
                # silently starves games with fewer than 7 draws/week (e.g.
                # Euromillions draws twice a week, so dateRange=8 calendar
                # days would only ever resolve to ~2 real draws). Matches
                # HyperoptStatistics.py's row-index-based day-to-rebuild
                # semantics (start_index = total_rows - days_to_rebuild).
                filtered_data = data[-dateRange:] if dateRange > 0 else []

                return filtered_data
        else:
            print("No data found.")
            return None  # Return None if no data was found
        

    def find_best_matching_prediction(self, real_result, predictions_dict, specialColumnCount=0, realMainCount=None, game=""):
        """
        Best-scoring prediction row against a real result, scored per pool:
        main numbers only count against the real mains and special numbers
        (stars/dream/viking) only against the real specials - a pooled set
        intersection let a predicted star "hit" a main number (they share
        numeric values but not a drawing), inflating match counts. Rows are
        ranked by (main hits, special hits), so mains outrank specials.

        realMainCount defaults to len(real_result) - specialColumnCount.
        Lotto passes (specialColumnCount=0, realMainCount=6): its 7th value
        is the BONUS ball, which follows the real game's tier rules - a
        played ticket has no bonus slot, so the bonus is matched against the
        ticket's own 6 numbers and lands in the special count ("5 (1)" = 5
        mains + bonus, a high tier but not the jackpot; at "6 (0)" all six
        played numbers are used as mains, and indeed a full main match makes
        a bonus match impossible since the bonus differs from every drawn
        main). Games without special columns (keno/pick3) pass through
        unchanged.

        Returned keys keep their historical names with mains-only semantics
        ("matching_numbers"/"match_count" = matched MAIN numbers), plus the
        mirrored "special_matching_numbers"/"special_match_count" (dedicated
        special columns and the lotto bonus both land there).

        game: the game name/folder, needed for Joker+ (positional, digits
        repeat): rows are then scored by the runs the game pays on -
        match_count = L + R (leading + trailing consecutive matches, 6 for a
        full match), matching_numbers = the matched digit values of those
        runs in drawn order (informational), special_match_count = 1 when
        the zodiac sign (7th value) matches, plus the extra keys "left_run"
        and "right_run" (UI notation 'L/R (Z)'). Rows rank by (L + R, sign).
        Every other game (and the default game="") keeps the set semantics.
        """
        if realMainCount is None:
            realMainCount = len(real_result) - specialColumnCount

        if is_jokerplus(game):
            if specialColumnCount <= 0:
                # The 7th value is the sign, never a digit: a caller that did
                # not pass the special count still gets the 6 + 1 split.
                realMainCount, specialColumnCount = self.main_special_split(game, real_result)
            return self._find_best_matching_jokerplus(real_result, predictions_dict, realMainCount, specialColumnCount)
        if is_market_game(game):
            return self._find_best_matching_positional(real_result, predictions_dict, realMainCount)
        real_mains = set(map(int, real_result[:realMainCount]))
        real_specials = set(map(int, real_result[realMainCount:realMainCount + specialColumnCount]))
        # Trailing values beyond mains + dedicated specials (lotto's bonus):
        # matched against the ticket's MAIN numbers, counted as special hits.
        real_bonus = set(map(int, real_result[realMainCount + specialColumnCount:]))

        best_match = {
            "model": None,
            "prediction": None,
            "matching_numbers": [],
            "match_count": 0,
            "special_matching_numbers": [],
            "special_match_count": 0,
        }

        best_score = (0, 0)
        for model in predictions_dict:
            model_name = model["name"]
            for predicted_list in model["predictions"]:
                ticket_mains, ticket_specials = self.split_ticket(
                    predicted_list, realMainCount, specialColumnCount)
                ticket_main_set = set(map(int, ticket_mains))
                matching_numbers = sorted(real_mains.intersection(ticket_main_set))
                special_matching_numbers = sorted(
                    real_specials.intersection(map(int, ticket_specials))
                    | real_bonus.intersection(ticket_main_set))

                # Strictly-greater keeps the historical behavior of leaving
                # model/prediction at None on an all-miss day.
                score = (len(matching_numbers), len(special_matching_numbers))
                if score > best_score:
                    best_score = score
                    best_match["model"] = model_name
                    best_match["prediction"] = predicted_list
                    best_match["matching_numbers"] = matching_numbers
                    best_match["match_count"] = len(matching_numbers)
                    best_match["special_matching_numbers"] = special_matching_numbers
                    best_match["special_match_count"] = len(special_matching_numbers)

        return best_match  # Return full details of the best matching prediction

    def _find_best_matching_positional(self, real_result, predictions_dict, realMainCount):
        """
        find_best_matching_prediction's branch for the market games (crypto,
        shares): a ticket is one return bin per instrument slot, and a hit is
        the right bin in the right slot - never a set intersection, a bin is
        not a number. Same returned keys as the other branches
        (match_count = exact slot hits, matching_numbers = the matched bins in
        slot order); the market games have no special column.
        """
        real_bins = [int(v) for v in real_result[:realMainCount]]
        best_match = {
            "model": None,
            "prediction": None,
            "matching_numbers": [],
            "match_count": 0,
            "special_matching_numbers": [],
            "special_match_count": 0,
        }
        best_score = 0
        for model in predictions_dict:
            model_name = model["name"]
            for predicted_list in model["predictions"]:
                ticket = [int(v) for v in predicted_list[:realMainCount]]
                matching = [a for p, a in zip(ticket, real_bins) if p == a]
                if len(matching) > best_score:
                    best_score = len(matching)
                    best_match["model"] = model_name
                    best_match["prediction"] = predicted_list
                    best_match["matching_numbers"] = matching
                    best_match["match_count"] = len(matching)
        return best_match

    def _find_best_matching_jokerplus(self, real_result, predictions_dict, realMainCount, specialColumnCount):
        """
        find_best_matching_prediction's Joker+ branch - see there for the
        returned keys. Strictly-greater comparison keeps model/prediction at
        None on an all-miss day, like the set-based branch.
        """
        real_digits = [int(v) for v in real_result[:realMainCount]]
        real_sign = self._zodiac_code_or_none(real_result[realMainCount]) if len(real_result) > realMainCount else None

        best_match = {
            "model": None,
            "prediction": None,
            "matching_numbers": [],
            "match_count": 0,
            "special_matching_numbers": [],
            "special_match_count": 0,
            "left_run": 0,
            "right_run": 0,
        }

        best_score = (0, 0)
        for model in predictions_dict:
            model_name = model["name"]
            for predicted_list in model["predictions"]:
                ticket_digits, ticket_specials = self.split_ticket(predicted_list, realMainCount, specialColumnCount)
                left_run, right_run = self.jokerplus_runs(ticket_digits, real_digits)
                n = min(len(ticket_digits), len(real_digits))
                # Matched digit values in drawn order: the leading run, then
                # the trailing run (a full match is all of them via L alone).
                matching_numbers = real_digits[:left_run] + (real_digits[n - right_run:] if right_run else [])

                ticket_sign = self._zodiac_code_or_none(ticket_specials[0]) if ticket_specials else None
                sign_hit = ticket_sign is not None and ticket_sign == real_sign
                special_matching_numbers = [real_sign] if sign_hit else []

                score = (left_run + right_run, len(special_matching_numbers))
                if score > best_score:
                    best_score = score
                    best_match["model"] = model_name
                    best_match["prediction"] = predicted_list
                    best_match["matching_numbers"] = matching_numbers
                    best_match["match_count"] = left_run + right_run
                    best_match["special_matching_numbers"] = special_matching_numbers
                    best_match["special_match_count"] = len(special_matching_numbers)
                    best_match["left_run"] = left_run
                    best_match["right_run"] = right_run

        return best_match
    
    def decode_predictions(self, raw_predictions, labels, nHighestProb=0, remove_duplicates=True):
        """
        Decode the prediction based on probability and match with corresponding labels.
        Ensures distinct selections across probability ranks if remove_duplicates=True.

        Parameters
        ----------
        raw_predictions : np.ndarray
            Array of shape (num_samples, num_classes) containing probabilities.
        labels : list or np.ndarray
            List of labels corresponding to the classes.
        nHighestProb : int
            Rank of probability to consider (0 = highest, 1 = second-highest, etc.).
        remove_duplicates : bool, optional
            If True, prevents selecting the same number across different ranks.

        Returns
        -------
        list
            Decoded predictions as per the provided labels.
        """

        raw_predictions = np.array(raw_predictions)  # Shape (numbersLength, num_classes)
        labels = np.array(labels)  # Shape (num_classes,)

        sorted_indices = np.argsort(raw_predictions, axis=1)[:, ::-1]  # Sort descending (highest first)

        if remove_duplicates:
            selected_indices = []
            for i, row in enumerate(sorted_indices):
                # Get the nth highest index, skipping previously selected ones
                unique_indices = [idx for idx in row if idx not in selected_indices]
                selected_indices.append(unique_indices[nHighestProb])  # Pick the nth highest

        else:
            selected_indices = sorted_indices[:, nHighestProb]  # Direct selection without duplicate filtering

        return labels[selected_indices].tolist()
    
    def model_weights_are_finite(self, model):
        """
        True if every weight tensor in the model is free of NaN/Inf.

        Exploding gradients (mid-training loss->nan, most common with
        certain hyperopt-sampled learning rate/dropout/l2 combos, especially
        on Keno's large 20-position/80-class output) leave the model's live
        weights corrupted even when EarlyStopping's restore_best_weights
        can't help - if the very first epoch of a run is already NaN, there
        is no earlier "best" epoch to restore to. Call this right before
        model.save_weights()/model.save() so a corrupted run doesn't get
        persisted to disk and then reloaded (and re-corrupt) every
        subsequent retrain step - see HyperoptDeepLearning.py's
        process_single_history_entry, which reloads this same weights file
        on every history day.
        """
        return all(np.all(np.isfinite(w)) for w in model.get_weights())

    def predict_numbers(self, model, numbers, window_size=10):
        # Take the last `window_size` draws
        input_seq = numbers[-window_size:]  # shape (10, 3)

        # Reshape to model input shape: (1 sample, 10 time steps, 3 features)
        input_seq = np.expand_dims(input_seq, axis=0)  # shape (1, 10, 3)

        # Predict
        raw_predictions = model.predict(input_seq)

        # Dual-head models (main numbers + special/bonus column, see
        # LSTM.py/TCN.py/UnifiedLstmTcn.py/UnifiedLstmGruTcn.py create_model)
        # return a list of two batched outputs instead of one - unwrap both.
        if isinstance(raw_predictions, (list, tuple)):
            return [output[0] for output in raw_predictions]

        return raw_predictions[0]

    def combine_special_prediction(self, main_prediction, special_prediction, main_labels, special_labels):
        """
        Recombines a dual-head DL model's separate main/special predictions
        (see LSTM.py/TCN.py/UnifiedLstmTcn.py/UnifiedLstmGruTcn.py create_model)
        back into the single flat (digitsPerDraw, num_classes) array + shared
        labels list that deepLearningMethod's decode (np.argmax + labels[i])
        expects, so nothing downstream of run() needs to know two heads exist.

        Each head's class axis is zero-padded to sit in its own disjoint slice
        of a combined (main_num_classes + special_num_classes)-wide axis
        (main first, special appended) - so per-position argmax still only
        ever picks a class index within that position's own valid range, and
        one shared `combined_labels[class_index]` correctly decodes any
        position regardless of which head it came from.
        """
        main_prediction = np.asarray(main_prediction)
        special_prediction = np.asarray(special_prediction)

        main_num_classes = main_prediction.shape[-1]
        special_num_classes = special_prediction.shape[-1]

        main_padded = np.pad(main_prediction, ((0, 0), (0, special_num_classes)))
        special_padded = np.pad(special_prediction, ((0, 0), (main_num_classes, 0)))

        combined_prediction = np.concatenate([main_padded, special_padded], axis=0)
        combined_labels = [int(v) for v in sorted(main_labels)] + [int(v) for v in sorted(special_labels)]

        return combined_prediction, combined_labels

    def score_numbers_from_prediction(self, raw_predictions, unique_labels):
        """
        Turns a DL model's per-position softmax prediction (shape
        (digitsPerDraw, num_classes)) into a single {number: score} dict: the
        probability that the number is drawn at all, i.e. its probability
        SUMMED over the positions. The draw is sorted, so a number can sit in
        only one position and the per-position events are disjoint - the sum
        is the model's inclusion probability (expected number of positions
        showing the number), which is what a keno subset or a lotto
        multi-pick ranks by. Mirrors the statistical models' own
        score_numbers(), so generate_subset_from_scores works the same for
        both.

        Until 8 Oct 2026 this took the MAXIMUM over the positions instead.
        That measures how peaked a position is, not how likely a number is:
        the sorted positions of a 20-of-70 draw are order statistics, the
        first and last of them are far more concentrated (number 1 at
        position 1 and 70 at position 20 each carry 2/7 of their slot's
        mass, position 2's best value 0.13, a middle slot's best about
        1/16), and a deep-learning row that has learned the marginals
        ranked 1, 70, 4, 66 and 63 first within its ticket (1, 70, 2, 69,
        3, 68, 4, 67 over the whole range) - on 8 Oct 2026 four of the
        seven DL rows served the keno 5-subset [1, 4, 63, 66, 70] and the
        other three [1, 5, 10, 66, 70], [1, 4, 62, 66, 70] and
        [1, 5, 62, 66, 70], and the lotto multi-pick order led with the
        edge numbers 44 and 1 (4 or 45 in three rows) and put 45 among the
        extras. Under a fair draw the sum is flat (20/70 for every number);
        whatever the row believes beyond that is what the ranking now
        shows. See the self-check at the end of this
        module.
        """
        raw_predictions = np.asarray(raw_predictions, dtype=float)
        scores = {}
        for position_probs in raw_predictions:
            for class_index, probability in enumerate(position_probs):
                number = int(unique_labels[class_index])
                scores[number] = scores.get(number, 0.0) + float(probability)
        return scores

    # Function to print the predicted numbers
    def print_predicted_numbers(self, predicted_numbers):

        #print("Predicted Numbers Shape:", predicted_numbers.shape)
        #print("Predicted Numbers Type:", type(predicted_numbers))
        """
        print("============================================================")
        for i in range(len(predicted_numbers)):
            print(f"Predicted Numbers {i}: {', '.join(map(str, predicted_numbers[i]))}")
        print("============================================================")
        """

        for i, sublist in enumerate(predicted_numbers):
            chart = asciichartpy.plot(sublist, {'height': 10})
            print(f"Graph for Sublist {i+1}:\n{chart}\n")


        
        
    def main_number_labels(self, dataPath, unique_labels):
        """
        The game's main-number labels: MAIN_NUMBER_RANGES (the one table, beside the other label tables above) for
        the game behind dataPath (a whole folder name), else unique_labels. Since 2026-12-22 get_unique_labels reads
        the same table, so for a lottery game this answers what load_data already gave; the boosting rows keep the call.
        """
        parts = set(os.path.normpath(str(dataPath)).split(os.sep))
        for game, (low, high) in self.MAIN_NUMBER_RANGES.items():
            if game in parts:
                return np.arange(low, high + 1)
        return unique_labels

    def era_start(self, dataPath):
        """
        The first date of today's rules for the game behind dataPath
        (GAME_ERA_START), or None. Matched on a whole folder name of the path,
        never a substring: "vikinglotto" contains "lotto", and lotto's 2011
        cut would otherwise land on Viking Lotto's history.
        """
        parts = set(os.path.normpath(str(dataPath)).split(os.sep))
        for game, first in self.GAME_ERA_START.items():
            if game in parts:
                return parse(first)
        return None

    def special_era_start(self, dataPath):
        """
        The first date of today's rules for the special column(s) of the game
        behind dataPath (SPECIAL_ERA_START), or None. dataPath may be a bare
        game name. Matched on a whole folder name, as era_start (21 Dec 2026).
        """
        parts = set(os.path.normpath(str(dataPath)).split(os.sep))
        for game, first in self.SPECIAL_ERA_START.items():
            if game in parts:
                return parse(first)
        return None

    def special_rule_labels(self, dataPath):
        """
        The special values today's rules can draw for the game behind dataPath
        (a path or a bare game name): SPECIAL_ERA_LABELS where the range
        changed (VikingLotto 1-5), else SPECIAL_UNIQUE_LABELS (21 Dec 2026).
        Also the deep-learning rows' special-head classes (src/SpecialEraTargets.py).
        """
        parts = set(os.path.normpath(str(dataPath)).split(os.sep))
        for game, labels in self.SPECIAL_ERA_LABELS.items():
            if game in parts:
                return labels
        return self.get_unique_labels(str(dataPath), special=True)

    # The memorise rows' recent window (src/RowVariants.py, 8 Nov 2026): while set, load_data keeps only the last
    # RECENT_ROWS draws of what it would return (after the history rebuild's skipRows). None = the whole window.
    RECENT_ROWS = None

    @staticmethod
    def recent_window(rows):
        """
        A context in which every load_data call keeps only the last `rows` draws - how a statistical memorise row
        fits a short recent history with the settle row's own code. Set on the class under both of its import
        names (Predictor imports src.Helpers, the model modules import Helpers: two class objects), restored on
        exit.
        """
        import contextlib
        import sys as _sys

        @contextlib.contextmanager
        def window():
            classes = [getattr(_sys.modules[m], "Helpers") for m in ("Helpers", "src.Helpers")
                       if m in _sys.modules and hasattr(_sys.modules[m], "Helpers")]
            before = [(c, c.RECENT_ROWS) for c in classes]
            try:
                for c in classes:
                    c.RECENT_ROWS = int(rows) if rows else None
                yield
            finally:
                for c, value in before:
                    c.RECENT_ROWS = value
        return window()

    def load_data(self, dataPath, skipLastColumns=0, nth_row=5, maxRows=0, skipRows=0, years_back=None, specialColumnCount=0):
        # Initialize an empty list to hold the data
        data = []

        #print("skip last column: ", skipLastColumns)

        for csvFile in os.listdir(dataPath):
            if csvFile.endswith(".csv"):
                try:
                    # Construct full file path
                    file_path = os.path.join(dataPath, csvFile)

                    # Load data from the file: its rows, 2-D whatever it holds (18 Dec 2026: a one-row file
                    # was made a list until then, the column cut below raised on it and the file was dropped -
                    # the newest draw of a new year, for every game read with skipLastColumns > 0).
                    csvData = read_year_rows(file_path, max_rows=maxRows, one_row_message="Need to reform loaded csv data")

                    # Skip last number of columns by slicing (if required)
                    if skipLastColumns > 0:
                        csvData = csvData[:, :-skipLastColumns]

                    # Append each entry to the data list
                    for entry in csvData:
                        date_str = entry[0]
                        try:
                            date = parse(date_str)
                        except Exception as e:
                            print(f"Date parsing error for entry '{date_str}': {e}")
                            continue

                        try:
                            # Joker+'s zodiac name is encoded to its code here
                            numbers = self.csv_values_to_ints(entry[1:], dataPath)
                        except ValueError as ve:
                            print(f"Number conversion error for entry '{entry[1:]}': {ve}")
                            continue

                        data.append((date, *numbers))

                except Exception as e:
                    print(f"Error processing file {csvFile}: {e}")

        #print("data: ", data[len(data)-1])

        # Sort the data by date
        data.sort(key=lambda x: x[0], reverse=False)  # Oldest to newest

        # An earlier version of the game stays out of every window, whatever
        # years_back says (GAME_ERA_START: Keno drew 20 of 1-80 until 8 March
        # 2008; its rows would hand a 1-80 range to every data-derived model
        # and a value the one-hot encoder refuses). The controls apply the
        # same rule (src/ControlHistories.current_era).
        era = self.era_start(dataPath)
        if era is not None:
            data = [entry for entry in data if entry[0] >= era]

        # Convert to NumPy array
        sorted_data = np.array(data)

        # Filter data for a relative range of years
        if years_back is not None:
            most_recent_date = sorted_data[-1, 0]  # Most recent date in the array
            # The same calendar day years_back earlier; a newest draw of 29 February falls back to the 28th when
            # that year has none - the rule of src/MarketData.years_back (20 Dec 2026: the replace alone raised
            # ValueError there, first on the draw of 29 Feb 2028). Every other date takes the first line, as before.
            try:
                cutoff_date = most_recent_date.replace(year=most_recent_date.year - years_back)
            except ValueError:
                cutoff_date = most_recent_date.replace(year=most_recent_date.year - years_back, day=28)
            filtered_data = [entry for entry in sorted_data if entry[0] >= cutoff_date]
            sorted_data = np.array(filtered_data)

        # Continue processing
        dates = sorted_data[:, 0]
        numbers = sorted_data[:, 1:].astype(int)

        # Replace all -1 values with 0
        numbers[numbers == -1] = 0

        # Remove the last n elements in case of history building
        if skipRows > 0:
            #print("Skipping Rows: ", skipRows)
            #print("Length of data before skipping rows: ", len(numbers))
            numbers = numbers[:-skipRows]
            dates = dates[:-skipRows]
            #print("Length after skipping rows: ", len(numbers))
            #print("last entry: ", numbers[len(numbers)-1])

        # A special-only fit reads the special values of today's rules only
        # (SPECIAL_ERA_START, 21 Dec 2026): when the newest draw it is given
        # lies inside the special era, the draws before the era start are left
        # out of it and its labels are today's range (special_rule_labels).
        # The main numbers of those draws stay in every main-number load. A
        # history rebuild whose newest draw predates the era reads the whole
        # history with SPECIAL_UNIQUE_LABELS, as before.
        # A draw inside the era whose special value today's rules cannot draw
        # is left out too (21 Dec 2026): a shuffled control history
        # (src/ControlHistories) moves VikingLotto's old vikings of 6-8 onto
        # dates after 9 Jun 2021, and the strict encoder below raised on them -
        # every statistical row's special fit, and with it the row's whole
        # ticket, failed on that control. The real history holds none.
        special_labels = None
        if specialColumnCount > 0:
            special_since = self.special_era_start(dataPath)
            if special_since is not None and len(dates) and dates[-1] >= special_since:
                special_labels = self.special_rule_labels(dataPath)
                inside = np.array([date >= special_since for date in dates], dtype=bool)
                inside &= np.isin(numbers[:, -specialColumnCount:], special_labels).all(axis=1)
                numbers = numbers[inside]
                dates = dates[inside]

        recent = type(self).RECENT_ROWS
        if recent and recent > 0 and len(numbers) > recent:
            numbers = numbers[-recent:]
            dates = dates[-recent:]

        # The draw dates aligned with `numbers`, for callers that need to map a
        # row index back to a date (src/Lockbox.py); read through DataLoader.dates.
        self.last_loaded_dates = [d for d in dates]

        # Isolate the trailing special/bonus column(s) (e.g. Euromillions's 2
        # star columns, EuroDreams's 1 dream number, VikingLotto's 1 super
        # viking) so they can be modeled with their own range, independently
        # from the main numbers. Requires skipLastColumns=0 so they're still
        # present in `numbers`.
        if specialColumnCount > 0:
            numbers = numbers[:, -specialColumnCount:]

        # Unique labels for one-hot encoding
        unique_labels = self.get_unique_labels(dataPath, special=specialColumnCount > 0)
        if special_labels is not None:
            unique_labels = special_labels

        #print("unique_labels: ", unique_labels)

        # The pooled one-hot below encodes EVERY loaded column against the
        # main label range. For the other special-column games that works
        # by accident (stars 1-12 sit inside mains 1-50); Joker+'s zodiac
        # codes 10 and 11 do not fit the 0-9 digit range, so with the zodiac
        # column still present (nothing sliced off, no special-only call)
        # those values encode as all-zero rows instead of raising. The DL
        # models build their special head's targets separately from
        # `numbers` with the special label range (e.g. LSTM.py's y_special),
        # so the pooled labels only ever feed the main head. Every other
        # game keeps the strict encoder: an out-of-range value there means
        # corrupt data and should still fail loudly.
        handle_unknown = "error"
        if specialColumnCount == 0 and skipLastColumns == 0:
            # The game by its folder, as get_unique_labels reads it (game_of,
            # 2026-12-22). A substring of the path until then: with the labels
            # read by folder and this count by substring, a Lotto or Pick3
            # history under a folder that carries a special-column game's
            # name (a scratch copy "eurodreams-copy/data/trainingData/lotto")
            # found a special count, no special labels inside its range, and
            # lost the strict encoder - a 46 in a Lotto file was accepted.
            gameSpecialCount = self.SPECIAL_COLUMN_COUNTS.get(self.game_of(dataPath), 0)
            if gameSpecialCount > 0:
                specialLabels = set(int(v) for v in self.get_unique_labels(dataPath, special=True))
                if not specialLabels <= set(int(v) for v in unique_labels):
                    handle_unknown = "ignore"

        encoder = OneHotEncoder(categories=[unique_labels], sparse_output=False, handle_unknown=handle_unknown)

        # Reshape numbers array to a single column for encoding, then reshape back
        one_hot_labels = encoder.fit_transform(numbers.flatten().reshape(-1, 1))

        one_hot_labels = one_hot_labels.reshape(numbers.shape[0], numbers.shape[1], -1)

        # Number of classes (the unique labels we have after one-hot encoding)
        num_classes = one_hot_labels.shape[2] 

        #print("Num classes: ", num_classes)

        # Prepare training and validation sets
        train_indices = [i for i in range(len(numbers)) if i % nth_row != 0]  # Indices for training data
        val_indices = [i for i in range(len(numbers)) if i % nth_row == 0]    # Indices for validation data

        train_data = numbers[train_indices]
        val_data = numbers[val_indices]

        #print("length of train data: ", len(train_data))
        #print("length of val_data: ", len(val_data))

        train_labels = one_hot_labels[train_indices]
        val_labels = one_hot_labels[val_indices]

        #print("Train data shape: ", train_data.shape)       # (samples, sequence_length) -> (n_samples, 7)
        #print("Train labels shape: ", train_labels.shape)   # (samples, sequence

        #print("Train Labels Example:", train_labels[:5])  # Corresponding one-hot encoded labels

        # Get the maximum value in the data (for scaling purposes, if needed)
        max_value = np.max(numbers)

        #print("Length of data: ", len(numbers))
        #print("Numbers: ", numbers)
        

        return train_data, val_data, max_value, train_labels, val_labels, numbers, num_classes, unique_labels



    def load_prediction_data(self, dataPath, skipLastColumns=0, maxRows=0):
        # Initialize an empty list to hold the data
        data = []

        for csvFile in os.listdir(dataPath):
            if csvFile.endswith(".csv"):
                try:
                    # Construct full file path
                    file_path = os.path.join(dataPath, csvFile)

                    # Load data from the file: its rows, 2-D whatever it holds (18 Dec 2026, as in load_data)
                    csvData = read_year_rows(file_path, max_rows=maxRows, one_row_message="Need to reform loaded csv data")

                    # Skip last number of columns by slicing (if required)
                    if skipLastColumns > 0:
                        csvData = csvData[:, :-skipLastColumns]

                    #print("csv data: ", csvData)

                    # Append each entry to the data list
                    for entry in csvData:
                        # Attempt to parse the date
                        date_str = entry[0]
                        #print("Date: ", date_str)
                        try:
                            # Use dateutil.parser to parse the date
                            date = parse(date_str)
                        except Exception as e:
                            print(f"Date parsing error for entry '{date_str}': {e}")
                            continue  # Skip this entry if date parsing fails

                        # Convert the rest to integers (Joker+'s zodiac name -> code)
                        try:
                            numbers = self.csv_values_to_ints(entry[1:], dataPath)
                        except ValueError as ve:
                            print(f"Number conversion error for entry '{entry[1:]}': {ve}")
                            continue  # Skip this entry if number conversion fails

                        data.append((date, *numbers))  # Store as a tuple (date, number1, number2, ...)

                except Exception as e:
                    print(f"Error processing file {csvFile}: {e}")

        # Sort the data by date
        data.sort(key=lambda x: x[0], reverse=False)  # Sort by the date (first element of the tuple)

        #print("Data: ", data)

        # Convert the sorted data into a NumPy array
        sorted_data = np.array(data)

        #print("Sorted data: ", sorted_data)

        # If you want to separate the date and numbers into different arrays
        dates = sorted_data[:, 0]  # Dates
        numbers = sorted_data[:, 1:].astype(int)  # Numbers as integers (multi-label data)

        # Replace all -1 values with 0 (or you can remove them if it's not needed)
        numbers[numbers == -1] = 0

        #print("length of data: ", len(numbers))
        #print("shape of data: ", numbers.shape)


        return numbers

    def create_sequences(self, data, window_size=10):
        X, y = [], []
        for i in range(len(data) - window_size):
            X.append(data[i:i + window_size])       # window of draws
            y.append(data[i + window_size])         # next draw
        return np.array(X), np.array(y)

    
    def generatePredictionTextFile(self, path):
        print("Generating text file with latest predictions")
        latestPredictionFile = os.path.join(os.getcwd(), "latestPrediction.txt")

        if os.path.exists(latestPredictionFile):
            os.remove(latestPredictionFile)

        for folder in os.listdir(path):
            #print(folder)
            folder_path = os.path.join(path, folder)
            # Get all JSON files in the folder
            files = [f for f in os.listdir(folder_path) if f.endswith('.json')]
            
            # Parse dates from the filenames and find the latest
            latest_file = None
            latest_date = None
            
            for file in files:
                try:
                    # Extract the date from the filename and parse it
                    date_part = file.split('.')[0]  # Assuming format: YYYY-MM-DD.json
                    file_date = datetime.strptime(date_part, "%Y-%m-%d")
                    
                    # Update the latest file if this one is more recent
                    if latest_date is None or file_date > latest_date:
                        latest_date = file_date
                        latest_file = file
                except ValueError:
                    # Ignore files with invalid date formats
                    continue

            if latest_file is not None:
                # Opening JSON file
                with open(os.path.join(path, folder, latest_file), 'r') as openfile:
                
                    # Reading from json file
                    predictionFObject = json.load(openfile)

                with open(latestPredictionFile, "a+") as myfile:
                    myfile.write("{}:\n".format(folder))
                    myfile.write("{}\n".format(predictionFObject["newPrediction"]))
                    myfile.write("\n")
                    myfile.write("\n")

    
    def git_push(self, commit_message="saving last predictions"):
        try:
            # Stage all changes
            subprocess.run(["git", "add", "-A"], check=True)

            # Commit changes
            subprocess.run(["git", "commit", "-m", f"{commit_message}"], check=True)

            # Push changes
            subprocess.run(["git", "push"], check=True)

            print("Changes have been pushed successfully!")
        except subprocess.CalledProcessError as e:
            print(f"An error occurred while executing Git commands: {e}")
        except Exception as e:
            print(f"Unexpected error: {e}")

    def git_pull(self):
        try:
            subprocess.run(["git", "fetch"], check=True)

            subprocess.run(["git", "pull"], check=True)

            print("Got latest changes")
        except Exception as e:
            print("Failed to get latest changes")

    def extractFeaturesFromJsonForRefinement(self, jsonFileOrDir, num_classes=80, numbersLength=20):
        """
            Function to extract features for training a refinement model
            Can be a folder containing json files or a single file
        """
        X = []
        y = []
        if os.path.isdir(jsonFileOrDir):
            for file in sorted(os.listdir(jsonFileOrDir)):
                if file.endswith(".json"):
                    with open(os.path.join(jsonFileOrDir, file), "r") as f:
                        data = json.load(f)

                    if "currentPredictionRaw" not in data or not data["currentPredictionRaw"]:
                        print(f"Skipping {file} - No valid 'currentPredictionRaw' data.")
                        continue
                    
                    raw_probs = np.array(data["currentPredictionRaw"])
                    
                    """
                    # Ensure correct shape before reshaping
                    if raw_probs.size != numbersLength * num_classes:
                        print(f"Skipping {file} - Unexpected shape {raw_probs.shape}")
                        continue
                    """
                    
                    raw_probs = raw_probs.reshape(numbersLength, num_classes)

                    if "realResult" not in data or not data["realResult"]:
                        print(f"Skipping {file} - No valid 'realResult' data.")
                        continue

                    actual_result = data["realResult"]
                    real_result_vector = np.zeros((numbersLength, num_classes))

                    for i, num in enumerate(actual_result):
                        if 1 <= num <= num_classes:  # Ensure number is within valid range
                            real_result_vector[i, num - 1] = 1  # One-hot encode
                    
                    X.append(raw_probs)
                    y.append(real_result_vector)


        elif os.path.isfile(jsonFileOrDir):
            if jsonFileOrDir.endswith(".json"):
                with open(os.path.join(jsonFileOrDir), "r") as f:
                    data = json.load(f)

                if "currentPredictionRaw" not in data or not data["currentPredictionRaw"]:
                    print(f"Skipping {jsonFileOrDir} - No valid 'currentPredictionRaw' data.")
                    return
                
                raw_probs = np.array(data["currentPredictionRaw"])
                
                # Ensure correct shape before reshaping
                """
                if raw_probs.size != numbersLength * num_classes:
                    print(f"Skipping {jsonFileOrDir} - Unexpected shape {raw_probs.shape}")
                    return
                """
                
                raw_probs = raw_probs.reshape(numbersLength, num_classes)

                if "realResult" not in data or not data["realResult"]:
                    print(f"Skipping {jsonFileOrDir} - No valid 'realResult' data.")
                    return

                actual_result = data["realResult"]
                real_result_vector = np.zeros((numbersLength, num_classes))

                for i, num in enumerate(actual_result):
                    if 1 <= num <= num_classes:  # Ensure number is within valid range
                        real_result_vector[i, num - 1] = 1  # One-hot encode
                
                X.append(raw_probs)
                y.append(real_result_vector)

        return np.array(X), np.array(y)  # Both X and y now have compatible shapes
    
    def extractFeaturesFromJsonForDetermineTopPrediction(self, jsonFileOrDir, num_classes=80, numbersLength=20):
        """
            Function to extract features for training a refinement model
            Can be a folder containing json files or a single file
        """
        X = []
        y = []
        if os.path.isdir(jsonFileOrDir):
            for file in sorted(os.listdir(jsonFileOrDir)):
                if file.endswith(".json"):
                    with open(os.path.join(jsonFileOrDir, file), "r") as f:
                        data = json.load(f)

                    if "currentPredictionRaw" not in data:
                        print(f"⚠ Warning: No 'currentPredictionRaw' in {file}")
                        continue
                    
                    raw_probs = np.array(data["currentPredictionRaw"])
                    
                    if raw_probs.size == 0:
                        print(f"⚠ Warning: Empty probability array in {file}")
                        continue

                    # Debug: Print shape of `raw_probs`
                    #print(f"Processing {file}, shape: {raw_probs.shape}")

                    # Ensure raw_probs has expected shape (numbersLength, num_classes)
                    if raw_probs.shape[0] != numbersLength or raw_probs.shape[1] != num_classes:
                        print(f"⚠ Unexpected shape {raw_probs.shape} in {file}")
                        continue

                    # Feature Extraction
                    mean_probs = np.mean(raw_probs, axis=0)  # Average probability per number
                    max_probs = np.max(raw_probs, axis=0)    # Maximum probability per number
                    sum_probs = np.sum(raw_probs, axis=0)    # Sum of probabilities per number

                    # Combine features
                    features = np.concatenate([mean_probs, max_probs, sum_probs])

                    # Ensure actual result exists
                    if "realResult" not in data or len(data["realResult"]) == 0:
                        print(f"⚠ Warning: No realResult in {file}")
                        continue
                    
                    actual_result = data["realResult"]  # This is a list of actual drawn numbers

                    # Convert realResult into a one-hot encoded vector (shape: (num_classes,))
                    real_result_vector = np.zeros(num_classes)  # num_classes possible numbers
                    for num in actual_result:
                        real_result_vector[num - 1] = 1  # Convert numbers (1 - num_classes) to index (0 - (num_classes-1))

                    X.append(features)
                    y.append(real_result_vector)  # Now y is a probability-like distribution
        elif os.path.isfile(jsonFileOrDir):
            if jsonFileOrDir.endswith(".json"):
                with open(os.path.join(jsonFileOrDir), "r") as f:
                    data = json.load(f)

                if "currentPredictionRaw" not in data:
                    print(f"⚠ Warning: No 'currentPredictionRaw' in {jsonFileOrDir}")

                
                raw_probs = np.array(data["currentPredictionRaw"])
                
                if raw_probs.size == 0:
                    print(f"⚠ Warning: Empty probability array in {jsonFileOrDir}")


                # Debug: Print shape of `raw_probs`
                #print(f"Processing {jsonFileOrDir}, shape: {raw_probs.shape}")

                # Ensure raw_probs has expected shape (numbersLength, num_classes)
                if raw_probs.shape[0] != numbersLength or raw_probs.shape[1] != num_classes:
                    print(f"⚠ Unexpected shape {raw_probs.shape} in {jsonFileOrDir}")


                # Feature Extraction
                mean_probs = np.mean(raw_probs, axis=0)  # Average probability per number
                max_probs = np.max(raw_probs, axis=0)    # Maximum probability per number
                sum_probs = np.sum(raw_probs, axis=0)    # Sum of probabilities per number

                # Combine features
                features = np.concatenate([mean_probs, max_probs, sum_probs])

                # Ensure actual result exists
                if "realResult" not in data or len(data["realResult"]) == 0:
                    print(f"⚠ Warning: No realResult in {jsonFileOrDir}")
                
                actual_result = data["realResult"]  # This is a list of actual drawn numbers

                # Convert realResult into a one-hot encoded vector (shape: (num_classes,))
                real_result_vector = np.zeros(num_classes)  # num_classes possible numbers
                for num in actual_result:
                    real_result_vector[num - 1] = 1  # Convert numbers (1 - num_classes) to index (0 - (num_classes-1))

                X.append(features)
                y.append(real_result_vector)  # Now y is a probability-like distribution

        return np.array(X), np.array(y)  # Both X and y now have compatible shapes
    
    def getTopPredictions(self, predictions, labels, num_top=20):
        """
        Extracts the top N most probable numbers from the model output.

        :param predictions: Model output (probability distribution of shape (batch_size, 80)).
        :param labels: The corresponding numbers (1-80 for Keno).
        :param num_top: Number of top predictions to extract.
        :return: List of top N numbers for each prediction.
        """
        top_numbers = []
        
        for prediction in predictions:
            # Get indices of top N probabilities
            top_indices = np.argsort(prediction)[-num_top:]  # Indices of top 20 numbers
            top_numbers.append([labels[i] for i in top_indices])  # Convert indices to numbers

        return top_numbers


    def count_number_frequencies(self, dataPath):
        """
        Count the frequency of each number in all CSV files within the specified folder and normalize the frequencies.

        Parameters
        ----------
        dataPath : str
            Path to the folder containing CSV files with historical data.

        Returns
        -------
        dict
            A dictionary where keys are numbers and values are their normalized frequencies.
        """
        # Initialize a dictionary to store number frequencies
        number_frequencies = {}

        # Iterate over all CSV files in the folder
        for csvFile in os.listdir(dataPath):
            if csvFile.endswith(".csv"):
                try:
                    # Construct full file path
                    file_path = os.path.join(dataPath, csvFile)

                    # Load data from the file: its rows, 2-D whatever it holds (18 Dec 2026, as in load_data)
                    csvData = read_year_rows(file_path)

                    # Process each entry in the CSV data
                    for entry in csvData:
                        # Skip the date and convert the rest to integers
                        try:
                            numbers = self.csv_values_to_ints(entry[1:], dataPath)
                        except ValueError as ve:
                            print(f"Number conversion error for entry '{entry[1:]}': {ve}")
                            continue

                        # Joker+: the zodiac code shares values with the
                        # digits (a code 3 is not a digit 3), so it is kept
                        # out of this pooled digit frequency.
                        if is_jokerplus(dataPath) and len(numbers) > 6:
                            numbers = numbers[:6]

                        # Update the frequency count for each number
                        for number in numbers:
                            if number in number_frequencies:
                                number_frequencies[number] += 1
                            else:
                                number_frequencies[number] = 1

                except Exception as e:
                    print(f"Error processing file {csvFile}: {e}")

        # Normalize the frequencies
        total_counts = sum(number_frequencies.values())
        normalized_frequencies = {number: count / total_counts for number, count in number_frequencies.items()}

        return normalized_frequencies


    def count_number_frequencies_from_new_prediction(self, json_data, model_scores=None, game=""):
        """
        Count normalized frequencies of numbers in 'newPrediction' field from the given JSON structure.

        Parameters
        ----------
        json_data : dict
            Dictionary parsed from a JSON containing 'newPrediction' with model predictions.
        model_scores : dict, optional
            Maps a model's "name" (as used in each newPrediction entry) to its
            own Hyperopt/Backtester score (e.g. hits_avg or profit_total), so
            better-performing models get more weight in the combined vote
            instead of every model counting equally. This only affects the
            combined numberFrequency view - it does not filter, reorder, or
            otherwise change any individual model's own prediction. Missing or
            absent scores (e.g. LSTM/xgboost, or when model_scores is None)
            fall back to a neutral weight of 1, i.e. today's unweighted count.

        Returns
        -------
        dict
            A dictionary where keys are numbers and values are their normalized weighted frequencies.
        """
        model_scores = model_scores or {}
        weight_for = self._build_model_weight_lookup(model_scores)

        number_frequencies = {}

        # Special-column games: only the MAIN numbers are counted. The
        # appended star/dream/viking - and for jokerplus the zodiac code -
        # would otherwise be pooled with the mains (a Kreeft code 3 is not a
        # digit 3), skewing the frequency chart and the weighted vote. A row
        # longer than the game's main count carries its specials at the end
        # (RL rows / keno subsets are shorter and pass through whole).
        specialCount = next(
            (count for g, count in self.SPECIAL_COLUMN_COUNTS.items() if game and g in game), 0)
        mainCount = None
        if specialCount > 0:
            lengths = [len(m["predictions"][0]) for m in json_data.get("newPrediction", [])
                       if m.get("predictions") and m["predictions"][0]]
            if lengths:
                mainCount = max(lengths) - specialCount

        # Iterate through each model's predictions in 'newPrediction'
        for model in json_data.get("newPrediction", []):
            weight = weight_for(model.get("name"))
            predictions = model.get("predictions", [])
            for pred_set in predictions:
                numbers = pred_set
                if mainCount is not None and len(pred_set) > mainCount:
                    numbers = pred_set[:-specialCount]
                for number in numbers:
                    number_frequencies[number] = number_frequencies.get(number, 0) + weight

        # Normalize frequencies
        total_counts = sum(number_frequencies.values())
        normalized_frequencies = {
            number: count / total_counts for number, count in number_frequencies.items()
        }

        return normalized_frequencies


    def _build_model_weight_lookup(self, model_scores):
        """
        Shared by count_number_frequencies_from_new_prediction and
        count_number_frequencies_by_position: min-max scales scores to a
        [1, 2] weight range so every model still contributes at least the old
        neutral weight of 1 - a poorly scoring model isn't zeroed out, just
        outweighted by better ones. Unscored models (not in model_scores) get
        the same neutral weight of 1.
        """
        scored_values = list(model_scores.values())
        score_min = min(scored_values) if scored_values else 0
        score_max = max(scored_values) if scored_values else 0
        score_range = score_max - score_min

        def weight_for(model_name):
            score = model_scores.get(model_name)
            if score is None or score_range == 0:
                return 1.0
            return 1.0 + (score - score_min) / score_range

        return weight_for


    def count_number_frequencies_by_position(self, json_data, main_count, model_scores=None):
        """
        Like count_number_frequencies_from_new_prediction, but splits each
        model's main prediction row (predictions[0]) into its first
        main_count numbers vs whatever comes after (a game's special
        column(s) - Euromillions star numbers, EuroDreams dream number,
        VikingLotto super viking - see Predictor.py's SPECIAL_COLUMN_COUNTS),
        counting weighted votes separately for each range. Without this, a
        combined ensemble ticket built from one flat vote lets main-range
        numbers crowd out the special slot(s), producing an out-of-range
        special number - unlike every individual model, which already keeps
        the two separate via Helpers.run_model_with_special_column.

        Subset rows (predictions[1:], only ever populated for Keno, which has
        no special columns) are ignored here - only the main ticket carries
        positional meaning.

        Returns
        -------
        (main_frequencies, special_frequencies) : tuple of dict
            special_frequencies is empty if main_count covers the whole row
            (no special columns for this game).
        """
        model_scores = model_scores or {}
        weight_for = self._build_model_weight_lookup(model_scores)

        main_frequencies = {}
        special_frequencies = {}

        for model in json_data.get("newPrediction", []):
            predictions = model.get("predictions", [])
            if not predictions:
                continue

            weight = weight_for(model.get("name"))
            main_row = predictions[0][:main_count]
            special_row = predictions[0][main_count:]

            for number in main_row:
                main_frequencies[number] = main_frequencies.get(number, 0) + weight
            for number in special_row:
                special_frequencies[number] = special_frequencies.get(number, 0) + weight

        return main_frequencies, special_frequencies

    def rank_normalised_scores(self, scores, low, high):
        """
        {number: rank share in [0, 1]} for every number of low..high, from a
        row's own {number: score} (keys as ints or as the strings a day file
        stores): 0 for the lowest score, 1 for the highest, tied scores the
        mean of the places they share, and a number the row did not score (or
        scored non-finite) tied below every scored one. A row whose scores
        are all the same gives every number 0.5 and so moves no vote.

        This is what a member contributes to the vote rows since 2026-12-22
        (count_vote_scores): only the order of its scores counts, so a row
        that scores in probabilities, one in counts and one in votes weigh
        alike, and nothing of a row's scale or of how peaked it is carries
        over.
        """
        low, high = int(low), int(high)
        size = high - low + 1
        if size <= 1:
            return {low: 0.5} if size == 1 else {}
        values = np.full(size, -np.inf)
        for key, value in (scores or {}).items():
            try:
                number, value = int(key), float(value)
            except (TypeError, ValueError):
                continue
            if low <= number <= high and math.isfinite(value):
                values[number - low] = value
        _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        # the places 0..size-1 in score order; a group of ties shares the mean of its places
        first = np.concatenate(([0], np.cumsum(counts)[:-1]))
        shares = (first + (counts - 1) / 2.0) / (size - 1)
        return {low + index: float(shares[group]) for index, group in enumerate(np.asarray(inverse).ravel())}

    def count_vote_scores(self, json_data, main_count, model_scores=None, row_ranks=None):
        """
        The vote of the vote rows on a set game (decided 2026-12-22, second
        audit): (main_scores, special_frequencies) like
        count_number_frequencies_by_position, but a row named in row_ranks
        ({row name: {number: rank share over the game's whole main range}},
        rank_normalised_scores through src/VoteRows.vote_ranks) adds its
        weight x that share to EVERY number of the range instead of its
        weight to the numbers of its ticket.

        Why: counting ticket membership let the tickets' shared structure
        decide the vote. On a sorted game every per-position row's ticket
        carries the modes of the order statistics (1, 4, 11, ..., 70 on
        keno), so the keno vote held 1 and 70 on 60 of 60 days and its
        5-number sub-selection held one of them on 60 of 60 (fair 8.3), and
        the lotto vote shared 3.2 of 6 numbers with the OrderStatistics
        Baseline (chance 0.8). A row's own ranking over the whole range - for
        a per-position row the inclusion probability summed over the
        positions, flat on a fair table - says what the row sees.

        A row without an entry in row_ranks (it left no scores: the
        HybridStatisticalModel, a day file from before 8 Nov 2026) votes its
        ticket's membership as before, weight x 1 per ticket number. The
        special columns are always voted by membership: the rows' scores
        cover the main numbers only. With no row_ranks at all the result is
        count_number_frequencies_by_position's.

        The dict's order is the vote's tie-break (build_weighted_ensemble_
        prediction keeps the first of equals): the ticket numbers in the
        order the rows gave them, as before, then the rest of the range.
        """
        if not row_ranks:
            return self.count_number_frequencies_by_position(json_data, main_count, model_scores=model_scores)
        weight_for = self._build_model_weight_lookup(model_scores or {})
        main_scores = {}
        special_frequencies = {}
        voters = []
        for model in json_data.get("newPrediction", []):
            predictions = model.get("predictions", [])
            if not predictions:
                continue
            weight = weight_for(model.get("name"))
            ranks = row_ranks.get(model.get("name"))
            voters.append((weight, ranks, predictions[0][:main_count]))
            for number in predictions[0][:main_count]:
                main_scores.setdefault(number, 0.0)
            for number in predictions[0][main_count:]:
                special_frequencies[number] = special_frequencies.get(number, 0) + weight
        for weight, ranks, main_row in voters:
            if ranks:
                for number, share in ranks.items():
                    main_scores[number] = main_scores.get(number, 0.0) + weight * share
            else:
                for number in main_row:
                    main_scores[number] = main_scores.get(number, 0.0) + weight
        return main_scores, special_frequencies


    def build_weighted_ensemble_prediction(self, number_frequencies, ticket_size, sorted_prediction=True, name="WeightedEnsemble Model"):
        """
        Turns the (optionally score-weighted) numberFrequency vote into an
        actual ticket - the ticket_size numbers with the highest combined
        vote - so it can be shown as its own row in the Model table
        (newPrediction), next to every individual model's own prediction,
        instead of only existing as a separate chart.

        Note: this only makes sense for non-positional games. Pick3 predicts
        digits in drawn order, and a frequency vote across models has no
        notion of position, so callers should skip this for Pick3.

        Parameters
        ----------
        number_frequencies : dict
            Output of count_number_frequencies_from_new_prediction.
        ticket_size : int
            How many numbers the ticket should contain (e.g. the draw size).
        sorted_prediction : bool
            Whether to sort the resulting ticket ascending (matches how the
            other non-positional models format their predictions).

        Returns
        -------
        dict or None
            {"name": name, "predictions": [[...]]}, or None if there isn't
            enough data to build a ticket_size-length ticket.
        """
        if not number_frequencies or ticket_size <= 0:
            return None

        top_numbers = sorted(number_frequencies, key=number_frequencies.get, reverse=True)[:ticket_size]

        if len(top_numbers) < ticket_size:
            return None

        top_numbers = [int(n) for n in top_numbers]
        if sorted_prediction:
            top_numbers = sorted(top_numbers)

        return {"name": name, "predictions": [top_numbers]}


    def generate_subset_from_scores(self, number_scores, ticket_numbers, subset_size, mode="softmax", temperature=0.5):
        """
        Shared subset generator: picks subset_size numbers out of a scored
        ticket, for callers (WeightedEnsemble Model, MetaLearner Model, or any
        future model/method) that already have a {number: score} dict rather
        than the raw vote/probability arrays each individual model's own
        generate_best_subset works from. Currently only used for Keno, the
        only game with sub-selections (5-10 out of 20).

        Parameters
        ----------
        number_scores : dict
            {number: score}, higher = more likely. Only numbers already in
            ticket_numbers are considered (a subset is a subset of the full
            ticket, not a re-ranking over the whole game range).
        ticket_numbers : list
            The full ticket (e.g. the 20 Keno numbers) to select from.
        subset_size : int
        mode : str
            "top" - deterministic top-N by score (always the same numbers for
            a given score dict - maximizes expected hits, zero diversity).
            "softmax" (default) - probability-weighted sample without
            replacement using softmax(score/temperature) as weights, the same
            idea as Markov's own softmax-temperature subset selection: still
            favors higher-scored numbers but keeps some variation between
            runs instead of always producing the identical subset.
        temperature : float
            Only used for mode="softmax". Lower = closer to deterministic
            top-N; higher = closer to a uniform random subset.

        Returns
        -------
        list
            sorted list of subset_size ints, or the full ticket_numbers list
            if there aren't enough numbers to form a subset.
        """
        # dict.fromkeys: a ticket with a repeated number must not weight that
        # number twice (set-game DL tickets are de-duplicated since 21 Dec 2026,
        # src/DeepLearningDecode.py; kept as a guard for any other caller)
        candidates = list(dict.fromkeys(int(n) for n in ticket_numbers if n in number_scores))
        if len(candidates) < subset_size:
            candidates = list(dict.fromkeys(int(n) for n in ticket_numbers))
        if len(candidates) <= subset_size:
            return sorted(candidates)

        if mode == "top":
            chosen = sorted(candidates, key=lambda n: number_scores.get(n, 0), reverse=True)[:subset_size]
            return sorted(int(n) for n in chosen)

        scores = np.array([number_scores.get(n, 0) for n in candidates], dtype=float)
        temperature = max(temperature, 1e-3)
        probabilities = scipy.special.softmax(scores / temperature)
        chosen = np.random.choice(candidates, size=subset_size, replace=False, p=probabilities)
        return sorted(int(n) for n in chosen)


    def calculate_profit(self, name, path):
        """
        The profit of a model over the day files of data/hyperOptCache/<name>: each file's currentPrediction
        against its realResult. The deep-learning tuner totals its tickets with src/BacktestBook.unit_total since
        17 Dec 2026; this stays as the reference that module's self-check compares it with.
        """

        json_dir = os.path.join(path, "data", "hyperOptCache", name)
        if not os.path.exists(json_dir):
            print(f"Directory does not exist: {json_dir}")
            return

        total_profit = 0

        for filename in os.listdir(json_dir):
            if filename.endswith(".json"):
                filepath = os.path.join(json_dir, filename)
                with open(filepath, "r") as file:
                    data = json.load(file)

                    real_result = data.get("realResult", [])
                    real_result_set = set(real_result)
                    model_predictions = data.get("currentPrediction", [])

                    # We need to calculate the lost even at winning. Because the ticket costs needs to be deducted

                    for model in model_predictions:
                        for prediction in model["predictions"]:
                            # For keno, pick3 and jokerplus the profits can be calculated. For others we check the matches
                            if "keno" in name:
                                profit = self.keno_ticket_profit(prediction, real_result_set)
                                if profit is not None:
                                    total_profit += profit
                            elif "pick3" in name:
                                profit = self.pick3_ticket_profit(prediction, real_result)
                                if profit is not None:
                                    total_profit += profit
                            elif is_jokerplus(name):
                                # 7-value row [digits + sign] against the
                                # 7-value result; positional runs + sign.
                                profit = self.jokerplus_ticket_profit(prediction, real_result)
                                if profit is not None:
                                    total_profit += profit
                            else:
                                # Main-pool hits only: a pooled intersection let
                                # special-column values (and lotto's unplayed
                                # bonus) count as hits, rewarding hyperopt for
                                # the wrong thing.
                                realMainCount, specialCount = self.main_special_split(name, real_result)
                                mains, _ = self.split_ticket(prediction, realMainCount, specialCount)
                                matches = len(set(map(int, mains)) & set(map(int, real_result[:realMainCount])))
                                total_profit += matches
        #print("Total profit: ", total_profit)
        return total_profit
    
    def cleanupDatabase(self, storage_url):

        # Connect to the existing storage
        storage = optuna.storages.RDBStorage(url=storage_url)

        # Load all studies
        studies = optuna.get_all_study_summaries(storage=storage)

        if not studies:
            print("No studies found. Nothing to delete.")
            return

        print(f"Found {len(studies)} studies. Deleting all...")

        # Delete all studies
        for s in studies:
            print(f"Deleting study: {s.study_name}")
            optuna.delete_study(study_name=s.study_name, storage=storage)

        print("All studies deleted successfully.")

    def str2bool(self, v):
        if isinstance(v, bool):
            return v
        if v.lower() in ('yes', 'true', 't', '1'):
            return True
        elif v.lower() in ('no', 'false', 'f', '0'):
            return False
        else:
            raise argparse.ArgumentTypeError('Boolean value expected.')


def _self_check():
    """
    python3 -m src.Helpers - the one property of score_numbers_from_prediction
    that must not regress: on the exact order-statistic table of a fair
    20-of-70 draw (P(i-th smallest = n)) every number scores the same 20/70,
    so no edge number is preferred; the maximum over the positions - the
    read-out until 8 Oct 2026 - would put 1 and 70 first at 2/7 each.
    """
    from math import comb
    N, K = 70, 20
    table = np.array([[comb(n - 1, i - 1) * comb(N - n, K - i) / comb(N, K) for n in range(1, N + 1)]
                      for i in range(1, K + 1)])
    assert np.allclose(table.sum(axis=1), 1.0), "each position's row must be a distribution"
    labels = list(range(1, N + 1))
    helpers = Helpers()
    scores = helpers.score_numbers_from_prediction(table, labels)
    values = np.array([scores[n] for n in labels])
    assert np.allclose(values, K / N, atol=1e-9), f"a fair draw must score every number {K/N:.4f}: {values.min():.4f}-{values.max():.4f}"
    top5_max = sorted(labels, key=lambda n: -table[:, n - 1].max())[:5]
    assert all(n <= 3 or n >= 68 for n in top5_max), f"the old maximum read-out should prefer the edges: {top5_max}"
    # a row that believes in one number more than the fair table ranks it first
    tilted = table.copy()
    tilted[:, 34] *= 1.05
    tilted /= tilted.sum(axis=1, keepdims=True)
    ranked = sorted(labels, key=lambda n: -helpers.score_numbers_from_prediction(tilted, labels)[n])
    assert ranked[0] == 35, ranked[:5]
    # top-k subsets from the inclusion score are nested and never weigh a repeated ticket number twice
    ticket = [1, 4, 10, 10, 15, 35, 42, 56, 63, 70]
    subsets = [helpers.generate_subset_from_scores(helpers.score_numbers_from_prediction(tilted, labels), ticket, k, mode="top")
               for k in (5, 6, 7)]
    assert all(set(a) <= set(b) for a, b in zip(subsets, subsets[1:])), subsets
    assert all(len(set(s)) == len(s) for s in subsets), subsets
    assert 35 in subsets[0], subsets[0]
    # eurodreams' boosting labels are its 1-40 main range, whatever load_data gave; a folder that is no game keeps it
    assert list(helpers.main_number_labels("data/trainingData/eurodreams", np.arange(1, 51))) == list(range(1, 41))
    assert list(helpers.main_number_labels("data/trainingData/lotto", np.arange(1, 46))) == list(range(1, 46))
    assert list(helpers.main_number_labels("data/trainingData/elsewhere", np.arange(1, 51))) == list(range(1, 51))
    # the era of a game is found by its folder, not by a substring of the path
    assert str(helpers.era_start("data/trainingData/lotto").date()) == "2011-10-01"
    assert helpers.era_start("data/trainingData/vikinglotto") is None, "vikinglotto must not inherit lotto's era"
    assert str(helpers.era_start("/x/data/trainingData/keno/").date()) == "2008-03-09" and helpers.era_start("data/trainingData/pick3") is None
    print("Helpers self-check passed: inclusion score is flat on a fair order-statistic table;"
          " a tilted number ranks first; top-k subsets nested and de-duplicated")
    _leap_day_check(helpers)
    _special_era_check(helpers)
    _label_range_check(helpers)


def _label_range_check(helpers):
    """
    The games' label ranges (2026-12-22). MAIN_NUMBER_RANGES is the one table of the main range:
    (1) get_unique_labels answers it for every lottery game, by the game's folder and by a bare name - EuroDreams
        1-40 (1-50 until 2026-12-22: ten classes no draw can show), Vikinglotto never Lotto's, a market game its ten
        bins, a folder that is no game 1-50 - and a game's name higher up in the path does not change the answer;
    (2) load_data on a small EuroDreams history gives 40 classes to the deep-learning rows and labels 1-40 to the
        statistical rows, and refuses a main number above 40 as it refuses 46 in a Lotto file;
    (3) every other copy of a range in the repository says the same: HyperoptStatistics.GAME_CONFIG and
        HyperoptBoost.GAME_CONFIG (read from their source), src/RowChance.GAMES, src/CouncilTicket.GAMES (its special
        ranges against special_rule_labels) and the number grid of the web pages (NUMBER_MAX);
    (4) the draws of the current era in data/trainingData show exactly that range, main numbers and specials.
    """
    import ast
    import re
    import tempfile
    try:
        from src import RowChance, CouncilTicket
    except ImportError:  # run from within src/
        import RowChance, CouncilTicket
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rules = helpers.MAIN_NUMBER_RANGES
    span = lambda labels: (int(min(labels)), int(max(labels)))

    # (1) the labels are the table's
    assert list(helpers.get_unique_labels("data/trainingData/eurodreams")) == list(range(1, 41)), \
        "EuroDreams draws 6 of 1-40: forty main labels"
    assert list(helpers.get_unique_labels("data/trainingData/eurodreams", special=True)) == [1, 2, 3, 4, 5]
    for game, (low, high) in rules.items():
        for path in (os.path.join("data", "trainingData", game), os.path.join(os.sep, "x", "data", "hyperOptCache", "pinned", game), game,
                     os.path.join(os.sep, "work", "eurodreams-copy", "data", "trainingData", game)):
            assert list(helpers.get_unique_labels(path)) == list(range(low, high + 1)), (path, span(helpers.get_unique_labels(path)))
            assert helpers.game_of(path) == game, (path, helpers.game_of(path))
    assert span(helpers.get_unique_labels("data/trainingData/vikinglotto")) == (1, 48) != span(helpers.get_unique_labels("data/trainingData/lotto"))
    for market in MARKET_GAMES:
        assert list(helpers.get_unique_labels(os.path.join("data", "trainingData", market))) == list(range(MARKET_BINS)), market
        assert helpers.game_of(os.path.join("data", "trainingData", market)) == market
    assert helpers.game_of("/tmp/tmpab12") is None and list(helpers.get_unique_labels("/tmp/tmpab12")) == list(range(1, 51))
    assert helpers.game_of("keno_twoYears") == "keno" and helpers.game_of("x/sharesweek-copy") == "sharesweek", "a name inside a text"
    assert helpers.game_of("/x/lotto-controls/keno-synthetic") == "keno" and helpers.game_of("/x/eurodreams-copy/vikinglotto-b") == "vikinglotto", \
        "no folder is a game: the name that ends last in the text, the longest at one place"
    assert helpers.game_of(os.path.join("data", "controls", "eurodreams", "synthetic-seed1")) == "eurodreams", "a control history's folder"
    # the special labels follow the game's folder too, whatever the path holds higher up
    assert span(helpers.get_unique_labels("/work/eurodreams-copy/data/trainingData/euromillions", special=True)) == (1, 12)
    assert span(helpers.get_unique_labels("/work/eurodreams-copy/data/trainingData/lotto", special=True)) == (1, 50), "no special column: as before"
    assert set(helpers.SPECIAL_UNIQUE_LABELS) == set(helpers.SPECIAL_COLUMN_COUNTS) <= set(rules)
    assert all(set(labels) <= set(helpers.SPECIAL_UNIQUE_LABELS[game]) for game, labels in helpers.SPECIAL_ERA_LABELS.items())

    # (2) what the rows are given
    with tempfile.TemporaryDirectory() as scratch:
        def history(game, header, draws, under=""):
            folder = os.path.join(scratch, under, game)
            os.makedirs(folder, exist_ok=True)
            with open(os.path.join(folder, f"{game}-gamedata-NL-2026.csv"), "w", encoding="utf-8") as handle:
                handle.write(header + "\n" + "".join(f"2026-01-{day + 1:02d};" + ";".join(str(v) for v in draw) + "\n"
                                                     for day, draw in enumerate(draws)))
            return folder

        dreams_header = "Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Nummer 6;DreamNumber"
        draws = [[1 + d, 7 + d, 13 + d, 19 + d, 25 + d, 31 + d, 1 + d % 5] for d in range(10)]     # 1 ... 40, dream 1-5
        folder = history("eurodreams", dreams_header, draws)
        whole = helpers.load_data(folder)
        assert whole[6] == 40 and list(whole[7]) == list(range(1, 41)) and whole[3].shape[2] == 40, \
            f"the deep-learning rows' main head has forty classes: {whole[6]}"
        assert list(helpers.load_data(folder, skipLastColumns=1)[7]) == list(range(1, 41)), "the statistical rows' label range"
        assert list(helpers.load_data(folder, specialColumnCount=1)[7]) == [1, 2, 3, 4, 5]
        # ... also under a folder that carries a special-column game's name (a scratch copy): the special count is
        # read by the game's folder, as the labels are. Read as a substring of the path, with the labels by folder,
        # such a Lotto history found EuroDreams' special count and lost the strict encoder (2026-12-22).
        for under in ("", os.path.join("eurodreams-copy", "data", "trainingData"), os.path.join("jokerplus-x", "vikinglotto-y")):
            for game, header, draw in (("eurodreams", dreams_header, [1, 2, 3, 4, 5, 41, 1]),
                                       ("lotto", "Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Nummer 6;Bonus", [1, 2, 3, 4, 5, 46, 7])):
                try:
                    helpers.load_data(history(game, header, draws + [draw], under))
                    raise AssertionError(f"{game} under '{under}': a main number above the game's range must be refused")
                except ValueError:
                    pass
        # Joker+ keeps its tolerant pooled encoder (the zodiac codes 10 and 11 lie outside the digits' 0-9), wherever it lies
        joker_draws = [[(d + k) % 10 for k in range(6)] + [10 + d % 2] for d in range(10)]
        for under in ("", "lotto-copy"):
            joker = helpers.load_data(history("jokerplus", "Datum;C1;C2;C3;C4;C5;C6;Sign", joker_draws, under))
            assert joker[6] == 10 and list(joker[7]) == list(range(10)), f"Joker+ under '{under}': ten digit classes, the sign tolerated"

    # (3) the other tables of the repository
    def source_table(file_name, name="GAME_CONFIG"):
        with open(os.path.join(root, file_name)) as handle:
            tree = ast.parse(handle.read())
        return next(ast.literal_eval(node.value) for node in tree.body
                    if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets))

    bins = (0, MARKET_BINS - 1)
    tuned = source_table("HyperoptStatistics.py")
    for file_name in ("HyperoptStatistics.py", "HyperoptBoost.py"):
        config = source_table(file_name)
        assert set(config) - set(MARKET_GAMES) == set(rules), f"{file_name}: the lottery games of GAME_CONFIG are {sorted(rules)}"
        for game, cfg in config.items():
            expected = rules[game] if game in rules else bins
            assert (cfg["min"], cfg["max"]) == expected, f"{file_name} GAME_CONFIG {game}: {cfg['min']}-{cfg['max']}, the rule is {expected}"
            assert cfg["special_column_count"] == helpers.SPECIAL_COLUMN_COUNTS.get(game, 0), f"{file_name} GAME_CONFIG {game}: special columns"
    for game, (kind, low, high, _) in RowChance.GAMES.items():
        expected = bins if kind == "market" else rules.get(game)
        assert (low, high) == expected and (kind == "market") == (game in MARKET_GAMES), f"RowChance.GAMES {game}: {low}-{high}, the rule is {expected}"
    assert set(RowChance.GAMES) == set(rules) | set(MARKET_GAMES)
    assert set(CouncilTicket.GAMES) == set(rules), "the council's games are the lottery games"
    for game, spec in CouncilTicket.GAMES.items():
        assert (spec["lo"], spec["hi"]) == rules[game], f"CouncilTicket.GAMES {game}: {spec['lo']}-{spec['hi']}, the rule is {rules[game]}"
        count = helpers.SPECIAL_COLUMN_COUNTS.get(game, 0)
        expected = (count,) + span(helpers.special_rule_labels(game)) if count else None
        assert (spec["special"][:3] if spec["special"] else None) == expected, \
            f"CouncilTicket.GAMES {game}: special {spec['special']}, today's rule is {expected}"
    grid_path = os.path.join(root, "web", "src", "components", "draws", "text.ts")
    grid_said = "the web number grid not found, skipped"
    if os.path.exists(grid_path):
        with open(grid_path, encoding="utf-8") as handle:
            found = re.search(r"NUMBER_MAX[^=]*=\s*\{([^}]*)\}", handle.read())
        assert found, f"{grid_path}: NUMBER_MAX is not where this check reads it"
        grid = {game: int(top) for game, top in re.findall(r"(\w+)\s*:\s*(\d+)", found.group(1))}
        assert grid and all(game in rules and top == rules[game][1] for game, top in grid.items()), f"NUMBER_MAX {grid}, the rules are {rules}"
        grid_said = f"the web number grid ({len(grid)} games)"

    # (4) the draws of the current era (load_data leaves an earlier game version out, main numbers and specials)
    seen, missing = [], []
    for game, (low, high) in rules.items():
        folder = os.path.join(root, "data", "trainingData", game)
        if not os.path.isdir(folder) or not any(name.endswith(".csv") for name in os.listdir(folder)):
            missing.append(game)
            continue
        trailing = tuned[game]["skip_last_columns"] + tuned[game]["special_column_count"]
        mains = helpers.load_data(folder, skipLastColumns=trailing)[5]
        assert mains.shape[1] == tuned[game]["draw_size"] and span(mains.ravel()) == (low, high), \
            f"{game}: the draws of the current era show {span(mains.ravel())}, the rule is {low}-{high}"
        if tuned[game]["skip_last_columns"]:      # Lotto's bonus: the same pool
            assert span(helpers.load_data(folder)[5][:, -1]) == (low, high), f"{game}: the bonus range"
        count = tuned[game]["special_column_count"]
        if count:
            specials = helpers.load_data(folder, specialColumnCount=count)[5]
            assert span(specials.ravel()) == span(helpers.special_rule_labels(game)), \
                f"{game}: the specials of the current era show {span(specials.ravel())}, the rule is {span(helpers.special_rule_labels(game))}"
        seen.append(f"{game} {low}-{high}" + (f" + {'-'.join(str(v) for v in span(helpers.special_rule_labels(game)))}" if count else ""))
    print("Helpers self-check passed: one table of main ranges (EuroDreams 1-40) - get_unique_labels, both tuners' GAME_CONFIG,"
          f" RowChance, CouncilTicket and {grid_said} agree; the current era's draws show it: " + ", ".join(seen)
          + (f" (no data here for {', '.join(missing)}: not compared)" if missing else ""))


def _leap_day_check(helpers):
    """
    load_data's years_back window when the newest draw is dated 29 February (20 Dec 2026): the window starts on
    the same day years_back earlier, on 28 February when that year has no 29th - what src/MarketData.years_back
    answers - and every other newest date keeps the window it had. Nine draws in four year files, in a temporary
    folder.
    """
    import tempfile
    try:
        from src.MarketData import years_back as market_years_back
    except ImportError:  # run from within src/
        from MarketData import years_back as market_years_back
    files = {2024: ["2024-02-29", "2024-02-28"], 2025: ["2025-02-28", "2025-02-27"],
             2027: ["2027-03-01", "2027-02-28", "2027-02-27"], 2028: ["2028-02-29", "2028-02-28"]}

    def window(folder, years):
        helpers.load_data(folder, years_back=years)
        return [d.strftime("%Y-%m-%d") for d in helpers.last_loaded_dates]

    with tempfile.TemporaryDirectory() as root:
        for year, days in files.items():
            # digits 1-9: inside every game's label range, whatever the temporary folder is called
            with open(os.path.join(root, f"pick3-gamedata-NL-{year}.csv"), "w", encoding="utf-8", newline="") as handle:
                handle.write("Datum;Nummer 1;Nummer 2;Nummer 3\r\n" + "".join(f"{day};{i + 1};{i + 2};{i + 3}\r\n" for i, day in enumerate(days)))
        every = sorted(day for days in files.values() for day in days)
        assert window(root, None) == every and every[-1] == "2028-02-29", every
        # 1 and 3 years back there is no 29 February: the 28th is in the window, the 27th is not; 4 years back is
        # 29 February 2024 itself, and its 28th stays out
        for years, first in ((1, "2027-02-28"), (3, "2025-02-28"), (4, "2024-02-29")):
            kept = window(root, years)
            assert kept == [day for day in every if day >= first], f"newest draw 29 Feb 2028, {years} years back: {kept}"
            assert market_years_back(parse(every[-1]), years) == parse(first), "the loader and src/MarketData.years_back answer the same day"
        # another newest date is not touched: without the 2028 file the newest draw is 1 March 2027, and three
        # years back is 1 March 2024 - 29 February 2024 stays out
        os.remove(os.path.join(root, "pick3-gamedata-NL-2028.csv"))
        assert window(root, 3) == ["2025-02-27", "2025-02-28", "2027-02-27", "2027-02-28", "2027-03-01"], window(root, 3)
    print("Helpers self-check passed: a newest draw of 29 February keeps its years_back window"
          " (28 February in a year without one, as src/MarketData.years_back)")


def _special_era_check(helpers):
    """
    The special columns' own era (SPECIAL_ERA_START, 21 Dec 2026), on small Euromillions and VikingLotto histories in
    a temporary folder: a special-only fit reads the draws since the era start with today's labels, every main-number
    load keeps the earlier draws, and a history rebuild whose newest draw predates the era reads the whole history as
    before. The OrderStatistics Baseline served star 9 on the whole history where the current era's mode is 12.
    """
    import sys as _sys
    import tempfile
    from datetime import date as _date, timedelta as _timedelta
    _sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # src/Baselines imports Helpers from src/
    try:
        from src.Baselines import ColumnFrequencyBaseline
    except ImportError:  # run from within src/
        from Baselines import ColumnFrequencyBaseline

    def write_game(folder, game, header, rows):
        os.makedirs(folder)
        by_year = {}
        for day, values in rows:
            by_year.setdefault(day.year, []).append(";".join([day.isoformat()] + [str(v) for v in values]))
        for year, lines in by_year.items():
            with open(os.path.join(folder, f"{game}-gamedata-NL-{year}.csv"), "w", encoding="utf-8") as handle:
                handle.write(header + "\n" + "\n".join(lines) + "\n")

    assert str(helpers.special_era_start("data/trainingData/euromillions").date()) == "2016-09-27"
    assert str(helpers.special_era_start("vikinglotto").date()) == "2021-06-09"
    assert helpers.special_era_start("data/trainingData/lotto") is None and helpers.special_era_start("eurodreams") is None
    assert list(helpers.special_rule_labels("vikinglotto")) == [1, 2, 3, 4, 5]
    assert list(helpers.special_rule_labels("data/trainingData/euromillions")) == list(range(1, 13))
    assert list(helpers.get_unique_labels("data/trainingData/vikinglotto", special=True)) == list(range(1, 9)), \
        "a whole-history special load keeps the eight viking labels (the deep-learning heads read special_rule_labels)"

    with tempfile.TemporaryDirectory() as root:
        # Euromillions: 30 draws before 27 Sep 2016 with stars 2 and 9, 14 since (ten with 2 and 12, four with 1 and 5)
        old = [(_date(2016, 1, 1) + _timedelta(days=7 * i), [1 + i % 10, 11 + i % 10, 21 + i % 10, 31 + i % 10, 41 + i % 10, 2, 9])
               for i in range(30)]
        new = [(_date(2016, 9, 27) + _timedelta(days=4 * i), [1 + i % 10, 11 + i % 10, 21 + i % 10, 31 + i % 10, 41 + i % 10]
                + ([2, 12] if i % 7 < 5 else [1, 5])) for i in range(14)]
        folder = os.path.join(root, "euromillions")
        write_game(folder, "euromillions", "Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Ster 1;Ster 2", old + new)
        mains = helpers.load_data(folder, skipLastColumns=2)[5]
        assert mains.shape == (44, 5), "the main numbers of the draws before the star era stay"
        loaded = helpers.load_data(folder, specialColumnCount=2)
        assert loaded[5].shape == (14, 2) and min(helpers.last_loaded_dates).date() == _date(2016, 9, 27), loaded[5].shape
        assert list(loaded[7]) == list(range(1, 13)) and loaded[6] == 12
        model = ColumnFrequencyBaseline()
        model.setDataPath(folder)
        ticket, _ = helpers.run_model_with_special_column(model, skipRows=0, specialColumnCount=2)
        assert len(ticket) == 7 and ticket[-2:] == [2, 12], f"the current era's star modes are 2 and 12: {ticket}"
        # a rebuild day before the star era: the whole history, as before (its stars were 2 and 9)
        before = helpers.load_data(folder, skipRows=14, specialColumnCount=2)
        assert before[5].shape == (30, 2) and list(before[7]) == list(range(1, 13))
        ticket, _ = helpers.run_model_with_special_column(model, skipRows=14, specialColumnCount=2)
        assert ticket[-2:] == [2, 9], ticket

        # VikingLotto: vikings of 6-8 until 2 Jun 2021, 1-5 since 9 Jun 2021
        rows = [(_date(2021, 3, 24) + _timedelta(days=7 * i), [1 + i % 8, 10 + i % 8, 20, 30, 40, 48]) for i in range(30)]
        rows = [(day, values + [6 + i % 3 if day < _date(2021, 6, 9) else 1 + i % 5]) for i, (day, values) in enumerate(rows)]
        folder = os.path.join(root, "vikinglotto")
        write_game(folder, "vikinglotto", "Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Nummer 6;Viking", rows)
        loaded = helpers.load_data(folder, specialColumnCount=1)
        assert loaded[5].shape == (19, 1) and int(loaded[5].max()) <= 5, loaded[5].ravel()
        assert list(loaded[7]) == [1, 2, 3, 4, 5] and loaded[6] == 5, "a special-only fit is scored over today's 1-5"
        whole = helpers.load_data(folder)[5]
        assert whole.shape == (30, 7) and int(whole[:, -1].max()) == 8, "a whole-row load keeps every draw"
        assert helpers.load_data(folder, skipRows=25, specialColumnCount=1)[5].shape == (5, 1), "a rebuild day before 9 Jun 2021"

        # a shuffled control history (src/ControlHistories, 21 Dec 2026): the same rows in another order, so vikings
        # of 6-8 land on dates after 9 Jun 2021 - the special-only fit leaves those draws out instead of raising
        values = [v for _, v in rows]
        order = np.random.default_rng(4).permutation(len(values))
        shuffled = [(day, values[j]) for (day, _), j in zip(rows, order)]
        folder = os.path.join(root, "shuffled", "vikinglotto")
        write_game(folder, "vikinglotto", "Datum;Nummer 1;Nummer 2;Nummer 3;Nummer 4;Nummer 5;Nummer 6;Viking", shuffled)
        in_era = [(day, v) for day, v in shuffled if day >= _date(2021, 6, 9)]
        assert any(v[-1] > 5 for _, v in in_era), "the fixture puts an old viking inside the era"
        loaded = helpers.load_data(folder, specialColumnCount=1)
        kept = [(day, v[-1]) for day, v in in_era if v[-1] <= 5]
        assert [int(v) for v in loaded[5].ravel()] == [v for _, v in kept], loaded[5].ravel()
        assert [d.date() for d in helpers.last_loaded_dates] == [day for day, _ in kept], "the dates follow the rows kept"
        assert helpers.load_data(folder)[5].shape == (30, 7), "a whole-row load of the shuffled history keeps every draw"
    print("Helpers self-check passed: special-only fits read today's special era (Euromillions stars since"
          " 27 Sep 2016, VikingLotto vikings 1-5 since 9 Jun 2021, a shuffled control's old vikings left out);"
          " main numbers keep every draw")


def _combination_control_check(helpers=None):
    """
    The combination search's control (21 Dec 2026): a lottery game's best set is held to fresh fair draws, not to
    the real results shuffled across days. (1) A row that always plays 1-6 against draws that favour 1-6 two to one -
    a frequency edge with no timing - must get a small p: the shuffled control gave it about 0.56, "luck". (2) Rows
    with random tickets against fair draws keep p roughly uniform. (3) Every scorer reproduces the observed values on
    the real draws (Keno, Pick3 and Joker+ payouts, the hit games) and a market game keeps its shuffled control.
    """
    from datetime import timedelta
    helpers = helpers or Helpers()
    start = datetime(2026, 1, 1)

    def record(game, days_count, rng, row_names, ticket_of, result_of):
        days = []
        for d in range(days_count):
            result = result_of(rng)
            rows = {}
            for name in row_names:
                ticket = ticket_of(name, rng)
                if game == "lotto":
                    hits = len(set(ticket) & set(result[:6]))
                    rows[name] = {"mainTicket": ticket, "mains": sorted(set(ticket)), "hits": hits, "bets": 0, "profit": None, "playable": []}
                elif game == "keno":
                    subsets = [ticket[:k] for k in (5, 7, 10)]
                    profit = sum(helpers.keno_ticket_profit(s, result) for s in subsets)
                    rows[name] = {"mainTicket": ticket, "mains": sorted(set(ticket)), "hits": len(set(ticket) & set(result)),
                                  "bets": 3, "profit": profit, "playable": subsets}
                elif game == "pick3":
                    rows[name] = {"mainTicket": ticket, "mains": sorted(set(ticket)), "hits": len(set(ticket) & set(result)),
                                  "bets": 1, "profit": helpers.pick3_ticket_profit(ticket, result), "playable": []}
                elif game == "jokerplus":
                    left, right = helpers.jokerplus_runs(ticket[:6], result[:6])
                    rows[name] = {"mainTicket": ticket, "mains": sorted(set(ticket[:6])), "hits": left + right,
                                  "bets": 1, "profit": helpers.jokerplus_ticket_profit(ticket, result), "playable": []}
                else:   # a market: slot hits
                    rows[name] = {"mainTicket": ticket, "mains": ticket, "hits": sum(int(a == b) for a, b in zip(ticket, result)),
                                  "bets": 0, "profit": None, "playable": []}
            mains = result[:6] if game in ("lotto", "jokerplus") else result
            days.append({"file": f"{d}.json", "date": start + timedelta(days=d), "realResult": result, "resultMains": mains, "rows": rows})
        payout = game in ("keno", "pick3", "jokerplus")
        models = [{"name": name, "draws": days_count, "bets": days_count if payout else 0} for name in row_names]
        return days, models, payout

    names = ["A Model", "B Model", "C Model", "Hot Model"]
    lotto_numbers = np.arange(1, 46)
    favour = np.ones(45)
    favour[:6] = 2.0
    favour /= favour.sum()

    def random_lotto(rng):
        return sorted(int(v) for v in rng.choice(lotto_numbers, 6, replace=False))

    def biased_lotto(rng):
        drawn = rng.choice(lotto_numbers, 7, replace=False, p=favour)
        return sorted(int(v) for v in drawn[:6]) + [int(drawn[6])]

    def fair_lotto(rng):
        drawn = rng.choice(lotto_numbers, 7, replace=False)
        return sorted(int(v) for v in drawn[:6]) + [int(drawn[6])]

    def lotto_ticket(name, rng):
        return [1, 2, 3, 4, 5, 6] if name == "Hot Model" else random_lotto(rng)

    # (1) the frequency edge
    days, models, payout = record("lotto", 120, np.random.default_rng(0), names, lotto_ticket, biased_lotto)
    hot = np.mean([day["rows"]["Hot Model"]["hits"] for day in days])
    assert hot > 1.1, f"the biased draws must favour the hot row: {hot:.3f} hits against a fair 0.8"
    report = helpers._build_combination_report("lotto", days, models, payout, 10, shuffles=99)
    control = report["control"]
    assert control.get("null") == "fair" and "Hot Model" in report["best"]["members"], report
    assert control["p_value"] <= 0.02, f"a 1-6 row against draws favouring 1-6 must not read as luck: {control}"

    # (2) fair draws: p roughly uniform over 60 records (a calibration of 400 records gave 5.2% at p <= 0.06)
    rng = np.random.default_rng(1)
    ps = []
    for i in range(60):
        days, models, payout = record("lotto", 40, rng, names, lotto_ticket, fair_lotto)
        ps.append(helpers._build_combination_report("lotto", days, models, payout, 10, shuffles=19, seed=100 + i)["control"]["p_value"])
    ps = np.array(ps)
    assert 0.35 <= ps.mean() <= 0.65 and (ps <= 0.05).mean() <= 0.15, f"fair draws must keep p roughly uniform: {np.round(ps, 2)}"

    # (3) each scorer reproduces the observed values on the real draws (else the control is an error), and the
    # fair draws keep the game's rules
    rng = np.random.default_rng(2)
    cases = {
        "keno": (lambda name, r: [int(v) for v in r.choice(np.arange(1, 81), 20, replace=False)],      # 71-80 cannot be drawn
                 lambda r: sorted(int(v) for v in r.choice(np.arange(1, 71), 20, replace=False))),
        "pick3": (lambda name, r: [int(v) for v in r.integers(0, 10, 3)], lambda r: [int(v) for v in r.integers(0, 10, 3)]),
        "jokerplus": (lambda name, r: [int(v) for v in r.integers(0, 10, 6)] + [int(r.integers(0, 12))] if name != "C Model"
                      else [int(v) for v in r.integers(0, 10, 6)],      # a digits-only ticket: the sign cannot match
                      lambda r: [int(v) for v in r.integers(0, 10, 6)] + [int(r.integers(0, 12))]),
        "crypto": (lambda name, r: [int(v) for v in r.integers(0, 10, 5)], lambda r: [int(v) for v in r.integers(0, 10, 5)]),
    }
    for game, (ticket_of, result_of) in cases.items():
        days, models, payout = record(game, 30, rng, names, ticket_of, result_of)
        control = helpers._build_combination_report(game, days, models, payout, 10, shuffles=9)["control"]
        assert control and "error" not in control, f"{game}: {control}"
        assert control["null"] == ("shuffled" if game == "crypto" else "fair"), f"{game}: {control}"
    # Joker+ payouts probed from the scalar function: every reachable run pair is a number
    lookup = helpers._jokerplus_profit_lookup()
    assert not np.isnan(lookup[6, 0]).any() and not np.isnan(lookup[0, 5]).any() and np.isnan(lookup[0, 6]).all()
    days, models, _ = record("lotto", 30, rng, names, lotto_ticket, fair_lotto)
    valid = np.ones((len(names), len(days)), dtype=bool)
    _, draw, _ = helpers._combination_fair_scores("lotto", days, {n: i for i, n in enumerate(sorted(names))}, False, valid)
    drawn = draw(np.random.default_rng(3))
    assert (drawn.sum(axis=1) == 6).all() and not drawn[:, 0].any() and not drawn[:, 46:].any(), "6 distinct numbers of 1-45 a day"
    print("Helpers self-check passed: the combination control holds a lottery game's best set to fair draws"
          f" (a 1-6 row on draws favouring 1-6: p {report['control']['p_value']}; fair records: mean p {ps.mean():.2f});"
          " every scorer reproduces the real draws; a market keeps its shuffled control")


def _fresh_challenger_check():
    """The fresh challenger of the deep-learning rows (2026-12-28, challenge_with_fresh_weights), on a one-layer network
    whose own rule is learnable: stored weights that stand above the frequencies meet a fresh start once it is due."""
    import tempfile
    from contextlib import redirect_stdout
    from io import StringIO
    import keras
    try:
        import WeightsStamp as weightsStamp
    except ImportError:
        from src import WeightsStamp as weightsStamp
    helpers = Helpers()
    rng = np.random.default_rng(5)
    x = np.eye(4)[rng.integers(0, 4, 600)].astype("float32")
    y = np.eye(4, dtype="float32")[(x.argmax(axis=1) + 1) % 4]

    def network():
        keras.utils.set_random_seed(2)
        net = keras.Sequential([keras.layers.Input((4,)),
                                keras.layers.Dense(4, activation="softmax", kernel_regularizer=keras.regularizers.L2(0.01))])
        net.compile(loss="categorical_crossentropy", optimizer=keras.optimizers.Adam(0.1, clipnorm=1.0))
        return net

    with tempfile.TemporaryDirectory() as root:
        path = os.path.join(root, "model_lotto.keras")
        # weights that say the opposite of the rule, sure of it: far above the frequencies' ln 4
        poor = [np.roll(np.eye(4), -1, axis=1).astype("float32") * 4.0, np.zeros(4, dtype="float32")]
        first = network()
        first.set_weights(poor)
        helpers.save_weights_with_fingerprint(first, path, {"units": 4})

        def day(above, epochs=6, frozen=0, spoil=None):
            """One warm-started run whose first fits cannot move the weights (frozen of them): (model, val_loss, fits, log)."""
            with open(weightsStamp.stamp_path(path), "w") as handle:
                json.dump({"fittedThrough": "2026-12-20", "aboveCounts": above}, handle)
            net, fits, said = network(), [], StringIO()

            def fit():
                net.optimizer.learning_rate = 0.0 if len(fits) < frozen else net.optimizer.learning_rate
                if spoil and len(fits) == 1:
                    spoil(net)
                fits.append((float(np.asarray(net.optimizer.learning_rate)), int(np.asarray(net.optimizer.iterations))))
                return net.fit(x[:500], y[:500], validation_data=(x[500:], y[500:]), epochs=epochs, verbose=0)
            with redirect_stdout(said):
                assert helpers.load_weights_if_fingerprint_matches(net, path, {"units": 4})
                _, loss = helpers.fit_with_warm_start_guard(net, fit, x[500:], y[500:], label="self-check")
            return net, loss, fits, said.getvalue()

        # not due: the guard alone, one fit, and the poor weights stay when training does not move them
        net, loss, fits, log = day(6, frozen=1)
        assert len(fits) == 1 and not hasattr(net, "_challenge") and np.allclose(net.get_weights()[0], poor[0]) and loss > 3, (loss, fits)
        # due: a second fit from the initialisation the loaded weights replaced, a new optimizer at its own rate; it wins
        net, loss, fits, log = day(7, frozen=1)
        assert len(fits) == 2 and abs(fits[1][0] - 0.1) < 1e-6 and fits[1][1] == 0, fits
        assert net._challenge["kept"] == "fresh" and net._challenge["fresh"] < net._challenge["stored"] and "keeping the fresh" in log, log
        assert abs(loss - net.evaluate(x[500:], y[500:], verbose=0)) < 1e-5 and loss < 2.0, "the val_loss is the kept weights'"
        # the comparison leaves the L2 term out: the stored figure is the plain cross-entropy of the stored weights
        probs = np.exp(x[500:] @ poor[0]) / np.exp(x[500:] @ poor[0]).sum(axis=1, keepdims=True)
        plain = float(-np.log((probs * y[500:]).sum(axis=1)).mean())
        assert abs(net._challenge["stored"] - plain) < 2e-3, (net._challenge, plain)
        # a fresh start that lands higher, or ends on NaN, changes nothing: the guard's own result stays
        good = network()
        good.set_weights([np.roll(np.eye(4), 1, axis=1).astype("float32") * 3.0, np.zeros(4, dtype="float32")])
        helpers.save_weights_with_fingerprint(good, path, {"units": 4})
        for spoil in (None, lambda net: net.set_weights([w * np.nan for w in net.get_weights()])):
            net, loss, fits, log = day(7, epochs=1, frozen=1, spoil=spoil)
            assert len(fits) == 2 and net._challenge["kept"] == "stored" and np.allclose(net.get_weights()[0], good.get_weights()[0]), (fits, log)
            assert abs(loss - net.evaluate(x[500:], y[500:], verbose=0)) < 1e-5 and net._warm_start_restored is True
        # a process killed during the second training: the stored weights are untouched and the next run does not try again
        class Killed(BaseException):
            pass

        def die(net):
            raise Killed()
        with open(path + ".weights.h5", "rb") as handle:
            stored = handle.read()
        try:
            day(7, epochs=1, frozen=1, spoil=die)
            assert False, "the second training was not reached"
        except Killed:
            pass
        with open(path + ".weights.h5", "rb") as handle:
            assert handle.read() == stored
        left = weightsStamp.read(path)
        assert left["aboveCounts"] == 7 and left["challenged"] == "2026-12-20" and not weightsStamp.challenge_due(left), left
    print("Helpers fresh challenger passed: due after seven runs above the frequencies, judged without the L2 term, "
          "a fresh start that is no better leaves the stored weights")


if __name__ == "__main__":
    _self_check()
    _combination_control_check()
    _fresh_challenger_check()
