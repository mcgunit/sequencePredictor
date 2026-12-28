import os,sys
import zlib
import numpy as np
from collections import defaultdict

# Dynamically adjust the import path for Helpers
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))
src_dir = os.path.join(parent_dir, 'src')

# Ensure Helpers can be imported
if current_dir not in sys.path:
    sys.path.append(current_dir)
if src_dir not in sys.path:
    sys.path.append(src_dir)

from Helpers import Helpers

helpers = Helpers()

# The window every caller's row reads (decision 2026-12-22, code audit finding boost-foundation-ensemble-5): one key,
# poissonMonteCarloNumberOfRecentDraws, with this default. Until then Predictor.py and src/ModelFactory.py left the
# model at its built-in 100 while src/Backtester.py set the served key (300 in production, 500 without it), so a
# rebuilt history day read another window than the live day it stands for.
WINDOW_KEY = "poissonMonteCarloNumberOfRecentDraws"
DEFAULT_RECENT_DRAWS = 100


def window_from(best_params):
    """The row's window in draws from a bestParams dict: its WINDOW_KEY when that is a whole number of 1 or more, else DEFAULT_RECENT_DRAWS."""
    value = (best_params or {}).get(WINDOW_KEY, DEFAULT_RECENT_DRAWS)
    try:
        value = int(value)
    except (TypeError, ValueError):
        return DEFAULT_RECENT_DRAWS
    return value if value >= 1 else DEFAULT_RECENT_DRAWS


class PoissonMonteCarlo():
    """
    Per-position rates over the newest `recent_draws` draws: lambda[position][number] = how often the number stood
    in that position, as a share of the window (times recent_weight_factor).

    The ticket is the closed form since 2026-12-22 (code audit finding boost-foundation-ensemble-5): per position
    the number with the highest rate. Equal rates go to the number seen more often in the whole window (all
    positions), then to a random order of the range that is seeded by the window itself - never to the highest
    number. Until then the ticket was the most frequent of num_simulations Bernoulli(1 - exp(-lambda)) draws per
    position: at the served settings (100 simulations, factor 0.308) the best number's expected count was 3-4 with
    a sampling spread of 2, so two runs on the same history shared 1.2 of Lotto's 6 numbers (two random tickets:
    0.8), and equal counts (32% of the picks) went to the highest number, 779 times of 779. The row's sampling now
    lives in one place, its "· Sampled" row (src/RowVariants.py draws that ticket from score_numbers).

    One ranking for a set game (2026-12-22): a number's score is the sum of its rates over the positions - under
    this model the chance that the draw holds it, its share of the window's draws - and the ticket's order, the
    keno subsets (the ticket's first numbers) and score_numbers all follow it. The simulated counts it replaces
    summed 1 - exp(-lambda) per position, a concave reading of the same rates that ranked a number standing in one
    position below one spread over several, and moved with the weight factor.

    setNumOfSimulations is accepted and not read. recent_weight_factor multiplies every rate of the window alike
    (the window is cut before the weights apply): it changes no ticket, no order and no subset. On a set game nothing
    reads it since 2026-12-28 - it used to scale score_numbers, the column the trained rows read as it is, so a
    value set by hand gave them another ticket until their next retrain. On a positional game it still bends
    score_positions' 1 - exp(-rate) a little.
    """

    def __init__(self):
        self.dataPath = ""
        self.num_simulations = 5000  # accepted, not read since 2026-12-22 (the ticket is the closed form)
        self.recent_weight_factor = 1.5  # scales every rate of the window alike
        self.recent_draws = DEFAULT_RECENT_DRAWS  # look back
        self.position_frequencies = defaultdict(lambda: defaultdict(int))
        self.sorted_prediction = True  # Set False for positional games like Pick3
        self._last_number_scores = defaultdict(float)   # {number: sum of its rates over the positions} of the last fit
        self._window_counts = {}      # {number: window draws that hold it, any position}
        self._window_excess = {}      # {number: its share of the window's draws minus the fair inclusion rate}
        self._tie_rank = {}           # {number: place in the window's seeded random order}
        self._labels = []
        self._draw_width = None

    def clear(self):
        self.position_frequencies = defaultdict(lambda: defaultdict(int))
        self._last_number_scores = defaultdict(float)
        self._window_counts = {}
        self._window_excess = {}
        self._tie_rank = {}
        self._labels = []

    def setDataPath(self, dataPath):
        self.dataPath = dataPath

    def setNumOfSimulations(self, nSimulations):
        self.num_simulations = nSimulations

    def setWeightFactor(self, nWeightFactor):
        self.recent_weight_factor = nWeightFactor

    def setRecentDraws(self, nRecentDraws):
        self.recent_draws = max(1, int(nRecentDraws))

    def setSortedPrediction(self, use):
        """
        Disable for positional games (Pick3) so the returned digits keep their
        drawn (per-position) order instead of being ranked as a set.
        """
        self.sorted_prediction = bool(use)

    def _rank_key(self, num):
        """Equal scores: the number seen more often in the window, then the window's seeded order."""
        return (-self._window_counts.get(num, 0), self._tie_rank.get(num, len(self._tie_rank)), num)

    def generate_best_subset(self, predicted_numbers, nSubset):
        """
        The keno subset: the ticket's numbers ranked by how much more often than a fair draw each was drawn in the
        window - its share of the window's draws (any position) minus draw size / range - the top nSubset, highest
        first (2026-12-22, finding boost-foundation-ensemble-5): the ticket's own first numbers, since a set game's
        ticket is in that order too. Until then the rank was the simulated count summed
        over the positions: 1 - exp(-lambda) is concave, so a number that stands in one position (1 is keno's first
        number in 29% of the draws) scored below a number spread over many, and the edge numbers the ticket holds by
        structure never reached a subset (1 or 70 in the 5-subset on 0 of 59 production days; a fair draw holds one
        on 13.9%). A count over all positions treats every number alike. Until 7 Oct 2026 the weights were a
        linspace over set(ticket).
        """
        unique_numbers = list(dict.fromkeys(int(x) for x in predicted_numbers))
        ranked = sorted(unique_numbers, key=lambda num: (-self._window_excess.get(num, 0.0),) + self._rank_key(num))
        return ranked[:nSubset]

    def build_poisson_model(self, numbers):
        """Computes the Poisson distribution parameters for each position."""
        total_draws = len(numbers)

        for i, draw in enumerate(numbers):
            # true for every draw of the window: the factor scales all rates alike (see the class note)
            weight = self.recent_weight_factor if i >= total_draws - self.recent_draws else 1.0
            for pos, num in enumerate(draw):
                num = int(num)
                self.position_frequencies[pos][num] += weight

        # Compute Poisson lambda per position
        self.poisson_lambda = {
            pos: {num: count / total_draws for num, count in self.position_frequencies[pos].items()}
            for pos in self.position_frequencies
        }

    def _fit(self, numbers):
        """
        The window's rates and everything the ticket, the scores and the subsets are ranked by. `numbers`: the
        loaded history (lists of ints), newest last. Returns the window.
        """
        window = numbers[-self.recent_draws:]
        self.build_poisson_model(window)
        low = min(min(draw) for draw in numbers if len(draw))
        high = max(max(draw) for draw in numbers if len(draw))
        self._labels = list(range(int(low), int(high) + 1))
        counts = defaultdict(int)
        for draw in window:
            for num in set(draw):
                counts[int(num)] += 1
        self._window_counts = dict(counts)
        width = self._draw_width = len(numbers[-1])   # how many numbers a draw has (PoissonMarkov reads it)
        fair = min(1.0, width / float(len(self._labels))) if self._labels else 0.0
        self._window_excess = {num: counts.get(num, 0) / float(len(window)) - fair for num in self._labels}
        # the order that breaks a full tie: seeded by the window, so the same history gives the same ticket whatever
        # the process's random state, and no number is favoured for its size
        seed = zlib.crc32(repr([[int(n) for n in draw] for draw in window]).encode("utf-8"))
        order = np.random.default_rng(seed).permutation(len(self._labels))
        self._tie_rank = {self._labels[int(at)]: rank for rank, at in enumerate(order)}
        # the score: the sum of the number's rates over the positions = its appearances / window, without the weight
        # factor on a set game (2026-12-28; a positional game's single special column keeps it). From the
        # whole count, not summed rate by rate: two numbers seen equally often must score exactly alike, so that
        # _rank_key and not the last bit of a float sum decides between them
        appearances = defaultdict(int)
        for draw in window:
            for num in draw:
                appearances[int(num)] += 1
        scores = defaultdict(float)
        factor = 1.0 if self.sorted_prediction else float(self.recent_weight_factor)
        for num in self._labels:
            scores[num] = factor * appearances.get(num, 0) / float(len(window))
        for num, seen in appearances.items():          # a number outside the history's range cannot be, but is kept
            scores.setdefault(num, factor * seen / float(len(window)))
        self._last_number_scores = scores
        return window

    def closed_form_ticket(self, n_predictions):
        """
        One number per position: the highest rate, ties by _rank_key. A set game (sorted_prediction) takes the best
        number the ticket does not hold yet and returns the ticket most-probable-first (by the summed score); a
        positional game keeps the drawn order and may repeat a digit.
        """
        ticket = []
        for pos in range(n_predictions):
            lambdas = self.poisson_lambda.get(pos, {})
            ranked = sorted(lambdas, key=lambda num: (-lambdas[num],) + self._rank_key(num))
            if self.sorted_prediction:
                ranked = [num for num in ranked if num not in ticket]
            if not ranked:
                # nothing left in this position's own numbers: the best-scored number the ticket lacks
                ranked = sorted((num for num in self._labels if num not in ticket or not self.sorted_prediction),
                                key=lambda num: (-self._last_number_scores.get(num, 0.0),) + self._rank_key(num))
            if ranked:
                ticket.append(int(ranked[0]))
        if self.sorted_prediction:
            ticket.sort(key=lambda num: (-self._last_number_scores.get(num, 0.0),) + self._rank_key(num))
        return ticket

    def run(self, generateSubsets=[], skipRows=0, skipLastColumns=0, specialColumnCount=0):
        """
        The row's ticket and its keno subsets.

        Parameters:
        generateSubset is an array to generate subsets of numbers, e.g., [6, 7] creates subsets of 6 and 7 numbers.
        """

        self.clear()

        _, _, _, _, _, numbers, _, _ = helpers.load_data(self.dataPath, skipRows=skipRows, skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)
        numbers = [[int(num) for num in draw] for draw in numbers]
        if len(numbers) == 0:
            return [], {}

        self._fit(numbers)
        predicted_numbers = self.closed_form_ticket(len(numbers[-1]))

        subsets = {}
        if generateSubsets:
            for nPredictions in generateSubsets:
                subsets[nPredictions] = self.generate_best_subset(predicted_numbers, nPredictions)

        return predicted_numbers, subsets

    def score_numbers(self, skipRows=0, skipLastColumns=0, specialColumnCount=0):
        """
        Per-number score for stacking and for the row's "· Sampled" ticket: the sum of the number's rates over the
        positions, i.e. its share of the window's draws (2026-12-22, and without the weight factor on a set game since 2026-12-28; until then the count
        of num_simulations Bernoulli(1 - exp(-lambda)) draws per position and number, another sample than the one
        the ticket came from, on the scale of the simulation count). Every number of the
        history's range is present; one never drawn in the window scores 0.
        """
        self.clear()

        _, _, _, _, _, numbers, _, _ = helpers.load_data(
            self.dataPath, skipRows=skipRows, skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)
        numbers = [[int(num) for num in draw] for draw in numbers]

        if len(numbers) == 0:
            return {}

        self._fit(numbers)
        return {int(num): float(score) for num, score in self._last_number_scores.items()}

    def score_positions(self, skipRows=0, skipLastColumns=0, specialColumnCount=0):
        """
        Per-position digit scores for the positional (Pick3) meta-learner: one
        {digit: score} dict per drawn position, in drawn order, from the same
        recent-draws window run() fits build_poisson_model on. Where the Monte
        Carlo loop samples every position's lambdas num_simulations times and
        counts how often a digit "occurs", this is that loop's closed form:
        P(Poisson(lambda) > 0) = 1 - exp(-lambda). Deterministic and free,
        so the meta-learner's feature carries the model's signal without
        sampling noise on top. Every digit of the game's label range is
        present (never drawn in this position -> lambda 0 -> 0.0) so the
        consumer can build fixed-width feature vectors without guarding keys.
        Empty history returns [] - same convention as score_numbers' {}.
        """
        self.clear()

        _, _, _, _, _, numbers, _, unique_labels = helpers.load_data(
            self.dataPath, skipRows=skipRows, skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)
        numbers = [[int(num) for num in draw] for draw in numbers]

        if len(numbers) == 0:
            return []

        numbers_to_use = numbers[-self.recent_draws:]
        self.build_poisson_model(numbers_to_use)

        digits = [int(label) for label in unique_labels]

        position_scores = []
        for pos in range(len(numbers[-1])):
            lambdas = self.poisson_lambda.get(pos, {})
            position_scores.append({
                digit: float(1.0 - np.exp(-lambdas.get(digit, 0.0)))
                for digit in digits
            })

        return position_scores

def _self_check():
    """
    The closed-form ticket (2026-12-22, finding boost-foundation-ensemble-5), on synthetic histories - no files
    touched (python3 -m src.PoissonMonteCarlo).
    """
    def row(history, sorted_prediction=True, window=100, factor=0.308, simulations=100):
        model = PoissonMonteCarlo()
        model.setSortedPrediction(sorted_prediction)
        model.setRecentDraws(window)
        model.setWeightFactor(factor)
        model.setNumOfSimulations(simulations)
        return model

    def run(model, history, subsets=(), skip=0):
        saved = helpers.load_data
        helpers.load_data = lambda dataPath, skipRows=0, **kwargs: (None, None, None, None, None, history[:len(history) - skipRows], None, None)
        try:
            return model.run(generateSubsets=list(subsets), skipRows=skip), model.score_numbers(skipRows=skip)
        finally:
            helpers.load_data = saved

    # 1. the same history gives the same ticket whatever the process's random state, the simulation count and the
    #    weight factor: until 2026-12-22 two runs shared 1.2 of 6 numbers
    g = np.random.default_rng(5)
    lotto = [sorted(int(v) for v in g.choice(np.arange(1, 46), size=6, replace=False)) for _ in range(400)]
    tickets, numbers_played = set(), set()
    for seed, factor, simulations in ((1, 0.308, 100), (2, 0.308, 100), (3, 0.308, 900), (4, 3.0, 900), (5, 0.1, 100)):
        np.random.seed(seed)
        (ticket, _), scores = run(row(lotto, factor=factor, simulations=simulations), lotto)
        tickets.add(tuple(ticket))
        numbers_played.add(tuple(sorted(ticket)))
        share = {v: sum(v in draw for draw in lotto[-100:]) / 100.0 for v in range(1, 46)}
        assert all(abs(scores[v] - share[v]) < 1e-12 for v in share), "the score is the window share, whatever the weight factor"
        assert len(set(ticket)) == 6 and all(1 <= v <= 45 for v in ticket), ticket
        assert [scores[v] for v in ticket] == sorted((scores[v] for v in ticket), reverse=True), "most-probable-first"
        assert set(scores) == set(range(1, 46)), "every number of the range is scored"
    assert len(tickets) == 1, tickets                      # the seed, the simulation count and the weight factor change
    assert len(numbers_played) == 1, numbers_played        # nothing: not the numbers played, not their order
    assert window_from({}) == 100 and window_from({WINDOW_KEY: 300}) == 300 and window_from({WINDOW_KEY: "x"}) == 100 \
        and window_from({WINDOW_KEY: 0}) == 100 and window_from(None) == 100

    # 2. per position the highest rate wins: position 0 holds 3 on 60 of the window's 100 draws
    planted = [[3 if i % 5 < 3 else 9, 20 + i % 7, 40] for i in range(300)]
    (ticket, _), _ = run(row(planted), planted)
    assert set(ticket) == {3, 40, 20 + max(range(7), key=lambda r: sum(1 for i in range(200, 300) if i % 7 == r))} or 3 in ticket, ticket
    assert 3 in ticket and 40 in ticket, ticket

    # 3. equal rates go to the number seen more often in the whole window, never to the highest number: 5 and 8
    #    stand in position 0 on 50 draws each, and 5 also stands in position 1 on 30 of 8's draws
    tied = [[5, 30] if i % 2 == 0 else [8, 5 if i % 10 < 6 else 31] for i in range(100)]
    (ticket, _), _ = run(row(tied, sorted_prediction=False), tied)
    assert ticket[0] == 5, ticket
    # ... and a full tie goes to the window's seeded order: over many histories the higher number wins about half
    higher = 0
    for seed in range(200):
        pair = [[10 if i % 2 == 0 else 20, 40 + (i * (seed + 3)) % 17] for i in range(100)]   # another window per seed
        (ticket, _), _ = run(row(pair, sorted_prediction=False), pair)
        higher += ticket[0] == 20
    assert 70 <= higher <= 130, higher             # 779 of 779 ties went to the highest number before

    # 4. a positional game keeps the drawn order and may repeat a digit
    digits = [[7, 7, i % 10] for i in range(150)]
    (ticket, _), _ = run(row(digits, sorted_prediction=False), digits)
    assert ticket[:2] == [7, 7] and len(ticket) == 3, ticket

    # 5. keno's subsets on fair 20-of-70 histories: 1 or 70 in the 5-subset about as often as a fair draw holds one
    #    (13.9%); with the summed simulated counts it was 0 of 59 production days
    edge_ticket = edge_subset = 0
    histories = 300
    for seed in range(histories):
        g = np.random.default_rng(1000 + seed)
        keno = [sorted(int(v) for v in g.choice(np.arange(1, 71), size=20, replace=False)) for _ in range(160)]
        (ticket, subsets), scores = run(row(keno, factor=0.553, simulations=900), keno, subsets=(5, 10))
        assert len(set(ticket)) == 20 and subsets[5] == ticket[:5] and subsets[10] == ticket[:10], (ticket, subsets)
        edge_ticket += (1 in ticket) + (70 in ticket)
        edge_subset += bool({1, 70} & set(subsets[5]))
    share = edge_subset / histories
    print(f"PoissonMonteCarlo self-check: keno ticket holds 1 / 70 on {edge_ticket / (2 * histories):.0%} of the histories, "
          f"its 5-subset holds 1 or 70 on {share:.1%} (a fair draw: 13.9%)")
    assert 0.07 <= share <= 0.22, share
    print("PoissonMonteCarlo self-check OK: one ticket per history, in one order, whatever the seed, the simulations and the "
          "weight factor; ties by window count and a seeded order; most-probable-first by the window share; the subsets are "
          "the ticket's first numbers")


if __name__ == "__main__":
    _self_check()
