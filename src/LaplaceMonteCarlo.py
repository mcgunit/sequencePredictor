import os, sys
import numpy as np
from scipy.stats import laplace
from scipy.special import softmax
from collections import defaultdict

# Dynamically adjust the import path for Helpers
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))
src_dir = os.path.join(parent_dir, 'src')

if current_dir not in sys.path:
    sys.path.append(current_dir)
if src_dir not in sys.path:
    sys.path.append(src_dir)

from Helpers import Helpers

helpers = Helpers()


def fit_laplace(values, min_scale=0.1):
    """
    Maximum-likelihood Laplace fit of one position's history (21 Dec 2026):
    loc = the median, scale = the mean absolute deviation from it, floored
    at min_scale. Until 21 Dec 2026 loc was the mean and scale the median
    absolute deviation / sqrt(2): for a Laplace distribution the median
    absolute deviation is scale * ln 2, so that put the scale at about half
    its value (1.47 for Laplace(5, 3)) and every fitted pmf was twice as
    sharp as the history.
    """
    arr = np.asarray(values, dtype=float)
    loc = float(np.median(arr))
    scale = max(float(min_scale), float(np.mean(np.abs(arr - loc))))
    return loc, scale


# Below this share of a fit's mass inside [low - 0.5, high + 0.5] (the whole
# fit far outside the range) redrawing would take too long, and the samples
# are clipped to the nearest edge instead.
_MIN_INSIDE_MASS = 1e-3


def _inside_mass(loc, scale, low, high):
    return float(laplace.cdf(high + 0.5, loc=loc, scale=scale) - laplace.cdf(low - 0.5, loc=loc, scale=scale))


def discretised_pmf(loc, scale, digits, low, high):
    """
    {digit: probability} of a Laplace(loc, scale) sample rounded to the
    nearest integer and truncated to [low, high] - the exact distribution of
    LaplaceMonteCarlo._sample_values (21 Dec 2026). Each digit owns
    [digit - 0.5, digit + 0.5], renormalised by the mass inside
    [low - 0.5, high + 0.5]; digits outside [low, high] get 0.0.
    Until 21 Dec 2026 the sample was truncated toward zero with int() (each
    digit owned [digit, digit + 1), half a unit low) and clipped, so all the
    mass beyond the range piled onto the two edge digits; with the correct
    (wider) scale that pile made 9 the second digit of a pick3 slot fitted
    at 6. Numerically empty truncations (the whole fit far outside the
    range) keep the clip: everything on the nearest edge.
    """
    scores = {digit: 0.0 for digit in digits}
    if low == high:
        if low in scores:
            scores[low] = 1.0
        return scores
    inside = _inside_mass(loc, scale, low, high)
    inner = [digit for digit in digits if low <= digit <= high]
    if inside > _MIN_INSIDE_MASS:
        at = np.asarray(inner, dtype=float)      # one call for all digits: score_numbers asks for every number of a game
        masses = (laplace.cdf(at + 0.5, loc=loc, scale=scale) - laplace.cdf(at - 0.5, loc=loc, scale=scale)) / inside
    else:
        masses = [1.0 if digit == (low if loc < low else high) else 0.0 for digit in inner]
    for digit, mass in zip(inner, masses):
        # Floating-point cdf differences can dip a hair below zero.
        scores[digit] = float(max(0.0, mass))
    return scores


class LaplaceMonteCarlo():
    def __init__(self):
        self.dataPath = ""
        self.num_simulations = 5000  # Fine-tuned Monte Carlo simulations
        self.recent_draws = 100  # Look-back window
        self.position_stats = defaultdict(lambda: [])
        self.sorted_prediction = True  # Set False for positional games like Pick3
        self._last_number_scores = defaultdict(float)   # {number: expected simulated count, summed over the positions} of the last run()

    def clear(self):
        self.position_stats = defaultdict(lambda: [])
        self._last_number_scores = defaultdict(float)

    def setDataPath(self, dataPath):
        self.dataPath = dataPath

    def setNumOfSimulations(self, nSimulations):
        self.num_simulations = nSimulations

    def setRecentDraws(self, nRecentDraws):
        self.recent_draws = nRecentDraws

    def setSortedPrediction(self, use):
        """
        Disable for positional games (Pick3) so the returned digits keep their
        drawn (per-position) order instead of being reordered ascending by value.
        """
        self.sorted_prediction = bool(use)

    def generate_best_subset(self, predicted_numbers, nSubset):
        """
        The keno subset: the ticket's numbers ranked by the row's own scores
        for them (expected_counts, what score_numbers returns), the top
        nSubset. Until 2026-12-28 the rank was the simulated counts, another
        order on every run; until 7 Oct 2026 the weights were a linspace over
        set(ticket) - numeric order, no model information.
        """
        unique_numbers = list(dict.fromkeys(map(int, predicted_numbers)))
        if len(unique_numbers) <= nSubset:
            return sorted(unique_numbers)
        scores = self._last_number_scores
        ranked = sorted(unique_numbers, key=lambda num: (-scores.get(num, 0), num))
        return sorted(ranked[:nSubset])

    def ensure_unique_prediction(self, predicted_numbers, n_predictions):
        unique_numbers = list(dict.fromkeys(map(int, predicted_numbers)))

        all_numbers = list(range(self.min_number, self.max_number + 1))
        remaining = [n for n in all_numbers if n not in unique_numbers]

        while len(unique_numbers) < n_predictions and remaining:
            chosen = int(np.random.choice(remaining))
            unique_numbers.append(chosen)
            remaining.remove(chosen)

        final_predictions = unique_numbers[:n_predictions]
        return sorted(final_predictions) if self.sorted_prediction else final_predictions
    
    def build_laplace_model(self, numbers):
        """Computes Laplace distribution parameters for each position."""

        self.min_number = min(min(draw) for draw in numbers)
        self.max_number = max(max(draw) for draw in numbers)

        for draw in numbers[-self.recent_draws:]:
            for pos, num in enumerate(draw):
                self.position_stats[pos].append(int(num))

        self.laplace_params = {}

        for pos, nums in self.position_stats.items():
            self.laplace_params[pos] = fit_laplace(nums)
    
    def expected_counts(self):
        """
        {number: how often num_simulations samples per position show it},
        expected exactly: the discretised pmf of every fitted position
        (discretised_pmf, the distribution _sample_values draws from) summed
        and multiplied by num_simulations, over the whole range
        (2026-12-28). Until then the counts themselves were the score, so the
        meta-learners' column, the keno subsets and the Hybrid row's
        tie-break changed with the random state: two runs of the same day
        correlated at 0.76-0.83. The factor keeps the scale of those counts,
        which the trained meta-learners read.
        """
        low, high = int(self.min_number), int(self.max_number)
        numbers = list(range(low, high + 1))
        expected = defaultdict(float)
        for loc, scale in self.laplace_params.values():
            for num, mass in discretised_pmf(loc, scale, numbers, low, high).items():
                expected[num] += mass * float(self.num_simulations)
        return expected

    def _sample_values(self, loc, scale):
        """
        num_simulations Laplace samples for one position, rounded to the
        nearest integer and truncated to the history's range: a sample
        outside [min_number - 0.5, max_number + 0.5] is drawn again (int()
        truncation and a clip onto the edge digits until 21 Dec 2026, see
        discretised_pmf).
        """
        n = int(self.num_simulations)
        low, high = self.min_number, self.max_number
        if n <= 0:
            return np.zeros(0, dtype=int)
        inside = _inside_mass(loc, scale, low, high)
        if inside <= _MIN_INSIDE_MASS:
            samples = laplace.rvs(loc=loc, scale=scale, size=n)
            return np.clip(np.rint(np.atleast_1d(samples)), low, high).astype(int)
        kept = []
        missing = n
        while missing > 0:
            batch = np.atleast_1d(laplace.rvs(loc=loc, scale=scale, size=int(np.ceil(1.2 * missing / inside)) + 16))
            batch = batch[(batch >= low - 0.5) & (batch <= high + 0.5)][:missing]
            kept.append(batch)
            missing -= len(batch)
        return np.clip(np.rint(np.concatenate(kept)), low, high).astype(int)

    def monte_carlo_simulation(self, n_predictions=20):
        """Runs Monte Carlo simulations using Laplace distribution for each position."""
        predicted_numbers = []
        self._last_number_scores = self.expected_counts()

        for pos in range(n_predictions):
            simulated_counts = defaultdict(int)
            
            if pos in self.laplace_params:
                loc, scale = self.laplace_params[pos]
                for sampled_value in self._sample_values(loc, scale):
                    simulated_counts[int(sampled_value)] += 1
            
            # Normalize and apply softmax filtering
            if simulated_counts:
                raw_values = np.array([simulated_counts[num] for num in simulated_counts])
                probabilities = softmax(raw_values)
                sorted_predictions = [num for _, num in sorted(zip(probabilities, simulated_counts.keys()), reverse=True)]
                predicted_numbers.append(int(np.random.choice(sorted_predictions[:3])))  # Pick from the top 3

        if not self.sorted_prediction:
            # Positional games draw each slot with replacement: keep the
            # sampled digits in drawn order, duplicates included - the
            # dedupe-and-refill below is a set-game rule.
            return [int(n) for n in predicted_numbers[:n_predictions]]
        return self.ensure_unique_prediction(predicted_numbers, n_predictions)
    
    def run(self, generateSubsets=[], skipRows=0, skipLastColumns=0, specialColumnCount=0):
        """Runs the Laplace Monte Carlo prediction process with optional subset generation."""

        self.clear()

        _, _, _, _, _, numbers, _, _ = helpers.load_data(self.dataPath, skipRows=skipRows, skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)

        self.setRecentDraws(min(self.recent_draws, len(numbers)))

        self.build_laplace_model(numbers)
        
        predicted_numbers = self.monte_carlo_simulation(n_predictions=len(numbers[-1]))
        
        subsets = {}
        if generateSubsets:
            # print("Creating subsets of: ", generateSubsets)
            for nPredictions in generateSubsets:
                subsets[nPredictions] = self.generate_best_subset(predicted_numbers, nPredictions)
        
        return predicted_numbers, subsets

    def score_numbers(self, skipRows=0, skipLastColumns=0, specialColumnCount=0):
        """
        Per-number score for stacking (Phase 1): the expected counts of the
        simulation run() draws its ticket from, summed over the positions, for
        every number of the range (expected_counts). Exact since 2026-12-28:
        the same history gives the same scores. The row's own ticket is still
        drawn at random from each position's top three.
        """
        self.clear()

        _, _, _, _, _, numbers, _, _ = helpers.load_data(
            self.dataPath, skipRows=skipRows, skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)

        if len(numbers) == 0:
            return {}

        self.setRecentDraws(min(self.recent_draws, len(numbers)))
        self.build_laplace_model(numbers)

        return dict(self.expected_counts())

    def score_positions(self, skipRows=0, skipLastColumns=0, specialColumnCount=0):
        """
        Per-position digit scores for the positional (Pick3) meta-learner: one
        {digit: probability} dict per drawn position, in drawn order, from the
        same build_laplace_model fit run() uses. Instead of drawing
        num_simulations Laplace samples per position and counting, this is
        the exact discretised pmf of that sampling step (discretised_pmf) -
        rounding to the nearest integer, each digit owning [digit-0.5,
        digit+0.5], truncated to [min_number, max_number] (the mass outside
        is redrawn, i.e. renormalised away; int() truncation, [digit,
        digit+1), and a clip that piled the outside mass onto the two edge
        digits until 21 Dec 2026). Deterministic, so the
        feature carries the model's signal without sampling noise on top.
        Every digit of the game's label range is present (outside the fitted
        [min_number, max_number] -> 0.0) so the consumer can build fixed-width
        feature vectors without guarding keys. Empty history returns [] -
        same convention as score_numbers' {}.
        """
        self.clear()

        _, _, _, _, _, numbers, _, unique_labels = helpers.load_data(
            self.dataPath, skipRows=skipRows, skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)

        if len(numbers) == 0:
            return []

        self.setRecentDraws(min(self.recent_draws, len(numbers)))
        self.build_laplace_model(numbers)

        digits = [int(label) for label in unique_labels]
        low, high = int(self.min_number), int(self.max_number)

        position_scores = []
        for pos in range(len(numbers[-1])):
            if pos not in self.laplace_params:
                position_scores.append({digit: 0.0 for digit in digits})
                continue

            loc, scale = self.laplace_params[pos]
            position_scores.append(discretised_pmf(loc, scale, digits, low, high))

        return position_scores

def _self_check():
    """
    The Laplace fit and its discretisation (21 Dec 2026), on synthetic samples - no files touched
    (python3 -m src.LaplaceMonteCarlo).
    """
    rng = np.random.default_rng(7)
    sample = rng.laplace(loc=5.0, scale=3.0, size=100_000)
    loc, scale = fit_laplace(sample)
    # the maximum-likelihood fit recovers Laplace(5, 3); the median absolute deviation / sqrt(2) gave about 1.47
    assert abs(scale - 3.0) <= 0.05 * 3.0 and abs(loc - 5.0) <= 0.1, (loc, scale)
    assert fit_laplace([4, 4, 4, 4]) == (4.0, 0.1), "a constant history keeps the scale floor"

    # build_laplace_model fits each position on its integer history the same way
    model = LaplaceMonteCarlo()
    model.setRecentDraws(100_000)
    model.build_laplace_model([[int(v)] for v in np.rint(sample)])
    fitted_loc, fitted_scale = model.laplace_params[0]
    assert abs(fitted_scale - 3.0) <= 0.05 * 3.0 and abs(fitted_loc - 5.0) <= 0.1, model.laplace_params[0]

    # a symmetric history (every digit 0-9 equally often) gives a symmetric pmf around 4.5; int() truncation put
    # [4, 5) on 4 and [5, 6) on 5, so 4 outweighed 5
    symmetric = LaplaceMonteCarlo()
    symmetric.setRecentDraws(1000)
    symmetric.build_laplace_model([[d] for d in range(10)] * 100)
    s_loc, s_scale = symmetric.laplace_params[0]
    assert s_loc == 4.5 and abs(s_scale - 2.5) < 1e-12, symmetric.laplace_params[0]
    pmf = discretised_pmf(s_loc, s_scale, list(range(10)), 0, 9)
    assert abs(sum(pmf.values()) - 1.0) < 1e-12, pmf
    assert all(abs(pmf[d] - pmf[9 - d]) < 1e-12 for d in range(10)), pmf
    assert pmf[4] > pmf[3] > pmf[0] > 0.02, pmf      # not the sharp fit: the edge digits keep real mass

    # truncated, not clipped: a slot fitted at 6 (the pick3 history's first slot) no longer piles every sample
    # above 8.5 onto 9, and the edge digits stay below their inner neighbours
    edge = discretised_pmf(6.0, 2.44, list(range(10)), 0, 9)
    assert abs(sum(edge.values()) - 1.0) < 1e-12 and edge[9] < edge[8] < edge[7] and edge[0] < edge[1], edge
    far = discretised_pmf(30.0, 0.5, list(range(10)), 0, 9)
    assert far[9] == 1.0 and sum(far.values()) == 1.0, far     # a fit far outside the range keeps the clip
    shifted = LaplaceMonteCarlo()
    shifted.min_number, shifted.max_number, shifted.num_simulations = 0, 9, 40_000
    np.random.seed(5)
    edge_draws = shifted._sample_values(6.0, 2.44)
    assert len(edge_draws) == 40_000 and edge_draws.min() >= 0 and edge_draws.max() <= 9
    assert all(abs(np.mean(edge_draws == d) - edge[d]) < 0.01 for d in range(10)), np.bincount(edge_draws) / 40_000
    assert len(shifted._sample_values(30.0, 0.5)) == 40_000 and set(shifted._sample_values(30.0, 0.5)) == {9}

    # the Monte Carlo counts follow the same discretisation as the pmf
    symmetric.num_simulations = 40_000
    symmetric.setSortedPrediction(False)
    np.random.seed(11)
    counts = np.bincount(symmetric._sample_values(*symmetric.laplace_params[0]), minlength=10)
    assert all(abs(counts[d] / 40_000 - pmf[d]) < 0.01 for d in range(10)), (counts, pmf)
    assert abs(counts[4] - counts[5]) / 40_000 < 0.01, (counts[4], counts[5])

    # score_numbers is the exact expectation of the simulated counts, on their scale (2026-12-28): the same whatever the
    # random state, the scores the keno subset ranks by, and the counts scatter around it. Before, two seeds gave two
    # columns (correlation about 0.8 on the set games).
    g = np.random.default_rng(12)
    lotto = [sorted(int(v) for v in g.choice(np.arange(1, 46), size=6, replace=False)) for _ in range(300)]
    global helpers
    saved = helpers
    class Stub:
        @staticmethod
        def load_data(dataPath, skipRows=0, **kwargs):
            return None, None, None, None, None, lotto[:len(lotto) - skipRows], None, None
    helpers = Stub()
    try:
        columns = []
        for seed in range(3):
            np.random.seed(seed)
            row = LaplaceMonteCarlo(); row.setNumOfSimulations(900)
            columns.append(row.score_numbers())
        assert columns[0] == columns[1] == columns[2], "the column does not depend on the random state"
        assert set(columns[0]) == set(range(1, 46)) and abs(sum(columns[0].values()) - 6 * 900) < 1e-6, sum(columns[0].values())
        row.run()
        assert dict(row._last_number_scores) == columns[0], "run() ranks its subsets by the same scores"
        sampled = np.zeros(46)
        for _ in range(50):
            for loc_, scale_ in row.laplace_params.values():
                sampled += np.bincount(row._sample_values(loc_, scale_), minlength=46)
        assert all(abs(sampled[v] / 50 - columns[0][v]) < 5 * np.sqrt(max(columns[0][v], 1.0) / 50) for v in columns[0]), "the mean of the counts"
    finally:
        helpers = saved
    print(f"LaplaceMonteCarlo self-check OK: Laplace(5, 3) fitted as ({loc:.2f}, {scale:.2f}), symmetric history -> "
          f"symmetric pmf (p(4) = p(5) = {pmf[4]:.3f}, p(0) = p(9) = {pmf[0]:.3f}), Monte Carlo counts match the pmf; "
          f"score_numbers is the exact expectation of the counts, the same on every seed")


if __name__ == "__main__":
    _self_check()
