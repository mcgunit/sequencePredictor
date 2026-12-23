import os, sys
from collections import defaultdict

# Dynamically adjust the import path for Helpers (before the sub-model imports
# since 21 Dec 2026, so python3 -m src.PoissonMarkov finds them)
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))
src_dir = os.path.join(parent_dir, 'src')

# Ensure Helpers can be imported
if current_dir not in sys.path:
    sys.path.append(current_dir)
if src_dir not in sys.path:
    sys.path.append(src_dir)

from PoissonMonteCarlo import PoissonMonteCarlo
from Markov import Markov

class PoissonMarkov:
    """
    A blend of the PoissonMonteCarlo part and the Markov part: each part's per-number scores divided by their own
    sum, then poisson_weight x the one plus markov_weight x the other (score_numbers).

    The ticket is the top of that blend, most-probable-first, since 2026-12-22. Until then run() blended the two
    parts' TICKETS: a number got one part's weight, the other's, or their sum, so the order was "in both tickets,
    then the heavier part's ticket" whatever the weight - poissonMarkovWeight was a switch at 0.5 (0.2 and 0.45 gave
    the same ticket on every day; the same score in 158 of 158 groups of tuning trials on one side of 0.5), and
    score_numbers described another ranking than the ticket it was served with.
    """

    def __init__(self):
        self.poisson_model = PoissonMonteCarlo()
        self.markov_model = Markov()
        self.poisson_weight = 0.5  # Weight assigned to Poisson predictions
        self.markov_weight = 0.5   # Weight assigned to Markov predictions
        self.sorted_prediction = True  # Set False for positional games like Pick3
        self._last_number_scores = {}   # the blend's score per number from the last run()

    def setSortedPrediction(self, use):
        """
        Disable for positional games (Pick3). Propagated to both sub-models. The blend itself pools numbers without
        a position, so the row is not run on a positional game (Predictor.py, the tuner and ModelFactory leave it
        out there).
        """
        self.sorted_prediction = bool(use)
        self.poisson_model.setSortedPrediction(use)
        self.markov_model.setSortedPrediction(use)

    def setDataPath(self, dataPath):
        """Set data path for both models."""
        self.poisson_model.setDataPath(dataPath)
        self.markov_model.setDataPath(dataPath)

    def setWeights(self, poisson_weight=0.5, markov_weight=0.5):
        """Adjust the weight contributions of Poisson and Markov models."""
        total = poisson_weight + markov_weight
        self.poisson_weight = poisson_weight / total
        self.markov_weight = markov_weight / total

    def setNumberOfSimulations(self, n_simulations):
        # accepted, not read since 2026-12-22: the Poisson part is its closed form (src/PoissonMonteCarlo.py)
        self.poisson_model.setNumOfSimulations(n_simulations)

    def _rank_key(self, num):
        """Equal blends: the Poisson part's order of equals (window count, then the window's seeded order), then the number."""
        key = getattr(self.poisson_model, "_rank_key", None)
        return tuple(key(int(num))) if callable(key) else (int(num),)

    def top_of_blend(self, scores, n):
        """The n best-scored numbers of the blend, most-probable-first."""
        ranked = sorted((int(num) for num in scores), key=lambda num: (-float(scores[num]),) + self._rank_key(num))
        return ranked[:max(0, int(n))]

    def generate_best_subset(self, predicted_numbers, nSubset):
        """
        The keno subset: the ticket's numbers ranked by the blend's score, the top nSubset, most-probable-first -
        the ticket's own first numbers (2026-12-22; it was returned sorted by value, ranked by the three weight
        classes of the blended tickets). Until 7 Oct 2026 the weights were a linspace over set(ticket).
        """
        unique_numbers = list(dict.fromkeys(int(num) for num in predicted_numbers))
        scores = self._last_number_scores
        ranked = sorted(unique_numbers, key=lambda num: (-scores.get(num, 0.0),) + self._rank_key(num))
        return ranked[:nSubset]

    def run(self, generateSubsets=[], skipRows=0, skipLastColumns=0, specialColumnCount=0):
        """The ticket: the top of the blend score_numbers computes, as many numbers as a draw has."""
        scores = self.score_numbers(skipRows=skipRows, skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)
        self._last_number_scores = {int(num): float(score) for num, score in scores.items()}
        if not scores:
            return [], {}
        hybrid_predictions = self.top_of_blend(scores, self._draw_size(skipRows, skipLastColumns, specialColumnCount))

        subsets = {}
        if generateSubsets:
            for subset_size in generateSubsets:
                subsets[subset_size] = self.generate_best_subset(hybrid_predictions, subset_size)

        return hybrid_predictions, subsets

    def _draw_size(self, skipRows, skipLastColumns, specialColumnCount):
        """How many numbers a draw has: what the Poisson part's fit saw, else the newest draw of the Markov part's history."""
        width = getattr(self.poisson_model, "_draw_width", None)
        if width:
            return int(width)
        numbers, _, _ = self.markov_model.load_numbers(skipRows=skipRows, skipLastColumns=skipLastColumns,
                                                       specialColumnCount=specialColumnCount)
        return len(numbers[-1]) if len(numbers) else 0

    def score_numbers(self, skipRows=0, skipLastColumns=0, specialColumnCount=0):
        """
        Per-number score for stacking (Phase 1) and, since 2026-12-22, what the
        ticket is the top of (run): the weighted blend of each sub-model's own
        per-number score (PoissonMonteCarlo.score_numbers and Markov.score_numbers).

        Each sub-model's scores are divided by their own sum before the
        weights apply (21 Dec 2026), so poissonMarkovWeight is the share each
        sub-model gets: poisson_weight * p / sum(p) + markov_weight * m / sum(m).
        Until 21 Dec 2026 the raw scales were added - Poisson counts (simulations
        x positions) against Markov votes (2000 tickets x draw size) - and on
        lotto the Poisson share was 0.024 against a tuned weight of 0.104; it
        moved with the simulation count. A sub-model without scores (or all
        zero) contributes nothing.
        """
        poisson_scores = self.poisson_model.score_numbers(
            skipRows=skipRows, skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)
        markov_scores = self.markov_model.score_numbers(
            skipRows=skipRows, skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)

        combined = defaultdict(float)
        for weight, scores in ((self.poisson_weight, poisson_scores), (self.markov_weight, markov_scores)):
            total = float(sum(float(v) for v in (scores or {}).values()))
            if total <= 0:
                continue
            for num, score in scores.items():
                combined[int(num)] += weight * float(score) / total

        return dict(combined)

def _self_check():
    """
    score_numbers blends normalised sub-model scores (21 Dec 2026), on stub sub-models - no files touched
    (python3 -m src.PoissonMarkov).
    """
    class Stub:
        def __init__(self, scores):
            self.scores = scores

        def score_numbers(self, **kwargs):
            return dict(self.scores)

    poisson = {1: 100, 2: 60, 3: 40}            # simulated counts: their scale is the simulation count
    markov = {2: 900, 3: 300, 4: 1800}          # votes: their scale is the ticket count
    pm = PoissonMarkov()
    pm.setWeights(poisson_weight=0.104, markov_weight=0.896)
    w = pm.poisson_weight
    pm.poisson_model, pm.markov_model = Stub(poisson), Stub(markov)
    blend = pm.score_numbers()
    p_sum, m_sum = sum(poisson.values()), sum(markov.values())
    for num in (1, 2, 3, 4):
        expect = w * poisson.get(num, 0) / p_sum + (1 - w) * markov.get(num, 0) / m_sum
        assert abs(blend[num] - expect) < 1e-12, (num, blend[num], expect)
    assert abs(sum(blend.values()) - 1.0) < 1e-12, blend
    poisson_share = sum(w * poisson[n] / p_sum for n in poisson)
    assert abs(poisson_share - 0.104) < 1e-12, poisson_share      # the tuned weight is the Poisson share

    # doubling the simulation count (every Poisson count doubles) changes nothing
    pm.poisson_model = Stub({k: 2 * v for k, v in poisson.items()})
    doubled = pm.score_numbers()
    assert all(abs(doubled[n] - blend[n]) < 1e-12 for n in blend), (doubled, blend)

    # a sub-model without scores contributes nothing instead of dividing by zero
    pm.poisson_model = Stub({})
    alone = pm.score_numbers()
    assert all(abs(alone[n] - (1 - w) * markov[n] / m_sum) < 1e-12 for n in markov) and 1 not in alone, alone
    pm.poisson_model = Stub({1: 0, 2: 0})
    assert pm.score_numbers() == alone
    # the ticket is the top of the blend (2026-12-22): the Poisson part scores 1-6 (1 by far the most), the Markov part
    # 7-12. With the tickets blended, every weight below 0.5 served the Markov part's ticket - 0.2 and 0.45 alike.
    class Part(Stub):
        def load_numbers(self, **kwargs):
            return [[1, 2, 3, 4, 5, 6]], 12, list(range(1, 13))

    p_scores = {1: 60.0, 2: 20.0, 3: 5.0, 4: 5.0, 5: 5.0, 6: 5.0, 7: 0.0, 8: 0.0, 9: 0.0, 10: 0.0, 11: 0.0, 12: 0.0}
    m_scores = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0, 6: 0.0, 7: 30.0, 8: 25.0, 9: 20.0, 10: 14.0, 11: 7.0, 12: 3.0}

    def served(weight):
        row = PoissonMarkov()
        row.setWeights(poisson_weight=weight, markov_weight=1 - weight)
        row.poisson_model, row.markov_model = Stub(p_scores), Part(m_scores)
        ticket, subsets = row.run(generateSubsets=[3])
        blend = row.score_numbers()
        assert ticket == sorted(blend, key=lambda n: (-blend[n], n))[:6], (weight, ticket)       # the top of score_numbers
        assert [blend[n] for n in ticket] == sorted((blend[n] for n in ticket), reverse=True)    # most-probable-first
        assert subsets[3] == ticket[:3], subsets
        return ticket

    low, middle, high = served(0.2), served(0.45), served(0.9)
    assert low != middle, (low, middle)                       # the weight is a blend, not a switch at 0.5
    assert low == [7, 8, 9, 1, 10, 11] and middle == [1, 7, 8, 9, 2, 10] and high == [1, 2, 3, 4, 5, 6], (low, middle, high)

    print(f"PoissonMarkov self-check OK: score_numbers blends normalised scores (Poisson share {poisson_share:.3f} = "
          f"its weight), doubling the simulations leaves it unchanged, an empty sub-model adds nothing; the ticket is "
          f"the top of that blend, most-probable-first, and weights 0.2 and 0.45 serve different tickets")


if __name__ == "__main__":
    _self_check()
