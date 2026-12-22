import os, sys, random
import numpy as np
from collections import Counter, defaultdict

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
    def __init__(self):
        self.poisson_model = PoissonMonteCarlo()
        self.markov_model = Markov()
        self.poisson_weight = 0.5  # Weight assigned to Poisson predictions
        self.markov_weight = 0.5   # Weight assigned to Markov predictions
        self.sorted_prediction = True  # Set False for positional games like Pick3
        self._last_number_scores = {}   # the blend's weight per number from the last run()
        self._last_tie_break = {}       # the sub-models' own scores, the second sort key of a subset

    def setSortedPrediction(self, use):
        """
        Disable for positional games (Pick3). Propagated to both sub-models so
        their own per-position order (see PoissonMonteCarlo/Markov) survives as
        far as possible before blend_predictions ranks by confidence - note that
        blend_predictions itself pools numbers into a flat weighted bag with no
        positional identity, so this alone does not make Pick3 output correct.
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
        self.poisson_model.setNumOfSimulations(n_simulations)

    def blend_predictions(self, poisson_numbers, markov_numbers, n_predictions=20):
        """Blend predictions from both models using weighted probability selection."""
        combined_counts = Counter()

        # Apply weights
        for num in poisson_numbers:
            combined_counts[int(num)] += self.poisson_weight
        for num in markov_numbers:
            combined_counts[int(num)] += self.markov_weight

        # The blend's weights take at most three values (one model's weight,
        # the other's, their sum), so a subset would be completed by number
        # order; the sub-models' own scores (the Poisson counts, the chain's
        # masses, each normalised) break the ties inside a weight class
        # instead - as a second sort key, so they can never outrank a
        # heavier class whatever the weights are (7 Oct 2026).
        poisson_scores = dict(getattr(self.poisson_model, "_last_number_scores", {}) or {})
        markov_scores = dict(getattr(self.markov_model, "_last_number_scores", {}) or {})
        p_max = max(poisson_scores.values(), default=0) or 1.0
        m_max = max(markov_scores.values(), default=0) or 1.0
        self._last_number_scores = {int(num): float(weight) for num, weight in combined_counts.items()}
        self._last_tie_break = {int(num): (poisson_scores.get(int(num), 0) / p_max + markov_scores.get(int(num), 0) / m_max) / 2
                                for num in combined_counts}
        # Random tie-breaking with consistent ordering
        unique_numbers = list(combined_counts.keys())
        random.shuffle(unique_numbers)

        # Sort based on weight
        sorted_numbers = sorted(unique_numbers, key=lambda x: combined_counts[x], reverse=True)

        return sorted_numbers[:n_predictions]

    def generate_best_subset(self, predicted_numbers, nSubset):
        """
        The keno subset: the ticket's numbers ranked by the blend's weight on
        them (both sub-models' votes), ties inside a weight class broken by
        the sub-models' own scores, the top nSubset. Until 7 Oct 2026 the
        weights were a linspace over set(ticket) - numeric order.
        """
        unique_numbers = list(dict.fromkeys(int(num) for num in predicted_numbers))
        if len(unique_numbers) <= nSubset:
            return sorted(unique_numbers)
        scores = self._last_number_scores
        ties = self._last_tie_break
        ranked = sorted(unique_numbers, key=lambda num: (-scores.get(num, 0.0), -ties.get(num, 0.0), num))
        return sorted(ranked[:nSubset])

    def run(self, generateSubsets=[], skipRows=0, skipLastColumns=0, specialColumnCount=0):
        """Runs both models, blends predictions, and generates subsets if needed."""
        self.poisson_model.clear()
        self.markov_model.clear()
        poisson_numbers, _ = self.poisson_model.run(skipRows=skipRows, skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)
        #print("poisson numbers: ", poisson_numbers)
        markov_numbers, _ = self.markov_model.run(skipRows=skipRows, skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)
        #print("markov numbers: ", markov_numbers)

        # Flatten if returned as nested lists
        if isinstance(poisson_numbers[0], list):
            poisson_numbers = [int(num) for sublist in poisson_numbers for num in sublist]
        else:
            poisson_numbers = [int(num) for num in poisson_numbers]

        if isinstance(markov_numbers[0], list):
            markov_numbers = [int(num) for sublist in markov_numbers for num in sublist]
        else:
            markov_numbers = [int(num) for num in markov_numbers]

        hybrid_predictions = self.blend_predictions(poisson_numbers, markov_numbers, len(poisson_numbers))

        subsets = {}
        if generateSubsets:
            # print("Creating subsets of: ", generateSubsets)
            for subset_size in generateSubsets:
                subsets[subset_size] = self.generate_best_subset(hybrid_predictions, subset_size)

        return hybrid_predictions, subsets

    def score_numbers(self, skipRows=0, skipLastColumns=0, specialColumnCount=0):
        """
        Per-number score for stacking (Phase 1): weighted blend of each
        sub-model's own per-number score (reusing PoissonMonteCarlo.score_numbers
        and Markov.score_numbers), analogous to how run() weight-blends their
        final tickets via blend_predictions.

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
    print(f"PoissonMarkov self-check OK: score_numbers blends normalised scores (Poisson share {poisson_share:.3f} = "
          f"its weight), doubling the simulations leaves it unchanged, an empty sub-model adds nothing")


if __name__ == "__main__":
    _self_check()
