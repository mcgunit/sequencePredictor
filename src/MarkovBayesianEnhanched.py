import os
import sys
import numpy as np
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
from MarkovBayesian import MarkovBayesian

helpers = Helpers()

class MarkovBayesianEnhanced(MarkovBayesian):
    """
    Two changes over MarkovBayesian:
      - Exponential recency decay (decay_rate ** age, newest draw weight 1)
        on the transition table (between-draw since 21 Dec 2026, as the
        parent's) and the frequencies instead of the parent's
        mild linear weighting. A transition is kept when its undecayed count
        reaches min_occurrences (so the tuned 1-20 range is a count of draws);
        the decayed weights of the kept transitions are then normalised.
      - The ticket blends the Markov part's probability of each number
        (number_probabilities: tempered chain mass from the last draw blended
        with the decayed frequencies) and the Dirichlet posterior mean, 1.5x
        and 1.0x. The n best-scored numbers of the range are served
        most-probable-first; score_numbers returns the same score.

    Until 21 Dec 2026 the pruning compared the decayed weights (never above
    about 3) with a threshold tuned as a raw count, so lotto, eurodreams and
    vikinglotto kept no transition at all; the blend scored list positions
    (the Markov list was in set order, the Bayesian list was the last draw)
    plus random jitter; the tuned temperature never reached the ticket; and
    the ticket was sorted by value.

    (An earlier version also recombined random historical draws and picked
    whichever candidate scored best against a hardcoded target sum of 880 -
    that was Keno-specific (20 numbers, range 1-80) and silently produced
    biased-toward-high-numbers picks for every other game. Removed rather
    than fixed, since it was never a principled prediction mechanism.)
    """

    MARKOV_WEIGHT = 1.5
    BAYESIAN_WEIGHT = 1.0

    def __init__(self):
        super().__init__()
        self.raw_transition_counts = {}   # undecayed transition counts, what min_occurrences prunes on

    def clear(self):
        super().clear()
        self.raw_transition_counts = {}

    def build_markov_chain(self, numbers, decay_rate=0.98):
        """
        Between-draw chain (21 Dec 2026, as the parent): every number a of
        draw t transitions to every number b of draw t + 1, weighted
        decay_rate ** age of draw t + 1 (the newest draw has age 0). A
        transition is pruned when its undecayed count is below
        min_occurrences; the decayed weights that survive are normalised per
        row. Until 21 Dec 2026 the chain was within-draw (draw[i] -> draw[i +
        1] of one sorted draw), which leaned toward high numbers.
        """
        total_draws = len(numbers)
        for draw_index, draw in enumerate(reversed(numbers)):
            weight = decay_rate ** draw_index

            for num in draw:
                self.number_frequencies[int(num)] += weight

            for i in range(len(draw)):
                for j in range(i + 1, len(draw)):
                    self.pair_counts[int(draw[i])][int(draw[j])] += 1
                    self.pair_counts[int(draw[j])][int(draw[i])] += 1

        weights = [decay_rate ** (total_draws - 1 - t) for t in range(total_draws)]
        support, weighted, raw = self.between_draw_counts(numbers, weights)
        # Prune on the undecayed count, normalise the decayed weights of what
        # survives (21 Dec 2026)
        self._set_transition_rows(support, weighted, raw >= self.min_occurrences)
        self.raw_transition_counts = {
            int(support[i]): {int(support[j]): int(raw[i, j]) for j in np.nonzero(raw[i])[0]}
            for i in range(len(support)) if np.any(raw[i])}

    def ensemble_scores(self, last_draw, temperature):
        """The row's own per-number score: 1.5 x the Markov part's probability + 1.0 x the Dirichlet posterior mean."""
        markov_probs = self.number_probabilities(last_draw, temperature)
        bayes_probs = self.bayesian_probabilities()
        numbers = set(markov_probs) | set(bayes_probs)
        return {int(num): self.MARKOV_WEIGHT * markov_probs.get(num, 0.0) + self.BAYESIAN_WEIGHT * bayes_probs.get(num, 0.0)
                for num in numbers}

    def ensemble_prediction(self, last_draw, n_predictions=20):
        """
        The n best-scored numbers (ensemble_scores) of the whole range,
        most-probable-first; ties go by the fit's random tie order (tie_key,
        21 Dec 2026; they went to the smaller number). Stores the scores for
        the subset ranking. Earlier on 21 Dec 2026 only the sampled Markov
        picks and the Bayesian picks were ranked, so the top-scored number
        could miss the ticket; decision 21 Dec 2026: the row's own top n join
        that pool, which leaves the sampled picks no effect, so they are no
        longer drawn here (variety is the "· Sampled" row's job).
        """
        scores = self.ensemble_scores(last_draw, self.softMaxTemperature)
        self._last_number_scores = scores
        return self.top_scored(scores, n_predictions)

    def run(self, generateSubsets=[], skipRows=0, skipLastColumns=0, specialColumnCount=0):
        _, _, _, _, _, numbers, _, unique_labels = helpers.load_data(self.dataPath, skipRows=skipRows, skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)

        # Every run() must start from a clean slate: build_markov_chain
        # normalizes each transition_matrix entry from a defaultdict into a
        # plain dict, so a stale (unreset) matrix from a prior run() would
        # raise KeyError on the next call's `+=` for any newly-filtered key.
        self.fit(numbers, unique_labels)

        last_draw = numbers[-1]
        self._last_draw = [int(v) for v in last_draw]

        # served most-probable-first (21 Dec 2026), never sorted by value
        predicted_numbers = self.ensemble_prediction(last_draw, n_predictions=len(last_draw))
        predicted_numbers = list(dict.fromkeys(int(n) for n in predicted_numbers))

        subsets = {}
        if generateSubsets:
            for subset_size in generateSubsets:
                best = self.generate_best_subset(predicted_numbers, subset_size)
                subsets[subset_size] = [int(n) for n in best]

        return predicted_numbers, subsets

    def score_numbers(self, skipRows=0, skipLastColumns=0, specialColumnCount=0):
        """
        Per-number score for stacking (Phase 1): ensemble_scores over the
        whole number range, the score run() ranks its ticket by.
        """
        _, _, _, _, _, numbers, _, unique_labels = helpers.load_data(
            self.dataPath, skipRows=skipRows, skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)

        if len(numbers) == 0:
            return {}

        self.fit(numbers, unique_labels)

        last_draw = numbers[-1]
        self._last_draw = [int(v) for v in last_draw]
        self._last_number_scores = self.ensemble_scores(last_draw, self.softMaxTemperature)
        return dict(self._last_number_scores)


def _self_check():
    """
    The MarkovBayesianEnhanced fixes of 21 Dec 2026 (audit finding stats-2).
    Each assert fails on the code before that date:
      - with a production-like history (1500 lotto-sized draws) and the
        production threshold 19, transitions survive the pruning (none did:
        decayed weights stay below about 3);
      - the surviving rows are distributions;
      - predict_next_numbers comes back ordered by probability (it was set
        order), so the frequent high numbers lead it;
      - score_numbers is 1.5 x the Markov probability + the posterior mean,
        reacts to the tuned temperature, and ranks exactly as the ticket;
      - the chain is between draws, and on uniform 6/45 and 20/70 histories
        the ticket mean is within sampling error of the range mean while a
        planted between-draw dependency is found (the parent module's
        _uniform_ticket_mean_check and _planted_transition_check; the
        within-draw chain failed both); equal scores go by a random tie
        order (_equal_scores_tie_check).
    """
    import MarkovBayesian as parent_module
    global helpers
    saved = helpers
    try:
        rng = np.random.default_rng(11)
        labels = np.arange(1, 46)
        history = np.asarray([sorted(int(v) for v in rng.choice(labels, size=6, replace=False)) for _ in range(1500)])

        m = MarkovBayesianEnhanced(); m.setMinOccurrences(19); m.setAlpha(0.4); m.setSoftMAxTemperature(0.42)
        m.fit(history, labels)
        kept = sum(len(row) for row in m.transition_matrix.values())
        states = sum(1 for row in m.transition_matrix.values() if row)
        assert kept > 0 and states > 0, "minOcc 19 must keep transitions on 1500 draws"
        for num, row in m.transition_matrix.items():
            if row:
                assert abs(sum(row.values()) - 1.0) < 1e-9, (num, sum(row.values()))
                assert all(m.raw_transition_counts[num][nxt] >= 19 for nxt in row), num
        assert max(max(r.values()) for r in m.raw_transition_counts.values()) >= 19

        # frequent high numbers: the Markov list is led by them, in probability order
        weights = np.where(labels >= 40, 3.0, 1.0)
        weights = weights / weights.sum()
        hot = np.asarray([sorted(int(v) for v in rng.choice(labels, size=6, replace=False, p=weights)) for _ in range(600)])
        h = MarkovBayesianEnhanced(); h.setMinOccurrences(3); h.setAlpha(0.3); h.setSoftMAxTemperature(0.5)
        h.fit(hot, labels)
        last = [int(v) for v in hot[-1]]
        probs = h.number_probabilities(last, 0.5)
        np.random.seed(3)
        preds = h.predict_next_numbers(last, n_predictions=6, temperature=0.5)
        assert len(preds) == len(set(preds)) == 6, preds
        assert preds == sorted(preds, key=lambda n: (-probs.get(n, 0.0), n)), f"probability order: {preds}"

        helpers = parent_module._StubHelpers(hot, labels)
        np.random.seed(4)
        ticket, subsets = h.run(generateSubsets=[2])
        scores = h._last_number_scores
        assert ticket == sorted(ticket, key=lambda n: (-scores[n], n)) and subsets[2] == ticket[:2], (ticket, subsets)
        assert sum(1 for n in ticket if n >= 40) >= 4, ticket
        scored = h.score_numbers()
        markov = h.number_probabilities(last, 0.5)
        posterior = h.bayesian_probabilities()
        assert set(scored) == set(int(v) for v in labels)
        assert all(abs(scored[n] - (1.5 * markov.get(n, 0.0) + posterior[n])) < 1e-12 for n in scored)
        assert sorted(ticket, key=lambda n: (-scored[n], n)) == ticket
        h.setSoftMAxTemperature(0.1)
        assert h.score_numbers() != scored, "the tuned temperature reaches the score"

        # Between-draw chain (21 Dec 2026): draw t -> draw t + 1 with the decayed weight of draw t + 1
        tiny = MarkovBayesianEnhanced(); tiny.setMinOccurrences(1)
        tiny.fit(np.asarray([[1, 2], [3, 4], [1, 3]]), [1, 2, 3, 4])
        assert tiny.raw_transition_counts == {1: {3: 1, 4: 1}, 2: {3: 1, 4: 1}, 3: {1: 1, 3: 1}, 4: {1: 1, 3: 1}}, tiny.raw_transition_counts
        assert tiny.transition_matrix.get(1) == {3: 0.5, 4: 0.5} and not tiny.transition_matrix.get(2) == {4: 1.0}
        assert 2 not in tiny.transition_matrix.get(1, {}), "no within-draw transition 1 -> 2"
    finally:
        helpers = saved
    uniform = parent_module._uniform_ticket_mean_check(MarkovBayesianEnhanced)
    planted = parent_module._planted_transition_check(MarkovBayesianEnhanced)
    parent_module._equal_scores_tie_check(MarkovBayesianEnhanced)
    print(f"MarkovBayesianEnhanced self-check OK: minOcc 19 keeps {kept} transitions over {states} states on 1500 draws, "
          f"Markov list in probability order {preds}, ticket {ticket} most-probable-first, between-draw chain; "
          f"uniform ticket means {uniform}; planted 7 -> 33: {planted}")
    return True


if __name__ == "__main__":
    _self_check()
