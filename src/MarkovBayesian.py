import os
import sys
import numpy as np
import scipy.special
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

class MarkovBayesian():
    """
    The MarkovBayesian row (21 Dec 2026). Two parts, one score:
      - Markov part: the between-draw transition table (each number of draw t
        -> each number of draw t + 1, recency-weighted, rare transitions
        pruned, the surviving row renormalised; within-draw until 21 Dec
        2026, see build_markov_chain). From the last draw, every
        number's row is tempered on its log-probabilities and the rows are
        averaged into the chain's mass on each number.
      - Bayesian part: a Dirichlet posterior over the game's whole number
        range - a uniform prior of dirichlet_prior pseudo-counts per number,
        updated with every draw in the loaded window. Its posterior mean is
        the probability of each number.
    The row's own per-number score is alpha * chain mass + (1 - alpha) *
    posterior mean. On set games the ticket is the n best-scored numbers of
    the whole range, most-probable-first (top_scored); score_numbers returns
    the same score. Positional games (where the row is skipped) keep the
    union of one sampled successor per row and the posterior's top n.

    Until 21 Dec 2026 the union was sorted by value and cut at n (the ticket
    was the n smallest numbers of the last draw plus its successors), the
    'Bayesian' part was the last draw itself (its priors only ever held the
    last draw), and the temperature divided raw probabilities, which
    flattened every transition row.
    """

    def __init__(self):
        self.dataPath = ""
        self.softMaxTemperature = 0.5
        self.alpha = 0.7
        self.min_occurrences = 5
        self.dirichlet_prior = 1.0     # pseudo-count per number of the uniform Dirichlet prior
        self.transition_matrix = defaultdict(lambda: defaultdict(int))
        self.pair_counts = defaultdict(lambda: defaultdict(int))
        self.number_frequencies = defaultdict(int)
        self.bayesian_priors = {}      # Dirichlet posterior pseudo-counts over the number range (fit_bayesian_model)
        self.sorted_prediction = True  # Set False for positional games like Pick3
        self._last_draw = None   # the draw the last run() predicted from - generate_best_subset reads the chain from it
        self._last_number_scores = {}  # the row's own per-number score of the last run() (HybridStatisticalModel's tie-break reads it)
        self._tie_rank = {}            # per-fit random order that breaks equal scores (tie_key)

    def clear(self):
        self.transition_matrix = defaultdict(lambda: defaultdict(int))
        self.pair_counts = defaultdict(lambda: defaultdict(int))
        self.number_frequencies = defaultdict(int)
        self.bayesian_priors = {}  # Reset the Dirichlet posterior
        self._last_draw = None
        self._last_number_scores = {}
        self._tie_rank = {}

    def setDataPath(self, dataPath):
        self.dataPath = dataPath

    def setSoftMAxTemperature(self, temperature):
        self.softMaxTemperature = temperature

    def setAlpha(self, nAlpha):
        self.alpha = nAlpha

    def setMinOccurrences(self, nMinOccurrences):
        self.min_occurrences = nMinOccurrences

    def setSortedPrediction(self, use):
        """
        Disable for positional games (Pick3) so the returned digits keep their
        drawn order. Enabled (every non-positional game), the ticket is served
        most-probable-first by the row's own score (21 Dec 2026), never sorted
        by value.
        """
        self.sorted_prediction = bool(use)

    def generate_best_subset(self, predicted_numbers, nSubset):
        """
        The keno subset: the ticket's numbers ranked by the row's own score of
        the last run() (chain mass blended with the Dirichlet posterior),
        most-probable-first. Until 7 Oct 2026 the Markov term was a constant 1
        and the sort ran ascending, so the served subset was the ticket's
        coldest numbers; until 21 Dec 2026 it ranked by the untempered chain
        blended with raw frequencies and returned the subset sorted by value.
        """
        unique_numbers = list(dict.fromkeys(map(int, predicted_numbers)))
        scores = self._last_number_scores
        if not scores:
            markov_mass = defaultdict(float)
            for previous in (self._last_draw or []):
                for num, probability in (self.transition_matrix.get(int(previous)) or {}).items():
                    markov_mass[int(num)] += float(probability)
            scores = self.blended_probability({num: markov_mass.get(num, 0.0) for num in unique_numbers}, self.number_frequencies)
        ranked = sorted(unique_numbers, key=lambda num: (-scores.get(num, 0.0),) + self.tie_key(num))
        return ranked[:nSubset]

    def draw_tie_order(self, support):
        """
        A random order of `support` (from np.random, the generator the
        successor sampling already uses), drawn once per fit. Every ranking of
        the row breaks equal scores by it (21 Dec 2026): ties used to go to the
        smaller number, and the posterior's integer counts tie often enough at
        the cut of the Bayesian picks that a keno ticket on uniform histories
        averaged 34.7 against 35.5.
        """
        order = np.random.permutation(sorted(int(v) for v in support))
        self._tie_rank = {int(num): rank for rank, num in enumerate(order)}

    def tie_key(self, num):
        """The tie-break part of a ranking key: the fit's random order, then the number (only without a fit)."""
        num = int(num)
        tie_rank = getattr(self, '_tie_rank', {})   # instances built before 21 Dec 2026 have none
        return (tie_rank.get(num, len(tie_rank)), num)

    def top_scored(self, scores, n):
        """
        The n best-scored numbers of `scores` ({number: score}),
        most-probable-first, equal scores by the fit's random tie order. The
        set-game ticket of both MarkovBayesian rows (21 Dec 2026).
        """
        return [int(num) for num in sorted(scores, key=lambda num: (-scores[num],) + self.tie_key(num))[:n]]

    def softmax_with_temperature(self, probabilities, temperature=1.0):
        """
        Temperature on the log-probabilities (21 Dec 2026, as
        Markov.softmax_with_temperature): T = 1 returns the probabilities
        themselves, T < 1 sharpens them (p ** (1 / T), renormalised), T > 1
        flattens them. Until 21 Dec 2026 it was softmax(p / T) on the raw
        probabilities, which flattened every row toward uniform.
        """
        probs = np.asarray(probabilities, dtype=float)
        logits = np.log(probs + 1e-9)
        if temperature < 1e-5:
            p = np.zeros_like(probs)
            p[int(np.argmax(logits))] = 1.0
            return p
        return scipy.special.softmax(logits / temperature)

    def blended_probability(self, markov_probs, num_frequencies):
        """Combines Markov transition probabilities with frequency analysis."""
        total_frequency = sum(num_frequencies.values()) or 1
        return {num: (self.alpha * markov_probs.get(num, 0) + (1 - self.alpha) * (num_frequencies.get(num, 0) / total_frequency))
            for num in set(markov_probs) | set(num_frequencies)}

    @staticmethod
    def between_draw_counts(numbers, draw_weights):
        """
        The between-draw transition counts (21 Dec 2026): for every pair of
        consecutive draws t, t + 1, each number a of draw t gets one
        transition to each number b of draw t + 1, weighted by draw t + 1's
        entry of `draw_weights`. Returns (support, weighted, raw): the sorted
        numbers seen, and two len(support) x len(support) matrices indexed
        [a, b] - the weighted counts and the undecayed counts.
        """
        draws = [[int(v) for v in draw] for draw in numbers]
        support = sorted(set(v for draw in draws for v in draw))
        size = len(support)
        if len(draws) < 2 or size == 0:
            return support, np.zeros((size, size)), np.zeros((size, size))
        index = {num: i for i, num in enumerate(support)}
        indicator = np.zeros((len(draws), size))
        for t, draw in enumerate(draws):
            for num in draw:
                indicator[t, index[num]] += 1
        weights = np.asarray(draw_weights, dtype=float)
        raw = indicator[:-1].T @ indicator[1:]
        weighted = indicator[:-1].T @ (indicator[1:] * weights[1:, None])
        return support, weighted, raw

    def _set_transition_rows(self, support, weighted, keep):
        """
        Fills transition_matrix from the weighted counts: transitions where
        `keep` is False are pruned and every surviving row is normalised so
        it sums to 1 (a number without surviving transitions gets an empty
        row).
        """
        for i, number in enumerate(support):
            kept = {int(support[j]): float(weighted[i, j]) for j in np.nonzero(keep[i] & (weighted[i] > 0))[0]}
            total = sum(kept.values())
            self.transition_matrix[int(number)] = {k: v / total for k, v in kept.items()} if total > 0 else {}

    def build_markov_chain(self, numbers):
        """
        Creates the transition matrix with weighted recency and removes rare
        transitions.

        Between-draw chain (21 Dec 2026): every number a of draw t transitions
        to every number b of draw t + 1, weighted 1 + (index of draw t + 1 /
        number of draws) so recent draws count up to twice; a transition is
        pruned when that weighted count is below min_occurrences, and each
        surviving row is normalised. Until 21 Dec 2026 the chain was
        within-draw (draw[i] -> draw[i + 1] inside one sorted draw), so every
        successor was larger than its number and, once the low-number sort
        of the ticket was gone, the row leaned toward high numbers (lotto
        ticket mean 27.1 against a uniform 23.0).
        """
        total_draws = len(numbers)

        for draw in numbers:
            # Count number pairs
            for i in range(len(draw)):
                for j in range(i + 1, len(draw)):
                    self.pair_counts[int(draw[i])][int(draw[j])] += 1
                    self.pair_counts[int(draw[j])][int(draw[i])] += 1  # Ensure symmetry

            # Count individual number frequencies
            for num in draw:
                self.number_frequencies[int(num)] += 1

        weights = [1 + (draw_index / total_draws) for draw_index in range(total_draws)]  # More weight to recent draws
        support, weighted, _ = self.between_draw_counts(numbers, weights)
        # Remove rare transitions, then normalise what survives so every row
        # is a distribution (21 Dec 2026; the total used to include the pruned
        # transitions, so a pruned row summed to less than 1).
        self._set_transition_rows(support, weighted, weighted >= self.min_occurrences)

    def fit_bayesian_model(self, numbers, number_range=None):
        """
        The Dirichlet posterior over the game's number range (21 Dec 2026): a
        uniform prior of dirichlet_prior pseudo-counts on every number of
        `number_range` (the game's label range; numbers seen in the window are
        added if the range misses them), then one count per drawn number for
        every draw in `numbers`.
        """
        support = set(int(v) for v in (number_range if number_range is not None else []))
        for draw in numbers:
            support.update(int(v) for v in draw)
        self.bayesian_priors = {num: float(self.dirichlet_prior) for num in sorted(support)}
        for draw in numbers:
            self.update_bayesian_model(draw)

    def update_bayesian_model(self, drawn_numbers):
        """Update the Dirichlet posterior with one draw: one count per drawn number."""
        for num in drawn_numbers:
            num = int(num)
            self.bayesian_priors[num] = self.bayesian_priors.get(num, float(self.dirichlet_prior)) + 1

    def bayesian_probabilities(self):
        """The Dirichlet posterior mean of every number of the range."""
        total = sum(self.bayesian_priors.values())
        if total <= 0:
            return {}
        return {int(num): count / total for num, count in self.bayesian_priors.items()}

    def bayesian_prediction(self, n_predictions=20):
        """The n numbers with the highest posterior mean, most-probable-first."""
        probabilities = self.bayesian_probabilities()
        sorted_numbers = sorted(probabilities, key=lambda num: (-probabilities[num],) + self.tie_key(num))
        return sorted_numbers[:n_predictions]

    def tempered_row(self, number, temperature):
        """One number's transition row tempered on its log-probabilities, as {next: probability}."""
        row = self.transition_matrix.get(int(number))
        if not row:
            return {}
        next_nums = list(row.keys())
        adjusted = self.softmax_with_temperature(list(row.values()), temperature=temperature)
        return {int(k): float(p) for k, p in zip(next_nums, adjusted)}

    def chain_mass(self, previous_numbers, temperature):
        """
        The chain's mass on each number from the previous draw: the tempered
        rows of the draw's numbers that have one, averaged (sums to 1, or an
        empty dict when no number of the draw has a row).
        """
        mass = defaultdict(float)
        rows = 0
        for num in previous_numbers:
            row = self.tempered_row(num, temperature)
            if not row:
                continue
            rows += 1
            for nxt, p in row.items():
                mass[nxt] += p
        if rows == 0:
            return {}
        return {num: m / rows for num, m in mass.items()}

    def number_probabilities(self, previous_numbers, temperature):
        """The Markov part's probability of each number: chain mass blended with the window's frequencies (alpha)."""
        return self.blended_probability(self.chain_mass(previous_numbers, temperature), self.number_frequencies)

    def row_scores(self, previous_numbers, temperature):
        """
        The row's own per-number score: alpha * chain mass + (1 - alpha) *
        Dirichlet posterior mean, over the whole number range.
        """
        mass = self.chain_mass(previous_numbers, temperature)
        posterior = self.bayesian_probabilities()
        numbers = set(posterior) | set(mass)
        return {int(num): self.alpha * mass.get(num, 0.0) + (1 - self.alpha) * posterior.get(num, 0.0) for num in numbers}

    def predict_next_numbers(self, previous_numbers, n_predictions=20, temperature=0.7):
        """
        The Markov picks, as a deduplicated list ordered by probability
        (number_probabilities, highest first; 21 Dec 2026 - it used to be a
        set, so callers that ranked by list position read hash order): one
        successor sampled from the tempered row of each previous number, then
        the most probable remaining numbers, then pair partners if the range
        is still short.
        """
        probabilities = self.number_probabilities(previous_numbers, temperature)

        def rank(num):
            return (-probabilities.get(int(num), 0.0),) + self.tie_key(num)

        sampled = []
        for num in previous_numbers:
            row = self.tempered_row(num, temperature)
            if not row:
                continue
            next_nums = list(row.keys())
            picked = int(np.random.choice(next_nums, p=np.asarray(list(row.values())) / sum(row.values())))
            if picked not in sampled:
                sampled.append(picked)
        predictions = sorted(sampled, key=rank)[:n_predictions]

        # If predictions are incomplete, fill with the most probable numbers
        if len(predictions) < n_predictions:
            for num in sorted(probabilities, key=rank):
                if len(predictions) >= n_predictions:
                    break
                if int(num) not in predictions:
                    predictions.append(int(num))

        # Pair partners when the range itself is short (bounded: the old loop
        # never ended when the best partner was already picked)
        if len(predictions) < n_predictions:
            for anchor in list(predictions):
                partners = self.pair_counts.get(anchor, {})
                for partner in sorted(partners, key=lambda k: (-partners[k],) + self.tie_key(k)):
                    if len(predictions) >= n_predictions:
                        break
                    if int(partner) not in predictions:
                        predictions.append(int(partner))

        return [int(num) for num in sorted(predictions[:n_predictions], key=rank)]

    def fit(self, numbers, number_range=None):
        """Clears the state and fits both parts on `numbers` (the loaded window)."""
        self.clear()
        self.build_markov_chain(numbers)
        self.fit_bayesian_model(numbers, number_range)
        self.draw_tie_order(set(self.bayesian_priors) | set(self.number_frequencies))

    def run(self, generateSubsets=[], skipRows=0, skipLastColumns=0, specialColumnCount=0):
        """
        Runs the Markov Chain prediction process with optional subset generation.

        Parameters:
        generateSubsets (list): List of subset sizes to generate, e.g., [6, 7] will generate subsets of size 6 and 7.
        """
        _, _, _, _, _, numbers, _, unique_labels = helpers.load_data(self.dataPath, skipRows=skipRows, skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)

        # Every run() must start from a clean slate: build_markov_chain
        # normalizes each transition_matrix[number] from a defaultdict into a
        # plain dict, so a stale (unreset) matrix from a prior run() would
        # raise KeyError on the next call's `+=` for any newly-filtered key.
        self.fit(numbers, unique_labels)

        # Get the last drawn numbers
        last_draw = numbers[-1]
        self._last_draw = [int(v) for v in last_draw]

        n_predictions = len(last_draw)
        self._last_number_scores = self.row_scores(last_draw, self.softMaxTemperature)

        if self.sorted_prediction:
            # The n best-scored numbers of the row, most-probable-first
            # (top_scored). Until 21 Dec 2026 the union of the sampled
            # successors and the Bayesian picks was sorted by value and cut
            # at n (the ticket was its n smallest numbers); for a while on 21
            # Dec 2026 that union was ranked by score, which could still miss
            # the top-scored number when no row's sample happened to draw it.
            # Decision 21 Dec 2026: the row's own top n join the pool, so the
            # sampled successors can no longer change the ticket and are no
            # longer drawn here (variety is the "· Sampled" row's job,
            # src/RowVariants.py).
            combined_predictions = self.top_scored(self._last_number_scores, n_predictions)
        else:
            # Positional games (rows skipped there): the order-preserving
            # union of the sampled successors and the Bayesian picks, as before.
            predicted_numbers = self.predict_next_numbers(last_draw, n_predictions=n_predictions, temperature=self.softMaxTemperature)
            bayesian_predictions = self.bayesian_prediction(n_predictions=n_predictions)
            combined_predictions = list(dict.fromkeys([int(num) for num in predicted_numbers] + [int(num) for num in bayesian_predictions]))

        # Subsets are drawn from the same truncated main ticket
        final_predictions = combined_predictions[:n_predictions]

        # Generate subsets if requested
        subsets = {}
        if generateSubsets:
            for subset_size in generateSubsets:
                subsets[subset_size] = self.generate_best_subset(final_predictions, subset_size)

        # Convert subsets from np.int64 to Python int
        subsets = {size: [int(num) for num in numbers] for size, numbers in subsets.items()}

        return final_predictions, subsets

    def score_numbers(self, skipRows=0, skipLastColumns=0, specialColumnCount=0):
        """
        Per-number score for stacking (Phase 1): the row's own score, the one
        run() ranks its ticket by (row_scores: alpha * the tempered chain mass
        from the last draw + (1 - alpha) * the Dirichlet posterior mean), over
        the whole number range. Until 21 Dec 2026 it was the untempered
        transition row of the last draw's last number blended with
        frequencies, plus 1/n on each number of the last draw.
        """
        _, _, _, _, _, numbers, _, unique_labels = helpers.load_data(
            self.dataPath, skipRows=skipRows, skipLastColumns=skipLastColumns, specialColumnCount=specialColumnCount)

        if len(numbers) == 0:
            return {}

        self.fit(numbers, unique_labels)
        last_draw = numbers[-1]
        self._last_draw = [int(v) for v in last_draw]
        self._last_number_scores = self.row_scores(last_draw, self.softMaxTemperature)
        return dict(self._last_number_scores)


class _StubHelpers:
    """load_data on an in-memory history, for the self-checks."""

    def __init__(self, draws, labels):
        self.draws = np.asarray(draws)
        self.labels = np.asarray(labels)

    def load_data(self, dataPath, skipRows=0, skipLastColumns=0, specialColumnCount=0, **kwargs):
        draws = self.draws[:len(self.draws) - skipRows] if skipRows else self.draws
        return None, None, None, None, None, draws, len(self.labels), self.labels


def _self_check():
    """
    The MarkovBayesian fixes of 21 Dec 2026 (audit finding stats-1). Each assert
    fails on the code before that date:
      - the temperature works on log-probabilities (T = 1 returns the row);
      - the Bayesian part is a Dirichlet posterior over the whole range fed by
        every draw, not the last draw;
      - the ticket is the best-scored n of the union, most-probable-first, so
        a history whose frequent numbers are the high ones serves high numbers
        (the old sort-then-cut served the n smallest of the union);
      - score_numbers ranks exactly as the ticket is served;
      - the chain is between draws (draw t -> draw t + 1), not within one
        sorted draw;
      - over uniform 6/45 and 20/70 histories the ticket mean is within
        sampling error of the range mean (_uniform_ticket_mean_check; the
        sort-then-cut ticket averaged about 15 on 1-45, the within-draw chain
        about 28);
      - a planted between-draw dependency is found and served first on every
        seed: the ticket is the row's n best-scored numbers
        (_planted_transition_check);
      - equal scores go by a random tie order, not to the smaller number,
        and the same seed serves the same ticket (_equal_scores_tie_check).
    """
    global helpers
    saved = helpers
    try:
        mb = MarkovBayesian()
        row = [0.6, 0.3, 0.1]
        assert np.allclose(mb.softmax_with_temperature(row, 1.0), row, atol=1e-6), mb.softmax_with_temperature(row, 1.0)
        sharp = np.array(row) ** 2 / np.sum(np.array(row) ** 2)
        assert np.allclose(mb.softmax_with_temperature(row, 0.5), sharp, atol=1e-6)

        rng = np.random.default_rng(7)
        labels = np.arange(1, 46)
        # 400 draws, 6 of 45, where 40-45 are drawn twice as often as the rest
        weights = np.where(labels >= 40, 2.0, 1.0)
        weights = weights / weights.sum()
        hot = [sorted(int(v) for v in rng.choice(labels, size=6, replace=False, p=weights)) for _ in range(400)]
        hot[-1] = [1, 2, 3, 4, 5, 6]          # a last draw of the smallest numbers

        mb = MarkovBayesian(); mb.setAlpha(0.05); mb.setMinOccurrences(2); mb.setSoftMAxTemperature(0.5)
        mb.fit(np.asarray(hot), labels)
        posterior = mb.bayesian_probabilities()
        assert set(posterior) == set(int(v) for v in labels), "the posterior covers the whole range"
        counts = {n: sum(d.count(n) for d in hot) for n in range(1, 46)}
        total = 45 * mb.dirichlet_prior + 6 * len(hot)
        assert all(abs(posterior[n] - (mb.dirichlet_prior + counts[n]) / total) < 1e-12 for n in range(1, 46)), "Dirichlet posterior mean"
        bayes_picks = mb.bayesian_prediction(6)
        assert bayes_picks != [1, 2, 3, 4, 5, 6] and sum(1 for n in bayes_picks if n >= 40) >= 4, bayes_picks
        for num, transitions in mb.transition_matrix.items():
            if transitions:
                assert abs(sum(transitions.values()) - 1.0) < 1e-9, (num, sum(transitions.values()))

        helpers = _StubHelpers(hot, labels)
        np.random.seed(1)
        ticket, subsets = mb.run(generateSubsets=[3])
        scores = mb._last_number_scores
        assert len(ticket) == 6 and len(set(ticket)) == 6, ticket
        assert ticket == sorted(ticket, key=lambda n: (-scores[n], n)), "served most-probable-first"
        assert sum(1 for n in ticket if n >= 40) >= 4, f"the high, frequent numbers must lead the ticket: {ticket}"
        assert subsets[3] == ticket[:3], (subsets, ticket)
        scored = mb.score_numbers()
        assert set(scored) == set(int(v) for v in labels)
        assert sorted(ticket, key=lambda n: (-scored[n], n)) == ticket, "score_numbers ranks as the ticket is served"

        # Between-draw chain (21 Dec 2026): draw t -> draw t + 1, never inside one draw
        tiny = MarkovBayesian(); tiny.setMinOccurrences(0)
        tiny.fit(np.asarray([[1, 2], [3, 4], [1, 5]]), [1, 2, 3, 4, 5])
        assert tiny.transition_matrix.get(1) == {3: 0.5, 4: 0.5}, dict(tiny.transition_matrix)
        assert tiny.transition_matrix.get(3) == {1: 0.5, 5: 0.5} and not tiny.transition_matrix.get(5), dict(tiny.transition_matrix)
    finally:
        helpers = saved
    uniform = _uniform_ticket_mean_check(MarkovBayesian)
    planted = _planted_transition_check(MarkovBayesian)
    _equal_scores_tie_check(MarkovBayesian)
    print(f"MarkovBayesian self-check OK: log-temperature, Dirichlet posterior over 1-45, ticket {ticket} "
          f"most-probable-first, between-draw chain; uniform ticket means {uniform}; planted 7 -> 33: {planted}")
    return True


def _with_stub_history(cls, draws, labels):
    """Points the module-level `helpers` of cls's module at an in-memory history; returns the previous one."""
    module = sys.modules[cls.__module__]
    saved = module.helpers
    module.helpers = _StubHelpers(draws, labels)
    return module, saved


def _uniform_ticket_mean_check(cls, sizes=((45, 6), (70, 20)), seeds=120, draws=300, alpha=0.9, temperature=1.0, min_occurrences=3, max_z=3.5):
    """
    Uniform histories carry no information, so a label-symmetric row serves a
    uniformly random n-subset and its ticket mean has the range mean (K + 1)
    / 2 with a known standard error (n of K without replacement). Over
    `seeds` independent histories per size (lotto 6 of 45, keno 20 of 70) the
    mean ticket must lie within max_z standard errors (21 Dec 2026). The chain
    weight is high (alpha 0.9, untempered) so a chain tilt shows: the
    within-draw chain before 21 Dec 2026 fails it (lotto z 9.6-11.9, keno
    4.9-5.6 on these 120 seeds); the smaller-number tie-break of the Bayesian
    picks pulled keno low (34.7 on 200 other histories, z about -3). With
    the top-scored ticket (21 Dec 2026) the rows read keno z -2.1 / -2.2 on
    these fixed seeds and +0.2 / -0.4 on 600 other seeds (-1.0 for the
    parent on 400 more), so the 3.5 bound has room on both sides. Every
    ticket must also be the row's n best-scored numbers
    (_assert_top_scored_served).
    Returns {K: (mean ticket, range mean, z)}.
    """
    out = {}
    for K, n in sizes:
        labels = np.arange(1, K + 1)
        means = []
        for seed in range(seeds):
            r = np.random.default_rng(1000 * K + seed)
            history = [sorted(int(v) for v in r.choice(labels, size=n, replace=False)) for _ in range(draws)]
            module, saved = _with_stub_history(cls, history, labels)
            try:
                row = cls(); row.setAlpha(alpha); row.setMinOccurrences(min_occurrences); row.setSoftMAxTemperature(temperature)
                np.random.seed(seed)
                ticket, _ = row.run()
            finally:
                module.helpers = saved
            assert len(ticket) == n and len(set(ticket)) == n, ticket
            _assert_top_scored_served(cls, ticket, row._last_number_scores)
            means.append(np.mean(ticket))
        centre = (K + 1) / 2
        se = np.sqrt((K * K - 1) / 12 * (K - n) / (K - 1) / n / seeds)
        z = (np.mean(means) - centre) / se
        out[K] = (round(float(np.mean(means)), 2), centre, round(float(z), 1))
        assert abs(z) < max_z, f"{cls.__name__} {n} of {K}: uniform ticket mean {np.mean(means):.2f} against {centre} (z {z:.1f})"
    return out


def _equal_scores_tie_check(cls, seeds=20, K=30, n=6):
    """
    Equal scores go by the fit's random tie order (21 Dec 2026). History: 5
    draws per random permutation of 1-30, so every number is drawn equally
    often; min_occurrences prunes every transition and alpha 1 weights only
    the (empty) chain, so every number scores the same in both rows. Before 21 Dec 2026 the ticket was [1, 2, 3, 4, 5, 6] on every
    seed; now the tickets vary and their mean is within 3 standard errors of
    15.5.
    """
    r = np.random.default_rng(5)
    history = [sorted(int(v) for v in block) for _ in range(40) for block in r.permutation(np.arange(1, K + 1)).reshape(-1, n)]
    tickets = []
    for seed in range(seeds):
        module, saved = _with_stub_history(cls, history, np.arange(1, K + 1))
        try:
            row = cls(); row.setAlpha(1.0); row.setMinOccurrences(10 ** 9); row.setSoftMAxTemperature(0.5)
            np.random.seed(seed)
            ticket, _ = row.run()
        finally:
            module.helpers = saved
        assert not any(row.transition_matrix.values()) and len(set(row._last_number_scores.values())) == 1
        # the random tie order comes from np.random: under the pipeline's
        # seeding (Backtester reseeds per day and model) a run is reproducible
        module, saved = _with_stub_history(cls, history, np.arange(1, K + 1))
        try:
            again = cls(); again.setAlpha(1.0); again.setMinOccurrences(10 ** 9); again.setSoftMAxTemperature(0.5)
            np.random.seed(seed)
            assert again.run()[0] == ticket, f"{cls.__name__}: the same seed must serve the same ticket"
        finally:
            module.helpers = saved
        tickets.append(tuple(ticket))
    centre = (K + 1) / 2
    se = np.sqrt((K * K - 1) / 12 * (K - n) / (K - 1) / n / seeds)
    mean = float(np.mean(tickets))
    assert len(set(tickets)) > 1 and abs(mean - centre) < 3 * se, f"{cls.__name__}: equal scores served {tickets[:3]}..., mean {mean:.2f}"
    return mean


def _planted_history(seed, draws=600, K=45, n=6, cause=7, effect=33):
    """
    6 of 45 draws where `effect` is drawn exactly when `cause` was in the
    previous draw (so its overall frequency stays at chance, 6/45); the
    history ends on a draw holding `cause`.
    """
    r = np.random.default_rng(seed)
    others = [v for v in range(1, K + 1) if v != effect]
    history, previous = [], []
    while True:
        if cause in previous:
            draw = [effect] + [int(v) for v in r.choice(others, size=n - 1, replace=False)]
        else:
            draw = [int(v) for v in r.choice(others, size=n, replace=False)]
        previous = sorted(int(v) for v in draw)
        history.append(previous)
        if len(history) >= draws and cause in previous:
            return history


def _planted_transition_check(cls, seeds=10, alpha=0.67, temperature=0.47, min_occurrences=3, cause=7, effect=33):
    """
    A planted between-draw dependency (21 Dec 2026): `cause` in draw t makes
    `effect` certain in draw t + 1, and `effect`'s frequency is at chance. The
    row's own score must rank `effect` first on every seed, and the ticket
    must hold it - served first - on every seed, being the n best-scored
    numbers of the row (_assert_top_scored_served). The within-draw chain
    before 21 Dec 2026 served it on at most 1 of 10; ranking only a pool of
    sampled successors plus the Bayesian picks (earlier on 21 Dec 2026)
    served it on 9 of 10.
    Returns (seeds where it is the top score, seeds where it is in the ticket).
    """
    top, held = 0, 0
    for seed in range(seeds):
        history = _planted_history(seed, cause=cause, effect=effect)
        module, saved = _with_stub_history(cls, history, np.arange(1, 46))
        try:
            row = cls(); row.setAlpha(alpha); row.setMinOccurrences(min_occurrences); row.setSoftMAxTemperature(temperature)
            np.random.seed(seed)
            ticket, _ = row.run()
            scores = row._last_number_scores
        finally:
            module.helpers = saved
        _assert_top_scored_served(cls, ticket, scores)
        top += max(scores, key=lambda k: scores[k]) == effect
        held += bool(ticket) and ticket[0] == effect
    assert top == seeds and held == seeds, f"{cls.__name__}: {effect} after {cause} top-scored on {top}/{seeds}, served first on {held}/{seeds}"
    return top, held


def _assert_top_scored_served(cls, ticket, scores):
    """
    The served set-game ticket is the n highest-scored numbers of the row,
    most-probable-first (21 Dec 2026): no number left out scores above a
    served one, and the scores do not rise along the ticket.
    """
    left_out = [scores[num] for num in scores if num not in ticket]
    assert len(ticket) == len(set(ticket)) and all(num in scores for num in ticket), (cls.__name__, ticket)
    assert not left_out or min(scores[num] for num in ticket) >= max(left_out), \
        f"{cls.__name__}: a number left out of {ticket} scores {max(left_out)} above {min(scores[num] for num in ticket)}"
    assert all(scores[a] >= scores[b] for a, b in zip(ticket, ticket[1:])), f"{cls.__name__}: {ticket} not most-probable-first"


if __name__ == "__main__":
    _self_check()
