import os
import sys
from collections import Counter

# Dynamically adjust the import path for Helpers
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))
src_dir = os.path.join(parent_dir, 'src')

if current_dir not in sys.path:
    sys.path.append(current_dir)
if src_dir not in sys.path:
    sys.path.append(src_dir)

from Markov import Markov
from MarkovBayesian import MarkovBayesian
from PoissonMonteCarlo import PoissonMonteCarlo
from LaplaceMonteCarlo import LaplaceMonteCarlo
from PoissonMarkov import PoissonMarkov


class HybridStatisticalModel():
    """
    Meta-ensemble: runs Markov, MarkovBayesian, PoissonMonteCarlo,
    LaplaceMonteCarlo, and PoissonMarkov independently each round, then takes
    the most-voted number(s) across all of them.

    "Position" only has a genuine, fixed meaning for positional games (Pick3 -
    hundreds/tens/units digit). For non-positional games (Keno, Lotto,
    Euromillions, ...) numbers are an unordered set, so voting there is a
    plain frequency tally across every voter's predicted numbers rather than
    a per-index vote. This is driven by the same sorted_prediction flag used
    throughout the rest of the codebase: True (default, non-positional) means
    a frequency vote; False (Pick3) means a per-position vote.
    """

    def __init__(self):
        self.dataPath = ""
        self.sorted_prediction = True

        self.markov = Markov()
        self.markov_bayesian = MarkovBayesian()
        self.poisson_mc = PoissonMonteCarlo()
        self.laplace_mc = LaplaceMonteCarlo()
        self.poisson_markov = PoissonMarkov()

        self.voters = [
            self.markov,
            self.markov_bayesian,
            self.poisson_mc,
            self.laplace_mc,
            self.poisson_markov,
        ]
        self._last_tie_scores = {}        # the voters' summed normalised scores of the last run()
        self.last_tie_decided_places = 0  # ticket places the last run()'s tie-break decided
        self.last_tie_class_size = 0      # size of the vote class cut at the last place

    def setDataPath(self, dataPath):
        self.dataPath = dataPath
        for voter in self.voters:
            voter.setDataPath(dataPath)

    def setSortedPrediction(self, use):
        """
        Disable for positional games (Pick3) so voting happens per-position
        instead of as a plain frequency tally - see class docstring.
        """
        self.sorted_prediction = bool(use)
        self.markov.setSortedPrediction(use)
        self.markov_bayesian.setSortedPrediction(use)
        self.poisson_mc.setSortedPrediction(use)
        self.laplace_mc.setSortedPrediction(use)
        self.poisson_markov.setSortedPrediction(use)

    # Shared hyperparameters applied across whichever voters actually expose
    # them - kept as the same setter names/signatures HyperoptStatistics.py's
    # objective_hybrid already tunes, so that file needs no changes.
    def setSoftMaxTemperature(self, value):
        self.markov.setSoftMAxTemperature(value)
        self.markov_bayesian.setSoftMAxTemperature(value)

    def setAlpha(self, value):
        self.markov.setAlpha(value)
        self.markov_bayesian.setAlpha(value)

    def setMinOccurrences(self, value):
        self.markov.setMinOccurrences(value)
        self.markov_bayesian.setMinOccurrences(value)

    def setNumberOfSimulations(self, value):
        self.poisson_mc.setNumOfSimulations(value)
        self.laplace_mc.setNumOfSimulations(value)
        self.poisson_markov.setNumberOfSimulations(value)

    def clear(self):
        # Each voter resets its own state internally at the start of its own
        # run() - nothing to clear here.
        pass

    def _vote_positional(self, voter_predictions, n_predictions):
        """One vote per voter per position; the majority digit wins each slot."""
        result = []
        for pos in range(n_predictions):
            votes = Counter(
                int(prediction[pos])
                for prediction in voter_predictions
                if pos < len(prediction)
            )
            if votes:
                result.append(votes.most_common(1)[0][0])
        return result

    def _vote_frequency(self, voter_predictions):
        """Tally of how often each number appears across all voters' predictions."""
        votes = Counter()
        for prediction in voter_predictions:
            for num in prediction:
                votes[int(num)] += 1
        return votes

    def _tie_scores(self, voters):
        """
        Each voter's own per-number scores from its last run()
        (_last_number_scores), divided by that voter's largest score, summed
        over the voters (21 Dec 2026). The second sort key of the vote: it
        decides the places inside a vote tie, never across vote classes.
        """
        summed = Counter()
        for voter in voters:
            scores = dict(getattr(voter, "_last_number_scores", None) or {})
            top = max((float(v) for v in scores.values()), default=0.0)
            if top <= 0:
                continue
            for num, score in scores.items():
                summed[int(num)] += float(score) / top
        return dict(summed)

    def _rank(self, vote_counts, numbers, tie_scores):
        """Most votes first, then the voters' summed normalised scores, then the number (fully tied only)."""
        tie_scores = tie_scores or {}
        return sorted(numbers, key=lambda n: (-vote_counts.get(n, 0), -tie_scores.get(int(n), 0.0), n))

    def _count_tie_decided(self, vote_counts, ranked, n_places):
        """
        How many of the first n_places were decided by the tie-break: the
        places held by the vote class cut at place n_places, when that class
        is larger than the places it gets (0 when the cut falls between two
        vote classes).
        """
        if len(ranked) <= n_places or n_places <= 0:
            return 0, 0
        cut_votes = vote_counts.get(ranked[n_places - 1], 0)
        tie_class = sum(1 for n in ranked if vote_counts.get(n, 0) == cut_votes)
        kept = sum(1 for n in ranked[:n_places] if vote_counts.get(n, 0) == cut_votes)
        if tie_class > kept:
            return kept, tie_class
        return 0, 0

    def generate_best_subset(self, vote_counts, predicted_numbers, nSubset, tie_scores=None):
        """
        Top-N most-voted numbers from this round's tally, most-voted first;
        a vote tie goes to the voters' summed normalised scores (21 Dec 2026;
        it went to the smallest numbers, and the subset was sorted by value).
        """
        if tie_scores is None:
            tie_scores = self._last_tie_scores
        return self._rank(vote_counts, predicted_numbers, tie_scores)[:nSubset]

    def run(self, generateSubsets=[], skipRows=0, skipLastColumns=0, specialColumnCount=0):
        voter_predictions = []
        voted = []
        self._last_tie_scores = {}
        self.last_tie_decided_places = 0
        self.last_tie_class_size = 0

        for voter in self.voters:
            try:
                prediction, _ = voter.run(
                    generateSubsets=[],
                    skipRows=skipRows,
                    skipLastColumns=skipLastColumns,
                    specialColumnCount=specialColumnCount
                )
                if prediction:
                    voter_predictions.append([int(num) for num in prediction])
                    voted.append(voter)
            except Exception:
                # A single voter failing this round shouldn't sink the whole
                # ensemble - vote with whichever voters succeeded.
                continue

        if not voter_predictions:
            return [], {}

        n_predictions = len(voter_predictions[0])

        if self.sorted_prediction:
            # Five voters of n numbers give votes of 1-3, so place n nearly
            # always falls inside a vote tie. The tie goes to the voters'
            # summed normalised scores, and the ticket is served most-voted
            # first (21 Dec 2026; the tie went to the smallest numbers and the
            # ticket was sorted by value). last_tie_decided_places records how
            # many places the tie-break decided this run.
            vote_counts = self._vote_frequency(voter_predictions)
            self._last_tie_scores = self._tie_scores(voted)
            ranked = self._rank(vote_counts, list(vote_counts), self._last_tie_scores)
            final_predictions = ranked[:n_predictions]
            self.last_tie_decided_places, self.last_tie_class_size = self._count_tie_decided(vote_counts, ranked, n_predictions)
        else:
            final_predictions = self._vote_positional(voter_predictions, n_predictions)
            vote_counts = self._vote_frequency(voter_predictions)

        subsets = {}
        if generateSubsets:
            for subset_size in generateSubsets:
                subsets[subset_size] = self.generate_best_subset(vote_counts, final_predictions, subset_size, self._last_tie_scores)

        return final_predictions, subsets


class _StubVoter:
    """A voter with a fixed ticket and fixed per-number scores, for the self-check."""

    def __init__(self, ticket, scores):
        self.ticket = list(ticket)
        self._last_number_scores = dict(scores)

    def run(self, **kwargs):
        return list(self.ticket), {}


def _self_check():
    """
    The vote tie-break of 21 Dec 2026 (audit finding stats-4). Mirror test:
    relabel every number n as 46 - n in the voters' tickets and scores; the
    ticket must be the mirror of the original ticket. Breaking ties by
    number value (the code before that date) keeps the smallest numbers of
    the tie class on both sides, so the mirror fails whenever the tie
    decides a place. Also checks the recorded count of tie-decided places.
    """
    import numpy as np
    rng = np.random.default_rng(5)
    top, decided_runs = 45, 0
    for trial in range(20):
        tickets = [[int(v) for v in rng.choice(np.arange(1, top + 1), size=6, replace=False)] for _ in range(5)]
        scores = [{n: float(rng.random()) for n in range(1, top + 1)} for _ in range(5)]
        h = HybridStatisticalModel()
        h.voters = [_StubVoter(t, s) for t, s in zip(tickets, scores)]
        ticket, subsets = h.run(generateSubsets=[3])
        decided, tie_class = h.last_tie_decided_places, h.last_tie_class_size

        m = HybridStatisticalModel()
        m.voters = [_StubVoter([top + 1 - n for n in t], {top + 1 - n: v for n, v in s.items()}) for t, s in zip(tickets, scores)]
        mirrored, mirrored_subsets = m.run(generateSubsets=[3])
        assert mirrored == [top + 1 - n for n in ticket], (trial, ticket, mirrored)
        assert mirrored_subsets[3] == [top + 1 - n for n in subsets[3]] and subsets[3] == ticket[:3]
        assert (m.last_tie_decided_places, m.last_tie_class_size) == (decided, tie_class)

        votes = h._vote_frequency([v.ticket for v in h.voters])
        assert [votes[n] for n in ticket] == sorted((votes[n] for n in ticket), reverse=True), "most-voted first"
        if decided:
            decided_runs += 1
            cut = votes[ticket[-1]]
            tie_members = [n for n in votes if votes[n] == cut]
            assert len(tie_members) == tie_class > decided
            tie = h._last_tie_scores
            kept = [n for n in ticket if votes[n] == cut]
            assert len(kept) == decided and min(tie[n] for n in kept) >= max(tie[n] for n in tie_members if n not in kept)
    assert decided_runs >= 10, decided_runs

    # no scores from any voter: the vote still serves a ticket (ties by number, recorded)
    bare = HybridStatisticalModel()
    bare.voters = [_StubVoter(t, {}) for t in ([1, 2, 3], [3, 4, 5])]
    assert bare.run()[0] == [3, 1, 2] and bare.last_tie_decided_places == 2

    # A real MarkovBayesian voter (21 Dec 2026): the tie-break reads the
    # scores of the voter's own last run(), and with that voter alone (every
    # vote 1, so the tie decides every place) the Hybrid ticket is the
    # voter's ticket - its n best-scored numbers, in its order.
    import MarkovBayesian as mb_module
    r = np.random.default_rng(9)
    history = [sorted(int(v) for v in r.choice(np.arange(1, top + 1), size=6, replace=False)) for _ in range(300)]
    module, saved = mb_module._with_stub_history(MarkovBayesian, history, np.arange(1, top + 1))
    try:
        for seed in range(5):
            solo = HybridStatisticalModel()
            solo.markov_bayesian.setAlpha(0.6); solo.markov_bayesian.setMinOccurrences(3); solo.markov_bayesian.setSoftMAxTemperature(0.5)
            solo.voters = [solo.markov_bayesian]
            np.random.seed(seed)
            ticket, _ = solo.run()
            voter_scores = solo.markov_bayesian._last_number_scores
            peak = max(voter_scores.values())
            assert solo._last_tie_scores == {n: s / peak for n, s in voter_scores.items()}, "tie scores = the voter's own normalised scores"
            assert ticket == solo.markov_bayesian.top_scored(voter_scores, 6), (ticket, solo.markov_bayesian.top_scored(voter_scores, 6))
    finally:
        module.helpers = saved
    print(f"HybridStatisticalModel self-check OK: mirrored voters give the mirrored ticket on 20 of 20 runs, "
          f"the tie-break decided places on {decided_runs} of them")
    return True


if __name__ == "__main__":
    _self_check()
