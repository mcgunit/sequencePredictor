import os


class MarkovMonteCarlo:
    """
    Thin voting wrapper around a Markov model: many simulated tickets (the
    Markov model's own generate_candidate_tickets / generate_voted_ticket),
    the numbers that win the most votes. The ticket-generation/voting logic
    itself lives on Markov, not here, to avoid maintaining two copies of the
    same code.

    Set games (2026-12-22): the simulated tickets are drawn from the chain's
    per-number scores (Markov.sample_set_tickets, sharpened by the
    temperature), the ticket is served most-voted-first, and the votes of a
    fit are drawn once - run() and score_numbers() on the same history and
    settings read the same votes, so score_numbers ranks the numbers as the
    ticket was served. Until then the tickets were sampled column by column,
    each pick above the previous one, and the votes piled up on the few high
    numbers the forced last columns could still take: on uniform 6-of-45
    histories the voted ticket averaged 38.1 against 23.0 and held 45 on 88%
    of them (400 histories, the Lotto settings); run() and score_numbers()
    voted on two separate samples.

    score_numbers gives the votes per VOTE_SCALE (1,000) simulated tickets
    (2026-12-28), whatever the number simulated: the trained rows read this
    column on the scale of 1,000 tickets, and more tickets make it steadier
    without moving it. How many a game needs is
    HyperoptStatistics.MARKOV_MC_SIMULATIONS.
    """

    VOTE_SCALE = 1000.0

    def __init__(self, markov_model):
        self.model = markov_model
        self.num_simulations = 1000
        self._vote_cache = {}      # {(fit, simulations, temperature, size): (ticket, votes, chain scores, tie order)}, set games

    def setNumOfSimulations(self, n):
        self.num_simulations = int(n)

    def generate_candidate_tickets(self, history_draws, n_tickets=None, temperature=None):
        return self.model.generate_candidate_tickets(
            history_draws,
            n_tickets=n_tickets if n_tickets is not None else self.num_simulations,
            temperature=temperature if temperature is not None else self.model.softMaxTemperature
        )

    def rank_candidate_tickets(self, history_draws, n_tickets=None, top_n=10, temperature=None):
        return self.model.rank_candidate_tickets(
            history_draws,
            n_tickets=n_tickets if n_tickets is not None else self.num_simulations,
            top_n=top_n,
            temperature=temperature if temperature is not None else self.model.softMaxTemperature
        )

    def generate_voted_ticket(self, history_draws, n_tickets=None, ticket_size=None, temperature=None):
        return self.model.generate_voted_ticket(
            history_draws,
            n_tickets=n_tickets if n_tickets is not None else self.num_simulations,
            ticket_size=ticket_size if ticket_size is not None else (self.model.draw_size or len(history_draws[0])),
            temperature=temperature if temperature is not None else self.model.softMaxTemperature
        )

    def _scaled(self, votes):
        """The votes per VOTE_SCALE simulated tickets: 1,000 simulations give the counts themselves."""
        n = int(self.num_simulations)
        return {number: count * self.VOTE_SCALE / n for number, count in votes.items()} if n > 0 else dict(votes)

    def _set_votes(self, history, ticket_size):
        """
        (ticket, votes) of a set game for the chain as built, drawn once per
        fit (2026-12-22): the key is the Markov fit's fingerprint (history
        and settings), the number of simulations, the temperature and the
        ticket size. A fit without a fingerprint is drawn every time.
        """
        fit = getattr(self.model, "_fit_key", None)
        key = None if fit is None else (fit, self.num_simulations, self.model.softMaxTemperature, int(ticket_size))
        cache = getattr(self, "_vote_cache", None)
        if cache is None:
            cache = self._vote_cache = {}
        if key is not None and key in cache:
            ticket, votes, chain, ties = cache[key]
            # the chain was rebuilt by the caller: give it back the ranking state the votes were drawn with
            self.model._last_chain_scores, self.model._tie_rank = dict(chain), dict(ties)
            return list(ticket), dict(votes)
        ticket, votes = self.generate_voted_ticket(
            history,
            n_tickets=self.num_simulations,
            ticket_size=ticket_size,
            temperature=self.model.softMaxTemperature
        )
        if key is not None:
            if len(cache) >= 16:
                cache.clear()
            cache[key] = (list(ticket), dict(votes), dict(self.model._last_chain_scores or {}), dict(self.model._tie_rank))
        return ticket, votes

    def run(self, generateSubsets=None, skipRows=0, skipLastColumns=0, specialColumnCount=0):
        if generateSubsets is None:
            generateSubsets = []

        numbers, _, unique_labels = self.model.load_numbers(
            skipRows=skipRows,
            skipLastColumns=skipLastColumns,
            specialColumnCount=specialColumnCount
        )

        if len(numbers) == 0:
            return [], {}

        self.model.build_markov_chain(numbers)

        history = numbers[-self.model.markov_order:]

        if not self.model.sorted_prediction:
            # Positional game (Pick3): the voted ticket below is a SORTED set
            # of the top-voted unique digits, i.e. not a valid drawn-order
            # ticket - it could never express [4,4,7] and its order carried
            # no meaning, so every straight/pair payout it was scored on was
            # against a scrambled ticket. Take the per-slot mode of the same
            # simulated tickets instead (ties -> lowest digit), in drawn
            # order, duplicates allowed - the same tallies score_positions
            # feeds the positional meta-learner.
            tallies = self._position_tallies(numbers, unique_labels)
            predicted_numbers = [
                max(slot.items(), key=lambda kv: (kv[1], -kv[0]))[0] for slot in tallies
            ]
        else:
            # most-voted-first (2026-12-22)
            predicted_numbers, votes = self._set_votes(history, len(numbers[-1]))

        # The row's own votes rank its subsets: the base chain's run() did
        # not run here, so its masses are empty and generate_best_subset
        # would fall back to the global frequency (found in review, 7 Oct 2026).
        self.model._last_number_scores = ({int(n): float(v) for n, v in votes.items()}
                                          if self.model.sorted_prediction else None)
        subsets = {}

        for subset_size in generateSubsets:
            subsets[subset_size] = self.model.generate_best_subset(
                predicted_numbers,
                subset_size
            )

        return predicted_numbers, subsets

    def score_numbers(self, skipRows=0, skipLastColumns=0, specialColumnCount=0):
        """
        Per-number score for stacking (Phase 1): the votes run() ranks its
        ticket by, as {number: votes per 1,000 simulated tickets} (_scaled).
        On a set game they are the very votes of run() when the history and
        the settings are the same (_set_votes) - never the chain's exact
        scores, which are the Markov row's column.
        """
        numbers, _, _ = self.model.load_numbers(
            skipRows=skipRows,
            skipLastColumns=skipLastColumns,
            specialColumnCount=specialColumnCount
        )

        if len(numbers) == 0:
            return {}

        self.model.build_markov_chain(numbers)
        history = numbers[-self.model.markov_order:]

        if self.model.sorted_prediction:
            _, votes = self._set_votes(history, len(numbers[-1]))
            return self._scaled(votes)

        _, votes = self.generate_voted_ticket(
            history,
            n_tickets=self.num_simulations,
            ticket_size=len(numbers[-1]),
            temperature=self.model.softMaxTemperature
        )

        return self._scaled(votes)

    def score_positions(self, skipRows=0, skipLastColumns=0, specialColumnCount=0):
        """
        Per-position digit scores for the positional (Pick3) meta-learner: one
        {digit: votes} dict per drawn position, in drawn order. Same chain
        build and the same num_simulations sampled tickets run()'s voting
        draws, tallied per slot ("how often was digit d sampled in position
        p") instead of pooled over the whole ticket - the pooled tally is
        exactly what discards the slot identity a positional game pays out
        on. Only meaningful with sorted_prediction=False (how Pick3 is
        configured): the sorted path dedupes and re-orders each sampled
        ticket, so a shortened ticket is tallied only for the slots it still
        has. Every digit of the game's label range is present (never sampled
        -> 0.0) so the consumer can build fixed-width feature vectors without
        guarding keys; a sampled value outside that range is dropped rather
        than invent an extra key (Markov now derives its fallback range from
        the loaded data, so this is purely defensive). Empty history returns
        [] - same convention as score_numbers' {}.
        """
        numbers, _, unique_labels = self.model.load_numbers(
            skipRows=skipRows,
            skipLastColumns=skipLastColumns,
            specialColumnCount=specialColumnCount
        )

        if len(numbers) == 0:
            return []

        self.model.build_markov_chain(numbers)
        return self._position_tallies(numbers, unique_labels)

    def _position_tallies(self, numbers, unique_labels):
        """
        Per-slot {digit: count} over num_simulations sampled tickets, chain
        already built. Shared by score_positions (meta-learner features) and
        run()'s positional ticket so both read the same distribution. Values
        outside the label range are dropped (defensive - Markov now derives
        its fallback range from the data, so this should not trigger).
        """
        history = numbers[-self.model.markov_order:]

        tickets = self.generate_candidate_tickets(
            history,
            n_tickets=self.num_simulations,
            temperature=self.model.softMaxTemperature
        )

        digits = [int(label) for label in unique_labels]
        num_positions = len(numbers[-1])
        position_scores = [{digit: 0.0 for digit in digits} for _ in range(num_positions)]

        for ticket in tickets:
            for pos, digit in enumerate(ticket[:num_positions]):
                digit = int(digit)
                if digit in position_scores[pos]:
                    position_scores[pos][digit] += 1.0

        return position_scores

def _self_check():
    """
    The set games' voted ticket (2026-12-22), on synthetic histories - no files touched
    (python3 -m src.MarkovMonteCarlo).
    """
    import sys
    from collections import Counter
    import numpy as np
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.append(here)
    from Markov import Markov

    def row(top, size, simulations=300, sorted_prediction=True):
        # the Lotto row's settings
        base = Markov(); base.setGameRange(1, top); base.setDrawSize(size); base.setSortedPrediction(sorted_prediction)
        base.setSoftMAxTemperature(0.866); base.setMinOccurrences(9); base.setAlpha(0.909); base.setRecencyWeight(1.406)
        base.setRecencyMode("linear"); base.setPairDecayFactor(0.83); base.setSmoothingFactor(0.999); base.setMarkovOrder(1)
        mc = MarkovMonteCarlo(base); mc.setNumOfSimulations(simulations)
        return mc

    def stub(mc, history, top):
        mc.model.load_numbers = lambda skipRows=0, skipLastColumns=0, specialColumnCount=0, years_back=None: (
            np.asarray(history[:len(history) - skipRows]), top, list(range(1, top + 1)))

    # no lean on uniform 6-of-45 histories, and the mirrored histories (n -> 46 - n) agree in distribution. Until
    # 2026-12-22 the tickets were sampled column by column above the previous pick and the vote averaged 38.1
    # (mirrored histories 38.1 too: a sum of 76.2 against 46), with 45 on 88% of the tickets.
    means, flipped_means, top_held = [], [], 0
    for seed in range(80):
        g = np.random.default_rng(3000 + seed)
        hist = np.sort(np.array([g.choice(np.arange(1, 46), size=6, replace=False) for _ in range(500)]), axis=1)
        np.random.seed(seed)
        mc = row(45, 6); stub(mc, hist, 45)
        ticket, _ = mc.run()
        assert len(set(ticket)) == 6 and all(1 <= v <= 45 for v in ticket), ticket
        fl = row(45, 6); stub(fl, np.sort(46 - hist, axis=1), 45)
        flipped, _ = fl.run()
        means.append(float(np.mean(ticket))); flipped_means.append(float(np.mean(flipped))); top_held += 45 in ticket
    se = float(np.std(means, ddof=1) / np.sqrt(len(means)))
    se_sum = float(np.std(np.add(means, flipped_means), ddof=1) / np.sqrt(len(means)))
    assert abs(np.mean(means) - 23.0) < 3 * se, (np.mean(means), se)
    assert abs(np.mean(means) + np.mean(flipped_means) - 46.0) < 3 * se_sum + 3 * se, (np.mean(means), np.mean(flipped_means))
    assert top_held <= 24, top_held          # 6/45 of 80 is about 11

    # a planted dependency leads the vote: whenever the third number of a draw was 20, the next draw's third is 25
    p_rng = np.random.default_rng(11)
    planted = []
    for _ in range(2500):
        if planted and planted[-1][2] == 20:
            low = [int(v) for v in p_rng.choice(np.arange(1, 25), size=2, replace=False)]
            high = [int(v) for v in p_rng.choice(np.arange(26, 46), size=3, replace=False)]
            planted.append(sorted(low + [25] + high))
        else:
            planted.append(sorted(int(v) for v in p_rng.choice(np.arange(1, 46), size=6, replace=False)))
    planted.append([3, 11, 20, 31, 38, 44])
    np.random.seed(2)
    pl = row(45, 6); stub(pl, planted, 45)
    planted_ticket, _ = pl.run()
    assert planted_ticket[0] == 25, planted_ticket

    # score_numbers returns the votes the ticket was served on (one draw per fit), most-voted-first, and the keno
    # subsets are the ticket's first numbers. Before: two separate samples, and the ticket sorted by value.
    g = np.random.default_rng(77)
    keno = np.sort(np.array([g.choice(np.arange(1, 71), size=20, replace=False) for _ in range(400)]), axis=1)
    np.random.seed(5)
    kr = row(70, 20, simulations=200); stub(kr, keno, 70)
    served, subsets = kr.run(generateSubsets=[5, 10], skipRows=2)
    run_votes = dict(kr.model._last_number_scores)
    np.random.rand(7)                         # the stream moves on; the fit's votes do not
    votes = kr.score_numbers(skipRows=2)
    assert votes == {v: n * 1000.0 / 200 for v, n in run_votes.items()}, "run() and score_numbers() read the same votes"
    assert all(votes[x] >= votes[y] for x, y in zip(served, served[1:])), [votes[v] for v in served]
    assert min(votes[v] for v in served) >= max((n for v, n in votes.items() if v not in served), default=0)
    assert subsets[5] == served[:5] and subsets[10] == served[:10], subsets
    assert kr.score_numbers(skipRows=3) != votes, "another history is another fit"
    kr.setNumOfSimulations(300)
    revoted = kr.score_numbers(skipRows=2)
    assert abs(sum(revoted.values()) - 1000 * 20) < 1e-6 and all(abs(v * 0.3 - round(v * 0.3)) < 1e-9 for v in revoted.values()) \
        and revoted != votes, "another number of simulations is another vote, on the same scale"
    kr.setNumOfSimulations(1000)
    assert all(v == int(v) for v in kr.score_numbers(skipRows=2).values()), "1,000 simulations: the counts themselves"

    # more simulated tickets make the vote depend less on the random state (2026-12-28): the same day voted twice
    small = np.sort(np.array([g.choice(np.arange(1, 51), size=5, replace=False) for _ in range(1500)]), axis=1)

    def two_seeds(simulations, top=50, size=5):
        columns = []
        for seed in (1, 2):
            again = row(top, size, simulations=simulations); stub(again, small, top)
            np.random.seed(seed)
            scores = again.score_numbers()
            columns.append([scores.get(v, 0.0) for v in range(1, top + 1)])
        return float(np.corrcoef(columns)[0, 1])

    few, many = two_seeds(1000), two_seeds(64000)
    assert many > 0.98 and many > few + 0.05, (few, many)

    # a positional game keeps its per-slot vote: drawn order, repeats allowed, nothing cached
    d_rng = np.random.default_rng(9)
    digits = np.array([[7, 7, int(d_rng.integers(0, 10))] for _ in range(300)])
    pos = row(9, 3, simulations=100, sorted_prediction=False); pos.model.setGameRange(0, 9)
    pos.model.load_numbers = lambda skipRows=0, skipLastColumns=0, specialColumnCount=0, years_back=None: (digits, 10, list(range(10)))
    np.random.seed(1)
    pos_ticket, _ = pos.run()
    assert pos_ticket[:2] == [7, 7] and len(pos_ticket) == 3 and not pos._vote_cache, pos_ticket

    print(f"MarkovMonteCarlo self-check OK: uniform 6-of-45 histories give a voted ticket mean of {np.mean(means):.2f} +/- {se:.2f} "
          f"(23.0; mirrored histories {np.mean(flipped_means):.2f}), 45 on {top_held} of 80 tickets, the planted number leads the vote, "
          f"score_numbers returns the served votes per 1,000 tickets (two seeds correlate at {few:.2f} with 1,000 of them, {many:.2f} with 64,000), subsets are the ticket's first numbers, positional vote unchanged")


if __name__ == "__main__":
    _self_check()
