"""
The deep-learning rows' ticket decode - one module for serving (Predictor.deepLearningMethod) and the tuner
(HyperoptDeepLearning.deepLearningMethod, and the backtests that run through it), so both play the same numbers
(21 Dec 2026).

  the ticket      decode_ticket(). On a set game (every game that is not positional: lotto, EuroMillions,
                  EuroDreams, Vikinglotto, keno) the main block is the top n numbers by the row's own inclusion
                  probability - the probability summed over the main positions
                  (Helpers.score_numbers_from_prediction) - most probable first (2026-12-22, decision taken on the
                  second audit's dl-core-and-fixes-3). Until then it was the per-position argmax of the sorted
                  positions (since 21 Dec 2026 with repeats refilled): a number whose probability is spread over
                  several positions was never played and the range edges, whose mass sits on one position, always
                  were - lotto's DL rows held 44 or 45 on 95% of their tickets - so a row with a real inclusion
                  signal lost most of it at the ticket (a perfect row on a draw with six heavier balls kept 23% of
                  its edge). The ranking is the one the keno subsets, lotto's extra numbers and the tickets'
                  stored order already used, so the ticket, its order and the extras now come from one list.
                  A SERIES BREAK for the DL rows' hits on the set games and for the vote rows that read them.
                  The specials: a single special (the dream number, the viking, lotto's bonus slot) is its
                  position's most probable value, as before. Two or more specials are drawn without replacement
                  (EuroMillions' two stars), so they are the top k by the probability summed over the special
                  positions, most probable first (2026-12-22, dl-core-and-fixes-7: the argmax of two star
                  positions could give the same star twice, a ticket that plays one star).
                  The positional games (pick3, Joker+, the markets) keep the per-position argmax: a repeated
                  digit is a valid ticket there.

  the argmax      argmax_ticket(): the per-position argmax, kept for diagnostics (LearningCheck's servedTicket is
                  this ticket) and as the positional games' decode. It is no longer served on a set game.

  keno subsets    keno_subsets(): the 5-10 number sub-selections are the global top-k by inclusion probability
                  (the EV-optimal k-subset), taken over the whole label range. Until 21 Dec 2026 they were the
                  top-k within the argmax ticket, so a number with a high inclusion that is no position's argmax
                  could never be played. Since 2026-12-22 the 20-number ticket is the top 20 of the same list, so
                  every subset is the head of the ticket.

    python3 -m src.DeepLearningDecode        # self-check
"""

from __future__ import annotations

import numpy as np

try:
    from src.Helpers import Helpers, is_positional_game
    from src.MultiPick import order_for
except ImportError:  # imported from within src/
    from Helpers import Helpers, is_positional_game
    from MultiPick import order_for

_helpers = Helpers()


def argmax_ticket(raw, labels):
    """The per-position argmax, decoded through labels: the positional games' ticket, and a diagnostic on a set
    game (what was served there until 2026-12-22)."""
    return [int(labels[i]) for i in np.argmax(np.asarray(raw, dtype=float), axis=-1)]


def main_rows(raw, game):
    """
    The positions that hold the main numbers: the first MultiPick.PROBABILITY_ORDER count of an ordered game (the
    same block Predictor's probability order scores), the whole prediction for keno and for any game without a count.
    """
    raw = np.asarray(raw, dtype=float)
    mains = order_for(game)[1]
    return raw[:mains] if mains and len(raw) > mains else raw


def special_rows(raw, game):
    """The positions after the main ones (stars, the dream number, the viking, lotto's bonus slot); none for keno."""
    raw = np.asarray(raw, dtype=float)
    return raw[len(main_rows(raw, game)):]


def inclusion_scores(raw, labels, game):
    """{number: probability summed over the main positions} - the row's own inclusion probability."""
    return _helpers.score_numbers_from_prediction(main_rows(raw, game), labels)


def special_scores(raw, labels, game):
    """{number: probability summed over the special positions}; {} for a game without special positions."""
    rows = special_rows(raw, game)
    return _helpers.score_numbers_from_prediction(rows, labels) if len(rows) else {}


def ranked_numbers(scores):
    """The numbers of a {number: score} dict, highest score first; equal scores keep the dict's (label) order."""
    return [int(n) for n in sorted(scores, key=lambda n: scores[n], reverse=True)]


def special_ticket(raw, labels, game):
    """
    The special block of a set game's ticket. One special position: its most probable value. Two or more (EuroMillions'
    stars, drawn without replacement): the top k by the probability summed over those positions, most probable first,
    so never the same star twice (2026-12-22). Only a number the special positions give any probability can be played
    (on the dual-head rows the main range has none there); should fewer than k have any, the per-position argmax
    stands, as before.
    """
    rows = special_rows(raw, game)
    if len(rows) == 0:
        return []
    picks = argmax_ticket(rows, labels)
    if len(rows) < 2:
        return picks
    scores = special_scores(raw, labels, game)
    ranked = [n for n in ranked_numbers(scores) if scores[n] > 0.0]
    return ranked[:len(rows)] if len(ranked) >= len(rows) else picks


def decode_ticket(raw, labels, game):
    """
    The row's ticket (see the module docstring). A positional game: the per-position argmax. A set game: the top n
    numbers by inclusion probability over the main positions, most probable first (n = the main positions), then the
    special block (special_ticket). The ticket has as many numbers as the prediction has positions.
    """
    if is_positional_game(game):
        return argmax_ticket(raw, labels)
    mains = len(main_rows(raw, game))
    return ranked_numbers(inclusion_scores(raw, labels, game))[:mains] + special_ticket(raw, labels, game)


def keno_subsets(number_scores, sizes, generate):
    """
    The keno sub-selections: for each size the global top-k of number_scores. generate is
    Helpers.generate_subset_from_scores, given the whole label range in inclusion order as its candidates, so its
    "a subset of the ticket" filter keeps every number (its contract is unchanged).
    """
    ranked = ranked_numbers(number_scores)
    return [generate(number_scores, ranked, size, mode="top") for size in sizes]


# --- self-check -------------------------------------------------------------------------------------------------

def _peaked(rows, classes, peaks, peak=0.30, floor=None, extra=None):
    """A (rows, classes) softmax-like array: row i peaks at class peaks[i]; extra = {class: probability} on every row."""
    raw = np.full((rows, classes), 0.0)
    for i in range(rows):
        raw[i, peaks[i]] = peak
        for cls, p in (extra or {}).items():
            raw[i, cls] = p
        free = [c for c in range(classes) if raw[i, c] == 0.0]
        raw[i, free] = (1.0 - raw[i].sum()) / len(free)
    return raw


def _biased_draws(rng, weights, drawn, count):
    """count sorted draws of `drawn` balls without replacement, ball i with weight weights[i] (Gumbel top-k)."""
    keys = rng.gumbel(size=(count, len(weights))) + np.log(weights)[None, :]
    return np.sort(np.argpartition(-keys, drawn, axis=1)[:, :drawn], axis=1)


def _self_check():
    generate = _helpers.generate_subset_from_scores

    # lotto: 6 mains + the bonus slot, labels 1..45. Positions 0 and 1 both peak at 23, the bonus at 12 (a main);
    # 41 has 0.2 on every slot and is no slot's argmax.
    labels = list(range(1, 46))
    peaks = [22, 22, 11, 9, 37, 6, 11]          # numbers 23, 23, 12, 10, 38, 7 | bonus 12
    raw = _peaked(7, 45, peaks, extra={40: 0.2})
    old = argmax_ticket(raw, labels)
    assert old[:6] == [23, 23, 12, 10, 38, 7], old
    ticket = decode_ticket(raw, labels, "lotto")
    # the top six by inclusion over the six main slots, most probable first: 41 (6 x 0.2), 23 (two peaks), then the
    # four single peaks
    assert ticket[:2] == [41, 23] and sorted(ticket[2:6]) == [7, 10, 12, 38], ticket
    assert ticket[:6] == ranked_numbers(inclusion_scores(raw, labels, "lotto"))[:6]
    assert ticket[6] == 12, ticket              # one special slot: its most probable value, even where it repeats a main
    assert len(ticket) == len(old)

    # 2026-12-22 (dl-core-and-fixes-3): the ticket is the inclusion ranking, not the argmax, also when no main repeats.
    # 20 has 0.15 on each of the six slots (inclusion 0.9) and is no slot's argmax; the slots peak at 1, 9, 18, 27, 36
    # and 45 with 0.22 each. The argmax ticket never plays 20; the served ticket leads with it.
    raw = _peaked(6, 45, [0, 8, 17, 26, 35, 44], peak=0.22, extra={19: 0.15})
    assert argmax_ticket(raw, labels) == [1, 9, 18, 27, 36, 45]
    ticket = decode_ticket(raw, labels, "lotto")
    assert ticket[0] == 20 and len(set(ticket)) == 6 and set(ticket) - {20} < {1, 9, 18, 27, 36, 45}, ticket
    scores = inclusion_scores(raw, labels, "lotto")
    assert [scores[n] for n in ticket] == sorted(scores.values(), reverse=True)[:6], "most probable first"

    # A row that has learned a biased draw exactly (the true per-position distributions): balls 20-25 are 1.5 times as
    # heavy. The argmax of the sorted positions plays the order-statistic modes and keeps little of that edge; the
    # served ticket is the six heavy balls.
    rng = np.random.default_rng(20261222)
    weights = np.ones(45)
    weights[19:25] = 1.5
    fit, fresh = _biased_draws(rng, weights, 6, 120000), _biased_draws(rng, weights, 6, 60000)
    perfect = np.stack([np.bincount(fit[:, p], minlength=45) / len(fit) for p in range(6)])
    hits = lambda numbers: float(np.isin(fresh, np.array(numbers) - 1).sum(axis=1).mean())
    served, argmax = decode_ticket(perfect, labels, "lotto"), argmax_ticket(perfect, labels)
    assert sorted(served) == [20, 21, 22, 23, 24, 25], served
    fair = 6 * 6 / 45
    assert hits(served) - fair > 0.25 and hits(argmax) - fair < 0.5 * (hits(served) - fair), (hits(served), hits(argmax), fair)

    # No tilt of its own (2026-12-23): on fair histories the per-position frequencies - a row that has learned the
    # marginals and nothing else - give a ticket centred on the middle of the range that holds the two edge numbers at
    # the fair rate, in the 20 keno numbers and in the 5 played ones; the argmax holds both edges nearly every time.
    # This is the decode; a row whose own probabilities are flatter or sharper than the draw's shows that instead.
    for game, numbers, drawn, runs, draws in (("lotto", 45, 6, 400, 1000), ("keno", 70, 20, 400, 1000)):
        edges = heads = argmaxEdges = 0
        means = []
        for _ in range(runs):
            rows = _biased_draws(rng, np.ones(numbers), drawn, draws)
            learned = np.stack([np.bincount(rows[:, p], minlength=numbers) / draws for p in range(drawn)])
            fairTicket = decode_ticket(learned, list(range(1, numbers + 1)), game)
            edges += len({1, numbers} & set(fairTicket))
            heads += len({1, numbers} & set(fairTicket[:5]))
            argmaxEdges += len({1, numbers} & set(argmax_ticket(learned, list(range(1, numbers + 1)))))
            means.append(np.mean(fairTicket))
        centre, spread = (numbers + 1) / 2, np.sqrt((numbers + 1) * (numbers - drawn) / (12 * drawn * runs))
        assert abs(np.mean(means) - centre) < 3.3 * spread, (game, np.mean(means), centre, spread)
        for held, size in ((edges, drawn), (heads, 5)):
            rate = size / numbers
            assert abs(held - 2 * runs * rate) < 3.3 * np.sqrt(2 * runs * rate * (1 - rate)), (game, size, held, 2 * runs * rate)
        assert argmaxEdges > 1.5 * runs, (game, argmaxEdges)

    # EuroMillions, dual head (Helpers.combine_special_prediction): 5 mains over 1..50, 2 stars over 1..12 on a
    # combined label axis. Both star positions peak at 3: the stars are the top two by summed probability, 3 and 9,
    # never 3 twice (2026-12-22, dl-core-and-fixes-7).
    main = _peaked(5, 50, [6, 6, 20, 33, 44])
    stars = _peaked(2, 12, [2, 2], extra={8: 0.2})
    combined, comb_labels = _helpers.combine_special_prediction(main, stars, range(1, 51), range(1, 13))
    assert argmax_ticket(combined, comb_labels)[5:] == [3, 3]
    ticket = decode_ticket(combined, comb_labels, "euromillions")
    assert len(ticket) == 7 and len(set(ticket[:5])) == 5 and ticket[0] == 7 and set(ticket[:4]) == {7, 21, 34, 45}, ticket
    assert all(1 <= n <= 50 for n in ticket[:5]), ticket
    assert ticket[5:] == [3, 9], ticket
    # two different argmax stars are not the answer either: 6 has 0.25 on both positions and leads, then 2 (label order)
    stars = _peaked(2, 12, [1, 10], extra={5: 0.25})
    combined, comb_labels = _helpers.combine_special_prediction(main, stars, range(1, 51), range(1, 13))
    assert argmax_ticket(combined, comb_labels)[5:] == [2, 11]
    assert decode_ticket(combined, comb_labels, "euromillions")[5:] == [6, 2]
    # a special head with a single class that has any probability: the argmax stands (nothing else can be played)
    lone = np.zeros((2, 12))
    lone[:, 4] = 1.0
    combined, comb_labels = _helpers.combine_special_prediction(main, lone, range(1, 51), range(1, 13))
    assert decode_ticket(combined, comb_labels, "euromillions")[5:] == [5, 5]
    # one special (EuroDreams' dream number, Vikinglotto's viking): its most probable value, in its own range
    mainSix = _peaked(6, 40, [0, 7, 14, 21, 28, 39])
    dream = _peaked(1, 5, [3])
    combined, comb_labels = _helpers.combine_special_prediction(mainSix, dream, range(1, 41), range(1, 6))
    ticket = decode_ticket(combined, comb_labels, "eurodreams")
    assert len(ticket) == 7 and ticket[6] == 4 and sorted(ticket[:6]) == [1, 8, 15, 22, 29, 40], ticket

    # keno: the whole 20-number ticket is the main block - the top 20 by inclusion, 70 (20 x 0.25) first
    klabels = list(range(1, 71))
    kpeaks = [0, 0] + [3 * i for i in range(1, 19)]       # 1 twice
    kraw = _peaked(20, 70, kpeaks, peak=0.30, extra={69: 0.25})
    kticket = decode_ticket(kraw, klabels, "keno")
    assert len(kticket) == 20 and len(set(kticket)) == 20, kticket
    assert kticket[:2] == [70, 1], kticket
    assert len(set(argmax_ticket(kraw, klabels))) == 19 and 70 not in argmax_ticket(kraw, klabels)

    # positional: pick3's repeated digit is a valid ticket and stays; the argmax, position by position
    praw = _peaked(3, 10, [5, 5, 5])
    assert decode_ticket(praw, list(range(10)), "pick3") == [5, 5, 5]
    praw = _peaked(3, 10, [7, 0, 7], extra={4: 0.25})
    assert decode_ticket(praw, list(range(10)), "pick3") == argmax_ticket(praw, list(range(10))) == [7, 0, 7]
    jraw = _peaked(7, 12, [1, 1, 2, 3, 4, 5, 11])
    assert decode_ticket(jraw, list(range(12)), "jokerplus") == argmax_ticket(jraw, list(range(12)))

    # keno subsets: the global top-k by inclusion for k = 5..10, nested, never the top-k within the argmax ticket -
    # and since 2026-12-22 the head of the served ticket
    scores = inclusion_scores(kraw, klabels, "keno")
    globalTop = ranked_numbers(scores)
    subsets = keno_subsets(scores, range(5, 11), generate)
    differs = False
    for k, subset in zip(range(5, 11), subsets):
        assert sorted(subset) == sorted(globalTop[:k]) == sorted(kticket[:k]), (k, subset, globalTop[:k])
        assert len(set(subset)) == k
        oldSubset = generate(scores, argmax_ticket(kraw, klabels), k, mode="top")   # before 21 Dec 2026
        differs |= sorted(oldSubset) != sorted(subset)
    assert differs and 70 in subsets[0]
    for small, large in zip(subsets, subsets[1:]):
        assert set(small) <= set(large)

    print("DeepLearningDecode self-check passed")


if __name__ == "__main__":
    _self_check()
