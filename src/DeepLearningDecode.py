"""
The deep-learning rows' ticket decode - one module for serving (Predictor.deepLearningMethod) and the tuner
(HyperoptDeepLearning.deepLearningMethod, and the backtests that run through it), so both play the same numbers
(21 Dec 2026).

  the ticket      decode_ticket(): the per-position argmax. On a set game (every game that is not positional:
                  lotto, EuroMillions, EuroDreams, Vikinglotto, keno) two positions with the same argmax used to
                  put one number on the ticket twice, and scoring is a set intersection, so the row played fewer
                  numbers than the game draws (a five-distinct lotto ticket expects 5*6/45 = 0.667 hits instead of
                  0.8). Since 21 Dec 2026 the main block keeps the first occurrence of each number and the free
                  places are refilled from the row's own inclusion ranking (the probability summed over the main
                  positions, Helpers.score_numbers_from_prediction), best unused number first - the way the
                  boosting rows build theirs (BoostingBase._build_ticket). The specials (stars, the dream number,
                  the viking, lotto's bonus) stay as decoded. The positional games (pick3, Joker+, the markets)
                  keep the argmax as is: a repeated digit is a valid ticket there.

  keno subsets    keno_subsets(): the 5-10 number sub-selections are the global top-k by inclusion probability
                  (the EV-optimal k-subset), taken over the whole label range. Until 21 Dec 2026 they were the
                  top-k within the argmax ticket, so a number with a high inclusion that is no position's argmax
                  could never be played.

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
    """The per-position argmax, decoded through labels (the decode before 21 Dec 2026, and the positional one)."""
    return [int(labels[i]) for i in np.argmax(np.asarray(raw, dtype=float), axis=-1)]


def main_rows(raw, game):
    """
    The positions that hold the main numbers: the first MultiPick.PROBABILITY_ORDER count of an ordered game (the
    same block Predictor's probability order scores), the whole prediction for keno and for any game without a count.
    """
    raw = np.asarray(raw, dtype=float)
    mains = order_for(game)[1]
    return raw[:mains] if mains and len(raw) > mains else raw


def inclusion_scores(raw, labels, game):
    """{number: probability summed over the main positions} - the row's own inclusion probability."""
    return _helpers.score_numbers_from_prediction(main_rows(raw, game), labels)


def ranked_numbers(scores):
    """The numbers of a {number: score} dict, highest score first; equal scores keep the dict's (label) order."""
    return [int(n) for n in sorted(scores, key=lambda n: scores[n], reverse=True)]


def decode_ticket(raw, labels, game):
    """
    The row's ticket (see the module docstring): the argmax, with the main block of a set game made distinct and
    refilled from the row's inclusion ranking. Distinct argmax numbers keep their position order, the refills follow
    them; the specials keep their places. A ticket without a repeated main number is the argmax unchanged.
    """
    picks = argmax_ticket(raw, labels)
    if is_positional_game(game):
        return picks
    mains = len(main_rows(raw, game))
    head, rest = picks[:mains], picks[mains:]
    ticket = list(dict.fromkeys(head))
    if len(ticket) < len(head):
        for number in ranked_numbers(inclusion_scores(raw, labels, game)):
            if len(ticket) >= len(head):
                break
            if number not in ticket:
                ticket.append(number)
    return ticket + rest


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


def _self_check():
    generate = _helpers.generate_subset_from_scores

    # lotto: 6 mains + the bonus slot, labels 1..45. Positions 0 and 1 both peak at 23, the bonus at 12 (a main).
    labels = list(range(1, 46))
    peaks = [22, 22, 11, 9, 37, 6, 11]          # numbers 23, 23, 12, 10, 38, 7 | bonus 12
    raw = _peaked(7, 45, peaks, extra={40: 0.2})  # 41: 0.2 on every slot, no slot's argmax
    old = argmax_ticket(raw, labels)
    assert old[:6] == [23, 23, 12, 10, 38, 7], old
    ticket = decode_ticket(raw, labels, "lotto")
    assert len(set(ticket[:6])) == 6, ticket
    assert ticket[:5] == [23, 12, 10, 38, 7], ticket
    assert ticket[5] == 41, ticket              # the best unused number by inclusion over the six main slots
    assert ticket[6] == 12, ticket              # the bonus stays as decoded, even where it repeats a main
    assert len(ticket) == len(old)

    # no repeated main: the argmax unchanged, order included
    raw = _peaked(7, 45, [4, 0, 30, 9, 37, 6, 2])
    assert decode_ticket(raw, labels, "lotto") == argmax_ticket(raw, labels)

    # EuroMillions, dual head (Helpers.combine_special_prediction): 5 mains over 1..50, 2 stars over 1..12 on a
    # combined label axis. Mains 7 and 7 collide, the stars 3 and 3 too: the stars are left alone.
    main = _peaked(5, 50, [6, 6, 20, 33, 44])
    stars = _peaked(2, 12, [2, 2])
    combined, comb_labels = _helpers.combine_special_prediction(main, stars, range(1, 51), range(1, 13))
    ticket = decode_ticket(combined, comb_labels, "euromillions")
    assert len(set(ticket[:5])) == 5 and ticket[:4] == [7, 21, 34, 45], ticket
    assert all(1 <= n <= 50 for n in ticket[:5]), ticket
    assert ticket[5:] == [3, 3], ticket

    # keno: the whole 20-number ticket is the main block
    klabels = list(range(1, 71))
    kpeaks = [0, 0] + [3 * i for i in range(1, 19)]       # 1 twice
    kraw = _peaked(20, 70, kpeaks, peak=0.30, extra={69: 0.25})
    kticket = decode_ticket(kraw, klabels, "keno")
    assert len(kticket) == 20 and len(set(kticket)) == 20, kticket
    assert 70 in kticket                                   # inclusion 20 x 0.25: the refill
    assert len(set(argmax_ticket(kraw, klabels))) == 19

    # positional: pick3's repeated digit is a valid ticket and stays
    praw = _peaked(3, 10, [5, 5, 5])
    assert decode_ticket(praw, list(range(10)), "pick3") == [5, 5, 5]

    # keno subsets: the global top-k by inclusion for k = 5..10, nested, never the top-k within the argmax ticket
    scores = inclusion_scores(kraw, klabels, "keno")
    globalTop = ranked_numbers(scores)
    subsets = keno_subsets(scores, range(5, 11), generate)
    differs = False
    for k, subset in zip(range(5, 11), subsets):
        assert sorted(subset) == sorted(globalTop[:k]), (k, subset, globalTop[:k])
        assert len(set(subset)) == k
        oldSubset = generate(scores, argmax_ticket(kraw, klabels), k, mode="top")   # before 21 Dec 2026
        differs |= sorted(oldSubset) != sorted(subset)
    assert differs and 70 in subsets[0]
    for small, large in zip(subsets, subsets[1:]):
        assert set(small) <= set(large)

    print("DeepLearningDecode self-check passed")


if __name__ == "__main__":
    _self_check()
