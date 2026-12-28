import os, sys, json, itertools, zlib
import numpy as np
import scipy.special
from collections import defaultdict
from collections import Counter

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

# The within-draw chain's start state (13 Oct 2026): every sorted draw is read as
# START -> its smallest number -> the next -> ... so the smallest number of a
# draw is a successor too. Without it no number could ever follow into the
# lowest value of the range - 1 is the smallest number of every draw it is in
# - so a within-mode row never played number 1 (lotto and euromillions, served
# in this mode since 10 Oct 2026), its vote scores (score_numbers) never held
# it, and number_scores_from_chain scored it only through the frequency fill
# (about a tenth of its share under the served 'log' blend). Negative, so it
# can never collide with a drawn number (the positional games draw 0).
WITHIN_START = -1
# The mirror of the start state (2026-12-22): every sorted draw is also read
# downward, END -> its largest number -> the one below -> ..., into
# within_back_matrix. See Markov.number_scores_from_chain for why the
# within-draw mode reads both directions.
WITHIN_END = -2


class Markov():
    def __init__(self):
        self.dataPath = ""
        self.softMaxTemperature = 0.5
        self.alpha = 0.7
        self.min_occurrences = 5
        self.min_number = 1
        self.max_number = 80
        # Nothing in the pipeline ever calls setGameRange, so these defaults
        # used to drive every random-fallback digit (e.g. an unseen Markov
        # context) for EVERY game - a lotto or pick3 fallback could emit 57.
        # build_markov_chain now derives the range from the data it is built
        # on unless a caller set it explicitly.
        self._game_range_explicit = False
        self.draw_size = None
        self.random_seed = None
        # --- CONFIGURATION FLAGS ---
        self.markov_order = 1
        self.use_pair_scoring = False
        self.pair_scoring_weight = 1.0
        self.sorted_prediction = False   # a set game: the ticket is the n best-scored numbers (2026-12-22, _set_game_path)
        # Which transition the chain learns (markovTransitionMode, 5 Oct 2026):
        #   "column": per column, the number in that column in the previous
        #             draw(s) -> the number in the same column in the next
        #             draw (the definition since 3 Feb 2026);
        #   "within": from each number to the next number inside the same
        #             sorted draw, one table for the whole game (the original
        #             Markov row of 13 Feb 2025 - the gap structure of a
        #             ticket, not time).
        # Both tables are always built; the mode picks the prediction path.
        # Set games only: a positional game (pair scoring on) always takes
        # the column path and says so once.
        self.transition_mode = "column"
        self.within_matrix = {}
        self.within_back_matrix = {}      # number -> the number below it in the same draw (2026-12-22)
        self._within_note_printed = False
        # {number: mass} of the last run() - the ranking its keno subsets are cut by
        self._last_number_scores = None
        # The set games' ranking state (2026-12-22): the chain's own scores of
        # the last fit (second key of a vote ranking), the random order that
        # breaks equal scores (drawn once per fit, on first use) and the fit's
        # fingerprint (history + settings; MarkovMonteCarlo keys its votes on it).
        self._last_chain_scores = None
        self._tie_rank = {}
        self._fit_key = None
        
        # Data Structures
        self.transition_matrices = []
        # Smoothed column tables (21 Dec 2026): transition_matrices[col][ctx]
        # holds count / denominator of every successor seen after ctx, and
        # transition_floors[col][ctx] the weight of the prior, the column's
        # frequency share (column_bases[col], over the values ever drawn in
        # that column) - see _column_rows. _transition_row adds the two into
        # one distribution on demand.
        self.transition_floors = []
        self.column_bases = []
        self._row_cache = {}
        # {"states", "withContext", "fallbackShare"} of the last run(): how many
        # of the next draw's columns (within mode: states) had a kept table.
        self.last_context_coverage = None
        self.pair_counts = defaultdict(lambda: defaultdict(int))
        self._pair_total = 0.0
        self._pair_cells = 1
        
        # NEW: Column-Specific Frequencies (Critical for Keno Ranges)
        # col_frequencies[0] stores freq for Col 1 (1-5 range)
        # col_frequencies[19] stores freq for Col 20 (60-70 range)
        self.col_frequencies = []
        
        # Global frequencies for Subset Generation
        self.global_frequencies = defaultdict(int)
        
        self.normalized_pairs = defaultdict(lambda: defaultdict(float))

        self.recency_weight = 1.0
        self.recency_mode = "linear"
        self.pair_decay_factor = 0.9
        self.smoothing_factor = 0.01
        self.subset_selection_mode = "softmax"
        self.blend_mode = "linear"
    
    def clear(self):
        self.transition_matrices = []
        self.transition_floors = []
        self.column_bases = []
        self._row_cache = {}
        self._pair_total = 0.0
        self._pair_cells = 1
        self.within_matrix = {}
        self.within_back_matrix = {}
        self._last_number_scores = None
        self._last_chain_scores = None
        self._tie_rank = {}
        self._fit_key = None
        self.col_frequencies = []
        self.global_frequencies = defaultdict(int)
        self.pair_counts = defaultdict(lambda: defaultdict(int))
        self.normalized_pairs = defaultdict(lambda: defaultdict(float))

    # --- SETTERS ---
    def setDataPath(self, dataPath): self.dataPath = dataPath
    def setSoftMAxTemperature(self, t): self.softMaxTemperature = t
    def setAlpha(self, a): self.alpha = a
    def setMinOccurrences(self, n): self.min_occurrences = n
    def setRecencyWeight(self, w): self.recency_weight = w
    def setRecencyMode(self, m): self.recency_mode = m
    def setPairDecayFactor(self, d): self.pair_decay_factor = d
    def setSmoothingFactor(self, s): self.smoothing_factor = s
    def setSubsetSelectionMode(self, m): self.subset_selection_mode = m   # accepted, not read since 7 Oct 2026 (see generate_best_subset)
    def setBlendMode(self, m): self.blend_mode = m
    def setMarkovOrder(self, order): self.markov_order = max(1, int(order))
    def setTransitionMode(self, mode):
        mode = str(mode)
        if mode not in ("column", "within"):
            raise ValueError(f"markovTransitionMode must be 'column' or 'within', not {mode!r}")
        self.transition_mode = mode
    def setUsePairScoring(self, use): self.use_pair_scoring = bool(use)
    def setPairScoringWeight(self, w): self.pair_scoring_weight = float(w)
    def setGameRange(self, min_number, max_number):
        self.min_number = int(min_number)
        self.max_number = int(max_number)
        self._game_range_explicit = True

    def setDrawSize(self, draw_size):
        self.draw_size = int(draw_size)

    def setRandomSeed(self, seed):
        self.random_seed = seed
        np.random.seed(seed)
    
    def setSortedPrediction(self, use):
        """
        Enable for the set games (Keno, Lotto, EuroMillions, EuroDreams,
        Vikinglotto): the ticket is a set of distinct numbers, served
        most-probable-first by the chain's per-number score (2026-12-22, see
        number_scores_from_chain). Until then the ticket was sampled column
        by column, each pick above the previous one.
        """
        self.sorted_prediction = bool(use)

    def _set_game_path(self):
        """
        True when the ticket is a set of distinct numbers ranked by the
        per-number score: sorted prediction on, or the within-draw mode of a
        game without pair scoring (that mode always served a set). A
        positional game (sorted off) keeps its per-column / pair-scored
        sampling untouched.
        """
        return bool(self.sorted_prediction) or self._within_mode()

    def _within_mode(self):
        """The within-draw tables are read (set games only: pair scoring marks a positional game)."""
        return self.transition_mode == "within" and not self.use_pair_scoring

    def load_numbers(self, skipRows=0, skipLastColumns=0, years_back=None, specialColumnCount=0):
        _, _, _, _, _, numbers, num_classes, unique_labels = helpers.load_data(
            self.dataPath,
            skipRows=skipRows,
            skipLastColumns=skipLastColumns,
            years_back=years_back,
            specialColumnCount=specialColumnCount
        )
        return numbers, num_classes, unique_labels

    def softmax_with_temperature(self, probabilities, temperature=1.0):
        # FIX: Convert linear probabilities to logits before applying softmax
        probs = np.array(probabilities)
        # Add epsilon to avoid log(0)
        logits = np.log(probs + 1e-9)
        
        if temperature < 1e-5:
            idx = np.argmax(logits)
            p = np.zeros_like(probs)
            p[idx] = 1.0
            return p
            
        # Apply temperature to logits
        scaled_logits = logits / temperature
        return scipy.special.softmax(scaled_logits)

    def blended_probability(self, markov_probs, num_frequencies):
        # num_frequencies here is the COLUMN-SPECIFIC frequency
        total_freq = sum(num_frequencies.values()) or 1
        all_nums = set(map(int, markov_probs)) | set(map(int, num_frequencies))
        blended = {}

        for num in all_nums:
            mp = markov_probs.get(num, 0)
            freq = num_frequencies.get(num, 0) / total_freq

            if self.blend_mode == "log":
                blended[num] = np.log1p(mp) + np.log1p(freq)
            elif self.blend_mode == "harmonic":
                blended[num] = 2 * mp * freq / (mp + freq + 1e-8)
            else:  # linear
                blended[num] = self.alpha * mp + (1 - self.alpha) * freq
        return blended

    def _as_sets(self, draws):
        """
        A set game's draws with every row in ascending order (2026-12-22): a
        set has no order, and the chain's columns are the sorted positions.
        The 33 oldest EuroMillions rows are stored in drawn order
        ([32, 16, 29, 41, 36], ...); read as they were, they put a draw's
        numbers in the wrong columns and gave the within-draw tables
        successors below the number. Other games, and rows already in order,
        are returned as they are.
        """
        if not self._set_game_path() or len(draws) == 0:
            return draws
        try:
            arr = np.asarray(draws)
            if arr.ndim != 2 or arr.shape[1] < 2 or not (arr[:, 1:] < arr[:, :-1]).any():
                return draws
            return np.sort(arr, axis=1)
        except (TypeError, ValueError):
            return draws

    def build_markov_chain(self, numbers):
        self.clear()
        self._fit_key = self._fingerprint(numbers)
        numbers = self._as_sets(numbers)

        # Range of the columns actually loaded for this call: pick3 digits
        # 0-9, lotto mains 1-45, euromillions stars 1-12 on the special-only
        # call, ... - so the random fallbacks in predict_next_numbers /
        # generate_candidate_tickets stay inside the game's real range.
        if not self._game_range_explicit and len(numbers) > 0:
            arr = np.asarray(numbers)
            if arr.size > 0:
                self.min_number = int(arr.min())
                self.max_number = int(arr.max())

        if len(numbers) <= self.markov_order: 
            return

        num_columns = len(numbers[0])
        self.transition_matrices = [defaultdict(lambda: defaultdict(int)) for _ in range(num_columns)]
        self.col_frequencies = [defaultdict(int) for _ in range(num_columns)]
        
        total_draws = len(numbers)
        # The pair table is read by the pair-scored joint only (positional
        # games). On a set game its last reader was the within-draw sampler's
        # fill, gone on 2026-12-22, so it is not counted there: 190 pairs a
        # draw made up most of a Keno fit (1.3 s -> 0.5 s on 6,279 draws).
        count_pairs = not self._set_game_path()

        for t in range(self.markov_order, total_draws):
            target_draw = numbers[t]
            
            if self.recency_mode == "linear":
                weight = 1 + (self.recency_weight * t / total_draws)
            elif self.recency_mode == "log":
                weight = 1 + np.log1p(t) * self.recency_weight
            else:
                weight = 1.0

            recency_factor = self.pair_decay_factor ** (total_draws - t)

            # 1. Transitions
            for col_idx in range(num_columns):
                # Context is the tuple of previous 'order' numbers in this specific column
                context = tuple(int(numbers[i][col_idx]) for i in range(t - self.markov_order, t))
                v = int(target_draw[col_idx])
                self.transition_matrices[col_idx][context][v] += weight
                
                # Update Column-Specific Frequency
                self.col_frequencies[col_idx][v] += weight

            # 2. Pairwise Counts 
            for i in range(len(target_draw) if count_pairs else 0):
                for j in range(i + 1, len(target_draw)):
                    n1, n2 = int(target_draw[i]), int(target_draw[j])
                    k1, k2 = sorted((n1, n2))
                    self.pair_counts[k1][k2] += weight * recency_factor
            
            # 3. Global Frequencies (for Subset Generation)
            for num in target_draw:
                self.global_frequencies[int(num)] += weight

        # 4. Within-draw transitions (the 2025 definition): number -> the next
        #    number of the same draw, every draw, the same recency weight.
        #    The same pairs read downward (2026-12-22): number -> the number
        #    below it, END -> the largest - the mirror table.
        within_raw = defaultdict(lambda: defaultdict(float))
        within_back_raw = defaultdict(lambda: defaultdict(float))
        for t, draw in enumerate(numbers):
            if self.recency_mode == "linear":
                weight = 1 + (self.recency_weight * t / total_draws)
            elif self.recency_mode == "log":
                weight = 1 + np.log1p(t) * self.recency_weight
            else:
                weight = 1.0
            if len(draw):
                within_raw[WITHIN_START][int(draw[0])] += weight
                within_back_raw[WITHIN_END][int(draw[-1])] += weight
            for i in range(len(draw) - 1):
                within_raw[int(draw[i])][int(draw[i + 1])] += weight
                within_back_raw[int(draw[i + 1])][int(draw[i])] += weight
        self.within_matrix = self._normalize_table(within_raw, support_for=self._within_support)
        self.within_back_matrix = self._normalize_table(within_back_raw, support_for=self._within_back_support)

        self._normalize_matrices()

    def _within_support(self, ctx):
        """
        The successors a within-draw state can have: every number of the game's
        range above it (a sorted draw only climbs; the start state reaches the
        whole range). Observed successors outside it (an unsorted history) are
        added by _smoothed_rows.
        """
        low = self.min_number if ctx == WITHIN_START else max(self.min_number, int(ctx) + 1)
        return range(int(low), int(self.max_number) + 1)

    def _within_back_support(self, ctx):
        """The mirror of _within_support: every number of the range below the state (the end state reaches the whole range)."""
        high = self.max_number if ctx == WITHIN_END else min(self.max_number, int(ctx) - 1)
        return range(int(self.min_number), int(high) + 1)

    def _fingerprint(self, numbers):
        """
        The fit's identity: the history's bytes and every setting the tables
        or the scores read (2026-12-22). Two fits with the same fingerprint
        hold the same chain, so MarkovMonteCarlo draws its votes once per
        fingerprint - run() and score_numbers() then read the same votes.
        None when the history cannot be read as one array (no reuse then).
        """
        try:
            arr = np.ascontiguousarray(np.asarray(numbers), dtype=np.int64)
        except (TypeError, ValueError):
            return None
        return (zlib.crc32(arr.tobytes()), arr.shape, self.markov_order, self.min_occurrences, self.alpha,
                self.recency_weight, self.recency_mode, self.pair_decay_factor, self.smoothing_factor, self.blend_mode,
                self.transition_mode, bool(self.sorted_prediction), bool(self.use_pair_scoring),
                self.pair_scoring_weight, self._game_range_explicit and (self.min_number, self.max_number))

    def _smoothed_rows(self, raw, support_for):
        """
        The within-draw table's kept contexts and their smoothing floor (21 Dec
        2026; the column tables use _column_rows, the same rule with the
        column frequency as the prior).

        Until 21 Dec 2026 every (context, successor) cell seen fewer than
        min_occurrences times was dropped, and a context left without cells
        with it. With the tuned settings that emptied most tables (pick3,
        order 2, min 15: 23-34 of 100 contexts kept per column, the next
        draw's context absent in every column), and where a context survived
        it kept about one successor - a digit that crossed the threshold by
        chance. Now min_occurrences applies to the context's total (weighted)
        count: a context seen fewer times is not kept, and the caller falls
        back to the column frequencies. Inside a kept context nothing is
        dropped: the successor distribution is additively (Dirichlet)
        smoothed over the context's whole support,
            p(k | ctx) = (count(ctx, k) + a) / (count(ctx) + a * |support|),
        a = smoothing_factor. Returns ({ctx: {seen successor: p}}, {ctx: the
        p of an unseen successor}). With a = 0 only the seen successors carry
        mass - the memorise variant (min 1, no smoothing) keeps its exact
        old table.
        """
        a = max(0.0, float(self.smoothing_factor or 0.0))
        rows, floors = {}, {}
        for ctx, transitions in raw.items():
            seen = float(sum(transitions.values()))
            if seen <= 0 or seen < self.min_occurrences:
                continue
            support = set(int(v) for v in support_for(ctx)) | {int(k) for k in transitions}
            denominator = seen + a * len(support)
            rows[ctx] = {int(k): (v + a) / denominator for k, v in transitions.items()}
            floors[ctx] = a / denominator
        return rows, floors

    def _normalize_table(self, raw, support_for=None):
        """
        One dense table (the within-draw chain): _smoothed_rows, with every
        unseen successor of a kept context's support written out at its floor
        so each row sums to 1. support_for(ctx) -> the context's possible
        successors; None = the seen successors only.
        """
        rows, floors = self._smoothed_rows(raw, support_for or (lambda ctx: ()))
        if support_for is not None:
            for ctx, row in rows.items():
                if floors[ctx] > 0:
                    for value in support_for(ctx):
                        row.setdefault(int(value), floors[ctx])
        return rows

    def _column_rows(self, raw, base):
        """
        One column's kept contexts (21 Dec 2026): min_occurrences on the
        context's total (weighted) count, as _smoothed_rows, and inside a kept
        context a Dirichlet smoothing whose prior is the column's own
        frequency share f (base), with the same total pseudo-count a * |support|:
            p(k | ctx) = (count(ctx, k) + a * |support| * f(k)) / (count(ctx) + a * |support|).
        Returns ({ctx: {seen successor: count / denominator}}, {ctx: the
        prior's weight a * |support| / denominator}); _transition_row adds
        weight * f(k) to every value of the column.
        Why the column frequency and not a flat prior (review, 21 Dec 2026): on
        a sorted set game a column's support spans far more values than it
        usually draws (keno column 1 has drawn values up to about 40, nearly
        always below 8), so a flat prior moved up to a third of each kept row's
        mass onto the column's rare tail values - every column pulled toward
        the middle of the range and the keno ticket's mean rose from 41.0 to
        44.5 on the real history (the draws' mean is 35.5). Under independent
        draws count(ctx, k) is about count(ctx) * f(k), so this prior leaves
        the expected row on the column frequencies: no tilt. On the positional
        games f is close to flat, so the two priors nearly agree. With a = 0
        only the seen successors carry mass (the memorise variant's old table).
        """
        a = max(0.0, float(self.smoothing_factor or 0.0))
        pseudo = a * len(base)
        rows, weights = {}, {}
        for ctx, transitions in raw.items():
            seen = float(sum(transitions.values()))
            if seen <= 0 or seen < self.min_occurrences:
                continue
            denominator = seen + pseudo
            rows[ctx] = {int(k): v / denominator for k, v in transitions.items()}
            weights[ctx] = pseudo / denominator
        return rows, weights

    def _normalize_matrices(self):
        # Column tables stay sparse (a keno column at order 3 can keep tens of
        # thousands of contexts): seen successors plus one prior weight per
        # context, over the values ever drawn in that column (its frequency
        # share, column_bases).
        self.column_bases = []
        for freqs in self.col_frequencies:
            total = float(sum(freqs.values()))
            self.column_bases.append({int(k): float(v) / total for k, v in freqs.items() if v > 0} if total > 0 else {})
        self.transition_floors = []
        self._row_cache = {}
        for col_idx in range(len(self.transition_matrices)):
            base = self.column_bases[col_idx] if col_idx < len(self.column_bases) else {}
            rows, weights = self._column_rows(self.transition_matrices[col_idx], base)
            self.transition_matrices[col_idx] = rows
            self.transition_floors.append(weights)

        total_pair_weight = sum(sum(d.values()) for d in self.pair_counts.values()) or 1
        for n1, d in self.pair_counts.items():
            for n2, w in d.items():
                self.normalized_pairs[n1][n2] = w / total_pair_weight
        # The pair term's smoothing (21 Dec 2026): every ordered pair of the
        # range (a digit paired with itself included - positional draws repeat
        # digits) is a cell of the pair table (ordered since 2026-12-28, see
        # pair_probability).
        span = max(1, int(self.max_number) - int(self.min_number) + 1)
        self._pair_total = float(sum(sum(d.values()) for d in self.pair_counts.values()))
        self._pair_cells = span * span

    def pair_probability(self, n1, n2):
        """
        The smoothed probability of the ORDERED digit pair (n1, n2)
        (2026-12-28), read from the pair table, which pools (x, y) and (y, x)
        in one cell: with w the cell's recency-decayed weight, W the table's
        total, a = smoothing_factor and m the ordered pairs of the cell (1
        for a digit with itself, 2 otherwise),
            (w + m * a) / (W + a * span^2) / m,
        a Dirichlet prior of a per ordered pair. It sums to 1 over the
        span^2 ordered pairs; with a = 0 it is w / W / m. The ticket the pair
        term scores is an ordered one, and a digit pair fills its cell from
        two slot orders where an equal pair has one: until 2026-12-28 the
        cell itself was read, (w + a) / (W + a * pairs), so on fair draws an
        equal pair scored half of an unequal one and every pair of equal
        digits (or market bins) in a ticket was charged pair weight x log 2.
        Fair week-game histories gave 0.75 equal pairs a ticket for the 1.00
        of a fair draw, and a shared move came out as fewer equal bins than
        the history holds.
        The smoothing itself is of 21 Dec 2026: until then the pair term read
        w / W + 1e-9, so a pair absent from the decayed table (in effect: not
        in the last two or three draws) cost log(1e-9) = -20.7 per pair and
        pushed the tickets onto the digit pairs of the last few draws.
        """
        k1, k2 = sorted((int(n1), int(n2)))
        partners = self.pair_counts.get(k1)
        w = float(partners.get(k2, 0.0)) if partners else 0.0
        a = max(0.0, float(self.smoothing_factor or 0.0))
        orders = 1 if k1 == k2 else 2
        denominator = self._pair_total + a * self._pair_cells
        if denominator <= 0:
            return 0.0
        return (w + orders * a) / denominator / orders

    def _transition_row(self, col_idx, context):
        """
        Column col_idx's smoothed successor distribution after context, over
        the column's support, or None when the context was not kept (seen
        fewer than min_occurrences times) - the caller then uses the column
        frequencies.
        """
        if col_idx >= len(self.transition_matrices):
            return None
        row = self.transition_matrices[col_idx].get(context)
        if row is None:
            return None
        key = (col_idx, context)
        cached = self._row_cache.get(key)
        if cached is not None:
            return cached
        weights = self.transition_floors[col_idx] if col_idx < len(self.transition_floors) else {}
        weight = weights.get(context, 0.0)
        if weight > 0:
            base = self.column_bases[col_idx] if col_idx < len(self.column_bases) else {}
            dense = {k: row.get(k, 0.0) + weight * f for k, f in base.items()}
            for k, p in row.items():
                dense.setdefault(int(k), p)
        else:
            dense = dict(row)
        self._row_cache[key] = dense
        return dense

    def _within_states(self, last_draw):
        """
        The states the within-draw mode reads for the next draw (2026-12-22):
        upward, the start state and every number of the last draw but its
        largest; downward, the end state and every number but its smallest.
        A draw's largest number has no successor in its own draw (and its
        smallest no predecessor), so each direction reads as many rows as the
        draw has numbers. Returns (upward states, downward states).
        """
        ordered = sorted(int(v) for v in last_draw)
        return [WITHIN_START] + ordered[:-1], [WITHIN_END] + ordered[1:]

    def context_coverage(self, history_draws):
        """
        How many of the next draw's lookups find a kept table (21 Dec 2026):
        column mode - one per column, its context in the last markov_order
        draws; within mode - the states of both directions (_within_states,
        2026-12-22: twice the draw's size). Returns {"states", "withContext",
        "fallbackShare"}; a state without a table is served from the
        frequencies.
        """
        if history_draws is None or len(history_draws) == 0 or len(history_draws[0]) == 0:
            return {"states": 0, "withContext": 0, "fallbackShare": None}
        history_draws = self._as_sets(history_draws)
        if self._within_mode():
            up, down = self._within_states(history_draws[-1])
            states = up + down
            found = (sum(1 for s in up if self.within_matrix.get(s))
                     + sum(1 for s in down if self.within_back_matrix.get(s)))
        else:
            relevant = history_draws[-self.markov_order:]
            states = list(range(len(relevant[0])))
            found = 0
            if len(relevant) >= self.markov_order:
                for col in states:
                    context = tuple(int(draw[col]) for draw in relevant)
                    if self._transition_row(col, context) is not None:
                        found += 1
        total = len(states)
        return {"states": total, "withContext": found,
                "fallbackShare": (total - found) / total if total else None}

    def _column_distribution(self, relevant_history, col_idx, temperature):
        """
        One column's next-value distribution: the Markov transition row for
        this column's context blended with the column's own frequencies (the
        frequencies alone when the context was never seen), then
        softmax-tempered. Returns (candidates, probabilities), or ([], [])
        when nothing is left to choose from so the caller can apply its own
        fallback. One implementation shared by predict_next_numbers (a
        positional game samples from it), the pair-scored joint (takes its top
        candidates) and score_positions (reads it out whole), so all see the
        exact same distribution. The positional games' path: a set game reads
        the transition rows per number (_set_column_scores, 2026-12-22).
        Until 2026-12-22 a set game passed the previous slot's pick and the
        distribution was cut to the values above it - see
        number_scores_from_chain for what that did to the tickets.
        """
        context = tuple(int(draw[col_idx]) for draw in relevant_history)
        markov_dist = self._transition_row(col_idx, context)

        # Use Column-Specific Frequencies for blending
        col_freqs = self.col_frequencies[col_idx] if col_idx < len(self.col_frequencies) else defaultdict(int)

        if markov_dist is not None:
            blended = self.blended_probability(markov_dist, col_freqs)
        else:
            # Fallback to column frequencies
            total = sum(col_freqs.values()) or 1
            blended = {k: v/total for k, v in col_freqs.items()}

        candidates = list(blended.keys())
        probs = list(blended.values())

        if not candidates:
             return [], []

        adj_probs = self.softmax_with_temperature(probs, temperature)
        return candidates, adj_probs

    def _pair_scored_joint(self, relevant_history, temperature, top_k=4):
        """
        The pair-scored joint distribution over whole tickets (the Pick3
        path): each column's top_k candidates from _column_distribution,
        every cross-column combination scored by its summed log column
        probability plus pair_scoring_weight times the summed log pair
        affinity of its digits, softmaxed into probabilities. Returns
        (combinations, probabilities) in matching order. predict_next_numbers
        samples one ticket from it and score_positions marginalises it per
        slot - a single implementation so the distribution being scored is
        exactly the one the ticket is drawn from.
        """
        num_columns = len(relevant_history[0])

        col_candidates = []
        for col in range(num_columns):
            cands, p = self._column_distribution(relevant_history, col, temperature) # No constraint here, we score later?
            # Actually for Pick3 we don't constrain.
            zipped = sorted(zip(cands, p), key=lambda x: x[1], reverse=True)
            col_candidates.append(zipped[:top_k])

        candidate_nums = [[num for num, prob in col] for col in col_candidates]
        candidate_probs = [[prob for num, prob in col] for col in col_candidates]

        all_combinations = list(itertools.product(*candidate_nums))
        all_probs = list(itertools.product(*candidate_probs))

        final_scores = []

        for i, combo in enumerate(all_combinations):
            base_prob_score = np.sum(np.log(np.array(all_probs[i]) + 1e-9))
            pair_score = 0
            sorted_combo = sorted(combo)
            pairs = itertools.combinations(sorted_combo, 2)
            for p1, p2 in pairs:
                # smoothed pair probability (21 Dec 2026, see pair_probability);
                # the 1e-9 only guards log(0) when smoothing is off
                pair_score += np.log(self.pair_probability(p1, p2) + 1e-9)

            total = base_prob_score + (self.pair_scoring_weight * pair_score)
            final_scores.append(total)

        final_scores = np.array(final_scores)
        final_scores = final_scores - final_scores.max()
        final_probs = np.exp(final_scores)
        final_probs = final_probs / final_probs.sum()

        return all_combinations, final_probs

    def predict_next_numbers(self, history_draws, temperature=0.7):
        if self._set_game_path():
            # A set game (2026-12-22): the n best-scored numbers, most-probable-first.
            # Nothing is sampled, so the temperature plays no part here.
            width = len(history_draws[0]) if len(history_draws) > 0 else int(self.draw_size or 0)
            scores = self.number_scores_from_chain(history_draws[-self.markov_order:], temperature)
            self._last_chain_scores = scores
            return self.top_ticket(scores, width)

        if len(history_draws) < self.markov_order:
            # Fallback
            width = len(history_draws[0]) if history_draws and len(history_draws[0]) > 0 else 3
            return [np.random.randint(1, 10) for _ in range(width)]

        relevant_history = history_draws[-self.markov_order:]
        num_columns = len(relevant_history[0])

        if self.transition_mode == "within" and not self._within_note_printed:
            print("Markov: transition mode 'within' is for the sorted set games - a positional game takes the column path")
            self._within_note_printed = True

        # --- SAFETY SWITCH FOR PAIR SCORING ---
        local_use_pair_scoring = self.use_pair_scoring
        if local_use_pair_scoring and num_columns > 6:
            print(f"Warning: Disabling Pair Scoring. Too many columns ({num_columns}).")
            local_use_pair_scoring = False

        prediction = []

        if not local_use_pair_scoring:
            # Independent Column Prediction (positional games: one digit per slot, repeats allowed)
            for col in range(num_columns):
                cands, p = self._column_distribution(relevant_history, col, temperature)

                if not cands:
                    pred = int(np.random.randint(self.min_number, self.max_number + 1))
                else:
                    # Ensure sum 1.0
                    p = p / p.sum()
                    pred = int(np.random.choice(cands, p=p))

                prediction.append(pred)
        else:
            # Pair Scoring (Pick3 only)
            all_combinations, final_probs = self._pair_scored_joint(relevant_history, temperature)

            idx = np.random.choice(len(all_combinations), p=final_probs)
            prediction = list(all_combinations[idx])

        return prediction

    def number_scores_from_chain(self, history_draws, temperature=None):
        """
        {number: mass} the chain puts on every number for the next draw, in
        the mode in use. On a set game it is the row's score: the ticket is
        its n best numbers (top_ticket), score_numbers returns it, the keno
        subsets are cut by it and MarkovMonteCarlo samples its tickets from
        it. The masses sum to the draw's size.

        Column mode, set games (_set_column_scores): a number is drawn in
        exactly one sorted position, so the sum of the positions' transition
        rows is the chain's probability that the number is drawn at all,
        whatever the dependence between the columns; that sum is blended per
        number with the number's frequency. Untempered on purpose: a
        sharpened first column would put its mass on 1 and a sharpened last
        column on the top of the range; `temperature` is accepted for the
        call sites and ignored. A positional game keeps the sum of its
        columns' blended distributions (_column_distribution), which only its
        fallback subset ranking reads.

        Within mode (set games) reads the within-draw tables in both
        directions (2026-12-22) and takes the mean: upward, the successor row
        of the start state and of every number of the last draw but its
        largest; downward, the predecessor row of the end state and of every
        number but its smallest (_within_states). A state without a kept
        table adds the game's frequency share instead. markovAlpha and
        markovBlendMode are not read in this mode.

        Why (2026-12-22). Until then a set game's ticket was sampled: column
        mode drew column after column, each from its distribution cut to the
        values above the previous pick and then sharpened. A pick that landed
        high forced every later column higher and a pick that landed low
        pulled nothing down, so tickets leaned high: on uniform 6-of-45
        histories the ticket mean was 24.6 against 23.0 (400 histories, the
        Lotto settings) and on 20-of-70 histories 41.4 against 35.5.
        MarkovMonteCarlo voted over those tickets and the votes piled up on
        the few numbers the forced last columns could still take: its Lotto
        ticket averaged 38.1 and held 45 on 88% of the histories. Within mode
        sampled one successor per number of the last draw - always a larger
        number - and the sharpening pulled each successor down to the next
        number up: 21.7 against 23.0, and upward-only scores without the
        sampling read 25.5. The scores here have no direction: mirroring a
        history (n -> max + min - n) mirrors every score exactly, in both
        modes, so the ticket of the mirrored history is the mirrored ticket.
        """
        if history_draws is None or len(history_draws) == 0 or len(history_draws[0]) == 0:   # a numpy slice, not a list
            return {}
        history_draws = self._as_sets(history_draws)
        scores = defaultdict(float)
        if self._within_mode():
            freq_total = float(sum(self.global_frequencies.values()))
            fallback = ({int(k): float(v) / freq_total for k, v in self.global_frequencies.items()} if freq_total > 0 else {})
            up, down = self._within_states(history_draws[-1])
            for table, states in ((self.within_matrix, up), (self.within_back_matrix, down)):
                for state in states:
                    row = table.get(state) or fallback
                    for cand, p in row.items():
                        scores[int(cand)] += 0.5 * float(p)
        elif self._set_game_path():
            scores.update(self._set_column_scores(history_draws[-self.markov_order:]))
        else:
            relevant = history_draws[-self.markov_order:]
            for col in range(len(relevant[0])):
                cands, probs = self._column_distribution(relevant, col, 1.0)
                for cand, p in zip(cands, probs):
                    scores[int(cand)] += float(p)
        if self._set_game_path():
            for num in range(int(self.min_number), int(self.max_number) + 1):
                scores.setdefault(num, 0.0)       # the whole range is ranked; a number never drawn scores nothing
        return dict(scores)

    def _set_column_scores(self, relevant):
        """
        A set game's column-mode scores (review, 2026-12-22): per number, the
        chain's inclusion probability M - the sum over the sorted positions of
        the position's transition row, its frequency share where the context
        was not kept - blended with the number's frequency F, the same sum
        over the positions' frequency shares (the draw's size times the
        number's share of the history):
            linear    alpha * M + (1 - alpha) * F
            log       log1p(M) + log1p(F)
            harmonic  2 * M * F / (M + F)
        scaled to sum to the draw's size. The blend is taken per number, after
        the sum over the positions, and not per position before it (the first
        build of this day; the linear blend reads the same either way).
        Why: a per-position log or harmonic blend treats a position that
        concentrates on few values (the first and the last: keno's first
        position holds 1 in 29% of the draws) differently from the middle
        positions, whose mass is spread thin, so the score depended on where
        in the range a number lies even when the chain said nothing. With
        every transition row equal to its position's frequencies - a chain
        without information - the per-position log blend scored keno's 1 and
        70 at 0.271 against 0.286 for the middle numbers, a gap of more than
        two standard errors of a score on 6,279 draws that widens with every
        draw added: on uniform 20-of-70 histories of that length the served
        ticket held 1 on 9% and 70 on 4% of them (chance 29%; Lotto's 1-3 and
        43-45 on 8% against 13%), and the harmonic blend leaned the other way
        (Vikinglotto's 1 and 48 on 18-20% against 12.5%). Per number, M and F
        are both near size / range for every number of the range, so each
        blend treats all of them alike: the same chain scores every number
        size / range exactly, and the same histories give 16-38% per number on
        keno (sampling error 3%).
        What remains (not removed here): a number's M is noisier where its
        positions' contexts are rarer - the middle of the range - and a top-n
        of noisier scores holds those numbers a little more often (Lotto's
        three lowest and three highest numbers on 10% against 13.3%).
        """
        chain, freq = defaultdict(float), defaultdict(float)
        width = len(relevant[0])
        for col in range(width):
            base = self.column_bases[col] if col < len(self.column_bases) else {}
            context = tuple(int(draw[col]) for draw in relevant)
            row = self._transition_row(col, context)
            if row is None:
                row = base
            for cand, p in row.items():
                chain[int(cand)] += float(p)
            for cand, p in base.items():
                freq[int(cand)] += float(p)
        blended = {}
        for num in set(chain) | set(freq):
            mp, f = chain.get(num, 0.0), freq.get(num, 0.0)
            if self.blend_mode == "log":
                blended[num] = float(np.log1p(mp) + np.log1p(f))
            elif self.blend_mode == "harmonic":
                blended[num] = 2 * mp * f / (mp + f + 1e-8)
            else:  # linear
                blended[num] = self.alpha * mp + (1 - self.alpha) * f
        total = float(sum(blended.values()))
        if total <= 0:
            return {}
        return {int(num): width * value / total for num, value in blended.items()}

    def tie_key(self, num):
        """
        The tie-break part of a ranking key (2026-12-22, as MarkovBayesian's):
        a random order of the game's range drawn once per fit (from np.random,
        on first use, so a positional game's random stream is untouched), then
        the number for a value outside the range. Equal scores to the smaller
        number would lean a ticket low: with constant recency weights the
        frequency fallback holds whole counts and ties at the cut.
        """
        if not self._tie_rank:
            order = np.random.permutation(np.arange(int(self.min_number), int(self.max_number) + 1))
            self._tie_rank = {int(n): rank for rank, n in enumerate(order)}
        num = int(num)
        return (self._tie_rank.get(num, len(self._tie_rank)), num)

    def top_ticket(self, scores, n):
        """
        The n best-scored numbers of the game's range, most-probable-first,
        equal scores by the fit's random tie order - a set game's ticket
        (2026-12-22). Numbers the scores lack count as 0.
        """
        pool = set(int(k) for k in scores) | set(range(int(self.min_number), int(self.max_number) + 1))
        ranked = sorted(pool, key=lambda v: (-float(scores.get(v, 0.0)),) + self.tie_key(v))
        return [int(v) for v in ranked[:max(0, int(n))]]

    def sample_set_tickets(self, scores, n_tickets, size, temperature):
        """
        n_tickets sets of `size` distinct numbers drawn from the per-number
        scores (2026-12-22, MarkovMonteCarlo's simulated tickets): number
        after number without repeats, each with probability proportional to
        its score share raised to 1 / temperature (1 = the shares, below 1
        sharper). Drawn in one pass (Gumbel keys: the top `size` of
        log-weight + Gumbel noise is exactly that draw). Every number is
        treated alike, so the tickets have no lean of their own: on flat
        scores each is a uniform random set. Returns sorted tuples.
        """
        picked = self._sample_set_numbers(scores, n_tickets, size, temperature)
        return [tuple(row) for row in np.sort(picked, axis=1).tolist()]

    def _sample_set_numbers(self, scores, n_tickets, size, temperature):
        """The tickets of sample_set_tickets as one array, a row per ticket (2026-12-28: a vote over many tickets counts it as it is)."""
        labels = sorted(set(int(k) for k in scores) | set(range(int(self.min_number), int(self.max_number) + 1)))
        size = max(0, min(int(size), len(labels)))
        if n_tickets <= 0 or size == 0:
            return np.zeros((max(0, int(n_tickets)), 0), dtype=int)
        s = np.array([max(0.0, float(scores.get(v, 0.0))) for v in labels])
        t = max(float(temperature if temperature is not None else 1.0), 1e-3)
        log_w = np.full(len(labels), -1e6)               # a number without mass comes after every number with some
        positive = s > 0
        if positive.any():
            scaled = np.log(s[positive] / s[positive].sum()) / t
            log_w[positive] = np.maximum(scaled - scaled.max(), -1e5)
        keys = log_w[None, :] + np.random.gumbel(size=(int(n_tickets), len(labels)))
        picked = np.argpartition(-keys, size - 1, axis=1)[:, :size]
        return np.asarray(labels, dtype=int)[picked]

    def generate_best_subset(self, predicted_numbers, nSubset):
        """
        The keno subset: the ticket's numbers ranked by the row's own mass on
        them (_last_number_scores, set by run(); MarkovMonteCarlo puts its
        votes there), the top nSubset, most-probable-first (2026-12-22: it was
        returned sorted by value). Equal masses go by the chain's score, then
        the fit's tie order.
        Until 7 Oct 2026 the ranking was the global frequency; the frequency
        stays as the fallback when no masses exist (a caller that built the
        chain without run()). The markovSubsetSelectionMode knob was tuned
        for a year and a half without ever being read; honouring its stored
        "softmax" would have made the served keno subset a near-uniform
        sample of the ticket (the chain's masses span 0.27-0.30 on the real
        history), so the subset is the top k and the tuner no longer searches
        the knob - the setter stays for the files that carry the key.
        """
        unique_numbers = list(dict.fromkeys(map(int, predicted_numbers)))
        scores = self._last_number_scores or {}
        if scores:
            chain = self._last_chain_scores or {}
            ranked_prediction = sorted(unique_numbers, key=lambda n: (-scores.get(n, 0.0), -chain.get(n, 0.0)) + self.tie_key(n))
        else:
            # Rank the predicted numbers by their global historical frequency (highest first)
            ranked_prediction = sorted(unique_numbers, key=lambda x: self.global_frequencies.get(x, 0), reverse=True)

        if len(ranked_prediction) < nSubset:
            # Fallback to global frequent numbers
            sorted_freq = sorted(self.global_frequencies, key=self.global_frequencies.get, reverse=True)
            for f in sorted_freq:
                if f not in ranked_prediction:
                    ranked_prediction.append(f)
                if len(ranked_prediction) >= nSubset:
                    break

            # Random fallback if still empty
            while len(ranked_prediction) < nSubset:
                r = np.random.randint(self.min_number, self.max_number + 1)   # the game's range (a 1-80 literal until 5 Oct 2026)
                if r not in ranked_prediction:
                    ranked_prediction.append(r)

        return ranked_prediction[:nSubset]

    def generate_candidate_tickets(self, history_draws, n_tickets=1000, temperature=None):
        if temperature is None:
            temperature = self.softMaxTemperature

        if self._set_game_path():
            # A set game (2026-12-22): tickets drawn from the per-number scores,
            # not column by column above the previous pick.
            if len(history_draws) == 0:
                return []
            scores = self.number_scores_from_chain(history_draws[-self.markov_order:], temperature)
            self._last_chain_scores = scores
            return self.sample_set_tickets(scores, n_tickets, len(history_draws[0]), temperature)

        tickets = []

        for _ in range(n_tickets):
            ticket = self.predict_next_numbers(
                history_draws,
                temperature=temperature
            )
            tickets.append(tuple(map(int, ticket)))

        return tickets

    def rank_candidate_tickets(self, history_draws, n_tickets=5000, top_n=10, temperature=None):

        tickets = self.generate_candidate_tickets(
            history_draws,
            n_tickets=n_tickets,
            temperature=temperature
        )

        ranked = Counter(tickets).most_common(top_n)

        return [
            {
                "ticket": list(ticket),
                "count": count
            }
            for ticket, count in ranked
        ]
    def generate_voted_ticket(self, history_draws, n_tickets=10000, ticket_size=None, temperature=None):
        """
        Votes over n_tickets simulated tickets: ({number: tickets that hold
        it}, the ticket_size most-voted numbers). On a set game the ticket is
        returned most-voted-first (2026-12-22; it was sorted by value), equal
        votes by the chain's score and then the fit's tie order, and filled
        from the chain's ranking when fewer numbers got a vote. A positional
        caller reads only the votes.
        """
        if temperature is None:
            temperature = self.softMaxTemperature

        if ticket_size is None:
            ticket_size = self.draw_size

        votes = defaultdict(float)

        if self._set_game_path() and len(history_draws) > 0:
            # the tickets generate_candidate_tickets draws, counted as one array (2026-12-28)
            chain_scores = self.number_scores_from_chain(history_draws[-self.markov_order:], temperature)
            self._last_chain_scores = chain_scores
            picked = self._sample_set_numbers(chain_scores, n_tickets, len(history_draws[0]), temperature)
            for n, held in zip(*np.unique(picked, return_counts=True)):
                votes[int(n)] = float(held)
            tickets = []
        else:
            tickets = self.generate_candidate_tickets(
                history_draws,
                n_tickets=n_tickets,
                temperature=temperature
            )

        for ticket in tickets:
            unique_ticket = set(ticket)
            for n in unique_ticket:
                votes[int(n)] += 1

        if self._set_game_path():
            chain = self._last_chain_scores or {}
            ranked_numbers = sorted(votes, key=lambda n: (-votes[n], -chain.get(n, 0.0)) + self.tie_key(n))
            if ticket_size is not None and len(ranked_numbers) < ticket_size:
                ranked_numbers += [n for n in self.top_ticket(chain, len(chain) + len(self._tie_rank)) if n not in votes]
            return [int(n) for n in ranked_numbers[:ticket_size]], dict(votes)

        ranked_numbers = sorted(
            votes,
            key=votes.get,
            reverse=True
        )

        final_ticket = ranked_numbers[:ticket_size]

        return sorted(final_ticket), dict(votes)

    def run(self, generateSubsets=[], skipRows=0, skipLastColumns=0, specialColumnCount=0):
        numbers, _, _ = self.load_numbers(
            skipRows=skipRows,
            skipLastColumns=skipLastColumns,
            specialColumnCount=specialColumnCount
        )

        if len(numbers) == 0:
            return [], {}

        self.build_markov_chain(numbers)

        history_context = numbers[-self.markov_order:]
        # The share of the next draw's lookups served from the frequencies
        # instead of a transition table, once per run (21 Dec 2026): a day
        # where every column falls back is a frequency row under this name.
        self.last_context_coverage = self.context_coverage(history_context)
        coverage = self.last_context_coverage
        # Printed for the served day only (skipRows 0; review, 21 Dec 2026): the
        # backtests, tuner trials and history rebuilds run every past day with
        # skipRows > 0 and would print a line per day per trial; they keep the
        # numbers in last_context_coverage.
        if coverage["states"] and int(skipRows or 0) == 0:
            unit = "states" if self._within_mode() else "columns"
            print(f"Markov: transition table found for {coverage['withContext']} of {coverage['states']} {unit}, "
                  f"{coverage['fallbackShare']:.0%} fall back to the frequencies")
        self._last_number_scores = self.number_scores_from_chain(history_context, self.softMaxTemperature)
        if self._set_game_path():
            # the ticket is the top of the very scores stored above (2026-12-22)
            self._last_chain_scores = self._last_number_scores
            predicted_numbers = self.top_ticket(self._last_number_scores, len(numbers[-1]))
        else:
            predicted_numbers = self.predict_next_numbers(
                history_context,
                temperature=self.softMaxTemperature
            )

        subsets = {}
        for subset_size in generateSubsets:
            subsets[subset_size] = self.generate_best_subset(predicted_numbers, subset_size)

        return predicted_numbers, subsets

    def score_numbers(self, skipRows=0, skipLastColumns=0, specialColumnCount=0, n_tickets=2000):
        """
        Per-number score for stacking (Phase 1). On a set game it is the
        chain's per-number score itself (number_scores_from_chain), the one
        run() ranks its ticket by, over the whole range (2026-12-22): the
        ticket is exactly the top of what this returns. Until then it was the
        vote over n_tickets sampled tickets while run() served one further
        sample, so the ticket and its scores were two different draws. A
        positional caller (a single special column) still gets the votes of
        n_tickets sampled tickets.
        """
        numbers, _, _ = self.load_numbers(
            skipRows=skipRows,
            skipLastColumns=skipLastColumns,
            specialColumnCount=specialColumnCount
        )

        if len(numbers) == 0:
            return {}

        self.build_markov_chain(numbers)
        history_context = numbers[-self.markov_order:]

        if self._set_game_path():
            scores = self.number_scores_from_chain(history_context, self.softMaxTemperature)
            self._last_number_scores = scores
            self._last_chain_scores = scores
            return dict(scores)

        _, votes = self.generate_voted_ticket(
            history_context,
            n_tickets=n_tickets,
            temperature=self.softMaxTemperature
        )

        return votes

    def score_positions(self, skipRows=0, skipLastColumns=0, specialColumnCount=0):
        """
        Per-position digit scores for the positional (Pick3) meta-learner: one
        {digit: probability} dict per drawn position, in drawn order, summing
        to 1 per slot. Same load and chain build as run(), then the very
        distribution run()'s single ticket is sampled from, read out whole
        instead of collapsed to one draw:
          - pair-scoring path (how Pick3 is configured): the pair-scored joint
            over each slot's top candidates (_pair_scored_joint), marginalised
            per slot - digit d in slot p scores the summed probability of every
            combination carrying d in slot p. Digits outside a slot's top
            candidates get 0.0.
          - otherwise (pair scoring off, or too many columns for the joint -
            the same >6 cut-off predict_next_numbers applies, just without
            repeating its warning): each slot's blended, tempered distribution
            (_column_distribution) as-is. No sorted-prediction constraint:
            that chains on the previous slot's *sampled* value, which has no
            meaning when every slot is scored at once.
        Every digit of the game's label range is present so the consumer can
        build fixed-width feature vectors without guarding keys (the column
        view in either transition mode - this is the positional games' call,
        and they have only that path); a slot with
        nothing to choose from (chain too short) scores uniform rather than an
        all-zero row the consumer could not normalise - it is also what
        predict_next_numbers' own random fallback amounts to there. Empty
        history returns [] - same convention as score_numbers' {}.
        """
        numbers, _, unique_labels = self.load_numbers(
            skipRows=skipRows,
            skipLastColumns=skipLastColumns,
            specialColumnCount=specialColumnCount
        )

        if len(numbers) == 0:
            return []

        self.build_markov_chain(numbers)
        history_context = numbers[-self.markov_order:]
        temperature = self.softMaxTemperature

        digits = [int(label) for label in unique_labels]
        num_columns = len(numbers[-1])
        uniform = {digit: 1.0 / len(digits) for digit in digits}

        if len(history_context) < self.markov_order:
            return [dict(uniform) for _ in range(num_columns)]

        column_dists = [
            self._column_distribution(history_context, col, temperature)
            for col in range(num_columns)
        ]

        # The joint needs every slot to have candidates (itertools.product
        # over an empty slot is empty); a slot can come up empty when the
        # chain is too short to have been built at all.
        use_joint = (
            self.use_pair_scoring
            and num_columns <= 6
            and all(len(cands) > 0 for cands, _ in column_dists)
        )

        position_scores = [{digit: 0.0 for digit in digits} for _ in range(num_columns)]

        if use_joint:
            combinations, probabilities = self._pair_scored_joint(history_context, temperature)
            for combo, prob in zip(combinations, probabilities):
                for pos, digit in enumerate(combo):
                    digit = int(digit)
                    if digit in position_scores[pos]:
                        position_scores[pos][digit] += float(prob)
        else:
            for pos, (cands, probs) in enumerate(column_dists):
                if not cands:
                    position_scores[pos] = dict(uniform)
                    continue
                for digit, prob in zip(cands, probs):
                    digit = int(digit)
                    if digit in position_scores[pos]:
                        position_scores[pos][digit] += float(prob)

        return position_scores

if __name__ == "__main__":
    # Self-check (python3 -m src.Markov, in npm test): the two transition
    # definitions on synthetic draws, no files touched.
    rng = np.random.default_rng(3)
    # 400 sorted draws of 5 from 1-30 that all contain the pair (7, 8): the
    # within-draw chain must learn 7 -> 8, which no column chain can express.
    others = [v for v in range(1, 31) if v not in (7, 8)]
    draws = [sorted([int(v) for v in rng.choice(others, size=3, replace=False)] + [7, 8]) for _ in range(400)]

    w = Markov(); w.setGameRange(1, 30); w.setDrawSize(5); w.setSortedPrediction(True); w.setMinOccurrences(2); w.setRandomSeed(1)
    w.setTransitionMode("within"); w.build_markov_chain(draws)
    assert w.within_matrix[7] and max(w.within_matrix[7], key=w.within_matrix[7].get) == 8, w.within_matrix.get(7)
    assert abs(sum(w.within_matrix[7].values()) - 1.0) < 1e-9
    # the mirror table (2026-12-22): 8 -> 7 read downward, each row sums to 1
    assert max(w.within_back_matrix[8], key=w.within_back_matrix[8].get) == 7, w.within_back_matrix.get(8)
    assert abs(sum(w.within_back_matrix[8].values()) - 1.0) < 1e-9
    ticket = w.predict_next_numbers(draws[-1:], temperature=0.5)
    assert len(ticket) == 5 and len(set(ticket)) == 5 and all(1 <= v <= 30 for v in ticket), ticket
    # 7 and 8 are in every draw: 8 follows 7 upward and 7 follows 8 downward, so both lead the ticket
    assert set(ticket[:2]) == {7, 8}, ticket
    with_eight = sum(1 for _ in range(50) if 8 in w.predict_next_numbers(draws[-1:], temperature=0.5))
    assert with_eight == 50, with_eight          # nothing is sampled: the same ticket every time
    voted, votes = w.generate_voted_ticket(draws[-1:], n_tickets=200, ticket_size=5)
    assert len(voted) == 5 and set(voted[:2]) == {7, 8} and votes.get(8, 0) >= 120, (voted, votes.get(8))
    w._last_number_scores = w.number_scores_from_chain(draws[-1:], 0.5)
    assert w._last_number_scores.get(8, 0) > 0 and set(w.generate_best_subset(ticket, 2)) == {7, 8}, "the subset must follow the chain's masses"
    w.setSubsetSelectionMode("softmax")      # the retired knob changes nothing: the subset stays the top k, most-probable-first
    assert w.generate_best_subset(ticket, 2) == ticket[:2] and w.generate_best_subset(ticket[::-1], 3) == ticket[:3]

    # hand count on a tiny history: constant weights, no smoothing, no pruning; the start state counts the smallest numbers
    t = Markov(); t.setMinOccurrences(1); t.setSmoothingFactor(0.0); t.setRecencyMode("constant"); t.setTransitionMode("within")
    t.build_markov_chain([[1, 2, 5], [1, 3, 5], [2, 3, 5]])
    assert t.within_matrix[1] == {2: 0.5, 3: 0.5} and t.within_matrix[2] == {3: 0.5, 5: 0.5} and t.within_matrix[3] == {5: 1.0}, t.within_matrix
    assert t.within_back_matrix[5] == {2: 1 / 3, 3: 2 / 3} and t.within_back_matrix[3] == {1: 0.5, 2: 0.5} and t.within_back_matrix[2] == {1: 1.0} \
        and t.within_back_matrix[WITHIN_END] == {5: 1.0}, t.within_back_matrix
    # the scores after the draw [2, 3, 5]: upward START + 2 + 3, downward END + 3 + 5, half each; they sum to the draw's size
    hand = t.number_scores_from_chain([[2, 3, 5]])
    expect_hand = {1: 0.5 * (2 / 3 + 0.5), 2: 0.5 * (1 / 3 + 0.5 + 1 / 3), 3: 0.5 * (0.5 + 2 / 3), 5: 0.5 * (0.5 + 1.0 + 1.0)}
    assert all(abs(hand.get(k, 0.0) - v) < 1e-12 for k, v in expect_hand.items()) and abs(sum(hand.values()) - 3.0) < 1e-12, hand
    assert abs(t.within_matrix[WITHIN_START][1] - 2 / 3) < 1e-12 and abs(t.within_matrix[WITHIN_START][2] - 1 / 3) < 1e-12, t.within_matrix[WITHIN_START]

    # number 1 is reachable (13 Oct 2026): 6-of-45 draws, 1 in about one draw in seven. Before the start state the
    # within row never played 1 (0 votes) and the chain mass held it only through the frequency fill (rank 42 of 45
    # here); the start state gives it real mass, and the votes reach about its share
    lot = [sorted(int(v) for v in rng.choice(np.arange(1, 46), size=6, replace=False)) for _ in range(600)]
    lw = Markov(); lw.setGameRange(1, 45); lw.setDrawSize(6); lw.setSortedPrediction(True); lw.setMinOccurrences(1); lw.setRandomSeed(2)
    lw.setTransitionMode("within"); lw.build_markov_chain(lot)
    one_scores = lw.number_scores_from_chain(lot[-1:], 1.0)
    assert lw.within_matrix[WITHIN_START].get(1, 0.0) > 0.0 and sorted(one_scores, key=one_scores.get, reverse=True).index(1) < 30, \
        "the start state must give number 1 real mass"
    _, lot_votes = lw.generate_voted_ticket(lot[-1:], n_tickets=400, ticket_size=6)
    assert lot_votes.get(1, 0) >= 20, lot_votes.get(1, 0)      # about its share (53 of 400); 0 before the fix
    assert all(len(lw.predict_next_numbers(lot[-1:], temperature=0.5)) == 6 for _ in range(20)), "the ticket keeps the draw's size"

    # the column path is the default and untouched; the within table exists in both modes
    c = Markov(); c.setGameRange(1, 30); c.setDrawSize(5); c.setSortedPrediction(True); c.setMinOccurrences(2); c.setRandomSeed(1)
    c.build_markov_chain(draws)
    assert c.transition_mode == "column" and c.within_matrix[7] and len(c.transition_matrices) == 5
    col_ticket = c.predict_next_numbers(draws[-1:], temperature=0.5)
    assert len(col_ticket) == 5 and len(set(col_ticket)) == 5 and all(1 <= v <= 30 for v in col_ticket), col_ticket

    # a positional game (pair scoring on) takes the column path whatever the knob says, and says so once
    p = Markov(); p.setGameRange(0, 9); p.setDrawSize(3); p.setUsePairScoring(True); p.setMinOccurrences(1); p.setTransitionMode("within")
    p.build_markov_chain([[int(v) for v in rng.integers(0, 10, size=3)] for _ in range(300)])
    pt = p.predict_next_numbers([[1, 2, 3]], temperature=0.5)
    assert len(pt) == 3 and all(0 <= v <= 9 for v in pt) and p._within_note_printed, pt

    try:
        Markov().setTransitionMode("sideways")
        raise AssertionError("an unknown mode must be refused")
    except ValueError:
        pass

    # --- min_occurrences on the context's total, Dirichlet smoothing inside (21 Dec 2026) ---
    # hand count, one column, constant weights, order 1: transitions 1->2, 2->1, 1->2, 2->1, 1->3;
    # context 1 seen 3 times {2: 2, 3: 1}, context 2 seen twice {1: 2}; the column's support is {1, 2, 3}, its
    # frequency share f = {1: 2/5, 2: 2/5, 3: 1/5} (targets 2, 1, 2, 1, 3); the prior is a * |support| = 1.5
    # pseudo-counts spread by f (review, 21 Dec 2026: a flat 0.5 each until then)
    h = Markov(); h.setRecencyMode("constant"); h.setMinOccurrences(2); h.setSmoothingFactor(0.5)
    h.build_markov_chain([[1], [2], [1], [2], [1], [3]])
    row1, row2 = h._transition_row(0, (1,)), h._transition_row(0, (2,))
    expect1 = {1: 0.6 / 4.5, 2: 2.6 / 4.5, 3: 1.3 / 4.5}
    expect2 = {1: 2.6 / 3.5, 2: 0.6 / 3.5, 3: 0.3 / 3.5}
    assert row1 is not None and set(row1) == {1, 2, 3} and all(abs(row1[k] - expect1[k]) < 1e-12 for k in expect1), row1
    assert row2 is not None and all(abs(row2[k] - expect2[k]) < 1e-12 for k in expect2), row2
    # until 21 Dec 2026 the cell 1->3 (seen once) was dropped and context 1 kept a single successor
    h3 = Markov(); h3.setRecencyMode("constant"); h3.setMinOccurrences(3); h3.setSmoothingFactor(0.5)
    h3.build_markov_chain([[1], [2], [1], [2], [1], [3]])
    assert h3._transition_row(0, (2,)) is None, "a context seen fewer than min_occurrences times falls back"
    assert h3._transition_row(0, (1,))[3] > h3._transition_row(0, (1,))[1] > 0, h3._transition_row(0, (1,))
    cov_miss, cov_hit = h3.context_coverage([[2]]), h3.context_coverage([[1]])
    assert cov_miss == {"states": 1, "withContext": 0, "fallbackShare": 1.0}, cov_miss
    assert cov_hit == {"states": 1, "withContext": 1, "fallbackShare": 0.0}, cov_hit
    col_cands, col_probs = h3._column_distribution([[2]], 0, 1.0)      # the fallback is the column frequency
    freq = {1: 2 / 5, 2: 2 / 5, 3: 1 / 5}
    assert all(abs(p - freq[c]) < 1e-9 for c, p in zip(col_cands, col_probs)), (col_cands, col_probs)

    # no tilt on a sorted set game (review, 21 Dec 2026): independent keno-like draws (20 of 70, sorted), the keno
    # settings (min 8, a 0.65). The kept rows' mean, weighted by each context's count, stays on the column's
    # frequency mean. The flat prior of the first build moved it toward the middle of the range - computed here from
    # the raw counts: +0.22 on column 1 and -0.48 on column 20 (on the real keno history the ticket mean rose from
    # 41.0 to 44.5)
    k_rng = np.random.default_rng(4)
    kd = [sorted(int(v) for v in k_rng.choice(np.arange(1, 71), size=20, replace=False)) for _ in range(3000)]
    kk = Markov(); kk.setRecencyMode("constant"); kk.setMinOccurrences(8); kk.setSmoothingFactor(0.65); kk.build_markov_chain(kd)
    for col, flat_sign in ((0, 1), (19, -1)):
        base = {int(k): float(v) for k, v in kk.col_frequencies[col].items() if v > 0}
        f_mean = sum(k * v for k, v in base.items()) / sum(base.values())
        raw = defaultdict(lambda: defaultdict(float))
        for t_i in range(1, len(kd)):
            raw[(kd[t_i - 1][col],)][kd[t_i][col]] += 1.0
        shift, flat_shift, seen_total = 0.0, 0.0, 0.0
        for ctx in kk.transition_matrices[col]:
            seen = sum(raw[ctx].values())
            dense = kk._transition_row(col, ctx)
            assert set(dense) == set(base) and abs(sum(dense.values()) - 1.0) < 1e-9, dense
            flat = {k: (raw[ctx].get(k, 0.0) + 0.65) / (seen + 0.65 * len(base)) for k in base}
            shift += seen * (sum(k * p for k, p in dense.items()) - f_mean)
            flat_shift += seen * (sum(k * p for k, p in flat.items()) - f_mean)
            seen_total += seen
        assert seen_total > 0 and abs(shift / seen_total) < 0.05, (col, shift / seen_total)
        assert flat_sign * flat_shift / seen_total > 0.15, (col, flat_shift / seen_total)

    # pick3-like digits, the production pick3 settings (order 2, min 15): every one of the 100 contexts (about 80
    # draws each) is kept and the next draw's context is found in every column. Under the cell rule (until 21 Dec
    # 2026) a context needed one successor seen 15 times - 23-34 of 100 were kept on the real history.
    digits = [[int(v) for v in rng.integers(0, 10, size=3)] for _ in range(8000)]
    d = Markov(); d.setRecencyMode("constant"); d.setMarkovOrder(2); d.setMinOccurrences(15); d.setSmoothingFactor(0.49)
    d.setUsePairScoring(True); d.setPairDecayFactor(0.443); d.build_markov_chain(digits)
    assert [len(t) for t in d.transition_matrices] == [100, 100, 100], [len(t) for t in d.transition_matrices]
    assert d.context_coverage(digits[-2:])["withContext"] == 3
    for col in range(3):
        row = d._transition_row(col, tuple(draw[col] for draw in digits[-2:]))
        assert set(row) == set(range(10)) and abs(sum(row.values()) - 1.0) < 1e-9, row

    # the pair term: a pair absent from the decayed table costs log(a / (W + a * pairs)), not log(1e-9) = -20.7; the
    # pairs are the 100 ordered ones since 2026-12-28 (55 unordered cells before)
    ps = Markov(); ps.setGameRange(0, 9); ps.setRecencyMode("constant"); ps.setMinOccurrences(1); ps.setSmoothingFactor(0.49)
    ps.setUsePairScoring(True); ps.setPairDecayFactor(0.443); ps.build_markov_chain([[0, 1, 2], [0, 1, 2], [3, 4, 5]])
    # pairs of draw 2 (factor 0.443^2) and draw 3 (0.443): W = 3 * 0.443^2 + 3 * 0.443
    assert abs(ps._pair_total - 3 * (0.443 ** 2 + 0.443)) < 1e-12 and ps._pair_cells == 100, (ps._pair_total, ps._pair_cells)
    expect_unseen = 0.49 / (ps._pair_total + 0.49 * 100)
    assert abs(ps.pair_probability(7, 8) - expect_unseen) < 1e-12 and np.log(expect_unseen) > -6, expect_unseen
    assert abs(ps.pair_probability(4, 3) - (0.443 + 2 * 0.49) / (ps._pair_total + 0.49 * 100) / 2) < 1e-12, "the table pools both orders"
    assert ps.pair_probability(3, 4) == ps.pair_probability(4, 3) and abs(ps.pair_probability(7, 7) - expect_unseen) < 1e-12, "no cost for being equal"
    assert ps.pair_probability(3, 4) > ps.pair_probability(0, 1) > ps.pair_probability(7, 8)
    total_pairs = sum(ps.pair_probability(x, y) for x in range(10) for y in range(10))
    assert abs(total_pairs - 1.0) < 1e-9, total_pairs      # over the ordered pairs
    # every ordered pair equally often: every pair scores alike, equal digits included, whatever the smoothing. Until
    # 2026-12-28 an equal pair scored half of an unequal one.
    for smoothing in (0.0, 0.49):
        even = Markov(); even.setGameRange(0, 9); even.setRecencyMode("constant"); even.setMinOccurrences(1); even.setSmoothingFactor(smoothing)
        even.setUsePairScoring(True); even.setPairDecayFactor(1.0); even.build_markov_chain([[0, 0]] + [[x, y] for x in range(10) for y in range(10)])
        assert all(abs(even.pair_probability(x, y) - 0.01) < 1e-12 for x in range(10) for y in range(10)), (smoothing, even.pair_probability(3, 3), even.pair_probability(3, 4))

    def equal_pairs(history, weight):
        """The equal pairs of a week-game ticket (5 slots, 10 bins), expected exactly from the pair-scored joint."""
        wk = Markov(); wk.setGameRange(0, 9); wk.setRecencyMode("constant"); wk.setMinOccurrences(1); wk.setSmoothingFactor(0.465); wk.setAlpha(0.5)
        wk.setUsePairScoring(True); wk.setPairDecayFactor(0.994); wk.setPairScoringWeight(weight); wk.build_markov_chain(history)
        tickets, chances = wk._pair_scored_joint(history[-1:], 0.5)
        return sum(float(q) * sum(x == y for x, y in itertools.combinations(t, 2)) for t, q in zip(tickets, chances))

    # fair weeks hold 1.00 equal pairs a draw: the pair term must not push the ticket below the same ticket without it
    # (the served week-game shape: 232 draws; on these histories 0.77 against 1.01 before). Weeks with a shared bin (each slot copies it
    # with chance 0.3: 1.81 equal pairs a draw) must come out with more equal bins than fair ones.
    fair_with, fair_without, moved_with = [], [], []
    for seed in range(24):
        g_week = np.random.default_rng(400 + seed)
        fair_weeks = g_week.integers(0, 10, size=(232, 5))
        shared = g_week.integers(0, 10, size=(232, 1))
        moved_weeks = np.where(g_week.random((232, 5)) < 0.3, shared, fair_weeks)
        fair_with.append(equal_pairs(fair_weeks, 0.847)); fair_without.append(equal_pairs(fair_weeks, 0.0)); moved_with.append(equal_pairs(moved_weeks, 0.847))
    pair_gap = np.subtract(fair_with, fair_without)
    pair_gap_se = float(np.std(pair_gap, ddof=1) / np.sqrt(len(pair_gap)))
    assert np.mean(pair_gap) > -3 * pair_gap_se, (np.mean(fair_with), np.mean(fair_without), pair_gap_se)
    assert np.mean(moved_with) > np.mean(fair_with) + 0.4, (np.mean(moved_with), np.mean(fair_with))
    combos, combo_probs = d._pair_scored_joint(digits[-2:], 0.5)
    assert len(combos) == 64 and abs(float(np.sum(combo_probs)) - 1.0) < 1e-9

    # the coverage line is printed for the served day only (skipRows 0); a backtested day keeps it on the instance
    import io, contextlib
    cv = Markov(); cv.setRecencyMode("constant"); cv.setMinOccurrences(1); cv.setSmoothingFactor(0.5)
    cv.load_numbers = lambda skipRows=0, skipLastColumns=0, specialColumnCount=0: (
        np.asarray(lot[:len(lot) - skipRows]), 45, list(range(1, 46)))
    for skip, expect_line in ((5, False), (0, True)):
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            cv.run(skipRows=skip)
        assert ("transition table found" in said.getvalue()) == expect_line, (skip, said.getvalue())
        assert cv.last_context_coverage["states"] == 6, cv.last_context_coverage

    # smoothing off: pairs read w / W, shared over the pair's two orders (2026-12-28), and the memorise settings (min 1, no smoothing) keep the
    # exact tables of the cell rule
    def old_normalize_table(raw, min_occurrences, smoothing):
        cleaned = {}
        for ctx, transitions in raw.items():
            filtered = {k: v for k, v in transitions.items() if v >= min_occurrences}
            if not filtered:
                continue
            total = sum(filtered.values()) + smoothing * len(filtered)
            cleaned[ctx] = {int(k): (v + smoothing) / total for k, v in filtered.items()}
        return cleaned
    mem_draws = lot[-30:]
    mem = Markov(); mem.setMinOccurrences(1); mem.setSmoothingFactor(0.0); mem.setSortedPrediction(True); mem.build_markov_chain(mem_draws)
    raw_cols = [defaultdict(lambda: defaultdict(float)) for _ in range(6)]
    raw_within = defaultdict(lambda: defaultdict(float))
    for t_i, draw in enumerate(mem_draws):
        wt = 1 + (mem.recency_weight * t_i / len(mem_draws))
        if t_i >= 1:
            for col in range(6):
                raw_cols[col][(int(mem_draws[t_i - 1][col]),)][int(draw[col])] += wt
        raw_within[WITHIN_START][int(draw[0])] += wt
        for i in range(len(draw) - 1):
            raw_within[int(draw[i])][int(draw[i + 1])] += wt
    assert mem.within_matrix == old_normalize_table(raw_within, 1, 0.0)
    for col in range(6):
        old_table = old_normalize_table(raw_cols[col], 1, 0.0)
        assert set(mem.transition_matrices[col]) == set(old_table)
        for ctx, old_row in old_table.items():
            assert mem._transition_row(col, ctx) == old_row, (col, ctx)
    d0 = Markov(); d0.setRecencyMode("constant"); d0.setMinOccurrences(1); d0.setSmoothingFactor(0.0); d0.setUsePairScoring(True)
    d0.setPairDecayFactor(0.5); d0.build_markov_chain(digits[:50])
    for x in d0.pair_counts:
        for y in d0.pair_counts[x]:
            assert abs(d0.pair_probability(x, y) - d0.normalized_pairs[x][y] / (1 if x == y else 2)) < 1e-15

    # --- the set games' ticket has no lean (2026-12-22) ---------------------------------------------------------------
    # Until then: column mode sampled column after column above the previous pick (uniform 6-of-45 histories, 400 of
    # them, the Lotto settings: ticket mean 24.6 against 23.0, the mirrored histories 24.6 too - their sum 49.2, not
    # 46), within mode one successor per number (21.7, sum 43.5). Now the ticket is the top of a per-number score that
    # mirrors exactly with the history.
    def uniform_history(seed, top, size, draws_count):
        g = np.random.default_rng(seed)
        return np.sort(np.array([g.choice(np.arange(1, top + 1), size=size, replace=False) for _ in range(draws_count)]), axis=1)

    def set_row(top, size, mode, min_occ=17, smoothing=0.185, blend="log", recency="log", order=1):
        m = Markov(); m.setGameRange(1, top); m.setDrawSize(size); m.setSortedPrediction(True); m.setTransitionMode(mode)
        m.setMinOccurrences(min_occ); m.setSmoothingFactor(smoothing); m.setBlendMode(blend); m.setRecencyMode(recency)
        m.setRecencyWeight(0.168); m.setAlpha(0.371); m.setSoftMAxTemperature(0.51); m.setMarkovOrder(order)
        return m

    def stub_history(model, history, top):
        model.load_numbers = lambda skipRows=0, skipLastColumns=0, specialColumnCount=0, years_back=None: (
            np.asarray(history[:len(history) - skipRows]), top, list(range(1, top + 1)))

    tilt_report = {}
    for mode in ("column", "within"):
        means, mirrored_exact = [], 0
        for seed in range(100):
            hist = uniform_history(5000 + seed, 45, 6, 500)
            np.random.seed(seed)
            a = set_row(45, 6, mode); a.build_markov_chain(hist)
            ticket_a = a.predict_next_numbers(hist[-1:], temperature=0.51)
            b = set_row(45, 6, mode); b.build_markov_chain(np.sort(46 - hist, axis=1))
            ticket_b = b.predict_next_numbers(np.sort(46 - hist, axis=1)[-1:], temperature=0.51)
            assert len(set(ticket_a)) == 6 and all(1 <= v <= 45 for v in ticket_a), ticket_a
            mirrored_exact += sorted(46 - v for v in ticket_b) == sorted(ticket_a)
            means.append(float(np.mean(ticket_a)))
            # the scores themselves mirror, number by number, and sum to the draw's size
            sa, sb = a.number_scores_from_chain(hist[-1:]), b.number_scores_from_chain(np.sort(46 - hist, axis=1)[-1:])
            assert abs(sum(sa.values()) - 6.0) < 1e-9 and max(abs(sa[v] - sb[46 - v]) for v in range(1, 46)) < 1e-9, (mode, seed)
            # most-probable-first
            assert all(sa[x] >= sa[y] for x, y in zip(ticket_a, ticket_a[1:])), (ticket_a, [sa[v] for v in ticket_a])
        se = float(np.std(means, ddof=1) / np.sqrt(len(means)))
        assert mirrored_exact == 100, (mode, mirrored_exact)       # the mirror test: 0 of 100 on the sampled tickets
        assert abs(np.mean(means) - 23.0) < 3 * se, (mode, np.mean(means), se)
        tilt_report[mode] = (float(np.mean(means)), se)

    # keno size (20 of 70, order 2, the Keno settings): the same mirror, ticket by ticket
    for seed in range(6):
        hist = uniform_history(7000 + seed, 70, 20, 500)
        flipped = np.sort(71 - hist, axis=1)
        for mode in ("column", "within"):
            np.random.seed(seed)
            a = set_row(70, 20, mode, min_occ=8, smoothing=0.648, recency="linear", order=2); a.build_markov_chain(hist)
            b = set_row(70, 20, mode, min_occ=8, smoothing=0.648, recency="linear", order=2); b.build_markov_chain(flipped)
            ta, tb = a.predict_next_numbers(hist[-2:], 0.8), b.predict_next_numbers(flipped[-2:], 0.8)
            assert len(set(ta)) == 20 and sorted(71 - v for v in tb) == sorted(ta), (mode, seed, ta, tb)

    # a planted dependency is still served, first (column mode): whenever the third number of a draw was 20, the
    # third number of the next draw is 25; the last draw has 20 there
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
    seen_context = sum(1 for d in planted[:-1] if d[2] == 20)
    for blend in ("log", "linear", "harmonic"):
        pl = set_row(45, 6, "column", blend=blend); pl.build_markov_chain(planted)
        planted_ticket = pl.predict_next_numbers(planted[-1:], 0.51)
        assert planted_ticket[0] == 25, (blend, planted_ticket, seen_context)

    # a chain without information scores every number alike, in every blend mode (review, 2026-12-22). Every position's
    # frequencies are the exact shares of a uniform 20-of-70 draw and every transition row is its position's
    # frequencies: each number's score is 20 / 70. Blended per position, the log blend scored 1 and 70 at 0.2715 and
    # the middle numbers at 0.2859 (6-of-45: 0.1299 against 0.1337) - the first and the last position concentrate on
    # few values and log1p took more off them.
    from math import comb
    for top, size in ((70, 20), (45, 6)):
        exact = [{v: comb(v - 1, k) * comb(top - v, size - 1 - k) / comb(top, size) for v in range(k + 1, top - size + k + 2)}
                 for k in range(size)]
        last_draw = list(range(5, 5 + size))
        for blend in ("log", "linear", "harmonic"):
            flat_chain = set_row(top, size, "column", blend=blend)
            flat_chain.col_frequencies = [dict(b) for b in exact]; flat_chain.column_bases = [dict(b) for b in exact]
            flat_chain.transition_matrices = [{(last_draw[k],): dict(exact[k])} for k in range(size)]
            flat_chain.transition_floors = [{} for _ in range(size)]; flat_chain._row_cache = {}
            flat_scores = flat_chain.number_scores_from_chain([last_draw])
            assert set(flat_scores) == set(range(1, top + 1)), (top, blend, len(flat_scores))
            assert max(abs(v - size / top) for v in flat_scores.values()) < 1e-7, (top, blend, flat_scores[1], flat_scores[top // 2])
    # the same on a fitted chain: with every kept row replaced by its position's frequencies, a number drawn more often
    # scores higher, in every blend mode (the per-position log blend ranked 1 at place 59 of 70 on this history, where
    # its count is the 41st)
    freq_hist = uniform_history(9300, 70, 20, 800)
    drawn_count = Counter(int(v) for v in freq_hist[1:].ravel())
    for blend in ("log", "linear", "harmonic"):
        nf = set_row(70, 20, "column", min_occ=1, smoothing=0.5, blend=blend, recency="constant"); nf.build_markov_chain(freq_hist)
        for col in range(20):
            for ctx in nf.transition_matrices[col]:
                nf.transition_matrices[col][ctx] = {}
                nf.transition_floors[col][ctx] = 1.0
        nf._row_cache = {}
        assert nf.context_coverage(freq_hist[-1:])["withContext"] == 20
        nf_scores = nf.number_scores_from_chain(freq_hist[-1:])
        out_of_order = [(u, v) for u in range(1, 71) for v in range(1, 71)
                        if drawn_count[u] > drawn_count[v] and not nf_scores[u] > nf_scores[v]]
        assert not out_of_order, (blend, len(out_of_order), out_of_order[:3])

    # score_numbers ranks as the ticket is served (it was a vote over 2000 other samples), the keno subsets are the
    # ticket's first numbers, and the temperature no longer moves a set game's ticket
    for mode in ("column", "within"):
        hist = uniform_history(9001, 70, 20, 400)
        sr = set_row(70, 20, mode, min_occ=8, smoothing=0.648, recency="linear", order=2); stub_history(sr, hist, 70)
        np.random.seed(4)
        served, served_subsets = sr.run(generateSubsets=[5, 10], skipRows=3)
        row_scores = sr.score_numbers(skipRows=3)
        assert set(row_scores) == set(range(1, 71)), len(row_scores)
        by_score = sorted(row_scores, key=lambda v: -row_scores[v])[:20]
        assert served == by_score, (mode, served, by_score)
        assert served_subsets[5] == served[:5] and served_subsets[10] == served[:10], served_subsets
        sr.setSoftMAxTemperature(0.1)
        assert sr.run(skipRows=3)[0] == served, "the temperature shapes sampled tickets only"

    # a set game's rows are read in ascending order whatever order they are stored in (the oldest EuroMillions rows
    # are in drawn order): the same tables, scores and ticket as the sorted history
    shuffle_rng = np.random.default_rng(21)
    in_order = uniform_history(9100, 45, 6, 300)
    drawn_order = in_order.copy()
    for i in range(0, 300, 3):
        shuffle_rng.shuffle(drawn_order[i])
    drawn_order[-1] = in_order[-1][::-1]
    for mode in ("column", "within"):
        so = set_row(45, 6, mode); so.build_markov_chain(in_order)
        un = set_row(45, 6, mode); un.build_markov_chain(drawn_order)
        assert un.within_matrix == so.within_matrix and un.within_back_matrix == so.within_back_matrix and un.transition_matrices == so.transition_matrices
        assert un.number_scores_from_chain(drawn_order[-1:]) == so.number_scores_from_chain(in_order[-1:]), mode
        assert un.context_coverage(drawn_order[-1:]) == so.context_coverage(in_order[-1:])
    kept_order = Markov(); kept_order.setRecencyMode("constant"); kept_order.setMinOccurrences(1); kept_order.build_markov_chain([[3, 1], [2, 0], [3, 1]])
    assert (3,) in kept_order.transition_matrices[0] and (1,) in kept_order.transition_matrices[1], "a positional game keeps its drawn order"
    # the pair table is the positional games' (the pair-scored joint): counted there, not on a set game
    assert kept_order.pair_counts and not so.pair_counts and not un.pair_counts

    # equal scores: a random order per fit, not the smaller number (a history too short to build a chain scores nothing)
    tie_means = []
    for seed in range(60):
        np.random.seed(seed)
        tie = set_row(45, 6, "column"); tie.build_markov_chain([[1, 2, 3, 4, 5, 6]])
        tie_ticket = tie.predict_next_numbers([[1, 2, 3, 4, 5, 6]], 0.5)
        assert len(set(tie_ticket)) == 6 and tie.predict_next_numbers([[1, 2, 3, 4, 5, 6]], 0.5) == tie_ticket, tie_ticket
        tie_means.append(float(np.mean(tie_ticket)))
    assert abs(np.mean(tie_means) - 23.0) < 3 * np.std(tie_means, ddof=1) / np.sqrt(60), np.mean(tie_means)   # 3.5 by number order

    # the simulated tickets (MarkovMonteCarlo's votes): flat scores give uniform random sets, and the temperature
    # sharpens the shares (a share twice as large is drawn first four times as often at 0.5)
    np.random.seed(8)
    flat = set_row(45, 6, "column")
    flat_tickets = flat.sample_set_tickets({v: 1.0 for v in range(1, 46)}, 6000, 6, 0.5)
    assert all(len(set(tk)) == 6 and list(tk) == sorted(tk) for tk in flat_tickets)
    held = Counter(v for tk in flat_tickets for v in tk)
    flat_se = np.sqrt((6 / 45) * (39 / 45) / 6000)
    assert max(abs(held[v] / 6000 - 6 / 45) for v in range(1, 46)) < 4.5 * flat_se, held
    assert abs(np.mean([np.mean(tk) for tk in flat_tickets]) - 23.0) < 0.25
    # the vote counts the very tickets generate_candidate_tickets draws (2026-12-28: as one array, for votes over many)
    vote_hist = uniform_history(9400, 45, 6, 120)
    vm = set_row(45, 6, "column"); vm.build_markov_chain(vote_hist)
    np.random.seed(3); listed = Counter(v for tk in vm.generate_candidate_tickets(vote_hist[-1:], 500, 0.5) for v in tk)
    np.random.seed(3); _, counted = vm.generate_voted_ticket(vote_hist[-1:], 500, 6, 0.5)
    assert counted == {k: float(v) for k, v in listed.items()} and sum(counted.values()) == 3000.0, (counted, listed)
    three = Markov(); three.setGameRange(1, 3); three.setSortedPrediction(True)
    first_half = Counter(tk[0] for tk in three.sample_set_tickets({1: 2.0, 2: 1.0, 3: 1.0}, 6000, 1, 0.5))[1] / 6000
    first_one = Counter(tk[0] for tk in three.sample_set_tickets({1: 2.0, 2: 1.0, 3: 1.0}, 6000, 1, 1.0))[1] / 6000
    assert abs(first_half - 4 / 6) < 0.03 and abs(first_one - 2 / 4) < 0.03, (first_half, first_one)

    print(f"Markov self-check OK: within-draw chain learns 7 -> 8 (ticket carries 8 in {with_eight} of 50 draws, "
          f"{votes.get(8)} of 200 votes), hand-counted tables match, number 1 reachable ({lot_votes.get(1, 0)} of 400 within tickets), "
          f"set tickets have no lean (uniform 6-of-45 histories: column {tilt_report['column'][0]:.2f} +/- {tilt_report['column'][1]:.2f}, "
          f"within {tilt_report['within'][0]:.2f} +/- {tilt_report['within'][1]:.2f} against 23.0; mirrored history = mirrored ticket on "
          f"100 of 100, keno size too; a chain without information scores every number alike in every blend mode), "
          f"planted dependency served first, score_numbers ranks as served, "
          f"positional games keep the column path; contexts kept on their total with Dirichlet "
          f"smoothing toward the column frequency (hand count, 100 of 100 pick3 contexts at min 15, no tilt on sorted "
          f"keno-like columns), coverage line on the served day only, smoothed pair term (unseen pair "
          f"{np.log(expect_unseen):.1f} nats, was -20.7; equal bins on fair weeks {np.mean(fair_with):.2f} a ticket against "
          f"{np.mean(fair_without):.2f} without it, {np.mean(moved_with):.2f} with a planted shared bin), memorise settings keep the old tables")
