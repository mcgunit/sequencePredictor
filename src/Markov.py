import os, sys, json, itertools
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
        self.sorted_prediction = False # NEW: Replaces Deltas. Enforces X > Prev_X.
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
        self._within_note_printed = False
        # {number: mass} of the last run() - the ranking its keno subsets are cut by
        self._last_number_scores = None
        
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
        self._last_number_scores = None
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
        Enable for Keno, Lotto, EuroMillions.
        Enforces that the predicted sequence is strictly increasing.
        """
        self.sorted_prediction = bool(use)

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

    def build_markov_chain(self, numbers):
        self.clear()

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
            for i in range(len(target_draw)):
                for j in range(i + 1, len(target_draw)):
                    n1, n2 = int(target_draw[i]), int(target_draw[j])
                    k1, k2 = sorted((n1, n2))
                    self.pair_counts[k1][k2] += weight * recency_factor
            
            # 3. Global Frequencies (for Subset Generation)
            for num in target_draw:
                self.global_frequencies[int(num)] += weight

        # 4. Within-draw transitions (the 2025 definition): number -> the next
        #    number of the same draw, every draw, the same recency weight.
        within_raw = defaultdict(lambda: defaultdict(float))
        for t, draw in enumerate(numbers):
            if self.recency_mode == "linear":
                weight = 1 + (self.recency_weight * t / total_draws)
            elif self.recency_mode == "log":
                weight = 1 + np.log1p(t) * self.recency_weight
            else:
                weight = 1.0
            if len(draw):
                within_raw[WITHIN_START][int(draw[0])] += weight
            for i in range(len(draw) - 1):
                within_raw[int(draw[i])][int(draw[i + 1])] += weight
        self.within_matrix = self._normalize_table(within_raw, support_for=self._within_support)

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
        # The pair term's smoothing (21 Dec 2026): every unordered pair of the
        # range (a digit paired with itself included - positional draws repeat
        # digits) is a cell of the pair table.
        span = max(1, int(self.max_number) - int(self.min_number) + 1)
        self._pair_total = float(sum(sum(d.values()) for d in self.pair_counts.values()))
        self._pair_cells = span * (span + 1) // 2

    def pair_probability(self, n1, n2):
        """
        The smoothed probability of the digit pair (n1, n2) in the pair table
        (21 Dec 2026): (w + a) / (W + a * pairs), w the pair's recency-decayed
        weight, W the table's total, a = smoothing_factor, pairs every
        unordered pair of the range. Until 21 Dec 2026 the pair term read
        w / W + 1e-9, so a pair absent from the decayed table (in effect: not
        in the last two or three draws) cost log(1e-9) = -20.7 per pair and
        pushed the tickets onto the digit pairs of the last few draws. With
        a = 0 it is w / W, the old value.
        """
        k1, k2 = sorted((int(n1), int(n2)))
        partners = self.pair_counts.get(k1)
        w = float(partners.get(k2, 0.0)) if partners else 0.0
        a = max(0.0, float(self.smoothing_factor or 0.0))
        denominator = self._pair_total + a * self._pair_cells
        if denominator <= 0:
            return 0.0
        return (w + a) / denominator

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

    def context_coverage(self, history_draws):
        """
        How many of the next draw's lookups find a kept table (21 Dec 2026):
        column mode - one per column, its context in the last markov_order
        draws; within mode - the start state and every number of the last
        draw. Returns {"states", "withContext", "fallbackShare"}; a state
        without a table is served from the frequencies.
        """
        if history_draws is None or len(history_draws) == 0 or len(history_draws[0]) == 0:
            return {"states": 0, "withContext": 0, "fallbackShare": None}
        if self.transition_mode == "within" and not self.use_pair_scoring:
            states = [WITHIN_START] + [int(v) for v in history_draws[-1]]
            found = sum(1 for s in states if self.within_matrix.get(s))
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

    def _column_distribution(self, relevant_history, col_idx, temperature, min_val_constraint=None):
        """
        One column's next-value distribution: the Markov transition row for
        this column's context blended with the column's own frequencies (the
        frequencies alone when the context was never seen), optionally
        filtered to values above min_val_constraint (sorted games chain each
        slot on the previous one), then softmax-tempered. Returns
        (candidates, probabilities), or ([], []) when nothing is left to
        choose from so the caller can apply its own fallback. One
        implementation shared by predict_next_numbers (samples from it), the
        pair-scored joint (takes its top candidates) and score_positions
        (reads it out whole), so all three see the exact same distribution.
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

        # --- FILTERING FOR SORTED PREDICTION ---
        if min_val_constraint is not None:
            # We need number > min_val_constraint
            filtered_cands = []
            filtered_probs = []
            for c, p in zip(candidates, probs):
                if c > min_val_constraint:
                    filtered_cands.append(c)
                    filtered_probs.append(p)

            if not filtered_cands:
                # Soft fallback: if no valid candidates, return empty to trigger hard fallback
                return [], []

            candidates = filtered_cands
            probs = filtered_probs

            # Re-normalize sums to 1
            total_p = sum(probs)
            if total_p > 0:
                probs = [p / total_p for p in probs]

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
        if len(history_draws) < self.markov_order:
            # Fallback
            width = len(history_draws[0]) if history_draws and len(history_draws[0]) > 0 else 3
            return [np.random.randint(1, 10) for _ in range(width)]

        relevant_history = history_draws[-self.markov_order:]
        num_columns = len(relevant_history[0])

        if self.transition_mode == "within":
            if self.use_pair_scoring:
                if not self._within_note_printed:
                    print("Markov: transition mode 'within' is for the sorted set games - a positional game takes the column path")
                    self._within_note_printed = True
            else:
                return self._within_prediction(relevant_history[-1], temperature)

        # --- SAFETY SWITCH FOR PAIR SCORING ---
        local_use_pair_scoring = self.use_pair_scoring
        if local_use_pair_scoring and num_columns > 6:
            print(f"Warning: Disabling Pair Scoring. Too many columns ({num_columns}).")
            local_use_pair_scoring = False
            
        prediction = []
        last_pred_val = -1 # Keno numbers are > 0

        if not local_use_pair_scoring:
            # Independent Column Prediction
            for col in range(num_columns):
                constraint = last_pred_val if self.sorted_prediction else None
                
                cands, p = self._column_distribution(relevant_history, col, temperature, min_val_constraint=constraint)
                
                if not cands:
                    # Hard Fallback: Last val + 1 (or 1 if first)
                    remaining_slots = num_columns - col

                    if self.sorted_prediction:
                        min_allowed = last_pred_val + 1 if last_pred_val >= self.min_number else self.min_number
                        max_allowed = self.max_number - remaining_slots + 1

                        if min_allowed <= max_allowed:
                            pred = int(np.random.randint(min_allowed, max_allowed + 1))
                        else:
                            pred = min(self.max_number, last_pred_val + 1)
                    else:
                        pred = int(np.random.randint(self.min_number, self.max_number + 1))
                else:
                    # Ensure sum 1.0
                    p = p / p.sum()
                    pred = int(np.random.choice(cands, p=p))
                
                prediction.append(pred)
                last_pred_val = pred
        else:
            # Pair Scoring (Pick3 only)
            # Note: Pair scoring with 'sorted_prediction' is complex. 
            # We assume Pair Scoring is only used for Pick3 where sorted_prediction=False.
            all_combinations, final_probs = self._pair_scored_joint(relevant_history, temperature)

            idx = np.random.choice(len(all_combinations), p=final_probs)
            prediction = list(all_combinations[idx])

        return prediction

    def number_scores_from_chain(self, history_draws, temperature):
        """
        {number: mass} the chain puts on every number for the next draw, in
        the mode in use - the ranking the keno subsets are cut by. Column
        mode sums each column's blended distribution (_column_distribution,
        no sorted constraint): over sorted positions that sum is the chain's
        probability that the number is drawn at all. Within mode sums the
        successor tables of the last draw's numbers and adds the blended
        frequency fill, as _within_prediction does. Untempered on purpose:
        the temperature shapes the sampled ticket, and a sharpened first
        column would put all its mass on 1 and rank 1 and 70 into every
        subset; `temperature` is accepted for the call sites and ignored.
        """
        if history_draws is None or len(history_draws) == 0 or len(history_draws[0]) == 0:   # a numpy slice, not a list
            return {}
        temperature = 1.0
        scores = defaultdict(float)
        if self.transition_mode == "within" and not self.use_pair_scoring:
            last = [int(v) for v in history_draws[-1]]
            for num in [WITHIN_START] + last:     # the start state first: the next draw's smallest number
                successors = self.within_matrix.get(num)
                if not successors:
                    continue
                probs = np.asarray(self.softmax_with_temperature(list(successors.values()), temperature), dtype=float)
                for cand, p in zip(successors.keys(), probs):
                    scores[int(cand)] += float(p)
            blended = self.blended_probability(self.within_matrix.get(last[-1], {}), self.global_frequencies)
            total = sum(blended.values()) or 1.0
            for cand, value in blended.items():
                scores[int(cand)] += float(value) / total
            return dict(scores)
        relevant = history_draws[-self.markov_order:]
        for col in range(len(relevant[0])):
            cands, probs = self._column_distribution(relevant, col, temperature)
            for cand, p in zip(cands, probs):
                scores[int(cand)] += float(p)
        return dict(scores)

    def _within_prediction(self, last_draw, temperature):
        """
        The 2025 Markov row's ticket: for the start state (WITHIN_START - the
        next draw's smallest number, since 13 Oct 2026) and every number of
        the last draw, a successor sampled (tempered) from that state's
        within-draw table, up to the draw's size;
        short tickets are filled, as then, from the last number's successors
        blended with the game's frequencies, best first, then from pair
        affinity (both directions of the stored pair table), then from the
        range. A sorted set of the draw's size.
        """
        n = len(last_draw)
        picks = []
        # the start state first (the smallest number of the next draw), then a successor per number of the
        # last draw - n + 1 sources for n slots, so the ticket stops at n
        for num in [WITHIN_START] + [int(v) for v in last_draw]:
            if len(picks) >= n:
                break
            successors = self.within_matrix.get(num)
            if not successors:
                continue
            cands = list(successors.keys())
            probs = np.asarray(self.softmax_with_temperature(list(successors.values()), temperature), dtype=float)
            probs = probs / probs.sum()
            pick = int(np.random.choice(cands, p=probs))
            if pick not in picks:
                picks.append(pick)
        if len(picks) < n:
            blended = self.blended_probability(self.within_matrix.get(int(last_draw[-1]), {}), self.global_frequencies)
            for cand in sorted(blended, key=blended.get, reverse=True):
                if len(picks) >= n:
                    break
                cand = int(cand)
                if cand not in picks:
                    picks.append(cand)
        while len(picks) < n:
            partner = None
            if picks:
                # pair_counts keeps each pair once, under its smaller number;
                # the 2025 table was symmetric, so look both ways
                last = picks[-1]
                affinity = dict(self.pair_counts.get(last) or {})
                for lower, partners in self.pair_counts.items():
                    if last in partners:
                        affinity[lower] = affinity.get(lower, 0) + partners[last]
                if affinity:
                    partner = int(max(affinity, key=affinity.get))
            if partner is None or partner in picks:
                pool = [v for v in range(self.min_number, self.max_number + 1) if v not in picks]
                if not pool:
                    break
                partner = int(np.random.choice(pool))
            picks.append(partner)
        return sorted(picks[:n])

    def generate_best_subset(self, predicted_numbers, nSubset):
        """
        The keno subset: the ticket's numbers ranked by the chain's own mass
        on them (number_scores_from_chain, set by run()), the top nSubset.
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
            ranked_prediction = sorted(unique_numbers, key=lambda n: (-scores.get(n, 0.0), n))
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
        
        # Slice the top N most historically frequent numbers from our prediction
        best_subset = ranked_prediction[:nSubset]
        
        # Return them sorted numerically (standard for lottery tickets)
        return sorted(best_subset)
    
    def generate_candidate_tickets(self, history_draws, n_tickets=1000, temperature=None):
        if temperature is None:
            temperature = self.softMaxTemperature

        tickets = []

        for _ in range(n_tickets):
            ticket = self.predict_next_numbers(
                history_draws,
                temperature=temperature
            )

            if self.sorted_prediction:
                ticket = sorted(dict.fromkeys(map(int, ticket)))
            else:
                ticket = list(map(int, ticket))

            tickets.append(tuple(ticket))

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

        if temperature is None:
            temperature = self.softMaxTemperature

        if ticket_size is None:
            ticket_size = self.draw_size

        votes = defaultdict(float)

        tickets = self.generate_candidate_tickets(
            history_draws,
            n_tickets=n_tickets,
            temperature=temperature
        )

        for ticket in tickets:
            unique_ticket = set(ticket)
            for n in unique_ticket:
                votes[int(n)] += 1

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
            unit = "states" if (self.transition_mode == "within" and not self.use_pair_scoring) else "columns"
            print(f"Markov: transition table found for {coverage['withContext']} of {coverage['states']} {unit}, "
                  f"{coverage['fallbackShare']:.0%} fall back to the frequencies")
        self._last_number_scores = self.number_scores_from_chain(history_context, self.softMaxTemperature)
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
        Per-number score for stacking (Phase 1): builds the same Monte Carlo
        voted-ticket distribution run() draws its single ticket from, but
        returns the full {number: votes} dict instead of collapsing it to one
        ticket - reuses generate_voted_ticket, no new prediction logic.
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
    ticket = w.predict_next_numbers(draws[-1:], temperature=0.5)
    assert len(ticket) == 5 and ticket == sorted(set(ticket)) and all(1 <= v <= 30 for v in ticket), ticket
    with_eight = sum(1 for _ in range(50) if 8 in w.predict_next_numbers(draws[-1:], temperature=0.5))
    assert with_eight >= 45, with_eight          # 7 is in every draw, so 8 follows nearly every time
    voted, votes = w.generate_voted_ticket(draws[-1:], n_tickets=200, ticket_size=5)
    assert len(voted) == 5 and votes.get(8, 0) >= 180, (voted, votes.get(8))
    w._last_number_scores = w.number_scores_from_chain(draws[-1:], 0.5)
    assert w._last_number_scores.get(8, 0) > 0 and 8 in w.generate_best_subset(ticket if 8 in ticket else ticket[:4] + [8], 2), "the subset must follow the chain's masses"
    w.setSubsetSelectionMode("softmax")      # the retired knob changes nothing: the subset stays the top k
    assert w.generate_best_subset(ticket if 8 in ticket else ticket[:4] + [8], 2) == sorted(sorted(ticket if 8 in ticket else ticket[:4] + [8], key=lambda n: (-w._last_number_scores.get(n, 0.0), n))[:2])

    # hand count on a tiny history: constant weights, no smoothing, no pruning; the start state counts the smallest numbers
    t = Markov(); t.setMinOccurrences(1); t.setSmoothingFactor(0.0); t.setRecencyMode("constant"); t.setTransitionMode("within")
    t.build_markov_chain([[1, 2, 5], [1, 3, 5], [2, 3, 5]])
    assert t.within_matrix[1] == {2: 0.5, 3: 0.5} and t.within_matrix[2] == {3: 0.5, 5: 0.5} and t.within_matrix[3] == {5: 1.0}, t.within_matrix
    assert abs(t.within_matrix[WITHIN_START][1] - 2 / 3) < 1e-12 and abs(t.within_matrix[WITHIN_START][2] - 1 / 3) < 1e-12, t.within_matrix[WITHIN_START]

    # number 1 is reachable (13 Oct 2026): 6-of-45 draws, 1 in about one draw in seven. Before the start state the
    # within row never played 1 (0 votes) and the chain mass held it only through the frequency fill (rank 42 of 45
    # here); the start state gives it real mass, and the votes reach at least its share (tempering at 0.5 sharpens
    # the start state toward 1)
    lot = [sorted(int(v) for v in rng.choice(np.arange(1, 46), size=6, replace=False)) for _ in range(600)]
    lw = Markov(); lw.setGameRange(1, 45); lw.setDrawSize(6); lw.setSortedPrediction(True); lw.setMinOccurrences(1); lw.setRandomSeed(2)
    lw.setTransitionMode("within"); lw.build_markov_chain(lot)
    one_scores = lw.number_scores_from_chain(lot[-1:], 1.0)
    assert lw.within_matrix[WITHIN_START].get(1, 0.0) > 0.0 and sorted(one_scores, key=one_scores.get, reverse=True).index(1) < 30, \
        "the start state must give number 1 real mass"
    _, lot_votes = lw.generate_voted_ticket(lot[-1:], n_tickets=400, ticket_size=6)
    assert lot_votes.get(1, 0) >= 20, lot_votes.get(1, 0)      # at least its share (about 53 of 400); 0 before the fix
    assert all(len(lw.predict_next_numbers(lot[-1:], temperature=0.5)) == 6 for _ in range(20)), "the ticket keeps the draw's size"

    # the column path is the default and untouched; the within table exists in both modes
    c = Markov(); c.setGameRange(1, 30); c.setDrawSize(5); c.setSortedPrediction(True); c.setMinOccurrences(2); c.setRandomSeed(1)
    c.build_markov_chain(draws)
    assert c.transition_mode == "column" and c.within_matrix[7] and len(c.transition_matrices) == 5
    col_ticket = c.predict_next_numbers(draws[-1:], temperature=0.5)
    assert len(col_ticket) == 5 and all(1 <= v <= 30 for v in col_ticket), col_ticket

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

    # the pair term: a pair absent from the decayed table costs log(a / (W + a * pairs)), not log(1e-9) = -20.7
    ps = Markov(); ps.setGameRange(0, 9); ps.setRecencyMode("constant"); ps.setMinOccurrences(1); ps.setSmoothingFactor(0.49)
    ps.setUsePairScoring(True); ps.setPairDecayFactor(0.443); ps.build_markov_chain([[0, 1, 2], [0, 1, 2], [3, 4, 5]])
    # pairs of draw 2 (factor 0.443^2) and draw 3 (0.443): W = 3 * 0.443^2 + 3 * 0.443
    assert abs(ps._pair_total - 3 * (0.443 ** 2 + 0.443)) < 1e-12 and ps._pair_cells == 55, (ps._pair_total, ps._pair_cells)
    expect_unseen = 0.49 / (ps._pair_total + 0.49 * 55)
    assert abs(ps.pair_probability(7, 8) - expect_unseen) < 1e-12 and np.log(expect_unseen) > -6, expect_unseen
    assert abs(ps.pair_probability(4, 3) - (0.443 + 0.49) / (ps._pair_total + 0.49 * 55)) < 1e-12, "pairs are unordered"
    assert ps.pair_probability(3, 4) > ps.pair_probability(0, 1) > ps.pair_probability(7, 8)
    total_pairs = sum(ps.pair_probability(x, y) for x in range(10) for y in range(x, 10))
    assert abs(total_pairs - 1.0) < 1e-9, total_pairs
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

    # smoothing off = the old values: pairs read w / W, and the memorise settings (min 1, no smoothing) keep the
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
            assert abs(d0.pair_probability(x, y) - d0.normalized_pairs[x][y]) < 1e-15

    print(f"Markov self-check OK: within-draw chain learns 7 -> 8 (ticket carries 8 in {with_eight} of 50 draws, "
          f"{votes.get(8)} of 200 votes), hand-counted table matches, number 1 reachable ({lot_votes.get(1, 0)} of 400 within tickets), "
          f"column path unchanged, positional games keep the column path; contexts kept on their total with Dirichlet "
          f"smoothing toward the column frequency (hand count, 100 of 100 pick3 contexts at min 15, no tilt on sorted "
          f"keno-like columns), coverage line on the served day only, smoothed pair term (unseen pair "
          f"{np.log(expect_unseen):.1f} nats, was -20.7), memorise settings keep the old tables")
