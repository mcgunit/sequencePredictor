import os, sys, json, time, re, random, zlib
import numpy as np
from collections import defaultdict
import multiprocessing
from multiprocessing import Pool, cpu_count

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from Metrics import Metrics
from Baselines import Baselines
from Helpers import Helpers

helpers = Helpers()

# Set once per backtest() call, right before the worker Pool is created, so
# forked workers inherit it via copy-on-write - avoids having to pickle model
# instances (several hold defaultdict(lambda: ...) attributes that plain
# pickle can't serialize) through Pool's task/result queues.
_worker_ctx = {}


def _worker_dies_with_parent():
    """
    Pool initializer: Linux prctl(PR_SET_PDEATHSIG, SIGTERM), so a worker ends
    when the process that forked the pool does. Without it a backtest whose
    owner is SIGKILLed (the OOM killer, `kill -9` of a hyperopt trial or of a
    TuningGate reference child) leaves its workers reparented to PID 1 and
    fitting until their block completes - hours for a deep CatBoost
    configuration, on cores and memory the next trial then competes for -
    and nothing can find them any more (HyperoptRunner.kill_tree walks the
    parent chain). SIGTERM is the default-terminate signal here; the tuners'
    own handler (HyperoptRunner._exit_on_sigterm) resets a pool worker to
    SIG_DFL first, so the worker dies without running Python in a C callback.
    Best effort: silently a no-op where prctl is unavailable.
    """
    try:
        import ctypes
        import signal as _signal
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, _signal.SIGTERM)  # 1 = PR_SET_PDEATHSIG
    except (OSError, AttributeError):
        pass
    # One BLAS/OpenMP thread per worker: the pool already uses every core, and
    # a numpy-heavy model (the market rows' HMM, src/MarketModels.py) in
    # fifteen workers each spinning sixteen OpenBLAS threads put the load
    # average at 230 and the backtest at a crawl (30 Sept 2026). The tuners
    # pin the same limit through the environment before numpy loads; this
    # covers every other owner of a pool (TrainMetaLearner, the controls).
    # XGBoost keeps its own explicit thread setting.
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=1)
    except Exception:
        pass


def _payout_game(game):
    """
    "pick3" or "keno" when the game argument names that game - the exact
    name, a folder of it (a control history under .../pick3/synthetic-seed1)
    or a label that carries it - else None: the two games whose profit is
    written from here by name (Joker+ is recognised by Helpers.is_jokerplus).
    Helpers.game_of is the one reader of a game out of a name or a path, so
    "vikinglotto" is never "lotto" and a market week game never its market.
    """
    found = helpers.game_of(game) if game else None
    return found if found in ("pick3", "keno") else None


def _positional_hits(prediction, actual, game):
    """
    Hit count of one positional-game ticket in the game's own currency.
    Joker+ pays on the LEADING and TRAILING runs of consecutive matching
    digits (Helpers.jokerplus_runs), so its hits are L + R (6 for a full
    match) - a set intersection would count a digit drawn in another slot
    as a hit, which the game never pays. Pick3 keeps the historical set
    count every existing hits_avg/modelScores entry was measured with.
    Returns (hits, matching_numbers): for Joker+ the matched digit VALUES of
    the two runs in drawn order (informational, like
    Helpers.find_best_matching_prediction), duplicates kept.
    """
    if helpers.is_jokerplus(game):
        digits = [int(d) for d in prediction]
        real = [int(d) for d in actual]
        left, right = helpers.jokerplus_runs(digits, real)
        n = min(len(digits), len(real))
        matched = real[:left] + (real[n - right:] if right else [])
        return left + right, matched
    if helpers.is_market_game(game):
        # a market game pays on the bin in the right instrument's slot: exact
        # slot hits, never a set intersection (a bin is not a number)
        pairs = list(zip([int(d) for d in prediction], [int(d) for d in actual]))
        matched = [a for p, a in pairs if p == a]
        return len(matched), matched
    return Metrics.count_hits(prediction, actual), Metrics.matching_numbers(prediction, actual)


def _positional_baseline_tickets(train_mains, min_number, max_number, draw_size):
    """
    Baseline tickets for a positional game (Pick3, Joker+ -
    Helpers.is_positional_game), in DRAWN ORDER with duplicates allowed. The
    shared Baselines class builds set-style tickets - random_ticket samples
    without replacement and sorts, column_frequency_ticket dedupes across
    columns and back-fills from the pooled ranking - which for a positional
    game both shifts digits out of their slot and can never express a
    repeated digit (Joker+ repeats a digit in 86% of its draws, Pick3 in
    28%), so every straight/run payout they were scored on was against a
    scrambled ticket. Same three baseline names, positional semantics:
      random:           one uniform digit per slot, sampled WITH replacement
                        (the game's own drawing mechanism);
      global_frequency: the draw_size most frequent digits over every main
                        column, most frequent first - the pooled ranking in
                        rank order rather than sorted, so slot 1 carries the
                        strongest pooled digit;
      column_frequency: each slot's own most frequent digit (ties -> lowest),
                        kept even when another slot picked the same digit.
    train_mains holds the MAIN columns only (the caller slices the special
    column off) so Joker+'s zodiac codes 10/11 can never surface as digits.
    An empty history (backtest day 0) falls back to min_number per slot.
    """
    random_prediction = np.random.randint(min_number, max_number + 1, size=draw_size).astype(int).tolist()

    train_mains = np.asarray(train_mains)
    if train_mains.size == 0:
        fallback = [int(min_number)] * draw_size
        return random_prediction, fallback, fallback

    pooled = defaultdict(float)
    for draw in train_mains:
        for n in draw:
            pooled[int(n)] += 1
    # rank by count desc, then lowest digit, so ties are deterministic
    ranked = sorted(pooled, key=lambda n: (-pooled[n], n))
    global_frequency_prediction = ranked[:draw_size]
    # fewer distinct digits than slots (tiny history): pad with the top digit
    # rather than shorten the ticket, a positional ticket has a fixed width
    while len(global_frequency_prediction) < draw_size:
        global_frequency_prediction.append(ranked[0])

    # the served OrderStatistics Baseline row uses the same rule (25 Oct 2026)
    column_frequency_prediction = Baselines.positional_column_frequency_ticket(train_mains, draw_size)

    return random_prediction, global_frequency_prediction, column_frequency_prediction


def _backtest_single_day(i):
    """
    Runs every model + baseline for a single backtest day. Each day is fully
    independent (every model rebuilds itself from scratch using only data
    before `i`), so days can safely run in parallel across worker processes.
    """
    ctx = _worker_ctx
    data_loader_model = ctx["data_loader_model"]
    models = ctx["models"]
    numbers = ctx["numbers"]
    generate_subsets = ctx["generate_subsets"]
    skipLastColumns = ctx["skipLastColumns"]
    include_baselines = ctx["include_baselines"]
    game = ctx["game"]
    special_column_count = ctx["special_column_count"]
    collect_scores = ctx.get("collect_scores", False)

    # Positional games (Pick3, Joker+ - Helpers.is_positional_game): the draw
    # is an ordered digit sequence, so tickets stay in drawn order, every
    # model with a score_positions() gets its per-slot scores collected, and
    # the baselines are built positionally. Only recognised when the caller
    # passes the game name (TrainMetaLearner/HyperoptQuantum for the score
    # tables, the hyperopts' payout-game runs); game=None keeps the plain
    # set-style backtest every other caller expects.
    is_positional = helpers.is_positional_game(game)
    is_jokerplus = helpers.is_jokerplus(game)
    # Pick3's and Keno's profit are recognised with Helpers.game_of, like the
    # label ranges and the rest of the code (2027-01-02). Until then they
    # needed the argument to equal "pick3" or "keno" exactly, while the
    # positional handling and Joker+ above read the name inside a folder or a
    # label: a synthetic Pick3 history passed by its control folder got
    # positional tickets and no "_profit", so the tuning score lost its
    # tie-breaker and the month count read every draw as unscored, without a
    # message. The production callers pass the exact names, for which
    # game_of answers the same name: no stored figure moves.
    payout_game = _payout_game(game)

    total_rows = len(numbers)

    actual = list(map(int, numbers[i]))

    # Important:
    # skipRows tells each isolated model:
    # "ignore the last N rows, so prediction is made using data before row i"
    rows_to_skip = total_rows - i

    row = {
        "index": i,
        "actual": sorted(actual)
    }

    # The same drawn numbers in their original per-column order, for every
    # game. "actual" is sorted for set-style hit counting, which destroys the
    # slot identity a positional game (Pick3, Joker+) is actually paid out on
    # - the positional meta-learner (TrainMetaLearner's positional table)
    # labels "did digit d land in position p" from this. For Joker+ it is the
    # full 7-value row [d1..d6, zodiacCode]: the leading draw_size values are
    # the digit slots, the trailing value the special column. Purely
    # additive: everything that reads "actual" is untouched.
    row["actual_ordered"] = list(actual)

    # Phase 1 stacking meta-learner training data only. "actual" above is
    # sorted, which loses which drawn numbers were main vs special columns
    # (their ranges often overlap, e.g. Euromillions main 1-50 and star 1-12
    # both include values like 9) - these keep the original per-column order
    # (main columns first, special column(s) trailing, same convention as
    # skipLastColumns/specialColumnCount) so TrainMetaLearner.py can label
    # main and special training rows correctly.
    if special_column_count > 0:
        row["actual_main"] = actual[:-special_column_count]
        row["actual_special"] = actual[-special_column_count:]

    for model_name, model in models.items():
        try:
            # Reseed per (day, model) - not once per day shared across every
            # model - so each model's random draws depend only on the day and
            # its own name, not on which other models happen to be in the same
            # ensemble or what order dict iteration processes them in. Without
            # this, model X run alongside 10 other models gets genuinely
            # different results than model X run alone, since they'd all be
            # consuming from one shared, continuing RNG stream. crc32 (not
            # Python's built-in hash()) because str hashing is randomized per
            # process (PYTHONHASHSEED) unless this is used.
            model_seed = (i * 1_000_003 + zlib.crc32(model_name.encode())) % (2**32)
            np.random.seed(model_seed)
            random.seed(model_seed)

            # generate_subsets may be a flat list (same sizes for every model)
            # or a {model_name: [sizes]} dict for genuinely per-model subset
            # selection - e.g. each model's own Hyperopt-tuned use_N choice,
            # rather than diluting everyone down to whichever sizes the least
            # tuned model happens to want.
            model_subsets = generate_subsets.get(model_name, []) if isinstance(generate_subsets, dict) else generate_subsets

            predicted_numbers, subsets = helpers.run_model_with_special_column(
                model,
                generateSubsets=model_subsets,
                skipRows=rows_to_skip,
                skipLastColumns=skipLastColumns,
                specialColumnCount=special_column_count
            )

            predicted_numbers = list(map(int, predicted_numbers))

            # A positional ticket is kept in drawn order - sorting it would
            # scramble the very slots it is paid on (and the meta-learner
            # tables never read this key, so this is display-only either way).
            row[f"{model_name}_prediction"] = list(predicted_numbers) if is_positional else sorted(predicted_numbers)
            # Hits are scored per pool: a predicted main matching a star/
            # dream/viking value (whose smaller range sits inside the main
            # range) is not a hit - pooled counting inflated every hyperopt
            # hits_avg objective for the special-column games. Lotto passes
            # through whole (scc=0): its bonus comes from the same 1-45 drum
            # and a predicted main matching it IS a hit (5+bonus prize tier).
            # Joker+ (scc=1): the 7-value row is [d1..d6, zodiacCode] - the
            # digits score as leading/trailing runs (L + R, see
            # _positional_hits) and the sign is the special hit (0/1).
            if special_column_count > 0 and len(predicted_numbers) > len(actual) - special_column_count:
                pred_mains = predicted_numbers[:-special_column_count]
                pred_specials = predicted_numbers[-special_column_count:]
                actual_mains = actual[:-special_column_count]
                actual_specials = actual[-special_column_count:]
                if is_positional:
                    hits, matching = _positional_hits(pred_mains, actual_mains, game)
                else:
                    hits, matching = Metrics.count_hits(pred_mains, actual_mains), Metrics.matching_numbers(pred_mains, actual_mains)
                row[f"{model_name}_hits"] = hits
                row[f"{model_name}_special_hits"] = Metrics.count_hits(pred_specials, actual_specials)
                row[f"{model_name}_matching_numbers"] = matching
                row[f"{model_name}_special_matching_numbers"] = Metrics.matching_numbers(pred_specials, actual_specials)
            elif is_positional:
                # mains-only ticket (a model that returned no special value):
                # scored against the digit slots only, never the sign
                actual_mains = actual[:-special_column_count] if special_column_count > 0 else actual
                hits, matching = _positional_hits(predicted_numbers, actual_mains, game)
                row[f"{model_name}_hits"] = hits
                row[f"{model_name}_matching_numbers"] = matching
            else:
                row[f"{model_name}_hits"] = Metrics.count_hits(
                    predicted_numbers,
                    actual
                )
                row[f"{model_name}_matching_numbers"] = Metrics.matching_numbers(
                    predicted_numbers,
                    actual
                )

            if payout_game == "pick3":
                profit = helpers.pick3_ticket_profit(predicted_numbers, actual)
                if profit is not None:
                    row[f"{model_name}_profit"] = profit
            elif is_jokerplus:
                # One 1.50 EUR bet per row: the 7-int ticket [d1..d6, code]
                # against the 7-int actual - runs + sign (Helpers.
                # jokerplus_ticket_profit; a 6-digit ticket scores with the
                # sign unknown).
                profit = helpers.jokerplus_ticket_profit(predicted_numbers, actual)
                if profit is not None:
                    row[f"{model_name}_profit"] = profit

            if subsets:
                for subset_size, subset in subsets.items():
                    subset = list(map(int, subset))

                    if payout_game == "keno":
                        profit = helpers.keno_ticket_profit(subset, actual)
                        if profit is not None:
                            row[f"{model_name}_subset_{subset_size}_profit"] = profit

                    row[f"{model_name}_subset_{subset_size}"] = sorted(subset)
                    row[f"{model_name}_subset_{subset_size}_hits"] = Metrics.count_hits(
                        subset,
                        actual
                    )
                    row[f"{model_name}_subset_{subset_size}_matching_numbers"] = Metrics.matching_numbers(
                        subset,
                        actual
                    )

            # Phase 1 stacking meta-learner training data only - not used by
            # normal hyperopt/backtest runs (collect_scores defaults False).
            # Mirrors run_model_with_special_column's two-call convention: a
            # main-only call (drops the special column(s) via skipLastColumns)
            # and, for special-column games (euromillions/eurodreams/
            # vikinglotto), a second special-only call (Helpers.load_data
            # slices to just the trailing special column(s) whenever
            # specialColumnCount>0, requiring skipLastColumns=0 for that call
            # so they aren't dropped first). Passing both skipLastColumns>0
            # and specialColumnCount>0 in the same call - the previous
            # approach - collapses to special-only, silently discarding the
            # main numbers entirely.
            if collect_scores and hasattr(model, "score_numbers"):
                # The flat main-number score is skipped for a positional game:
                # its meta-learner trains on the per-slot "_position_scores"
                # (and, for Joker+, the "_special_scores" below) and never
                # reads a pooled "which digits appear at all" ranking - and
                # for Joker+ that pooled pass is by far the most expensive
                # call of the day (Markov's 2000 voted tickets each rebuild
                # the pair-scored joint over 4^6 six-digit combinations,
                # ~220s per day, versus a few seconds for everything else).
                if not is_positional:
                    main_scores = model.score_numbers(
                        skipRows=rows_to_skip,
                        skipLastColumns=special_column_count if special_column_count > 0 else skipLastColumns
                    )
                    row[f"{model_name}_scores"] = {int(n): float(s) for n, s in main_scores.items()}

                if special_column_count > 0:
                    special_scores = model.score_numbers(
                        skipRows=rows_to_skip,
                        skipLastColumns=0,
                        specialColumnCount=special_column_count
                    )
                    row[f"{model_name}_special_scores"] = {int(n): float(s) for n, s in special_scores.items()}

                # Positional (Pick3, Joker+) stacking: one {digit: score}
                # dict per drawn position - the signal the flat {number:
                # score} dict above pools away. Positional games only: every
                # other game is scored as a set, where slot identity is either
                # meaningless (Keno) or an artefact of sorting (Lotto). Same
                # skipRows/skipLastColumns as the main-scores call so it is
                # scored on exactly the history this day's run() saw - for
                # Joker+ that drops the zodiac column, leaving the 6 digit
                # slots (the sign's scores come from the special-only call
                # above). The "_position_scores" suffix is deliberate:
                # summarize()'s regexes only pick up _hits/_profit/_error, so
                # this can never be mistaken for a metric of some pseudo-model.
                if is_positional and hasattr(model, "score_positions"):
                    position_scores = model.score_positions(
                        skipRows=rows_to_skip,
                        skipLastColumns=special_column_count if special_column_count > 0 else skipLastColumns,
                        specialColumnCount=0
                    )
                    row[f"{model_name}_position_scores"] = [
                        {int(n): float(s) for n, s in scores.items()} for scores in position_scores
                    ]

        except Exception as e:
            row[f"{model_name}_error"] = str(e)

    # -------------------------
    # Baselines
    # -------------------------
    if include_baselines:
        # Own seed for the same reason models get their own above - otherwise
        # baselines would inherit whatever RNG state the last model in the
        # ensemble happened to leave behind.
        baseline_seed = (i * 1_000_003 + zlib.crc32(b"__baselines__")) % (2**32)
        np.random.seed(baseline_seed)
        random.seed(baseline_seed)

        train_numbers = numbers[:i]
        # Baselines bet MAIN tickets: len(actual) includes the special
        # column(s) on those games, and a 7-number baseline drawn from the
        # main range both overbets and gets scored against a pooled result -
        # inflating the baseline every model is compared to. Lotto keeps the
        # full 7 (bonus is main-pool, see above).
        draw_size = len(actual) - special_column_count
        actual_for_baselines = actual[:-special_column_count] if special_column_count > 0 else actual

        if is_positional:
            # Drawn-order tickets, duplicates allowed - see
            # _positional_baseline_tickets for why the shared set-style
            # Baselines can't be used here. Frequencies are counted over the
            # MAIN columns only: Joker+'s trailing zodiac codes (0..11) are
            # not digits and must never be ranked as one.
            train_mains = train_numbers[:, :-special_column_count] if special_column_count > 0 and len(train_numbers) else train_numbers
            random_prediction, global_frequency_prediction, column_frequency_prediction = _positional_baseline_tickets(
                train_mains, data_loader_model.min_number, data_loader_model.max_number, draw_size)
        else:
            random_prediction = Baselines.random_ticket(
                data_loader_model.min_number,
                data_loader_model.max_number,
                draw_size
            )

            global_frequency_prediction = Baselines.global_frequency_ticket(
                train_numbers,
                draw_size
            )

            # column_frequency builds one value per CSV column, so on special
            # games its trailing entries are special-column picks - keep the main
            # columns only, consistent with the main-pool scoring below.
            column_frequency_prediction = Baselines.column_frequency_ticket(
                train_numbers
            )[:draw_size]

        baseline_predictions = {
            "random": random_prediction,
            "global_frequency": global_frequency_prediction,
            "column_frequency": column_frequency_prediction,
        }

        for baseline_name, prediction in baseline_predictions.items():
            prediction = list(map(int, prediction))
            if is_positional:
                row[f"{baseline_name}_prediction"] = list(prediction)
                hits, matching = _positional_hits(prediction, actual_for_baselines, game)
                row[f"{baseline_name}_hits"] = hits
                row[f"{baseline_name}_matching_numbers"] = matching
            else:
                row[f"{baseline_name}_prediction"] = sorted(prediction)
                row[f"{baseline_name}_hits"] = Metrics.count_hits(prediction, actual_for_baselines)
                row[f"{baseline_name}_matching_numbers"] = Metrics.matching_numbers(prediction, actual_for_baselines)

            if payout_game == "pick3":
                profit = helpers.pick3_ticket_profit(prediction, actual)
                if profit is not None:
                    row[f"{baseline_name}_profit"] = profit
            elif is_jokerplus:
                # digits-only baseline ticket vs the 7-value actual: scored
                # with the sign unknown (no baseline picks a sign)
                profit = helpers.jokerplus_ticket_profit(prediction, actual)
                if profit is not None:
                    row[f"{baseline_name}_profit"] = profit

        # Keno-style playable subsets (5-10 numbers) for each baseline, so their
        # profit is comparable against the real models' subset profit instead
        # of only being scored on the full (non-playable) 20-number ticket.
        # Baselines aren't individually tuned like the real models, so if
        # generate_subsets is a per-model dict, just union every model's sizes.
        if payout_game == "keno":
            baseline_subset_sizes = (
                sorted(set().union(*generate_subsets.values())) if isinstance(generate_subsets, dict) and generate_subsets
                else (generate_subsets if isinstance(generate_subsets, list) else [])
            )

            for subset_size in baseline_subset_sizes:
                baseline_subsets = {
                    "random": Baselines.random_ticket(data_loader_model.min_number, data_loader_model.max_number, subset_size),
                    "global_frequency": Baselines.global_frequency_ticket(train_numbers, subset_size),
                    "column_frequency": Baselines.column_frequency_subset(train_numbers, subset_size),
                }

                for baseline_name, subset in baseline_subsets.items():
                    subset = list(map(int, subset))

                    profit = helpers.keno_ticket_profit(subset, actual)
                    if profit is not None:
                        row[f"{baseline_name}_subset_{subset_size}_profit"] = profit

                    row[f"{baseline_name}_subset_{subset_size}"] = sorted(subset)
                    row[f"{baseline_name}_subset_{subset_size}_hits"] = Metrics.count_hits(subset, actual)
                    row[f"{baseline_name}_subset_{subset_size}_matching_numbers"] = Metrics.matching_numbers(subset, actual)

    return row


def _print_progress(done, total, start_time, bar_width=30):
    fraction = done / total if total else 1.0
    filled = int(bar_width * fraction)
    bar = "#" * filled + "-" * (bar_width - filled)

    elapsed = time.time() - start_time
    per_item = elapsed / done if done else 0
    eta = per_item * (total - done)

    print(
        f"\r[{bar}] {done}/{total} ({fraction * 100:5.1f}%) "
        f"elapsed {elapsed:6.1f}s eta {eta:6.1f}s",
        end="",
        flush=True
    )

    if done >= total:
        print()


def _backtest_block(indices):
    """
    Runs a block of consecutive days sequentially on ONE worker and returns
    their rows. Days of a block share a boosting fit under a refit cadence
    (BoostingBase.setRefitEvery), so they must not be spread over workers -
    and Pool.imap with chunksize > 1 cannot be used for that: CPython then
    hands back a bare generator without the .next(timeout=) the wall-clock
    budget relies on. Mapping over explicit blocks keeps a real IMapIterator.
    """
    return [_backtest_single_day(i) for i in indices]


class BacktestTimeout(Exception):
    """Raised by Backtester.backtest when max_seconds is exceeded - the
    worker Pool has already been terminated when this propagates."""


class Backtester:
    def __init__(self, data_loader_model):
        """
        data_loader_model should be one model that can load the full numbers array.

        In your case, using Markov as data_loader_model is fine because it has:
            load_numbers(...)
        """
        self.data_loader_model = data_loader_model
        self.models = {}

    def add_model(self, name, model):
        """
        The model should expose:
            run(generateSubsets=[], skipRows=0, skipLastColumns=0)

        Expected return:
            predicted_numbers, subsets
        """
        self.models[name] = model

    def backtest(
        self,
        start_index=100,
        end_index=None,
        generate_subsets=None,
        skipRows=0,
        skipLastColumns=0,
        years_back=None,
        include_baselines=True,
        verbose=True,
        save_results_path=None,
        game=None,
        special_column_count=0,
        collect_scores=False
    , max_seconds=None, chunksize=1, num_workers=None, progress_callback=None):
        """
        game: "keno", "pick3" or "jokerplus" enables profit calculation (in
        euro) alongside hit counts, reusing the same payout tables as
        Helpers.calculate_profit. Other games have no payout model yet, so only
        hit/matching-number stats apply.

        For "keno", profit is only computed for subsets of 5-10 numbers (in
        generate_subsets) since that's the playable range with real payouts.
        For "pick3", profit is computed on the full (positionally-ordered)
        prediction, since Pick3 payouts depend on digit order. For
        "jokerplus" (special_column_count=1), profit is computed on the
        7-value row [d1..d6, zodiacCode] against the 7-value actual
        (Helpers.jokerplus_ticket_profit: leading/trailing runs + sign) and
        the row's "_hits" is L + R rather than a set count; a positional
        game's tickets are stored in drawn order and its baselines are built
        positionally (see _positional_baseline_tickets).

        generate_subsets can be either:
          - a flat list, e.g. [5, 6, 10] - every model in self.models gets
            asked for the same subset sizes.
          - a {model_name: [sizes]} dict - each model only gets asked for its
            own sizes (e.g. each model's individually Hyperopt-tuned use_N
            choice). A model missing from the dict gets no subsets at all.
            Baselines (random/global_frequency/column_frequency) aren't
            individually tuned, so they get the union of every model's sizes.

        special_column_count: for Euromillions (2 star columns), EuroDreams (1
        dream number), VikingLotto (1 super viking) - the trailing special
        column(s) have their own smaller range and must be modeled
        independently rather than mixed into the main numbers - see
        Helpers.run_model_with_special_column. When >0, skipLastColumns should
        be 0 so the special column(s) stay present in `numbers` for
        ground-truth comparison; each model's own run() is then internally
        split into a main-numbers call (skipLastColumns=special_column_count)
        and a specialColumnCount call, combined without merging/re-sorting them.

        collect_scores: when True, also calls each model's score_numbers(...)
        (Phase 1 stacking meta-learner) and stores the resulting {number:
        score} dict as row[f"{model_name}_scores"] (main numbers - not for
        a positional game, whose meta-learner reads the per-slot scores
        instead) and, for special-column games,
        row[f"{model_name}_special_scores"] (the special column(s), scored
        independently - see the split logic below). For a positional game
        (game="pick3"/"jokerplus") it additionally calls score_positions(...)
        on every model that has one and stores the resulting list of
        per-position {digit: score} dicts (drawn order, draw_size slots -
        Joker+'s zodiac column is not a slot, it lands in "_special_scores")
        as row[f"{model_name}_position_scores"], paired with the always-present
        row["actual_ordered"] label. Used only by TrainMetaLearner.py to
        build its training tables. Off by default so normal hyperopt/backtest
        runs (which never read this) pay no extra cost.
        """
        if generate_subsets is None:
            generate_subsets = []

        numbers, _, _ = self.data_loader_model.load_numbers(
            skipRows=skipRows,
            skipLastColumns=skipLastColumns,
            years_back=years_back
        )

        if len(numbers) == 0:
            return []

        total_rows = len(numbers)

        if end_index is None:
            end_index = total_rows

        total_iterations = max(0, end_index - start_index)
        start_time = time.time()

        if total_iterations == 0:
            return []

        # Each backtest day is independent (every model rebuilds itself from
        # scratch using only data before that day), so days run in parallel
        # across a process Pool. Set _worker_ctx as a module global *before*
        # constructing the Pool so forked workers inherit it via copy-on-write -
        # this avoids pickling model instances (several use
        # defaultdict(lambda: ...) attributes plain pickle can't serialize).
        global _worker_ctx
        _worker_ctx = {
            "data_loader_model": self.data_loader_model,
            "models": self.models,
            "numbers": numbers,
            "generate_subsets": generate_subsets,
            "skipLastColumns": skipLastColumns,
            "include_baselines": include_baselines,
            "game": game,
            "special_column_count": special_column_count,
            "collect_scores": collect_scores,
        }

        # num_workers/chunksize are tuning knobs: with a refit cadence of k
        # days (BoostingBase.setRefitEvery) blocks are cut on the fit slices
        # (skipRows multiples of k), so the days of a block share a single fit
        # on one worker, and fewer workers each get more
        # library threads (HyperoptBoost sizes both so workers x threads stays
        # within the machine). Defaults reproduce the historical behavior.
        workerCap = cpu_count() - 1 if num_workers is None else int(num_workers)
        num_workers = max(1, min(workerCap, total_iterations))
        chunksize = max(1, int(chunksize))
        results = []

        with Pool(processes=num_workers, initializer=_worker_dies_with_parent) as pool:
            # Wall-clock budget (hyperopt trials): a single pathological
            # hyperparameter combination (CatBoost depth 10 x 300 trees x
            # 50-draw windows) was measured at 12 hours for one 31-day
            # backtest, while the study median was minutes. The deadline is
            # enforced through the iterator's own timeout, so it fires even
            # while the first batch of days is still fitting (a plain check
            # between completed days would let a 15-worker batch run for
            # hours before the first result arrives); terminate() then kills
            # the in-flight workers.
            # Blocks are cut on the refit slices, not from start_index: BoostingBase fits skipRows (total_rows - i)
            # in slices ((m-1)k, mk], so a block starts where (total_rows - i) % k == 0 and its days share one fit
            # (the first block may be shorter than k). Cut from start_index, a window that is not a multiple of k
            # straddled a slice boundary in every block and fitted twice per block (the keno day table at 90/7,
            # 13 Oct 2026); at chunksize 1 nothing changes.
            blocks, current = [], []
            for i in range(start_index, end_index):
                if current and chunksize > 1 and (total_rows - i) % chunksize == 0:
                    blocks.append(current)
                    current = []
                current.append(i)
                if chunksize == 1:
                    blocks.append(current)
                    current = []
            if current:
                blocks.append(current)
            blockResults = pool.imap(_backtest_block, blocks)  # IMapIterator: .next(timeout=) works
            iteration = 0
            while True:
                remaining = None
                if max_seconds is not None:
                    remaining = max_seconds - (time.time() - start_time)
                    if remaining <= 0:
                        pool.terminate()
                        raise BacktestTimeout(
                            f"backtest exceeded {max_seconds:.0f}s after {iteration}/{total_iterations} days")
                try:
                    blockRows = blockResults.next(timeout=remaining) if remaining is not None else next(blockResults)
                except StopIteration:
                    break
                except multiprocessing.TimeoutError:
                    pool.terminate()
                    raise BacktestTimeout(
                        f"backtest exceeded {max_seconds:.0f}s after {iteration}/{total_iterations} days")

                for row in blockRows:
                    iteration += 1
                    results.append(row)

                    if verbose:
                        _print_progress(iteration, total_iterations, start_time)

                    # Streaming hook (hyperopt pruning): sees the days completed
                    # so far, in order; raising aborts the run - the pool is
                    # torn down first so no worker keeps fitting for a dead
                    # trial.
                    if progress_callback is not None:
                        try:
                            progress_callback(iteration, results)
                        except BaseException:
                            pool.terminate()
                            raise

        if save_results_path:
            self.save_results(results, save_results_path)

        return results

    # {model}_subset_{size}_hits / {model}_subset_{size}_profit
    _SUBSET_KEY_RE = re.compile(r"^(?P<model>.+)_subset_(?P<size>\d+)_(?P<metric>hits|profit)$")
    # {model}_hits / {model}_profit / {model}_error (also matches baselines: random_hits, etc.)
    _PLAIN_KEY_RE = re.compile(r"^(?P<model>.+)_(?P<metric>hits|profit|error)$")

    def summarize(self, results, detailed=False, include_distribution=False):
        """
        Groups everything by model instead of spreading model x subset-size
        combinations across dozens of flat top-level keys.

        By default (detailed=False) each model gets just the numbers needed to
        compare models at a glance:
          - "hits_avg" / "profit_total": combined across the model's main
            prediction and all its subsets.
          - "main": {"hits_avg", "profit_total"} for the model's main prediction.
          - "subsets": {size: {"hits_avg", "profit_total"}} per subset size.
          - "errors": only present if that model raised errors.

        detailed=True restores the fuller per-key stats (median/max/min/std/
        thresholds) nested under "hits"/"profit" instead of the two plain
        numbers above - use this when you actually need to dig into one
        specific model/subset rather than compare across all of them.
        include_distribution: only relevant with detailed=True - also emits the
        full per-value hit-count histogram, the single biggest source of bloat.
        """
        if not results:
            return {}

        summary = {"runs": len(results), "models": {}}

        def get_model(name):
            return summary["models"].setdefault(name, {})

        def int_values(key):
            return [row[key] for row in results if key in row and isinstance(row[key], int)]

        def num_values(key):
            return [row[key] for row in results if key in row and isinstance(row[key], (int, float))]

        def num_values_with_index(key):
            return [(row["index"], row[key]) for row in results if key in row and isinstance(row[key], (int, float))]

        all_keys = sorted({key for row in results for key in row.keys()})

        hit_avgs = {}
        profit_totals = {}
        profit_bet_counts = {}
        lucky_strikes = {}

        def record_lucky_strikes(model_name, indexed_values, subset_label):
            for day_index, value in indexed_values:
                if value >= Metrics.LUCKY_STRIKE_THRESHOLD:
                    lucky_strikes.setdefault(model_name, []).append({
                        "day_index": day_index,
                        "subset": subset_label,
                        "profit": value
                    })

        for key in all_keys:
            subset_match = self._SUBSET_KEY_RE.match(key)
            if subset_match:
                model_name = subset_match.group("model")
                size = subset_match.group("size")
                metric = subset_match.group("metric")
                model = get_model(model_name)
                subsets = model.setdefault("subsets", {}).setdefault(size, {})

                if metric == "hits":
                    values = int_values(key)
                    if values:
                        avg = float(np.mean(values))
                        subsets["hits"] = Metrics.summarize(values, include_distribution=include_distribution) if detailed else avg
                        hit_avgs.setdefault(model_name, []).append(avg)
                else:
                    indexed_values = num_values_with_index(key)
                    values = [v for _, v in indexed_values]
                    if values:
                        total = float(np.sum(values))
                        subsets["profit"] = Metrics.summarize_profit(values) if detailed else total
                        profit_totals[model_name] = profit_totals.get(model_name, 0) + total
                        profit_bet_counts[model_name] = profit_bet_counts.get(model_name, 0) + len(values)
                        record_lucky_strikes(model_name, indexed_values, size)
                continue

            plain_match = self._PLAIN_KEY_RE.match(key)
            if not plain_match:
                continue

            model_name = plain_match.group("model")
            metric = plain_match.group("metric")
            model = get_model(model_name)

            if metric == "hits":
                values = int_values(key)
                if values:
                    avg = float(np.mean(values))
                    model["main"] = model.get("main", {})
                    model["main"]["hits"] = Metrics.summarize(values, include_distribution=include_distribution) if detailed else avg
                    hit_avgs.setdefault(model_name, []).append(avg)
            elif metric == "profit":
                indexed_values = num_values_with_index(key)
                values = [v for _, v in indexed_values]
                if values:
                    total = float(np.sum(values))
                    model["main"] = model.get("main", {})
                    model["main"]["profit"] = Metrics.summarize_profit(values) if detailed else total
                    profit_totals[model_name] = profit_totals.get(model_name, 0) + total
                    profit_bet_counts[model_name] = profit_bet_counts.get(model_name, 0) + len(values)
                    record_lucky_strikes(model_name, indexed_values, "main")
            elif metric == "error":
                errors = [row[key] for row in results if key in row]
                model["errors"] = {
                    "count": len(errors),
                    "unique_errors": sorted(set(errors))[:10]
                }

        for model_name, model in summary["models"].items():
            avgs = hit_avgs.get(model_name)
            bet_count = profit_bet_counts.get(model_name)
            total_profit = profit_totals.get(model_name)
            strikes = lucky_strikes.get(model_name, [])
            # Insert hits_avg/profit_total first so they read before "main"/"subsets"/"errors"
            model_ordered = {
                "hits_avg": float(np.mean(avgs)) if avgs else None,
                "profit_total": total_profit,
                # Average profit per individual bet placed (one subset-size on
                # one day = one bet) - unlike profit_total, this stays directly
                # comparable across models even when they place different
                # numbers of bets (e.g. one model tuned to only bet subset
                # size 5, another betting all 6 sizes, or Pick3's single bet
                # vs Keno's several subset bets per day).
                "profit_per_bet": (total_profit / bet_count) if total_profit is not None and bet_count else None,
                # Count of individual bets that hit a rare jackpot-tier payout
                # (>= Metrics.LUCKY_STRIKE_THRESHOLD) - watch for this: a high
                # profit_total driven mostly by a couple of these is a very
                # different (much less trustworthy) result than the same
                # profit_total spread evenly across many modest wins. Also
                # useful for spotting models whose predictions barely move
                # across different hyperparameters (so many tuning trials
                # end up chasing/repeating the same lucky strike).
                "lucky_strikes": len(strikes)
            }
            if strikes:
                model_ordered["lucky_strike_details"] = sorted(strikes, key=lambda s: -s["profit"])[:10]
            model_ordered.update(model)
            summary["models"][model_name] = model_ordered

        return summary

    def save_results(self, results, path):
        folder = os.path.dirname(path)

        if folder and not os.path.exists(folder):
            os.makedirs(folder)

        with open(path, "w") as f:
            json.dump(results, f, indent=4)


if __name__ == "__main__":
    import os, json
    from art import text2art

    from Markov import Markov
    from MarkovMonteCarlo import MarkovMonteCarlo
    from MarkovBayesian import MarkovBayesian
    from MarkovBayesianEnhanched import MarkovBayesianEnhanced
    from PoissonMonteCarlo import PoissonMonteCarlo
    from PoissonMarkov import PoissonMarkov
    from LaplaceMonteCarlo import LaplaceMonteCarlo
    from HybridStatisticalModel import HybridStatisticalModel


    import numpy as np
    np.random.seed(42)


    ascii_art = text2art("Predictor Backtester")
    print(ascii_art)

    name = "keno"
    path = os.getcwd()
    repoRoot = os.path.abspath(os.path.join(path, os.pardir))
    dataPath = os.path.join(repoRoot, "test", "trainingData", name)

    # Load whatever HyperoptStatistics.py has tuned so far for this game, so
    # this demo reflects real tuned parameters instead of hardcoded guesses.
    # Falls back to the old hardcoded defaults for any key that isn't (yet)
    # present - e.g. a strategy that was never hyperopted for this game.
    bestParamsPath = os.path.join(repoRoot, f"bestParams_{name}.json")
    bestParams = {}
    if os.path.exists(bestParamsPath):
        try:
            with open(bestParamsPath, "r") as openfile:
                bestParams = json.load(openfile)
            print(f"Loaded tuned params from {bestParamsPath}")
        except Exception as e:
            print(f"Failed to load {bestParamsPath}, using defaults: ", e)

    # Bet the Keno subset sizes the game serves - the global use_<n> flags
    # Predictor.getKenoSubsetSizes reads and the tuners' keno_subsets_served
    # bets (HyperoptStatistics.py / HyperoptBoost.py). Older files still
    # carry stale per-model "<model>_use_<n>" masks from the pre-September-
    # 2026 tuners; nothing writes or reads them any more, so they are
    # ignored here too. A file serving no size falls back to all six.
    generateSubsets = [5, 6, 7, 8, 9, 10]
    if "keno" in name:
        generateSubsets = [size for size in (5, 6, 7, 8, 9, 10) if bestParams.get(f"use_{size}", True)] or [5, 6, 7, 8, 9, 10]

    # -------------------------
    # Markov
    # -------------------------
    # What a key the file does not hold falls back to: the one table Predictor.py and src/ModelFactory.py serve and the
    # tuner scores (decision 2026-12-23; until then this demo's own literals - a Poisson window of 500, order 2).
    if repoRoot not in sys.path:
        sys.path.append(repoRoot)
    from src.ModelFactory import with_defaults
    from PoissonMonteCarlo import window_from
    params = with_defaults(bestParams)
    markov = Markov()
    markov.setDataPath(dataPath)
    markov.setGameRange(1, 70)
    markov.setDrawSize(20)
    markov.setSoftMAxTemperature(params["markovSoftMaxTemperature"])
    markov.setAlpha(params["markovAlpha"])
    markov.setMinOccurrences(params["markovMinOccurences"])
    markov.setRecencyWeight(params["markovRecencyWeight"])
    markov.setRecencyMode(params["markovRecencyMode"])
    markov.setPairDecayFactor(params["markovPairDecayFactor"])
    markov.setSmoothingFactor(params["markovSmoothingFactor"])
    markov.setSubsetSelectionMode(params["markovSubsetSelectionMode"])
    markov.setBlendMode(params["markovBlendMode"])
    markov.setMarkovOrder(params["markovOrder"])
    markov.setTransitionMode(params["markovTransitionMode"])
    markov.setSortedPrediction(bestParams.get("markovSortedPrediction", True))
    markov.setUsePairScoring(bestParams.get("markovUsePairScoring", False))
    markov.setPairScoringWeight(params["markovPairScoringWeight"])

    # -------------------------
    # Markov Monte Carlo / voted-ticket Markov
    # -------------------------
    markov_mc_base = Markov()
    markov_mc_base.setDataPath(dataPath)
    markov_mc_base.setGameRange(1, 70)
    markov_mc_base.setDrawSize(20)
    markov_mc_base.setSoftMAxTemperature(params["markovMcSoftMaxTemperature"])
    markov_mc_base.setAlpha(params["markovMcAlpha"])
    markov_mc_base.setMinOccurrences(params["markovMcMinOccurences"])
    markov_mc_base.setRecencyWeight(params["markovMcRecencyWeight"])
    markov_mc_base.setRecencyMode(params["markovMcRecencyMode"])
    markov_mc_base.setPairDecayFactor(params["markovMcPairDecayFactor"])
    markov_mc_base.setSmoothingFactor(params["markovMcSmoothingFactor"])
    markov_mc_base.setSortedPrediction(bestParams.get("markovSortedPrediction", True))
    markov_mc_base.setMarkovOrder(params["markovMcOrder"])

    markov_mc = MarkovMonteCarlo(markov_mc_base)
    markov_mc.setNumOfSimulations(params["markovMcNumSimulations"])

    # -------------------------
    # Poisson Monte Carlo
    # -------------------------
    poisson = PoissonMonteCarlo()
    poisson.setDataPath(dataPath)
    poisson.setNumOfSimulations(params["poissonMonteCarloNumberOfSimulations"])
    poisson.setRecentDraws(window_from(params))
    poisson.setWeightFactor(params["poissonMonteCarloWeightFactor"])
    poisson.setSortedPrediction(bestParams.get("markovSortedPrediction", True))

    # -------------------------
    # Laplace Monte Carlo
    # -------------------------
    laplace = LaplaceMonteCarlo()
    laplace.setDataPath(dataPath)
    laplace.setNumOfSimulations(params["laplaceMonteCarloNumberOfSimulations"])
    laplace.setRecentDraws(500)
    laplace.setSortedPrediction(bestParams.get("markovSortedPrediction", True))

    # -------------------------
    # Markov Bayesian
    # -------------------------
    markov_bayesian = MarkovBayesian()
    markov_bayesian.setDataPath(dataPath)
    markov_bayesian.setSoftMAxTemperature(params["markovBayesianSoftMaxTemperature"])
    markov_bayesian.setAlpha(params["markovBayesianAlpha"])
    markov_bayesian.setMinOccurrences(params["markovBayesianMinOccurences"])
    markov_bayesian.setSortedPrediction(bestParams.get("markovSortedPrediction", True))

    # -------------------------
    # Markov Bayesian Enhanced
    # -------------------------
    markov_bayesian_enhanced = MarkovBayesianEnhanced()
    markov_bayesian_enhanced.setDataPath(dataPath)
    markov_bayesian_enhanced.setSoftMAxTemperature(params["markovBayesianEnhancedSoftMaxTemperature"])
    markov_bayesian_enhanced.setAlpha(params["markovBayesianEnhancedAlpha"])
    markov_bayesian_enhanced.setMinOccurrences(params["markovBayesianEnhancedMinOccurences"])
    markov_bayesian_enhanced.setSortedPrediction(bestParams.get("markovSortedPrediction", True))

    # -------------------------
    # Poisson-Markov (blended)
    # -------------------------
    poisson_markov = PoissonMarkov()
    poisson_markov.setDataPath(dataPath)
    poissonMarkovWeight = params["poissonMarkovWeight"]
    poisson_markov.setWeights(poisson_weight=poissonMarkovWeight, markov_weight=1 - poissonMarkovWeight)
    poisson_markov.setNumberOfSimulations(params["poissonMarkovNumberOfSimulations"])
    poisson_markov.setSortedPrediction(bestParams.get("markovSortedPrediction", True))

    # -------------------------
    # Hybrid Statistical Model
    # -------------------------
    hybrid = HybridStatisticalModel()
    hybrid.setDataPath(dataPath)
    hybrid.setSoftMaxTemperature(params["hybridStatisticalModelSoftMaxTemperature"])
    hybrid.setAlpha(params["hybridStatisticalModelAlpha"])
    hybrid.setMinOccurrences(params["hybridStatisticalModelMinOcurrences"])
    hybrid.setNumberOfSimulations(params["hybridStatisticalModelNumberOfSimulations"])
    hybrid.setSortedPrediction(bestParams.get("markovSortedPrediction", True))

    # -------------------------
    # Backtester
    # -------------------------
    backtester = Backtester(markov)

    backtester.add_model("markov", markov)
    backtester.add_model("markov_mc", markov_mc)
    backtester.add_model("markov_bayesian", markov_bayesian)
    backtester.add_model("markov_bayesian_enhanced", markov_bayesian_enhanced)
    backtester.add_model("poisson_mc", poisson)
    backtester.add_model("poisson_markov", poisson_markov)
    backtester.add_model("laplace_mc", laplace)
    backtester.add_model("hybrid_statistical", hybrid)

    # Backtest only the last ~60 draws (Keno has one draw/day, so 500+ draws
    # of history are available for every prediction well before that window)
    total_rows = len(markov.load_numbers()[0])
    start_index = max(500, total_rows - 60)

    results = backtester.backtest(
        start_index=start_index,
        end_index=total_rows,
        skipLastColumns=0,
        generate_subsets=generateSubsets,
        include_baselines=True,
        verbose=True,
        game=name,
        save_results_path=os.path.join(
            os.path.abspath(os.path.join(path, os.pardir)),
            "test",
            "backtestResults",
            f"{name}_global_backtest.json"
        )
    )

    summary = backtester.summarize(results)

    print(json.dumps(summary, indent=4))