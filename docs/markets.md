# Markets: crypto and shares

The crypto and shares track runs the lottery predictor's models on market prices: each trading day (and each week and calendar month) is turned into a lottery-shaped draw, every model row predicts it, and the predictions are settled against the real returns and booked as paper money. It is a predictor with tracked, scored predictions, not a trading bot: every figure is paper money, nothing places an order, and nothing here is financial advice. This page covers the data and the store, the six market games, settlement, the market-specific models, the paper books, the week and month games, the guarded week, the paper trader, the crypto order book, and what the market pages and the admin workbench show.

## The research question

Do the principles that fail to find structure in a fair lottery find any in market prices? The same statistical, deep-learning, boosting and quantum model families, the same walk-forward evaluation and the same negative controls are applied. The bar is the efficient-market prior: accuracy above chance is read as predictability only after the controls and a proper score (see [research](research.md)).

## The six games

| Game | Draw | Instruments | Run |
| --- | --- | --- | --- |
| `crypto` | one per UTC day | BTC, ETH, BNB, XRP, SOL (USDT, Binance) | daily |
| `shares` | one per Euronext session | SHELL, INGA, ABI, KBC, UCB (EUR) | Monday to Friday |
| `cryptoweek` | one per ISO week | the crypto instruments | with `crypto` |
| `sharesweek` | one per ISO week | the shares instruments | with `shares` |
| `cryptomonth` | one per calendar month | the crypto instruments | with `crypto` |
| `sharesmonth` | one per calendar month | the shares instruments | with `shares` |

- A game is positional: an instrument is a slot, a return bin (0-9) is the digit. All six games have five slots.
- `Helpers.MARKET_GAMES` lists the six games; `Helpers.is_market_game` is the test the pipeline uses.
- The day and week games are registered in the tuners' `GAME_CONFIG` and as positional games, so `DataLoader`, `Backtester`, `ModelFactory`, the tuners, the meta-learners and `Predictor.py` run them like pick3 or Joker+ (see [models](models.md)).
- A hit is the bin in the right instrument's slot, never a set intersection.
- The universe is fixed in the `instruments` table and is not re-selected, so no survivorship or look-ahead enters the results.

## Data sources

| Source | Used for |
| --- | --- |
| `binance` | crypto daily bars (`/api/v3/klines`, keyless, 1,000 per page, the running day's candle skipped until it closes), and the 1h and 1m bars of the order book |
| `euronext` | the shares' end-of-day download: about two years (730 days) per answer; today's row is kept only after 18:00 Brussels |
| `yahoo` | the one-time back-build of the shares' older history from the Yahoo listing (SHELL.AS, INGA.AS, ABI.BR, KBC.BR, UCB.BR), the shares' hourly bars and dividends, and the shares' live quote in the web app |
| `nasdaq`, `alphavantage` | implemented alternates, not in use; Alpha Vantage reads its key from the `ALPHAVANTAGE_KEY` environment variable |

- A source is operational, not identity: `--set-source` moves an instrument to another source without touching its slot.
- A source change clears the instrument's stored bars, because price bases differ between sources and cannot be spliced.
- A source symbol with an exchange suffix is refused for a USD or USDT instrument.

## The store

Everything lives in `data/markets.sqlite3` (`src/MarketData.py`). The file is gitignored; the tracked record is the text exports (see *Settlement and exports*).

| Table | Content |
| --- | --- |
| `meta` | store-level keys |
| `instruments` | the universe: market, slot, symbol, source, currency, active flag; the week and month games' instruments are rows of their own that read their bars through the base market's instrument |
| `bars` | daily open, high, low, close per instrument |
| `intraday_bars` | Binance 1h and 1m bars for the crypto order book, and the shares' 1h bars from Yahoo for the paper trader |
| `dividends` | per share and ex-date: the gross amount per share, the currency, the source, and whether the payment is already taken out of the older prices (`in_prices`) |
| `game_days` | per game day and slot: return, bin and the edges the bin was cut with |
| `predictions`, `results` | every model's settled calls: predicted and actual bin, the three hits, the P&L |
| `ticket_published` | when a card was first seen published (order book) |
| `model_performance` | created, not written by any code |

- `install_universe` adds missing instruments and never changes a row; an entry whose slot is held by another symbol is reported as a conflict.
- Week-game and month-game instruments are never fetched.

## Fetching and checks

`FetchMarkets.py` is the command for the data layer. It takes no `process.lock`.

| Flag | Effect |
| --- | --- |
| `--init` | create the store and install the universe |
| `--update [--market M]` | fetch new bars |
| `--refetch-all` | with `--update`: refetch every instrument's full history (the manual repair) |
| `--check` | integrity report |
| `--status` | what is stored per instrument |
| `--set-source MARKET:SYMBOL SOURCE[:SOURCE_SYMBOL]` | move an instrument to another source |
| `--back-build` | join the older history (from 2016-01-01) onto the stored bars, once |
| `--db PATH` | another store |

How an update works:

- As-traded sources (Binance) refetch the newest 3 days.
- Adjusted sources (`nasdaq`, `yahoo`, `euronext`) serve history on the share basis of the day of the call, so their whole answer is refetched and rewritten in place.
- For a window source (`euronext`) the seam between the new window and the older stored bars is compared over 5 bars; a uniform factor beyond 0.05% rescales the older bars, so no log return moves.
- A uniform rescale of overlapping bars (at least 3 bars, agreeing within 1%, at least 5% from 1) is logged as `HISTORY RESCALED`; the older bars are put on the new basis when the full answer has at least 250 bars.
- `--back-build` is refused on an empty store or when the join factors disagree by more than 0.5%.
- No exception escapes the per-instrument update; a failing source leaves that instrument a day short.

Dividends of the shares (`MarketData.update_dividends`, at the end of every shares update):

- The share bars are price-only: neither Yahoo's close nor Euronext's adjusted download takes an ordinary dividend out of the older prices. The dividends are stored next to the bars.
- They come from the daily chart of the share's Yahoo listing: the whole history the first time, then the last 400 days, and always back to 28 December 2026.
- Euronext does take a special payment out of its older prices. Such a payment is recognised by comparing the two sources across the ex-date, marked `in_prices` and not credited a second time.
- A stored amount is replaced only when the source differs by more than 10%, because Yahoo converts Shell's dollar dividend at the rate of the day it is asked. An ex-date that moves by at most 10 days is not counted twice. A dividend in another currency than the share's is refused.
- A failed read is logged, keeps what is stored and never fails the run.
- Not checked: whether Yahoo lists an ex-date on that day's own evening. If it is later, the trader's stop can read the ex-dividend drop as a fall that evening.

What `--check` counts per instrument:

- Gaps: any missing calendar day for crypto; for shares any weekday on which Euronext was open (`MarketGame.EURONEXT_CLOSED`). An unannounced closure of the exchange reads as a gap of every share.
- The daily refresh watches the same thing: a day that one instrument has no bar for is left out for all of them, and the next day's return covers both. The run logs one `WARNING` line that names the day and the instrument.
- Bad prices: non-positive or inverted.
- Jumps: a close-to-close log move beyond 0.35 (the detector of a split seam that slipped through).
- Staleness: days since the newest bar.

In normal operation nothing fetches by hand: each predictor run refreshes its market first (see *The daily runs*). `python3 -m src.MarketData` is the self-check (no network).

## How a day becomes a draw

`src/MarketGame.py` cuts the game from the bars.

- Returns are log returns on aligned days only: dates where every active instrument has a bar. They are price returns, not total returns: a share's drop on its ex-dividend day counts as a fall.
- Each instrument's return is cut into ten quantile bins (`K_BINS`). The edges are the quantiles of that instrument's returns strictly before the day, on an expanding window of at least 250 returns (`MIN_HISTORY`), so a day never leaks into its own label and the past never changes when a day is added.
- The bins are equally likely over the history each day is cut from, not within every stretch of it: volatility drifts, so a calm period over-fills the middle bins and a wild one the outer bins. The chance levels (10% exact, 28% adjacent, 50% direction) are the design target, not the level to beat; a row that keeps naming an over-filled bin beats 10% without skill. A row's rates are therefore read against a line of its own (see *Settlement and exports*).
- The draw is the vector of bins across the instruments, written to `data/trainingData/<game>/<game>-gamedata-NL-<year>.csv` in the lottery file shape (`Datum;Nummer 1;..`, newest first).
- The aligned log returns are written next to it as `<game>-returns.tsv` (every aligned day including the warm-up, oldest first); the market rows model this file. It is not a `.csv` because every `.csv` in a game folder is read as draws.
- Each day's edges are stored in `game_days`: a predicted bin only means something with the edges it was cut from.
- A predicted bin becomes a price through its representative return: the bin's midpoint, and for an open-ended bin the edge moved out by half the neighbouring bin's width.
- A refresh that moves a game's first day warns that `Predictor.py -r` rebuilds the stored days.

The Euronext calendar is computed by rule: sessions 09:00-17:30 Brussels, half days to 14:00 on 24 and 31 December, closed on 1 January, Good Friday, Easter Monday, 1 May, 25 and 26 December.

## The week games

`cryptoweek` and `sharesweek` have one draw per ISO week: the week's log return per instrument (the sum of its aligned daily returns), cut into ten quantile bins of the instrument's own past weeks, with at least 100 weeks before the first can be binned (`MIN_WEEK_HISTORY`). The draw is dated on the week's last aligned day.

- A longer horizon is a second game rather than a rolling five-day return, because every row predicts the next draw after the newest one.
- A crypto week is complete when a later ISO week has started (Monday 00:00 UTC). A shares week is complete from Saturday.
- The newest week is cut only once its last bar is in the store (`week_closed_by`: Sunday's bar for crypto; Friday's, or the last weekday before a closure, for shares). A lagging source costs a day, not a wrongly dated week.
- The week games are games like the others: every row runs on them, a new draw arrives once a week, they have day files and they are settled and exported like a market.
- GARCH, the Regime HMM rows and the RL Position Model run on the weekly returns with the same kind of knobs as on the daily games.

When the week ticket is made:

- `cryptoweek`: the run of Monday 00:05 UTC cuts the finished week and makes the ticket for the week that has just started. The weekly book's entry limit is the end of the week's first UTC day, so the ticket counts as followable.
- `sharesweek`: the shares job runs Monday to Friday at 18:05 Brussels. On Friday the week is not yet complete (that is from Saturday), so the finished week is cut by the next run, Monday 18:05. The ticket for a week is therefore made on that week's Monday evening, after the Monday 09:00 open at which the weekly open-to-close book buys. Consequences: the followed-plan record never marks a shares week as live (the live test is ticket time before Monday 09:00 Brussels), and the guard has no current week between Friday's run and Monday evening. A run at the weekend (a caught-up Friday run or a hand run) is the only way the ticket exists before Monday's open.

## The month games

`cryptomonth` and `sharesmonth` have one draw per calendar month: the month's log return per instrument (the sum of its aligned daily returns), cut into ten quantile bins of the instrument's own past months, with at least 24 months before the first can be binned (`MIN_MONTH_HISTORY`). The draw is dated on the month's last aligned day. They are the paper trader's third input (see *The paper trader*).

- A month is cut by the first run after its last close (`month_closed_by`): crypto's at 00:05 UTC on the 1st, the shares' on the evening of the month's last Euronext session. The shares' month ticket is therefore up before the next month's first open.
- The history is short: through November 2026, 52 crypto months and 107 share months can be binned (crypto's joint history starts in August 2020).
- The rows of the day games run on them, without the meta-learners and the quantum rows, which are not trained on month games. The deep-learning rows need 4 to 30 draws of input and the Regime HMM rows read the returns alone, so both also give a ticket on the crypto months. With so few draws a deep-learning row has few or no windows to be checked on ([models](models.md)).
- The month games are settled and exported like every market game. They are in no control and no scheduled tuning. By hand they can be backtested (Backtests) and tuned (Hyperopts, the statistics tuner), and Parameters lists them ([tuning](tuning.md), *The month games*); the other admin pages do not list them.
- The ranking of a month's draw is read on the 1st of that month (`rankhistory.js`).

## The daily runs

Two scheduled predictor jobs carry the markets (`jobs.js`; the schedule itself is on [operations](operations.md)):

- `Predictor.py -a true -g crypto,cryptoweek,cryptomonth`, daily at 00:05 UTC.
- `Predictor.py -a true -g shares,sharesweek,sharesmonth`, Monday to Friday at 18:05 Brussels, after the Euronext close, so the shares card is up the evening before the session it is for.

For a market game `Predictor.py` does what it does for a lottery game, with three differences:

- Where a lottery downloads its CSV, a market calls `MarketGame.daily_refresh`: install the universe, fetch new bars (crypto also its 1h bars), re-cut the bins and rewrite the yearly files. A source that does not answer leaves the history a day short and the run predicts from what is on disk.
- Each ticket is stamped with `madeAt` in its day file (`stampTicket`).
- After the performance report, `MarketSettle.settle_and_export` settles and exports each market game. A failure there costs the pages a day, never the predictions.

On its first run for a new market game `Predictor.py` back-builds 31 draws (31 weeks for a week game): the statistical, boosting and meta rows for every day, the deep-learning rows for the newest day only.

`MarketsDaily.py` is the hand-run refresh and settlement. It takes `process.lock`.

| Flag | Effect |
| --- | --- |
| `--market` | any of the six games; default both markets, then the week games, then the month games |
| `--no-fetch` | do not contact the sources; cut from the stored bars |
| `--settle` | also settle every stored day and rewrite `data/markets/<game>.json` and the results CSVs |
| `--db`, `--root` | another store or checkout |

## Settlement and exports

`src/MarketSettle.py` settles every stored day file (`data/database/<game>/<Y-M-D>.json`) against the real returns.

Per model and instrument a settled call carries:

- Exact hit: the predicted bin is the actual bin (10% by design).
- Adjacent hit: within one bin (28% by design).
- Direction hit: the sign of the predicted bin's representative return against the real return (50% by design).
- The return-unit P&L of the fixed rule: long when the call is up, the real return minus a 0.1% fee (`FEE`). This scores calls, not money, is the same for every market and holds no dividends.

The line a row's rates are read against is what always naming each instrument's most frequent bin so far scored on the row's own days (counts over the game days before each day, ties to the lowest bin). A rate is marked above its line only beyond a one-sided 5% binomial margin and with at least 10 settled days. The instruments of one day move together, so the margin is a minimum, not a test. The export carries the line per row (`chance_exact`, `chance_adjacent`, `chance_direction`), per day (`daily[].chance_exact`) and its terms (`chance_line`).

A call is up when its bin is in the upper half (5-9). A sized row (the RL Position Model) is up when its size is above zero and scales the position by its size (`position_of`).

Exports:

- `data/markets/<game>/results-<year>.csv`, the tracked text record, with columns `date;model;symbol;predicted_bin;actual_bin;return;hit_exact;hit_adjacent;hit_direction;pnl;pnl_cash`. `pnl_cash` includes the dividends the books credit; `return` and `pnl` do not.
- `data/markets/<game>.json`, what the pages read: instruments, per-model rates and money, the best model, the `trading` block (stake, costs, rules, the books, benchmarks, `followed`, `guarded`, `orders`), the next day's calls with `made_at`, the daily accuracy series and the newest 30 settled days in detail.
- `data/markets/<game>-regimes.json`, the Regime HMM rows' reading (written by the live run).

A model with fewer than 10 settled days (`MIN_RANK_DAYS`) ranks after the others and cannot be the best model or head a book.

## Money

| | Crypto | Shares |
| --- | --- | --- |
| Stake per position | 100 USDT | 1,000 EUR in whole shares (rounded down at the entry price) |
| Cost per leg | 0.1% | broker fee by order value plus 0.35% stock exchange tax |

- The shares' broker fee is tiered: 2.50 EUR up to 250, 5.00 up to 1,000, 7.50 up to 2,500, then 15.00 per started 10,000 (`BOLERO_TIERS`, `BOLERO_PER_10K`, `TOB`). At the stake this is about 0.85% a leg (`leg_rate`), so a daily round trip needs a move of about 1.7% to break even.
- A share position whose stake buys no whole share is not taken.
- Costs apply to every buy and every sell in every book (`MarketSettle.Costs`).
- The RL Position Model and its tuner price a position from its return at a rate; for shares that rate is `leg_rate`.
- The books export each position's move next to its money, because whole shares and fixed fees hide the move in the money.

Dividends of the shares count from the ex-date of 28 December 2026 on (`DIVIDENDS_FROM`):

- A long position held over an ex-date is credited the dividend after 30% withholding tax (`DIVIDEND_WITHHOLDING`). A paper short pays the gross amount.
- A share bought at the open of its ex-date gets nothing; one sold on the morning of its ex-date is still entitled.
- The rule is the same in every paper book, both benchmarks, the plan's ranking figure and followed record, the guarded week and the trader. The moves shown next to the money stay price moves.
- 30% is a simplification: tax withheld abroad, exemptions and refunds are not counted.
- Dividends before that date are stored and not credited, so the earlier records stay as they were shown. The model inputs, the bins and the RL Position Model's reward stay on price returns.

## Paper books

`MarketSettle.ledger` books every model's calls day by day under three rules, each with a market benchmark that buys everything under the same rule, stake and costs.

| Rule | Position | Benchmark |
| --- | --- | --- |
| Daily | every up call is a round trip: bought at the previous game day's close, sold at the day's close | every instrument bought every day |
| Hold | a position is kept while the calls stay up and sold at the close of the last up day: one cost pair per run, the stake compounds; an open position is valued at the newest close | everything bought on the first settled day and held to the last |
| Open to close | bought at the session's open, sold at its close; for a week or month game its first open to its last close | every instrument bought at the open every day |

- Open to close is exported for `shares`, `sharesweek` and `sharesmonth` only: it is the rule a reader of the shares page can follow. Crypto's UTC day opens at the previous close, so its open book would repeat the daily one.
- The daily book is the model's call scored on the daily candle, not what a reader could have made: for crypto it buys at the 00:00 UTC close, before the ticket of that day's run exists.
- Each rule has a long-and-short twin: a lower-half bin is a short (sold at the previous close and bought back at the close; kept while the call stays down; or sold at the open and bought back at the close), with the same stake and costs. Its two benchmarks are buying everything and selling everything. A sized row never shorts. Shorts are paper only: selling what one does not own needs a margin or derivatives account, and no card gives a short order.
- Headline books are taken among rows with at least 10 settled days.

## Following the plan

`MarketSettle.followed_plan` answers what doing exactly what the page suggested would have made.

- For every settled day it picks the row the plan would have followed, from the record as it stood before that day. `markets.js` (`pickPlan`, `pickWeek`, `pickByEdge`) picks the same way for the pages. The picks are computed again at every export.
- The plan's rule is open to close for the shares games and the daily round trip for the crypto games.
- The record books that row's money on the day under the same rule.
- A day is *live* only when its ticket was made before the plan's entry (`entry_instant`): the Euronext open of the day for shares; 09:00 Brussels of the first Euronext session after the previous game day for a shares week; the end of the week's first UTC day for a crypto week; the day's close for a crypto day.
- The ticket's time is the day file's `madeAt`, else the file's modification time.
- Days that are not live (back-built history, a late or missed run) are shown apart and left out of the live total.

### Which row the plan follows

The rule changes with the days, weeks and months that start on or after 28 December 2026 (`PLAN_RULE_FROM`, the same date in `markets.js`). It is a series break in the followed record.

| | Before | From 28 December 2026 |
| --- | --- | --- |
| Ranked on | the total of the row's book | the row's edge: its money per position minus the market's on the same instruments and days, costs included on both sides |
| Read over | the whole record | the last 60 settled days (weeks, months) of the game |
| Figure | the total | the mean edge minus three standard errors, a day being one observation |
| Needed | 10 positions (5 in a week or month game) | 10 settled days, and 10 positions (5) inside the window |
| Followed | the highest total; without a book the best exact rate | the highest figure, only when it is above zero |
| Otherwise | - | the plan waits: no row is followed and nothing is bought |

- The old total favours the row that trades least, since every position pays costs. The edge does not: both sides pay the same costs, a row that is always long has an edge of zero, and one that is never long has none.
- Three standard errors, because the best of about 30 rows is picked. In 300 simulated windows of 60 days with 29 rows without skill, the best row cleared the line in 297 at one standard error, 156 at two and 14 at three.
- The plan therefore waits on most days, and a row it does follow is still no proof of skill.
- A month is ruled by its first session: December 2026 keeps the old rule, January 2027 is the first month under the new one.
- A waiting day is a point without a row (`picked_by` is `wait`). A waiting plan has no `next_pick`.

### The plan against the market

- Buying everything under the same rule is shown as a fact with its own number of positions. It is not a comparison: the plan takes a fraction of those positions and pays a fraction of the costs.
- The comparison is on the same exposure: per day, as many positions as the plan took at that day's average instrument. The plan minus that is shown with one standard error and called *ahead* or *behind* only outside it, else *no difference*. Under two days there is no verdict.
- That one standard error only words the reading; the three above decide what is followed.

## The guarded week

The guard combines the week call with the daily calls (`MarketSettle.guarded_week`, exported as `trading.guarded` of the week games).

- The week call is the permission, the daily call the trigger: an instrument the week's followed row calls up is bought at the entry of the first day of the week whose daily call for it is up.
- It is held while the daily call does not turn flat or down. A day without a daily call keeps a held position and buys nothing.
- It is sold on the first day whose daily call is flat or down, bought again on the next up call, and sold at the week's end at the latest. When on that day depends on the week (`GUARD_ENTRY_SELL_FROM`, a series break):

  | Weeks | Shares | Crypto |
  | --- | --- | --- |
  | up to the week that ends 27 December 2026 | sold at that day's close | sold at that day's close |
  | from the week of 28 December 2026 | sold at that day's open; the week's end is still the last close | bought and sold at 09:00 Brussels time; the week's end is sold at 09:00 the morning after its last day |

  From that week on a day called flat or down is never held. The weeks before keep their money, and a newer week also carries what the close rule would have made.
- Consecutive held days are one position with one cost pair; a sized week row's size scales the stake.
- A daily call is *up* (upper-half bin, or size above zero), *flat* (the bin just below the middle, or a sized row at 0) or *down*.
- A guarded week is live only when the week ticket is live, every daily ticket of the week is live, no day is missing and every position is priced. A crypto week sold at the entry also needs the hourly bar of each buy and sale, and every daily ticket up before 09:00; without the bar a leg is booked at the close before its day and the week is not live.
- A week in which the week plan waits has no guarded positions. On a day the day plan waits there is no daily call: a held position is kept and nothing is bought.
- Weeks before the daily record exists carry the plain week (held to the week's end).
- `guarded_now` gives the current state per instrument (hold, sell, buy, out, with the reason); it has no answer while the running day's week is not the week of the newest week ticket.
- `GUARD_FORWARD_FROM` (`2026-10-19`) marks the first week booked forward; `GUARD_SHOWN_FROM` (`2026-10-26`) is the first week the week card's own record counts with the guard, the plain week before it. No user page shows either; the guard's whole book is on the admin workbench.

## The paper trader

`src/MarketTrader.py` holds one paper trader per instrument. It separates the holding period from the prediction interval: the day, week and month games are its inputs, and a position lasts as long as the rules say. Every daily run stores its decisions (see *The trader's record* below). It is what the Crypto and Stocks pages show.

What it reads for an instrument and a game day:

- The day call: the followed day row's call for that day (the row `followed_plan` picks from the record before the day), as up, flat or down.
- The week call: the followed week row's call for the week the day lies in. It is unknown while that week's ticket does not exist, which for the shares is every Monday (see *The week games*).
- The month call: the followed month row's call for the calendar month the day lies in.
- A call is missing when the followed row made none, or when that game's plan waits and follows no row.

The rules (`RULES`, per market):

| | Crypto | Shares |
| --- | --- | --- |
| Buy | the day call up 2 game days in a row, the week call up and the month call up | the same |
| Hold | while the week call and the month call are not both down | the same |
| Sell on the calls | the week call and the month call are both down | the same |
| Stop | 10% under the best close since the entry; a standing stop order, booked at the stop price (or at the 09:00 price when that is already past the raised stop) | 8% under the best close since the entry; read on the close, sold at the next decision |
| Take limit | built, off | built, off |
| Longest hold | 30 game days | 60 sessions |
| Shorts | yes, as the mirror of the above | no |
| Booked at | 09:00 Brussels time | 10:00 Brussels time |

- A day call against a position changes nothing, and neither does the week call or the month call alone: the stop answers a fast fall.
- A flat call breaks a run of up or down calls; a missing call leaves the runs as they are. Neither opens or closes a position. Nothing is opened on a day without a day call of its own, also when earlier up calls still count.
- A waiting plan stops buying and closes nothing. A buy needs a followed row with an up call in all three games. An open position then ends by its stop or its longest hold; the sale on the calls needs both the week and the month plan to follow a row.
- When several reasons to sell meet, the stop comes first, then the calls, then the longest hold.
- The stop follows the price: it is measured from the best close since the entry and is never moved back, except on an ex-dividend day. The decision of each morning carries where it stands.
- On crypto a new best close at 00:00 UTC raises the stop on the card, but the reader's order follows at 09:00. The hours before 09:00 are therefore read against the order placed the morning before. When the 09:00 price is already past the raised stop, the position is sold at that price. Until 28 December 2026 the raised stop was read and booked overnight.
- On an ex-dividend day from 28 December 2026 on, a held share's best close, its last close and the entry price of a fixed stop are lowered by the dividend's share of the price, so the drop alone never reaches the stop. A take limit is not adjusted.
- After a stop, a take or a longest-hold sale the day call has to persist anew.
- The shares never buy and sell on one day. Crypto does so only through a standing order.
- There is one decision per instrument and day, booked at the hour a reader looks at the card (`EXEC_HOURS`): the open of the hourly bar that starts then. Crypto's hourly bars are Binance's. The shares' are Yahoo's, fetched with every evening export (`refresh_share_hours`, two years back on the first fetch); the first minutes after the 09:00 open have the widest spreads, which is why the shares are booked an hour later.
- A share day without its hourly bar is booked at the day's open. A crypto day without it (the history before 12 October 2026) is booked at the close before the day, 00:00 UTC, which no reader could get; the replay marks those positions.
- Yahoo's hourly prices are as traded, not adjusted: after a split the hours before it are on the old basis until they are refetched. A special payment that Euronext took out of the older daily bars is taken out of the older hourly prices too, so both are on one basis.
- Money is the market's stake and costs (`MarketSettle.Costs`), one cost pair per position. An open position is valued at the newest close as if sold there.
- The rule values are chosen by hand and are not tuned on the record.

Two comparisons come with every result:

- Hold: every instrument bought on the trader's first day and kept.
- Against chance: the trader's own day, week and month calls moved to other days by one circular shift, the same for every instrument, and traded again under the same rules, stop and prices. Every possible shift is run (one fewer than the game days, at most 2,000), and the result is the mean and the share of shifts the trader beat, a tie counting half.

The share is shown only from 60 game days and 20 positions on (`RANDOM_MIN_DAYS`, `RANDOM_MIN_POSITIONS`). Below either the record is *too short to read against chance*: a few shifts of a few positions put a trader without skill at an extreme too often. The raw share stays in the record (`random_beaten_raw`). The dividends count in both comparisons.

### The trader's record

`trader_export` runs in every market export (`settle_and_export`), for a market and for its week and month games, and writes the tracked file `data/markets/<market>-trader.json`.

- The file holds the rules, the positions and totals since the trader's first day, the comparisons, and every stored decision: instrument, day, action (`buy`, `short`, `sell`, `cover`, `hold` or `wait`), reason, the three calls, where a held position's stop stands, and when it was made.
- The trader's first day is the first day a decision was stored for. It starts there without a position; the calls before that day still count towards a signal that has persisted.
- The decision for the day the card is for can change until the booking hour of that day and stands after it. The market's own export runs before its week and month games' tickets exist, so their exports, a moment later, complete it.
- A position is live when the decisions that opened and closed it were stored before the booking hour of their days. A sale by the crypto stop or by a take limit needs no decision: it is a standing order.
- A stored order that the replay of the record no longer makes (a rebuilt history, changed rules) is listed under `diverged`.
- `waits` says for the day, week and month plan whether it follows no row for the card's day because no book is ahead of the market. A ticket that does not exist yet is not counted as waiting.
- `random_reference` states the method, the minimums and the number of shifts. A record written before the shifts existed shows no figure against chance.
- For the shares `dividends` holds the terms, and a position the gross dividend per share it received.
- `series` holds, for every day since the first, what the long positions are worth at that day's close (a sold position its money from its sale on, a held one as if sold at that close) and what holding is worth there; a day without a close keeps the close before it. The page's charts read it (schema 2).
- The totals come twice: every position, and the long positions only. No card gives a short order, so the long positions are what a reader can follow.

### The trader's card

The Crypto and Stocks pages open with the card "Trader" (`api.js`, `traderView`; `web/src/components/TraderCard.tsx`). It is made for a reader who looks once a morning, between the night's run and the booking hour.

- One row per instrument, with two instruction columns: "If you do not have it" and "If you have it".
- Buy: a market order around the booking hour; on crypto followed by a stop-market sell order under the buy price.
- Hold: with where the stop stands that morning and, while the week or month plan waits, the longest hold with the days held so far. On crypto the reader moves the standing stop order there; on shares the stop is read on the close and the sale follows the next morning, so there is no order to place.
- Sell: a market order around the booking hour, with the reason: the week and month predictions both against it, the stop, or the longest hold.
- Don't buy: with what the buy rule still waits for. While a plan waits this reads "no day, week or month model is ahead of the market" (the plans it concerns), and a "Waiting." line under the table says so once. A position the trader already holds is not offered to a reader who did not buy on its day: a later buy is not in the record.
- Long positions only: a short of the paper record shows as no position.
- Beside each row the day, week and month predictions, the trader's buy price and day, a live quote and the move since the buy.
- Under the table the long positions' record in labelled lines: the money and the count, holding every instrument from the first day, and the record against chance, or that it is too short for that. A "How to read this" fold lists the rules with the market's own values.
- The card's head says which day the instructions are for and whether the record has traded already. After that day, until the next run, it says "last instructions".
- Without a trader record the card says that the first instructions come with the next run.

### The replay

`python3 -m src.MarketTrader --replay <crypto|shares> --db <store> --root <checkout> [--grid]` prints what the trader would have done over the stored record; it opens the store read-only and writes nothing. `--grid` prints the same record under other rule values.

### Changing the rules

The Crypto and Stocks workbench have a card *Trader rules* (`traderRules.js`, `web/src/pages/admin/workbench/TraderRulesCard.tsx`) with the rules in force, a form and two actions. There is no tuner for the rules: the record is too short to choose from.

| Rule | Values |
|---|---|
| Up days before a buy (`persist`) | 1 to 10 |
| Stop (`stop`) | 1% to 50%, or off |
| Stop follows the price (`trail`) | yes, or fixed at the buy price |
| Sell limit (`take`) | 1% to 100%, or off |
| Longest hold (`longest`) | 1 to 365 game days |

Whether a market has shorts and whether its stop is a standing order are not rules to set: they say how the market is booked.

- **Replay with these rules** runs `python3 -m src.MarketTrader --try <market> --rules ...` on the server: the trader's record under the form's values for every day since its first, beside the record as it is served. It reads only, takes a second or two and stores nothing. The table shows the long positions' result, the positions, the days in the market and the reading against chance ("too short to read" under the minimums), with what holding everything made. A replay over a short record says little, and rules picked because they did best there are fitted to those days.
- **Serve these rules** adds a dated change to `config/traderRules.json` (written by the server only). It counts from the day after the one the card is for, never from a day that has begun: the positions and decisions already in the record stay as they were booked, and an open position gets the new stop and longest hold from that day. The users' card words its rules from the record, so it follows.
- **Back to the built-in rules** is a change of its own with its own day. An earlier change is never removed, as that would replay its days under other rules; only a change that has not started yet is taken back.
- A sell limit can be replayed but not served: the users' card has no instruction for a standing limit order.
- The daily export copies the changes into the record (`rule_changes`) and reads them from both places (`load_changes`), so the record does not depend on the config file. Each day is traded under the rules of that day (`RuleSchedule`).
- Routes: `GET /api/admin/trader-rules/:market`, `POST /api/admin/trader-rules/:market/try`, `POST /api/admin/trader-rules/:market/serve` (audit `trader.rules`).

## The crypto order book

`src/MarketOrders.py` books exactly what the crypto day and week cards tell a reader to do: buy at market when the card appears, place a sell limit, sell at market at a deadline or on an exit call. It is a separate book next to the others, exported as `trading.orders` of `crypto.json` and `cryptoweek.json`, shown on the admin workbench. The *user line* is the part a reader of the cards from `ORDERS_SHOWN_FROM` (`2026-11-02`) on could follow; no user page shows it, since those pages show the paper trader.

It reads Binance intraday bars: 1h bars continuously from `INTRADAY_SINCE` (`2026-10-12`) and 1m bars in a two-hour window from each card's publication hour. A card's publication is recorded the first time it is seen (`ticket_published`); when no publication is recorded, the ticket's `madeAt` plus 15 minutes is used and the order is flagged *estimated*.

### Rules

- **Entry**: the open of the first 1m bar at or after the card's publication. Never priced from an hourly or daily bar; a missing 1m bar leaves the order *pending*.
- **Limit X**: set from the predicted bin, anchored at the previous game day's close (day) or the previous Sunday's close (week).
- **No order**: a target less than 0.3% above the base close ("target below fees"), a price already at or above X ("already reached"), or X less than 0.3% above the entry ("too close to the limit"). Counted with money 0, never a position.
- **Fill**: at X, never better, at the first bar whose high is at least X × 1.0005; a touch is not a fill. A fill and a card in the same minute: the card wins.
- **Exit**: the first of the fill, a card-time exit, or the deadline. The deadline is the publication of the next card of the same game, or 12 hours after the interval's close when no card has appeared. Card-time exits are priced at the open of the 1m bar at or after the card.
- **Money**: the stake on the move from entry to exit, a 0.1% fee on both legs, scaled by a sized row's size.
- **Waiting plan**: an interval in which the plan follows no row has no order.
- **Day game**: the followed day row's up calls. Roll: the same coin called up again on the next card with a new limit at least 0.3% above the price keeps the position, moves the limit and costs no fees; the position is booked on the day it closes.
- **Week game**: the followed week row's up calls are the permission, Monday's followed day call the trigger (not up, no Monday buy). One round trip per coin per week, no buy-back. The day card that turns the coin flat or down is the early exit. Entry at the later of the week card and Monday's day card.
- An order whose card was published after its interval's end is *not followable*.

### Separate ledgers

- **Late entries** (week only): on each day card Tuesday to Sunday, when the week call and that day's daily call are up, the price is at least 1% below X and the deadline is at least 24 hours away. Each is one cohort position with the same X, early exit and deadline; never part of the user line.
- **Newcomer entries** (day only): on every card that rolls a held position, a buy for the reader who did not buy before, at that card's price with the same limit, deadline and no-order tests; it then rolls like the main position. Its own line, never part of the user line.
- **Benchmark**: every active coin bought at every card's publication without a limit and sold at the same deadline.
- **Reference** (admin only): the same orders ending at the interval's own close (00:00 UTC) with no roll.

### Limit variants

All three are booked; the admin workbench shows them side by side.

| Variant | Limit |
| --- | --- |
| `edge` (primary) | the predicted bin's lower edge: a right call fills |
| `mid` | the bin's representative return, the price the pages draw |
| `fixed` | entry × 1.01 (day) or × 1.04 (week): a control that ignores the bin |

The user line books per card the variant that card showed. A switch of the primary is a logged decision at the review point (`REVIEW_RULE`: one review at 60 live day orders or 31 January 2027, whichever is later, on a paired comparison whose lower bound is above 0), never a "best so far".

### Constants

| Constant | Value |
| --- | --- |
| `ORDER_SINCE` | `2026-10-13`, the first day the book covers |
| `MIN_GAP` | 0.003 |
| `FILL_THROUGH` | 0.0005 |
| `PUBLISH_LAG_FALLBACK` | 15 minutes |
| `DEADLINE_FALLBACK_HOURS` | 12 |
| `LATE_MIN_GAP`, `LATE_MIN_LEFT` | 0.010, 24 hours |
| `FIXED_GAP` | 0.01 a day, 0.04 a week |

### Commands

```
python3 -m src.MarketOrders                      # self-check, no network
python3 -m src.MarketOrders --backfill 2026-10-13 --root <scratch> --db <scratch>/data/markets.sqlite3 [--export] [--no-fetch] [--lag MIN]
```

The backfill is a module command, not a pipeline entry point: it writes only the store and root it is given, takes no `process.lock`, and refuses a root or store inside a git checkout unless `--allow-checkout` is given.

## Market models

Besides the rows every positional game gets (see [models](models.md)), the market games have rows of their own.

### GARCH Model

- A GARCH(1,1) per instrument by maximum likelihood on the newest returns; the predictive distribution of the next return is integrated over the ten bins.
- It predicts volatility, not direction: bin accuracy above chance from this row is volatility clustering, the reference every other row is read against.
- Its ticket is the most likely bin per instrument.

### Regime HMM Model

- One full-covariance Gaussian hidden Markov model per market over every instrument's day return and, when `regimeHmmFeatures` names them, its rolling volatility and rolling mean return (both built from returns strictly before the day), z-scored on the training window. The design follows arXiv [2603.04441](https://arxiv.org/abs/2603.04441); its allocation layer is not built.
- Refit on every prediction day on the newest `regimeHmmWindow` returns (0: all of them).
- The number of regimes is reselected every `regimeHmmReselectEvery` rows of the returns history, counted from its first row, by the one-step-ahead predictive log-likelihood of a validation slice, penalised per parameter. The selection reads only the rows up to that point, so the daily run and a backtest use the same number on the same day. The regime log names the row it was selected through (`selected_through`).
- The next return per instrument is the regime mixture of the return coordinate's Gaussian, conditioned on the next day's known features and integrated bin by bin.
- The EM is written out in numpy (no `hmmlearn`, no `arch`): passes that underflow or flush a reachable regime are redone in log space, and the transition matrix takes one pseudo-transition per cell (`TRANSITION_PSEUDOCOUNT`).
- The ticket of the three HMM rows is the bin that holds the mixture's predictive median, so the up call follows the forecast's location rather than the asymmetry of the bin edges. The probabilities are the same either way.

Two ablations run as rows of their own and read the same `regimeHmm*` keys:

- `Regime HMM ZeroMean Model`: return means fixed at zero, regimes carry variance only. If the full row is not better than this one under a proper score, the regimes add nothing beyond volatility.
- `Regime HMM Single Model`: one regime, the homoskedastic model.

In the live run each fitted regime is matched to a persistent template by the closed-form 2-Wasserstein distance between Gaussians (one-to-one assignment, a distance above the threshold spawns a template). Templates are kept under `data/models/<game>/`; the reading goes to `data/markets/<game>-regimes.json`. The probabilities never depend on the labels.

### Knobs

All knobs live in `bestParams_<game>.json` and are read through `MarketModels.build_market_models`; a missing key takes the served default below. Every caller lays the same defaults under the file (`ModelFactory.with_defaults`): the live run, the backtests, the tuners, the controls and `MarketRows.py`. This matters most for the month games, which have no such file. `useGarch` and `useRegimeHmm` (both default on) switch the rows off in `Predictor.py`.

| Key | Default |
| --- | --- |
| `garchMean` | `constant` (or `zero`, `ar1`) |
| `garchDist` | `t` (or `normal`) |
| `garchWindow` | 2000 |
| `regimeHmmMin`, `regimeHmmMax` | 2, 5 |
| `regimeHmmPenalty` | 1.0 nat per parameter |
| `regimeHmmValidation` | 250 |
| `regimeHmmReselectEvery` | 20 (rows of the returns history) |
| `regimeHmmWindow` | 1500 (0 is expanding) |
| `regimeHmmFeatures` | `returns` (or with `vol`, `mom`) |
| `regimeHmmVolLookback`, `regimeHmmMomLookback` | 60, 20; read only with `vol` and `mom` |
| `regimeHmmShrinkage`, `regimeHmmMinCovar` | 0.1, 1e-4 |
| `regimeHmmRestarts`, `regimeHmmMaxIter` | 2, 100 |
| `regimeHmmTemplateRate`, `regimeHmmTemplateThreshold` | 0.1, 1.0 |

### RL Position Model

The RL row of a market game sizes positions instead of building a ticket (`src/RLPositionModel.py`).

- Per instrument and day it chooses a size from 0, 0.5, 1, 1.5 or 2 times the paper stake. A size of 0 is a sit-out.
- Features, all in bin space: the share of voters calling the upper half, the mean of their bins, the GARCH, Regime HMM and WeightedEnsemble bins, the instrument's newest realised bin, how wild its last five realised bins were, and a bias.
- The voters are the `WeightedEnsemble Model`'s voters, with XGBoost and LightGBM counted as one voter.
- Policy: a linear softmax over the sizes, trained by REINFORCE with a per-state baseline on the game's stored day files, from zeros on every run on a fixed seed, wall-clock capped. The daily run writes the policy to `data/models/rl_position/<game>_position_policy.json`; it decides only when there is nothing to train on, and a file without `featureVersion` 3 is not used (see [models](models.md)).
- Reward: money − `rlPositionRiskAversion` × money², the money being the daily rule's paper result scaled by the size. The quadratic term makes a middle size the right answer for an uncertain call. The money is counted in units of the game's own spread over the training window, so the same risk aversion fits a day game and a month game.
- **What the sizes say.** Up to 28 December 2026 the row could take no position on cryptomonth whatever the calls were worth, so its zeros there are no evidence. Since then `cryptomonth` and `sharesmonth` can get sizes, but no tuning gate compares them with never betting: a size above 0 there can come from the general rise of the training months alone. The row in the day file says so (`positionsNote`); no page shows a month game's sizes.
- Its ticket is the WeightedEnsemble vote's ticket; its own contribution is `positions`, the size per instrument, which settlement stores and every book applies.
- Without a trainable history and without a usable stored policy it plays the plain rule: size 1 where the vote is up, 0 elsewhere.
- With `rlPositionSitOut` true the row shows the vote's ticket and takes no position; the tuner's gate sets this key (see [tuning](tuning.md)).

| Key | Default |
| --- | --- |
| `rlPositionLearningRate` | 0.05 |
| `rlPositionEpochs` | 30 |
| `rlPositionSamplesPerDay` | 16 |
| `rlPositionTrainDays` | 120 |
| `rlPositionRiskAversion` | 0.1 |
| `rlPositionMaxTrainSeconds` | 60 |
| `useRlPosition` | true |
| `rlPositionSitOut` | false |

## Rows under a proper score

`MarketRows.py` judges the market rows by a proper scoring rule before any hit rate or paper P&L is read.

- It backtests the market rows together with the positional base rows walk-forward and scores every row by the mean log-score of the probability it gave the bin that happened. The uniform forecast scores log(1/10) = −2.303; a probability below 1e-4 is scored as 1e-4.
- A row that gives a scored bin probability zero is not a probability forecast: the Markov row with pair scoring names a few bins per slot, and a simulating row gives zero to a bin no simulation reached. Such a row is marked (`probability_forecast` false, with its count of zero bins), gets no log-score and no log-score interval, and is never the reference. It is read on its daily exact hit rate minus that of the column frequencies' ticket, with the same paired interval (`vs_frequency_exact`). One zero bin is enough, so a simulating row can change between the two readings from week to week. The Controls page names these rows. Reports before 22 December 2026 carry no mark.
- Every difference to GARCH, to uniform and to the column frequencies carries a 95% paired interval over game days. *Adds information beyond GARCH* means the interval's lower bound is above zero.
- The interval is Student's t on the means of blocks of consecutive days (`block_interval`), because the daily score differences are serially dependent and there are few blocks. On made-up series without a difference it reads *better* in 2.2% to 3.0% of cases, against the 2.5% it states; under strong serial dependence (0.3) it is still a little too narrow. Until 28 December 2026 the blocks were resampled (a bootstrap), which read *better* in 3.0% to 4.6%. The block follows the game's cadence, read from the median gap between scored dates: 10 days for a daily game, 4 for a week game, 2 for a month game, never more than the square root of the days scored. The record states it as `bootstrap_block`, with `interval_method`.
- Three baselines are scored the same way: `random` (1/K per bin), `column_frequency` (each position's bin counts over the earlier game days, add-one smoothing) and `global_frequency` (the same counts pooled).
- A row is credited beyond the frequencies only when its intervals against uniform and against the column frequencies are both above zero (`vs_baselines`). On non-stationary data the frequencies can score below uniform, and a row about as good as uniform then beats them without knowing anything. A report whose column frequencies score below uniform carries `frequency_below_uniform`, and the Controls page marks it as a weak bar.
- Each report states, per interval column, how many model rows were held against it (the reference included), how many read better, and how many better readings chance alone gives at 2.5% a comparison (`comparisons`). The verdicts are not adjusted for the number of rows. The Controls page shows that chance figure next to the rows above uniform and the frequencies; for that combined column it is an upper bound, since a row needs two intervals above zero.
- The Market rows tile on Controls and This week counts the games where GARCH beats uniform and the frequencies both, and says in how many the frequencies score below uniform.
- Hit rates, the reliability of the probabilities by bin and the fixed rule's P&L are reported after the score, as information.
- Lockbox days are withheld.
- The record is `data/controls/markets/<game>-rows.json`; the verdict is shown on Admin > Controls.

```
python3 MarketRows.py                              # crypto and shares, newest 250 game days
python3 MarketRows.py -g crypto -d 60 --market-only
python3 MarketRows.py --root /elsewhere/checkout
```

It takes `process.lock`. It runs as the last job of the Sunday controls plan with `-g crypto,shares,cryptoweek,sharesweek -d 250`.

## Tuning and controls

- Tuning of the market games (the `Garch` and `RegimeHmm` strategies scored by the proper score, the position studies of the RL tuner, the ensemble tuner, the narrower Markov box of the week games, the gates) is on [tuning](tuning.md). The boosting tuner tunes no market game, and the quantum tuner skips the week games unless named. The tuners run every four weeks, the meta-learner is refitted every Saturday ([operations](operations.md)).
- The controls take the day and week games; the month games are in no scheduled tuning and no control. A market's synthetic control is a geometric random walk with each instrument's own mean and standard deviation, cut by the game's causal quantile rule; its shuffled control reorders whole days of returns and re-cuts the bins by the same rule. Both carry their own returns file, so the market rows run on a control as on the real history (`src/ControlHistories.control_market`). The controls, the lockbox and how they are read are on [research](research.md).
- Ranking and the performance report are on [scoring](scoring.md).

## What the market pages show

The web app has two user pages, `/app/crypto` (Crypto) and `/app/shares` (Stocks), served from `GET /api/markets/:market` (`api.js`, `marketView`). Everything on them is the paper trader's record (`trader` in the answer, `traderView`): the card with the instructions, in the reader's perspective ("if you do not have it", "if you have it"), and its figures under it. The day and week cards and their figures are not on the user pages and not in the answer. The Home page's Crypto and Stocks cards show the same trader record in short.

- The trader's card: one instruction row per instrument ([the trader's card](#the-traders-card)), with live prices from `GET /api/quotes/:market`: Binance for crypto, Yahoo's quote of the Euronext listing (about 15 minutes late) for shares, cached for a minute; `{at: null, quotes: {}}` when unavailable. Until the trader's record exists the card says that the first instructions come with the next run, and the page shows no figures.
- A status strip of six tiles on the trader's long positions: what the record made (sold positions, and open ones as if sold at the last close), the comparison with holding every instrument from the trader's first day, the sold positions won, the share of shifted reruns the trader did better than once the record is long enough, the best and worst instrument, and what is open now with the day's buys and sells.
- Three charts: the record's worth at each close next to holding, the result per instrument, and the change per day. They read the record's per-day series; a record written before the series existed shows them from its next run.
- The latest sold positions, and the closed positions: sold and bought day, why it was sold (the predictions, the stop, the sell limit, the longest hold), the days held, the move and the profit. A position whose decisions were not stored before the booking hour of their days is marked "filled in".
- Short positions of the record are in none of these figures: no card gives a short order.
- The page states that every figure is paper money: the rules' record, not what a reader made.

## What the admin workbench shows

`/app/admin/markets/crypto` and `/app/admin/markets/shares` (Crypto workbench, Stocks workbench) show everything in detail.

| Card | Content |
| --- | --- |
| Today's plan | the followed model's calls as orders, opening with labelled lines: one model's calls, following this card so far, the sell. A waiting plan reads "No model followed", with the nearest row and its edge |
| Week game | the week card: the followed weekly book's calls, the band at the week's close, how far the week has gone; a waiting week as above |
| Order book (day card, week card) | crypto only: the three variants, the reference, late and newcomer ledgers, per-order tables |
| Following the plan | day to day and week to week, on the same exposure as the market, with buying everything as a fact beside it, the waiting days counted, live days apart from the others |
| Paper books | daily, hold, open to close and their long-and-short twins, every model switchable, next to the market, each total with its number of positions |
| Models | per model the rates with the row's own line under each (bold only beyond the margin), the totals of each book and the edge per position |
| Accuracy per day | mean exact rate of every row against the frequency baseline (difference and standard error), the day's best row |
| Settings and tuning | per model and game (day and week): when a tuner last judged it, what it decided, how many manual values are in force; links to Parameters, Backtests, Hyperopts and Tuning gates |
| Coins / Stocks | per instrument the closes or moves with a model's calls and bands |
| Day by day | the newest 30 settled days as returns, bins and money |
| The guard on the week positions | the guarded book, week by week; a column with the close rule's money once a week is sold at the entry |
| Regime reading | which regime template the HMM rows believe the market is in |
| Background: how a day becomes a draw | the worked example, the calendar and the chance levels |

The market games are steered with the same three admin pages as the lottery games ([tuning](tuning.md)): Parameters shows and sets a model's values, a backtest scores them or tries other values first, and Hyperopts starts a tuner run. The scheduled tuning (a Saturday every four weeks) covers the market rows: the statistical rows, GARCH and Regime HMM, RL Position, the ensemble selection and the quantum rows on the day games. The meta-learner is refitted every Saturday.

Routes (`workbench.js`, read-only, admin only):

- `GET /api/admin/market/:market/workbench`
- `GET /api/admin/market/:market/workbench/books/:rule` with rule `daily`, `hold`, `open`, `daily_ls`, `hold_ls` or `open_ls`
- `GET /api/admin/market/:market/workbench/orders/:game`
- `GET /api/admin/market/:market/workbench/instrument/:symbol`

`markets.js` holds the loaders, the view models and the plan and week picks; it has no routes. The web app as a whole is on [operations](operations.md).

## Self-checks

All are part of `npm test` and need no network:

- `python3 -m src.MarketData`, `src.MarketGame`, `src.MarketSettle`, `src.MarketOrders`, `src.MarketTrader`, `src.MarketModels`, `src.RLPositionModel`, `src.ControlHistories`
- `python3 -c "import MarketRows; MarketRows._self_check()"`
- `node test/markets.test.js`, `node test/api.test.js`, `node test/workbench.test.js`, `node test/marketRowsApi.test.js`, `node test/marketRowsForecast.test.js`
- `python3 -c "import SwitchSharesEuronext; SwitchSharesEuronext._self_check()"`, the self-check of `SwitchSharesEuronext.py`, a one-off tool that replaces the shares universe

## Not built

- News and social-sentiment feeds. If added, a sentiment score would be an indicator only (one more meta-learner feature column, held to the irrelevant-feature control), never a predictor row.
- The allocation layer of the regime paper: the track builds a predictor, not a trading bot.
