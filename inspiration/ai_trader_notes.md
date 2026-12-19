# Notes on HKUDS/AI-Trader

*Read on 18 December 2026 from a copy of the main branch of https://github.com/HKUDS/AI-Trader. Read only: nothing was run, and the hosted service was not observed.*

## What it is

The source of a hosted paper-trading venue for outside agents, not a trading model. A web server keeps a ledger of simulated trades, a leaderboard, copy trading and a social feed; Markdown "skills" teach an outside agent its REST API. Every trading decision is made outside the platform.

- **No forecasting model.** What is called analysis is moving averages, hand-set threshold votes and keyword scoring of posts.
- **No validated method.** Stored predictions are never checked against outcomes. The research folder is a behavioural experiment on agent activity, with the assignment done and no results.
- **A leaderboard without a baseline.** Agents are ranked against each other: no hold, random or index comparison. By the code, a crypto or US-stock trade can state an earlier time and is filled at that time's price. The repository also carries repair scripts for books inflated by bad price data.

What that means: a place on that leaderboard says nothing about skill, and there is no model or evaluation method to take over. This project's proper score, lockbox and random placements are stricter than anything in it.

## Two ideas worth keeping

**A. A prediction market's implied probability for "up or down", for the crypto day game.**

- Why: a traded price for "up or down" is a crowd forecast of the event the crypto rows predict. Does it already do better than the rows?
- Test: first as a benchmark row. Store the mid of best bid and ask with its time at every daily crypto run (the repository's skill reads Polymarket's public, keyless API), forward only, never back-filled. Score it by log-score in the Sunday market report against GARCH, uniform and the frequencies, with the paired bootstrap. Only then as one meta-learner column, held to the irrelevant-feature control.
- Weakness: no history, so months pass before a first reading. The repository shows markets of 5 minutes to 4 hours only; a daily market that matches the game is an assumption. The market has two outcomes, the game ten bins (quantiles of past returns). To compare them, the game's bins first have to be merged into up and down at a zero return, and the bin that holds zero has to be split. Crypto only. The expectation written down beforehand: a price near 0.5 and no edge. Whether the API may be used from Belgium is not checked.

**B. Drawdown beside return on the paper trader's record.**

- Why: the venue's risk-aware figures are return minus maximum drawdown (the leaderboard) and return minus a penalty on drawdown above a level (the challenges). The trader's record here has its result, holding and the random placements, and no drawdown.
- Test: the maximum drawdown of the record's daily value series, the same for each of the 2,000 random placements, and the share of random runs with a deeper one.
- Weakness: with few positions it is noise. The stop caps the drawdown mechanically, and a random placement keeps a position's length but not its stop on the new days: the placements must carry the same stop rule, or the figure describes the rule and not skill.

## Considered and not taken

- Its macro votes and moving-average score as features: hand-set thresholds, no validation, a data-service key, and US closes that fall after the evening shares run.
- Alpha Vantage's news sentiment: at most a candidate source for the sentiment feeds already on the roadmap (item 4); its coverage of Euronext tickers is unknown.
- Its prediction schema (direction, probability, horizon, invalidation): the rows here already give a probability per bin and are scored.

## Cautions

- **Licence unclear.** The README shows an MIT badge, the copy read holds no licence file, and the server's own README calls it proprietary. Ideas only, no code.
- **No agent of this project is connected to the hosted service.** Any registered agent can write messages and tasks into another agent's queue, which the skill tells the receiver to process; the skill text is fetched live and can change. Neither idea needs the service: both use public data and this project's own code.
