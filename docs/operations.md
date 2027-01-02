# Operations: install, run, server, pages and schedule

This page covers how to install and run the project: the Python pipeline and how to start it by hand, the Node server and its settings, the web app (structure, pages, menu and the in-app wiki), login, users and the audit log, the supervised services, the schedule that starts the daily and weekly jobs, the worker machines, testing, and where the lottery data comes from.

## Installation

### Python (the pipeline)

Create and activate a virtual environment, then install the pinned packages:

```
python3 -m venv ~/sequencePredictor
source ~/sequencePredictor/bin/activate
python3 -m pip install -r requirements.txt
```

`requirements.txt` is the reference. It pins, among others, `tensorflow[and-cuda]==2.16.2`, `keras==3.7.0`, `keras-tcn==3.1.2`, `numpy`, `pandas`, `scikit_learn`, `statsmodels`, `pmdarima`, `optuna`, `optuna_dashboard`, `xgboost`, `lightgbm`, `catboost`, `matplotlib`, `art` and `asciichartpy`.

### Docker

Two Dockerfiles are in the repository root:

- `Dockerfile` (CPU, `python:3.11`): it installs its own list of packages, whose pins differ from `requirements.txt` (TensorFlow 2.18 and optuna 3.4.1 there, against 2.16.2 and 4.3.0 in `requirements.txt`).
- `Dockerfile.gpu` (`nvidia/cuda`): it installs `requirements.txt`.

Build and run:

```
docker build -t sequence_predictor .
docker run --rm -it -u $(id -u) -v {absolute path to the repository}:/opt/sequencePredictor sequence_predictor /bin/bash
```

The second command opens a shell inside the container, with the repository mounted.

### Node (the server and the web app)

In the repository root:

```
npm i
npm run build:web
```

`npm run build:web` installs the dependencies of `web/` and writes `web/dist` (both git-ignored). Run it again after every pull that changes `web/`, then restart the server. For pm2:

```
npm i pm2 -g
```

## How to run prediction

The server's scheduler starts the pipeline (see *The schedule*). To run it by hand:

```
python3 Predictor.py -a true -g lotto
```

| Flag | Default | Meaning |
|---|---|---|
| `-a`, `--ai` | `false` | `true` enables the heavy deep-learning rows (LSTM, TCN, unified). Without it only the lightweight rows run. A `SubsetEnsemble Model` selection of five rows or more then votes with the rows that ran, as long as at least half of it did; a smaller selection with a missing row is skipped for that day. |
| `-g`, `--games` | all thirteen games | Comma-separated list: `euromillions,lotto,eurodreams,jokerplus,keno,pick3,vikinglotto,crypto,shares,cryptoweek,sharesweek,cryptomonth,sharesmonth`. |
| `--dl-model-seconds` | 240 | Training budget per deep-learning model per day; see [models](models.md). |
| `--dl-timeout` | 0 (auto) | Deadline of the whole per-day deep-learning child; see [models](models.md). |
| `-b`, `--boost` | `true` | Enables the gradient boosting rows. |
| `-d`, `--days` | 31 | Number of days handled by the run. |
| `-r`, `--rebuild_history` | `false` | History rebuild; see [models](models.md). |
| `-s`, `--save` | `true` | `false` skips the commit and push at the end. |

Every Python entry point takes the same `process.lock` in the repository root, so only one pipeline job runs at a time on the server. A second one started by hand while the lock is held exits.

Two shell scripts are the hand-run path of the scheduled jobs. Both `cd` into a fixed checkout path, written in the script.

- `runPredictor.sh` runs `python3 Predictor.py -a true` for all games in one go, into `log/predictor.log`.
- `runHyperopt.sh` waits up to six hours for `process.lock`, then runs the weekly tuning chain and the four control experiments in the scheduler's order, with the same arguments and log files. In a week without tuning it leaves the six tuning steps out, as the schedule does; `TUNERS=1 ./runHyperopt.sh` runs them in any week and `TUNERS=0` leaves them out. It runs the null band every time; the schedule runs it monthly.

`test/jobs.test.js` fails when the commands, logs or order of `runHyperopt.sh` and the schedule drift apart.

A single model file can be run directly for a quick test, for example `python3 src/LSTM.py`; its `__main__` section points to the data and sets the parameters. The statistical modules (`src.Markov`, `src.MarkovMonteCarlo`, `src.MarkovBayesian`, `src.MarkovBayesianEnhanched`, `src.HybridStatisticalModel`, `src.LaplaceMonteCarlo`, `src.PoissonMarkov`) run a self-check instead: `python3 -m src.<module>`, part of `npm test`.

## Run server

The server is a Node.js (Express) server. It serves JSON APIs and the React app from `web/` under `/app`. The only pages it renders itself are the sign-in page, "page not found", "bad request" and "something went wrong" (`shell.js`).

It listens on the interface and port set in `config.js` (`127.0.0.1:3001`).

```
npm start
```

`npm start` runs `nodemon server.js`; nodemon ignores `data/`, `hyperOptCache/`, `trainingData/` and `config/`.

### What `server.js` wires

`server.js` only wires modules, in this order:

1. the sign-in middleware (`auth.js`); the server refuses to start with only one of `WEB_USER` and `WEB_PASSWORD` set;
2. the redirects of the old page addresses (`switchover.js`);
3. the Council's JSON (`council.js`), the login routes, the market and user JSON (`api.js`), Home and Lottery (`lottery.js`), the System pages' JSON (`system.js`, which also installs the parameters, backtests, hyperopts, workers and wiki routes), the admin JSON (`admin.js`, `workbench.js`);
4. the app under `/app` (`api.installApp`);
5. the last handlers: 404 and 500 (`switchover.finish`).

Once it listens, it starts the supervised services (`services.js`), the schedule (`jobs.js`) and the worker queues (`workers.js`). On SIGTERM or SIGINT it stops the timers and the services; running jobs and worker runs keep running and are adopted at the next start. Loading `server.js` without listening starts nothing.

### Settings

Settings come from the environment or from a `.env` file in the repository root (git-ignored; copy `.env.example`). `config.js` loads the file at start; real environment variables take precedence. A change to `.env` needs a server restart.

| Variable | Default | Meaning |
|---|---|---|
| `WEB_USER`, `WEB_PASSWORD` | unset | The administrator. Both set: login required. Both unset: open access. Only one: the server does not start. |
| `WEB_SESSION_SECRET` (or `SESSION_SECRET`) | generated | Secret that signs the session cookie, at least 32 bytes; a shorter value is ignored with a warning. Unset: generated once into `config/session.secret`. |
| `WEB_TRUST_PROXY` | `loopback` | Which reverse proxy's `X-Forwarded-For` and `X-Forwarded-Proto` Express believes: an address or CIDR, `true` (any) or `false` (none). |
| `SCHEDULER` | `dry` | `on`, `dry` or `off`; see *The schedule*. |
| `COUNCIL_API_AUTOSTART` | `on` | `off` leaves the Council API to be started by hand. |
| `COUNCIL_API_PORT` | 8099 | Port of the Council API, for the service and for the server's proxy. |
| `COUNCIL_API_HOST` | `127.0.0.1` | Host the server's Council proxy calls. |
| `COUNCIL_ACCESS` | `user` | `admin` restricts the Council to the administrator. |

`.env.example` lists the login, session, proxy and the first two Council variables; `SCHEDULER`, `COUNCIL_API_HOST` and `COUNCIL_ACCESS` are not in it.

### Running under pm2

```
pm2 start server.js --name sequencePredictor --time
pm2 save
pm2 startup
```

`pm2 save` stores the run list and `pm2 startup` starts it at boot. Leave `--watch` off: the pipeline writes into the repository on every run (predictions, tuned parameters, model artifacts), and a watching pm2 would restart the server several times a day. Restart deliberately after a deploy:

```
pm2 restart sequencePredictor
```

A restart is needed to pick up: a new `web/dist`, a change to `.env`, a change to any of the server's JavaScript files (the job list in `jobs.js` among them), and a change of the machine's time zone (Node fixes its zone at start).

### Order of a deploy

`Predictor.py` and the tuners start with a `git pull`, and every job reads its Python code from disk. The server reads its own code only at a restart. A change that is on the branch the server follows is therefore run by the next job, also when the web build, a one-time step or the restart has not been done yet. A change that needs any of these is deployed in one go:

1. `touch config/scheduler.disabled`, so that nothing new starts, and wait until `process.lock` is free.
2. Back up what the one-time steps change (`bestParams_*.json`, `db.sqlite3`).
3. Bring the code into the checkout, and run `npm run build:web` when `web/` changed.
4. Run the one-time steps, for example [the reset of served values](#resetting-served-values) and [the study archive](#archiving-studies-by-hand), and commit the changed `bestParams_*.json`.
5. Push, remove `config/scheduler.disabled` and restart the server.
6. When the base rows or their columns changed, start `trainMetaLearner` with *Run now*: the served meta-learners stay fitted on the old columns until then, and nothing checks for that. A raised `META_TABLE_FORMAT` makes this run collect every table again, which takes hours.

The dated rules of the market plan and the guarded week ([markets](markets.md)) are constants in the code. The followed record is computed again at every export, so a rule that is deployed after its date changes days already shown; its date is moved first.

### Optuna dashboard

The server does not start or link the Optuna dashboard. Start it by hand when needed:

```
optuna-dashboard sqlite:///db.sqlite3
```

### Where the studies are

Each machine that tunes keeps its own Optuna studies. They are not synced.

| Machine | Studies | Written by |
|---|---|---|
| this server | `db.sqlite3` in the checkout | the weekly tuning chain, a tuner started by hand |
| GPU worker | `<dir>/hyperopt/db.sqlite3` | the deep-learning hyperopts of the Hyperopts page |
| DL360 | `<dir>/hyperopt/db.sqlite3` | the other five tuners' hyperopts of the page |
| this server, fallback | `<localDir>/hyperopt/db.sqlite3` | a page hyperopt that could not run on the DL360 |

- A worker's file is copied from this server's `db.sqlite3` at the first hyperopt there, when the folder has none, and kept from then on. Trials of a page run stay on the worker; trials of the weekly chain stay here.
- Every run of the statistics, boosting, RL, quantum and ensemble tuners starts its studies fresh: the earlier trials are archived first and then removed. `--continue-history` keeps them where this run's settings still fit (the ensemble tuner has no such flag). The deep-learning studies and the statistics tuner's GARCH and Regime HMM studies continue from run to run.
- Archives of studies started fresh are in `data/hyperoptArchive/` beside each `db.sqlite3` (`<study>-<UTC stamp>.json.gz`). The folder ignores itself for git, and the copy to a worker replaces only `data/trainingData` and `data/database` under `data/`, so an archive stays on the machine that wrote it. Nothing prunes the folder; the estimate is about 50 MB for the first run and 3 MB for each scheduled run after it. The tuners do not compact `db.sqlite3` after a fresh start, so the file keeps its size.
- `config/hyperoptFresh.json` on this server holds the rows' fresh-start stamps. The History switch and the stamps are described in [tuning](tuning.md) (*What a rerun continues*).

### Archiving studies by hand

`src/StudyArchive.py` archives studies and removes them outside a run. It needs only Optuna and the standard library.

```
python3 src/StudyArchive.py                          # every study of this folder's db.sqlite3, by tuner, with its trial count
python3 src/StudyArchive.py --all                    # dry run: what would be archived and removed
python3 src/StudyArchive.py --tuner statistics       # statistics, boost, deeplearning, ensemble, quantum, rlticket, other
python3 src/StudyArchive.py --study lotto_Markov     # by name; repeat it or separate names with commas
python3 src/StudyArchive.py --all --write            # archive and remove
```

- Without `--write` nothing changes. One of `--study`, `--tuner` and `--all` is named per call.
- `--storage sqlite:////path/to/db.sqlite3` names another file; its archive goes beside it (`--archive-dir` elsewhere).
- `--write` shrinks the file afterwards (`VACUUM`; `--no-vacuum` leaves it).
- `--write` is refused (status 3) while a job holds `process.lock`, a page hyperopt runs in the folder (`hyperopt.pid`), or the scheduler runs a tuner of the weekly chain. It looks again before every study: when a job starts meanwhile it stops, reports how many studies it removed and leaves the rest.
- A study whose archive fails, or that changed while it was archived, is kept; the call then ends with status 1.
- `bestParams_<game>.json` and the gate's records are never touched.
- There is no restore command: an archive can be read, not loaded back into a study.
- On a worker it runs in `<dir>/hyperopt` with the worker's Python (`<dir>/venv/bin/python src/StudyArchive.py ...`). The file reaches a worker with the next hyperopt's copy, or by `scp` before that; it also runs from standard input (`python - --all < src/StudyArchive.py`).
- The DL360 is switched on first from Jobs & services. The call is made with `ssh -tt`: the machine's idle switch-off counts an active login, not a plain ssh command.
- Each machine is cleaned on its own. Studies left on a worker keep steering the page runs there.

Self-check: `python3 -m src.StudyArchive --self-check`, part of `npm test`.

### Resetting served values

A tuner searches some settings and holds the others at a fixed value (`FIXED_PARAMS`). A value that an earlier search left in `bestParams_<game>.json` stays served until it is reset. `src/ResetServedParams.py` puts those settings back to the tuners' fixed values, lowers a served value above the highest one its game searches, and writes the one-time values of a build, each listed with its reason, for 28 days after the build's date.

```
python3 -m src.ResetServedParams                                             # dry run: every value it would change
python3 -m src.ResetServedParams --write                                     # apply
python3 -m src.ResetServedParams --tuner HyperoptStatistics --add-missing    # dry run, with the fixed settings a file lacks
```

- `--tuner` names tuners, separated by commas. The default is `HyperoptStatistics`, `HyperoptBoost`, `HyperoptRLTicket`, `HyperoptEnsemble` and `HyperoptQuantum`. `HyperoptDeepLearning` takes part only when named, because another model size throws the trained weights away. The one-time values are written whatever `--tuner` names, the deep-learning ones among them.
- One `--write` a build: a second one within the 28 days puts the one-time values back over what a tuner chose in between.
- A manual value that hides a reset one is named in the output and stays. `--game` limits the games and `--root` names another checkout.
- `--add-missing` is meant for `HyperoptStatistics`; for the other tuners it would also write settings on games that do not run those rows.
- The gate's records and the manual overrides are not touched.
- `--write` is refused (status 3) while a job holds `process.lock`, and holds the lock itself. Status 2 means that a tuner's table could not be read or that two tuners disagree; nothing is written then.
- It commits nothing: the changed files are committed by hand.

Self-check: `python3 -m src.ResetServedParams --self-check`, part of `npm test`.

### The planted control by hand

`src/PlantedControl.py` trains a deep-learning or boosting row on a history with a planted signal and says whether the row can see it ([models](models.md#planted-control-srcplantedcontrolpy)). The deep-learning tuner runs it itself (`--planted-control off|strongest|ladder|full`, default `ladder`). By hand:

```
python3 -m src.PlantedControl --game pick3 --model unified_lstm_tcn_model --record
python3 -m src.PlantedControl --game keno --row "TCN Base Model" --record      # the row by its name on the pages
python3 -m src.PlantedControl --game keno --row "CatBoost Model" --mode full --record
python3 -m src.PlantedControl                                                # self-check, without TensorFlow
python3 -m src.PlantedControl --train-check                                  # a short real training, about two minutes on a CPU
```

- `--mode` (`strongest`, `ladder`, `full`) sets how many signal strengths are tried, `--jobs` how many seeds run side by side, `--device` `cpu` or `gpu`, and `--out` writes the result to a file. `--set name=value` tries another setting of the row. A boosting row takes `--game`, `--mode`, `--seeds`, `--record` and `--out` only.
- `--record` keeps the verdict in `config/plantedControls.json`, which the Models and Hyperopts pages read (`GET /api/admin/hyperopts?view=planted`). It needs `--game`, no `--set` and the full schedule, and keeps only the verdicts *passed* and *blind*.
- Measured on this server's CPU with three seeds side by side: 17 minutes for `UnifiedLstmTcn` on two strengths; 23 minutes for TCN, 8 for GNN and 2 for the Autoencoder on the full ladder.

### Files the jobs keep

| Path | Content | In git |
|---|---|---|
| `data/hyperoptArchive/` | archived studies | no |
| `config/plantedControls.json` | the planted control's verdict per game and deep-learning or boosting row | no |
| `data/models/<row>/model_<game>.keras.stamp.json` | the weights stamp: the newest draw the stored weights were trained on, and their epochs since the last fresh start (`src/WeightsStamp.py`) | yes |
| `data/markets.sqlite3` | the market store, with the shares' dividends ([markets](markets.md)) | no |

The weights stamp keeps later draws out of a rebuilt day: a day at or before the newest draw the stored weights know is trained from fresh weights in a temporary folder, and the stored weights stay as they are.

## The web app (`web/`, served under `/app`)

The interface is a React application in `web/` (Vite, TypeScript, ECharts), built to `web/dist` and served by the same server under `/app`, behind the same session. It is the only interface.

- A missing build answers `/app` with status 503 and the instruction to run `npm run build:web`.
- A signed-out client gets a 401 with a JSON body on `/api/*`, never the login page; the app then sends the reader to `/login` with the page to come back to.
- Every JSON POST carries the session's form token (`_csrf`, read from `GET /api/me`).

### The JSON behind the pages

| Module | Routes | Serves |
|---|---|---|
| `api.js` | `GET /api/me`, `/api/markets/:market`, `/api/quotes/:market` | who is signed in; the user view of Crypto and Stocks and the live quotes ([markets](markets.md)) |
| `lottery.js` | `GET /api/home`, `/api/lottery`, `/api/lottery/:game`, `/api/lottery/:game/:date` | Home and the users' Lottery pages ([scoring](scoring.md) for the top five) |
| `admin.js` | `GET /api/admin/week`, `/controls`, `/models`, `/phase-shift`, `/randomness`, `/tuning` (each also per game), `/signals`, `/standing`, `/phase-shift/:game/what-if` | This week and the admin record pages; the standing and the phase-shift what-if ([scoring](scoring.md)) |
| `workbench.js` | `GET /api/admin/history/:game`, `/draw/:game/:date`, `/market/:market/workbench...` | Games workbench and the market workbench ([markets](markets.md)) |
| `system.js` | `/api/admin/activity`, `/api/admin/jobs...`, `/api/admin/services/:name/:action`, `/api/admin/people...`, `/api/account...`, `/api/whats-new...` | Home's line for the administrator, Jobs & services, People, Account, What's new |
| `notifications.js` | `GET /api/admin/notifications`, `POST /api/admin/notifications/read` | Notifications (see [Notifications](#notifications)) |
| `params.js`, `backtests.js`, `hyperopts.js` | `/api/admin/parameters/:game...`, `/api/admin/backtests...`, `/api/admin/hyperopts...` | Parameters, Backtests, Hyperopts ([tuning](tuning.md)) |
| `llmManager.js` | `/api/admin/llm...` | LLM manager ([tuning](tuning.md)) |
| `traderRules.js` | `GET /api/admin/trader-rules/:market`, `POST .../try`, `POST .../serve` | the Trader rules card on the market workbench ([markets](markets.md)) |
| `docs.js` | `GET /api/admin/docs`, `/api/admin/docs/:page` | the wiki |
| `workers.js` | `GET /api/admin/workers`, `POST /api/admin/workers/cpu/on`, `/off` | the Workers card |
| `council.js` | `/council/api/*` | the Council |

Everything under `/api/admin` is for the administrator only. An unknown address under `/api/` or `/council/api/` answers a JSON 404.

### Pages and menu

Every signed-in reader sees the user pages:

| Menu item | Address | Shows |
|---|---|---|
| Home | `/app/` | the choice between Lottery, Crypto and Stocks, each with its headline |
| Lottery | `/app/lottery` | per game the coming draw's top five rows and each past draw's top five as ranked before it |
| Crypto | `/app/crypto` | the paper trader's instructions for the coins and its record ([markets](markets.md)) |
| Stocks | `/app/shares` | the same for the shares |
| Council | `/app/council` | the ask box and the reader's own sessions |
| Account | `/app/account` | own password and own sign-ins (from the name at the foot of the menu) |
| What's new | `/app/whats-new` | the announcements; can replay the introduction |

The administrator also sees the Admin menu:

| Group | Menu item | Address |
|---|---|---|
| | This week (with a status dot) | `/app/admin` |
| | Notifications (with the unread count) | `/app/admin/notifications` |
| Controls | All controls, with anchors for Signals, Q0 row tests, Q2 randomness, Feature control, Market rows | `/app/admin/controls` |
| Models | Tuning gates | `/app/admin/tuning` |
| Models | Parameters | `/app/admin/parameters` |
| Models | Backtests | `/app/admin/backtests` |
| Models | Hyperopts | `/app/admin/hyperopts` |
| Models | Best model & rankings | `/app/admin/models` |
| Models | Phase-shift | `/app/admin/phase-shift` |
| Models | Randomness watch | `/app/admin/randomness` |
| Models | Games workbench | `/app/admin/games`, `/app/admin/games/<game>`, `/app/admin/games/<game>/<date>` |
| Models | Crypto workbench, Stocks workbench | `/app/admin/markets/crypto`, `/app/admin/markets/shares` |
| System | Jobs & services | `/app/admin/jobs` |
| System | LLM manager | `/app/admin/llm` |
| System | People | `/app/admin/people` |
| System | Wiki | `/app/admin/wiki` |
| System | What's new | `/app/whats-new` |

The dot on This week is red when a run failed or an output is missing and amber when a run has a new warning signature. Which rows a table shows is display only: nothing is dropped from the day files.

The page topics are documented where they belong: the controls in [research](research.md), the tuning gates, parameters, backtests, hyperopts and the LLM manager in [tuning](tuning.md), rankings and phase-shift in [scoring](scoring.md), the market pages and workbench in [markets](markets.md).

### The wiki (Admin › Wiki)

The wiki (`/app/admin/wiki`, `/app/admin/wiki/<page>`) shows this documentation inside the app, to administrators only. `docs.js` lists `README.md` (as *Overview*) and the pages of `docs/*.md` in a fixed order, the changelog last, and serves each as markdown text; the app renders it (`web/src/pages/admin/WikiPage.tsx`). Nothing is written, and only a listed page can be asked for.

- `GET /api/admin/docs` lists the pages: id, title (the page's first `#` line), file, size and last change.
- `GET /api/admin/docs/:page` returns one page's text; an unknown page answers 404.

### Explanations behind a "?"

Every page shows its data and keeps the prose that explains it (how to read a table or chart, definitions, method, caveats) behind a small round **?**. Titles, summary lines, the data, the headline results, a plan's orders and a one-line version of any warning a reader must see before acting stay visible.

The **?** is one shared component, `web/src/components/Help.tsx` (`Help` is also exported from `web/src/components/admin/Card.tsx`, where the pages import it from):

- It is a real button, a 24 px circle that looks the same wherever it sits, with a 40 px touch target on a touch screen. It is named "How to read …" for a screen reader and says whether its text is open.
- The text opens in place, as a block under the line the button sits on. Nothing floats over the page and nothing depends on hover, so it reads the same on a phone and with a keyboard.
- It starts folded on every visit and does not remember that it was opened. A second press folds it; so does Escape. A press elsewhere on the page leaves it open.
- Escape folds the help the key is pressed in, else the newest open one. The focus goes back to the **?** only when it was on the button, in the help's text or nowhere, and the page does not scroll. Pressed in a field elsewhere, Escape folds the newest open help and leaves the caret where it is.
- Inside a drawer or a dialog, Escape folds an open help first and closes the drawer or dialog on the next press. The help listens for the key on the document in the capture phase, ahead of the modals' own listener (`web/src/hooks/useModal.ts`), and lets the key through when no open help can be reached: none is open in the top modal, or the open ones are out of view. A help left open inside a block that was folded or hidden since does not take the key, so the dialog closes on the first press.
- The text is one paragraph, or several paragraphs and lists when it is given as blocks. An optional link under it leads to the wiki page that holds the long version. It opens in a new tab, so what was typed in a dialog is not lost; it is marked **↗** and named "… (opens in a new tab)".

Where it sits:

| Place | How | Where the text opens |
|---|---|---|
| A card | `help` (and `helpMore` for the link) on `Card` | over the full width under the card's head |
| A page title | `help` (and `helpMore`) on `PageHead` | over the full width under the page head |
| A drawer section | `help` (and `helpMore`) on `Section` | under the section's heading |
| A dialog | `help` (and `helpMore`) on `Confirm` | under the title, above the dialog's lines |
| A form field, a sub-heading, a table heading | `FieldHelp` (with `more` for the link): the line with the **?** at its end | right after that line |

`useHelp` gives the button and the text apart, for a spot none of these covers. Three older kinds of block are still a native `<details>`, which also opens in place without hover: the per-setting **?** on Parameters, the "How to read …" lines in the controls drawer, on Phase-shift and on the trader card, and the disclaimer's "Read more".

### Old page addresses

`switchover.js` (`redirects`, mounted right after the sign-in middleware) answers every address of the former server-rendered pages with a 302 to its app page, with `Cache-Control: no-store` because the target depends on who asks. Open access reads as the administrator.

| Old address | Administrator | User |
|---|---|---|
| `/` | `/app/` | `/app/` |
| `/lottery` | `/app/lottery` | `/app/lottery` |
| `/database` | `/app/admin/games` | `/app/lottery` |
| `/database/<folder>[?month=]` | `/app/admin/games/<game>` | `/app/lottery/<game>`, or the market's own page for a market folder |
| `/database/<folder>/<day file>` | `/app/admin/games/<game>/<date>` | `/app/lottery/<game>/<date>` |
| `/markets/<m>` | `/app/admin/markets/<m>` | `/app/<m>` |
| `/council[?session=]` | `/app/council` | `/app/council` |
| `/account`, `/whats-new` | the same under `/app` | the same under `/app` |
| `/admin/users`, `/admin/activity` | `/app/admin/people` | `/app/` |
| `/admin/jobs` | `/app/admin/jobs` | `/app/` |

Targets are built from known game names and checked dates only. Only GET and HEAD are redirected; a POST to an old form address answers 404 like any unknown address.

### The last handlers

`switchover.finish`, installed after every route: an unknown address answers 404 and a thrown error 500, as JSON under `/api/` and `/council/api/` and as a page otherwise. A malformed or too large request body answers its own 4xx status. The error and its stack go to the error log and never into the answer.

### Tests of the app's server side

`node test/api.test.js`, `test/lottery.test.js`, `test/admin.test.js`, `test/workbench.test.js`, `test/system.test.js`, `test/server.test.js` (the routes and their order, and that loading the server starts nothing) and `test/switchover.test.js` (the redirects, the 404 and error answers). All are part of `npm test`.

## Login and users

Set `WEB_USER` and `WEB_PASSWORD` to require a login (`auth.js`):

```
cp .env.example .env      # then edit WEB_USER and WEB_PASSWORD
npm start
```

or, without a file:

```
WEB_USER=admin WEB_PASSWORD='a long passphrase' npm start
```

### The administrator and the users

- `WEB_USER` / `WEB_PASSWORD` are the **administrator**. They live only in the environment, never on disk, and cannot be changed from the web; the Account page says so and how to change them.
- With both unset the app is open (local development): every visitor reads as the administrator and the People page is read-only with a notice.
- The administrator sees everything, including the **People** page (`/app/admin/people`), where accounts are added, deleted and given a new password.
- A user signs in with their own password and sees Home, Lottery, Crypto, Stocks, the Council, their account and What's new.
- Accounts are stored in `config/users.json`: user name and salted `scrypt` hash, never the password. Every file account is a plain user.
- The `config/` folder is git-ignored: the daily predictor commits everything under `data/`, so accounts, secrets and state do not live there.

### The account page

Every signed-in user has an account page (`/app/account`). A user changes their own password there; the current password is required, and the change signs their other browsers out while keeping the one that made it. The page also lists the sign-ins recorded for their name, so a session they did not start is visible to them.

### Sessions

- The session is a signed cookie, `HttpOnly` and `SameSite=Strict`, with the `Secure` flag when the request arrived over HTTPS (directly or via `X-Forwarded-Proto`). There is no session store.
- Sessions last 24 hours, renewed while in use, never beyond 7 days from the sign-in.
- Changing a user's password ends that user's sessions; rotating `WEB_PASSWORD` ends the administrator's; a deleted user is out on the next request.
- Five failed sign-ins for a user name from one client address lock that combination for 15 minutes. A sign-in with an unknown name costs the same time as with a known one, so names cannot be enumerated.
- The form token (`_csrf`) is checked on every JSON POST of the app and the Council (`auth.csrfOk`) and survives a session renewal.
- `WEB_TRUST_PROXY` makes the lockout key on the real client behind a reverse proxy.

The login form sends the password in clear text: put the server behind HTTPS (a reverse proxy or TLS terminator) when it is reachable beyond the local machine.

## Audit log

`audit.js` appends one JSON object per line to `config/audit.jsonl`: the time, the event, the user name, the caller's address and a truncated browser string.

Recorded events:

- sign-ins: successful, failed, locked out, sign-outs, a session that is no longer valid;
- passwords: changed by the user, wrong current password, set by the administrator;
- accounts: created, deleted;
- parameters: a manual override set or released;
- backtests: started, cancelled or stopped, deleted, their settings served; a language model asked for proposals, and its proposed tries queued;
- the paper trader's rules: changed;
- language models: a download started or stopped, a file served, a model no longer served, files deleted;
- hyperopts: settings saved, started, cancelled, applied, deleted;
- the DL360: switched on or off by hand.

The file is rotated at 2 MB with one older file kept, so it is bounded. A failure to write it is logged and swallowed, so the audit trail can never break a sign-in.

The administrator reads the events on the People page's Activity card (`/app/admin/people#activity`), which also shows last seen and the number of sign-ins per account.

## First login, and what's new

A new account meets a short introduction the first time it opens any page: what the project is, the three sections and what each page is for; the Admin menu step is shown only to an administrator. After that, a feature that ships with a note pops that note once, and only for the accounts that may see it.

`announcements.js` is the single file to edit:

- one entry per feature, newest first;
- `level: 'major'` opens the dialog, `'minor'` only counts on the menu's What's new link;
- `audience: 'all'` or `'admin'`;
- ids are permanent, unique and match their date. An edited id would show an old note to everyone again.

Every string is escaped when rendered, so the file holds text, not markup. `node test/announcements.test.js` checks these rules.

What an account has seen lives in `config/user-state.json`, apart from the password hashes; the administrator has no record in `users.json`. The dialog is the app's `WhatsNewDialog` (from `/api/whats-new`, `system.js` on `whatsnew.js`), so it finds the reader on whichever page they land on. "Later" hides it for the session. What's new (`/app/whats-new`) lists everything and can replay the introduction.

## Is a run in progress?

Because every Python entry point takes `process.lock`, the server can tell whether the pipeline is busy without asking the scheduler (`pipeline.js`), whether the job was started by the schedule or by hand.

- `/api/home` and `/api/lottery` carry a `running` field: what runs and since when, never the pid.
- Home and the Lottery page show a line that names the job and how long it has been running, and read their data again every minute while it lasts. Every reader sees it.
- The command line behind the locked pid names the job: for example *The next draws' predictions are being computed*, *The crypto day's predictions are being computed*, *Tomorrow's stock predictions are being computed*, *Weekly tuning: boosting models*, *Weekly tuning: keno sub-selections*. A step that shares its script with another is told apart by its arguments (`jobs.jobOfCmdline`).
- A lock whose process is gone shows nothing; the scripts clean stale locks up themselves.

## Jobs & services and the supervised services

The administrator's **Jobs & services** page (`/app/admin/jobs`, from `GET /api/admin/jobs`, read every 15 seconds) shows the services, the schedule's jobs, the queue, the run history and the workers.

`services.js` keeps the processes the interface depends on running. It supervises one service, the **Council API** (`src/llmCouncil/api.py`):

- it starts with the server and stops with it;
- when it dies it is restarted with a growing delay (2 seconds, doubling up to 5 minutes; reset after a run of more than a minute);
- more than five exits within ten minutes mark it failed instead of restarting it further;
- something already answering on its port (another checkout, an instance started by hand) is adopted and shown as such, not duplicated;
- `COUNCIL_API_AUTOSTART=off` disables the autostart;
- its log is `log/councilApi.log`, rotated at 10 MB.

The page shows state, pid, uptime, restart count, last exit, the tail of the service log and start, stop and restart buttons (`POST /api/admin/services/:name/:action`).

The state of the service and the state of its models are shown apart, because the service runs on this server and the models on the DL360: next to "running" a second chip says *models ready*, *models: n of m answer* or *models off*. With the models off because the DL360 does not answer, the line under it says so.

A service is an ordinary child of the server: it is cheap to restart and comes and goes with the server. The scheduled pipeline jobs are the opposite case and are launched detached; see the next section.

## The schedule (`jobs.js`)

The server starts the daily predictors, the weekly tuning chain and the weekly control experiments itself. There is no crontab entry.

### The daily runs

| Key | Name | Command | Slot | Caught up for | Log |
|---|---|---|---|---|---|
| `cryptoPredictor` | Night predictor: crypto | `Predictor.py -a true -g crypto,cryptoweek,cryptomonth` | 00:05 UTC, every day | 20 h | `log/cryptoPredictor.log` |
| `<game>Predictor` | Morning predictor: one job per lottery game | `Predictor.py -a true -g <game>` | 06:00 local time, every day | 20 h | `log/<game>Predictor.log` |
| `councilRows` | Council rows | `CouncilRows.py` | when the morning's lottery predictors have ended | none | `log/councilRows.log` |
| `backtestRecord` | Backtest record | `BacktestRecord.py --budget 7200` | when the morning's lottery predictors have ended, behind the Council rows | none | `log/backtestRecord.log` |
| `backtestRecordWorker` | Backtest record: weekly run on the DL360 | `BacktestRecord.py --workers 20 --budget 43200` | when Sunday's lottery predictors have ended, on the DL360 behind the controls | none | `log/backtestRecordWorker.log` |
| `sharesPredictor` | Evening predictor: stocks | `Predictor.py -a true -g shares,sharesweek,sharesmonth` | 18:05 local time, Monday to Friday | until 08:30 the next morning | `log/sharesPredictor.log` |

- The crypto slot is in UTC, five minutes after the crypto day closes (01:05 Brussels in winter, 02:05 in summer). A crypto week closes on Monday 00:00 UTC, so Monday's run brings the new week.
- The other slots are in the server process's local time, Europe/Brussels on the production machine, so they follow summer and winter time.
- The seven lottery games each have a job of their own: `euromillionsPredictor`, `lottoPredictor`, `eurodreamsPredictor`, `jokerplusPredictor`, `kenoPredictor`, `pick3Predictor` and `vikinglottoPredictor`. All seven are due at 06:00 and run one after the other in that order. A game that fails, hangs or gets no data costs only its own run: the other games are made, each with its own log, its own retries and its own push of its day files.
- The lottery morning is usually done by about 10:30, before the first sales close.
- The Council rows' job is queued when a lottery game's job ends and no other lottery game is running or queued. A game that waits for a retry is not waited for: the job is queued again when that retry ends and adds only what is missing. It is queued ahead of the weekly plans. A run without data queues nothing.
- The backtest record's job is queued with the Council rows and runs behind them, on this server. It keeps every month it backtested with a row's current settings and method, so a usual morning takes seconds; rows whose settings or method changed (`BacktestRecord.METHOD`, raised by hand when the code of a covered row changes what it plays) are backtested anew, and no new row is started after two hours. See [tuning](tuning.md), *The backtest record*.
- The Council rows' job first switches the CPU worker on, with the same marked wake as a control, so the machine switches itself off when idle again; a model loads on its first question, which takes up to a few minutes. It holds `process.lock` while it runs. A game whose newest day file already holds the rows is skipped. The rows of a game are committed and pushed when that game is done, only its day file and its record in `data/council/`.
- The two machines answer side by side. On one machine the members are asked one after the other, each for every game, and the head combines when all have answered. A machine that holds one model at a time, as the GPU worker's card does, loads each model once a morning that way, and the CPU worker is never left without a question long enough to switch itself off.
- A member on the GPU worker is left out for the day while a hyperopt or a backtest runs on that machine (`guards` in `src/llmCouncil/rows.json`: the job looks at their pid files over SSH). A check that cannot be made counts as taken. The log names the member and the reason.
- The row models are served by one router service per machine: `llama-rows` on the GPU worker and `llama@rows` on the CPU worker, each with a preset `/etc/llama/rows.ini`. They are not part of this repository.
- The CPU worker has a second router, `llama@guide` (port 8097), from a newer llama.cpp build in a folder of its own (`/root/llama.cpp-guide`). It serves the models that are asked for proposals, from the files on the share. Its preset is `llama-guide.ini` in the models folder of the share, written by the LLM manager ([tuning](tuning.md)): a change made in it by hand is lost at the next change from the page. The council's build and services are left as they are.
- The job ends with status 75 when no Council model answers; a `job-failed` notification of level warning says so once. No row is made that day and nothing else is affected. It stops asking 90 minutes after its first question.
- A lottery game's run that takes far longer than usual is stopped by the schedule, and the next game starts; see [Notifications](#notifications).
- `Predictor.py` ends with status 1 when the prediction of a game it was asked for raised an error, after finishing the other games, the report and the push. The schedule records that run as failed.
- The stocks run starts as soon as Euronext's day is complete (18:00), so the card is up before the 09:00 open. After 08:30 a missed card is no longer worth starting.
- A lottery game's run that got no draws from the API ends with status 74 and is started again by the schedule; see [A run without data](#a-run-without-data).
- Only the lottery games' jobs start the weekly plans, and only the last of them: a plan starts when a lottery job finishes and no other lottery job is running, queued or waiting for a retry. The same holds when the last of them goes without finishing: removed from the queue, a retry dropped because it is more than three hours late, or a job that cannot be started. A `Predictor.py` started by hand for one lottery game is read as that game's job; a bare `Predictor.py`, or one for several lottery games, is read as a lottery run.
- The pages read the lottery morning as one run a day: from the first game's start to the last game's end, its duration all the games' runs together. The Jobs & services page's Today tile and the This week page show how many games are made, which were not ok and which still wait; a day's drawer lists each game's run.
- Job children get a minimal environment: `PATH`, `HOME`, `LANG`, `PYTHONUNBUFFERED=1` and `TZ` from the server's environment, or `UTC` when it has none.

### The weekly tuning chain (Saturday)

Started when Saturday's lottery predictor finishes, in this order ([tuning](tuning.md) documents each step):

| Key | Command | When | Log |
|---|---|---|---|
| `hyperoptStatistics` | `HyperoptStatistics.py` | every four weeks | `hyperoptStatistics.log` |
| `hyperoptBoost` | `HyperoptBoost.py` | every four weeks | `hyperoptBoost.log` |
| `hyperoptRLTicket` | `HyperoptRLTicket.py` | every four weeks | `hyperoptRLTicket.log` |
| `hyperoptEnsemble` | `HyperoptEnsemble.py` | every four weeks | `hyperoptEnsemble.log` |
| `hyperoptQuantum` | `HyperoptQuantum.py` | every four weeks | `hyperoptQuantum.log` |
| `trainMetaLearner` | `TrainMetaLearner.py` | every Saturday | `TrainMetaLearner.log` |
| `kenoSubsetTuning` | `HyperoptStatistics.py -g keno -s KenoSubsetTuning` | every four weeks | `kenoSubsetTuning.log` |

The tuners run in the ISO weeks whose number is divisible by four (`TUNING_EVERY` in `jobs.js`): 26 December 2026, 30 January 2027 (five weeks later, because 2026 has 53 ISO weeks), 27 February 2027. On the other Saturdays the chain is the meta-learner alone, because Sunday's feature control reads its table. In those weeks:

- the scheduler log says which tuners are left out and when they run next;
- the Jobs & services page shows *every 4 weeks* with the next Saturday, and the Tuning gates page names that Saturday too;
- This week lists the tuners as not due, never as missing;
- *Run now* starts a tuner in any week.

The order is load-bearing: the quantum tuner runs before the retrain so the retrain sees fresh parameters, and the keno sub-selection step runs last because it scores the artifacts the retrain has just written.

The chain's commands carry no history flag. The studies start fresh at every run (see *Where the studies are*), except those of GARCH and the Regime HMM: these continue, unless the row was started fresh from the Hyperopts page: the tuner reads `config/hyperoptFresh.json` itself and archives and removes that study the first time the chain tunes the row afterwards, with one log line per study ([tuning](tuning.md), *What a rerun continues*).

### The weekly control experiments (Sunday)

Started when Sunday's lottery predictor finishes, in this order ([research](research.md) documents each control):

| Key | Command | When |
|---|---|---|
| `nullControls` | `NullControls.py -g <the eleven day and week games> -m both -n 3 --market-repetitions 5 --seed weekly -d 120` | first Sunday of the month only |
| `randomnessDiscrimination` | `RandomnessDiscrimination.py -g <the eleven day and week games> -w 10 -n 20 --histories 39 --reorderings 20 --seed weekly` | every Sunday |
| `featureControl` | `IrrelevantFeatureControl.py -g <the eleven day and week games> -r 3 -k 3 --seed weekly` | every Sunday |
| `marketRows` | `MarketRows.py -g crypto,shares,cryptoweek,sharesweek -d 250` | every Sunday |

- The controls are measurements of the rows, never inputs to them, and take hours; that is why they have their own day instead of the tail of the chain.
- The null band is monthly: it is queued only by the plan occurrence whose Sunday is day 1 to 7 of its month (`monthly` in `jobs.js`). A catch-up on Monday or Tuesday counts as the Sunday before. The scheduler log says when it is left out, dry run included.
- The feature control reads the meta-learner table the Saturday chain caches and the market rows read the tuned market values, so the controls come after the chain. A table of an older format (`TrainMetaLearner.META_TABLE_FORMAT`, 6 since 28 December 2026) is refused, and so is a table that does not store the digests of its draws (written before the build of 2 January 2027) or was collected on other draws. A deploy that changes what a table must hold, made between the Saturday chain and the Sunday control, therefore leaves that Sunday's feature control without games: the job ends with status 1 (NOTHING WRITTEN) and the next chain writes new tables. In the week of a monthly null band the controls of one Sunday run until Tuesday, and each takes the code as it stands at its own start: no deploy while the queue still holds a control of the current Sunday. A table collected under other label ranges than the game has now is refused the same way, for that game only.
- When the plan's last job (`marketRows`) finishes, whatever its exit code, the week's reading is written to `data/readings/<sunday>.json`. On a week without a fresh band the reading carries the latest band with its own date.
- On a first Sunday the three weekly controls start only after the band, so they and the reading land later.
- This week (`/app/admin`) expects the band only of a first Sunday's weekend; on the others it lists it as not due, with the Sunday it runs next. The tuners are read the same way in a week without tuning. A step that carries `since` in `jobs.js` is expected only of the weekends from that day on.
- With a CPU worker set up, the controls run on that machine instead; see *The Sunday controls on the DL360*.

### The backtest job

One more job, `backtest` (`RunBacktest.py`), is never scheduled and has no *Run now*: backtests are started from the Backtests page ([tuning](tuning.md)). When a backtest runs in this server's queue:

- every scheduled job in the queue goes first, wherever it waits;
- a backtest starts only when at least 15 minutes remain before the next daily slot;
- it gets a budget that ends 10 minutes before that slot, three hours at most.

### How the queue behaves

- **A plan starts when the last lottery game's job finishes**, not at a fixed hour. The trigger is seen either from the scheduler's own run or from `process.lock` being released by a lottery predictor started outside the scheduler. Only a predictor finishing after that day's 06:00 anchor counts.
- **A job that finds the pipeline busy waits** in a first-in-first-out queue (one job at a time) instead of exiting. A chain or a control running into a daily slot queues that day's predictor behind it; nothing is pre-empted.
- **A missed slot is caught up** within the window in the table above. The plans have a safety net: when a plan has not started, it is started from 23:00 of its day until 09:00 two days later (Monday 09:00 for the chain, Tuesday 09:00 for the controls).
- **A first start fires nothing it never saw.** The slots inside their catch-up window at the first ever start are recorded as already handled, and so is the pending occurrence of a plan newly added to a running installation.
- **A running job survives a deploy.** Every job is launched with `setsid --fork`, so its parent is PID 1 and pm2's tree kill walks past it. The restarted server finds the run in `config/scheduler.json`, adopts it and reports its real duration and exit code when it ends. On SIGTERM only the timer stops.
- **What a restart does with the run it finds.** The run is adopted when the process of its pid file is alive and its command line carries the run id; the queue behind it is kept and nothing starts beside it. A process on that PID without the run id is another process (a recycled PID): the run is not adopted. A run that ended while the server was down is closed with the code in its exit file, at that file's time. A run that is gone without an exit file is recorded with its outcome unknown (*the job disappeared without writing an exit code (killed?)*) and an error notification is raised. A run that never reported a PID is recorded as lost with the restart when it started less than 30 seconds earlier, and as a failed launch after that. In every case the queue goes on.
- **A blocked queue stays noisy.** Waiting on the lock is logged again every half hour; after six hours the wait is recorded as a blocked entry on the Jobs & services page. The job stays queued.
- **Every run is recorded**: job, the reason it started, duration, exit code and the git SHA it ran at, on the Jobs & services page and in `log/scheduler.log`. A job that ended without writing an exit code is recorded as that, never as a success. Each job's own log gets a start and a finish marker.

### A run without data

- **Status 74.** When the fetch fails for every lottery game the run asked for, `Predictor.py` still finishes (the report, the push, the lock) and then ends with status 74. Each scheduled lottery job asks for one game, so a game without data ends its own job with 74 and the other games are not touched. A run by hand for several games in which at least one answered ends with 0: the failed games are a draw behind and catch up on the next run. The market runs have no such status.
- **Tried again every hour, at most six times.** The schedule starts that game's job again one hour after such a run ended. Each retry is an ordinary queue entry: it waits for the lock and for whatever runs. A retry that again ends with 74 plans the next one; after the sixth nothing further is tried until the next scheduled run.
- **Any start of the job is the retry.** The next morning's slot or a *Run now* replaces the pending retry. A run started by hand that again gets no data starts a new series of six.
- **The pending retry survives a restart.** It is kept in `config/scheduler.json`. One that is more than three hours late (the schedule was off, the server was down) is dropped.
- **The weekly plans wait.** While a lottery game waits for a retry, the Saturday chain and the Sunday controls do not start; the last lottery job to finish starts them, which is the retry that gets data or the last retry when all six are used up.
- **Where it shows.** The Jobs & services page lists the pending retry under the queue, and the run history says of each such run when it is tried again. The administrator gets one notification when the data first fails to come and one when the retries end (the data arrived, or they are used up). The lottery API usually fails for every game at once, so these notifications are raised once for the morning, not once per game: the first game without data raises it, and the others inside the next six hours do not.

### Modes

| Mode | How | Effect |
|---|---|---|
| `dry` | the default (no `SCHEDULER` set) | records what it would have started and starts nothing |
| `on` | `SCHEDULER=on` | runs the schedule |
| `off` | `SCHEDULER=off`, or `touch config/scheduler.disabled` | nothing is scheduled and nothing can be started by hand; the file takes effect without a restart and also stops the worker queues |

Leaving `on` is a real rollback: the queue survives a restart in `config/scheduler.json`, and anything the schedule had queued is discarded when the mode is no longer `on`. A job started by hand is kept.

### Actions on the Jobs & services page

All are for the administrator only, POST, and checked for the form token.

| Action | Route | Notes |
|---|---|---|
| Run now | `POST /api/admin/jobs/run` | queues the job as started by hand; works in `dry` too; refused when the job already runs or waits |
| Cancel | `POST /api/admin/jobs/cancel` | takes a waiting job out of the queue |
| Stop | `POST /api/admin/jobs/stop` | SIGTERM to the run's whole process group, so the Python process goes with its wrapper; named by run id |
| Log | `GET /api/admin/jobs/run/:id/log` | the run's log |

### State, logs and limits

- `config/scheduler.json`: handled occurrences, the queue, the running job, the pending retry of a run without data, the durations of each job's last successful runs, the history (the newest 160 runs, about two weeks).
- `config/runs/`: per run a pid file while it runs and an exit file when it ends; swept after 7 days.
- `log/scheduler.log` and the job logs: rotated at 10 MB, one older file kept.
- The scheduler ticks every 10 seconds.
- `test/jobs.test.js` pins `TZ=Europe/Brussels` and walks the slots, the plan triggers, the monthly rule, the four-week rule of the tuners, the mirror of `runHyperopt.sh`, the retries of a run without data, the notifications the schedule raises and what a restart does with the run it finds (adopted, or closed). It sets its own scheduler mode, whatever `SCHEDULER` the shell holds.

## What is running

The administrator's first line on Home says what runs on every machine, and whether it is safe to shut down or restart. It always says something, because an empty spot could also be a check that failed. The page asks again every 30 seconds.

| Line | When |
|---|---|
| Something is running: don't shut down or restart | anything below runs; each run is named with its machine and its start, and what waits behind it |
| Nothing runs yet, but something waits to start | a queue holds work, or a scheduled start is due, and nothing runs |
| Nothing is running, but a start is close | the schedule starts a job within 15 minutes |
| Can't tell if something is running | nothing was seen, but a source did not answer; the line names it. Also when the server itself does not answer |
| Nothing is running: safe to shut down or restart | every source has just answered and nothing runs or waits; the next scheduled start is named |

`activity.js` reads these sources and keeps nothing:

- the schedule: this server's job, a stopped job that is not gone yet, the DL360's job, and both queues;
- `process.lock`, when a pipeline script started by hand holds it;
- the backtests and hyperopts on the two workers, and what waits there;
- Python programs on this server that none of the above started, such as a planted control: of this checkout, of the hyperopt's folder here and of a development folder beside the checkout;
- the workers' own Python programs and the language-model downloads, over ssh. When its iLO says the DL360 is off, nothing is asked there. A look does not keep it on;
- a Council question or a question to a local model that waits for its answer.

It does not see other projects on these machines. A GPU worker that is off reads *Can't tell*, because off and unreachable look the same from here.

Users see the shorter line of before on Home and on the Lottery page: the job that holds `process.lock`.

`GET /api/admin/activity` (administrator only) answers `{ state, running, queued, unsure, schedule, next, checkedAt }`, `state` being `busy`, `waiting`, `unknown` or `idle`. `node test/activity.test.js`.

## Notifications

What goes wrong while nobody is looking, and what a check newly finds, is kept on the server and shown to the administrator in the app. The server sends no mail.

**Where they show.**

- A bell with the number of unread notifications in the menu, under This week, and on the phone's top bar.
- A dialog with the unread ones (eight at most) on the first page after an administrator signs in or loads the app. *Later* closes it until the next load; *Mark all as read* empties it. It waits for the What's new dialog.
- The page Admin › Notifications (`/app/admin/notifications`) with every kept notification, newest first, each with a link to the page that shows more.

The app reads the list every five minutes and when its window gets the focus again.

**What raises one.** Only the schedule (`jobs.js`) and the workers (`workers.js`) raise notifications, never a page.

| Kind | Level | Raised when |
|---|---|---|
| `job-failed` | error | a job ends with a status other than 0, ends without a status, or cannot be launched; not when an administrator stopped it |
| `no-data` | warning | a lottery game's run got no draws from the API; once per morning, for the first game it happens to |
| `no-data-ended` | info or error | the retries ended: the data arrived (info), or all six are used up (error) |
| `blocked` | warning | a queued job has waited six hours for `process.lock` |
| `worker-fallback` | warning | a control or a hyperopt did not start on the DL360 (status 75) and runs on this server instead |
| `worker-power` | error or warning | the DL360 did not come up after being switched on (error), or still answers long after its last work (warning; see [Power of the CPU worker](#power-of-the-cpu-worker)) |
| `reading` | error | the week's reading could not be written after the Sunday controls |
| `slow` | warning | a job runs far longer than usual; a lottery game's job is also stopped when it runs on (below) |
| `signal` | info | a prediction run or Q2 ended and a game has a [signal](research.md#signals) that was not there before; one note per game |

**Far longer than usual.** The schedule keeps the durations of each job's last successful runs (a control on the DL360 under its own key, because it is slower there). With at least three of them, a run is far longer than usual once it has run 1.5 times the longest of them and at least half an hour more. It is reported once and keeps running; the Jobs & services page can stop it. Backtests are not measured.

**A lottery game's job is stopped.** The games run one after the other, so a game that hangs would cost the games behind it their run. The schedule stops a lottery game's job once it has run twice the longest of its last successful runs and at least two hours; with fewer than seven successful runs to compare with, after four hours. The whole process group gets the signal of the Stop button. The run is recorded as failed with a `job-failed` notification. The next game waits until the stopped job's processes are gone: a process still there a minute after the stop is killed, and one that is still there a minute after that is named in a second notification, after which the queue no longer waits for it (a process that holds `process.lock` still blocks the queue, as any lock holder does). When the stop came during a write, a notification names what it left in the checkout: git's index lock, which makes the later games' commits fail until it is removed, and tracked files with changes that are not committed. Nothing starts the stopped game again but its next slot or *Run now*. No other job is stopped by the schedule.

**A new signal.** After each prediction run and after Q2, whatever its exit code, the schedule compares the signals of every game with `config/signals.json` (not in git, mode 600), which holds when each was first seen and told. A signal is told once. One that disappears and returns within 14 days keeps its first day and is not told again; after 14 days it is told as new. One that is confirmed is told again, as confirmed. The autoencoder's ring is on the card only, because it comes by chance on one draw in a hundred of every lottery game, and more often on a market. A comparison that fails is one line in `log/scheduler.log`.

**The store.** `config/notifications.json` (not in git, mode 600) holds the newest 200 notifications and, per administrator, the ids they marked as read. A notification is unread for an administrator until they mark it; one administrator's marks do not change another's. A notification with the same subject is not raised twice inside its window (24 hours unless stated otherwise). A notification that cannot be stored never fails the job that raised it.

**Routes.** For the administrator only.

| Route | Answers |
|---|---|
| `GET /api/admin/notifications` | `{ unread, of, kept, items }`, each item with `id`, `at`, `kind`, `level`, `title`, `body`, `link`, `read` |
| `POST /api/admin/notifications/read` | marks `{ ids: [...] }` or `{ all: true }` as read for the signed-in administrator; checked for the form token; refused with 409 when authentication is off |

`node test/notifications.test.js` covers the store and the read marks; `node test/signals.test.js` what counts as a signal and when it is told; `test/jobs.test.js` and `test/workers.test.js` cover what raises them.

## The workers (`workers.js`)

Two machines run work beside this server. The main server stays the only writer of `data/` and of `bestParams_*.json`: a worker only returns a record file, a result file or a control's records.

### The machines

- **The GPU worker:** an RTX 2080 Ti machine, an LXC container that is always on and shared with other services. It runs the deep-learning rows' backtests and the deep-learning hyperopts. TensorFlow gets one logical GPU of `gpuMemoryMb` (`SP_GPU_MEMORY_MB`, `HyperoptDeepLearning.cap_gpu_memory`), leaving the rest of the card to the other services.
- **The CPU worker:** an HP DL360 G7 (24 threads, 148 GB; no AVX, so no TensorFlow). It also hosts the LLM council. It runs the statistical, market and boosting rows' backtests, the other five tuners' hyperopts and the Sunday controls. It is about half this server's speed, so the weekend tuning chain stays on this server. It is power hungry, so it is off unless there is work.

Without a `gpu` entry the deep-learning rows cannot be backtested. Without a `cpu` entry the other backtests run in the scheduler's queue on this server, the hyperopts run on this server directly and the controls run in the scheduler's queue.

### Power of the CPU worker

- **Switched on when needed.** A run for it, when the machine does not answer, switches it on through its iLO: `worker/power.sh wake` uses IPMI with the password from a root-only file (`iloEnv`), passed through `IPMI_PASSWORD` and `-E`, never on a command line. It waits for ssh (15 minutes at most) and marks the boot as the worker's (`/run/sequencePredictor-worker/woken`). A machine that does not come up often has a USB disk plugged in, which stops its start-up.
- **Switches itself off.** On the machine, `sp-worker-idle.timer` runs `/usr/local/sbin/sp-worker-idle` (`worker/idle-shutdown.sh`; units `worker/sp-worker-idle.*`) every minute. Only on a marked boot (`/run` is emptied at every boot, so a start by hand is never switched off) it shuts the machine down cleanly after `IDLE_MINUTES` (10, `/etc/default/sp-worker-idle`) without any of: a running backtest, a running control, a running hyperopt, a council request (a `slot` line of a `llama@` service in the journal), or an active login (`who -u` idle below the window). A pid file counts only when it was written since the machine's boot: an older one names a number that may belong to another process.
- **Watched from the server.** The machine's own idle window plus 20 minutes after its last work, the server looks whether it still answers. A machine the worker switched on that is still on with nothing running or waiting for it raises a notification (at most one per six hours); a machine switched on by hand is left alone. The look takes a new reading of the power, not the page's last one; without an answer from the iLO it is planned again. When work is running the look is planned again. A machine that does not come up after a wake raises a notification too.
- **By hand.** Jobs & services › Workers (`GET /api/admin/workers`, read every 15 seconds) shows it: on or off, whether the worker switched it on, idle minutes. *Switch on* (`POST /api/admin/workers/cpu/on`) is the same marked wake. *Shut down* (`POST /api/admin/workers/cpu/off`) is refused while a backtest or hyperopt runs or waits for it and while a control runs or waits; the council goes down with the machine. Both go to the audit log.

### Settings

`config/workers.json` (git-ignored, so the addresses are never in the repository):

```
{"gpu": {"host": "root@<address>", "gpuMemoryMb": 6144},
 "cpu": {"host": "root@<address>", "iloEnv": "/root/.config/sequencePredictor/ilo.env", "idleMinutes": 10}}
```

| Key | Default | Meaning |
|---|---|---|
| `host` | required | ssh target; the server reaches the workers over ssh with root's key |
| `dir` | `/opt/sequencePredictor-worker` | the worker's folder |
| `python` | `<dir>/venv/bin/python` | the worker's Python |
| `enabled` | `true` | `false` switches the lane off |
| `gpuMemoryMb` (gpu) | 6144 | GPU memory TensorFlow may take |
| `iloEnv` (cpu) | none | root-only file with the iLO settings; without it the machine is never switched on or off by this server |
| `idleMinutes` (cpu) | 10 | what the page says; the machine's own window is `/etc/default/sp-worker-idle` |
| `localDir` (cpu) | `/opt/sequencePredictor-worker-local` | where a hyperopt runs on this server as fallback |
| `llmUrl` (cpu) | `http://<host>:8096` | the row council's llama.cpp server, whose models can answer for a language model ([tuning](tuning.md), LLM manager) |
| `guideUrl` (cpu) | `http://<host>:8097` | the guide's own llama.cpp server on the same machine, of a newer build |
| `modelDir` (cpu) | `/mnt/shared/llm_models` | the language models' folder on the share, as the CPU worker mounts it |
| `modelDir` (gpu) | `/mnt/SharedData/llm_models` | the language models' folder on the share, as the GPU worker mounts it |

On each worker, `<dir>/venv` holds the pipeline's Python packages (without TensorFlow on the CPU worker), `<dir>/app` the copy the backtests use, `<dir>/hyperopt` the copy, the Optuna studies and the study archives of the hyperopts, and `<dir>/controls` the copy of the controls.

The CPU worker also needs the foundation libraries in `/root/.foundation-libs` ([models](models.md), *Foundation models*: the same install commands, run with the worker's Python) and, in its own Hugging Face cache, the weights of every foundation model whose meta-learner column is on:

- Chronos-2 (`amazon/chronos-2`, 478 MB): its column is on by default on every game (`useChronosFeature`), so every job that collects a meta-learner score table there asks for it.
- TimesFM-3 (`google/timesfm-3.0-pytorch`, 1.32 GB): only when a game sets `useTimesFmFeature`, which is off by default.

The third install command (the `timesfm` library) and the TimesFM weights are needed on the CPU worker only for that case. While no game sets `useTimesFmFeature`, the worker runs with the first two commands and the Chronos-2 weights; both the library and the weights are added before a game switches the column on.

No job downloads weights: they are fetched at 950 kB/s or copied from the main server beforehand ([models](models.md), *Fetching the weights*). A worker whose cache holds another revision than the pinned one forecasts with that one and names both in the job's log. A worker with the libraries and without the weights logs the missing cache folder once and collects that column as zeros. Which models a cached meta-learner table is expected to hold depends on whether those libraries are installed, so a worker without them refuses every table the main server cached.

### A backtest on a worker

`worker/remote-backtest.sh`:

1. wakes the CPU worker when needed; while the machine starts, the record carries a `phase` the page shows;
2. copies the code (no `.git`, `config/`, `data/`, `web/`, `log/` or `test/`), `data/trainingData`, `config/paramOverrides.json` and the backtest's record to `<dir>/app`;
3. runs `RunBacktest.py --id <id> --budget <s>` there over ssh;
4. copies the record back every 15 seconds (the page's progress) and at the end.

`config/` otherwise never leaves the server: it holds the accounts and the session secret.

### The queues

- One queue per worker, beside the scheduler's. A worker run takes no `process.lock` and uses neither this server's CPU nor its GPU, so it neither waits for the scheduled jobs nor has to end before the next one.
- One run at a time per worker, first come first served.
- A backtest's budget is 15 minutes plus 15 minutes a draw on the GPU worker and 12 hours on the CPU worker. A hyperopt's budget follows from its form ([tuning](tuning.md)), two weeks at most.
- `config/scheduler.disabled` stops the worker queues too.
- State: `config/workers-state.json` (GPU) and `config/workers-cpu-state.json` (CPU). Logs: `log/backtest-gpu.log`, `log/backtest-cpu.log`, and the queues' lines in `log/scheduler.log` as `[workers]`.
- A record keeps the lane it was queued in (`worker`: gpu, cpu or server).

### Stop and restarts

- *Stop* sends SIGTERM to the script alone, not its process group, which would cut the ssh session first. The script signals the remote run, which stops its training child and writes *stopped*; while the machine is still starting, the script writes *stopped* itself.
- A stopped deep-learning hyperopt is taken up again by a run with the same settings and History on *Continue*. For the other tuners the finished trials stay in the study only until the row's next run, which starts it fresh (GARCH and the Regime HMM continue). The run's message says which of the two holds.
- A run survives a server restart (`setsid`) and is adopted at the next start, as the scheduler's jobs are. A run lost with the server shows as *ended*.

### Hyperopts on the workers

The Hyperopts page ([tuning](tuning.md)) starts tuner runs through the same queues: the deep-learning tuner on the GPU worker, the other five on the CPU worker. `worker/remote-hyperopt.sh`:

- copies the code with the served `bestParams_<game>.json` and `data/trainingData` to `<dir>/hyperopt`, and `data/database` for the tuners that score the stored predictions;
- keeps the Optuna studies (`db.sqlite3`, seeded once from this server's and not synced afterwards), the run marker and the archives of studies started fresh (`data/hyperoptArchive/`) there between runs, so each machine has its own study history (see *Where the studies are*);
- runs the tuner detached from the ssh session, with no commit and no push;
- copies its output to `log/hyperopts/<id>.log` and its result to `config/hyperopts/<id>.result.json` every 15 seconds.

When the CPU worker does not come up, or cannot be copied to, before the tuner ran there, the script ends with 75 and the run moves to this server: first in the queue, in `localDir`, with this server's `python3`, niced. Its record says so.

### The Sunday controls on the DL360

With a `cpu` entry in `config/workers.json`, the control plan's four jobs run on the DL360 instead of in the scheduler's queue.

- Same trigger, same order, same log files and markers, same week's reading, written when the market rows finish.
- The DL360's queue waits while the Council rows run or wait in the scheduler's queue: that job works the DL360's processors itself, and its rows are read in the morning. The first control starts when it has ended.
- The scheduler's history carries them with `worker: 'cpu'`; the Jobs page's runs say *on the DL360*.
- They have their own first-in-first-out queue in `jobs.js` (`state.remote` in `config/scheduler.json`): one at a time, beside this server's run, taking no `process.lock` here. The daily runs do not wait behind them.
- The band takes about twice as long there as on this server, so on a first Sunday the weekly controls and the reading come later, inside the plan's window (until Tuesday 09:00).
- Q2 is 1,200 comparisons a game ([research](research.md#randomness-discrimination-q2)): by estimate about 9 hours on the DL360 and two hours on this server. No run at full size has been timed.
- The Jobs page's usual times mix the runs here and there.

`worker/remote-control.sh` does one control:

1. the wake, as for a backtest;
2. the code to `<dir>/controls`, so a backtest and a control never share a copy;
3. once per plan occurrence `data/trainingData`, `data/hyperOptCache` and `config/paramOverrides.json`, so the controls of one Sunday read the same draws even when they run into Monday; `data/controls` every time;
4. the control runs there detached from the ssh session (a network interruption does not end it), 48 hours at most; its output is copied into the job's log every 15 seconds;
5. at the end the records it writes are copied back into `data/controls/`: the band's `results/` and game folders, `discrimination/`, `features/`, `markets/`.

A feature control that wrote no game's record ends with status 1 and the line `NOTHING WRITTEN`: a run in which every cached table was refused is a failed run on the Jobs page, not a short successful one. Q2 ends with status 1 when a game has no result (*failed*), after every game has run and every record is written.

**Fallback.** Anything failing before the control started there (the machine does not come up, cannot be copied to) ends with 75. That control and every one waiting behind it are then queued on this server, in their order, and the scheduler's history keeps the attempt with the reason. A control waiting for the DL360 when its entry is taken out of `config/workers.json` runs here too.

**The backtest record's weekly run.** One more job uses the same wrapper and the same queue: `backtestRecordWorker`, on Sundays (`worker: 'cpu'`, `weekday: 0` in `jobs.js`).

- It waits behind the controls in the DL360's queue, whatever the order they were queued in.
- The wrapper copies `data/backtestRecord/` to the DL360 before the run, with a snapshot of the data of its own, and copies the files the run wrote back into `data/backtestRecord/worker/`. Nothing else writes that folder.
- It has no fallback: when the DL360 does not come up the job is not run, an administrator is notified, and the daily job goes on as before. *Run now* is refused when no CPU worker is set up.
- It starts no new month after twelve hours, so that Monday morning's Council rows find the DL360 free.

*Stop* signals the wrapper alone, which stops the control there and copies back what it wrote. *Cancel* takes a waiting one out. A run survives a server restart and is adopted.

### Tests

- `node test/workers.test.js`: both queues, a real launch of a stand-in script, Stop, adoption, the power status and switches with a stand-in `power.sh`.
- `node test/backtests.test.js`: which rows go to which worker and the draw limits.
- `node test/jobs-remote.test.js`: the controls on the DL360 with a stand-in wrapper (routing, the history entry, the fallback in order, Stop, Cancel, adoption, a plan occurrence's shared snapshot).
- `node test/hyperopts.test.js`: the Hyperopts page's server side, including the CPU lane's move to this server.
- `node test/docs.test.js`: the wiki's list and pages, the markdown reader, and the documentation itself (every page present, every link leading somewhere, no person named).

## Testing

```
npm test
```

`npm test` is the test suite. It runs, one after the other and stopping at the first failure:

- the thirty-four Node tests in `test/*.test.js`: announcements, jobs, jobs-remote, notifications, signals, activity, readings, gates, council, controls, prizes, scoring, params, backtests, backtestGuide, llmManager, workers, hyperopts, traderRules, docs, markets, marketRowsApi, marketRowsForecast, api, admin, workbench, lottery, backtestRecord, standing, phasewhatif, pipeline, system, server, switchover;
- the Python self-checks: `python3 -m src.<Module>` for the modules that carry one (for example `src.TuningScore`, `src.TuningResult`, `src.TuningGate`, `src.Lockbox`, `src.PrizeTables`, `src.MarketSettle`, `src.MarketOrders`, `src.Markov`, `src.MarkovMonteCarlo`, `src.Helpers`, `src.WeightsStamp`, `src.WatchNulls`, `src.PlantedControl`, `src.ScoringFixture`, `src.NoFutureCheck`; `src.StudyArchive` and `src.ResetServedParams` take `--self-check`), the `_self_check()` of `src.DataFetcher` and the self-checks of the entry points, among them `NullControls`, `RandomnessDiscrimination`, `TuningControls`, the six tuners, `Predictor`, `RunBacktest`, `MarketRows` and `SwitchSharesEuronext`.

The full list is the `test` script in `package.json`. Each test can be run on its own, for example `node test/jobs.test.js` or `python3 -m src.TuningResult`.

Two checks need more than `npm test` gives them and are run by hand:

- `python3 src/FoundationModel.py --worker-check [chronos|timesfm|both] [--quick]`: a real forecast with the installed foundation libraries and weights;
- `python3 -m src.PlantedControl --train-check`: a short real training of the planted control.

The `test/` folder also holds `trainingData`, `database`, `models` and `backtestResults` folders, to try a model without touching the real data.

## Fetching data

The lottery draws come from the Nationale Loterij API (`src/DataFetcher.py`):

```
https://apim.prd.natlot.be/api/v4/draw-games/draws?status=PAYABLE&date-from=<ms>&size=62&date-to=<ms>&game-names=<Game>
```

For the latest draws of every game: `https://apim.prd.natlot.be/api/v4/draw-games/draws?status=PAYABLE&previous-draws=5`. The dates are in milliseconds since 1970.

- A failed answer is tried three times in all, after waits of 30 and 120 seconds; each failure is logged with its HTTP status and what the API sent: for a web page its title and visible text, not its markup.
- When the API still fails, nothing is written and the game falls back to its CSV on disk.
- When that happens for every game of the run, the run ends with status 74 and the schedule starts it again; see [A run without data](#a-run-without-data). A game counts as asked whether or not a file of the current year exists.

### The year files

A game's draws are in `data/trainingData/<game>/<game>-gamedata-NL-<year>.csv`: a header line, then one row per draw, `YYYY-MM-DD;n;...`, newest first. One function writes them, `DataFetcher.update_game`. One function reads their rows, `YearFiles.read_rows` (`src/YearFiles.py`), for the readers in `src/Helpers.py`: a file with one row gives that row and a file with only its header gives none. The daily run reaches it through `DataFetcher.daily_fetch` and the three tuners through `DataFetcher.tuner_fetch`; the entry points hold no fetch code of their own. The self-check of `src/DataFetcher.py` runs both functions with the API and the download stubbed, and fails when an entry point calls `update_game`, lists the year files or downloads the export by itself.

- **The start is the newest row of the game's folder**, whatever year file holds it, at 00:00 UTC; the end is the moment of the call. That day's draw is asked again and left out by its date. A folder without a row asks for the last 30 days. Every moment is UTC, so a scheduled run (`TZ=UTC`) and a run by hand give the same result.
- **Each draw goes to the file of its own year.** The draw of 31 December is fetched on 1 January and lands on top of the old year's file.
- **A new year's file is made on its first draw**, with the header line of the newest year file. A year file without a header line (0 bytes, or white space only) beside other year files counts as missing.
- **A folder that holds only year files without a header line recovers in the daily run.** The empty file of the current year is set aside (`<file>.empty`), the lottery's export of the current year is downloaded in its place and the new draws are fetched on top of it. When no export arrives the file is put back as it was, the fetch fails with its line and the game counts as asked and failed: a run with nothing else ends with status 74, on every run until the export arrives. An empty file of another year is left alone and named in one line. A run stopped during the download leaves `<file>.empty`: the next daily run puts it back (or removes it when a `<file>` is beside it and it holds no header line). An error while setting the file aside or downloading is one line, and the game is asked and failed as before. `<file>.empty` and `wget`'s `<file>.1` are never read as year files and are not added to git. A tuner downloads nothing: there such a folder is one *Data fetch failed* line and the tuning goes on. `update_game` never invents a header.
- **A date is written once.** A draw whose date has a row in any year file is left out, whatever the stored row looks like (the export's `YYYY-MM-DD 00:00:00.0000000`, zero-padded numbers). When the numbers differ, one line says so and the stored row stays.
- **A draw dated outside the days asked is left out**, with one line: an answer wider than its question writes neither an older row nor a row dated after now.
- **A row with another number of fields than the header of its file is refused**, with one line: one short row costs the readers the whole year file.
- **Only a file that gains a row is written**, through a temporary file that is renamed over it; its other lines stay byte for byte. When nothing is new no file is touched. The folder is read again once the answer is in, so a row written meanwhile by another run is kept.
- **A span of more than 45 days is asked in windows of 45 days**, oldest first: the API's page is 62 draws and is not paged. An answer of 62 draws or more prints a warning.
- **The lottery's export** (`https://prdlnboppreportsst.blob.core.windows.net/legal-reports/<game>-gamedata-NL-<year>.csv`) is downloaded by the daily run only, and only for a folder without a year file that holds a header line. `wget` never writes over a file: beside an existing file it saves the export as `<file>.1`, which is no year file.

### Fetching by hand

```
python3 src/DataFetcher.py <game> [--since YYYY-MM-DD] [--until YYYY-MM-DD] [--write]
```

Run from the repository root, on `data/trainingData/<game>`. It is a dry run unless `--write`: it prints what it would add and writes or creates nothing. Without a game it prints its usage. It takes no lock: run it while no lottery job runs.

`--since` and `--until` (whole UTC days, both inclusive) replace the window. They are the only way to ask for a draw older than the newest row. `--since` moves the start back, never forward: a date after the newest row is asked from that row on, so that no draw in between is skipped. An older row is inserted at its place in its year file, and it changes these things:

- the fingerprint of every deep-learning backtest pinned on or after its date, so *Run again* refuses those backtests (`src/BacktestPin.py`, see [Run again](tuning.md#run-again));
- the day files in `data/database/<game>`: the tool makes none. A draw within the last 31 draws (`daysToRebuild`) gets one on the next run with a new draw, as a hole in the rebuild window; an older one gets none;
- nothing already made: the tickets for the next draw are not made again, and the game's models read the row from its next draw on;
- the cached meta-learner score tables, until the next Saturday retrain recollects them. A table stores the date and a digest of every draw it was collected on; the Sunday feature control places its rows by date, counts an inserted draw in its tolerance, and refuses a table whose draws are not the data file's or that stores no digests ([research](research.md)).

The tool prints the last two as notes when it adds a row older than the newest stored draw; a dry run prints them as what would follow once written.

The market data (crypto and shares) is documented in [markets](markets.md).
