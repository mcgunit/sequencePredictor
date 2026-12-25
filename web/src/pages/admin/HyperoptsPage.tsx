import { useEffect, useId, useState, type ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { MONTH_GAMES, choiceName, isFixedKnob, getAdminHyperopt, getAdminHyperoptLog, getAdminHyperoptSpace, getAdminHyperopts, type Hyperopt, type HyperoptKnob, type HyperoptLane, type HyperoptSaved, type HyperoptApplySide, type HyperoptList, type HyperoptStudy, type HyperoptTuner, type ParamValue, type PlantedControl } from '../../api';
import { DASH, fixed, short, stamp } from '../../format';
import { useLoad } from '../../hooks/useLoad';
import { usePoll } from '../../hooks/usePoll';
import { useSend, type Sender } from '../../hooks/useSend';
import { useParamDrawer } from '../../hooks/useUrlState';
import { FieldHelp, type HelpMore } from '../../components/Help';
import { Card } from '../../components/admin/Card';
import Chip from '../../components/admin/Chip';
import Confirm from '../../components/admin/Confirm';
import Drawer, { Section } from '../../components/admin/Drawer';
import Toast from '../../components/admin/Toast';
import { Failed, Loading, PageHead } from '../../components/admin/States';

// /admin/hyperopts (11-12 Nov 2026): the hyperopts administrators started - one tuner on one game (hyperopts.js,
// worker/remote-hyperopt.sh): deep learning on the GPU worker, the other five tuners on the DL360 (or this server when
// it does not come up), each in its worker's backtest queue, one at a time, beside the schedule. Record only: a run
// writes nothing that is served. Its drawer (?ho=) shows each study's gate verdict and the values it would write; Apply
// writes them into bestParams_<game>.json on this server. The variety line card sets the line.
//
// Little text in view (18 Dec 2026): the page, the start form and the drawer show figures, states and what an action
// costs; every explanation sits behind a "?" (components/Help.tsx) - beside the page title, a card's title, the
// form's title, a field's name, a drawer section's title. A caveat that qualifies a number stays on that number's
// line, in a few words. Every "?" lives in a component that a poll re-renders but never remounts (rows and studies
// are keyed by id; no component is defined inside a render), so an opened text stays open.
const LIVE_MS = 10000;
const IDLE_MS = 30000;
const WIKI = '/admin/wiki/tuning';

const hours = (s: number | null) => (s === null ? DASH : s < 5400 ? `${Math.round(s / 60)} min` : s < 2 * 86400 ? `${(s / 3600).toFixed(1)} h` : `${(s / 86400).toFixed(1)} days`);
const val = (v: ParamValue) => (v === null || v === undefined ? 'not set' : typeof v === 'number' && !Number.isInteger(v) ? String(Number(v.toPrecision(4))) : String(v));
const decisionText = (d: string | null) =>
  d === 'replaced' ? 'the gate would replace the served values' : d === 'reverted' ? 'the gate would serve the untuned defaults' : d === 'kept' ? 'the gate keeps what is served' : d ?? DASH;

// Behind the page title's "?": what a run is, where it goes, what Apply does
const PAGE_HELP = (
  <>
    <p>One tuner on one game, run beside the schedule. One run at a time per worker; a run can take hours.</p>
    <p>
      Deep learning runs on the GPU worker, in the same queue as the deep-learning <Link to="/admin/backtests">backtests</Link>; without a GPU worker it cannot start.
      Statistics, boosting, ensemble, quantum and RL run on the DL360, in the same queue as its backtests. The DL360 is switched on for them; when it does not come up, or
      none is set up, the run goes to this server (<Link to={`${WIKI}#where-a-run-goes`}>where a run goes</Link>).
    </p>
    <p>
      When a study ends, its drawer shows the gate&apos;s verdict (this run&apos;s best trial against the served values and the untuned defaults, re-scored on the same
      draws) and the values it would write. Apply writes them into bestParams for that game on this server; the next run serves them, and its commit includes the file
      (<Link to={`${WIKI}#record-only-and-apply`}>record only, and Apply</Link>).
    </p>
  </>
);

// A worker's state under the page head (18 Dec 2026): what runs there, the machine, and its queue as chips
function Lane({ what, name, l, none }: { what: string; name: string; l: HyperoptLane; none: string }) {
  return (
    <span className="sgroup">
      <span className="mut">{what}</span>
      {l.configured ? (
        <>
          <span>
            {name}
            {l.host ? ` ${l.host}` : ''}
          </span>
          {l.running ? <Chip>{l.local ? 'running on this server' : 'busy'}</Chip> : null}
          {l.queued ? <Chip>{l.queued} waiting</Chip> : null}
          {!l.running && !l.queued ? <Chip>queue empty</Chip> : null}
        </>
      ) : (
        <>
          <Chip kind="dim">no {name}</Chip>
          <span>{none}</span>
        </>
      )}
    </span>
  );
}

export default function HyperoptsPage() {
  const [every, setEvery] = useState(LIVE_MS);
  const poll = usePoll(getAdminHyperopts, every);
  const drawer = useParamDrawer('ho');
  const sender = useSend(poll.refresh);
  const [starting, setStarting] = useState<Partial<Hyperopt> | null>(null);
  const [stop, setStop] = useState<Hyperopt | null>(null);
  const [del, setDel] = useState<Hyperopt | null>(null);

  useEffect(() => {
    document.title = 'Hyperopts · Predictor';
  }, []);
  const d = poll.data;
  const live = Boolean(d && d.hyperopts.some((h) => h.status === 'queued' || h.status === 'running'));
  useEffect(() => setEvery(live ? LIVE_MS : IDLE_MS), [live]);

  const head = (
    <PageHead
      title="Hyperopts"
      sub={d ? `${d.hyperopts.filter((h) => h.status === 'running').length} running · ${d.hyperopts.filter((h) => h.status === 'queued').length} queued · ${d.hyperopts.length} kept` : undefined}
      meta={['Brussels time']}
      help={PAGE_HELP}
      helpMore={{ to: `${WIKI}#the-hyperopts-page`, label: 'The Hyperopts page in the wiki' }}
      aside={
        <button type="button" className="btn" onClick={() => { sender.reset(); setStarting({}); }} disabled={!d}>
          New hyperopt
        </button>
      }
    />
  );
  if (!d) {
    return (
      <div className="admin">
        {head}
        {poll.error ? <Failed error={poll.error} retry={() => void poll.refresh()} /> : <Loading />}
      </div>
    );
  }
  return (
    <div className="admin">
      {head}
      {/* the one sentence that prevents a mistake, then where each kind of run goes and what that worker is doing */}
      <p className="statusline">
        <b className="sfull">Nothing a run finds is served until you apply it.</b>
        <Lane what="Deep learning" name="GPU worker" l={d.gpu} none="cannot start" />
        <Lane what="Other tuners" name="DL360" l={d.cpu} none="run on this server" />
      </p>
      <div className="stack">
        <VarietySetting d={d} onChanged={() => void poll.refresh()} />
        {d.hyperopts.length ? (
          <HyperoptTable d={d} onOpen={drawer.open} onStop={(h) => { sender.reset(); setStop(h); }} onAgain={(h) => { sender.reset(); setStarting(h); }} onDelete={(h) => { sender.reset(); setDel(h); }} />
        ) : (
          <p className="note">No hyperopt yet.</p>
        )}
      </div>
      {drawer.value ? <HyperoptDrawer key={drawer.value} id={drawer.value} onClose={drawer.close} onChanged={() => void poll.refresh()} /> : null}
      {starting ? <HyperoptStart d={d} from={starting} sender={sender} onDone={() => setStarting(null)} /> : null}
      {del ? (
        <Confirm
          title={`Delete the hyperopt of ${rowText(del)} on ${del.game}`}
          action="Delete"
          danger
          busy={sender.busy}
          error={sender.error}
          onConfirm={() => void sender.send(`/api/admin/hyperopts/${encodeURIComponent(del.id)}/delete`).then((done) => { if (done) setDel(null); })}
          onCancel={() => setDel(null)}
          lines={[
            `The run of ${stamp(del.requestedAt)} (${settingsText(del)}) leaves this list: its record, result and log are deleted. This cannot be undone.`,
            startsFresh(d.tuners[del.tuner], del.model)
              ? 'Its trials stay in the study on the worker until the next run of this row, which starts it fresh.'
              : 'Its trials stay in the study on the worker: the next run of this row still learns from them.',
            ...(del.applied || Object.keys(del.appliedStudies).length ? ['Values were applied from this run: they stay in bestParams and keep being served; only the record of where they came from goes.'] : []),
          ]}
        />
      ) : null}
      {stop ? (
        <Confirm
          title={stop.status === 'running' ? `Stop the hyperopt of ${rowText(stop)} on ${stop.game}` : `Cancel the hyperopt of ${rowText(stop)} on ${stop.game}`}
          action={stop.status === 'running' ? 'Stop' : 'Cancel hyperopt'}
          danger
          busy={sender.busy}
          error={sender.error}
          onConfirm={() => void sender.send(`/api/admin/hyperopts/${encodeURIComponent(stop.id)}/cancel`).then((done) => { if (done) setStop(null); })}
          onCancel={() => setStop(null)}
          lines={[
            stop.status === 'running'
              ? startsFresh(d.tuners[stop.tuner], stop.model)
                ? 'The trial that is running is lost, and the gate does not decide. The finished trials stay in the study on the worker; the next run starts it fresh unless you set History to continue.'
                : 'The trial that is running is lost. The finished trials stay in the study on the worker, and a run with the same settings carries on from them.'
              : 'It is taken out of the queue.',
          ]}
        />
      ) : null}
      <Toast toast={sender.toast} onClose={sender.dismiss} />
    </div>
  );
}

// What the row's tuner does with its study by itself (23 Dec 2026, hyperopts.js historyOwn): a study that scores a fixed design starts fresh every run
const startsFresh = (t: HyperoptTuner | undefined, model: string) => t?.history[model] === 'fresh';
const rowText = (h: Hyperopt) => (h.tuner === 'deeplearning' ? short(h.row) : `${h.tunerLabel}${h.model ? `: ${short(h.row)}` : ''}`);
const workerText = (h: Hyperopt) => h.where ?? (h.worker === 'cpu' ? 'the DL360' : 'the GPU worker');

// The variety line (12 Nov 2026): the setting the weekend tuning uses, and what a new hyperopt starts with
function VarietySetting({ d, onChanged }: { d: HyperoptList; onChanged: () => void }) {
  const sender = useSend(onChanged);
  const [v, setV] = useState(String(d.variety.varietyLine));
  const [ask, setAsk] = useState(false);
  const n = Number(v);
  const bad = v === '' || !Number.isFinite(n) || n < d.variety.min || n > d.variety.max ? `A percentage from ${d.variety.min} to ${d.variety.max}` : null;
  return (
    <Card
      title="Variety rule"
      meta={[`now ${d.variety.varietyLine}%`]}
      help={
        <>
          <p>
            A usable parameter set predicts new tickets; recurring numbers are fine. A candidate that gives the same ticket on this share or more is <b>input-blind</b>:
            the gate neither writes it nor serves it back, and it blocks nothing.
          </p>
          <p>Deep learning counts its validation windows (blind on at least half of its draws); the other tuners count their scored backtest draws.</p>
          <p>The weekend tuning, every four weeks, uses this line from its next run; a new hyperopt starts with it and can set its own.</p>
        </>
      }
      helpMore={{ to: `${WIKI}#the-variety-rule`, label: 'The variety rule in the wiki' }}
    >
      <div className="vline">
        <label className="field">
          <span>Line (%)</span>
          <input value={v} onChange={(e) => setV(e.target.value)} inputMode="decimal" autoComplete="off" />
        </label>
        <button type="button" className="btn" disabled={Boolean(bad) || n === d.variety.varietyLine} onClick={() => { sender.reset(); setAsk(true); }}>
          Save
        </button>
        {bad ? <span className="mut">{bad}</span> : null}
      </div>
      {ask ? (
        <Confirm
          title={`Set the variety line to ${n}%`}
          action="Save"
          busy={sender.busy}
          error={sender.error}
          onConfirm={() => void sender.send('/api/admin/hyperopts/settings', { varietyLine: n }).then((done) => { if (done) setAsk(false); })}
          onCancel={() => setAsk(false)}
          lines={[
            `From the next weekend tuning on, every tuner refuses a candidate that gives the same ticket on ${n}% or more${n < d.variety.varietyLine ? ' - a stricter line than now: more candidates are refused' : ''}.`,
            'What is served now does not change until a tuner runs.',
          ]}
        />
      ) : null}
      <Toast toast={sender.toast} onClose={sender.dismiss} />
    </Card>
  );
}

// What is scored now, from the tuner's result file (written per trial, and per draw where the tuner backtests draw by draw)
const ROLE: Record<string, string> = {
  incumbent: 'the served parameters', default: 'the untuned defaults', 'day table': 'building the keno day table', table: "backtesting the base models' score table",
};
function nowText(h: Hyperopt): string | null {
  const c = h.study?.current ?? null;
  if (!c) return null;
  const ev = (c as { evaluated?: unknown; of?: unknown }).evaluated;
  const of = (c as { evaluated?: unknown; of?: unknown }).of;
  const draws = c.day !== null && c.days ? ` · ${c.day} of ${c.days} draws` : typeof ev === 'number' ? ` · ${ev}${typeof of === 'number' ? ` of ${of}` : ''} combinations evaluated` : '';
  const which = h.studies.length > 1 && h.study?.row ? `${short(h.study.row)}: ` : '';
  if (c.role === 'trial') return `${which}trial ${Math.min((h.study?.progress?.done ?? 0) + 1, h.trials)} of ${h.trials}${c.trial !== null ? ` (study trial #${c.trial})` : ''}${draws}`;
  if (c.role === 'day table' || c.role === 'table') return `${which}${ROLE[c.role]}${draws}`;
  return `${which}the gate: scoring ${ROLE[c.role] ?? c.role}${draws}`;
}

function StatusCell({ h }: { h: Hyperopt }) {
  const p = h.study?.progress ?? null;
  if (h.status === 'running') {
    // a trial stopped under memory pressure is run again and counted twice by the tuner: never "5 of 4"
    const done = p ? Math.min(p.done, h.trials) : 0;
    const c = h.study?.current ?? null;
    const gate = h.study?.status === 'gate' || (c !== null && c.role !== 'trial' && c.role !== 'day table' && c.role !== 'table');
    // trials: the finished ones plus the share of the running one's draws; the gate: its reference's draws
    const frac = c && c.days && c.day !== null ? Math.min(1, c.day / c.days) : 0;
    const max = gate ? 1 : h.trials || 1;
    const value = gate ? frac : Math.min(max, done + (c && c.role === 'trial' ? frac : 0));
    const elapsed = h.startedAt ? ` · running ${hours((Date.now() - Date.parse(h.startedAt)) / 1000)}` : '';
    const where = h.where === 'this server' ? ' · on this server' : '';
    return (
      <div className="progress">
        <progress max={max} value={value} aria-label={nowText(h) ?? `${done} of ${h.trials} trials`} />
        <span className="sub">
          {h.phase ??
            (nowText(h) ? `${nowText(h)}${elapsed}${where}` : gate ? `${done} of ${h.trials} trials · the gate is scoring the references` : `${done} of ${h.trials} trials${elapsed}${where}`)}
        </span>
      </div>
    );
  }
  if (h.status === 'queued') return <span>{h.phase ?? `queued for ${workerText(h)}${h.place ? `, number ${h.place}` : ''}`}</span>;
  return (
    <span>
      <Chip kind={h.status === 'done' ? 'flat' : h.status === 'failed' || h.status === 'ended' || h.status === 'lost' ? 'down' : 'dim'}>{h.status}</Chip>
      {h.error ? <span className="sub">{h.error}</span> : null}
    </span>
  );
}

function ResultCell({ h }: { h: Hyperopt }) {
  const s = h.study;
  const nApplied = Object.keys(h.appliedStudies).length;
  if (h.applied && h.studies.length <= 1) return <span>applied by {h.applied.by} · {stamp(h.applied.at)} <span className="sub">{h.applied.what === 'gate' ? "the gate's result" : "this run's best, against the gate"}, {h.applied.keys} values</span></span>;
  if (!s) return <span className="mut">{DASH}</span>;
  if (h.studies.length > 1 && h.studies.every((x) => x.status === 'done')) {
    return (
      <span>
        {h.studies.map((x) => `${short(x.row ?? x.key)} ${x.decision ?? DASH}`).join(' · ')}
        <span className="sub">{nApplied ? `${nApplied} of ${h.studies.length} applied` : 'not applied'}</span>
      </span>
    );
  }
  const best = s.progress?.best ?? null;
  if (s.status === 'done') {
    return (
      <span>
        <b>{s.decision ?? DASH}</b> <span className="mut">not applied</span>
        {best ? <span className="sub">best trial {best.trial}: {best.score === null ? 'no score' : fixed(best.score, 4)}</span> : null}
      </span>
    );
  }
  return best ? <span>best so far {best.score === null ? 'no score' : fixed(best.score, 4)} <span className="sub">trial {best.trial}</span></span> : <span className="mut">no scored trial yet</span>;
}

const aimText = (h: Hyperopt) => (h.aim === 'variety' ? `aim variety${h.lossTolerance !== null ? ` (tolerance ${h.lossTolerance})` : ''}` : h.aim === 'skill' ? 'aim skill' : '');
const settingsText = (h: Hyperopt) =>
  h.tuner === 'deeplearning'
    ? `${h.trials} trials × ${h.days} draws · ${h.trainSeconds} s`
    : h.tuner === 'ensemble'
      ? `${h.trials} combinations · ${h.days} draws`
      : `${h.trials} trials × ${h.days} draws`;

function HyperoptTable({ d, onOpen, onStop, onAgain, onDelete }: {
  d: HyperoptList; onOpen: (id: string) => void; onStop: (h: Hyperopt) => void; onAgain: (h: Hyperopt) => void; onDelete: (h: Hyperopt) => void;
}) {
  return (
    // the page head carries the title and the counts (18 Dec 2026): the card says only what the page head does not
    <Card title="Runs" meta={['newest first']} flush>
      <table className="tbl stk">
        <thead>
          <tr>
            <th>Tuner</th>
            <th>Game</th>
            <th>Settings</th>
            <th>Status</th>
            <th>Result</th>
            <th>Requested</th>
            <th aria-label="Action" />
          </tr>
        </thead>
        <tbody>
          {d.hyperopts.map((h) => (
            <tr key={h.id}>
              <td data-l="Tuner">
                <button type="button" className="linkbtn" onClick={() => onOpen(h.id)}>
                  {rowText(h)}
                </button>
                {h.tuner === 'deeplearning' ? <span className="sub">deep learning</span> : null}
              </td>
              <td data-l="Game">{h.game}</td>
              <td data-l="Settings" className="mut">
                {settingsText(h)}
                {/* the run's settings as text; what sets this run apart from a plain one as chips */}
                <span className="sub">
                  gate {h.gate ? `${h.gateSeMargin} SE` : 'off'}
                  {h.varietyLine !== null ? ` · variety ${h.varietyLine}%` : ''}
                  {h.aim ? ` · ${aimText(h)}` : ''}
                  {/* the chip only where the run did other than its tuner does by itself (23 Dec 2026) */}
                  {h.fresh && !startsFresh(d.tuners[h.tuner], h.model) ? <> <Chip>{h.historyFrom ? 'started fresh' : 'fresh'}</Chip></> : null}
                  {!h.fresh && startsFresh(d.tuners[h.tuner], h.model) ? <> <Chip>history kept</Chip></> : null}
                  {h.ranges.length ? <> <Chip>{`${h.ranges.length} range${h.ranges.length === 1 ? '' : 's'} changed`}</Chip></> : h.studyTag ? <> <Chip>own study</Chip></> : null}
                </span>
              </td>
              <td data-l="Status">
                <StatusCell h={h} />
              </td>
              <td data-l="Result">
                <ResultCell h={h} />
              </td>
              {/* when it was asked for, not when it ran (18 Dec 2026): a run can wait in the queue for hours; who asked
                  and when it ran are in the drawer's Run section */}
              <td data-l="Requested" className="mut">
                {stamp(h.requestedAt)}
              </td>
              <td>
                <span className="acts">
                  {h.status === 'running' || h.status === 'queued' ? (
                    <button type="button" className="btn sm danger" onClick={() => onStop(h)}>
                      {h.status === 'running' ? 'Stop' : 'Cancel'}
                    </button>
                  ) : (
                    <>
                      <button type="button" className="btn sm" onClick={() => onAgain(h)} disabled={h.worker === 'gpu' && !d.gpu.configured}>
                        Run again
                      </button>
                      <button type="button" className="btn sm" onClick={() => onDelete(h)}>
                        Delete
                      </button>
                    </>
                  )}
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </Card>
  );
}

// What each tuner's run does, for the form
const ABOUT: Record<string, string> = {
  deeplearning: 'HyperoptDeepLearning.py on the GPU worker: each trial retrains the model on the newest draws with its suggested values.',
  statistics: 'HyperoptStatistics.py on the DL360: each trial backtests the strategy over the last draws with its suggested values and scores a cautious lower bound of its hits or capped profit.',
  boost: 'HyperoptBoost.py on the DL360: each trial backtests the boosting model walk-forward over the last draws (refitting every few draws) and scores a cautious lower bound of its hits or capped profit. Slow trials are pruned.',
  ensemble: 'HyperoptEnsemble.py on the DL360: searches which rows SubsetEnsemble Model votes over, scored on the stored predictions of the last draws. Minutes, not hours.',
  quantum: 'HyperoptQuantum.py on the DL360: backtests the base models once (cached between runs), then tunes the meta-learner rows (quantum kernel, quantum VQC, classical SVM) on a holdout of those draws.',
  rlticket: 'HyperoptRLTicket.py on the DL360: tunes the RL Ticket row on a lottery game, or RL Position on a market, walking the last draws of the stored predictions. RL Position sizes positions: the variety rule does not apply to it.',
};
// what a deep-learning trial is scored on, per aim
const AIM_ABOUT: Record<string, string> = {
  variety: 'Aim variety: a trial scores the share of its validation windows where the ticket differs from its most common one (how much it follows the input), as long as its loss stays within the tolerance of the counts; each tolerance’s worth of loss above it costs a full point. It rewards varied tickets, not hits.',
  skill: 'Aim skill: a trial scores how much lower than the counts its validation loss is (0 = no better). This pulls a row toward the counts, so toward one fixed ticket.',
};
// Behind the "?" beside each number field's name (18 Dec 2026). Trials and draws (23 Dec 2026): the tuners' own tables unless another number is typed.
const HELP: Record<string, string> = {
  trials: 'Points of the row’s fixed design: the same settings every run, queued instead of sampled, so each configuration is scored on new draws run after run. Left alone, the tuner uses the row’s own count.',
  days: 'Draws each trial and the gate’s references are backtested on; the lockbox draws among them are not scored. Left alone, the tuner uses the game’s own window.',
  trainSeconds: 'Training budget of each retrain. 240 is what the daily run gives each model.',
  pruneAfterDays: 'A trial stops when its score after this many draws is below the median of the earlier trials (the first 5 never are).',
  trialTimeout: 'Wall-clock limit of one trial: a trial over it is recorded as pruned.',
  gateSeMargin: 'Standard errors the best trial must win by, on top of the allowance for being the best of several trials.',
};
// HyperoptStatistics.HAND_TRIALS (hyperopts.js STAT_HAND_TRIALS, held together by test/hyperopts.test.js)
const HAND_POINTS = 4;
// The one short line that stays under a field: a value that needs saying, never an explanation
const NOTE: Record<string, string> = { pruneAfterDays: '0 = no pruning' };
// a month game has a draw a month: the tuner keeps 24 of them as history before the first it scores (HyperoptStatistics.window_draws)
const MONTH_DAYS_NOTE = 'Months: this game has a draw a month';
const MONTH_DAYS_HELP = 'A month game has few draws: the tuner walks at most what leaves 24 months of history before the first.';
const HELP_BY: Record<string, Record<string, string>> = {
  // 23 Dec 2026: the tuners' tables of the default search (hyperopts.js `own`)
  statistics: {
    trials: 'Points of the row’s fixed design: the same settings every run, queued instead of sampled. 1 means the row has no searched setting: its one configuration is scored; when you open a range for such a row the tuner scores 4 points.',
    days: 'Draws each trial and the gate’s references are backtested on: 360 on the daily games, 300 on Lotto and EuroMillions, 150 on EuroDreams and Vikinglotto, 100 and 200 on the week games. The lockbox draws among them are not scored.',
  },
  quantum: {
    trials: 'Values of the row’s one searched setting: 4, the same every run, each the mean of three seeded fits. A higher number adds sampled trials behind them.',
    // HyperoptQuantum.TRAIN_DAY_FRACTION 0.55, TRAINER_REPORT_FRACTION 0.8
    days: 'Draws in the table of base-model scores, not the draws a trial is scored on: the lockbox draws leave it, a trial is fitted on the first 55% of the rest and scored on the next 25%; the newest 20% stay for the meta-learner’s own report.',
    trialTimeout: 'Wall-clock limit of one fit. A trial is three fits, so it may take three times this before it is recorded as pruned.',
  },
  rlticket: {
    trials: 'Learning rates tried: 4 for RL Ticket, each the mean of three seeds, 3 for RL Position; the same every run. A higher number adds sampled trials behind them.',
    days: 'Stored draws walked: 80 on keno and pick3, 40 elsewhere; the lockbox draws among them are not scored. An RL Ticket trial walks them once per seed, so its progress counts them three times.',
  },
  // 23 Dec 2026: the fixed design and the days per aim (src/DeepLearningTuning.py)
  deeplearning: {
    days: 'Draws retrained per trial: 3 under the skill aim, 5 under the variety aim. The warm-started draws barely differ, so more mostly cost time.',
  },
  ensemble: { trials: 'Row combinations the search evaluates: the stored predictions are scored, nothing is retrained.' },
};

// One field of the start form (18 Dec 2026): its name with the explanation behind a "?" beside it, the control, and
// at most one short line under it (a value or a warning in force). A <div>, not a <label>: the "?" is a button, and a
// button inside a wrapping label would become the label's control. The name is tied to the control by its id.
function Field({ id, label, help, more, note, children }: { id: string; label: string; help?: ReactNode; more?: HelpMore; note?: ReactNode; children: ReactNode }) {
  return (
    <div className="field">
      <FieldHelp label={label} htmlFor={id} more={more}>
        {help ?? null}
      </FieldHelp>
      {children}
      {note ? <small>{note}</small> : null}
    </div>
  );
}

// The form: the tuner's own arguments, with its defaults. `from` prefills it (Run again: the same settings, History on
// what the row's tuner does by itself).
// Trials and draws (23 Dec 2026): the numbers of the row's own tables, which follow the tuner, row, game and aim picked
// until someone types another one; a number left alone is not passed to the tuner (hyperopts.js `defaulted`).
// History (22 Dec 2026): one switch for every tuner - continue the row's study, or start it fresh (its trials are
// archived and removed before the run). It replaces the deep-learning form's Resume / Fresh and the ranges' Study
// choice with its "new, empty study". It opens on what the tuner does by itself (23 Dec 2026): most start their study fresh on
// every run, and "Continue" then passes --continue-history; the ensemble tuner cannot continue.
function HyperoptStart({ d, from, sender, onDone }: { d: HyperoptList; from: Partial<Hyperopt>; sender: Sender; onDone: () => void }) {
  const [tuner, setTuner] = useState(from.tuner ?? (d.gpu.configured ? 'deeplearning' : 'statistics'));
  const t = d.tuners[tuner];
  const f = t ? t.fields : {};
  // what was typed, or taken from the run that is run again; every other number is the tuner's own (base, below)
  const [typed, setTyped] = useState<Record<string, string>>(
    from.id ? Object.fromEntries(Object.keys(d.tuners[tuner]?.fields ?? {}).filter((k) => !from.defaulted?.includes(k) && (from as Record<string, unknown>)[k] !== undefined).map((k) => [k, String((from as Record<string, unknown>)[k])])) : {},
  );
  const [game, setGame] = useState(from.game ?? 'lotto');
  const rowsFor = (tk: string, g: string) => Object.keys(d.tuners[tk]?.rows ?? {}).filter((r) => !d.tuners[tk].rowGames[r] || d.tuners[tk].rowGames[r].includes(g));
  const [model, setModel] = useState(from.model ?? (tuner === 'deeplearning' ? 'transformer_model' : rowsFor(tuner, game)[0] ?? ''));
  const [variety, setVariety] = useState(String(from.varietyLine ?? d.variety.varietyLine));
  const [gate, setGate] = useState(from.gate ?? true);
  // null: nobody chose - what the row's tuner does by itself
  const [picked, setPicked] = useState<'fresh' | 'continue' | null>(null);
  const [aim, setAim] = useState<string>(from.id ? from.aim ?? 'skill' : d.aimDefault);
  const ownHistory = startsFresh(t, model) ? 'fresh' : 'continue';
  const fresh = (t?.alwaysFresh ? 'fresh' : picked ?? ownHistory) === 'fresh';
  const own = t?.own[model]?.[game];
  const [tolerance, setTolerance] = useState(String(from.lossTolerance ?? d.lossTolerance.default));
  // Search ranges (1 Dec 2026): the row's number knobs with the tuner's own minimum and maximum; only a changed one is sent
  const ranged = Boolean(d.ranged[tuner]?.includes(model));
  const [knobs, setKnobs] = useState<HyperoptKnob[]>([]);
  const [edits, setEdits] = useState<Record<string, { low: string; high: string }>>(
    Object.fromEntries((from.ranges ?? []).filter((r) => !r.choices).map((r) => [r.key, { low: String(r.low), high: String(r.high) }])),
  );
  // a list knob (6 Dec 2026): the names of the values the search may pick; none recorded = all of them
  const [picks, setPicks] = useState<Record<string, string[]>>(
    Object.fromEntries((from.ranges ?? []).filter((r) => r.choices).map((r) => [r.key, (r.choices ?? []).map(choiceName)])),
  );
  // Run again on a run that started a new study (until 22 Dec 2026) carries that study on
  const keptTag = from.studyTag?.startsWith('n') ? from.studyTag : null;
  // The row's remembered ranges (7 Dec 2026): a new run of a row on a game opens with them; Run again keeps the
  // ranges of the run it repeats. "Remember" keeps what this run uses for the row, or removes it when nothing is changed.
  const [saved, setSaved] = useState<HyperoptSaved | null>(null);
  const [remember, setRemember] = useState(false);
  // a setting the default search holds at one value (22 Dec 2026) is a line of text until it is opened here
  const [opened, setOpened] = useState<string[]>([]);
  const [openRanges, setOpenRanges] = useState(Boolean(from.ranges?.length));
  const repeats = Boolean(from.id) && tuner === from.tuner && game === from.game && model === from.model;
  useEffect(() => {
    let live = true;
    setKnobs([]);
    setSaved(null);
    setOpened([]);
    setRemember(false);
    if (ranged) {
      getAdminHyperoptSpace(tuner, game, model).then((sp) => {
        if (!live) return;
        setKnobs(sp.knobs);
        setSaved(sp.saved);
        setRemember(Boolean(sp.saved) && !repeats);
        if (repeats) return;
        const own = sp.saved?.ranges ?? [];
        setEdits(Object.fromEntries(own.filter((r) => !r.choices).map((r) => [r.key, { low: String(r.low), high: String(r.high) }])));
        setPicks(Object.fromEntries(own.filter((r) => r.choices).map((r) => [r.key, (r.choices ?? []).map(choiceName)])));
        if (own.length) setOpenRanges(true);
      }).catch(() => undefined);
    }
    return () => { live = false; };
  }, [ranged, tuner, game, model, repeats]);
  const resetRanges = () => { setEdits({}); setPicks({}); setOpened([]); };
  const rangeOf = (k: HyperoptKnob) => edits[k.key] ?? { low: String(k.low), high: String(k.high) };
  const keptOf = (k: HyperoptKnob) => (k.choices ?? []).filter((c) => !picks[k.key] || picks[k.key].includes(choiceName(c)));
  const changed = knobs.filter((k) => (k.choices ? keptOf(k).length !== k.choices.length
    : Number(rangeOf(k).low) !== k.low || Number(rangeOf(k).high) !== k.high || rangeOf(k).low === '' || rangeOf(k).high === ''));
  const held = knobs.filter((k) => isFixedKnob(k) && !opened.includes(k.key) && !changed.includes(k));
  // a row with one point whose range is opened scores four (HAND_POINTS): the form's number and its time say so
  const searches = tuner === 'statistics' && changed.some((k) => (k.choices ? keptOf(k).length > 1 : Number(rangeOf(k).low) < Number(rangeOf(k).high)));
  const base = (k: string): number | undefined => {
    if (k === 'days' && tuner === 'deeplearning') return aim === 'variety' ? d.daysByAim.variety : d.daysByAim.skill;
    if (k === 'trials' && searches && own?.trials === 1) return HAND_POINTS;
    return k === 'trials' || k === 'days' ? own?.[k] ?? f[k]?.default : f[k]?.default;
  };
  const v: Record<string, string> = Object.fromEntries(Object.keys(f).map((k) => [k, typed[k] ?? String(base(k) ?? '')]));
  const badRange = changed
    .map((k) => {
      if (k.choices) return keptOf(k).length ? null : `${k.key}: keep at least one value`;
      const { low, high } = rangeOf(k);
      const [lo, hi] = [Number(low), Number(high)];
      if (low === '' || high === '' || !Number.isFinite(lo) || !Number.isFinite(hi)) return `${k.key}: a minimum and a maximum`;
      if (k.integer && !(Number.isInteger(lo) && Number.isInteger(hi))) return `${k.key}: whole numbers`;
      if (lo > hi) return `${k.key}: the minimum is above the maximum`;
      if (k.log && lo <= 0) return `${k.key}: a minimum above 0`;
      return null;
    })
    .find(Boolean) ?? null;
  const tn = Number(tolerance);
  const isVariety = tuner === 'deeplearning' && aim === 'variety';
  const pickTuner = (tk: string) => {
    setTuner(tk);
    setTyped({});
    setPicked(null);
    const games = d.tuners[tk].games;
    const g = games.includes(game) ? game : games[0];
    setGame(g);
    setModel(tk === 'deeplearning' ? 'transformer_model' : rowsFor(tk, g)[0] ?? '');
  };
  const pickGame = (g: string) => {
    setGame(g);
    if (!rowsFor(tuner, g).includes(model)) setModel(rowsFor(tuner, g)[0] ?? '');
  };
  const set = (k: string) => (e: { target: { value: string } }) => setTyped((x) => ({ ...x, [k]: e.target.value }));
  const vn = Number(variety);
  const bad =
    Object.entries(v)
      .map(([k, s]) => {
        const fl = f[k];
        const n = Number(s);
        if (!fl) return null;
        return s === '' || !Number.isFinite(n) || (fl.integer && !Number.isInteger(n)) || n < fl.min || n > fl.max ? `${LABEL[k] ?? k}: ${fl.integer ? 'a whole number' : 'a number'} from ${fl.min} to ${fl.max}` : null;
      })
      .find(Boolean) ??
    (tuner === 'deeplearning' && Number(v.pruneAfterDays) > Number(v.days) ? 'Prune after: at most the draws per trial (0 = no pruning)' : null) ??
    (variety === '' || !Number.isFinite(vn) || vn < d.variety.min || vn > d.variety.max ? `Variety line: a percentage from ${d.variety.min} to ${d.variety.max}` : null) ??
    (ranged ? badRange : null) ??
    (isVariety && (tolerance === '' || !Number.isFinite(tn) || tn < d.lossTolerance.min || tn > d.lossTolerance.max) ? `Loss tolerance: a number from ${d.lossTolerance.min} to ${d.lossTolerance.max}` : null) ??
    (!t ? 'Pick a tuner' : t.lane === 'gpu' && !d.gpu.configured ? 'No GPU worker is set up: the deep-learning tuner runs there' : !rowsFor(tuner, game).includes(model) ? `Pick a ${t.rowWord.toLowerCase()}` : null);
  const wake = t && t.lane === 'cpu' ? 1800 : 0;
  const budget = !t ? 0 : t.fixedBudget !== null ? Math.min(d.budgetMaxSeconds, t.fixedBudget + wake)
    : Math.min(d.budgetMaxSeconds, (Number(v.trials) + (gate ? t.references : 0)) * Number(v.trialTimeout) * t.seeds + 3600 + wake + t.plantedRuns * (Number(v.trainSeconds ?? 0) + 60));
  // What "start fresh" removes (22 Dec 2026): changed ranges - and a run again of a run with a study of its own - have
  // their own study, so only that one's trials go; the row's own study, the weekend tuning's, stays.
  const ownStudy = changed.length > 0 || Boolean(keptTag && repeats);
  const freshLine = changed.length
    ? 'Start fresh: the past trials run with these ranges are archived, then removed. Those of the tuner’s own ranges stay.'
    : ownStudy
      ? 'Start fresh: the past trials of the repeated run’s own study are archived, then removed. Those of the row’s study stay.'
      : `Start fresh: the past trials of ${tuner === 'quantum' && !model ? 'all three rows' : 'this row'} are archived, then removed.`;
  const start = async () => {
    if (bad) return;
    const body: Record<string, unknown> = { tuner, model, game, gate, varietyLine: vn, history: fresh ? 'fresh' : 'continue', ...(tuner === 'deeplearning' ? { aim, ...(isVariety ? { lossTolerance: tn } : {}) } : {}) };
    Object.entries(v).forEach(([k, s]) => { body[k] = Number(s); });
    if (ranged) {
      if (changed.length) body.ranges = Object.fromEntries(changed.map((k) => [k.key, k.choices ? { choices: keptOf(k) } : { low: Number(rangeOf(k).low), high: Number(rangeOf(k).high) }]));
      if (remember && (changed.length || saved)) body.rememberRanges = true;
      if (keptTag && repeats) body.studyTag = keptTag;
    }
    const done = await sender.send<{ ok: true; message: string; id?: string }>('/api/admin/hyperopts/start', body);
    if (done) onDone();
  };
  // the fields' ids: one per form, the field's key after it
  const uid = useId();
  const field = (k: string) => {
    const month = k === 'days' && MONTH_GAMES.includes(game);
    return (
      <Field key={k} id={`${uid}${k}`} label={LABEL[k] ?? k} help={month ? MONTH_DAYS_HELP : HELP_BY[tuner]?.[k] ?? HELP[k]} note={month ? MONTH_DAYS_NOTE : (k === 'trials' || k === 'days') && base(k) !== undefined && Number(v[k]) !== base(k) ? `The tuner’s own: ${base(k)}` : NOTE[k]}>
        <input id={`${uid}${k}`} value={v[k] ?? ''} onChange={set(k)} inputMode="decimal" autoComplete="off" />
      </Field>
    );
  };
  const rows = rowsFor(tuner, game);
  const aimAbout = tuner === 'deeplearning' ? AIM_ABOUT[aim] : undefined;
  return (
    <Confirm
      title={from.id ? `Run again: ${rowText(from as Hyperopt)} on ${from.game}` : 'Start a hyperopt'}
      action="Start hyperopt"
      busy={sender.busy}
      error={sender.error ?? bad}
      disabled={Boolean(bad)}
      onConfirm={() => void start()}
      onCancel={onDone}
      // what the chosen tuner and aim do sits behind the title's "?"; the lines keep what starting costs (18 Dec 2026)
      help={
        ABOUT[tuner] ? (
          <>
            <p>{ABOUT[tuner]}</p>
            {aimAbout ? <p>{aimAbout}</p> : null}
            {t && t.fixedBudget === null ? (
              <p>
                The time shown is the most the run may take: every trial at its time limit{gate && t.references ? ', plus the gate’s reference runs' : ''}{t.plantedRuns ? ', plus the planted control' : ''}
                {wake ? ', plus half an hour to switch the DL360 on' : ''}.
              </p>
            ) : null}
          </>
        ) : undefined
      }
      helpMore={{ to: `${WIKI}#the-hyperopts-page`, label: 'The Hyperopts page in the wiki' }}
      lines={[
        'Nothing is served until you apply the result.',
        `At most ${hours(budget)}. The ${t && t.lane === 'cpu' ? 'statistical and boosting' : 'deep-learning'} backtests wait behind it.`,
        ...(fresh ? [freshLine] : []),
      ]}
    >
      <label className="field">
        <span>Tuner</span>
        <select value={tuner} onChange={(e) => pickTuner(e.target.value)} disabled={Boolean(from.id)}>
          {Object.entries(d.tuners).map(([k, x]) => (
            <option key={k} value={k}>
              {x.label}
            </option>
          ))}
        </select>
      </label>
      <label className="field">
        <span>Game</span>
        <select value={game} onChange={(e) => pickGame(e.target.value)}>
          {(t?.games ?? []).map((g) => (
            <option key={g} value={g}>
              {g}
            </option>
          ))}
        </select>
      </label>
      {t && Object.keys(t.rows).length > 1 ? (
        <label className="field">
          <span>{t.rowWord}</span>
          <select value={model} onChange={(e) => setModel(e.target.value)}>
            {rows.map((m) => (
              <option key={m} value={m}>
                {short(t.rows[m])}
              </option>
            ))}
          </select>
          {/* a cost, so it stays in view */}
          {tuner === 'deeplearning' ? <small>LSTM, TCN and unified: hours a study. Transformer, GNN and autoencoder: about ten times faster.</small> : null}
        </label>
      ) : t ? (
        <p className="line mut">Rows: {t.rows[model] ?? Object.values(t.rows)[0]} (every one the tuner has for this game).</p>
      ) : null}
      {Object.keys(f).filter((k) => k !== 'gateSeMargin').map((k) => field(k))}
      <Field
        id={`${uid}gate`}
        label="Gate"
        help="On: the served values and the untuned defaults are scored on the same draws as this run’s best trial. Off: the run reports its best trial only."
        more={{ to: `${WIKI}#the-gate-srctuninggatepy`, label: 'The gate in the wiki' }}
      >
        <select id={`${uid}gate`} value={gate ? 'on' : 'off'} onChange={(e) => setGate(e.target.value === 'on')}>
          <option value="on">On</option>
          <option value="off">Off</option>
        </select>
      </Field>
      {gate && f.gateSeMargin ? field('gateSeMargin') : null}
      {!(tuner === 'rlticket' && !['lotto', 'euromillions', 'eurodreams', 'vikinglotto', 'jokerplus', 'pick3', 'keno'].includes(game)) ? (
        <Field
          id={`${uid}variety`}
          label="Variety line (%)"
          note={`Setting: ${d.variety.varietyLine}%`}
          help={`A candidate that gives the same ticket on this share or more${tuner === 'deeplearning' ? ' of its validation windows, on at least half of its draws,' : ' of its scored draws'} is input-blind: never written or served back.`}
          more={{ to: `${WIKI}#the-variety-rule`, label: 'The variety rule in the wiki' }}
        >
          <input id={`${uid}variety`} value={variety} onChange={(e) => setVariety(e.target.value)} inputMode="decimal" autoComplete="off" />
        </Field>
      ) : null}
      {ranged && knobs.length ? (
        <details className="ranges" open={openRanges} onToggle={(e) => setOpenRanges((e.currentTarget as HTMLDetailsElement).open)}>
          <summary>
            Search ranges <span className="mut">{changed.length ? `${changed.length} changed` : 'the tuner’s own'}</span>
          </summary>
          {/* the warning in force stays in view; the rest of the block's reading behind its "?" (18 Dec 2026) */}
          <FieldHelp label={<span>Outside the tuner’s own range is untested: a trial may fail or run long.</span>} title="the search ranges" more={{ to: `${WIKI}#search-ranges`, label: 'Search ranges in the wiki' }}>
            A list is held to the ticked values. The gate still scores what is served and the defaults as they are.
          </FieldHelp>
          <div className="rangeline head">
            <span>Setting</span>
            <span>Minimum</span>
            <span>Maximum</span>
          </div>
          {knobs.filter((k) => !held.includes(k)).map((k) => {
            const r = rangeOf(k);
            const on = changed.includes(k);
            const edit = (side: 'low' | 'high') => (e: { target: { value: string } }) => setEdits((x) => ({ ...x, [k.key]: { ...rangeOf(k), [side]: e.target.value } }));
            if (k.choices) {
              const kept = keptOf(k).map(choiceName);
              const toggle = (name: string) => setPicks((x) => ({ ...x, [k.key]: kept.includes(name) ? kept.filter((n) => n !== name) : [...kept, name] }));
              return (
                <div key={k.key} className={on ? 'rangeline list on' : 'rangeline list'}>
                  <span>
                    <code>{k.key}</code>
                    <small>a list: tick the values to keep{on ? ` · ${kept.length} of ${k.choices.length} kept` : ''}</small>
                  </span>
                  <span className="rangepicks">
                    {k.choices.map(choiceName).map((name) => (
                      <label key={name}>
                        <input type="checkbox" checked={kept.includes(name)} onChange={() => toggle(name)} /> {name}
                      </label>
                    ))}
                  </span>
                </div>
              );
            }
            return (
              <div key={k.key} className={on ? 'rangeline on' : 'rangeline'}>
                <span>
                  <code>{k.key}</code>
                  <small>
                    {k.integer ? 'whole number' : 'number'}
                    {k.step ? `, steps of ${k.step}` : ''}
                    {k.log ? ', log scale' : ''}
                    {isFixedKnob(k) ? ` · the tuner holds it at ${k.low}` : on ? ` · tuner’s own ${k.low} to ${k.high}` : ''}
                  </small>
                </span>
                <input value={r.low} onChange={edit('low')} inputMode="decimal" autoComplete="off" aria-label={`${k.key} minimum`} />
                <input value={r.high} onChange={edit('high')} inputMode="decimal" autoComplete="off" aria-label={`${k.key} maximum`} />
              </div>
            );
          })}
          {held.length ? (
            <>
              <FieldHelp label={<span>Fixed: the default search holds these at one value.</span>} title="the fixed settings" more={{ to: `${WIKI}#search-ranges`, label: 'Search ranges in the wiki' }}>
                <p>Not searched: in the review of past trials their values made no difference, or the tuner has one value only. The gate still scores another value that is served as it is.</p>
                <p>
                  A number: Open gives it a minimum and a maximum for this run. A list is opened on the command line, where the tuner has other values for it:{' '}
                  <code>
                    python3 {t?.script} -g {game} --save false --study-tag mine --choices name,2,first,second
                  </code>
                  .
                </p>
              </FieldHelp>
              {held.map((k) => (
                <div key={k.key} className="rangeline fixed">
                  <span>
                    <code>{k.key}</code>
                    <small>
                      fixed at {k.choices ? choiceName(k.choices[0]) : k.low}
                      {k.choices ? ' · a list' : ''}
                    </small>
                  </span>
                  {k.choices ? null : (
                    <button type="button" className="btn sm" onClick={() => setOpened((x) => [...x, k.key])} aria-label={`Open ${k.key}`}>
                      Open
                    </button>
                  )}
                </div>
              ))}
            </>
          ) : null}
          <div className="rangekeep">
            <label>
              <input type="checkbox" checked={remember} onChange={(e) => setRemember(e.target.checked)} /> Remember for this row on {game}
            </label>
            <button type="button" className="btn" onClick={resetRanges} disabled={!changed.length && !opened.length}>
              Reset to the tuner’s own
            </button>
          </div>
          {saved ? (
            <small className="mut">
              Remembered{saved.by ? ` by ${saved.by}` : ''}{saved.at ? ` on ${saved.at.slice(0, 10)}` : ''}: a new run of this row opens with them.
              {remember ? (changed.length ? ' This run replaces them with the ranges above.' : ' Starting now removes them.') : ' This run leaves them as they are.'}
            </small>
          ) : remember && changed.length ? (
            <small className="mut">The next new run of this row opens with these ranges.</small>
          ) : null}
        </details>
      ) : null}
      {tuner === 'deeplearning' ? (
        <Field
          id={`${uid}aim`}
          label="Aim"
          help={
            <>
              {Object.entries(d.aims).map(([k, text]) => (
                <p key={k}>{text}.</p>
              ))}
              <p>Each aim has its own study on the worker: the first variety run of a row starts without earlier trials.</p>
            </>
          }
          more={{ to: `${WIKI}#the-aim`, label: 'The aim in the wiki' }}
        >
          <select
            id={`${uid}aim`}
            value={aim}
            onChange={(e) => {
              setAim(e.target.value);
            }}
          >
            {Object.entries(d.aims).map(([k, text]) => (
              <option key={k} value={k}>
                {aimName(text)}
              </option>
            ))}
          </select>
        </Field>
      ) : null}
      {isVariety ? (
        <Field
          id={`${uid}tolerance`}
          label="Loss tolerance (nats)"
          note={`${d.lossTolerance.default} fits pick3; a game with more numbers may need another value.`}
          help="How much worse than the counts the validation loss may be before it costs score. Pick3’s UnifiedLstmGruTcn row sits near 0.02."
        >
          <input id={`${uid}tolerance`} value={tolerance} onChange={(e) => setTolerance(e.target.value)} inputMode="decimal" autoComplete="off" />
        </Field>
      ) : null}
      <Field
        id={`${uid}history`}
        label="History"
        help={
          <>
            {t?.alwaysFresh ? (
              <p>This tuner starts its study fresh on every run: it lists the row combinations it scored, and no run reads the earlier ones.</p>
            ) : (
              <>
                <p>
                  {ownHistory === 'fresh'
                    ? 'By itself this tuner starts the row’s study fresh on every run: it scores the same fixed points each time and reads no earlier trial.'
                    : 'By itself this tuner continues the row’s study.'}
                </p>
                <p>
                  <b>Continue</b>: {ownHistory === 'fresh' ? 'the earlier trials stay in the study beside this run’s, unless they do not fit this run’s settings.' : 'the earlier trials of this row stay in the study.'}
                  {changed.length ? ' These ranges have a study of their own: its trials, not those of the tuner’s own ranges.' : keptTag && repeats ? ' Here: the separate study the repeated run started.' : ''}
                  {tuner === 'deeplearning' ? ' An unfinished run with these settings carries on where it stopped.' : ''}
                </p>
                <p>
                  <b>Start fresh</b>: {ownStudy ? 'that study’s' : 'the row’s'} past trials are archived on the machine that runs it and removed before the run
                  {tuner === 'deeplearning' || ownStudy || ownHistory === 'fresh' ? '' : '; the weekend tuning follows the first time it tunes this row'}.
                  {ownStudy ? ' The trials of the row’s own study stay.' : ''} What is served and the gate’s records stay.
                </p>
              </>
            )}
          </>
        }
        more={{ to: `${WIKI}#what-a-rerun-continues`, label: 'Continue or start fresh in the wiki' }}
      >
        <select id={`${uid}history`} value={fresh ? 'fresh' : 'continue'} onChange={(e) => setPicked(e.target.value === 'fresh' ? 'fresh' : 'continue')} disabled={Boolean(t?.alwaysFresh)}>
          <option value="continue">Continue{ownHistory === 'continue' ? ' (the tuner’s own)' : ''}</option>
          <option value="fresh">Start fresh{ownHistory === 'fresh' ? ' (the tuner’s own)' : ''}</option>
        </select>
      </Field>
    </Confirm>
  );
}
// the units a hint used to carry are in the name (18 Dec 2026)
const LABEL: Record<string, string> = {
  trials: 'Trials', days: 'Draws per trial', trainSeconds: 'Training seconds', pruneAfterDays: 'Prune after (draws)', trialTimeout: 'Trial time limit (s)', gateSeMargin: 'Gate margin (SE)',
};
// an aim's name on the form: the server's text up to its colon ("Variety: tickets that follow the input, ...")
const aimName = (text: string) => text.split(':')[0];

function HyperoptDrawer({ id, onClose, onChanged }: { id: string; onClose: () => void; onChanged: () => void }) {
  const load = useLoad(() => getAdminHyperopt(id), [id]);
  const h = load.kind === 'ok' ? load.data : null;
  return (
    <Drawer title={h ? `${rowText(h)} · ${h.game}` : 'Hyperopt'} sub={h ? `${settingsText(h)} · ${h.status}` : undefined} onClose={onClose}>
      {load.kind === 'loading' ? <Loading /> : null}
      {load.kind === 'error' ? <Failed error={load.error} retry={load.retry} bare /> : null}
      {h ? <DrawerBody h={h} onChanged={() => { load.retry(); onChanged(); }} /> : null}
    </Drawer>
  );
}

// The score's definition per tuner and aim, behind the study section's "?" (18 Dec 2026)
const VARIETY_SCORE_TEXT =
  'the share of validation windows with another ticket than the most common one, minus one point for each tolerance’s worth of excess loss above the tolerance; 1 = a different ticket every window within the tolerance, about 0 = one fixed ticket. The standard error is over retrains on almost the same history: a floor, not a test. The validation split contains the lockbox period.';
const SCORE_TEXT: Record<string, string> = {
  deeplearning: 'minus the mean excess loss over the counts; 0 = as good as the counts, above 0 = better. The standard error is over retrains on almost the same history: a floor, not a test. The validation split contains the lockbox period.',
  statistics: 'a cautious lower bound of hits, capped profit per bet or (markets) log-score over the scored draws, lockbox draws left out.',
  boost: 'a cautious lower bound of hits or capped profit per bet over the scored draws, lockbox draws left out.',
  ensemble: 'the vote’s cautious lower bound over the stored draws, lockbox draws left out.',
  quantum: 'hits on the holdout draws of the base models’ table.',
  rlticket: 'the paper money of the stakes over the stored draws.',
};
// What qualifies the three scores, in a few words, on their own line: the scale and the limits of the figure
const DL_LIMITS = 'standard error a floor, not a test · validation includes the lockbox period';
const VARIETY_SCORE_NOTE = `1 = another ticket every window, 0 = one fixed ticket · ${DL_LIMITS}`;
const SCORE_NOTE: Record<string, string> = {
  deeplearning: `0 = as good as the counts · ${DL_LIMITS}`,
  statistics: 'a cautious lower bound · lockbox draws left out',
  boost: 'a cautious lower bound · lockbox draws left out',
  ensemble: 'a cautious lower bound · lockbox draws left out',
  quantum: 'hits on the holdout draws',
  rlticket: 'paper money of the stakes',
};
// the rule's words for a gate record that names the rule without them
const VARIETY_RULE = 'a candidate that gives the same ticket on 95% or more of its validation windows on at least half of its draws is neither written nor served back, and blocks nothing';

function DrawerBody({ h, onChanged }: { h: Hyperopt; onChanged: () => void }) {
  return (
    <>
      <Section title="Run">
        <p className="line">
          Started by {h.by} {stamp(h.requestedAt)}
          {h.startedAt ? ` · ran from ${stamp(h.startedAt)}` : ''}
          {h.finishedAt ? ` to ${stamp(h.finishedAt)}` : ''}
          {h.where ? ` · on ${h.where}` : ''}
          {h.error ? <span className="mut"> · {h.error}</span> : null}
        </p>
        <p className="line mut">
          {h.tunerLabel}: {settingsText(h)}
          {h.tuner === 'deeplearning' ? `, pruning ${h.pruneAfterDays ? `after ${h.pruneAfterDays} draws` : 'off'}` : ''}
          {h.trialTimeout ? `, ${Math.round(h.trialTimeout / 60)} min a trial at most` : ''}, gate {h.gate ? `on (${h.gateSeMargin} SE)` : 'off'}
          {h.varietyLine !== null ? `, variety line ${h.varietyLine}%` : ''}
          {h.aim ? `, ${aimText(h)}` : ''}
          {h.fresh ? (h.historyFrom ? ', history: start fresh' : ', fresh') : ', history: continue'} · budget {hours(h.budget)}
        </p>
        {h.ranges.length || h.studyTag ? (
          <p className="line mut">
            {h.ranges.length ? `Search ranges changed: ${h.ranges.map((r) => (r.choices ? `${r.key} from ${r.choices.map(choiceName).join(' / ')} (tuner’s own ${(r.defaultChoices ?? []).map(choiceName).join(' / ')})` : `${r.key} ${r.low} to ${r.high} (tuner’s own ${r.defaultLow} to ${r.defaultHigh})`)).join(', ')}. ` : ''}
            {h.studyTag ? (h.studyTag.startsWith('n') ? 'In a study of its own, started empty by a run before 22 Dec 2026.' : 'In the study of these ranges.') : ''}
          </p>
        ) : null}
        {h.status === 'running' && nowText(h) ? (
          <p className="line">
            Now: {nowText(h)}
            {h.study?.current?.at ? <span className="mut"> · updated {stamp(h.study.current.at)}</span> : null}
          </p>
        ) : null}
      </Section>
      {h.studies.length ? h.studies.map((s) => <StudySection key={s.key} h={h} s={s} many={h.studies.length > 1} onChanged={onChanged} />) : null}
      <LogSection id={h.id} live={h.status === 'running'} />
    </>
  );
}

function StudySection({ h, s, many, onChanged }: { h: Hyperopt; s: HyperoptStudy; many: boolean; onChanged: () => void }) {
  const row = s.row ?? h.row;
  const records = s.rows && Object.keys(s.rows).length ? Object.entries(s.rows) : s.record ? [[row, s.record] as [string, Record<string, unknown>]] : [];
  const states = s.progress?.states ?? {};
  const applied = h.appliedStudies[s.key] ?? (!many ? h.applied : null);
  const apply = h.apply[s.key] ?? null;
  // Behind the section's "?" (18 Dec 2026): what the score is and, when the gate's record states it, the variety
  // rule with this run's line. The figures, the decision and the chips stay in view.
  const scoreText = h.aim === 'variety' ? VARIETY_SCORE_TEXT : SCORE_TEXT[h.tuner];
  const ruled = records.map(([, r]) => r.variety as { rule?: string } | undefined).find(Boolean);
  return (
    <>
      <Section
        title={many ? short(row) : 'Study'}
        help={
          scoreText || ruled || s.planted ? (
            <>
              {scoreText ? (
                <p>
                  <b>Score</b>: {scoreText}
                </p>
              ) : null}
              {ruled ? (
                <p>
                  <b>Variety rule</b>: {ruled.rule ?? VARIETY_RULE}.
                </p>
              ) : null}
              {s.planted ? (
                <p>
                  <b>Planted control</b>: {PLANTED_TEXT}
                </p>
              ) : null}
            </>
          ) : undefined
        }
        helpMore={{ to: `${WIKI}#the-gate-srctuninggatepy`, label: 'The gate in the wiki' }}
      >
        <p className="line">
          {s.status === 'done' ? 'Done' : s.status === 'gate' ? 'The gate is scoring the references' : s.status === 'failed' ? 'Failed' : s.status === 'skipped' ? `Skipped${s.reason ? `: ${s.reason}` : ''}` : s.status}
          {s.progress ? ` · ${Math.min(s.progress.done, s.wanted ?? h.trials)} of ${s.wanted ?? h.trials} trials done` : ''}
          {Object.keys(states).length ? ` (${Object.entries(states).map(([k, x]) => `${x} ${k.toLowerCase()}`).join(', ')})` : ''}
          {s.progress?.best ? ` · best trial ${s.progress.best.trial} at ${s.progress.best.score === null ? 'no score' : fixed(s.progress.best.score, 4)}` : ''}
          {s.error ? <span className="mut"> · {s.error}</span> : null}
        </p>
        {/* History (22 Dec 2026): this run found the study due a fresh start - its own, or one asked for since the study's trials */}
        {s.history ? (
          <p className="line">
            Started fresh: {s.history.archivedTrials ? `${s.history.archivedTrials} earlier trials archived and removed` : 'no earlier trials'}
            {s.history.archive ? <span className="mut"> · {s.history.archive}</span> : null}
          </p>
        ) : null}
        {s.status === 'done' ? (
          <>
            <p className="line">
              <b>{decisionText(s.decision)}</b>
              {s.reason ? <span className="mut"> · {s.reason}</span> : null}
            </p>
            {records.map(([name, r]) => (
              <div key={name}>
                {records.length > 1 ? <p className="line"><b>{short(name)}</b>: {String(r.decision ?? DASH)}</p> : null}
                <GateLine h={h} r={r} />
                <Variety r={r} />
              </div>
            ))}
            {s.planted ? <PlantedLine c={s.planted} /> : null}
          </>
        ) : null}
      </Section>
      {applied ? (
        <Section title={many ? `Applied: ${short(row)}` : 'Applied'}>
          <p className="line">
            {applied.keys} values written to bestParams_{h.game}.json by {applied.by} {stamp(applied.at)} ({applied.what === 'gate' ? "the gate's result" : "this run's best trial, against the gate"}).
          </p>
        </Section>
      ) : apply ? (
        <ApplySection h={h} s={s} a={apply} onChanged={onChanged} />
      ) : null}
    </>
  );
}

// The planted control of a study's result (23 Dec 2026; src/PlantedControl.py): the settings this run would write - the
// gate's, or this run's best trial when the gate kept what is served - trained on histories with a known dependency.
// One line: the verdict and the seeds behind it; what it means is behind the section's "?".
const PLANTED_TEXT =
  "the settings this run would write were trained on made-up histories that hold a known dependency (each position's next value follows the previous one with probability rho), three seeds each, a fresh day and a warm-started one. 'Blind at these settings' means the strongest one (rho 0.5) was not learned: a 'counts-only' reading of the row at these settings says nothing about the draws. A pass says only that a dependency of that kind and size would be seen.";
export function plantedCells(c: PlantedControl): string {
  return c.cells.map((x) => `${x.plant === 'null' ? 'fair history' : `${x.plant === 'cross' ? 'cross-position' : 'lag-1'} rho ${x.rho}`}: ${x.learns} of ${x.seeds} seeds learned`).join(' · ');
}
function PlantedLine({ c }: { c: PlantedControl }) {
  if (c.status === 'error' || c.status === 'not run') {
    return (
      <p className="line mut">
        Planted control: {c.status === 'error' ? 'could not be run' : 'not run'}
        {c.note ? ` · ${c.note}` : ''}
      </p>
    );
  }
  return (
    <p className={c.blind ? 'line warn' : 'line'} title={plantedCells(c)}>
      Planted control ({c.of === 'gate' ? "the gate's result" : "this run's best trial"}): <b>{c.verdict}</b>
      <span className="mut"> · {plantedCells(c)}</span>
      {c.outdated === 'code' ? <span className="mut"> · made before the row&apos;s code changed</span> : null}
      {c.outdated === 'network' ? <span className="mut"> · on Pick3-shaped draws; on this game the row is a different network</span> : null}
    </p>
  );
}

// The gate's three scores as labelled figures (18 Dec 2026), and under them the one line that qualifies them: the
// draws they share, the scale and the limits. The score's definition is behind the section's "?".
function GateLine({ h, r }: { h: Hyperopt; r: Record<string, unknown> }) {
  const n = (k: string) => (typeof r[k] === 'number' ? (r[k] as number) : null);
  const fig = (label: string, x: number | null, none: string) => (
    <div>
      <dt>{label}</dt>
      <dd className={x === null ? 'mut' : undefined}>{x === null ? none : fixed(x, 4)}</dd>
    </div>
  );
  const note = h.aim === 'variety' ? VARIETY_SCORE_NOTE : SCORE_NOTE[h.tuner];
  return (
    <>
      <dl className="figs">
        {fig('Best trial of this run', n('challenger'), DASH)}
        {fig('Served values', n('incumbent'), 'not scored')}
        {fig('Untuned defaults', n('default'), 'not scored')}
      </dl>
      <p className="line mut">
        Score on the same {n('window_days') ?? h.days} draws, higher is better{note ? ` · ${note}` : ''}
      </p>
    </>
  );
}

// Variety (11-12 Nov 2026): how often each candidate gave the same ticket. Deep learning: across a draw's
// validation windows (input-blind at the line or more on at least half of its draws) and, since 13 Nov 2026, across
// its backtested draws as well (input-blind at the line or more, the other tuners' measure); the other tuners: across the
// scored backtest draws (input-blind at the line or more). The line is a setting (the run's own value is in
// the record). An input-blind candidate is neither written nor served back. Records from before the rule show nothing.
type Side = {
  same_ticket_mean?: unknown; blind_days?: unknown; variety_days?: unknown; input_blind?: unknown; distinct_tickets?: unknown; tickets?: unknown;
  variety_measure?: unknown; variety_line?: unknown; draws_same_ticket?: unknown; blind_by?: unknown;
  kind?: unknown; excess_mean?: unknown; loss_tolerance?: unknown; within_tolerance?: unknown;
};
const pct = (x: number) => `${Number((x * 100).toFixed(1))}%`;
function Variety({ r }: { r: Record<string, unknown> }) {
  const sides: [string, Side | null][] = [
    ['Best trial of this run', (r.challenger_tuning as Side) ?? null],
    ['Served values', (r.incumbent_tuning as Side) ?? null],
    ['Untuned defaults', (r.default_tuning as Side) ?? null],
  ];
  const shown = sides.filter(([, s]) => s && typeof s.same_ticket_mean === 'number');
  const v = r.variety as { rule?: string; blind_trials?: number[] } | undefined;
  if (!shown.length && !v) return null;
  const num = (x: unknown) => (typeof x === 'number' ? x : null);
  // One row per candidate, one column per figure (18 Dec 2026), so the three read against each other. A column shows
  // only when a candidate has it: the blind draws for the windows measure, the loss for the variety aim. The rule
  // itself is behind the section's "?"; which trials it left out stays in view.
  const loss = (s: Side) => (s.kind === 'variety_within_tolerance' ? num(s.excess_mean) : null);
  const anyWindows = shown.some(([, s]) => s!.variety_measure !== 'draws');
  const anyLoss = shown.some(([, s]) => loss(s!) !== null);
  return (
    <>
      {shown.length ? (
        <div className="figtbl">
          <table className="tbl">
            <thead>
              <tr>
                <th>Variety</th>
                <th>Same ticket</th>
                {anyWindows ? <th>Blind draws</th> : null}
                <th>Different tickets</th>
                {anyLoss ? <th>Loss against counts</th> : null}
              </tr>
            </thead>
            <tbody>
              {shown.map(([label, side]) => {
                const s = side!;
                const byDraws = s.variety_measure === 'draws';
                const e = loss(s);
                return (
                  <tr key={label}>
                    <td>
                      {label}
                      {s.input_blind === true ? (
                        <span className="sub">
                          <Chip kind="down">
                            {Array.isArray(s.blind_by) && s.blind_by.length === 1 ? `input-blind (${s.blind_by[0] === 'draws' ? 'across draws' : 'within draws'})` : 'input-blind'}
                          </Chip>
                        </span>
                      ) : null}
                    </td>
                    <td>
                      {pct(num(s.same_ticket_mean) ?? 0)}
                      <span className="sub">{byDraws ? `of ${num(s.tickets) ?? 0} scored draws` : 'of validation windows, on average'}</span>
                      {!byDraws && num(s.draws_same_ticket) !== null ? <span className="sub">{pct(num(s.draws_same_ticket)!)} of its draws</span> : null}
                    </td>
                    {anyWindows ? <td>{byDraws ? DASH : `${num(s.blind_days) ?? 0} of ${num(s.variety_days) ?? 0}`}</td> : null}
                    <td>
                      {byDraws ? num(s.distinct_tickets) ?? 0 : num(s.tickets) ? num(s.distinct_tickets) ?? DASH : DASH}
                      {!byDraws && num(s.tickets) ? <span className="sub">over {num(s.tickets)} draws</span> : null}
                    </td>
                    {anyLoss ? (
                      <td>
                        {e === null ? (
                          DASH
                        ) : (
                          <>
                            {e >= 0 ? '+' : ''}
                            {e.toFixed(4)}
                            <span className="sub">
                              tolerance {num(s.loss_tolerance) ?? DASH}
                              {s.within_tolerance === false ? ', over it' : ''}
                            </span>
                          </>
                        )}
                      </td>
                    ) : null}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : null}
      {v && v.blind_trials && v.blind_trials.length ? (
        <p className="line mut">
          Left out as input-blind: trial{v.blind_trials.length > 1 ? 's' : ''} {v.blind_trials.join(', ')}.
        </p>
      ) : null}
    </>
  );
}

function Changes({ side }: { side: HyperoptApplySide }) {
  if (!side) return null;
  if (!side.changes.length) return <p className="line mut">Every value is already served: writing changes nothing but the gate&apos;s record.</p>;
  return (
    <table className="tbl">
      <thead>
        <tr>
          <th>Value</th>
          <th>Served now</th>
          <th>Would be</th>
        </tr>
      </thead>
      <tbody>
        {side.changes.map((c) => (
          <tr key={c.key}>
            <td>
              <code>{c.key}</code>
              {side.changedSince.includes(c.key) ? <span className="sub">changed since the run started</span> : null}
            </td>
            <td className="mut">{val(c.served)}</td>
            <td>{c.removed ? <span className="mut">removed</span> : val(c.value)}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

function ApplySection({ h, s, a, onChanged }: { h: Hyperopt; s: HyperoptStudy; a: { gate: HyperoptApplySide; challenger: HyperoptApplySide }; onChanged: () => void }) {
  const sender = useSend(onChanged);
  const [ask, setAsk] = useState<'gate' | 'challenger' | null>(null);
  const row = s.row ?? h.row;
  const side = ask === 'gate' ? a.gate : ask === 'challenger' ? a.challenger : null;
  const since = side ? side.changedSince : [];
  return (
    <Section title={h.studies.length > 1 ? `Apply: ${short(row)}` : 'Apply'}>
      {a.gate ? (
        <>
          <p className="line">If you apply the gate&apos;s result ({s.decision === 'reverted' ? 'the untuned defaults' : "this run's best trial"}):</p>
          <Changes side={a.gate} />
          <p className="line">
            <button type="button" className="btn" onClick={() => { sender.reset(); setAsk('gate'); }}>
              Apply the gate&apos;s result
            </button>
          </p>
        </>
      ) : (
        <p className="line mut">The gate keeps what is served: it has nothing to write.</p>
      )}
      {a.challenger ? (
        <>
          <p className="line">If you apply this run&apos;s best trial anyway, against the gate:</p>
          <Changes side={a.challenger} />
          <p className="line">
            <button type="button" className="btn" onClick={() => { sender.reset(); setAsk('challenger'); }}>
              Apply this run&apos;s best
            </button>
          </p>
        </>
      ) : null}
      {ask && side ? (
        <Confirm
          title={ask === 'gate' ? `Apply the gate's result to ${short(row)} on ${h.game}` : `Apply this run's best to ${short(row)} on ${h.game}`}
          action="Apply"
          danger={ask === 'challenger' || since.length > 0}
          busy={sender.busy}
          error={sender.error}
          onConfirm={() =>
            void sender.send(`/api/admin/hyperopts/${encodeURIComponent(h.id)}/apply`, { what: ask, study: s.key, anyway: since.length > 0 }).then((done) => {
              if (done) setAsk(null);
            })
          }
          onCancel={() => setAsk(null)}
          lines={[
            `${side.changes.length} values change in bestParams_${h.game}.json on this server, with the gate's record${side.rows.length > 1 ? `s of ${side.rows.join(', ')}` : ''}${ask === 'challenger' ? ' marked "applied by hand against the gate"' : ''}. The next run serves them, and its commit includes the file.`,
            since.length ? `${since.length} of them were changed on this server since the run started (${since.slice(0, 4).join(', ')}${since.length > 4 ? ', ...' : ''}): the gate compared against the old values.` : '',
            'Refused while a job is running: it may be writing the same file.',
          ]}
        />
      ) : null}
      <Toast toast={sender.toast} onClose={sender.dismiss} />
    </Section>
  );
}

function LogSection({ id, live }: { id: string; live: boolean }) {
  const poll = usePoll(() => getAdminHyperoptLog(id), live ? LIVE_MS : 3600 * 1000);
  const l = poll.data;
  return (
    <Section title="Log">
      {!l ? <Loading /> : l.text ? <pre className="logtail">{l.text.split('\n').slice(-200).join('\n')}</pre> : <p className="line mut">No output yet.</p>}
      {l && l.truncated ? <p className="line mut">The last part only: log/hyperopts/{id}.log on this server has it all.</p> : null}
    </Section>
  );
}
