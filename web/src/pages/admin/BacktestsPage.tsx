import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { getAdminBacktest, getAdminBacktests, type Backtest, type BacktestBook, type BacktestList } from '../../api';
import { DASH, fixed, short, signedFixed, stamp } from '../../format';
import { useLoad } from '../../hooks/useLoad';
import { usePoll } from '../../hooks/usePoll';
import { useSend } from '../../hooks/useSend';
import { useParamDrawer } from '../../hooks/useUrlState';
import { Card, Scroll } from '../../components/admin/Card';
import Chip from '../../components/admin/Chip';
import Confirm from '../../components/admin/Confirm';
import Drawer, { Section } from '../../components/admin/Drawer';
import { Nb } from '../../components/draws/ResultStrip';
import Toast from '../../components/admin/Toast';
import { Failed, Loading, PageHead } from '../../components/admin/States';
import BacktestStart from './BacktestStart';
import BacktestGuide from './BacktestGuide';

// /admin/backtests (roadmap step 4, 8 Nov 2026): the backtests administrators started - queued, running with
// their progress, and finished with the weekend tuner's own score next to the gate's - read again every 5 s while
// one is queued or running (30 s otherwise). A backtest opens its drawer (?bt=): every scored draw, the values it ran
// with. Started here or from a model's card on Admin › Parameters; run by the scheduler (Jobs & services), or for a
// deep-learning row by the GPU worker (workers.js: its own queue, beside the schedule).
const LIVE_MS = 5000;
const IDLE_MS = 30000;

const kindText = (kind: unknown) =>
  kind === 'skill_vs_counts' ? 'skill over the counts' : kind === 'variety_within_tolerance' ? 'variety within the loss tolerance' : kind === 'hits' ? 'hits bound' : kind === 'positional' ? 'slot-hit bound' : kind === 'log_score' ? 'log-score bound' : kind === 'capped_profit' ? 'capped profit/bet bound' : typeof kind === 'string' ? kind.replace(/_/g, ' ') : 'score';
const scoreOf = (excess: number | null) => (excess === null ? DASH : fixed(excess === 0 ? 0 : -excess, 4));
const pct = (v: number) => `${Math.round(v * 100)}%`;
// A gate score is shown only where it is on this backtest's scale (8 Dec 2026): the same window size, and not the
// deep-learning gate's variety score.
const comparable = (b: Backtest) => {
  const g = b.result ? b.result.gate : null;
  return g && g.incumbent !== null && g.windowDays === b.days && g.aim !== 'variety' ? g : null;
};
// A deep-learning backtest's ticket variety (8 Dec 2026), from the record's tuning: how many different tickets its
// retrains gave, and whether the gate's rule calls the row input-blind (the same ticket whatever it is shown).
function varietyOf(t: Record<string, unknown>) {
  const n = (k: string) => (typeof t[k] === 'number' ? (t[k] as number) : null);
  const distinct = n('distinct_tickets');
  const tickets = n('tickets');
  if (distinct === null || tickets === null || tickets < 1) return null;
  const top = n('draws_same_ticket');
  return {
    text: `${distinct} different ${distinct === 1 ? 'ticket' : 'tickets'} in ${tickets} draws${top !== null && distinct > 1 ? `, the most common one on ${pct(top)}` : ''}`,
    windows: n('same_ticket_mean'),
    blind: t.input_blind === true,
  };
}
const signed = (v: number, digits = 4) => `${v > 0 ? '+' : v < 0 ? '−' : ''}${fixed(Math.abs(v), digits)}`;
const drawsText = (n: number, what = '') => `${n} ${what}${n === 1 ? 'draw' : 'draws'}`;
const eurText = (v: number) => `${signedFixed(v, Number.isInteger(v) ? 0 : 2)} EUR`;
const pText = (p: number) => (p < 0.001 ? 'p < 0.001' : `p ${fixed(p, 3)}`);
// What the retrains' tickets did on the real draws (17 Dec 2026), from a deep-learning record's tuning: the profit in
// euro where the game pays, else the numbers matched, and what fair draws give the same tickets. All there is to read
// of a backtest without a loss score (validation share 0). A record from before that day holds one total, of each
// ticket against the draw after its own (`late`), and no numbers matched.
function ticketsOf(t: Record<string, unknown>, unit: 'eur' | 'hits') {
  const n = (k: string) => (typeof t[k] === 'number' ? (t[k] as number) : null);
  const total = n('hits');
  const draws = n('hits_draws') ?? 0;
  const matched = n('matched');
  const numbers = n('numbers');
  const counted = matched !== null && numbers !== null && numbers > 0;
  const euro = unit === 'eur' && total !== null && draws > 0;
  if (!counted && (total === null || draws < 1)) return null;
  const chance = counted ? n('matched_chance') : null;
  const count = counted ? `${matched} of ${numbers}` : null;
  return {
    euro,
    main: euro ? eurText(total ?? 0) : (count ?? fixed(total, 0)),
    word: euro ? 'profit' : count ? 'numbers matched' : total === 1 ? 'hit' : 'hits',
    draws: euro ? draws : (n('matched_draws') ?? draws),
    count: euro ? count : null,   // beside a profit; on a game without one the count is the headline already
    chance,
    p: counted ? n('matched_p') : null,
    late: t.hits_pairing !== 'same draw',
  };
}
// The draws a deep-learning backtest scored on a loss (none at validation share 0); the day lines of another row.
const scoredOf = (r: NonNullable<Backtest['result']>) => (r.tuning.kind === 'skill_vs_counts' && typeof r.tuning.days === 'number' ? r.tuning.days : r.dayCount);
// The tickets of a try against its reference's, in the unit of the game
const bookWord = (k: BacktestBook) => (k.unit === 'eur' ? 'profit' : 'numbers matched');
const bookAmount = (k: BacktestBook, v: number) => (k.unit === 'eur' ? eurText(v) : fixed(v, 0));
const bookGap = (k: BacktestBook) =>
  k.diff
    ? `${signedFixed(k.diff.mean, 2)}${k.diff.se !== null ? ` ± ${fixed(k.diff.se, 2)}` : ''}${k.unit === 'eur' ? ' EUR' : ''} a draw`
    : `${k.unit === 'eur' ? eurText(k.mine - k.theirs) : signedFixed(k.mine - k.theirs, 0)} in total`;
// A try against the served values on the same draws (12 Dec 2026), in a few words for the list: on the loss score, on
// the tickets (17 Dec 2026), or on both.
function referenceText(b: Backtest) {
  const f = b.reference;
  if (!f) return null;
  const loss = f.comparable && f.diff ? `${signed(f.diff.mean)}${f.diff.se !== null ? ` ± ${fixed(f.diff.se, 4)}` : ''}` : null;
  const k = f.book;
  if (loss && k) return `against served, same draws: score ${loss} · ${bookWord(k)} ${bookGap(k)}`;
  if (loss) return `against served, same draws: ${loss} a draw`;
  if (k) return `against served, same draws: ${bookWord(k)} ${bookGap(k)}`;
  if (f.status === 'queued' || f.status === 'running') return `its reference (served values, same draws) is ${f.status}`;
  if (b.status === 'queued' || b.status === 'running') return 'its reference (served values, same draws) is done';
  return f.why ? `no comparison with served: ${f.why}` : null;
}
// Which numbers of a ticket count as matched, as the record counts them (src/BacktestBook.py): Joker+ its leading and
// trailing run, every other game the numbers that were drawn (pick3: whichever the place), a repeated number once.
function marksOf(game: string, ticket: number[], result: number[]): string[] {
  if (game !== 'jokerplus') return ticket.map((v, i) => (result.includes(v) && ticket.indexOf(v) === i ? 'm' : ''));
  const n = Math.min(ticket.length, result.length);
  let left = 0;
  while (left < n && ticket[left] === result[left]) left += 1;
  let right = 0;
  while (left < n && right < n - left && ticket[n - 1 - right] === result[n - 1 - right]) right += 1;
  return ticket.map((_, i) => (i < left ? 'l' : i >= n - right && i < n ? 'r' : ''));
}
const minutes = (s: number | null) => (s === null ? DASH : s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`);

export default function BacktestsPage() {
  const [every, setEvery] = useState(LIVE_MS);
  const poll = usePoll(getAdminBacktests, every);
  const drawer = useParamDrawer('bt');
  const sender = useSend(poll.refresh);
  const [starting, setStarting] = useState(false);
  const [guiding, setGuiding] = useState(false);   // proposals from a language model (13 Dec 2026)
  const [stop, setStop] = useState<Backtest | null>(null);
  const [del, setDel] = useState<Backtest | null>(null);
  const [serve, setServe] = useState<Backtest | null>(null);
  const [served, setServed] = useState(0);   // reloads the open drawer after its values were served

  useEffect(() => {
    document.title = 'Backtests · Predictor';
  }, []);
  const d = poll.data;
  const live = Boolean(d && d.backtests.some((b) => b.status === 'queued' || b.status === 'running'));
  useEffect(() => setEvery(live ? LIVE_MS : IDLE_MS), [live]);

  const head = (
    <PageHead
      title="Backtests"
      sub={d ? `${d.backtests.filter((b) => b.status === 'running').length} running · ${d.backtests.filter((b) => b.status === 'queued').length} queued · ${d.backtests.length} kept` : undefined}
      meta={['Brussels time']}
      aside={
        <>
          <button type="button" className="btn" onClick={() => { sender.reset(); setGuiding(true); }} disabled={!d || !d.gpu.configured} title={d && !d.gpu.configured ? 'No GPU worker is set up on this server' : undefined}>
            Ask a language model
          </button>{' '}
          <button type="button" className="btn" onClick={() => { sender.reset(); setStarting(true); }} disabled={!d}>
            New backtest
          </button>
        </>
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
      <p className="note">
        One model on one game, walked forward over the newest draws with the weekend tuner&apos;s own score; the lockbox draws are never scored or shown. The scheduler
        runs them one at a time behind every scheduled job, and only when one can end before the next scheduled run
        {d.scheduler ? (d.scheduler.budget ? ` (one starting now may take up to ${minutes(d.scheduler.budget)})` : ' (too close to the next scheduled run now: a new one waits until after it)') : ''}.
        Start one from a model&apos;s card on <Link to="/admin/parameters">Parameters</Link> or with New backtest; it shows under Jobs &amp; services while it runs.
      </p>
      {d.cpu.configured ? (
        <p className="note">
          With the DL360 set up ({d.cpu.host ?? 'set up'}{d.cpu.running ? ', one running' : ''}{d.cpu.queued ? `, ${d.cpu.queued} queued` : ''}), the statistical, market and boosting
          rows run there instead of in the scheduler&apos;s queue: one at a time, beside the schedule, 12 hours at most. It is switched on when it is off (5 to 10
          minutes) and switches itself off after its idle minutes; see <Link to="/admin/jobs#workers">Jobs &amp; services</Link>.
        </p>
      ) : null}
      <p className="note">
        The deep-learning rows run on the GPU worker instead
        {d.gpu.configured ? ` (${d.gpu.host ?? 'set up'}${d.gpu.running ? ', one running' : ''}${d.gpu.queued ? `, ${d.gpu.queued} queued` : ''})` : ' - none is set up on this server (config/workers.json), so they cannot start here'}: one at a
        time, beside the schedule, each draw a retrain with the daily run&apos;s 240 s of training.
      </p>
      {d.backtests.length ? <BacktestTable d={d} onOpen={drawer.open} onStop={(b) => { sender.reset(); setStop(b); }} onDelete={(b) => { sender.reset(); setDel(b); }} /> : <p className="note">No backtest yet.</p>}
      {drawer.value ? <BacktestDrawer key={`${drawer.value}-${served}`} id={drawer.value} onClose={drawer.close} onServe={(b) => { sender.reset(); setServe(b); }} /> : null}
      {starting ? (
        <BacktestStart
          sender={sender}
          table={d.rows}
          daysDefault={d.daysDefault}
          daysMax={d.daysMax}
          limits={d.limits}
          onStarted={() => setStarting(false)}
          onCancel={() => setStarting(false)}
        />
      ) : null}
      {guiding ? <BacktestGuide sender={sender} table={d.rows} limits={d.limits} onStarted={() => setGuiding(false)} onCancel={() => setGuiding(false)} /> : null}
      {stop ? (
        <Confirm
          title={stop.status === 'running' ? `Stop the backtest of ${short(stop.row)} on ${stop.game}` : `Cancel the backtest of ${short(stop.row)} on ${stop.game}`}
          action={stop.status === 'running' ? 'Stop' : 'Cancel backtest'}
          danger
          busy={sender.busy}
          error={sender.error}
          onConfirm={() => void sender.send(`/api/admin/backtests/${encodeURIComponent(stop.id)}/cancel`).then((done) => { if (done) setStop(null); })}
          onCancel={() => setStop(null)}
          lines={[stop.status === 'running' ? 'The days done so far are lost: a stopped backtest keeps no score.' : 'It is taken out of the queue.']}
        />
      ) : null}
      {del ? (
        <Confirm
          title={`Delete the backtest of ${short(del.row)} on ${del.game}`}
          action="Delete"
          danger
          busy={sender.busy}
          error={sender.error}
          onConfirm={() => void sender.send(`/api/admin/backtests/${encodeURIComponent(del.id)}/delete`).then((done) => { if (done) setDel(null); })}
          onCancel={() => setDel(null)}
          lines={['Its record and result leave this list. This cannot be undone. Nothing that is served changes: a backtest writes none of it.']}
        />
      ) : null}
      {serve ? (
        <Confirm
          title={`Serve the tried values of ${short(serve.row)} on ${serve.game}`}
          action={`Serve ${serve.tried.length === 1 ? 'this value' : `these ${serve.tried.length} values`}`}
          busy={sender.busy}
          error={sender.error}
          onConfirm={() => void sender.send(`/api/admin/backtests/${encodeURIComponent(serve.id)}/serve`).then((done) => { if (done) { setServe(null); setServed((n) => n + 1); } })}
          onCancel={() => setServe(null)}
          lines={[
            serve.tried.map((t) => `${t.key} = ${String(t.value)}`).join(' · '),
            'They become manual values on Parameters: used from the game’s next run, and they win over the tuners until you release them there.',
            'A backtest result on past draws is no promise for the next ones.',
          ]}
        />
      ) : null}
      <Toast toast={sender.toast} onClose={sender.dismiss} />
    </div>
  );
}

function StatusCell({ b }: { b: Backtest }) {
  if (b.status === 'running') {
    const p = b.progress;
    return (
      <div className="progress">
        <progress max={p && p.total ? p.total : 1} value={p ? p.done : 0} aria-label={`${p ? p.done : 0} of ${p ? p.total : b.days} draws`} />
        <span className="sub">
          {p ? `${p.done} of ${p.total} draws · ${minutes(p.seconds)}${p.eta !== null && p.done ? ` · about ${minutes(p.eta)} left` : ''}` : b.phase ?? 'starting'}
        </span>
      </div>
    );
  }
  if (b.status === 'queued' && b.phase) return <span>{b.phase}</span>;
  if (b.status === 'queued') return <span>queued{b.worker === 'gpu' ? ' for the GPU worker' : b.worker === 'cpu' ? ' for the DL360' : ''}{b.place ? `, number ${b.place}` : ''}</span>;
  return (
    <span>
      <Chip kind={b.status === 'done' ? 'flat' : b.status === 'failed' || b.status === 'ended' ? 'down' : 'dim'}>{b.status}</Chip>
      {b.error ? <span className="sub">{b.error}</span> : null}
    </span>
  );
}

function ResultCell({ b }: { b: Backtest }) {
  const r = b.result;
  const ref = referenceText(b);
  if (!r) return ref ? <span className="mut">{ref}</span> : <span className="mut">{DASH}</span>;
  const g = comparable(b);
  const k = b.reference ? b.reference.book : null;
  const fv = b.reference && (b.reference.comparable || k) ? varietyOf(b.reference.tuning) : null;
  const v = varietyOf(r.tuning);
  const tk = r.tuning.kind === 'skill_vs_counts' ? ticketsOf(r.tuning, r.hitsUnit) : null;
  const beside = tk ? [tk.count ? `${tk.count} numbers matched` : null, tk.chance !== null ? `chance ${fixed(tk.chance, 1)}` : null].filter(Boolean).join(', ') : '';
  const withheld = r.lockboxWithheld ? `${r.lockboxWithheld} lockbox withheld` : '';
  return (
    <span>
      {r.score !== null ? (
        <>
          <b>{fixed(r.score, 4)}</b> <span className="mut">{kindText(r.tuning.kind)} · {scoredOf(r)} draws scored{withheld ? `, ${withheld}` : ''}</span>
          {tk ? (
            <span className="sub">
              {tk.word} {tk.main} on {drawsText(tk.draws)}{beside ? ` · ${beside}` : ''}
            </span>
          ) : null}
        </>
      ) : tk ? (
        <>
          <b>{tk.main}</b> <span className="mut">{tk.word} on {drawsText(tk.draws)} · no loss score{withheld ? ` · ${withheld}` : ''}</span>
          {beside ? <span className="sub">{beside}</span> : null}
        </>
      ) : (
        <>
          <b>no score</b>{' '}
          <span className="mut">
            {kindText(r.tuning.kind)}
            {r.tuning.kind === 'skill_vs_counts' ? (withheld ? ` · ${withheld}` : '') : ` · ${r.dayCount} draws scored${withheld ? `, ${withheld}` : ''}`}
          </span>
        </>
      )}
      {v ? (
        <span className="sub">
          {v.text} {v.blind ? <Chip kind="down">input-blind</Chip> : null}
        </span>
      ) : null}
      {ref ? <span className="sub">{ref}</span> : null}
      {fv || k ? (
        <span className="sub">
          served: {[k ? `${bookWord(k)} ${bookAmount(k, k.theirs)}` : null, fv ? fv.text : null].filter(Boolean).join(' · ')} {fv && fv.blind ? <Chip kind="down">input-blind</Chip> : null}
        </span>
      ) : null}
      {g ? (
        <span className="sub">
          gate {stamp(g.date)}: served {fixed(g.incumbent, 4)}
          {g.default !== null ? `, default ${fixed(g.default, 4)}` : ''} (same window size)
        </span>
      ) : null}
    </span>
  );
}

function BacktestTable({ d, onOpen, onStop, onDelete }: { d: BacktestList; onOpen: (id: string) => void; onStop: (b: Backtest) => void; onDelete: (b: Backtest) => void }) {
  return (
    <Card title="Backtests" meta={[`${d.backtests.length} kept`, 'newest first']} flush>
      <table className="tbl stk">
        <thead>
          <tr>
            <th>Model</th>
            <th>Game</th>
            <th>Draws</th>
            <th>Status</th>
            <th>Result</th>
            <th>Started by</th>
            <th aria-label="Action" />
          </tr>
        </thead>
        <tbody>
          {d.backtests.map((b) => (
            <tr key={b.id}>
              <td data-l="Model">
                <button type="button" className="linkbtn" onClick={() => onOpen(b.id)}>
                  {short(b.row)}
                </button>
                {b.values === 'tuned' ? <span className="sub">tuned values only</span> : b.manual.length ? <span className="sub">with {b.manual.length} manual</span> : null}
                {b.referenceFor ? <span className="sub">reference: the served values for a try</span> : null}
                {b.tried.length ? <span className="sub">trying {b.tried.length} other {b.tried.length === 1 ? 'value' : 'values'}{b.servedAt ? ' · served since' : ''}</span> : null}
                {b.guided ? <span className="sub">proposed by a language model</span> : null}
                {b.worker === 'gpu' ? <span className="sub">GPU worker</span> : b.worker === 'cpu' ? <span className="sub">DL360</span> : null}
              </td>
              <td data-l="Game">{b.game}</td>
              <td data-l="Draws" className="num">
                {b.days}
              </td>
              <td data-l="Status">
                <StatusCell b={b} />
              </td>
              <td data-l="Result">
                <ResultCell b={b} />
              </td>
              <td data-l="Started by" className="mut">
                {b.by} · {stamp(b.requestedAt)}
              </td>
              <td>
                {b.status === 'running' || b.status === 'queued' ? (
                  <button type="button" className="linkbtn" onClick={() => onStop(b)}>
                    {b.status === 'running' ? 'Stop' : 'Cancel'}
                  </button>
                ) : (
                  <button type="button" className="linkbtn" onClick={() => onDelete(b)}>
                    Delete
                  </button>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </Card>
  );
}

// Every scored draw as a bar (its hits), the values the backtest ran with, and the manual ones among them.
function BacktestDrawer({ id, onClose, onServe }: { id: string; onClose: () => void; onServe: (b: Backtest) => void }) {
  const load = useLoad(() => getAdminBacktest(id), [id]);
  const b = load.kind === 'ok' ? load.data : null;
  return (
    <Drawer title={b ? `${short(b.row)} · ${b.game}` : 'Backtest'} sub={b ? `${b.days} draws · ${b.values} values${b.tried.length ? ` · trying ${b.tried.length} other` : ''} · ${b.status}` : undefined} onClose={onClose}>
      {load.kind === 'loading' ? <Loading /> : null}
      {load.kind === 'error' ? <Failed error={load.error} retry={load.retry} bare /> : null}
      {b ? <DrawerBody b={b} onServe={onServe} /> : null}
    </Drawer>
  );
}

function DrawerBody({ b, onServe }: { b: Backtest; onServe: (b: Backtest) => void }) {
  const r = b.result;
  const days = r ? r.days : [];
  const max = Math.max(1, ...days.map((x) => x.hits ?? 0));
  const profit = days.some((x) => x.profit !== null) ? days.reduce((s, x) => s + (x.profit ?? 0), 0) : null;
  const t = r ? r.tuning : {};
  const num = (k: string) => (typeof t[k] === 'number' ? (t[k] as number) : null);
  const gate = comparable(b);
  const variety = varietyOf(t);
  const euro = Boolean(r && r.hitsUnit === 'eur');
  const f = b.reference;
  const k = f ? f.book : null;
  const fVariety = f ? varietyOf(f.tuning) : null;
  // the reference's day lines, when the server found the two runs to be the same draws
  const refDay = f && (f.comparable || k) && f.days.length ? new Map(f.days.map((x) => [x.date, x])) : null;
  const tk = r && t.kind === 'skill_vs_counts' ? ticketsOf(t, r.hitsUnit) : null;
  const noLoss = Boolean(r && r.score === null);
  const scoredDays = days.some((x) => x.excess !== null);
  const booked = days.some((x) => x.ticket.length > 0);
  const showDrawn = booked && days.every((x) => x.result.length <= 8);   // keno's 20 drawn numbers do not fit
  return (
    <>
      <Section title="Run">
        <p className="line">
          Started by {b.by} {stamp(b.requestedAt)}
          {b.startedAt ? ` · ran ${stamp(b.startedAt)}` : ''}
          {b.seconds !== null ? ` for ${minutes(b.seconds)}` : ''}
          {b.error ? <span className="mut"> · {b.error}</span> : null}
        </p>
      </Section>
      {r && t.kind === 'skill_vs_counts' ? (
        <Section title={noLoss ? 'Result' : 'Score'}>
          {noLoss ? null : (
            <p className="line">
              <b>{fixed(r.score, 4)}</b> (the deep-learning tuner&apos;s score: minus the mean excess loss over the counts; 0 = as good as serving the counts, above 0 =
              better)
              {num('score_se') !== null ? ` · SE ${fixed(num('score_se'), 4)} over the draws (retrains on almost the same history: a floor, not a test)` : ''}
              {` · learns on ${num('learns_days') ?? 0} of ${scoredOf(r)} draws`}
            </p>
          )}
          {tk ? (
            <p className="line">
              {tk.euro ? 'Profit' : tk.word === 'numbers matched' ? 'Numbers matched' : 'Hits'}: {noLoss ? <b>{tk.main}</b> : tk.main} on {drawsText(tk.draws)}
              {!tk.euro && tk.chance !== null ? ` · fair draws give these tickets ${fixed(tk.chance, 1)}${tk.p !== null ? ` (${pText(tk.p)})` : ''}` : ''}
              <span className="mut">
                {' '}
                · {tk.late ? 'the tuner’s total, each ticket against the draw after its own: this record holds no figure per draw' : "each retrain's ticket against the draw it was made for"}
                {noLoss ? '' : '; not in the score'}
              </span>
            </p>
          ) : noLoss ? (
            <p className="line">
              <b>no score</b>
            </p>
          ) : null}
          {tk && tk.count ? (
            <p className="line">
              Numbers matched: {tk.count}
              {tk.chance !== null ? ` · fair draws give these tickets ${fixed(tk.chance, 1)}${tk.p !== null ? ` (${pText(tk.p)})` : ''}` : ''}
            </p>
          ) : null}
          {tk && tk.p !== null ? <p className="fnote">p: how often fair draws match at least as many numbers with these tickets. One run among many: no proof on its own.</p> : null}
          {num('validation_share') === 0 ? (
            <p className="note">
              <Chip kind="chg">no validation</Chip> The row trained on every draw (validation share 0): there is no held-back loss, so no loss score.
            </p>
          ) : num('validation_share') !== null && num('validation_share') !== 0.2 ? (
            <p className="fnote">Validation share {fixed(num('validation_share'), 2)}: the loss is read on other draws than at 0.2, so it does not compare with a run at another share.</p>
          ) : null}
          {variety ? (
            <p className="line">
              Tickets: {variety.text}
              {variety.windows !== null ? ` · within a retrain, ${pct(variety.windows)} of its validation windows get the same ticket` : ''}
              {variety.blind ? (
                <>
                  {' '}
                  <Chip kind="down">input-blind</Chip> <span className="mut">it gives the same ticket whatever it is shown</span>
                </>
              ) : null}
            </p>
          ) : null}
          <p className="line mut">
            {num('validation_share') === 0
              ? `${drawsText(r.dayCount)} retrained, none scored on a loss${r.lockboxWithheld ? `; ${drawsText(r.lockboxWithheld, 'lockbox ')} retrained but not shown` : ''}.`
              : `${drawsText(scoredOf(r))} scored${r.lockboxWithheld ? `; ${drawsText(r.lockboxWithheld, 'lockbox ')} retrained but not scored or shown` : ''}. Each retrain's own validation split still contains the lockbox period, as in the tuner.`}
            {r.worker ? ` Ran on ${r.worker}.` : ''}
            {gate
              ? ` The deep-learning gate (${stamp(gate.date)}, ${gate.windowDays ?? '?'} draws) scored the served values ${fixed(gate.incumbent, 4)}${gate.default !== null ? ` and the defaults ${fixed(gate.default, 4)}` : ''} on the same window size (the window moves with each new draw).`
              : ''}
          </p>
        </Section>
      ) : r ? (
        <Section title="Score">
          <p className="line">
            <b>{r.score === null ? 'no score' : fixed(r.score, 4)}</b> ({kindText(t.kind)}: the mean over the scored draws minus one standard error, as the gate
            scores) · mean {num('hits_mean') !== null ? `${fixed(num('hits_mean'), 3)} hits a draw` : num('log_score_mean') !== null ? `log score ${fixed(num('log_score_mean'), 3)}` : DASH}
            {num('score_se') !== null ? ` · SE ${fixed(num('score_se'), 3)}` : ''}
            {num('profit_per_bet') !== null ? ` · profit per bet ${fixed(num('profit_per_bet'), 2)} EUR` : ''}
            {profit !== null ? ` · profit ${fixed(profit, 2)} EUR over the draws` : ''}
          </p>
          <p className="line mut">
            {r.dayCount} draws scored{r.lockboxWithheld ? `; ${r.lockboxWithheld} lockbox draws backtested but not scored or shown` : ''}.
            {gate
              ? ` The weekend gate (${stamp(gate.date)}, ${gate.windowDays ?? '?'} draws) scored the served values ${fixed(gate.incumbent, 4)}${gate.default !== null ? ` and the defaults ${fixed(gate.default, 4)}` : ''} on the same window size (the window moves with each new draw).`
              : ''}
          </p>
        </Section>
      ) : null}
      {f ? (
        <Section title="Against the served values, same draws">
          {f.comparable && f.diff ? (
            <p className="line">
              {k ? 'Loss score: ' : ''}
              <b>{signed(f.diff.mean)}</b> a draw{f.diff.se !== null ? ` ± ${fixed(f.diff.se, 4)}` : ''} (this try minus the served values, over {f.diff.n} draws; above 0 = the try is
              better)
            </p>
          ) : null}
          {k ? (
            <>
              <p className="line">
                {k.unit === 'eur' ? 'Profit' : 'Numbers matched'}: <b>{bookGap(k)}</b>
                {k.diff ? ` (this try minus the served values, over ${drawsText(k.diff.n)}; above 0 = the try is better)` : ''}
              </p>
              <p className="line">
                This try <b>{bookAmount(k, k.mine)}</b> · served values <b>{bookAmount(k, k.theirs)}</b> on {drawsText(k.draws)}
                {k.unit === 'eur' && k.matched ? ` · numbers matched ${k.matched.mine} of ${k.matched.mineOf} against ${k.matched.theirs} of ${k.matched.theirsOf}` : ''}
              </p>
              {k.diff ? null : <p className="line mut">These records hold one total each: no difference per draw, no standard error.</p>}
            </>
          ) : null}
          {!(f.comparable && f.diff) && !k ? <p className="line mut">{f.why ?? `The reference is ${f.status}.`}</p> : null}
          {f.score !== null || fVariety ? (
            <p className="line">
              Served values:{f.score !== null ? (
                <>
                  {' '}
                  score <b>{fixed(f.score, 4)}</b>
                </>
              ) : null}
              {fVariety ? `${f.score !== null ? ' ·' : ''} ${fVariety.text}` : ''} {fVariety && fVariety.blind ? <Chip kind="down">input-blind</Chip> : null}
            </p>
          ) : null}
          <p className="line mut">
            The reference is a backtest of the served values over the same draws, run before this one when there was none. One run each
            {k && k.unit === 'eur' ? ', and one prize can decide a profit' : ''}: a small difference is not proof.
          </p>
        </Section>
      ) : null}
      {days.length && t.kind === 'skill_vs_counts' && (booked || scoredDays) ? (
        <Section title={`Per draw (${days.length})`}>
          <Scroll>
            <table className="tbl">
              <thead>
                <tr>
                  <th>Draw</th>
                  {booked ? <th>Ticket</th> : null}
                  {showDrawn ? <th>Drawn</th> : null}
                  {booked ? <th className="num">Matched</th> : null}
                  {booked && euro ? <th className="num">Profit EUR</th> : null}
                  {scoredDays ? <th className="num">Score</th> : null}
                  {scoredDays ? <th className="num">Same ticket</th> : null}
                  {scoredDays ? <th>Learning check</th> : null}
                </tr>
              </thead>
              <tbody>
                {days.map((x, i) => {
                  const served = refDay ? refDay.get(x.date) : undefined;
                  const marks = marksOf(b.game, x.ticket, x.result);
                  return (
                    <tr key={`${x.date ?? ''}-${i}`}>
                      <td>{x.date ?? DASH}</td>
                      {booked ? (
                        <td>
                          {x.ticket.length ? (
                            <span className="nums sm">
                              {x.ticket.map((v, j) => (
                                <Nb key={j} v={v} mark={marks[j]} />
                              ))}
                            </span>
                          ) : (
                            DASH
                          )}
                        </td>
                      ) : null}
                      {showDrawn ? (
                        <td>
                          <span className="nums sm">
                            {x.result.map((v, j) => (
                              <Nb key={j} v={v} drawn />
                            ))}
                          </span>
                        </td>
                      ) : null}
                      {booked ? (
                        <td className="num">
                          {x.hits === null ? DASH : `${x.hits} of ${x.numbers ?? DASH}`}
                          {served && served.hits !== null ? <span className="sub">served {served.hits} of {served.numbers ?? DASH}</span> : null}
                        </td>
                      ) : null}
                      {booked && euro ? (
                        <td className="num">
                          {x.profit === null ? DASH : signedFixed(x.profit, Number.isInteger(x.profit) ? 0 : 2)}
                          {served && served.profit !== null ? <span className="sub">served {signedFixed(served.profit, Number.isInteger(served.profit) ? 0 : 2)}</span> : null}
                        </td>
                      ) : null}
                      {scoredDays ? (
                        <td className="num">
                          {scoreOf(x.excess)}
                          {served && served.excess !== null ? <span className="sub">served {scoreOf(served.excess)}</span> : null}
                        </td>
                      ) : null}
                      {scoredDays ? <td className="num">{x.sameTicket === null ? DASH : pct(x.sameTicket)}</td> : null}
                      {scoredDays ? <td className="mut">{x.verdict ?? DASH}</td> : null}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </Scroll>
          {booked ? (
            <p className="line mut">
              {b.game === 'keno'
                ? 'Ticket: the 20 numbers the retrain of that draw ranked first for it, made from the draws before it; a marked number matched. That row is no bet: the profit is that of its subsets of 5 to 10 numbers, 1 EUR each.'
                : `Ticket: what the retrain of that draw played on it, made from the draws before it; a marked number matched${b.game === 'pick3' ? ' (a digit counts whichever its place, and once)' : b.game === 'jokerplus' ? ' (the leading and the trailing run)' : ', a repeated one once'}.`}
            </p>
          ) : null}
          {scoredDays ? (
            <p className="line mut">
              Score: above 0 = better than the counts on that retrain&apos;s validation windows, as the score above. Same ticket: the share of those windows that got
              the retrain&apos;s most common ticket.
            </p>
          ) : null}
        </Section>
      ) : days.length && t.kind === 'skill_vs_counts' ? (
        <Section title={`Per draw (${days.length})`}>
          <p className="line mut">
            {days[0].date ? `${days[0].date} → ${days[days.length - 1].date}. ` : ''}This record holds no figure per draw: no draw has a loss and no ticket was kept per draw.
          </p>
        </Section>
      ) : days.length ? (
        <Section title={`Hits per draw (${days.length})`}>
          <svg viewBox={`0 0 ${Math.max(days.length * 6, 60)} 40`} width="100%" height="64" preserveAspectRatio="none" role="img" aria-label={`Hits per scored draw, at most ${max}`}>
            {days.map((x, i) => (
              <rect key={i} x={i * 6} y={40 - ((x.hits ?? 0) / max) * 38} width={4} height={((x.hits ?? 0) / max) * 38} fill="currentColor" opacity={0.6}>
                <title>{`${x.date ?? ''}: ${x.hits ?? DASH} hits${x.profit !== null ? `, ${x.profit} EUR` : ''}`}</title>
              </rect>
            ))}
          </svg>
          <p className="line mut">
            {days[0].date} → {days[days.length - 1].date} · at most {max} {max === 1 ? 'hit' : 'hits'} in a draw
          </p>
        </Section>
      ) : null}
      {b.tried.length ? (
        <Section title="Values tried in this backtest">
          {b.tried.map((t) => (
            <p key={t.key} className="line">
              <code>{t.key}</code> {String(t.value)}{' '}
              {t.served !== undefined ? <span className="mut">(served {t.served === null ? 'not set: the code default' : String(t.served)})</span> : null}
              {r && r.triedUnused.includes(t.key) ? <span className="mut"> · not read by this model: it changed nothing</span> : null}
            </p>
          ))}
          {b.note ? (
            <p className="line mut">
              {b.guided ? 'Proposed by a language model: ' : 'Note: '}
              {b.note}
            </p>
          ) : null}
          {b.servedAt ? (
            <p className="line mut">
              Served as manual values since {stamp(b.servedAt)}
              {b.servedBy ? ` by ${b.servedBy}` : ''}; release them on Parameters.
            </p>
          ) : b.status === 'done' ? (
            <p className="line">
              <button type="button" className="btn" onClick={() => onServe(b)}>
                Serve {b.tried.length === 1 ? 'this value' : 'these values'}
              </button>{' '}
              <span className="mut">as manual values on Parameters. Until then nothing that is served has changed.</span>
            </p>
          ) : (
            <p className="line mut">Nothing that is served has changed.</p>
          )}
        </Section>
      ) : null}
      {b.manual.length ? (
        <Section title="Manual values in this backtest">
          {b.manual.map((m) => (
            <p key={m.key} className="line">
              <code>{m.key}</code> {String(m.value)} <span className="mut">(tuned {m.tuned === null || m.tuned === undefined ? 'not set' : String(m.tuned)})</span>
            </p>
          ))}
        </Section>
      ) : null}
      {r && Object.keys(r.values).length ? (
        <Section title="Values it ran with">
          <table className="tbl">
            <tbody>
              {Object.entries(r.values).map(([k, v]) => (
                <tr key={k}>
                  <td>
                    <code>{k}</code>
                  </td>
                  <td>{typeof v === 'number' && !Number.isInteger(v) ? Number(v.toPrecision(4)) : String(v)}</td>
                  <td className="mut">{r.fromDefault.includes(k) ? 'code default (not in the file)' : ''}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Section>
      ) : null}
    </>
  );
}
