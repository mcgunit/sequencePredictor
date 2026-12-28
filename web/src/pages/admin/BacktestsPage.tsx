import { useCallback, useEffect, useId, useRef, useState, type ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { BACKTEST_REPEATS_MAX, BACKTEST_START, backtestRerunBody, getAdminBacktest, getAdminBacktests, type Backtest, type BacktestBook, type BacktestGroup, type BacktestList, type BacktestPooled, type BacktestRerunDone, type BacktestSpread } from '../../api';
import { DASH, cap, day, fixed, short, signedFixed, stamp } from '../../format';
import { type Load } from '../../hooks/useLoad';
import { usePoll } from '../../hooks/usePoll';
import { useSend, type Sender } from '../../hooks/useSend';
import { useParamDrawer } from '../../hooks/useUrlState';
import { FieldHelp } from '../../components/Help';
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
//
// Little text in view (18 Dec 2026): the page, the dialogs and the drawer show figures, states and what an action
// costs; every explanation sits behind a "?" (components/Help.tsx) - beside the page title, a dialog's title, a
// field's name, a drawer section's title. A row is a name with one line of grey chips and a result of one line; what
// left the row is in the drawer. A caveat that qualifies a number stays on that number's line, in a few words.
//
// Run again (18 Dec 2026, backtests.js): a finished deep-learning backtest can be repeated on the same draws with the
// same values. A run and its repeats are a group: the list folds the repeats under the group's head (groupHead), the
// head's line gives the mean and the spread between runs, and the drawer of any run of the group has a Repeats
// section. Which groups are unfolded is kept in the page component by head id, and every "?" lives in a component a
// poll re-renders but never remounts (rows are keyed by id; no component is defined inside a render).
//
// Repaired after review (18 Dec 2026). A pooled difference is read in the server's words (BacktestPooled.verdict, else
// its note) and is never called "no difference": below its bar is not shown, which is not proof of none; only "above
// its bar" colours a chip. The open drawer reads again with every answer of the list's poll while a run it shows is
// queued or running (drawerWatch), in place: its folds and open helps stay. It reads one record at a time (useWatched):
// an answer slower than the poll is shown when it arrives and is never dropped for the next one.
const LIVE_MS = 5000;
const IDLE_MS = 30000;
const WIKI = '/admin/wiki/tuning';

const kindText = (kind: unknown) =>
  kind === 'skill_vs_counts' ? 'skill over the counts' : kind === 'variety_within_tolerance' ? 'variety within the loss tolerance' : kind === 'hits' ? 'hits bound' : kind === 'positional' ? 'slot-hit bound' : kind === 'log_score' ? 'log-score bound' : kind === 'capped_profit' ? 'capped profit/bet bound' : typeof kind === 'string' ? kind.replace(/_/g, ' ') : 'score';
// the word after a row's headline figure: "0.0015 skill", "1.234 hits bound"
const kindWord = (kind: unknown) => (kind === 'skill_vs_counts' ? 'skill' : kindText(kind));
const scoreOf = (excess: number | null) => (excess === null ? DASH : fixed(excess === 0 ? 0 : -excess, 4));
const pct = (v: number) => `${Math.round(v * 100)}%`;
// A gate score is shown only where it is on this backtest's scale (8 Dec 2026): the same window size, and not the
// deep-learning gate's variety score; for a boosting row also as many draws to a fit and the same ticket (28 Dec 2026).
const comparable = (b: Backtest) => {
  const g = b.result ? b.result.gate : null;
  return g && g.incumbent !== null && g.windowDays === b.days && g.aim !== 'variety' && g.sameFit ? g : null;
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
    count: `${distinct} in ${tickets} draws`,   // the different tickets, as a figure
    top: top !== null && distinct > 1 ? top : null,   // the share of draws on the most common ticket
    text: `${distinct} different ${distinct === 1 ? 'ticket' : 'tickets'} in ${tickets} draws${top !== null && distinct > 1 ? `, the most common one on ${pct(top)}` : ''}`,
    windows: n('same_ticket_mean'),
    blind: t.input_blind === true,
  };
}
const signed = (v: number, digits = 4) => `${v > 0 ? '+' : v < 0 ? '−' : ''}${fixed(Math.abs(v), digits)}`;
const drawsText = (n: number, what = '') => `${n} ${what}${n === 1 ? 'draw' : 'draws'}`;
const runsText = (n: number) => `${n} ${n === 1 ? 'run' : 'runs'}`;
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

// --- A group: a run and its repeats (Run again, 18 Dec 2026) --------------------------------------------------------------
// The three figures a group holds over its counted runs, in the order a line reads them: the score, the tickets'
// result (euro of profit where the game pays, else the numbers matched) and the numbers matched.
const FIGS = ['score', 'tickets', 'matched'] as const;
type FigKey = (typeof FIGS)[number];
type Unit = 'eur' | 'hits' | null;
const isEur = (k: FigKey, unit: Unit) => k === 'tickets' && unit === 'eur';
// A mean over runs shows one decimal more than one run's figure at most: a score keeps its four, a whole number gets one.
const figDigits = (k: FigKey, unit: Unit, s: BacktestSpread) => (k === 'score' ? 4 : isEur(k, unit) && !(Number.isInteger(s.lowest) && Number.isInteger(s.highest)) ? 2 : 1);
const figLabel = (k: FigKey, unit: Unit) => (k === 'score' ? 'Score' : isEur(k, unit) ? 'Profit (EUR)' : 'Numbers matched');
const figWord = (k: FigKey, unit: Unit) => (k === 'score' ? 'skill' : isEur(k, unit) ? 'profit' : 'matched');
const figValue = (k: FigKey, unit: Unit, v: number, digits: number) => (isEur(k, unit) ? signedFixed(v, digits) : fixed(v, digits));
const figMean = (k: FigKey, unit: Unit, s: BacktestSpread) => figValue(k, unit, s.mean, figDigits(k, unit, s));
// what follows the mean: the standard error between runs (two runs or more) and the unit
const figTail = (k: FigKey, unit: Unit, s: BacktestSpread) => `${s.se !== null ? ` ± ${fixed(s.se, figDigits(k, unit, s))}` : ''}${isEur(k, unit) ? ' EUR' : ''}`;
// "0.0020 ± 0.0003 (3 runs)": a standard error never without its number of runs
const spreadText = (k: FigKey, unit: Unit, s: BacktestSpread) => `${figMean(k, unit, s)}${figTail(k, unit, s)} (${runsText(s.n)})`;
// On a game without payouts the tickets' result is the numbers matched already: one line, not two.
const figsOf = (g: BacktestGroup) => FIGS.filter((k) => g.figures[k] !== null && !(k === 'matched' && g.unit === 'hits' && g.figures.tickets !== null));
// The figure a group's line in the list leads with: the first one two runs or more hold. null: read the head's own run.
const leadOf = (g: BacktestGroup): FigKey | null => (g.counts.counted < 2 ? null : FIGS.find((k) => (g.figures[k]?.n ?? 0) >= 2) ?? null);
// The try's runs against the served values' runs, pooled (backtests.js pooled): the difference with its standard error
// and unit, then which case holds, in the server's words - its verdict where the difference has a bar ("above its bar",
// "below its bar: not shown", "too few runs to tell" below three runs a side), else its word for the case without a
// bar ("one reference run", "no spread between the runs"). The page builds no verdict of its own (18 Dec 2026).
const pooledDigits = (k: FigKey, unit: Unit, p: BacktestPooled) => Math.max(figDigits(k, unit, p.try), figDigits(k, unit, p.reference));
const pooledFigure = (k: FigKey, unit: Unit, p: BacktestPooled) =>
  `${signedFixed(p.difference, pooledDigits(k, unit, p))}${p.se !== null && p.kind === 'spread' ? ` ± ${fixed(p.se, pooledDigits(k, unit, p))}` : ''}${isEur(k, unit) ? ' EUR' : ''}`;
// the one reading that marks a change, so the one chip that is coloured - never on `clears` alone
const pooledAbove = (p: BacktestPooled) => p.verdict === 'above its bar';
const pooledRuns = (p: BacktestPooled) => `${p.nTry} against ${runsText(p.nRef)}`;
// on a row's chip: "3 against 3 runs · below its bar: not shown", or the short word of the case without a bar
const pooledChip = (p: BacktestPooled) => (p.kind === 'spread' ? [pooledRuns(p), p.verdict].filter(Boolean).join(' · ') : p.kind);
// where there is room (the drawer, a confirmation): the verdict, else the server's whole line for the case
const pooledReading = (p: BacktestPooled) => p.verdict ?? p.note ?? (p.kind === 'spread' ? null : p.kind);
// One run's tickets against the served values' on the same draws (BacktestBook), with what the figure is over: the mean
// difference a draw with its standard error over the draws, or - a record without a figure per draw - the difference of
// the two totals, said to be one. unit: the word after the figure on a game without payouts.
const bookDiff = (k: BacktestBook, unit = '') => {
  const tail = k.unit === 'eur' ? ' EUR' : unit;
  const total = k.mine - k.theirs;
  return k.diff
    ? `${signedFixed(k.diff.mean, 2)}${k.diff.se !== null ? ` ± ${fixed(k.diff.se, 2)}` : ''}${tail} a draw`
    : `${signedFixed(total, Number.isInteger(total) ? 0 : 2)}${tail} in total`;
};
// a figure's name inside a sentence (the table headings are figLabel)
const figSay = (k: FigKey, unit: Unit) => (k === 'score' ? 'score' : isEur(k, unit) ? 'profit' : 'numbers matched');
// Run again is offered where the server allows it (it decides; an older record can still be refused, in its words)
const canAgain = (b: Backtest) => b.status === 'done' && b.worker === 'gpu' && b.result !== null;
// A first run from before 18 Dec 2026 holds no fingerprint of its training data, so a repeat is not known to read the
// data the first run read (decision of 20 Dec 2026). The server says when (noFingerprint, backtests.js); the page
// shows this one line where Run again is confirmed and where a group's figures are read, and a grey chip on the
// group's line in the list. On a group: its own runs or the served values' runs it is read against, each side its own
// line (20 Dec 2026); Run again names neither side, and counts the served values' side only while they are repeated
// too (againUnchecked).
const NO_FINGERPRINT = 'The first run has no data fingerprint: the history may have changed since.';
const NO_FINGERPRINT_SERVED = 'The served values\' first run has no data fingerprint: the history may have changed since.';
const NO_FINGERPRINT_AGAIN = 'A first run to be repeated has no data fingerprint: the history may have changed since.';
const groupUnchecked = (g: BacktestGroup | null) => Boolean(g && (g.noFingerprint || (g.comparison && g.comparison.noFingerprint)));
// Run again's line (20 Dec 2026): a side without a fingerprint to hand on counts only when it is repeated - the served
// values' side only while "Also repeat the served values" is ticked (both)
const againUnchecked = (b: Backtest, g: BacktestGroup | null, both: boolean) =>
  Boolean((b.noFingerprint && !b.noFingerprintServedOnly) || (g && g.noFingerprint) ||
    (both && ((b.noFingerprint && b.noFingerprintServedOnly) || (g && g.comparison && g.comparison.noFingerprint))));
const uncheckedLines = (g: BacktestGroup) => [g.noFingerprint ? NO_FINGERPRINT : '', g.comparison && g.comparison.noFingerprint ? NO_FINGERPRINT_SERVED : ''].filter(Boolean);
// the newest draw a run and its repeats share, when the record tells it
const throughOf = (b: Backtest) => (b.group ? b.group.through : null) ?? b.through ?? (b.result ? b.result.through : null);
// One run's figures in a few words, for the confirmation that serves its values
function ownFigures(b: Backtest): string | null {
  const r = b.result;
  if (!r) return null;
  const tk = r.tuning.kind === 'skill_vs_counts' ? ticketsOf(r.tuning, r.hitsUnit) : null;
  const f = b.reference;
  const k = f ? f.book : null;
  const own = [r.score !== null ? `score ${fixed(r.score, 4)}` : null, tk ? `${tk.word} ${tk.main}` : null].filter(Boolean).join(' · ');
  // each difference with what it is over (18 Dec 2026): a draw, with its standard error over the draws, or in total
  const vs = [
    f && f.comparable && f.diff ? `score ${signed(f.diff.mean)}${f.diff.se !== null ? ` ± ${fixed(f.diff.se, 4)}` : ''} a draw` : null,
    k ? `${k.unit === 'eur' ? 'profit' : 'numbers matched'} ${bookDiff(k)}` : null,
  ].filter(Boolean).join(' · ');
  if (!own && !vs) return null;
  return `One run: ${own || 'no score'}${vs ? `. Against the served values on the same draws: ${vs}` : ''}. ${vs ? 'One run each' : 'One run'}: no proof.`;
}
// A group's figures in a few words, for the same confirmation: the means over its runs, never one run's figure
function groupFigures(g: BacktestGroup): string[] {
  const own = figsOf(g).map((k) => `${figSay(k, g.unit)} ${spreadText(k, g.unit, g.figures[k]!)}`).join(' · ');
  const c = g.comparison;
  const vs = c && c.figures
    ? FIGS.filter((k) => c.figures![k] !== null && !(k === 'matched' && c.unit === 'hits' && c.figures!.tickets !== null))
        .map((k) => {
          const p = c.figures![k]!;
          const reading = p.kind === 'spread' ? [pooledRuns(p), p.verdict].filter(Boolean).join(', ') : pooledReading(p);
          return `${figSay(k, c.unit)} ${pooledFigure(k, c.unit, p)} (${reading})`;
        }).join(' · ')
    : '';
  return [
    `Over ${runsText(g.counts.counted)} on the same ${drawsText(g.draws)}: ${own || 'no figure'}.`,
    vs ? `Against the served values: ${vs}.` : c && c.why ? `No comparison with the served values: ${c.why}.` : '',
    ...uncheckedLines(g),
  ];
}


// What the open drawer follows in the list the page polls (18 Dec 2026): its record, the runs of its group and the runs
// of the served values that group is read against.
//   stamp   the drawer reads its record (and its group's head) again whenever this changes: with every answer of the
//           poll while one of those runs is queued or running - the page's own rhythm - then once more when the last of
//           them has ended, and not again while nothing is pending.
//   served  a group shares one set of tried values, and Serve marks the one run it was asked on: the group's values
//           are served when any of its runs' were - the newest such mark.
const isPending = (status: string) => status === 'queued' || status === 'running';
function drawerWatch(list: Backtest[], id: string, at: number | null) {
  const cur = list.find((x) => x.id === id);
  const headId = cur ? cur.groupHead : id;
  const head = list.find((x) => x.id === headId);
  const mine = list.filter((x) => x.id === id || x.groupHead === headId);
  // the served values' runs: the group the comparison names, else the group of this run's own reference
  const ownRef = cur && cur.reference ? cur.reference.id : null;
  const ownRefRec = ownRef ? list.find((x) => x.id === ownRef) : undefined;
  const refHead = (head && head.group && head.group.comparison ? head.group.comparison.head : null) ?? (ownRefRec ? ownRefRec.groupHead : ownRef);
  const theirs = refHead ? list.filter((x) => x.id === refHead || x.groupHead === refHead) : [];
  const runs = [...mine, ...theirs];
  const pending = runs.some((x) => isPending(x.status)) || Boolean(cur && cur.reference && isPending(cur.reference.status));
  const marked = mine.filter((x) => x.servedAt).sort((a, b) => (a.servedAt! < b.servedAt! ? 1 : -1))[0];
  return {
    stamp: pending ? `poll ${at ?? 0}` : runs.map((x) => `${x.id} ${x.status} ${x.servedAt ?? ''}`).join('|'),
    served: marked ? { at: marked.servedAt!, by: marked.servedBy } : null,
  };
}
type Served = { at: string; by: string | null } | null;
// The last answer of a load that is read again and again: a reading that fails keeps the record on screen, with its
// folds and open helps, and the error shows above it.
function useLast<T>(load: Load<T>): T | null {
  const last = useRef<T | null>(null);
  if (load.kind === 'ok') last.current = load.data;
  return last.current;
}

// A record the open drawer reads again when its stamp changes, one reading at a time (18 Dec 2026, as usePoll does).
// A new stamp never drops the reading under way: with one stamp per answer of the list's poll, a single view slower
// than that rhythm would be dropped every time and never shown. While a reading is busy one more is remembered and is
// made when it answers, so the last reading always starts after the last stamp; the answer in view stays meanwhile,
// and so does an error until the next answer. Another record (key) is read at once and the answer still under way
// for the old one is dropped. Nothing is set once the drawer has closed. retry() reads now, or once more when busy.
function useWatched<T>(read: () => Promise<T>, key: string, stamp: string): Load<T> & { retry: () => void; busy: boolean } {
  const [state, setState] = useState<Load<T>>({ kind: 'loading' });
  const [busy, setBusy] = useState(true);
  const readRef = useRef(read);
  readRef.current = read;
  const alive = useRef(true);
  const count = useRef(0);
  const flight = useRef(0);                   // the number of the reading under way, 0 when none is
  const more = useRef(false);                 // one more reading is wanted when the busy one has answered
  const keyRef = useRef(key);
  const seen = useRef<string | null>(null);   // the key and stamp last read for

  const start = useCallback(() => {
    if (flight.current) {
      more.current = true;
      return;
    }
    count.current += 1;
    const mine = count.current;
    flight.current = mine;
    more.current = false;
    setBusy(true);
    void readRef
      .current()
      .then(
        (data) => {
          if (alive.current && flight.current === mine) setState({ kind: 'ok', data });
        },
        (error: Error) => {
          if (alive.current && flight.current === mine) setState({ kind: 'error', error });
        },
      )
      .finally(() => {
        if (flight.current !== mine) return;   // another record was asked meanwhile: that reading goes on
        flight.current = 0;
        if (!alive.current) return;
        if (more.current) start();
        else setBusy(false);
      });
  }, []);

  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);
  useEffect(() => {
    const now = `${key}\n${stamp}`;
    if (seen.current === now) return;         // the same effect run twice (StrictMode): one reading
    seen.current = now;
    if (keyRef.current !== key) {
      keyRef.current = key;
      flight.current = 0;
      setState((s) => (s.kind === 'ok' ? s : { kind: 'loading' }));
    }
    start();
  }, [key, stamp, start]);

  return { ...state, busy, retry: start };
}

// Behind the page title's "?": what a backtest is, where each kind of row runs and the limits
const PAGE_HELP = (
  <>
    <p>
      One model on one game, walked forward over the newest draws with the weekend tuner&apos;s own score. The lockbox draws are never scored or shown. Start one with New
      backtest or from a model&apos;s card on <Link to="/admin/parameters">Parameters</Link>; a row opens its drawer with every figure of the run.
    </p>
    <p>
      <b>Deep-learning rows</b> run on the GPU worker: one at a time, beside the schedule, each draw a retrain with the daily run&apos;s 240 s of training. Without a GPU
      worker (config/workers.json) they cannot start, and neither can Ask a language model, which proposes tries for those rows.
    </p>
    <p>
      <b>Statistical, market and boosting rows</b> run on the DL360 when one is set up: one at a time, beside the schedule, 12 hours at most. It is switched on when it is
      off (5 to 10 minutes) and switches itself off after its idle minutes; see <Link to="/admin/jobs#workers">Jobs &amp; services</Link>. Without a DL360 they wait in this
      server&apos;s scheduler: one at a time, behind every scheduled job, and only when one can end before the next scheduled run. The chip beside This server says how long
      one starting now may take; it shows under Jobs &amp; services while it runs.
    </p>
    <p>
      <b>Run again</b> repeats a finished deep-learning backtest on the same draws with the same values: a retrain starts from a random start, so the runs differ. The
      repeats fold under the first run, whose line then gives the mean and the spread between runs
      (<Link to={`${WIKI}#run-again`}>Run again in the wiki</Link>).
    </p>
  </>
);

// One place a backtest can run, under the page head (18 Dec 2026): its name and its state as chips
function Where({ what, children }: { what: string; children: ReactNode }) {
  return (
    <span className="sgroup">
      <span className="mut">{what}</span>
      {children}
    </span>
  );
}
function Worker({ what, w, none }: { what: string; w: BacktestList['gpu']; none: string }) {
  return (
    <Where what={what}>
      {w.configured ? (
        <>
          {w.host ? <span>{w.host}</span> : null}
          {w.running ? <Chip>1 running</Chip> : null}
          {w.queued ? <Chip>{w.queued} queued</Chip> : null}
          {!w.running && !w.queued ? <Chip>queue empty</Chip> : null}
        </>
      ) : (
        <>
          <Chip kind="dim">not set up</Chip>
          <span>{none}</span>
        </>
      )}
    </Where>
  );
}

export default function BacktestsPage() {
  const [every, setEvery] = useState(LIVE_MS);
  const poll = usePoll(getAdminBacktests, every);
  const drawer = useParamDrawer('bt');
  const sender = useSend(poll.refresh);
  const [starting, setStarting] = useState(false);
  const [guiding, setGuiding] = useState(false);   // proposals from a language model (13 Dec 2026)
  const [stop, setStop] = useState<Backtest | null>(null);
  const [del, setDel] = useState<Backtest | null>(null);
  const [again, setAgain] = useState<Backtest | null>(null);   // Run again (18 Dec 2026)
  // the group, when the values served are a group's: the dialog then shows the group's figures, not one run's
  const [serve, setServe] = useState<{ b: Backtest; group: BacktestGroup | null } | null>(null);
  const [reloads, setReloads] = useState(0);   // reloads the open drawer after its values were served or it was run again
  // The groups unfolded in the list, by their head's id (18 Dec 2026). Kept here, not in the table's rows: the page
  // component stays mounted across polls, so a group that was unfolded stays so when the list is read again.
  const [unfolded, setUnfolded] = useState<string[]>([]);
  const toggle = (id: string) => setUnfolded((u) => (u.includes(id) ? u.filter((x) => x !== id) : [...u, id]));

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
      help={PAGE_HELP}
      helpMore={{ to: `${WIKI}#backtests-from-the-admin-pages`, label: 'Backtests in the wiki' }}
      aside={
        <>
          {/* why it is disabled is in the status line under the head (the GPU worker's state), not in a hover title */}
          <button type="button" className="btn" onClick={() => { sender.reset(); setGuiding(true); }} disabled={!d || !d.gpu.configured}>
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
  // this server's own queue takes a backtest only without a DL360: with one it is named while something still runs or waits here
  const here = d.scheduler && (!d.cpu.configured || d.scheduler.running || d.scheduler.queued) ? d.scheduler : null;
  const watch = drawer.value ? drawerWatch(d.backtests, drawer.value, poll.at) : null;
  // Run again reads the group of the clicked run: its own when it is the head, else its head's in the list
  const againGroup = again ? again.group ?? d.backtests.find((x) => x.id === again.groupHead)?.group ?? null : null;
  return (
    <div className="admin">
      {head}
      {/* where a backtest can run and what each place is doing, as chips; the explanation is behind the title's "?" */}
      <p className="statusline">
        {here ? (
          <Where what="This server">
            {d.cpu.configured ? null : <Chip>{here.budget ? `up to ${minutes(here.budget)} now` : 'waits for the next scheduled run'}</Chip>}
            {here.running ? <Chip>1 running</Chip> : null}
            {here.queued ? <Chip>{here.queued} queued</Chip> : null}
          </Where>
        ) : null}
        <Worker what="GPU worker" w={d.gpu} none="deep-learning rows and Ask a language model cannot start" />
        <Worker what="DL360" w={d.cpu} none="its rows run on this server" />
      </p>
      {d.backtests.length ? (
        <BacktestTable
          d={d}
          unfolded={unfolded}
          onToggle={toggle}
          onOpen={drawer.open}
          onStop={(b) => { sender.reset(); setStop(b); }}
          onDelete={(b) => { sender.reset(); setDel(b); }}
          onAgain={(b) => { sender.reset(); setAgain(b); }}
        />
      ) : (
        <p className="note">No backtest yet.</p>
      )}
      {drawer.value && watch ? (
        <BacktestDrawer
          key={`${drawer.value}-${reloads}`}
          id={drawer.value}
          stamp={watch.stamp}
          served={watch.served}
          gpu={d.gpu.configured}
          onClose={drawer.close}
          onOpen={drawer.open}
          onServe={(b, group) => { sender.reset(); setServe({ b, group }); }}
          onAgain={(b) => { sender.reset(); setAgain(b); }}
        />
      ) : null}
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
      {again ? (
        <RunAgain
          b={again}
          group={againGroup}
          sender={sender}
          onDone={() => {
            // the new runs fold under the group's head: unfold it, and read the open drawer again
            setUnfolded((u) => (u.includes(again.groupHead) ? u : [...u, again.groupHead]));
            setAgain(null);
            setReloads((n) => n + 1);
          }}
          onCancel={() => setAgain(null)}
        />
      ) : null}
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
          lines={[
            'Its record and result leave this list. This cannot be undone. Nothing that is served changes: a backtest writes none of it.',
            del.group && del.group.counts.runs === 2
              ? 'The other run of its group stays.'
              : del.group && del.group.counts.runs > 2 ? `The other ${del.group.counts.runs - 1} runs of its group stay, under the oldest of them.` : '',
          ]}
        />
      ) : null}
      {serve ? (
        <Confirm
          title={`Serve the tried values of ${short(serve.b.row)} on ${serve.b.game}`}
          action={`Serve ${serve.b.tried.length === 1 ? 'this value' : `these ${serve.b.tried.length} values`}`}
          busy={sender.busy}
          error={sender.error}
          onConfirm={() => void sender.send(`/api/admin/backtests/${encodeURIComponent(serve.b.id)}/serve`).then((done) => { if (done) { setServe(null); setReloads((n) => n + 1); } })}
          onCancel={() => setServe(null)}
          lines={[
            serve.b.tried.map((t) => `${t.key} = ${String(t.value)}`).join(' · '),
            // what the values did (18 Dec 2026): a group's means over its runs, else this one run's figures
            ...(serve.group && serve.group.counts.counted > 1 ? groupFigures(serve.group) : [ownFigures(serve.b)]),
            'They become manual values on Parameters: used from the game’s next run, and they win over the tuners until you release them there.',
            'A backtest result on past draws is no promise for the next ones.',
          ]}
        />
      ) : null}
      <Toast toast={sender.toast} onClose={sender.dismiss} />
    </div>
  );
}

// Run again (18 Dec 2026): how many runs, whether the served values are repeated as often, and what it costs - from
// the record's own duration. The server takes everything else from the record (POST .../start with rerunOf) and
// attaches the new runs to the group's first run, whichever run of the group was clicked.
// The reference is the group's, not the clicked run's (18 Dec 2026): the server repeats the oldest finished run of the
// served values that the group's comparison counts, the same from every run of the group. So the tick is offered when
// the group has such a run (comparison.runs.reference), and on a run without a group when its own reference is done on
// the same draws. A hint only: the server decides, and its answer says what was queued and what the runs are read
// against.
// the two reasons that say the reference walked other draws (backtests.js: the group's comparison, a record's own reference)
const OTHER_DRAWS = ['no reference run on the same draws', 'not the same draws: a draw came in between the two runs'];
function RunAgain({ b, group, sender, onDone, onCancel }: { b: Backtest; group: BacktestGroup | null; sender: Sender; onDone: (done: BacktestRerunDone) => void; onCancel: () => void }) {
  const [runs, setRuns] = useState('1');
  const [withReference, setWithReference] = useState(true);
  const uid = useId();
  const f = b.reference;
  const cmp = group ? group.comparison : null;
  const onDraws = group ? Boolean(cmp && cmp.runs.reference > 0) : Boolean(f && f.status === 'done' && f.why === null);
  // a try whose served values cannot be repeated: why, in the server's words where it gave them
  const why = onDraws ? null : group ? (cmp ? cmp.why ?? 'no finished reference run' : null) : f ? f.why ?? `the reference is ${f.status}` : null;
  // The served values ran on other draws (a draw came in between the two runs): the server then runs them on these
  // draws, from the values of a finished reference run (18 Dec 2026), so the tick is offered there too.
  const otherDraws = why !== null && OTHER_DRAWS.includes(why);
  const repeatable = onDraws || otherDraws;
  const whyNot = repeatable ? null : why;
  const n = Number(runs);
  const bad = runs.trim() === '' || !Number.isInteger(n) || n < 1 || n > BACKTEST_REPEATS_MAX ? `Runs: a whole number from 1 to ${BACKTEST_REPEATS_MAX}` : null;
  const both = repeatable && withReference;
  const through = throughOf(b) ?? (group ? group.through : null);
  const total = b.seconds !== null && !bad ? b.seconds * n * (both ? 2 : 1) : null;
  const send = async () => {
    if (bad) return;
    const done = await sender.send<BacktestRerunDone>(BACKTEST_START, backtestRerunBody(b.id, n, repeatable ? withReference : undefined));
    if (done) onDone(done);
  };
  return (
    <Confirm
      title={`Run again: ${short(b.row)} on ${b.game}`}
      action={bad || n === 1 ? 'Run again' : `Run ${n} times`}
      busy={sender.busy}
      error={sender.error ?? (runs.trim() === '' ? null : bad)}
      disabled={Boolean(bad)}
      onConfirm={() => void send()}
      onCancel={onCancel}
      help={
        <>
          <p>
            A deep-learning retrain starts from a random start and trains against the clock, so the same values on the same draws give another result every run. Run again
            repeats this backtest with the values it ran with, on the draws it walked, whatever came in since.
          </p>
          <p>
            The runs fold under the first one in the list, which then shows the mean and the spread between runs. That spread is the chance in a retrain on these draws: it
            says nothing about other draws. Nothing that is served changes.
          </p>
          <p>
            A repeat is checked against the fingerprint of the first run&apos;s training data and fails in words when a row was changed, added or removed since. A first run
            from before 18 Dec 2026 has none: it is run again once first, unchecked, and later repeats are checked against the data of that repeat.
          </p>
        </>
      }
      helpMore={{ to: `${WIKI}#run-again`, label: 'Run again in the wiki' }}
      lines={[
        through ? `The same ${drawsText(b.days)}, up to ${day(through)}.` : '',
        againUnchecked(b, group, both) ? NO_FINGERPRINT_AGAIN : '',
        total !== null
          ? `About ${minutes(total)} on the GPU worker, one after the other${both ? ' (each run behind a run of the served values)' : ''}.`
          : bad ? '' : 'On the GPU worker, one after the other; this record holds no duration to tell how long.',
        'The Council rows run without their GPU members while it runs.',
      ]}
    >
      <div className="field">
        <FieldHelp label="Runs" htmlFor={`${uid}runs`}>
          How often the backtest is repeated in this request, 1 to {BACKTEST_REPEATS_MAX}. A difference with the served values is read as above or below its bar from
          three runs a side, the first run counted: with fewer the page says too few runs to tell. With three a side the bar is about three times the standard error,
          more when the two sides differ in spread.
        </FieldHelp>
        <input id={`${uid}runs`} value={runs} onChange={(e) => setRuns(e.target.value)} inputMode="numeric" autoComplete="off" />
      </div>
      {repeatable ? (
        <div className="tickfield">
          <FieldHelp
            label={
              <label>
                <input type="checkbox" checked={withReference} onChange={(e) => setWithReference(e.target.checked)} /> Also repeat the served values
              </label>
            }
            title="repeating the served values"
          >
            The reference, the run of the served values, is a random retrain too. One reference run puts its own chance into every difference, and it does not average
            out. Ticked, each repeat runs behind a new run of the served values, so both sides get a spread: twice the time. Unticked, every repeat is read against the
            oldest finished run of the served values on these draws, when there is one.
          </FieldHelp>
          {otherDraws ? <p className="line mut">The served values ran on other draws: ticked, they are run on these draws.</p> : null}
        </div>
      ) : whyNot ? (
        <p className="line mut">The served values are not repeated ({whyNot}): the repeats have no reference run to be read against.</p>
      ) : null}
    </Confirm>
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
      {/* one line, cut short: the drawer's Run section has the whole error */}
      {b.error ? <span className="sub clip1">{b.error}</span> : null}
    </span>
  );
}

// A try against the served values in one chip (18 Dec 2026): on the figure the line leads with - the score's
// difference a draw, or the tickets'. The chip carries the standard error over the draws and the unit, as the row did
// before it was one chip: "vs served +0.0012 ± 0.0004", "vs served +3.00 ± 3.10 EUR a draw"; a total without a
// standard error says that it is one ("vs served +84 EUR in total"). The number of draws is in the drawer. While there
// is nothing to compare: where the reference stands.
function versus(b: Backtest, onScore: boolean): ReactNode {
  const f = b.reference;
  if (!f) return null;
  const k = f.book;
  const score = f.comparable && f.diff ? `${signed(f.diff.mean)}${f.diff.se !== null ? ` ± ${fixed(f.diff.se, 4)}` : ''}` : null;
  if (onScore && score) return <Chip>vs served {score}</Chip>;
  if (k) return <Chip>vs served {bookDiff(k, ' matched')}</Chip>;
  if (score) return <Chip>vs served {score} skill</Chip>;
  if (f.status === 'queued' || f.status === 'running' || (f.status === 'done' && !b.result)) return <Chip>reference {f.status}</Chip>;
  return f.why ? <Chip kind="dim">no comparison with served</Chip> : null;
}

// The result in one line (18 Dec 2026): the headline figure in bold with its unit word, the comparison with the served
// values as one chip, "input-blind" when the run is. A group's head leads with the mean over its runs and the pooled
// comparison instead, once two runs count, and ends with the button that unfolds its runs. Everything else the line
// used to carry (draws scored, lockbox, numbers matched, variety, the served run's own figures, the gate) is in the
// drawer.
function ResultCell({ b, open, onToggle }: { b: Backtest; open: boolean; onToggle: () => void }) {
  const r = b.result;
  const g = b.group;
  const lead = g ? leadOf(g) : null;
  const v = r ? varietyOf(r.tuning) : null;
  let main: ReactNode = null;
  let vs: ReactNode = null;
  if (g && lead) {
    const s = g.figures[lead]!;
    main = (
      <span>
        <b>{figMean(lead, g.unit, s)}</b>
        {figTail(lead, g.unit, s)} {figWord(lead, g.unit)} <span className="mut">over {runsText(s.n)}</span>
      </span>
    );
    const cmp = g.comparison;
    // on the figure the line leads with; when the two sides do not both hold it (a try with a score against served
    // values without one), on the first figure they do, with its word (18 Dec 2026)
    const key = cmp && cmp.figures ? (cmp.figures[lead] ? lead : FIGS.find((k) => cmp.figures![k] !== null) ?? null) : null;
    const p = key && cmp && cmp.figures ? cmp.figures[key] : null;
    // the one chip a group's line colours: a difference above its bar (the server's verdict); the words on it say so too
    if (cmp && key && p) {
      vs = (
        <Chip kind={pooledAbove(p) ? 'chg' : 'flat'}>
          vs served {pooledFigure(key, cmp.unit, p)}
          {key !== lead ? ` ${figWord(key, cmp.unit)}` : ''} · {pooledChip(p)}
        </Chip>
      );
    } else if (cmp && cmp.why) vs = <Chip kind="dim">vs served: {cmp.why}</Chip>;
  } else if (r) {
    const tk = r.tuning.kind === 'skill_vs_counts' ? ticketsOf(r.tuning, r.hitsUnit) : null;
    main =
      r.score !== null ? (
        <span>
          <b>{fixed(r.score, 4)}</b> {kindWord(r.tuning.kind)}
        </span>
      ) : tk ? (
        <span>
          <b>{tk.main}</b> {tk.word === 'numbers matched' ? 'matched' : tk.word}
        </span>
      ) : (
        <b>no score</b>
      );
    vs = versus(b, r.score !== null);
  } else {
    vs = versus(b, true);
    if (!vs) main = <span className="mut">{DASH}</span>;
  }
  const c = g ? g.counts : null;
  return (
    <span className="resline">
      {main}
      {vs}
      {v && v.blind ? <Chip kind="down">input-blind</Chip> : null}
      {/* a group of one run (the last one left of a group) has nothing to unfold: no button */}
      {c && c.runs > 1 ? (
        <button type="button" className="btn sm foldbtn" aria-expanded={open} onClick={onToggle}>
          {c.queued + c.running > 0 ? `${c.done} of ${c.runs} done` : `${runsText(c.runs)}${c.leftOut ? `, ${c.leftOut} left out` : ''}`}
        </button>
      ) : null}
    </span>
  );
}

// What sets a run apart, as one line of grey chips under its name (18 Dec 2026). served: this run's tried values were
// served - or, on a group's head, those of any run of its group (the values are the group's).
function RowChips({ b, served }: { b: Backtest; served: boolean }) {
  const chips = [
    b.tried.length ? `try · ${b.tried.length} ${b.tried.length === 1 ? 'value' : 'values'}` : null,
    served ? 'values served' : null,
    b.values === 'tuned' ? 'tuned only' : b.manual.length ? `${b.manual.length} manual` : null,
    b.referenceFor ? 'reference' : null,
    b.rerunOf ? 'repeat' : null,
    b.guided ? 'LLM' : null,
    b.worker === 'gpu' ? 'GPU' : b.worker === 'cpu' ? 'DL360' : null,
    // on a group's head only (20 Dec 2026): its line gives figures over runs that are not known to have read the same data
    groupUnchecked(b.group) ? 'no data fingerprint' : null,
  ].filter((c): c is string => c !== null);
  if (!chips.length) return null;
  return (
    <span className="sub chipline">
      {chips.map((c) => (
        <Chip key={c}>{c}</Chip>
      ))}
    </span>
  );
}

function BacktestTable({ d, unfolded, onToggle, onOpen, onStop, onDelete, onAgain }: {
  d: BacktestList; unfolded: string[]; onToggle: (id: string) => void; onOpen: (id: string) => void; onStop: (b: Backtest) => void; onDelete: (b: Backtest) => void;
  onAgain: (b: Backtest) => void;
}) {
  // A repeat is folded under its group's head, which the list gives right before it (18 Dec 2026): it shows while
  // the head is unfolded - and always when the list does not hold its head, so no run is out of reach.
  const ids = new Set(d.backtests.map((b) => b.id));
  const rows = d.backtests.filter((b) => b.groupHead === b.id || !ids.has(b.groupHead) || unfolded.includes(b.groupHead));
  // Serve marks the one run it was asked on, and a group's runs share their tried values: the head says "values
  // served" when any run of its group was served, so a folded group shows it (18 Dec 2026)
  const servedHeads = new Set(d.backtests.filter((b) => b.servedAt).map((b) => b.groupHead));
  return (
    // the page head carries the title and the counts (18 Dec 2026): the card says only what the page head does not
    <Card title="Runs" meta={['newest first']} flush>
      <table className="tbl stk">
        <thead>
          <tr>
            <th>Model</th>
            <th>Game</th>
            <th>Draws</th>
            <th>Status</th>
            <th>Result</th>
            <th>Requested</th>
            <th aria-label="Actions" />
          </tr>
        </thead>
        <tbody>
          {rows.map((b) => (
            <tr key={b.id} className={b.groupHead !== b.id && ids.has(b.groupHead) ? 'rep' : undefined}>
              <td data-l="Model">
                <button type="button" className="linkbtn" onClick={() => onOpen(b.id)}>
                  {short(b.row)}
                </button>
                <RowChips b={b} served={Boolean(b.servedAt) || (b.groupHead === b.id && servedHeads.has(b.id))} />
              </td>
              <td data-l="Game">{b.game}</td>
              <td data-l="Draws" className="num">
                {b.days}
              </td>
              <td data-l="Status">
                <StatusCell b={b} />
              </td>
              <td data-l="Result">
                <ResultCell b={b} open={unfolded.includes(b.id)} onToggle={() => onToggle(b.id)} />
              </td>
              {/* when it was asked for, not when it ran (18 Dec 2026); who asked and when it ran are in the drawer's Run section */}
              <td data-l="Requested" className="mut">
                {stamp(b.requestedAt)}
              </td>
              <td>
                <span className="acts">
                  {b.status === 'running' || b.status === 'queued' ? (
                    <button type="button" className="btn sm danger" onClick={() => onStop(b)}>
                      {b.status === 'running' ? 'Stop' : 'Cancel'}
                    </button>
                  ) : (
                    <>
                      {canAgain(b) ? (
                        <button type="button" className="btn sm" onClick={() => onAgain(b)} disabled={!d.gpu.configured}>
                          Run again
                        </button>
                      ) : null}
                      <button type="button" className="btn sm" onClick={() => onDelete(b)}>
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

// Every scored draw, the values the backtest ran with, and the manual ones among them. A run of a group reads the
// group from its head's record (the single view gives it on the head only), so every run's drawer has the Repeats.
// stamp (drawerWatch, 18 Dec 2026): both records are read again when it changes - with the list's poll while a run of
// the group is queued or running - and the body stays mounted meanwhile, so an open help and what was unfolded stay.
// A reading that fails keeps the last record in view under its error. Each record is read one reading at a time
// (useWatched): the first answer shows when it arrives, whatever the stamps did meanwhile.
function BacktestDrawer({ id, stamp, served, gpu, onClose, onOpen, onServe, onAgain }: {
  id: string; stamp: string; served: Served; gpu: boolean; onClose: () => void; onOpen: (id: string) => void; onServe: (b: Backtest, group: BacktestGroup | null) => void;
  onAgain: (b: Backtest) => void;
}) {
  const load = useWatched(() => getAdminBacktest(id), id, stamp);
  const b = useLast(load);
  const headId = b && b.groupHead !== b.id ? b.groupHead : null;
  const head = useWatched<Backtest | null>(() => (headId ? getAdminBacktest(headId) : Promise.resolve(null)), headId ?? '', stamp);
  const headRec = useLast(head);
  const theirs = headId && headRec && headRec.id === headId ? headRec.group : null;
  const group = b ? b.group ?? theirs : null;
  return (
    <Drawer title={b ? `${short(b.row)} · ${b.game}` : 'Backtest'} sub={b ? `${b.days} draws · ${b.values} values${b.tried.length ? ` · trying ${b.tried.length} other` : ''} · ${b.status}` : undefined} onClose={onClose}>
      {load.kind === 'loading' && !b ? <Loading /> : null}
      {load.kind === 'error' ? <Failed error={load.error} retry={load.retry} bare /> : null}
      {b ? (
        <DrawerBody
          b={b}
          group={group}
          groupBusy={Boolean(headId) && !group && head.busy}
          groupError={headId && head.kind === 'error' ? head.error : null}
          groupRetry={head.retry}
          served={b.servedAt ? { at: b.servedAt, by: b.servedBy } : served}
          gpu={gpu}
          onOpen={onOpen}
          onServe={onServe}
          onAgain={onAgain}
        />
      ) : null}
    </Drawer>
  );
}

// One labelled figure of a drawer section (dl.figs): the label, the figure, and what qualifies it in a few small words
function Fig({ label, value, note, mut }: { label: string; value: ReactNode; note?: ReactNode; mut?: boolean }) {
  return (
    <div>
      <dt>{label}</dt>
      <dd className={mut ? 'mut' : undefined}>
        {value}
        {note ? <small>{note}</small> : null}
      </dd>
    </div>
  );
}

const DL_HELP = (
  <>
    <p>
      <b>Score</b>: the deep-learning tuner&apos;s score, minus the mean excess loss over the counts. 0 = as good as serving the counts, above 0 = better. Its standard
      error is over the draws; the retrains are on almost the same history, so it is a floor, not a test.
    </p>
    <p>
      <b>Tickets</b>: each retrain&apos;s ticket is set against the draw it was made for; none of it is in the score. An older record holds the tuner&apos;s total only,
      each ticket against the draw after its own, and no figure per draw. p: how often fair draws match at least as many numbers with these tickets. One run among many:
      no proof on its own.
    </p>
    <p>
      <b>Input-blind</b>: the row gives the same ticket whatever it is shown (the gate&apos;s variety rule). A row can equal the counts and still give one ticket for every
      draw; the score alone does not show it.
    </p>
    <p>
      <b>Validation share</b>: at 0 the row trains on every draw, so there is no held-back loss and no loss score. At another share than 0.2 the loss is read on other
      draws, so it does not compare with a run at another share.
    </p>
    <p>
      <b>Lockbox</b>: the lockbox draws are retrained but not scored or shown. Each retrain&apos;s own validation split still contains the lockbox period, as in the tuner.
    </p>
    <p>
      <b>Gate</b>: the deep-learning gate&apos;s scores of the served values and the defaults show when the gate scored the same window size; the window moves with each
      new draw.
    </p>
  </>
);
const SCORE_HELP = (
  <>
    <p>The score is the mean over the scored draws minus one standard error, as the gate scores. The lockbox draws are backtested but never scored or shown.</p>
    <p>The weekend gate&apos;s scores of the served values and the defaults show when the gate scored the same window size; the window moves with each new draw.</p>
    <p>
      <b>One fit for N draws</b>: here and in the weekend gate a boosting row is not fitted again for every draw; the served row is. Its tickets can therefore differ from the
      ones it was served with.
    </p>
  </>
);
const AGAINST_HELP = (
  <>
    <p>The reference is a backtest of the served values over the same draws, run before this one when there was none.</p>
    <p>
      Each difference is this try minus the served values, per draw, with its standard error over the draws: above 0, the try is better. It cancels what the draws have
      in common, not the chance in a retrain. One run each: a small difference is not proof, and on a game that pays one prize can decide the profit of a short run.
    </p>
    <p>Run again repeats both sides; the Repeats section then sets all runs of the try against all runs of the served values.</p>
  </>
);
const REPEATS_HELP = (
  <>
    <p>
      A deep-learning retrain starts from a random start and trains against the clock, so runs of the same values on the same draws differ. A run counts when it is done
      on the same draws with the same values as the first, and did not read other data; any other is listed in grey with the reason and left out of the figures.
    </p>
    <p>
      <b>SE between runs</b>: the chance in a retrain on these draws only. It says nothing about other draws: the standard error over the draws and the caution about
      single prizes stay.
    </p>
    <p>
      <b>Try minus served</b>: the mean of the try&apos;s runs minus the mean of the served values&apos; runs, pooled, not paired. The bar is what the difference has to
      exceed: its standard error times Student&apos;s 95% value for the two sides&apos; own spreads - 2.78 with three runs a side and the same spread on both, higher when
      the sides differ in runs or spread.
    </p>
    <p>
      <b>Reading</b>: <i>above its bar</i> is the one reading that marks a change. <i>Below its bar: not shown</i> means these runs do not show a difference, which is
      not proof that there is none. With fewer than three runs on a side: <i>too few runs to tell</i>. With one run on a side, or no spread between the runs, there is
      no bar.
    </p>
    <p>Profit on pick3, keno and Joker+ hangs on single prizes: the numbers matched and the score are the steadier figures.</p>
    <p>More tries on the same draws is more selection on chance: a repeat checks one candidate, it does not rescue the best of many.</p>
    <p>
      <b>No data fingerprint</b>: a first run from before 18 Dec 2026 holds no fingerprint of its training data, so it is run again once first, unchecked: rows may
      have been changed, added or removed in the history since the first run. Later repeats are checked against the data of that repeat, not of the first run.
    </p>
  </>
);

// The runs of a group together (18 Dec 2026): one line a run, the figures over the runs that count, and the try's
// runs against the served values' runs. The one caveat in view is the server's own line for the case that holds.
function Repeats({ b, g, busy, error, retry, onOpen }: {
  b: Backtest; g: BacktestGroup | null; busy: boolean; error: Error | null; retry: () => void; onOpen: (id: string) => void;
}) {
  if (!g) {
    if (!busy && !error) return null;
    return <Section title="Repeats">{error ? <Failed error={error} retry={retry} bare /> : <p className="line mut">Reading the group…</p>}</Section>;
  }
  const c = g.counts;
  const cmp = g.comparison;
  const eur = g.unit === 'eur';
  const pooledKeys = cmp && cmp.figures ? FIGS.filter((k) => cmp.figures![k] !== null && !(k === 'matched' && cmp.unit === 'hits' && cmp.figures!.tickets !== null)) : [];
  // the line under the tables: the server's line for the case the run counts make (one run on a side); a figure
  // without spread between its runs is said on that figure's own line
  const note = pooledKeys.map((k) => cmp!.figures![k]!).filter((p) => p.kind !== 'no spread between the runs').map((p) => p.note).find(Boolean) ?? null;
  const spreadShown = figsOf(g).some((k) => g.figures[k]!.se !== null);
  const caveat = note ?? (spreadShown ? 'spread between retrains on these draws only' : c.counted === 1 ? 'one run counts: no spread' : null);
  return (
    <Section title="Repeats" help={REPEATS_HELP} helpMore={{ to: `${WIKI}#run-again`, label: 'Run again in the wiki' }}>
      {/* the group could not be read again: the figures below are the last reading */}
      {error ? <Failed error={error} retry={retry} bare /> : null}
      <p className="line">
        <b>{runsText(c.runs)}</b> · {c.counted} counted
        {c.running ? ` · ${c.running} running` : ''}
        {c.queued ? ` · ${c.queued} queued` : ''}
        {c.leftOut ? ` · ${c.leftOut} left out` : ''} · the same {drawsText(g.draws)}
        {g.through ? `, up to ${day(g.through)}` : ''}
      </p>
      {uncheckedLines(g).map((line) => (
        <p key={line} className="line mut">
          {line}
        </p>
      ))}
      {g.runs.length ? (
        <div className="figtbl">
          <table className="tbl">
            <thead>
              <tr>
                <th>Run</th>
                <th>Status</th>
                <th className="num">Score</th>
                {eur ? <th className="num">Profit EUR</th> : null}
                <th className="num">Matched</th>
                <th className="num">Different tickets</th>
              </tr>
            </thead>
            <tbody>
              {g.runs.map((x) => {
                const v = varietyOf(x.tuning);
                const matched = x.matched ?? (eur ? null : x.tickets);
                return (
                  <tr key={x.id} className={x.counted ? undefined : 'none'}>
                    <td>
                      {x.id === b.id ? (
                        stamp(x.startedAt ?? x.requestedAt)
                      ) : (
                        <button type="button" className="linkbtn" onClick={() => onOpen(x.id)}>
                          {stamp(x.startedAt ?? x.requestedAt)}
                        </button>
                      )}
                      {x.id === b.id ? <span className="sub">this run</span> : null}
                    </td>
                    <td>
                      {x.counted ? <Chip>{x.status}</Chip> : <Chip kind="dim">{x.reason ?? x.status}</Chip>}
                      {x.error ? <span className="sub">{x.error}</span> : null}
                    </td>
                    <td className="num">{x.score === null ? DASH : fixed(x.score, 4)}</td>
                    {eur ? <td className="num">{x.tickets === null ? DASH : signedFixed(x.tickets, Number.isInteger(x.tickets) ? 0 : 2)}</td> : null}
                    <td className="num">{matched === null ? DASH : `${matched}${x.matchedOf !== null ? ` of ${x.matchedOf}` : ''}`}</td>
                    <td className="num">
                      {v ? v.count : DASH}
                      {v && v.blind ? (
                        <span className="sub">
                          <Chip kind="down">input-blind</Chip>
                        </span>
                      ) : null}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : null}
      {figsOf(g).length ? (
        <div className="figtbl">
          <table className="tbl">
            <thead>
              <tr>
                <th>Over the counted runs</th>
                <th className="num">Mean</th>
                <th className="num">SE between runs</th>
                <th className="num">Runs</th>
                <th className="num">Lowest to highest</th>
              </tr>
            </thead>
            <tbody>
              {figsOf(g).map((k) => {
                const s = g.figures[k]!;
                const digits = figDigits(k, g.unit, s);
                return (
                  <tr key={k}>
                    <td>{figLabel(k, g.unit)}</td>
                    <td className="num strong">{figMean(k, g.unit, s)}</td>
                    <td className="num">{s.se === null ? DASH : fixed(s.se, digits)}</td>
                    <td className="num">{s.n}</td>
                    <td className="num">
                      {figValue(k, g.unit, s.lowest, digits)} to {figValue(k, g.unit, s.highest, digits)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : c.counted ? null : (
        <p className="line mut">No run counts yet: no figure.</p>
      )}
      {cmp && cmp.figures && pooledKeys.length ? (
        <div className="figtbl">
          <table className="tbl">
            <thead>
              <tr>
                <th>Try minus served</th>
                <th className="num">Difference</th>
                <th className="num">SE</th>
                <th className="num">Runs</th>
                <th className="num">Bar</th>
                <th>Reading</th>
              </tr>
            </thead>
            <tbody>
              {pooledKeys.map((k) => {
                const p = cmp.figures![k]!;
                const digits = pooledDigits(k, cmp.unit, p);
                const reading = pooledReading(p);
                return (
                  <tr key={k}>
                    <td>{figLabel(k, cmp.unit)}</td>
                    <td className="num strong">{signedFixed(p.difference, digits)}</td>
                    <td className="num">{p.se === null ? DASH : fixed(p.se, digits)}</td>
                    <td className="num">
                      {p.nTry} against {p.nRef}
                    </td>
                    <td className="num">
                      {/* one digit more than the difference, so the two do not round to the same figure */}
                      {p.bar === null ? DASH : fixed(p.bar, digits + 1)}
                      {p.bar !== null && p.t !== null ? <span className="sub">{fixed(p.t, 2)} × SE</span> : null}
                    </td>
                    <td>{p.verdict ? <Chip kind={pooledAbove(p) ? 'chg' : 'flat'}>{p.verdict}</Chip> : <span className="mut">{reading ?? DASH}</span>}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : null}
      {cmp && !cmp.figures ? <p className="line mut">No comparison with the served values{cmp.why ? `: ${cmp.why}` : ''}.</p> : null}
      {caveat || (cmp && cmp.head) ? (
        <p className="line mut">
          {caveat ? `${cap(caveat)}.` : ''}
          {cmp && cmp.head ? (
            <>
              {caveat ? ' ' : ''}
              <button type="button" className="linkbtn" onClick={() => onOpen(cmp.head!)}>
                The served values&apos; runs
              </button>
            </>
          ) : null}
        </p>
      ) : null}
    </Section>
  );
}

function DrawerBody({ b, group, groupBusy, groupError, groupRetry, served, gpu, onOpen, onServe, onAgain }: {
  b: Backtest; group: BacktestGroup | null; groupBusy: boolean; groupError: Error | null; groupRetry: () => void; served: Served; gpu: boolean; onOpen: (id: string) => void;
  onServe: (b: Backtest, group: BacktestGroup | null) => void; onAgain: (b: Backtest) => void;
}) {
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
  const share = num('validation_share');
  const through = throughOf(b);
  // the gate's scores on this backtest's scale, as one labelled line
  const gateLine = (name: string) =>
    gate ? (
      <p className="line mut">
        {name} of {stamp(gate.date)}, {gate.windowDays ?? '?'} draws: served values <b>{fixed(gate.incumbent, 4)}</b>
        {gate.default !== null ? (
          <>
            {' '}
            · defaults <b>{fixed(gate.default, 4)}</b>
          </>
        ) : null}{' '}
        · the window moves with each new draw
      </p>
    ) : null;
  // the try and the served values side by side: each side's own figures
  const sides = f
    ? [
        r ? { name: 'This try', score: r.score, book: k ? k.mine : null, matched: k && k.matched ? `${k.matched.mine} of ${k.matched.mineOf}` : null, v: variety } : null,
        f.score !== null || fVariety || k ? { name: 'Served values', score: f.score, book: k ? k.theirs : null, matched: k && k.matched ? `${k.matched.theirs} of ${k.matched.theirsOf}` : null, v: fVariety } : null,
      ].filter((s): s is NonNullable<typeof s> => s !== null)
    : [];
  const withServed = sides.some((s) => s.name === 'Served values');
  return (
    <>
      <Section title="Run">
        <p className="line">
          Started by {b.by} {stamp(b.requestedAt)}
          {b.startedAt ? ` · ran ${stamp(b.startedAt)}` : ''}
          {b.seconds !== null ? ` for ${minutes(b.seconds)}` : ''}
          {r && r.worker ? ` on ${r.worker}` : ''}
          {b.error ? <span className="mut"> · {b.error}</span> : null}
        </p>
        {b.rerunOf ? (
          <p className="line mut">
            A repeat: the same {drawsText(b.days)}
            {through ? `, up to ${day(through)}` : ''}, with the first run&apos;s values.
          </p>
        ) : null}
        {canAgain(b) ? (
          <p className="line">
            <button type="button" className="btn" onClick={() => onAgain(b)} disabled={!gpu}>
              Run again
            </button>{' '}
            <span className="mut">{gpu ? 'the same draws, the same values' : 'no GPU worker is set up'}</span>
          </p>
        ) : null}
      </Section>
      {r && t.kind === 'skill_vs_counts' ? (
        <Section
          title={noLoss ? 'Result' : 'Score'}
          aside={
            <>
              {variety && variety.blind ? <Chip kind="down">input-blind</Chip> : null}
              {share === 0 ? <Chip kind="chg">no validation</Chip> : null}
            </>
          }
          help={
            <>
              {DL_HELP}
              {/* the record's own words (RunBacktest.weights_note, 2026-12-23); a record from before has none */}
              {typeof t.weights === 'string' && t.weights ? (
                <p>
                  <b>Weights</b>: {t.weights}.
                </p>
              ) : null}
            </>
          }
          helpMore={{ to: `${WIKI}#the-deep-learning-rows`, label: 'The deep-learning rows in the wiki' }}
        >
          <dl className="figs">
            {noLoss ? null : <Fig label="Score" value={fixed(r.score, 4)} note={num('score_se') !== null ? `SE ${fixed(num('score_se'), 4)} over ${drawsText(scoredOf(r))}: a floor` : undefined} />}
            {tk ? <Fig label={tk.euro ? 'Profit' : tk.word === 'numbers matched' ? 'Numbers matched' : 'Hits'} value={tk.main} note={`on ${drawsText(tk.draws)}${noLoss ? '' : ' · not in the score'}`} /> : null}
            {!tk && noLoss ? <Fig label="Score" value="no score" mut /> : null}
            {tk && tk.count ? <Fig label="Numbers matched" value={tk.count} /> : null}
            {tk && tk.chance !== null ? <Fig label="Fair draws give" value={fixed(tk.chance, 1)} note={tk.p !== null ? `${pText(tk.p)} · one run: no proof` : undefined} /> : null}
            {variety ? <Fig label="Different tickets" value={variety.count} note={variety.top !== null ? `the most common one on ${pct(variety.top)}` : undefined} /> : null}
          </dl>
          {noLoss && typeof t.reason === 'string' && t.reason ? <p className="line mut">No score: {t.reason}.</p> : null}
          {noLoss ? null : (
            <p className="line mut">
              0 = as good as the counts, above 0 = better · learns on {num('learns_days') ?? 0} of {drawsText(scoredOf(r))} · validation includes the lockbox period
            </p>
          )}
          {tk && tk.late ? <p className="line mut">An older total: each ticket against the draw after its own, no figure per draw.</p> : null}
          {variety && variety.windows !== null ? <p className="line mut">Within a retrain, {pct(variety.windows)} of its validation windows get the same ticket.</p> : null}
          {share !== null && share !== 0 && share !== 0.2 ? <p className="line mut">Validation share {fixed(share, 2)}: does not compare with a run at another share.</p> : null}
          <p className="line mut">
            {share === 0
              ? `${cap(drawsText(r.dayCount))} retrained on every draw (validation share 0): none scored on a loss`
              : `${cap(drawsText(scoredOf(r)))} scored`}
            {r.lockboxWithheld ? ` · ${drawsText(r.lockboxWithheld, 'lockbox ')} retrained, not ${share === 0 ? '' : 'scored or '}shown` : ''}
          </p>
          {gateLine('Deep-learning gate')}
        </Section>
      ) : r ? (
        <Section title="Score" help={SCORE_HELP} helpMore={{ to: `${WIKI}#backtests-from-the-admin-pages`, label: 'Backtests in the wiki' }}>
          <dl className="figs">
            <Fig label={`Score · ${kindText(t.kind)}`} value={r.score === null ? 'no score' : fixed(r.score, 4)} mut={r.score === null} note="the mean minus one SE" />
            {num('hits_mean') !== null ? <Fig label="Mean hits a draw" value={fixed(num('hits_mean'), 3)} /> : num('log_score_mean') !== null ? <Fig label="Mean log score" value={fixed(num('log_score_mean'), 3)} /> : null}
            {num('score_se') !== null ? <Fig label="SE" value={fixed(num('score_se'), 3)} note={`over ${drawsText(r.dayCount)}`} /> : null}
            {num('profit_per_bet') !== null ? <Fig label="Profit per bet" value={`${fixed(num('profit_per_bet'), 2)} EUR`} /> : null}
            {profit !== null ? <Fig label="Profit over the draws" value={`${fixed(profit, 2)} EUR`} /> : null}
          </dl>
          <p className="line mut">
            {cap(drawsText(r.dayCount))} scored
            {r.lockboxWithheld ? ` · ${drawsText(r.lockboxWithheld, 'lockbox ')} backtested, not scored or shown` : ''}
            {r.refitEvery !== null ? ` · one fit for ${r.refitEvery} draws` : ''}
          </p>
          {gateLine('Weekend gate')}
        </Section>
      ) : null}
      {f ? (
        <Section title="Against the served values, same draws" help={AGAINST_HELP} helpMore={{ to: `${WIKI}#the-reference-of-a-try`, label: 'The reference of a try in the wiki' }}>
          {(f.comparable && f.diff) || k ? (
            <>
              <dl className="figs">
                {f.comparable && f.diff ? (
                  <Fig label="Score, try minus served" value={signed(f.diff.mean)} note={`a draw${f.diff.se !== null ? ` · ± ${fixed(f.diff.se, 4)}` : ''} · ${drawsText(f.diff.n)}`} />
                ) : null}
                {k ? (
                  <Fig
                    label={`${k.unit === 'eur' ? 'Profit' : 'Numbers matched'}, try minus served`}
                    value={k.diff ? `${signedFixed(k.diff.mean, 2)}${k.unit === 'eur' ? ' EUR' : ''}` : k.unit === 'eur' ? eurText(k.mine - k.theirs) : signedFixed(k.mine - k.theirs, 0)}
                    note={k.diff ? `a draw${k.diff.se !== null ? ` · ± ${fixed(k.diff.se, 2)}` : ''} · ${drawsText(k.diff.n)}` : `in total · ${drawsText(k.draws)} · one total each: no figure per draw, no SE`}
                  />
                ) : null}
              </dl>
              <p className="line mut">
                Above 0 = the try is better · one run each{k && k.unit === 'eur' ? ', and one prize can decide a profit' : ''}: no proof
                {group && group.counts.counted > 1 ? ' · all runs together: Repeats, below' : ''}
              </p>
            </>
          ) : (
            <p className="line mut">{f.why ?? `The reference is ${f.status}.`}</p>
          )}
          {withServed ? (
            <div className="figtbl">
              <table className="tbl">
                <thead>
                  <tr>
                    <th>{k ? `On ${drawsText(k.draws)}` : 'Each side'}</th>
                    <th className="num">Score</th>
                    {k ? <th className="num">{k.unit === 'eur' ? 'Profit EUR' : 'Matched'}</th> : null}
                    {k && k.unit === 'eur' && k.matched ? <th className="num">Matched</th> : null}
                    <th className="num">Different tickets</th>
                  </tr>
                </thead>
                <tbody>
                  {sides.map((s) => (
                    <tr key={s.name}>
                      <td>
                        {s.name}
                        {s.v && s.v.blind ? (
                          <span className="sub">
                            <Chip kind="down">input-blind</Chip>
                          </span>
                        ) : null}
                      </td>
                      <td className="num">{s.score === null ? DASH : fixed(s.score, 4)}</td>
                      {k ? <td className="num">{s.book === null ? DASH : k.unit === 'eur' ? signedFixed(s.book, Number.isInteger(s.book) ? 0 : 2) : fixed(s.book, 0)}</td> : null}
                      {k && k.unit === 'eur' && k.matched ? <td className="num">{s.matched ?? DASH}</td> : null}
                      <td className="num">
                        {s.v ? s.v.count : DASH}
                        {s.v && s.v.top !== null ? <span className="sub">most common on {pct(s.v.top)}</span> : null}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : null}
        </Section>
      ) : null}
      <Repeats b={b} g={group} busy={groupBusy} error={groupError} retry={groupRetry} onOpen={onOpen} />
      {days.length && t.kind === 'skill_vs_counts' && (booked || scoredDays) ? (
        <Section
          title={`Per draw (${days.length})`}
          help={
            <>
              {booked ? (
                <p>
                  {b.game === 'keno'
                    ? 'Ticket: the 20 numbers the retrain of that draw ranked first for it, made from the draws before it; a marked number matched. That row is no bet: the profit is that of its subsets of 5 to 10 numbers, 1 EUR each.'
                    : `Ticket: what the retrain of that draw played on it, made from the draws before it; a marked number matched${b.game === 'pick3' ? ' (a digit counts whichever its place, and once)' : b.game === 'jokerplus' ? ' (the leading and the trailing run)' : ', a repeated one once'}.`}
                </p>
              ) : null}
              {scoredDays ? (
                <p>
                  Score: above 0 = better than the counts on that retrain&apos;s validation windows, as the score above. Same ticket: the share of those windows that got
                  the retrain&apos;s most common ticket.
                </p>
              ) : null}
              {refDay ? <p>The small line under a figure is the served values&apos; figure on the same draw.</p> : null}
            </>
          }
        >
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
          {/* served: from this run or from another run of its group - the values are the same (18 Dec 2026) */}
          {served ? (
            <p className="line mut">
              Served as manual values since {stamp(served.at)}
              {served.by ? ` by ${served.by}` : ''}; release them on Parameters.
            </p>
          ) : b.status === 'done' ? (
            <p className="line">
              {/* a group's figures go into the confirmation: wait for them, and do not serve on a group that could not be read */}
              <button type="button" className="btn" onClick={() => onServe(b, group)} disabled={groupBusy || Boolean(groupError)}>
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
