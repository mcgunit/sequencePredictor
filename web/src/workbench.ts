// The Workbench's API (admin batch 4, workbench.js): every past draw of a game, one draw, and the market workbench.
// Typed and normalised like api.ts: every container is filled and every figure is a number or null, so the
// components map over them without checks. The users' Lottery (next batch) reads the same shapes from its own
// routes, with only the rows in its scope sent: the normalisers are exported for its getters.
import { MARKET_GAMES, getJson, groupOf, isScope, type GroupName, type Scope } from './api';

type Raw = Record<string, unknown>;
const o = (v: unknown): Raw => (v && typeof v === 'object' && !Array.isArray(v) ? (v as Raw) : {});
const has = (v: unknown): boolean => Boolean(v) && typeof v === 'object' && !Array.isArray(v);
const arr = (v: unknown): unknown[] => (Array.isArray(v) ? v : []);
const opt = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const num = (v: unknown, fallback: number): number => opt(v) ?? fallback;
const str = (v: unknown, fallback = ''): string => (typeof v === 'string' ? v : fallback);
const ostr = (v: unknown): string | null => (typeof v === 'string' && v ? v : null);
const bool = (v: unknown): boolean => v === true;
const nums = (v: unknown): number[] => arr(v).filter((x): x is number => typeof x === 'number' && Number.isFinite(x));
const optNums = (v: unknown): (number | null)[] => arr(v).map(opt);
const strs = (v: unknown): string[] => arr(v).filter((x): x is string => typeof x === 'string');
const pairs = (v: unknown): [number, number][] =>
  arr(v)
    .filter((p): p is [number, number] => Array.isArray(p) && opt(p[0]) !== null && opt(p[1]) !== null)
    .map((p) => [p[0], p[1]]);

// --- the shapes of a game ------------------------------------------------------------------------------------------
export type Family = 'lotto' | 'specials' | 'jokerplus' | 'keno' | 'pick3' | 'market';
const FAMILIES: Family[] = ['lotto', 'specials', 'jokerplus', 'keno', 'pick3', 'market'];
export interface TicketInfo {
  currency: string;
  price: number | null;
  sizes: [number, number] | null; // keno: the played sizes, 5 to 10
  ranking: string | null; // keno: what the 20-number row is
  triple: number | null; // pick3: the price of a triple
  bets: string[]; // pick3: the bet types a ticket plays
  note: string | null;
}
export interface Shape {
  family: Family;
  specials: string[]; // ['Star 1','Star 2'] | ['Dream'] | ['Viking'] | ['Sign'] | []
  bonus: boolean; // lotto: the 7th drawn number supplements
  positional: boolean; // pick3, jokerplus, markets: scored by slot
  money: boolean; // keno, pick3, jokerplus
  prizes: boolean; // lotto, euromillions, eurodreams: hits stay the figure, the profit by each draw's prize table next to them
  slots: string[]; // markets: the instrument per slot
  ticket: TicketInfo | null;
}
export function shapeOf(v: unknown, game: string): Shape {
  const s = o(v);
  const fam = FAMILIES.includes(s.family as Family) ? (s.family as Family) : MARKET_GAMES.includes(game) ? 'market' : 'lotto';
  const t = o(s.ticket);
  const sizes = nums(t.sizes);
  return {
    family: fam, specials: strs(s.specials), bonus: bool(s.bonus), positional: bool(s.positional), money: bool(s.money), prizes: bool(s.prizes), slots: strs(s.slots),
    ticket: has(s.ticket)
      ? { currency: str(t.currency, 'EUR'), price: opt(t.price), sizes: sizes.length === 2 ? [sizes[0], sizes[1]] : null, ranking: ostr(t.ranking),
          triple: opt(t.triple), bets: strs(t.bets), note: ostr(t.note) }
      : null,
  };
}

export interface DrawResult {
  mains: number[];
  specials: number[];
  bonus: number[];
  signName: string | null; // jokerplus: the sign by name
}
export function resultOf(v: unknown): DrawResult | null {
  if (!has(v)) return null;
  const r = o(v);
  return { mains: nums(r.mains), specials: nums(r.specials), bonus: nums(r.bonus), signName: ostr(r.signName) };
}

// The best ticket of a draw or a month, over the rows in scope: lotto and the special games N (M), Joker+ L/R (Z), the
// markets N slots; keno and pick3 have none (their figure is the profit).
export interface Best {
  mains: number | null;
  specials: number | null;
  left: number | null;
  right: number | null;
  sign: number | null;
  by: string;
}
export function bestOf(v: unknown): Best | null {
  if (!has(v)) return null;
  const b = o(v);
  return { mains: opt(b.mains), specials: opt(b.specials), left: opt(b.left), right: opt(b.right), sign: opt(b.sign), by: str(b.by) };
}

// A version of the History ranking: when it was saved (committed) and generated, by which metric, from how many draws
export interface RankVersion {
  committedAt: string | null;
  generatedAt: string | null;
  metric: string;
  metricText: string;
  minDraws: number | null;
}
export function versionOf(v: unknown, metrics: Record<string, string> = {}): RankVersion | null {
  if (!has(v)) return null;
  const r = o(v);
  const metric = str(r.metric);
  // metricKey: a version ranked on the live record names its words apart ('avg_hits:live'), so older versions keep theirs
  const key = str(r.metricKey, metric);
  return { committedAt: ostr(r.committedAt), generatedAt: ostr(r.generatedAt), metric, metricText: str(r.metricText, metrics[key] ?? metric.replace(/_/g, ' ')), minDraws: opt(r.minDraws) };
}

// --- GET /api/admin/history/:game ------------------------------------------------------------------------------------
export interface DayFigures {
  rows: number;
  tickets: number;
  profit: number | null; // money games, net, EUR; the prize-table games: over the grids it could score (null: none)
  stake: number | null;
  grids: number | null; // the prize-table games: the grids scored on the draw's prize table
  best: Best | null;
  multi: number | null; // lotto: the best hits among a row's nine numbers, when a row had extras
}
export function figuresOf(v: unknown): DayFigures | null {
  if (!has(v)) return null;
  const f = o(v);
  if (opt(f.rows) === null) return null;
  return { rows: num(f.rows, 0), tickets: num(f.tickets, 0), profit: opt(f.profit), stake: opt(f.stake), grids: opt(f.grids), best: bestOf(f.best), multi: opt(f.multi) };
}
export interface DayLine {
  date: string;
  weekday: string;
  result: DrawResult | null;
  figures: DayFigures | null; // null: no rows in scope (Top before a ranking existed)
  version: number | null; // index into History.ranking.versions
  none: string | null; // why there is no Top: 'before-first' | 'not-ranked' | 'no-ranked-row' | 'unavailable'
  // the admin: the rows in scope not live as stored, by status (late, recovered, duplicate, unchecked; 27 Oct 2026)
  liveMarks: Record<string, number> | null;
  // the users: a ticket of the five was made after the draw's sales close - shown greyed, out of the totals
  afterClose: boolean;
  // the admin: how many of the rows in scope ran on a manual setting (Admin > Parameters; 0 for the users)
  manual: number;
}
export interface Month {
  month: string; // YYYY-MM
  draws: number;
  counted: number; // draws with rows in scope (users: and not greyed); the totals are over these only
  afterClose: number; // the users: draws shown greyed, their tickets made after the sales close, out of the totals
  rows: number; // summed over the counted draws (row-draws), not a count of rows
  rowsMin: number | null; // the rows of one counted draw, fewest and most
  rowsMax: number | null;
  tickets: number;
  profit: number | null;
  stake: number | null;
  grids: number | null; // the prize-table games: the grids scored over the counted draws
  best: Best | null;
  multi: number | null;
  days: DayLine[] | null; // null: not the month this answer opened
}
export interface History {
  game: string;
  group: GroupName;
  unit: string;
  builtAt: string | null;
  scope: Scope;
  topN: number;
  shape: Shape;
  draws: number;
  counted: number;
  month: string;
  months: Month[];
  ranking: {
    first: { committedAt: string | null; generatedAt: string | null } | null; // the first saved ranking of any game
    firstOfGame: { committedAt: string | null; generatedAt: string | null } | null; // the first that ranks this game
    error: string | null; // a version could not be read: every draw (no first) or the draws it decides have no Top
    cutoff: { hour: number; zone: string; weekGames: string[]; text: string };
    versions: RankVersion[];
    metrics: Record<string, string>;
  };
  // the draws' tickets judged against their sales close (lotteryLiveness.json); null for the markets and before 27 Oct 2026.
  // afterClose: the users' line for a greyed draw
  liveness: { checked: string | null; afterClose: string | null } | null;
}
const countsOf = (v: unknown): Record<string, number> | null => {
  const out = Object.fromEntries(Object.entries(o(v)).filter(([, n]) => opt(n) !== null).map(([k, n]) => [k, n as number]));
  return Object.keys(out).length ? out : null;
};
function dayLineOf(v: unknown): DayLine {
  const d = o(v);
  const r = o(d.ranking);
  return {
    date: str(d.date), weekday: str(d.weekday), result: resultOf(d.result), figures: figuresOf(d),
    version: opt(r.v), none: ostr(r.none), liveMarks: countsOf(d.liveMarks), afterClose: bool(d.afterClose), manual: num(d.manual, 0),
  };
}
export function normHistory(raw: unknown, game: string, scope: Scope): History {
  const r = o(raw);
  const g = str(r.game, game);
  const rk = o(r.ranking);
  const metrics = Object.fromEntries(Object.entries(o(rk.metrics)).map(([k, x]) => [k, str(x, k)]));
  const cut = o(rk.cutoff);
  return {
    game: g, group: r.group === 'Lottery' || r.group === 'Markets' ? r.group : groupOf(g), unit: str(r.unit, MARKET_GAMES.includes(g) ? 'days' : 'draws'),
    builtAt: ostr(r.builtAt), scope: isScope(r.scope) ? r.scope : scope, topN: num(r.topN, 5), shape: shapeOf(r.shape, g),
    draws: num(r.draws, 0), counted: num(r.counted, 0), month: str(r.month),
    months: arr(r.months).filter(has).map((x) => {
      const m = o(x);
      return {
        month: str(m.month), draws: num(m.draws, 0), counted: num(m.counted, 0), afterClose: num(m.afterClose, 0), rows: num(m.rows, 0), rowsMin: opt(m.rowsMin), rowsMax: opt(m.rowsMax), tickets: num(m.tickets, 0),
        profit: opt(m.profit), stake: opt(m.stake), grids: opt(m.grids), best: bestOf(m.best), multi: opt(m.multi),
        days: Array.isArray(m.days) ? m.days.map(dayLineOf) : null,
      };
    }),
    ranking: {
      first: has(rk.first) ? { committedAt: ostr(o(rk.first).committedAt), generatedAt: ostr(o(rk.first).generatedAt) } : null,
      firstOfGame: has(rk.firstOfGame) ? { committedAt: ostr(o(rk.firstOfGame).committedAt), generatedAt: ostr(o(rk.firstOfGame).generatedAt) } : null,
      error: ostr(rk.error),
      cutoff: { hour: num(cut.hour, 15), zone: str(cut.zone, 'Europe/Brussels'), weekGames: strs(cut.weekGames), text: str(cut.text) },
      versions: arr(rk.versions).map((x) => versionOf(x, metrics)).filter((x): x is RankVersion => x !== null),
      metrics,
    },
    liveness: has(r.liveness) ? { checked: ostr(o(r.liveness).checked), afterClose: ostr(o(r.liveness).afterClose) } : null,
  };
}

// --- GET /api/admin/draw/:game/:date ---------------------------------------------------------------------------------
export interface Ticket {
  mains: number[];
  specials: number[] | null; // the special-column games only; [] = a mains-only row
  signName: string | null;
  kind: 'ticket' | 'ranking' | null; // keno: a 5-10 ticket, or the row's 20-number ranking (not played)
  mark: string; // one letter per main cell ('' on the coming draw): m hit, b lotto bonus, l / r Joker+ runs, - none
  markSpecials: string; // s a special hit, z Joker+'s sign
  markMember: string; // pick3: the old page's membership marks
  hits: { mains: number | null; specials: number | null; left: number | null; right: number | null; sign: number | null; positional: number | null; membership: number | null } | null;
  stake: number | null;
  profit: number | null;
  bets: { straight: number; consolation: number; box: number; frontPair: number; backPair: number } | null;
}
// What the live record makes of a stored row of a draw (src/Liveness.py, lotteryLiveness.json, 27 Oct 2026; the admin
// only): late - back-built, or the row added after the close, with when it was first saved; recovered - rewritten after
// the draw, the live record scoring the ticket that stood at the close (atClose, scored against this draw); duplicate -
// a second row of one name on the draw; unchecked - git could not be read and no earlier check covers it.
export interface LiveMark {
  status: 'late' | 'recovered' | 'duplicate' | 'unchecked';
  reason: string | null;
  close: string | null; // the draw's sales close
  firstSaved: string | null; // late: the draw's earliest late row's first save (one per draw in the file)
  delayHours: number | null;
  lateRows: number | null; // late: the late rows the file names on the draw (null: every row) - over 1, firstSaved is the earliest's
  savedAt: string | null; // recovered: when the ticket that stood at the close was committed
  commit: string | null;
  atClose: Row | null;
}
// A row's or a combination's backtest record (roadmap item 13): in how many past calendar months its ticket ended in
// profit, with the count for random tickets - or "not tested yet". The words are the server's (backtestRecord.js).
// Only months whose draws the settings were not chosen on count (23 Dec 2026); the others are in `strip`, greyed.
export interface BacktestMonth {
  month: string; // "2026-03"
  profit: boolean;
  counts: boolean; // false: left out, the settings were chosen on its draws or that is not known
  tuned: boolean; // left out for sure (true) or because it is not known (false)
}
export interface Backtest {
  tested: boolean;
  brief: string; // "backtest 3 of 10"
  text: string; // "profit in 3 of 10 backtested months; random tickets: 2.1 on average"
  detail: string; // what it is and its limit, for the tooltip
  inProfit: number | null; // its backtested calendar months that ended in profit; null: not tested
  months: number | null; // the backtested months that count; null: not tested, or none counts yet
  leftOut: number; // the backtested months that do not count
  firstClean: string | null; // "2027-01": the first month after the settings were chosen; null: not known, or nothing to wait for
  strip: BacktestMonth[]; // every backtested month
  ahead: boolean; // more months in profit than random tickets played the same way
  changed: boolean; // its settings have changed since the backtest
  slow: boolean; // not tested: replaying it takes longer than the daily job has
  uncovered: boolean; // not tested and never will be: the record does not cover this type of row (or a member of the combination)
}
export function backtestOf(v: unknown): Backtest | null {
  if (!has(v)) return null;
  const b = o(v);
  const text = str(b.text);
  if (!text) return null;
  const tested = b.state === 'tested';
  const inProfit = opt(b.inProfit);
  const months = opt(b.months);
  const random = opt(b.random);
  const known = tested && inProfit !== null && months !== null && months > 0;
  const strip = str(b.strip).split(',').map((x) => /^(\d\d)(\d\d)([+-])([tu]?)$/.exec(x)).filter((m): m is RegExpExecArray => m !== null)
    .map((m) => ({ month: `20${m[1]}-${m[2]}`, profit: m[3] === '+', counts: m[4] === '', tuned: m[4] === 't' }));
  return {
    tested, brief: str(b.brief, text), text, detail: str(b.detail),
    inProfit: known ? inProfit : null, months: known ? months : null,
    leftOut: opt(b.leftOut) ?? 0, firstClean: /^\d{4}-\d\d$/.test(str(b.firstClean)) ? str(b.firstClean) : null, strip,
    ahead: known && random !== null && inProfit > random, changed: b.changed === true, slow: b.slow === true, uncovered: b.uncovered === true,
  };
}
// How long a row, the best model or the best combination has held its place (roadmap item 16): the draws in a row up
// to the coming one and the share of the checked draws in that place. The words are the server's (standing.js).
export interface Standing {
  tracked: boolean;
  brief: string; // "66% of 61 draws, 12 in a row"
  text: string; // "best model for 12 draws in a row (since the draw of 2026-11-01); in that place on 40 of the 61 draws checked (66%)"
  detail: string;
  streak: number | null; // the draws in a row up to the coming one
}
export function standingOf(v: unknown): Standing | null {
  if (!has(v)) return null;
  const b = o(v);
  const text = str(b.text);
  return text ? { tracked: b.state === 'tracked', brief: str(b.brief, text), text, detail: str(b.detail, text), streak: opt(b.streak) } : null;
}
export interface Row {
  name: string;
  rank: number | null; // place in the ranking the draw is read against
  top: boolean; // in that draw's point-in-time five (the coming draw: today's)
  tickets: Ticket[];
  multiPick: { numbers: number[]; mark: string; nine: number | null } | null; // lotto: the 7th-9th numbers
  liveMark: LiveMark | null; // null: live as stored (or not judged)
  manual: string[] | null; // the admin: the settings this row ran on by hand (Admin > Parameters), null when none
  backtest: Backtest | null; // today's five only (the coming draw); null elsewhere
  standing: Standing | null; // today's five only: how long the row has been in the top 5
}
const LIVE_MARKS: LiveMark['status'][] = ['late', 'recovered', 'duplicate', 'unchecked'];
function liveMarkOf(v: unknown): LiveMark | null {
  if (!has(v)) return null;
  const m = o(v);
  if (!LIVE_MARKS.includes(m.status as LiveMark['status'])) return null;
  return { status: m.status as LiveMark['status'], reason: ostr(m.reason), close: ostr(m.close), firstSaved: ostr(m.firstSaved), delayHours: opt(m.delayHours),
    lateRows: opt(m.lateRows), savedAt: ostr(m.savedAt), commit: ostr(m.commit), atClose: has(m.atClose) ? rowOf(m.atClose) : null };
}
function ticketOf(v: unknown): Ticket {
  const t = o(v);
  const h = o(t.hits);
  const b = o(t.bets);
  return {
    mains: nums(t.mains), specials: Array.isArray(t.specials) ? nums(t.specials) : null, signName: ostr(t.signName),
    kind: t.kind === 'ticket' || t.kind === 'ranking' ? t.kind : null,
    mark: str(t.mark), markSpecials: str(t.markSpecials), markMember: str(t.markMember),
    hits: has(t.hits)
      ? { mains: opt(h.mains), specials: opt(h.specials), left: opt(h.left), right: opt(h.right), sign: opt(h.sign), positional: opt(h.positional), membership: opt(h.membership) }
      : null,
    stake: opt(t.stake), profit: opt(t.profit),
    bets: has(t.bets) ? { straight: num(b.straight, 0), consolation: num(b.consolation, 0), box: num(b.box, 0), frontPair: num(b.frontPair, 0), backPair: num(b.backPair, 0) } : null,
  };
}
export function rowOf(v: unknown): Row {
  const r = o(v);
  const mp = o(r.multiPick);
  return {
    name: str(r.name), rank: opt(r.rank), top: bool(r.top), tickets: arr(r.tickets).filter(has).map(ticketOf),
    multiPick: has(r.multiPick) && nums(mp.numbers).length ? { numbers: nums(mp.numbers), mark: str(mp.mark), nine: opt(mp.nine) } : null,
    liveMark: liveMarkOf(r.liveMark),
    manual: Array.isArray(r.manual) && r.manual.length ? r.manual.filter((x): x is string => typeof x === 'string') : null,
    backtest: backtestOf(r.backtest),
    standing: standingOf(r.standing),
  };
}

export interface Votes {
  rows: number; // the shown rows the counts are over
  kind: 'numbers' | 'slots';
  counts: [number, number][]; // numbers: value -> how many shown rows' first ticket carry it
  drawn: number[];
  slots: { drawn: number | null; counts: [number, number][] }[];
  stored: { from: 'file' | 'previous file'; values: [number, number][] } | null; // the file's weighted vote of every row (All only)
}
function votesOf(v: unknown): Votes {
  const r = o(v);
  const s = o(r.stored);
  return {
    rows: num(r.rows, 0), kind: r.kind === 'slots' ? 'slots' : 'numbers', counts: pairs(r.counts), drawn: nums(r.drawn),
    slots: arr(r.slots).filter(has).map((x) => ({ drawn: opt(o(x).drawn), counts: pairs(o(x).counts) })),
    stored: has(r.stored) ? { from: s.from === 'previous file' ? 'previous file' : 'file', values: pairs(s.values) } : null,
  };
}

export interface MarketDayModel {
  exact: number | null;
  adjacent: number | null;
  direction: number | null;
  positions: number | null;
  trades: number | null;
  pnl: number | null; // price units
  pnlCash: number | null; // money
  sizes: (number | null)[] | null; // the RL Position Model's size per slot
}
export interface MarketDay {
  k: number;
  chance: { exact: number | null; adjacent: number | null; direction: number | null };
  best: string | null;
  exactMean: number | null; // over every row of the day: All only
  instruments: { symbol: string; ret: number | null; bin: number | null; edges: number[]; before: number | null }[]; // before: the previous close, a bin's prices
  models: Record<string, MarketDayModel>;
}
// A bin's move interval under a day's edges: [low, high], null at an open end (markets.js binInterval); a bin is that
// interval of prices from the close before, close x e^edge (the moves are log returns)
export function binInterval(bin: number, edges: number[]): [number | null, number | null] {
  return [bin > 0 ? (edges[bin - 1] ?? null) : null, bin < edges.length ? (edges[bin] ?? null) : null];
}
function chanceOf(v: unknown) {
  const c = o(v);
  return { exact: opt(c.exact), adjacent: opt(c.adjacent), direction: opt(c.direction) };
}
function marketDayOf(v: unknown): MarketDay | null {
  if (!has(v)) return null;
  const m = o(v);
  return {
    k: num(m.k, 10), chance: chanceOf(m.chance), best: ostr(m.best), exactMean: opt(m.exactMean),
    instruments: arr(m.instruments).filter(has).map((x) => ({ symbol: str(o(x).symbol), ret: opt(o(x).ret), bin: opt(o(x).bin), edges: nums(o(x).edges), before: opt(o(x).before) })),
    models: Object.fromEntries(
      Object.entries(o(m.models)).map(([name, x]) => {
        const w = o(x);
        return [name, { exact: opt(w.exact), adjacent: opt(w.adjacent), direction: opt(w.direction), positions: opt(w.positions), trades: opt(w.trades),
          pnl: opt(w.pnl), pnlCash: opt(w.pnlCash), sizes: Array.isArray(w.sizes) ? optNums(w.sizes) : null }];
      }),
    ),
  };
}

export interface DrawScope {
  scope: Scope;
  rows: number; // rows shown
  of: number; // of the table's rows
  tickets: number;
  top: string[]; // the point-in-time five ([] when none)
  cutoff: string | null; // the instant the ranking was read at
  ranking: RankVersion | null;
  none: { code: string; text: string } | null;
}
// A lottery draw's sales close (src/drawClose.json, 27 Oct 2026): Brussels time, the instant, whether its weekday is in
// the schedule (not: the game's earliest close stands in), and whether the coming tickets were made at or after it
export interface SalesClose {
  time: string;
  at: string | null;
  scheduled: boolean;
  afterClose: boolean;
}
export function salesCloseOf(v: unknown): SalesClose | null {
  if (!has(v)) return null;
  const c = o(v);
  return { time: str(c.time), at: ostr(c.at), scheduled: c.scheduled !== false, afterClose: bool(c.afterClose) };
}
export interface Coming {
  date: string | null; // the next draw on the game's own schedule
  madeAt: string | null;
  close: SalesClose | null; // a lottery draw's sales close; null for the markets
  scope: { scope: Scope; rows: number; of: number; top: string[]; ranking: (RankVersion & { today: true }) | null; none: { code: string; text: string } | null };
  rows: Row[];
  votes: Votes;
}
export interface MultiPickLegendData {
  extra: number;
  gridPrice: number | null;
  perExtra: number | null;
  minHits: number | null;
  sizes: { size: number; grids: number | null; price: number | null; chance: number | null }[];
}
export interface Draw {
  game: string;
  group: GroupName;
  unit: string;
  builtAt: string | null;
  date: string;
  weekday: string;
  file: string;
  prev: string | null;
  next: string | null;
  newest: boolean;
  shape: Shape;
  result: DrawResult | null;
  scope: DrawScope;
  rows: Row[];
  figures: DayFigures | null;
  multiPick: MultiPickLegendData | null;
  votes: Votes;
  market: MarketDay | null;
  coming: Coming | null;
  scoredIn: string | null;
  // the admin: the shown rows not live as stored, by status, and whether the users' rule greys the draw
  liveness: { checked: string | null; marks: Record<string, number> | null; afterClose: boolean; afterCloseText: string | null } | null;
  // the users: a ticket of the five was made after the draw's sales close - shown, out of the totals
  afterClose: boolean;
  afterCloseText: string | null;
}
export const noneOf = (v: unknown) => (has(v) ? { code: str(o(v).code), text: str(o(v).text) } : null);
// the pieces of a draw the users' Lottery (lottery.ts) also reads on its own: whose rows a past draw's table shows, whose
// the coming draw's, and lotto's multi-pick legend
export function drawScopeOf(v: unknown, scope: Scope): DrawScope {
  const s = o(v);
  return {
    scope: isScope(s.scope) ? s.scope : scope, rows: num(s.rows, 0), of: num(s.of, 0), tickets: num(s.tickets, 0), top: strs(s.top),
    cutoff: ostr(s.cutoff), ranking: versionOf(s.ranking), none: noneOf(s.none),
  };
}
export function comingScopeOf(v: unknown, scope: Scope): Coming['scope'] {
  const cs = o(v);
  const todayRanking = versionOf(cs.ranking);
  return { scope: isScope(cs.scope) ? cs.scope : scope, rows: num(cs.rows, 0), of: num(cs.of, 0), top: strs(cs.top),
    ranking: todayRanking ? { ...todayRanking, today: true } : null, none: noneOf(cs.none) };
}
export function multiPickLegendOf(v: unknown): MultiPickLegendData | null {
  if (!has(v)) return null;
  const mp = o(v);
  return { extra: num(mp.extra, 3), gridPrice: opt(mp.gridPrice), perExtra: opt(mp.perExtra), minHits: opt(mp.minHits),
    sizes: arr(mp.sizes).filter(has).map((x) => ({ size: num(o(x).size, 0), grids: opt(o(x).grids), price: opt(o(x).price), chance: opt(o(x).chance) })) };
}
export function normDraw(raw: unknown, game: string, date: string, scope: Scope): Draw {
  const r = o(raw);
  const g = str(r.game, game);
  const c = o(r.coming);
  return {
    game: g, group: r.group === 'Lottery' || r.group === 'Markets' ? r.group : groupOf(g), unit: str(r.unit, MARKET_GAMES.includes(g) ? 'days' : 'draws'),
    builtAt: ostr(r.builtAt), date: str(r.date, date), weekday: str(r.weekday), file: str(r.file),
    prev: ostr(r.prev), next: ostr(r.next), newest: bool(r.newest), shape: shapeOf(r.shape, g), result: resultOf(r.result),
    scope: drawScopeOf(r.scope, scope),
    rows: arr(r.rows).filter(has).map(rowOf),
    figures: figuresOf(r.figures),
    multiPick: multiPickLegendOf(r.multiPick),
    votes: votesOf(r.votes),
    market: marketDayOf(r.market),
    coming: has(r.coming)
      ? {
          date: ostr(c.date), madeAt: ostr(c.madeAt), close: salesCloseOf(c.close),
          scope: comingScopeOf(c.scope, scope),
          rows: arr(c.rows).filter(has).map(rowOf),
          votes: votesOf(c.votes),
        }
      : null,
    scoredIn: ostr(r.scoredIn),
    liveness: has(r.liveness)
      ? { checked: ostr(o(r.liveness).checked), marks: countsOf(o(r.liveness).marks), afterClose: bool(o(r.liveness).afterClose), afterCloseText: ostr(o(r.liveness).afterCloseText) }
      : null,
    afterClose: bool(r.afterClose) || (has(r.liveness) && bool(o(r.liveness).afterClose)),
    afterCloseText: ostr(r.afterCloseText) ?? (has(r.liveness) ? ostr(o(r.liveness).afterCloseText) : null),
  };
}

// --- GET /api/admin/market/:market/workbench ---------------------------------------------------------------------------
export interface Call {
  bin: number | null;
  size: number | null; // the RL Position Model's size
  up: boolean;
  word: 'up' | 'flat' | 'down';
  price: number | null;
  band: { low: number | null; high: number | null };
  move: { low: number | null; high: number | null };
}
function callOf(v: unknown): Call | null {
  if (!has(v)) return null;
  const c = o(v);
  const word = c.word === 'up' || c.word === 'down' ? c.word : 'flat';
  return { bin: opt(c.bin), size: opt(c.size), up: bool(c.up), word, price: opt(c.price),
    band: { low: opt(o(c.band).low), high: opt(o(c.band).high) }, move: { low: opt(o(c.move).low), high: opt(o(c.move).high) } };
}
// A plan against the SAME exposure (markets.js matchedExposure, 22 Dec 2026): as many positions as the plan took, at each
// day's mean market position. diff is the plan minus that, se its standard error over the days; the verdict is 'ahead'
// or 'behind' only outside one standard error, null with fewer than two days. approximate: a record from before the
// change, matched on its position count.
export interface Matched {
  days: number;
  matched: number | null;
  diff: number | null;
  se: number | null;
  verdict: 'ahead' | 'behind' | 'no difference' | null;
  exposure: number | null;
  marketPositions: number | null;
  unmatched: number;
  approximate: boolean;
}
// A row's edge as the plan ranks it (MarketSettle.book_edge): per position, its money minus the market's on the same
// instruments and days, over its scored days in the window; bound = mean minus three standard errors (MarketSettle.PLAN_MARGIN_SE)
export interface Edge {
  mean: number | null;
  se: number | null;
  bound: number | null;
  positions: number | null;
  days: number | null;
}
// The pick behind a card (markets.js pickPlan / pickWeek): 'book', 'exact' (the rule before ruleFrom: the best exact
// rate while no book was long enough), 'wait' (the edge rule: no book ahead of the market, no row followed) or 'none'
export interface Pick {
  state: 'book' | 'exact' | 'wait' | 'none';
  edgeRule: boolean; // the card's day is on or after ruleFrom
  ruleFrom: string | null;
  minDays: number;
  window: number | null; // the settled days (weeks) the edge is read over
  ranked: number; // rows with the minimum days and positions
  aboveZero: number; // of them, with a bound above zero
  nearest: (Edge & { model: string }) | null; // under the edge rule: the row with the highest bound (the followed one when there is one)
}
export interface BookLine {
  total: number | null;
  positions: number | null;
  stake: number | null;
  settled: number | null; // the picked model's own settled days (plan) or weeks (week card)
  firstDay: string | null; // its first and last (a week by its end)
  lastDay: string | null;
  market: number | null; // buying everything over the same days
  marketPositions: number | null; // the positions that market total is made of (null on a record from before 22 Dec 2026)
  edge: Edge | null;
  exact: number | null; // picked by exact rate instead of a book
}
export interface RecordMix {
  firstLive: string | null;
  backBuilt: number;
  live: number;
  late: number;
  lastLive: string | null;
}
export interface SoFar {
  liveDays: number;
  positions: number | null;
  firstLive: string | null;
  lastLive: string | null;
  total: number | null;
  market: number | null; // buying everything, a fact beside the total: marketPositions says how many positions it is
  marketPositions: number | null;
  matched: Matched | null; // the comparison
}
export interface Plan {
  day: string;
  calendarKnown: boolean;
  madeOn: string | null;
  madeAt: string | null;
  openAt: string | null;
  closeAt: string | null;
  closed: boolean;
  opened: boolean;
  status: string;
  model: string | null; // null: the plan waits (no book ahead of the market)
  byBook: boolean;
  rule: string;
  minTrades: number;
  models: number;
  pick: Pick;
  book: BookLine | null; // null when the plan waits
  record: RecordMix | null;
  soFar: SoFar | null;
  rows: { symbol: string; base: number | null; call: Call | null; order: string; up: number; of: number }[];
  orders: OrderShadow | null; // what the user's order card would say now (a shadow while ORDERS_SHOWN_FROM is null)
}
// --- the crypto order book (workbench.js ordersOf; src/MarketOrders.py) ---
export interface ShadowBranch {
  who: string;
  text: string;
  belowEntry?: boolean;
  late?: { limit: number; minGapPct: number };
}
export interface OrderShadow {
  soFar: { orders: number; days: number; filled: number; nextCard: number; fallback: number; early: number; total: number | null; market: number | null; estimated: number; text: string };
  variant: string;
  interval: string | null;
  rows: { symbol: string; status: string; chip: string; branches: ShadowBranch[]; limit: number | null; limitPct: number | null; entryPrice: number | null; belowEntry: boolean; skipReason: string | null }[];
  none: { symbol: string; call: string }[];
  late: { symbol: string; price: number | null; limit: number | null; gapPct: number | null; text: string }[];
  // the day's newcomer ledger as the user line would count it (31 Oct 2026); null on the week
  newcomer: { shown: number; closed: number; open: number; total: number | null; notPlaced: number; text: string } | null;
}
export interface OrderStats {
  orders: number;
  closed: number;
  open: number;
  pending: number;
  filled: number;
  early: number;
  timeStop: number;
  skips: Record<string, number>;
  notFollowable: number;
  total: number | null;
  wins: number;
  estimated: number;
  rolls: number;
}
export interface OrderVariant {
  variant: string;
  primary: boolean;
  text: string;
  main: OrderStats | null;
  reference: OrderStats | null;
  late: (OrderStats & { refused: Record<string, number> }) | null;
  newcomer: OrderStats | null; // the day's newcomer ledger (31 Oct 2026)
}
export interface OrdersGame {
  game: 'day' | 'week';
  since: string | null;
  generatedAt: string | null;
  rule: string;
  lateRule: string | null;
  newcomerRule: string | null;
  constants: Record<string, number | null>;
  primary: string;
  shownFrom: string | null;
  review: string;
  variantLog: { date: string; variant: string; reason: string }[];
  variants: OrderVariant[];
  benchmark: { stats: OrderStats | null };
  record: OrderStats | null;
  coverage: { symbol: string; first1h: string | null; last1h: string | null; bars1h: number | null; bars1m: number | null }[];
  missing: string[]; // cards published outside the stored hours: their orders cannot be judged yet
  shown: { from: string; to: string; variant: string; cards: number }[];
  now: { interval: string; firstDay: string | null; runningDay: string | null; publishedAt: string | null; estimated: boolean; model: string | null; dayModel: string | null; variant: string | null; deadlineFallback: string | null } | null;
}
export interface Orders {
  shownFrom: string | null;
  primary: string;
  day: OrdersGame | null;
  week: OrdersGame | null;
}
// GET .../workbench/orders/:game: per-order rows of ORDER_COLUMNS, per variant, for the newest intervals
export type OrderRow = Record<string, unknown>;
export interface OrderDetail {
  game: 'day' | 'week';
  primary: string;
  detailFrom: string | null;
  orders: Record<string, OrderRow[]>;
  reference: Record<string, OrderRow[]>;
  late: Record<string, OrderRow[]> | null;
  newcomer: Record<string, OrderRow[]> | null;
  benchmark: { interval: string; coins: number; money: number | null; closed: boolean }[];
  publications: { madeOn: string; interval: string; publishedAt: string | null; estimated: boolean }[];
}
export interface WeekCard {
  weekEnd: string;
  firstDay: string | null;
  madeOn: string | null;
  madeAt: string | null;
  openAt: string | null;
  closeAt: string | null;
  started: boolean;
  closed: boolean;
  hoursLeft: number | null;
  status: string;
  settledWeeks: number | null;
  model: string | null; // null: no weekly book ahead of the market, no row followed this week
  byBook: boolean;
  rule: string;
  minTrades: number;
  models: number;
  pick: Pick;
  book: BookLine | null;
  guard: { from: string | null; applies: boolean };
  record: RecordMix | null;
  soFar: SoFar | null;
  rows: {
    symbol: string;
    base: number | null;
    call: Call | null;
    soFar: { closes: number; last: number | null; lastDate: string | null; move: number | null; where: string } | null;
    order: string;
    up: number;
    of: number;
  }[];
  orders: OrderShadow | null; // the user's week order card as it would read now (shadow)
}
// date, model, pickedBy, positions, pnl, market; pickedBy 'wait': the plan followed no row that day (no book ahead)
export type FollowedPoint = [string, string | null, 'book' | 'exact' | 'wait' | null, number, number | null, number | null];
export interface Followed {
  rule: string;
  week: boolean;
  minTrades: number;
  firstLive: string | null;
  liveDays: number;
  positions: number | null;
  total: number | null;
  market: number | null;
  marketPositions: number | null;
  matched: Matched | null;
  ruleFrom: string | null; // the first day (a week by its first day) picked by the edge rule: the record's series break
  minDays: number | null;
  window: number | null;
  waited: number; // live days the plan followed no row
  live: FollowedPoint[]; // oldest first
  late: { n: number; total: number | null; market: number | null; points: FollowedPoint[] };
  backBuilt: { n: number; total: number | null; market: number | null; points: FollowedPoint[] };
}
export type BookRule = 'daily' | 'hold' | 'open' | 'daily_ls' | 'hold_ls' | 'open_ls';
export interface BookBest {
  model: string;
  total: number | null;
  positions: number | null;
}
export interface BookHead {
  best: BookBest | null;
  market: number | null;
  marketPositions: number | null;
}
const BOOK_RULES: BookRule[] = ['daily', 'hold', 'open', 'daily_ls', 'hold_ls', 'open_ls'];
export interface Books {
  days: number;
  first: string | null;
  last: string | null;
  stake: number | null;
  feePerLeg: number | null;
  currency: string;
  minDays: number;
  seasonedRows: number | null;
  rules: BookRule[];
  ruleText: { daily: string; hold: string; open: string | null; short: string };
  // positions / marketPositions (22 Dec 2026): a best total reads beside the market's only with both counts
  headline: {
    daily: BookHead | null;
    hold: BookHead | null;
    open: BookHead | null;
    longShort: { best: BookBest | null; bought: number | null; sold: number | null } | null;
  };
  best: string | null;
}
export interface BookFigures {
  trades: number | null;
  winRate: number | null;
  total: number | null;
  perTrade: number | null;
}
export interface ModelRow {
  name: string;
  days: number | null;
  firstDay: string | null;
  lastDay: string | null;
  sized: boolean;
  exact: number | null;
  adjacent: number | null;
  direction: number | null;
  // above (22 Dec 2026): beyond a one-sided binomial margin over the row's OWN line, with the minimum days - never a
  // bare rate > 10%. line: the frequency baseline's rates on the row's scored slots (null on an older record)
  aboveExact: boolean;
  aboveAdjacent: boolean;
  aboveDirection: boolean;
  line: { exact: number | null; adjacent: number | null; direction: number | null };
  edge: Edge | null;
  daily: BookFigures | null;
  hold: BookFigures | null;
  open: BookFigures | null;
  longShort: (BookFigures & { hold: number | null; open: number | null }) | null;
}
export interface GuardWeek {
  date: string;
  model: string | null;
  positions: number | null;
  guard: number | null;
  plain: number | null;
  market: number | null;
  // sell (22 Dec 2026): 'close' - a guard sale at the close of the day called flat or down - or 'entry' - at that
  // day's start; closeRule: the week's money under the close rule (the week's own money before the break)
  sell: 'close' | 'entry';
  closeRule: number | null;
  userPages: string;
  afterTheFact: boolean;
  live: boolean;
}
export interface GuardCard {
  rule: string;
  forwardFrom: string | null;
  shownFrom: string | null;
  sellFrom: string | null; // the first week (by its first day) sold at the entry; null on an older record
  ruleEntry: string | null;
  entryWeeks: number;
  live: { weeks: number; guard: number | null; plain: number | null; market: number | null; closeRule: number | null; afterTheFact: number };
  weeks: GuardWeek[]; // newest first
}
export interface RegimeLine {
  row: string;
  date: string | null;
  regimes: number | null;
  label: string;
  template: number | null;
  probability: number | null;
  volatilityRank: number | null;
  features: string[];
  expected: { symbol: string; value: number | null }[];
  readings: number | null;
}
export interface Workbench {
  market: string;
  builtAt: string | null;
  title: string;
  noun: string;
  unit: string;
  calendar: string;
  weekGame: string | null;
  k: number;
  chance: { exact: number | null; adjacent: number | null; direction: number | null }; // the design's levels (1 in K ...)
  // what the rows' own lines are (22 Dec 2026): null on a record from before, where no rate is marked
  chanceLine: { kind: string; text: string; z: number; minDays: number } | null;
  fee: number | null;
  generatedAt: string | null;
  newestGameDay: string | null;
  madeOn: string | null;
  madeAt: string | null;
  scoredDays: number | null;
  stake: number | null;
  feePerLeg: number | null;
  costsText: string | null; // how a position is sized and charged (the shares: whole shares at Bolero's costs); null on older records
  currency: string;
  best: string | null;
  instruments: { symbol: string; name: string; position: number; quote: string; active: boolean; lastClose: number | null; lastDate: string | null; calls: number }[];
  judged: { day: string | null; at: string | null; status: string; madeOn: string | null } | null;
  plan: Plan | null;
  week: WeekCard | null;
  followed: { day: Followed | null; week: Followed | null };
  books: Books | null;
  models: ModelRow[];
  accuracy: {
    chance: number | null;
    days: { date: string; mean: number | null; best: number | null; bestModel: string | null; line: number | null }[];
    // the days' mean against the frequency baseline's exact rate on the same days: the mean difference and its standard
    // error over the days; above only beyond the one-sided margin with minDays days. null on an older record
    against: { days: number; mean: number | null; baseline: number | null; diff: number | null; se: number | null; minDays: number; above: boolean } | null;
  };
  days: { date: string; best: string | null; exactMean: number | null; instruments: { symbol: string; ret: number | null; bin: number | null }[] }[];
  guard: GuardCard | null;
  orders: Orders | null; // the crypto order book (Admin; the user pages from shownFrom on)
  regimes: RegimeLine[];
  example: {
    date: string;
    instruments: { symbol: string; ret: number | null; bin: number | null; edges: number[]; close: { before: number | null; on: number | null } }[];
    best: { name: string; bins: (number | null)[]; exact: number | null; adjacent: number | null; direction: number | null; positions: number | null } | null;
  } | null;
}
const VERDICTS = ['ahead', 'behind', 'no difference'];
function matchedOf(v: unknown): Matched | null {
  if (!has(v)) return null;
  const m = o(v);
  return { days: num(m.days, 0), matched: opt(m.matched), diff: opt(m.diff), se: opt(m.se), verdict: VERDICTS.includes(m.verdict as string) ? (m.verdict as Matched['verdict']) : null,
    exposure: opt(m.exposure), marketPositions: opt(m.marketPositions), unmatched: num(m.unmatched, 0), approximate: bool(m.approximate) };
}
function edgeOf(v: unknown): Edge | null {
  if (!has(v)) return null;
  const e = o(v);
  return { mean: opt(e.mean), se: opt(e.se), bound: opt(e.bound), positions: opt(e.positions), days: opt(e.days) };
}
// a payload without the pick (an older server): the state follows byBook, as the card read it then
function pickOf(v: unknown, byBook: boolean): Pick {
  const p = o(v);
  const state = p.state === 'book' || p.state === 'exact' || p.state === 'wait' || p.state === 'none' ? p.state : byBook ? 'book' : 'exact';
  const near = edgeOf(p.nearest);
  return { state, edgeRule: bool(p.edgeRule), ruleFrom: ostr(p.ruleFrom), minDays: num(p.minDays, 10), window: opt(p.window), ranked: num(p.ranked, 0), aboveZero: num(p.aboveZero, 0),
    nearest: near && ostr(o(p.nearest).model) ? { ...near, model: str(o(p.nearest).model) } : null };
}
function bookLineOf(v: unknown): BookLine | null {
  if (!has(v)) return null;
  const b = o(v);
  return { total: opt(b.total), positions: opt(b.positions), stake: opt(b.stake), settled: opt(b.settledDays) ?? opt(b.settledWeeks) ?? opt(b.scoredDays),
    firstDay: ostr(b.firstDay), lastDay: ostr(b.lastDay), market: opt(b.market), marketPositions: opt(b.marketPositions), edge: edgeOf(b.edge), exact: opt(b.exact) };
}
function recordMixOf(v: unknown): RecordMix | null {
  if (!has(v)) return null;
  const r = o(v);
  return { firstLive: ostr(r.firstLive), backBuilt: num(r.backBuilt, 0), live: num(r.live, 0), late: num(r.late, 0), lastLive: ostr(r.lastLive) };
}
function soFarOf(v: unknown): SoFar | null {
  if (!has(v)) return null;
  const s = o(v);
  return { liveDays: num(s.liveDays, 0), positions: opt(s.positions), firstLive: ostr(s.firstLive), lastLive: ostr(s.lastLive), total: opt(s.total), market: opt(s.market),
    marketPositions: opt(s.marketPositions), matched: matchedOf(s.matched) };
}
function pointOf(v: unknown): FollowedPoint | null {
  if (!Array.isArray(v)) return null;
  const by = v[2] === 'book' || v[2] === 'exact' || v[2] === 'wait' ? v[2] : null;
  return [str(v[0]), ostr(v[1]), by, num(v[3], 0), opt(v[4]), opt(v[5])];
}
const pointsOf = (v: unknown): FollowedPoint[] => arr(v).map(pointOf).filter((x): x is FollowedPoint => x !== null && x[0] !== '');
function followedOf(v: unknown): Followed | null {
  if (!has(v)) return null;
  const f = o(v);
  const part = (x: unknown) => ({ n: num(o(x).n, 0), total: opt(o(x).total), market: opt(o(x).market), points: pointsOf(o(x).points) });
  return {
    rule: str(f.rule), week: bool(f.week), minTrades: num(f.minTrades, 0), firstLive: ostr(f.firstLive), liveDays: num(f.liveDays, 0), positions: opt(f.positions),
    total: opt(f.total), market: opt(f.market), marketPositions: opt(f.marketPositions), matched: matchedOf(f.matched),
    ruleFrom: ostr(f.ruleFrom), minDays: opt(f.minDays), window: opt(f.window), waited: num(f.waited, 0),
    live: pointsOf(f.live), late: part(f.late), backBuilt: part(f.backBuilt),
  };
}
function bookFiguresOf(v: unknown): BookFigures | null {
  if (!has(v)) return null;
  const b = o(v);
  return { trades: opt(b.trades), winRate: opt(b.winRate), total: opt(b.total), perTrade: opt(b.perTrade) };
}
const statsMap = (v: unknown): Record<string, number> => Object.fromEntries(Object.entries(o(v)).filter(([, n]) => opt(n) !== null).map(([k, n]) => [k, n as number]));
function orderStatsOf(v: unknown): OrderStats | null {
  if (!has(v)) return null;
  const x = o(v);
  return { orders: num(x.orders, 0), closed: num(x.closed, 0), open: num(x.open, 0), pending: num(x.pending, 0), filled: num(x.filled, 0), early: num(x.early, 0),
    timeStop: num(x.timeStop, 0), skips: statsMap(x.skips), notFollowable: num(x.notFollowable, 0), total: opt(x.total), wins: num(x.wins, 0), estimated: num(x.estimated, 0), rolls: num(x.rolls, 0) };
}
const branchesOf = (v: unknown): ShadowBranch[] =>
  arr(v).filter(has).map((b) => {
    const x = o(b);
    return { who: str(x.who), text: str(x.text), belowEntry: bool(x.belowEntry), late: has(x.late) ? { limit: num(o(x.late).limit, 0), minGapPct: num(o(x.late).minGapPct, 1) } : undefined };
  });
function shadowOf(v: unknown): OrderShadow | null {
  if (!has(v)) return null;
  const x = o(v);
  const f = o(x.soFar);
  return {
    soFar: { orders: num(f.orders, 0), days: num(f.days, 0), filled: num(f.filled, 0), nextCard: num(f.nextCard, 0), fallback: num(f.fallback, 0), early: num(f.early, 0),
      total: opt(f.total), market: opt(f.market), estimated: num(f.estimated, 0), text: str(f.text) },
    variant: str(x.variant), interval: ostr(x.interval),
    rows: arr(x.rows).filter(has).map((r) => {
      const q = o(r);
      return { symbol: str(q.symbol), status: str(q.status), chip: str(q.chip), branches: branchesOf(q.branches), limit: opt(q.limit), limitPct: opt(q.limitPct),
        entryPrice: opt(q.entryPrice), belowEntry: bool(q.belowEntry), skipReason: ostr(q.skipReason) };
    }),
    none: arr(x.none).filter(has).map((n) => ({ symbol: str(o(n).symbol), call: str(o(n).call) })),
    late: arr(x.late).filter(has).map((n) => ({ symbol: str(o(n).symbol), price: opt(o(n).price), limit: opt(o(n).limit), gapPct: opt(o(n).gapPct), text: str(o(n).text) })),
    newcomer: has(x.newcomer)
      ? { shown: num(o(x.newcomer).shown, 0), closed: num(o(x.newcomer).closed, 0), open: num(o(x.newcomer).open, 0), total: opt(o(x.newcomer).total),
          notPlaced: num(o(x.newcomer).notPlaced, 0), text: str(o(x.newcomer).text) }
      : null,
  };
}
function ordersGameOf(v: unknown): OrdersGame | null {
  if (!has(v)) return null;
  const x = o(v);
  const n = o(x.now);
  return {
    game: x.game === 'week' ? 'week' : 'day', since: ostr(x.since), generatedAt: ostr(x.generatedAt), rule: str(x.rule), lateRule: ostr(x.lateRule), newcomerRule: ostr(x.newcomerRule),
    constants: Object.fromEntries(Object.entries(o(x.constants)).map(([k, c]) => [k, opt(c)])), primary: str(x.primary, 'edge'), shownFrom: ostr(x.shownFrom), review: str(x.review),
    variantLog: arr(x.variantLog).filter(has).map((l) => ({ date: str(o(l).date), variant: str(o(l).variant), reason: str(o(l).reason) })),
    variants: arr(x.variants).filter(has).map((q) => {
      const y = o(q);
      const late = orderStatsOf(y.late);
      return { variant: str(y.variant), primary: bool(y.primary), text: str(y.text), main: orderStatsOf(y.main), reference: orderStatsOf(y.reference),
        late: late ? { ...late, refused: statsMap(o(y.late).refused) } : null, newcomer: orderStatsOf(y.newcomer) };
    }),
    benchmark: { stats: orderStatsOf(o(x.benchmark).stats) }, record: orderStatsOf(x.record),
    coverage: arr(x.coverage).filter(has).map((c) => ({ symbol: str(o(c).symbol), first1h: ostr(o(c).first1h), last1h: ostr(o(c).last1h), bars1h: opt(o(c).bars1h), bars1m: opt(o(c).bars1m) })),
    missing: strs(x.missing),
    shown: arr(x.shown).filter(has).map((r) => ({ from: str(o(r).from), to: str(o(r).to), variant: str(o(r).variant), cards: num(o(r).cards, 0) })),
    now: has(x.now)
      ? { interval: str(n.interval), firstDay: ostr(n.firstDay), runningDay: ostr(n.runningDay), publishedAt: ostr(n.publishedAt), estimated: bool(n.estimated), model: ostr(n.model),
          dayModel: ostr(n.dayModel), variant: ostr(n.variant), deadlineFallback: ostr(n.deadlineFallback) }
      : null,
  };
}
export function normOrderDetail(raw: unknown, game: 'day' | 'week'): OrderDetail {
  const r = o(raw);
  const cols = strs(r.columns);
  // rows of ORDER_COLUMNS into objects, so the card reads them by name
  const rows = (v: unknown): Record<string, OrderRow[]> =>
    Object.fromEntries(Object.entries(o(v)).map(([k, xs]) => [k, arr(xs).filter(Array.isArray).map((row) => Object.fromEntries(cols.map((c, i) => [c, (row as unknown[])[i] ?? null])))]));
  return {
    game: r.game === 'week' ? 'week' : game, primary: str(r.primary, 'edge'), detailFrom: ostr(r.detailFrom), orders: rows(r.orders), reference: rows(r.reference),
    late: has(r.late) ? rows(r.late) : null,
    newcomer: has(r.newcomer) ? rows(r.newcomer) : null,
    benchmark: arr(r.benchmark).filter(has).map((p) => ({ interval: str(o(p).interval), coins: num(o(p).coins, 0), money: opt(o(p).money), closed: bool(o(p).closed) })),
    publications: arr(r.publications).filter(has).map((p) => ({ madeOn: str(o(p).madeOn), interval: str(o(p).interval), publishedAt: ostr(o(p).publishedAt), estimated: bool(o(p).estimated) })),
  };
}
const bookBestOf = (v: unknown): BookBest | null => (has(v) ? { model: str(o(v).model), total: opt(o(v).total), positions: opt(o(v).positions) } : null);
function headOf(v: unknown): BookHead | null {
  if (!has(v)) return null;
  const h = o(v);
  return { best: bookBestOf(h.best), market: opt(h.market), marketPositions: opt(h.marketPositions) };
}
export function normWorkbench(raw: unknown, market: string): Workbench {
  const r = o(raw);
  const b = o(r.books);
  const hl = o(b.headline);
  const ls = o(hl.longShort);
  const p = o(r.plan);
  const w = o(r.week);
  const g = o(r.guard);
  const acc = o(r.accuracy);
  const ex = o(r.example);
  const exBest = o(ex.best);
  return {
    market: str(r.market, market), builtAt: ostr(r.builtAt), title: str(r.title), noun: str(r.noun, 'instrument'), unit: str(r.unit), calendar: str(r.calendar),
    weekGame: ostr(r.weekGame), k: num(r.k, 10), chance: chanceOf(r.chance),
    chanceLine: has(r.chanceLine) ? { kind: str(o(r.chanceLine).kind), text: str(o(r.chanceLine).text), z: num(o(r.chanceLine).z, 1.6449), minDays: num(o(r.chanceLine).minDays, 10) } : null,
    fee: opt(r.fee), generatedAt: ostr(r.generatedAt), newestGameDay: ostr(r.newestGameDay),
    madeOn: ostr(r.madeOn), madeAt: ostr(r.madeAt), scoredDays: opt(r.scoredDays), stake: opt(r.stake), feePerLeg: opt(r.feePerLeg), costsText: ostr(r.costsText), currency: str(r.currency, str(r.unit)),
    best: ostr(r.best),
    instruments: arr(r.instruments).filter(has).map((x, i) => {
      const n = o(x);
      return { symbol: str(n.symbol), name: str(n.name), position: num(n.position, i), quote: str(n.quote), active: n.active !== false, lastClose: opt(n.lastClose), lastDate: ostr(n.lastDate), calls: num(n.calls, 0) };
    }),
    judged: has(r.judged) ? { day: ostr(o(r.judged).day), at: ostr(o(r.judged).at), status: str(o(r.judged).status), madeOn: ostr(o(r.judged).madeOn) } : null,
    plan: has(r.plan)
      ? {
          day: str(p.day), calendarKnown: p.calendarKnown !== false, madeOn: ostr(p.madeOn), madeAt: ostr(p.madeAt), openAt: ostr(p.openAt), closeAt: ostr(p.closeAt),
          closed: bool(p.closed), opened: bool(p.opened), status: str(p.status), model: ostr(p.model), byBook: bool(p.byBook), rule: str(p.rule), minTrades: num(p.minTrades, 10),
          models: num(p.models, 0), pick: pickOf(p.pick, bool(p.byBook)), book: bookLineOf(p.book), record: recordMixOf(p.record), soFar: soFarOf(p.soFar), orders: shadowOf(p.orders),
          rows: arr(p.rows).filter(has).map((x) => {
            const q = o(x);
            return { symbol: str(q.symbol), base: opt(q.base), call: callOf(q.call), order: str(q.order), up: num(q.up, 0), of: num(q.of, 0) };
          }),
        }
      : null,
    week: has(r.week)
      ? {
          weekEnd: str(w.weekEnd), firstDay: ostr(w.firstDay), madeOn: ostr(w.madeOn), madeAt: ostr(w.madeAt), openAt: ostr(w.openAt), closeAt: ostr(w.closeAt),
          started: bool(w.started), closed: bool(w.closed), hoursLeft: opt(w.hoursLeft), status: str(w.status), settledWeeks: opt(w.settledWeeks),
          model: ostr(w.model), byBook: bool(w.byBook), rule: str(w.rule), minTrades: num(w.minTrades, 5), models: num(w.models, 0), pick: pickOf(w.pick, bool(w.byBook)), book: bookLineOf(w.book),
          guard: { from: ostr(o(w.guard).from), applies: bool(o(w.guard).applies) }, record: recordMixOf(w.record), soFar: soFarOf(w.soFar), orders: shadowOf(w.orders),
          rows: arr(w.rows).filter(has).map((x) => {
            const q = o(x);
            const sf = o(q.soFar);
            return {
              symbol: str(q.symbol), base: opt(q.base), call: callOf(q.call),
              soFar: has(q.soFar) ? { closes: num(sf.closes, 0), last: opt(sf.last), lastDate: ostr(sf.lastDate), move: opt(sf.move), where: str(sf.where) } : null,
              order: str(q.order), up: num(q.up, 0), of: num(q.of, 0),
            };
          }),
        }
      : null,
    followed: { day: followedOf(o(r.followed).day), week: followedOf(o(r.followed).week) },
    books: has(r.books)
      ? {
          days: num(b.days, 0), first: ostr(b.first), last: ostr(b.last), stake: opt(b.stake), feePerLeg: opt(b.feePerLeg), currency: str(b.currency), minDays: num(b.minDays, 10),
          seasonedRows: opt(b.seasonedRows), rules: strs(b.rules).filter((x): x is BookRule => BOOK_RULES.includes(x as BookRule)),
          ruleText: { daily: str(o(b.ruleText).daily), hold: str(o(b.ruleText).hold), open: ostr(o(b.ruleText).open), short: str(o(b.ruleText).short) },
          headline: {
            daily: headOf(hl.daily), hold: headOf(hl.hold), open: headOf(hl.open),
            longShort: has(hl.longShort) ? { best: bookBestOf(ls.best), bought: opt(ls.bought), sold: opt(ls.sold) } : null,
          },
          best: ostr(b.best),
        }
      : null,
    models: arr(r.models).filter(has).map((x) => {
      const m = o(x);
      const l = o(m.longShort);
      return {
        name: str(m.name), days: opt(m.days), firstDay: ostr(m.firstDay), lastDay: ostr(m.lastDay), sized: bool(m.sized),
        exact: opt(m.exact), adjacent: opt(m.adjacent), direction: opt(m.direction), aboveExact: bool(m.aboveExact), aboveAdjacent: bool(m.aboveAdjacent), aboveDirection: bool(m.aboveDirection),
        line: { exact: opt(o(m.line).exact), adjacent: opt(o(m.line).adjacent), direction: opt(o(m.line).direction) }, edge: edgeOf(m.edge),
        daily: bookFiguresOf(m.daily), hold: bookFiguresOf(m.hold), open: bookFiguresOf(m.open),
        longShort: has(m.longShort) ? { ...(bookFiguresOf(m.longShort) as BookFigures), hold: opt(l.hold), open: opt(l.open) } : null,
      };
    }),
    accuracy: {
      chance: opt(acc.chance),
      days: arr(acc.days)
        .filter((d): d is unknown[] => Array.isArray(d) && typeof d[0] === 'string')
        .map((d) => ({ date: d[0] as string, mean: opt(d[1]), best: opt(d[2]), bestModel: ostr(d[3]), line: opt(d[4]) })),
      against: has(acc.against)
        ? { days: num(o(acc.against).days, 0), mean: opt(o(acc.against).mean), baseline: opt(o(acc.against).baseline), diff: opt(o(acc.against).diff), se: opt(o(acc.against).se),
            minDays: num(o(acc.against).minDays, 10), above: bool(o(acc.against).above) }
        : null,
    },
    days: arr(r.days).filter(has).map((x) => {
      const d = o(x);
      return { date: str(d.date), best: ostr(d.best), exactMean: opt(d.exactMean), instruments: arr(d.instruments).filter(has).map((i) => ({ symbol: str(o(i).symbol), ret: opt(o(i).ret), bin: opt(o(i).bin) })) };
    }),
    guard: has(r.guard)
      ? {
          rule: str(g.rule), forwardFrom: ostr(g.forwardFrom), shownFrom: ostr(g.shownFrom),
          sellFrom: ostr(g.sellFrom), ruleEntry: ostr(g.ruleEntry), entryWeeks: num(g.entryWeeks, 0),
          live: { weeks: num(o(g.live).weeks, 0), guard: opt(o(g.live).guard), plain: opt(o(g.live).plain), market: opt(o(g.live).market), closeRule: opt(o(g.live).closeRule),
            afterTheFact: num(o(g.live).afterTheFact, 0) },
          weeks: arr(g.weeks).filter(has).map((x) => {
            const q = o(x);
            return { date: str(q.date), model: ostr(q.model), positions: opt(q.positions), guard: opt(q.guard), plain: opt(q.plain), market: opt(q.market),
              sell: q.sell === 'entry' ? ('entry' as const) : ('close' as const), closeRule: opt(q.closeRule),
              userPages: str(q.userPages), afterTheFact: bool(q.afterTheFact), live: bool(q.live) };
          }),
        }
      : null,
    orders: has(r.orders)
      ? { shownFrom: ostr(o(r.orders).shownFrom), primary: str(o(r.orders).primary, 'edge'), day: ordersGameOf(o(r.orders).day), week: ordersGameOf(o(r.orders).week) }
      : null,
    regimes: arr(r.regimes).filter(has).map((x) => {
      const q = o(x);
      return {
        row: str(q.row), date: ostr(q.date), regimes: opt(q.regimes), label: str(q.label), template: opt(q.template), probability: opt(q.probability),
        volatilityRank: opt(q.volatilityRank), features: strs(q.features), expected: arr(q.expected).filter(has).map((e) => ({ symbol: str(o(e).symbol), value: opt(o(e).value) })),
        readings: opt(q.readings),
      };
    }),
    example: has(r.example)
      ? {
          date: str(ex.date),
          instruments: arr(ex.instruments).filter(has).map((i) => {
            const q = o(i);
            return { symbol: str(q.symbol), ret: opt(q.ret), bin: opt(q.bin), edges: nums(q.edges), close: { before: opt(o(q.close).before), on: opt(o(q.close).on) } };
          }),
          best: has(ex.best)
            ? { name: str(exBest.name), bins: optNums(exBest.bins), exact: opt(exBest.exact), adjacent: opt(exBest.adjacent), direction: opt(exBest.direction), positions: opt(exBest.positions) }
            : null,
        }
      : null,
  };
}

// GET .../workbench/books/:rule: one paper book's cumulative money per model, aligned to the dates
export interface BookSeries {
  rule: BookRule;
  dates: string[];
  currency: string;
  stake: number | null;
  best: string | null;
  market: (number | null)[];
  sold: (number | null)[] | null;
  order: string[];
  series: Record<string, (number | null)[]>;
}
export function normBooks(raw: unknown, rule: BookRule): BookSeries {
  const r = o(raw);
  return {
    rule, dates: strs(r.dates), currency: str(r.currency), stake: opt(r.stake), best: ostr(r.best), market: optNums(r.market),
    sold: Array.isArray(r.sold) ? optNums(r.sold) : null, order: strs(r.order),
    series: Object.fromEntries(Object.entries(o(r.series)).map(([k, v]) => [k, optNums(v)])),
  };
}

// GET .../workbench/instrument/:symbol: a year of closes, the tracked period's bin edges and every model's bin per day
export interface InstrumentSeries {
  symbol: string;
  name: string;
  quote: string;
  active: boolean;
  lastClose: number | null;
  lastDate: string | null;
  nextBase: number | null;
  nextDate: string | null;
  nextDay: string | null;
  k: number;
  dates: string[];
  closes: (number | null)[];
  moves: (number | null)[];
  from: number; // index of the first tracked day
  edges: (number[] | null)[]; // dates[from..]
  order: string[];
  course: Record<string, (number | null)[]>; // each model's bin, dates[from..]
  next: { model: string; bin: number | null; size: number | null; up: boolean; price: number | null; low: number | null; high: number | null }[];
  best: string | null;
}
export function normInstrument(raw: unknown, symbol: string): InstrumentSeries {
  const r = o(raw);
  return {
    symbol: str(r.symbol, symbol), name: str(r.name), quote: str(r.quote), active: r.active !== false, lastClose: opt(r.lastClose), lastDate: ostr(r.lastDate),
    nextBase: opt(r.nextBase), nextDate: ostr(r.nextDate), nextDay: ostr(r.nextDay), k: num(r.k, 10),
    dates: strs(r.dates), closes: optNums(r.closes), moves: optNums(r.moves), from: num(r.from, 0),
    edges: arr(r.edges).map((e) => (Array.isArray(e) ? nums(e) : null)), order: strs(r.order),
    course: Object.fromEntries(Object.entries(o(r.course)).map(([k, v]) => [k, optNums(v)])),
    next: arr(r.next).filter(has).map((x) => {
      const q = o(x);
      return { model: str(q.model), bin: opt(q.bin), size: opt(q.size), up: bool(q.up), price: opt(q.price), low: opt(q.low), high: opt(q.high) };
    }),
    best: ostr(r.best),
  };
}

const enc = encodeURIComponent;
export const getHistory = async (game: string, scope: Scope, month?: string): Promise<History> =>
  normHistory(await getJson<unknown>(`/api/admin/history/${enc(game)}?scope=${scope}${month ? `&month=${enc(month)}` : ''}`), game, scope);
export const getDraw = async (game: string, date: string, scope: Scope): Promise<Draw> =>
  normDraw(await getJson<unknown>(`/api/admin/draw/${enc(game)}/${enc(date)}?scope=${scope}`), game, date, scope);
export const getWorkbench = async (market: string): Promise<Workbench> => normWorkbench(await getJson<unknown>(`/api/admin/market/${enc(market)}/workbench`), market);
export const getBooks = async (market: string, rule: BookRule): Promise<BookSeries> =>
  normBooks(await getJson<unknown>(`/api/admin/market/${enc(market)}/workbench/books/${rule}`), rule);
export const getOrderDetail = async (market: string, game: 'day' | 'week'): Promise<OrderDetail> =>
  normOrderDetail(await getJson<unknown>(`/api/admin/market/${enc(market)}/workbench/orders/${game}`), game);
export const getInstrument = async (market: string, symbol: string): Promise<InstrumentSeries> =>
  normInstrument(await getJson<unknown>(`/api/admin/market/${enc(market)}/workbench/instrument/${enc(symbol)}`), symbol);
