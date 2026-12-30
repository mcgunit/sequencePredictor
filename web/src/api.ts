// Typed fetch helpers for the markets API, served by server.js next to this app.
// The backend may leave any field null or empty. getMarket() fills in the
// containers (arrays, the status block, the notes) so that components only have
// to guard single values, which the format helpers do.

export type Market = 'crypto' | 'shares';
export type Game = 'day' | 'week';
export type Call = 'down' | 'flat';
// 'sold': a week position the guard sold at today's close (after that close); 'too late': a day position after its close
// The order card (crypto, from ORDERS_SHOWN_FROM on; api.js dayOrderRows / weekOrderRows) adds the book's own codes
// 'hold (rolled)', 'sell now', 'no order' and 'not bought': a code is never shown as such - an order row's chip and
// lines (OrderLine.chip, .branches) are the reader's words
export type OpenStatus = 'buy now' | 'buy at open' | 'held' | 'too late' | 'sold' | 'out' | 'hold (rolled)' | 'sell now' | 'no order' | 'not bought';

// One reader situation on an order row: "If you bought BTC on Wed 14 Oct's card" and what to do then. late: a late
// entry ("still good to enter"), hidden on the page when the live quote is within minGapPct of the limit
export interface OrderBranch {
  who: string;
  text: string;
  belowEntry?: boolean;
  late?: { limit: number; minGapPct: number };
}
export interface OrderBuyCell {
  chip: string;
  tone: string;
  sub: string;
  late?: { limit: number; minGapPct: number };
}
export interface OrderSellCell {
  chip?: string;
  tone?: string;
  text: string;
  subs: string[];
  warn?: string | null;
}
// The order behind an order row (the variant the card shows; prices in USDT)
export interface OrderLine {
  variant: string;
  limit: number | null;
  limitPct: number | null; // the limit's distance from the card's price (a roll: from the buy price), simple %
  entryPrice: number | null;
  entryAt: string | null;
  publishedAt: string | null;
  estimated: boolean; // the card's time is estimated (publication not recorded before 30 Oct)
  deadlineAt: string | null; // the fallback time: sold at market then at the latest
  deadlineText: string | null;
  exitRule: string;
  skipReason: string | null;
  heldSince: string | null;
  rolls: number;
  belowEntry: boolean; // a roll's new limit is below the buy price: a fill locks in a loss
  exitKind: string | null;
  exitAt: string | null;
  exitPrice: number | null;
  money: number | null;
  provisional: boolean;
  chip: string;
  branches: OrderBranch[];
  text: string;
  // the row's two compact cells from the reader's side: buy = if you do not have the coin, sell = if you do (null: nothing)
  cells?: { buy: OrderBuyCell; sell: OrderSellCell | null } | null;
  // a roll card's newcomer entry (31 Oct 2026): the reader who did not buy on the earlier card; skipReason when not placed
  newcomer?: { limit: number | null; limitPct: number | null; entryPrice: number | null; skipReason: string | null; provisional: boolean } | null;
}
// "Following this card so far" under the order rule: the counts of the closed table's order rows
export interface OrderSoFar {
  from: string;
  orders: number;
  days: number;
  filled: number;
  nextCard: number;
  fallback: number;
  early: number;
  total: number | null;
  market: number | null; // buying every coin at every card: a fact beside the total, over marketPositions positions on `cards` cards
  marketPositions?: number;
  cards?: number;
  matched?: MatchedExposure | null; // the comparison (22 Dec 2026): as many positions as the orders, at each card's average coin
  estimated: number;
  before: { positions: number; total: number | null } | null;
  text: string;
}
// A plan against the SAME exposure (api.js matchedOut, markets.js matchedExposure; 22 Dec 2026): `matched` is as many
// positions as the plan took at each day's mean market position, `diff` the plan minus that with its standard error
// `se` over the days; the verdict is 'ahead' or 'behind' only outside one standard error, null with fewer than two
// days. Buying everything (liveMarket) is a fact beside the plan's total, never the comparison.
export interface MatchedExposure {
  days?: number;
  matched: number | null;
  diff: number | null;
  se: number | null;
  verdict: 'ahead' | 'behind' | 'no difference' | null;
  exposure: number;
  marketPositions?: number;
  unmatched?: number;
  approximate?: boolean; // a record from before the change, matched on its position count
}
// The state of a card's pick (markets.js pickPlan / pickWeek): 'wait' = no book is ahead of the market, no row followed
export type PlanState = 'book' | 'exact' | 'wait' | 'none';
export interface LateEntry {
  symbol: string;
  price: number;
  limit: number;
  gapPct: number | null;
  minGapPct: number;
  day: string | null;
  text: string;
}
export interface OrderCard {
  soFar: OrderSoFar;
  variant: string;
  card: boolean; // the order card is shown today (its state is for today's card)
  interval: string | null;
  publishedAt: string | null;
  estimated: boolean;
  late?: LateEntry[];
  lateRecord?: { shown: number; closed: number; open: number; total: number | null };
  // the day's newcomer ledger (31 Oct 2026): its own record, never in soFar
  newcomerRecord?: { shown: number; closed: number; open: number; total: number | null; notPlaced: number };
  lines: { model: string; soFar: string; today: string; sell: string; lateRecord?: string; newcomerRecord?: string };
}
// The paper trader's card (api.js traderView): one row per instrument, in the reader's words.
export interface TraderCell {
  chip: string | null;
  tone: string | null;
  subs: string[];
}
export type TraderCall = 'up' | 'flat' | 'down' | null;
export interface TraderRow {
  symbol: string;
  state: 'buy' | 'hold' | 'sell' | 'out';
  calls: { day: TraderCall; week: TraderCall; month: TraderCall };
  without: TraderCell; // if you do not have it
  held: TraderCell; // if you have it
  text: string; // the full instruction, for the row's hover
  entry: { day: string; dayText: string; price: number | null } | null;
  stop: number | null;
  movePctClose: number | null;
}
export interface TraderStatus {
  since: string | null;
  days: number;
  total: number | null; // null until the first position
  hold: number | null;
  ahead: number | null;
  positions: number;
  closed: number;
  won: number;
  lost: number;
  winRate: number | null;
  open: number;
  toBuy: number;
  toSell: number;
  bestCoin: PerInstrument | null;
  worstCoin: PerInstrument | null;
  // against chance (22 Dec 2026): the trader's predictions moved to other days and traded by the same rules; the share
  // of those shifts the trader did better than, null while the record is too short to read (randomNote says so)
  randomBeaten: number | null;
  randomMean: number | null;
  randomRuns: number; // the shifts run (every one)
  randomNote?: string | null;
  randomMin?: { days: number; positions: number };
  stake: number | null;
}
export interface TraderClosed {
  symbol: string;
  bought: string;
  sold: string;
  days: number | null;
  reason: string | null;
  reasonText: string;
  movePct: number | null;
  pnl: number;
  entryPrice: number | null;
  exitPrice: number | null;
  live: boolean; // decided before the booking hour of its days; otherwise filled in afterwards
}
export interface TraderView {
  from: string | null;
  day: string;
  dayText: string;
  bookAt: string;
  booked: boolean;
  past: boolean;
  stateText: string;
  rows: TraderRow[];
  lines: { record: string; hold: string; random: string; wait?: string }; // wait (23 Dec 2026): why there is nothing to buy, on a day no model is ahead of the market
  // the figures under the card: the long positions' record (tiles, charts, tables)
  status: TraderStatus;
  daily: DailyPoint[]; // the day-to-day change of the series; market is holding
  cumulative: CumulativePoint[]; // plan is the trader's long positions, market holding from the first day
  perCoin: PerInstrument[];
  closed: TraderClosed[]; // newest sale first
  help: string[];
  generatedAt: string | null;
}

export interface OrdersView {
  from: string;
  day: OrderCard | null;
  week: OrderCard | null;
}

export interface Me {
  // open: open access (no login configured), where there is nobody to sign out
  user: { name: string; admin: boolean; open?: boolean } | null;
  // the session's form token, which every POST of the app sends back as _csrf (system.js); renewed by a password change
  csrf?: string | null;
}

export interface Quotes {
  at: string | null;
  quotes: Record<string, number>;
}

export interface DayResult {
  date: string;
  pnl: number;
}

export interface WeekStatus {
  since: string | null;
  days: number;
  liveTotal: number | null;
  liveMarket: number | null;
  ahead: number | null;
  positions: number;
  won: number;
  guarded?: boolean; // weeks of the guarded book are among them
  guardFrom?: string | null; // the first week the guard counts; before it the plain week
}

export interface CoinResult {
  symbol: string;
  pnl: number;
  positions: number;
}

export interface Status {
  week: WeekStatus | null; // the weekly positions' own record; the figures below count daily and weekly together
  entryNote: string | null; // crypto: positions booked from the 00:00 UTC close, before the tickets exist
  dailyTotal: number | null;
  weeklyTotal: number | null;
  bestCoin: CoinResult | null;
  worstCoin: CoinResult | null;
  since: string | null;
  days: number;
  liveTotal: number | null;
  liveMarket: number | null;
  ahead: number | null; // liveTotal - liveMarket: the positions not taken, not a reading of the calls (see matched)
  matched?: MatchedExposure | null;
  plan?: { day: PlanState | null; week: PlanState | null; ruleFrom: string | null };
  positions: number;
  won: number;
  lost: number;
  winRate: number | null; // 0..1
  daysWon: number;
  daysPlayed: number; // days with at least one position
  daysIdle: number; // days on which nothing was bought
  bestDay: DayResult | null;
  worstDay: DayResult | null;
  openToBuy: number;
  openHeld: number;
  openToSell?: number;
  openNewcomer?: number; // roll rows with a newcomer buy: to buy only for a reader who did not buy before
  noOrder?: number; // coins with no order on the order card (counted, never positions)
  orders?: { from: string; day: OrderSoFar | null; week: OrderSoFar | null } | null;
  paperNote: string;
}

export interface DayGame {
  date: string;
  stateText: string;
  stateTitle?: string;
  closeText: string;
  model: string | null;
  modelCount: number;
  ruleName: string;
  byBook?: boolean; // the model is followed for its paper book; false: no book has minTrades positions yet, the best exact rate
  state?: PlanState; // 'wait' (22 Dec 2026): no book ahead of the market, model null, nothing to buy
  edgeRule?: boolean;
  minTrades?: number;
  stake?: number | null; // the paper stake a position: a sized row's position is size x stake
  entryNote: string;
}

export interface WeekGame {
  endDay: string;
  guarded?: boolean; // the week rows follow the guard's state for today (MarketSettle.guarded_week)
  guardOrders?: boolean; // the guard gives this week's orders; false: the plain week with the guard as information
  orders?: boolean; // the week rows are the order book's card
  stateText: string;
  stateTitle?: string;
  closeText: string;
  model: string | null;
  modelCount: number;
  ruleName: string;
  byBook?: boolean; // as DayGame: false while no weekly book has minTrades positions
  state?: PlanState;
  edgeRule?: boolean;
  minTrades?: number;
}

export interface Band {
  low: number | null;
  high: number | null;
  bin: number | null;
  lowPct: number | null;
  highPct: number | null;
}

export interface Guard {
  // buy/hold/sell/out under the guard; weekend: sold at the week's close whatever the daily call
  state: 'buy' | 'hold' | 'sell' | 'weekend' | 'out';
  text: string;
  reason: string;
  booked?: boolean; // false while the guard rule has no paper book: information, not an order
}

export interface OpenPosition {
  symbol: string;
  game: Game;
  status: OpenStatus;
  statusText: string;
  buyText?: string; // when to buy, short: "now", "today 15:30", or the day a held position was bought
  openRate: number | null;
  openRateNote: string | null;
  band: Band | null;
  profitPct: number | null;
  profitPctClose: number | null;
  sellText: string;
  sellNote?: string | null; // under the Sell time: "at the latest · the guard can sell sooner"
  guard: Guard | null;
  since?: string | null; // week rows: "since Mon 12 Oct", or "sold Tue 13 Oct · −1.5% (−1.74 USDT)" for a position the guard sold
  realized?: number | null; // money of this week's positions the guard already sold (null when one is not known)
  earlier?: string | null; // a week row held again after a guard sale this week: "earlier: sold Tue 13 Oct · −1.5% (−1.74 USDT)"
  action?: 'hold' | 'sell' | 'buy' | 'out'; // the guard's action for the running day
  modelsUp: { up: number; of: number } | null;
  size?: number | null; // a sized row's position (the RL Position Model): a multiple of the stake; null for every other row
  order?: OrderLine; // an order row (the order card)
}

export interface NoneCall {
  symbol: string;
  call: Call;
}

export interface LogEntry {
  date: string;
  symbol: string;
  game: Game;
  pnl: number;
}

export interface DailyPoint {
  date: string;
  pnl: number;
  market: number | null;
}

export interface CumulativePoint {
  date: string;
  plan: number;
  market: number | null;
}

export interface PerInstrument {
  symbol: string;
  pnl: number;
  positions: number;
  won: number;
}

export interface ClosedPosition {
  closed: string;
  symbol: string;
  game: Game;
  model: string | null;
  movePct: number | null;
  pnl: number;
  exit: string;
  sold?: string; // a guarded week position: the day it was sold (closed is its week's close)
  rule?: 'orders'; // a position of the order book (from ORDERS_SHOWN_FROM on)
  exitKind?: 'limit' | 'early' | 'next card' | 'fallback' | 'close' | null;
  estimated?: boolean;
  entryPrice?: number | null;
  exitPrice?: number | null;
  rolls?: number;
}

export interface MarketView {
  market: Market;
  title: string;
  unit: string;
  noun: string;
  instruments: string[];
  generatedAt: string | null;
  now: string;
  status: Status;
  day: DayGame | null;
  week: WeekGame | null;
  open: OpenPosition[];
  none: { day: NoneCall[]; week: NoneCall[] };
  log: LogEntry[];
  daily: DailyPoint[];
  cumulative: CumulativePoint[];
  perCoin: PerInstrument[];
  closed: ClosedPosition[];
  orders: OrdersView | null; // the order cards' labelled lines (null while ORDERS_SHOWN_FROM is null)
  trader: TraderView | null; // the paper trader's card (null until its record exists)
  notes: { entry: string; sell: string; guard: string; entryText?: string; sellText?: string; guardText?: string; closeDay?: string };
}

export class ApiError extends Error {
  constructor(
    public readonly url: string,
    public readonly status: number | null,
    message: string,
    // the answer's code where the page must react to it (lottery.js: 'before-first', 'not-ranked')
    public readonly code: string | null = null,
    // the server's own words, without the request (a user page says these, the admin pages the whole message)
    public readonly detail: string | null = null,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

export async function getJson<T>(url: string): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, { credentials: 'same-origin', cache: 'no-store', headers: { Accept: 'application/json' } });
  } catch (e) {
    throw new ApiError(url, null, `GET ${url} failed: ${(e as Error).message || 'network error'}`);
  }
  // Signed out: the server answers the API with 401 (auth.js); an older server redirects to the login page instead.
  if (res.status === 401 || (res.redirected && new URL(res.url).pathname === '/login')) {
    window.location.assign(`/login?next=${encodeURIComponent(window.location.pathname + window.location.search)}`);
    throw new ApiError(url, 401, 'signed out - going to the login page');
  }
  if (!res.ok) {
    let detail = '';
    let code: string | null = null;
    try {
      const body = (await res.json()) as { error?: unknown; code?: unknown };
      if (body && typeof body.error === 'string') detail = body.error;
      if (body && typeof body.code === 'string' && body.code) code = body.code;
    } catch {
      /* no JSON body */
    }
    throw new ApiError(url, res.status, detail ? `${detail} (GET ${url}: ${res.status})` : `GET ${url} answered ${res.status} ${res.statusText}`.trim(), code, detail || null);
  }
  try {
    return (await res.json()) as T;
  } catch {
    throw new ApiError(url, res.status, `GET ${url} did not answer with JSON`);
  }
}

// An action (system.js): a JSON POST carrying the session's form token as _csrf. The answer is {ok, message, ...}; a
// refusal is {error} with its status (400 a rule, 403 not allowed or a stale token, 404 nothing by that name, 409 the
// state refused it, 500 the system did), and its message is the server's own words, ready to show.
export interface Done {
  ok: true;
  message: string;
}
export async function postJson<T extends Done = Done>(url: string, csrf: string, body: Record<string, unknown>): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, {
      method: 'POST',
      credentials: 'same-origin',
      cache: 'no-store',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify({ ...body, _csrf: csrf }),
    });
  } catch (e) {
    throw new ApiError(url, null, `Could not reach the server (${(e as Error).message || 'network error'}). Nothing was sent.`);
  }
  if (res.status === 401) {
    window.location.assign(`/login?next=${encodeURIComponent(window.location.pathname + window.location.search)}`);
    throw new ApiError(url, 401, 'signed out - going to the login page');
  }
  let data: unknown = null;
  try {
    data = await res.json();
  } catch {
    data = null;
  }
  const answer = (data && typeof data === 'object' ? data : {}) as { ok?: unknown; message?: unknown; error?: unknown };
  if (!res.ok) throw new ApiError(url, res.status, typeof answer.error === 'string' ? answer.error : `The server answered ${res.status} ${res.statusText}`.trim());
  if (answer.ok !== true) throw new ApiError(url, res.status, 'The server did not answer with JSON.');
  return { ...(answer as object), ok: true, message: typeof answer.message === 'string' ? answer.message : 'done' } as T;
}

export function isMarket(s: string | undefined): s is Market {
  return s === 'crypto' || s === 'shares';
}

export const TITLES: Record<Market, string> = { crypto: 'Crypto', shares: 'Stocks' };

export async function getMe(): Promise<Me> {
  const me = await getJson<Partial<Me> | null>('/api/me');
  const u = me?.user;
  return {
    user: u && typeof u.name === 'string' ? { name: u.name, admin: u.admin === true, open: u.open === true } : null,
    csrf: typeof me?.csrf === 'string' && me.csrf ? me.csrf : null,
  };
}

export async function getQuotes(market: Market): Promise<Quotes> {
  const q = await getJson<Partial<Quotes> | null>(`/api/quotes/${market}`);
  const quotes: Record<string, number> = {};
  for (const [sym, v] of Object.entries(q?.quotes ?? {})) if (typeof v === 'number' && Number.isFinite(v) && v > 0) quotes[sym] = v;
  return { at: typeof q?.at === 'string' ? q.at : null, quotes };
}

export async function getMarket(market: Market): Promise<MarketView> {
  return normalize(await getJson<Partial<MarketView> | null>(`/api/markets/${market}`), market);
}

// Fill the containers so the components can map over them without checks.
const arr = <T,>(v: T[] | null | undefined): T[] => (Array.isArray(v) ? v : []);
const num = (v: unknown, fallback: number): number => (typeof v === 'number' && Number.isFinite(v) ? v : fallback);
const opt = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const str = (v: unknown, fallback = ''): string => (typeof v === 'string' ? v : fallback);

function normalize(raw: Partial<MarketView> | null | undefined, market: Market): MarketView {
  const r = raw ?? {};
  const s: Partial<Status> = r.status ?? {};
  return {
    market: isMarket(r.market) ? r.market : market,
    title: str(r.title, TITLES[market]),
    unit: str(r.unit),
    noun: str(r.noun, market === 'crypto' ? 'coin' : 'stock'),
    instruments: arr(r.instruments).filter((x): x is string => typeof x === 'string'),
    generatedAt: typeof r.generatedAt === 'string' ? r.generatedAt : null,
    now: str(r.now, new Date().toISOString()),
    status: {
      week: s.week && typeof s.week === 'object'
        ? { since: typeof s.week.since === 'string' ? s.week.since : null, days: num(s.week.days, 0), liveTotal: opt(s.week.liveTotal), liveMarket: opt(s.week.liveMarket),
            ahead: opt(s.week.ahead), positions: num(s.week.positions, 0), won: num(s.week.won, 0),
            guarded: s.week.guarded === true, guardFrom: typeof s.week.guardFrom === 'string' ? s.week.guardFrom : null }
        : null,
      dailyTotal: opt(s.dailyTotal),
      weeklyTotal: opt(s.weeklyTotal),
      entryNote: typeof s.entryNote === 'string' ? s.entryNote : null,
      bestCoin: s.bestCoin && typeof s.bestCoin.symbol === 'string' && opt(s.bestCoin.pnl) !== null ? s.bestCoin : null,
      worstCoin: s.worstCoin && typeof s.worstCoin.symbol === 'string' && opt(s.worstCoin.pnl) !== null ? s.worstCoin : null,
      since: typeof s.since === 'string' ? s.since : null,
      days: num(s.days, 0),
      liveTotal: opt(s.liveTotal),
      liveMarket: opt(s.liveMarket),
      ahead: opt(s.ahead),
      matched: s.matched && typeof s.matched === 'object' ? s.matched : null,
      plan: s.plan && typeof s.plan === 'object' ? s.plan : undefined,
      positions: num(s.positions, 0),
      won: num(s.won, 0),
      lost: num(s.lost, 0),
      winRate: opt(s.winRate),
      daysWon: num(s.daysWon, 0),
      daysPlayed: num(s.daysPlayed, num(s.days, 0)),
      daysIdle: num(s.daysIdle, 0),
      bestDay: s.bestDay && opt(s.bestDay.pnl) !== null ? s.bestDay : null,
      worstDay: s.worstDay && opt(s.worstDay.pnl) !== null ? s.worstDay : null,
      openToBuy: num(s.openToBuy, 0),
      openHeld: num(s.openHeld, 0),
      openToSell: num(s.openToSell, 0),
      openNewcomer: num(s.openNewcomer, 0),
      noOrder: num(s.noOrder, 0),
      orders: s.orders && typeof s.orders === 'object' ? s.orders : null,
      paperNote: str(s.paperNote),
    },
    day: r.day ?? null,
    week: r.week ?? null,
    open: arr(r.open).map((p) => (p.order ? { ...p, order: { ...p.order, branches: arr(p.order.branches).filter((b) => b && typeof b.text === 'string'), chip: str(p.order.chip) } } : p)),
    none: { day: arr(r.none?.day), week: arr(r.none?.week) },
    log: arr(r.log),
    daily: arr(r.daily),
    cumulative: arr(r.cumulative),
    perCoin: arr(r.perCoin),
    closed: arr(r.closed),
    orders: r.orders && typeof r.orders === 'object' && typeof r.orders.from === 'string' ? r.orders : null,
    trader: r.trader && typeof r.trader === 'object' && Array.isArray(r.trader.rows) ? r.trader : null,
    notes: { entry: str(r.notes?.entry), sell: str(r.notes?.sell), guard: str(r.notes?.guard), entryText: str(r.notes?.entryText), sellText: str(r.notes?.sellText), guardText: str(r.notes?.guardText), closeDay: str(r.notes?.closeDay) },
  };
}

// --- Admin (/api/admin/*, admin.js) ---------------------------------------------
// The administrator's views: the four Sunday controls, the best model per game with each game's ranking, the
// phase-shift card and the Randomness watch. A signed-in user who is not the administrator gets a 403 (an ApiError
// with status 403). The getters fill every container and turn each figure into a number or null, so the pages
// only guard single values; null means "not measured", never 0.

export type Scope = 'all' | 'top';
export type GroupName = 'Lottery' | 'Markets';

export const LOTTERY_GAMES = ['lotto', 'euromillions', 'eurodreams', 'vikinglotto', 'jokerplus', 'pick3', 'keno'];
// the month games are not in MARKET_GAMES: they are in no control and no weekend tuner (admin.js MARKET_GAMES). Since
// 1 Dec 2026 they are tuned and backtested by hand: Parameters lists them, Backtests and Hyperopts offer them
export const MARKET_GAMES = ['crypto', 'shares', 'cryptoweek', 'sharesweek'];
export const MONTH_GAMES = ['cryptomonth', 'sharesmonth'];
export const GAMES = [...LOTTERY_GAMES, ...MARKET_GAMES];
export const isGame = (s: unknown): s is string => typeof s === 'string' && GAMES.includes(s);
export const groupOf = (game: string): GroupName => (MARKET_GAMES.includes(game) ? 'Markets' : 'Lottery');
export const isScope = (s: unknown): s is Scope => s === 'all' || s === 'top';

export interface Range {
  min: number;
  max: number;
}

export interface Interval {
  mean: number | null;
  lo: number | null;
  hi: number | null;
  verdict: string; // 'better' | 'worse' | 'no difference'
}

// Q0 (27 Oct 2026): the daily report's row test (src/RowChance.py) - each row on its live draws against the fair draw
// (lottery, exact) or its own tickets shuffled within blocks of 7 live days (markets), Holm over the card, and a fixed-length
// verdict on new draws for a row that read p < 0.05. The null band (NullControls.py) is context only.
// A control the band is not built from: its record is not there, or there but unreadable (caught half written)
export interface MissingControl {
  mode: string;
  unreadable: boolean;
}
export interface Q0Band {
  ceiling: number | null;
  from: string; // 'synthetic' | 'shuffled': the control the band comes from
  rows: number | null;
  seeds: number | null;
  history: number | null; // fair-history length, in the game's unit
  metric: string;
  at: string | null;
  modes: { mode: string; at: string | null }[]; // each control record's own time (a band half rewritten on a Sunday mixes weeks)
  missing: MissingControl[]; // not empty: the band comes from one control only
}
// A followed row's fresh record: from the Sunday it first read p < 0.05 (since), judged on verdictLength new live
// draws - running (the figures so far, no p), stopped (four weeks without a new live draw), confirmed (p < the attempt's
// level) or not - and flagged again after "not confirmed", three attempts at most (22 Dec 2026)
export type FreshState = 'running' | 'stopped' | 'confirmed' | 'not confirmed';
export interface Q0Fresh {
  state: FreshState;
  since: string | null; // the flag Sunday
  flagDraws: number | null; // the live draws before it, that read p < 0.05
  flagP: number | null;
  flagMean: number | null;
  flagNull: number | null;
  verdictLength: number | null; // the new live draws the verdict is taken on
  draws: number; // new live draws so far (may pass verdictLength: the verdict reads the first ones)
  last: string | null; // the newest of them
  verdictAt: string | null; // the draw the verdict was taken on
  decidedOn: string | null; // the report's day that took it
  p: number | null; // the verdict's (null while running)
  mean: number | null; // the judged new draws' hits per draw (so far, while running)
  null: number | null;
  // The re-testable verdict (22 Dec 2026): after 'not confirmed' a row can be flagged again on the draws after that
  // verdict and is judged at a stricter level. null on a report from before (a first attempt at 0.01).
  attempt: number | null; // 1, 2 or 3
  attempts: number | null; // how many a row gets
  alpha: number | null; // this attempt's level
  power: number | null; // the verdict's chance to confirm a row with +edge hits per draw (while running: of the verdict to come)
  edge: number | null; // hits per draw, the stated edge
  reopened: boolean; // its first verdict was taken on too few draws and does not count
  freshFrom: string | null; // the follow-up was started again here: the row's method changed
  setAside: number; // the new draws before that day, which no longer count
  past: Q0Past[]; // the earlier verdicts
  flagForwardP: number | null; // markets: the forward p beside the flag's block p (recorded, not used)
  forwardP: number | null; // markets: the same beside the verdict's
  forwardDiff: number | null;
}
export interface Q0Past {
  attempt: number | null;
  state: FreshState | null;
  since: string | null;
  verdictAt: string | null;
  verdictLength: number | null;
  p: number | null;
  mean: number | null;
  null: number | null;
  reopened: boolean; // taken on too few draws: the row ran again from the same Sunday
}
// A market row beside its block p (22 Dec 2026): its hits on its own day minus the same ticket's on the next days,
// which it cannot have seen, and how far it leans on the days it has seen. Recorded; the block p stays the test.
export interface Q0Forward {
  diff: number | null; // own day minus the next days, hits per day
  p: number | null; // sign-flip, one-sided
  days: number | null;
  seen: number | null; // the ticket's hits on the days before its own
  unseen: number | null; // and on the days after
  gap: number | null; // seen - unseen: large when the row follows recent outcomes (the block p then leans to 1)
  persistence: { diff: number | null; p: number | null }; // against yesterday's outcome played today
}
// One row's test on one line: its own hits per draw on its live draws, the null (fair or shuffled), its p and the
// corrected p (Holm over the card's family; null outside it)
export interface Q0Line {
  row: string;
  mean: number | null;
  live: number; // the live draws tested
  notLive: number; // back-built or late (and a second row of one name on a draw)
  null: number | null;
  p: number | null;
  pHolm: number | null;
  inFamily: boolean; // at least minDraws live draws
  recovered: number | null; // lottery: live draws whose ticket was rewritten after the draw, scored as it stood at the close
  fresh: Q0Fresh | null;
  forward: Q0Forward | null; // markets, the drawer only (22 Dec 2026)
  seriesBreak: string | null; // the first draw of the row's current method: flags and follow-ups read from there
}
export interface Q0Test {
  method: 'exact' | 'permutation';
  alpha: number;
  verdictAlpha: number;
  minDraws: number | null;
  permutations: number | null;
  block: number | null;
  family: number; // rows with at least minDraws live draws
  liveMax: number; // the most live draws of any row (the week games: too few until minDraws)
  under: number; // raw p < alpha
  expected: number; // what chance puts under alpha
  holds: number; // corrected p < alpha
  followed: number; // running + stopped
  running: number;
  stopped: number;
  confirmed: number;
  notConfirmed: number;
  checkedThrough: string | null;
  stored: string | null;
  // 22 Dec 2026 (null / empty on a report from before)
  verdictLevels: number[]; // each attempt's level
  edge: number | null; // the share more hits a verdict's power is stated at
  powerWanted: number | null;
  minVerdict: number | null;
  maxVerdict: number | null;
  series: string | null; // the day the game's hit scale changed (pick3: digits in place)
  forward: number | null; // markets: the later days the forward difference reads
  forwardUnder: number | null; // family rows the forward p puts under alpha (recorded, not used)
}
export interface Q0 {
  ranking: 'hits' | 'profit';
  inTile: boolean; // false for the payout games: tested on hits, information only
  test: Q0Test | null;
  error: string | null; // why there is no test
  lowest: Q0Line | null; // the family row with the lowest p
  rows: Q0Line[]; // the rows the card names: under alpha, followed or judged
  confirmed: string[];
  followed: string[];
  leader: { row: string; draws: number | null } | null; // payout games: the profit-bound leader
  allRows: number;
  minDraws: number;
  band: Q0Band | null; // context only
  bandUnreadable: boolean; // no band: a NullControls record is there but did not load
}
// failed: a comparison scored fewer than 2 seeds, so the run has no band (never read as within); under rule 7 fewer than
// 2 real seeds, fair histories or reorderings; under rule 8 fewer than 2 real seeds, 39 fair histories or 2 reorderings
// cannot be decided (2026-12-28): a bound the real mean was held against is not under the highest score there is
export type Q2Status = 'above' | 'within' | 'too few draws' | 'above band, not shuffled' | 'cannot be decided' | 'failed';
// a market game's direct test beside Q2 (2026-12-28): does the size of moves cluster from one day or week to the next. size:
// that correlation, less what a slow drift alone gives; sees: the size it finds in 80% of histories this long. No signal
export interface SizeCluster {
  clusters: boolean;
  size: number;
  p: number;
  sees: number | null;
  alpha: number | null;
  draws: number | null;
  block: number | null;
}
export interface Q2 {
  status: Q2Status;
  // the verdict version it was read under: 1 = mean + 2 sd of 3 seeds (to 25 Oct 2026), 2 = bounds from the seed count,
  // 7 (2026-12-30) = bounds from histories read as the real one is, 8 (2026-12-31) = the null bound a rank among them
  rule: number;
  real: number | null;
  threshold: number | null;
  thresholdSe: number | null; // the threshold's own standard error (rules 2 to 7; a rank has none: null under rule 8)
  shuffled: number | null;
  shuffledThreshold: number | null; // the shuffled control's own bound (rule 2 only)
  bandK: number | null; // k of the null bound, mean + k sd: from the seed count (rule 2 on), from the history count (rule 7); null under rule 8
  seeds: number | null;
  histories: number | null; // rule 7 on: the fair histories the threshold was made from, each read over the same seeds; null before
  // rule 8 (2026-12-31), null before: the threshold is the fair history mean the real one must be above. reorderings:
  // the shuffled bound's own count; fairAbove: the fair histories at or above the real one (the deciding number);
  // rankAllowed: how many may be (0 at 39 histories); rankOneIn: one fair history in this many passes by luck (40)
  reorderings: number | null;
  fairAbove: number | null;
  rankAllowed: number | null;
  rankOneIn: number | null;
  windowsTest: number | null;
  fewWindows: boolean;
  minWindows: number | null; // the test windows the record was judged by: fewer read "too few draws"
  window: number | null;
  drawsCap: number | null; // the --draws the run asked for: at most the newest that many
  drawsUsed: number | null; // the draws the windows actually came from (short histories use fewer)
  quantum: boolean;
  at: string | null;
  direct: SizeCluster | null; // null: a lottery game, or a record from before 2026-12-28
}
export interface FcVariant {
  key: string; // lr gb qk qv svm
  verdict: string; // 'fits noise' | 'inconclusive' | 'noise ignored' | 'failed'
  share: number | null;
  auc: [number | null, number | null]; // held-out AUC without noise, with noise
  above: string[];
}
export interface Fc {
  fits: number;
  inconclusive: number;
  ignored: number;
  failed: number;
  columns: number | null;
  chanceShare: number | null;
  tableRows: number | null;
  lockboxRows: number | null;
  behind: number | null; // draws the table lags its game's day files by
  positional: boolean; // the table is built per position (pick3, Joker+, the market games)
  repeats: number | null;
  noiseColumns: number | null;
  columnsAbove: number;
  at: string | null;
  variants: FcVariant[];
}
export interface MarketRows {
  window: number | null;
  requested: number | null;
  firstDay: string | null;
  lastDay: string | null;
  lockboxWithheld: number | null;
  reference: string;
  rowsTotal: number;
  rowsScored: number;
  baselines: number;
  betterThanUniform: string[];
  betterThanReference: string[];
  noDifferenceVsReference: number;
  referenceVsUniform: Interval | null;
  // against the frequencies (MarketRows.py, 26 Oct 2026; null / empty on a report from before): frequency is the baseline
  // row every row is held against, frequencyVsUniform what knowing the frequencies alone scores against uniform
  frequency: string | null;
  betterThanFrequency: string[];
  referenceVsFrequency: Interval | null;
  frequencyVsUniform: Interval | null;
  // 21 Dec 2026 (MarketRows.py / markets.js; null on a report from before): the reference's one verdict beyond the
  // frequencies ('better' only above uniform and the frequencies both), the frequencies scoring below uniform (a weak
  // bar), the bootstrap's block in game days, and per interval column the model rows held against it, how many read
  // better and how many chance alone gives (comparisons: null when the server does not pass them)
  referenceVsBaselines: string | null;
  frequencyBelowUniform: boolean | null;
  bootstrapBlock: number | null;
  comparisons: Record<string, MarketRowsComparison> | null;
  // 2026-12-23: the rows that put zero on a bin (MarketRows.py) are no probability forecast: no log-score, read on their
  // exact hit rate minus the frequencies' ticket's (a share of the slots); [] on a report from before the mark
  notForecast: MarketRowNotForecast[];
  errors: number;
  hmmFeatures: string | null;
  at: string | null;
}
export interface MarketRowNotForecast {
  row: string;
  exact: number | null;
  vsFrequencyExact: Interval | null;
}
export interface MarketRowsComparison {
  rows: number;
  better: number;
  chanceBetter: number | null;
}
// Week over week (data/readings/<sunday>.json): what one control read, as one comparable string, and its run of weeks.
// weeks: the weeks in a row, ending at the record's own Sunday, the stored readings read the same; changed: whether the
// week before read differently (null: no reading of that week - the first week on record); last: what it read then,
// only when changed (null: no record that week); behind: the record is older than the newest part's (a run in progress);
// noRunBefore: the week before has a reading, but this control's record in it was an older week's (it did not run then).
// Q0 only: live - no reading of the record's own Sunday yet, so the state is the report on disk; sinceReading - the
// reading of its Sunday is the state, and today's report reads differently (rows followed or confirmed added, dropped).
export interface SinceReading {
  now: string; // the state against the live ranking
  added: string[];
  dropped: string[];
  rankingAt: string | null; // the ranking the reading was built on
}
export interface PartHistory {
  state: string;
  sunday: string | null;
  weeks: number;
  changed: boolean | null;
  last: string | null;
  behind: boolean;
  noRunBefore: boolean;
  live: boolean;
  sinceReading: SinceReading | null;
  // Q2 only: the week before was read under another verdict rule (its rule and seeds), so the run of weeks starts again;
  // now: this week's rule, named from rule 7 on (null before): 7 = bounds from histories, 8 = rank among fair histories
  ruleChanged: { rule: number; seeds: number | null; now: number | null } | null;
}
export interface GameHistory {
  q0: PartHistory | null;
  q2: PartHistory | null;
  fc: PartHistory | null;
  rows: PartHistory | null;
}
export interface ReadingsMeta {
  stored: number;
  sundays: string[]; // the last 8 stored, oldest first
  newestRecords: string | null; // the Sunday of the newest control record on disk
  unreadable: string[];
  rule: string;
}
export interface GameControls {
  game: string;
  unit: string;
  q0: Q0;
  q2: Q2 | null;
  fc: Fc | null;
  rows: MarketRows | null;
  errors: string[]; // the parts whose record could not be read ('q0', 'q2', 'fc', 'rows')
  history: GameHistory; // the overview only; every part null in a drawer
}
export interface ControlsView {
  builtAt: string | null;
  rankingAt: string | null;
  readings: ReadingsMeta | null;
  meta: {
    q0: { rule: string; test: string; under: string; holds: string; followed: string; headline: string; band: string; rows: Range | null; history: Range | null; seeds: Record<string, number[]> };
    q2: { metric: string; axis: [number, number]; fewWindows: number | null; rule: string }; // fewWindows: the power rule, controlRules.json
    fc: { share: string; chanceShare: string; auc: string; variants: Record<string, string> };
    rows: { score: string; pnl: string };
  };
  tiles: ControlTiles;
  groups: { name: GroupName; games: GameControls[] }[];
}
export interface ControlTiles {
  // Q0 (27 Oct 2026): the headline is the rows confirmed on new draws in the hit-ranked games; the rest are this week's figures
  q0: {
    confirmed: number;
    confirmedRows: { game: string; row: string }[];
    holds: number;
    under: number;
    expected: number;
    family: number;
    followed: number;
    stopped: number;
    notConfirmed: number;
    games: number; // hit-ranked games with a family
    hitRankedGames: number;
    tooFew: { game: string; liveMax: number; minDraws: number | null }[]; // tested, no row with enough live draws yet
    payout: { games: string[]; under: number; expected: number; holds: number; followed: number; confirmed: number; notConfirmed: number };
    noTest: { game: string; why: string | null }[];
    at: string | null; // the report that ran the tests
    band: { games: number; from: string | null; at: string | null; oneControl: { game: string; from: string; missing: MissingControl[] }[] }; // context
  };
  // missing: games with no record yet; unreadable: games whose record is there but could not be read - both out of the counts
  q2: {
    above: number;
    of: number;
    aboveGames: string[];
    tooFewGames: string[];
    failedGames: string[]; // a run where a comparison scored fewer than 2 seeds (rule 7: fewer than 2 real seeds, fair histories or reorderings; rule 8: 2 real seeds, 39 fair histories or 2 reorderings): no reading
    seeds: Record<string, number[]>;
    missing: string[];
    unreadable: string[];
    from: string | null;
    at: string | null;
  };
  fc: { fits: number; inconclusive: number; ignored: number; failed: number; variants: number; games: number; missing: string[]; unreadable: string[]; from: string | null; at: string | null };
  rows: {
    beatReference: number;
    games: number;
    referenceAboveUniform: number;
    frequencyGames: number; // the games whose report holds the reference against the frequencies (26 Oct 2026 on)
    referenceAboveFrequency: number;
    frequencyBelowUniform: number | null; // the games whose frequencies score below uniform (21 Dec 2026; null from an older server)
    windows: { game: string; window: number | null; unit: string }[];
    missing: string[]; // every market game without a usable report, unreadable ones included
    unreadable: string[];
    from: string | null;
    at: string | null;
  };
}

// GET /api/admin/controls/:game - the drawer: the same objects in full
export interface Q0Mode {
  best: number | null;
  sd: number | null;
  ceiling: number | null;
  rowMean: number | null;
  random: number | null;
  selectionGain: number | null;
  rows: number | null;
  seeds: number | null;
  history: number | null;
  winners: string[];
  at: string | null;
  perRow: Record<string, number | null>;
}
// the smallest planted bias of each kind Q2 saw in `share` of the planted histories (RandomnessDiscrimination.py, 2026-12-23)
export interface Q2Sees {
  share: number | null;
  measured: string | null;
  frequency: { smallest: number | null; unit: string } | null;
  serial: { smallest: number | null; unit: string } | null;
}
export interface Q2Full extends Q2 {
  label: string;
  windowsTrain: number | null;
  features: number | null;
  realMean: number | null;
  realSd: number | null;
  nullMean: number | null;
  nullSd: number | null;
  shuffledMean: number | null;
  shuffledSd: number | null;
  thresholdExact: number | null;
  shuffledK: number | null; // k of the shuffled control's bound (rule 2 only)
  // seeds whose suite scored (rule 2 on); rule 7: null and shuffled are the fewest seeds scored in one counted history
  seedsScored: { real: number | null; null: number | null; shuffled: number | null } | null;
  perSeed: { real: number[]; null: number[]; shuffled: number[] }; // rule 7: real only
  // rule 7 (2026-12-30), null on an older record. nullMean, nullSd, shuffledMean and shuffledSd are then over histories
  // (realSd stays over seeds): the histories counted on each side, how many of them read at least as high as the real
  // mean, and each history's mean over the seeds
  historiesScored: { null: number | null; shuffled: number | null } | null;
  historiesAbove: { null: number | null; shuffled: number | null } | null;
  perHistory: { null: number[]; shuffled: number[] } | null;
  // rule 8 (2026-12-31), null before: the real history's rank as a share, (1 + fairAbove) / (histories + 1), and rule
  // 7's bound over the same means - context, never deciding, and not shown
  rankP: number | null;
  thresholdNormal: number | null;
  independentWindows: number | null; // the held-out windows that share no draw (rule 4)
  sees: Q2Sees | null; // what a "within" rules out (rule 4; null: not measured for this game)
  aboveBand: boolean;
  survivesShuffled: boolean;
  scale: 'logit' | 'auc'; // what the means and bounds were worked out on (rule 5, the markets: the logit, given back as AUCs)
}
export interface FcVariantFull {
  key: string;
  label: string;
  verdict: string;
  error: string | null;
  columns: number | null;
  noiseShare: number | null;
  chanceShare: number | null;
  ratio: number | null;
  t: number | null;
  band: number | null;
  above: string[];
  aucWithout: number | null;
  aucWith: number | null;
  cost: number | null;
  seconds: number | null;
  rule: string | null; // only when it differs from the record's rule
}
export interface RowsTableRow {
  row: string;
  kind: string; // 'market' | 'base' | 'meta' | 'baseline' ...
  reference: boolean;
  days: number | null;
  logScore: number | null;
  se: number | null;
  vsReference: Interval | null;
  vsUniform: Interval | null;
  frequency: boolean; // the baseline the vs-frequencies column is taken against
  vsFrequency: Interval | null;
  exact: number | null;
  adjacent: number | null;
  direction: number | null;
}
export interface Regime {
  row: string;
  date: string | null;
  label: string;
  regimes: number | null;
  probability: number | null;
  volatilityRank: number | null;
  history: number | null;
}
export interface ControlsGameView {
  game: string;
  group: GroupName;
  unit: string;
  builtAt: string | null;
  rankingAt: string | null;
  q0: Q0 & { table: Q0Line[]; modes: Record<string, Q0Mode> }; // table: every family row and every followed or judged row
  q2: Q2Full | null;
  fc: (Omit<Fc, 'variants'> & { rule: string | null; variants: FcVariantFull[] }) | null;
  // failed: the rows that failed in the report (admin.js rowsFull): why one scored no day, or how many days one raised on;
  // floor: a probability under it is scored as it (the report's probability_floor); smoothing: the add-one the baselines'
  // frequencies were counted with (null on a report from before 26 Oct 2026)
  rows: (MarketRows & { uniform: number | null; floor: number | null; smoothing: number | null; table: RowsTableRow[]; failed: { row: string; reason: string | null; days: number | null }[] }) | null;
  regimes: Regime[] | null;
  errors: string[];
}

// GET /api/admin/models and /api/admin/models/:game
export interface Measure {
  unit: string; // 'hits per draw' | 'EUR per bet'
  text: string;
  capEur: number | null;
  bound: string | null;
  against: string | null; // keno: a fair ticket (not money won); pick3, jokerplus: the payout table
}
// a game's Q0 row tests on the Models page (27 Oct 2026, in place of the band): nothing is greyed
export interface ModelsChance {
  test: Q0Test | null;
  error: string | null;
  inTile: boolean; // false for the payout games: information only
}
export interface SinceBest {
  row: string;
  value: number | null;
  draws: number | null;
  tooFew: boolean;
}
// the forward record from the design freeze; none: no record for this game yet
export interface SinceSummary {
  date: string | null;
  label: string;
  none: boolean;
  minDraws: number | null;
  rows: number | null;
  best: SinceBest | null;
}
export interface BestModel {
  row: string;
  value: number | null; // the ranking's value: the live record's when the game ranks on it (rankedOn 'live'), its figures below the same
  draws: number | null; // every stored draw
  young: boolean;
  allValue: number | null; // every stored draw's value beside a live one (null when the ranking reads every draw)
  liveDraws: number | null; // the live draws the value is over (null when the ranking reads every draw)
  profitPerBet: number | null;
  bets: number | null;
  avgHits: number | null;
  live: number | null;
  recovered: number | null;
  chance: Q0Line | null; // its Q0 row test (null: not tested)
}
// a market game: the row its users' page (Crypto, Stocks) follows, by best book - not the History top five
export interface Follows {
  row: string; // '' while the plan waits
  waits: boolean; // 2026-12-23: no book is ahead of the market, the plan follows no row
  page: string; // 'Crypto' | 'Stocks'
  book: string; // 'daily' | 'week'
  byBook: boolean; // false: no book long enough yet, the best exact rate stands in
  rule: string; // the book's rule, 'daily round trip', 'open to close' ...
}
export interface ModelsGameSummary {
  game: string;
  group: GroupName;
  unit: string;
  metric: string; // 'avg_hits' | 'profit_bound'
  measure: Measure;
  minDraws: number; // the ranking's guard: on live draws when it ranks on the live record
  rankedOn: 'live' | 'all'; // 'live' (lottery from 27 Oct 2026): only tickets saved before each draw's sales close
  rows: number;
  rankedRows: number;
  best: BestModel | null;
  chance: ModelsChance;
  since: SinceSummary | null;
  top: string[];
  learning: Record<string, LearningCheck>; // the best row's and the top five's, by name; a row without one is not in it
  follows: Follows | null;
  combination: Combination | null; // the best set (no top-ten list here: that is in the game's drawer)
}
// A deep-learning row's newest learning check (src/LearningCheck.py, 25 Oct 2026): 'counts-only' is the "no better
// than the frequencies" label; the losses are cross-entropy summed over the heads, without the L2 term. A label only.
export interface InputReading {
  z: number;
  reads: boolean;
  rowHit: number;
  countsHit: number;
  draws: number;
}
export interface LearningCheck {
  verdict: 'learns' | 'counts-only' | 'unchecked'; // unchecked: the row trains on every draw (validation share 0)
  valLoss: number | null;
  baselineLoss: number | null; // the training split's class frequencies per position, smoothed as the row's loss
  margin: number | null; // what an output that ignores its input gets below the baseline on these windows
  sameTicket: number | null; // share of the validation windows on the most common argmax ticket
  inputBlind: boolean; // sameTicket 95% or more
  windows: number | null;
  // whether the probabilities move with the input (25 Dec 2026): the largest and the mean difference of one probability
  // between two validation windows; max 0 = the same output on every window. null: a check of before, or not read
  spread: { max: number; mean: number } | null;
  // the smallest pattern a perfect reader could show on these windows: a value that follows the previous one on `chance`
  // of the draws instead of `fair` (positional games with about equally likely values only; null elsewhere)
  bestCase: { rho: number; chance: number; fair: number } | null;
  // the second reading on the set games (2026-12-28): whether the numbers the row leans towards are the ones drawn, z over
  // `draws` windows (reads: above 3), with the shares of the drawn numbers in the row's own top and in the most frequent
  // numbers. null on the positional games and for a check of before
  inputReading: InputReading | null;
  // the same of the special numbers alone (2026-12-29): the stars, the dream or Viking number, Joker+'s sign. null on a
  // game without them and for a check of before
  specialReading: InputReading | null;
  date: string | null; // the day file that carries it: the newest draw the check's data runs to
  // 'training' (20 Dec 2026): a row with validation share 0 read on all its training windows - 'counts-only' (its
  // loss there not below the training frequencies') or 'unchecked', never 'learns'; its numbers are in training (null
  // for the validation check)
  basis: 'validation' | 'training';
  training: TrainingCheck | null;
}
// The check on the training draws (src/LearningCheck.check_training, 20 Dec 2026); in-sample, so it can only say
// counts-only, by the loss alone. Tickets are drawn values; the lists are per position.
export interface TrainingCheck {
  windows: number | null; // the training windows read (all of them)
  draws: number | null; // the training draws the counts are on
  loss: number | null;
  baselineLoss: number | null; // the training frequencies' loss on those windows
  margin: number | null; // how far below it an output that ignores its input gets on them (0 on all the windows)
  sameTicket: number | null;
  inputBlind: boolean; // a fact, not the verdict: the same ticket on 95% of the windows or more
  near: boolean; // a fact, not the verdict: within two standard errors of the frequencies on every window and class
  countsTicket: (number | null)[]; // the per-position argmax of the training frequencies
  servedTicket: (number | null)[] | null; // the per-position argmax of the served output (the ticket on pick3/jokerplus)
  servedIsCounts: boolean | null;
  servedGap: (number | null)[] | null; // draws by which the served value trails the counts value, per position
  countsAgree: (number | null)[]; // share of the windows whose argmax is the counts value
  topGap: (number | null)[]; // draws between the two most frequent values
  meanKl: number | null; // nats per position
  maxDiff: number | null; // largest probability difference from the frequencies
  maxSe: number | null; // the same in the counts' standard errors
}
export interface ModelsView {
  builtAt: string | null;
  generatedAt: string | null;
  window: string;
  since: { date: string | null; label: string } | null;
  topN: number;
  games: ModelsGameSummary[];
}
export interface RankRow {
  rank: number;
  row: string;
  top: boolean;
  value: number | null; // the ranking's value: the live record's when the game ranks on it; its figures below the same
  allValue: number | null; // every stored draw's value beside a live one (null when the ranking reads every draw)
  liveDraws: number | null;
  profitPerBet: number | null;
  bets: number | null;
  avgHits: number | null;
  bestDay: number | null;
  digitsShared: number | null; // pick3 since 22 Dec 2026: the distinct digits shared per draw, beside avgHits (digits in place); null elsewhere and before
  draws: number | null; // every stored draw
  live: number | null;
  recovered: number | null;
  young: boolean;
  chance: Q0Line | null; // its Q0 row test (null: not tested)
  since: { value: number | null; draws: number | null; young: boolean } | null | undefined; // undefined: the game has no since record
  bySize: { size: number; profitPerBet: number | null; bets: number | null }[] | null;
  learning: LearningCheck | null; // null: not a deep-learning row, or none since 25 Oct 2026
  trained: TrainingRecord | null; // null: not a deep-learning row, or none since 22 Dec 2026
  manual: string[] | null; // the settings it runs on by hand now (Admin > Parameters), null when none
}
// A deep-learning row's newest training record (src/WeightsStamp.py, 2026-12-22): how much the weights behind its newest
// ticket were trained. cumulativeEpochs since freshStart (the newest draw of the run that began from a fresh
// initialisation), or since countedFrom when the fresh start predates the record; fittedThrough the newest draw trained
// on; liveWeights false = a day made again, trained from fresh weights in a temporary folder (the row's stored weights
// untouched); restored = the warm-start guard put the loaded weights back; date = the day file that carries it.
export interface TrainingRecord {
  epochs: number | null;
  cumulativeEpochs: number;
  runs: number | null;
  freshStart: string | null;
  countedFrom: string | null;
  fittedThrough: string | null;
  warmStart: boolean;
  liveWeights: boolean;
  restored: boolean;
  validationShare: number | null;
  date: string | null;
  challenge: 'fresh' | 'stored' | null; // the run also tried a fresh start: whose weights were kept (2026-12-28)
}
export interface MultiPick {
  draw: number;
  extra: number;
  minHits: number | null;
  perExtraChance: number | null;
  chance: Record<string, number | null>;
  grids: number | null;
  price: number | null;
  rowsWithExtras: number;
  draws: Range | null;
  rows: { row: string; draws: number | null; avgHits6: number | null; avgHits9: number | null; win6: number | null; win9: number | null; extraHits: (number | null)[] }[];
}
export interface ComboLine {
  members: string[];
  how: string;
  size: number | null;
  value: number | null;
  draws: number | null;
  profitPerBet: number | null;
  winDayRate: number | null;
  avgHits: number | null;
  bestDay: number | null;
}
export type ComboNull = 'fair' | 'shuffled' | 'timing';
export interface Combination {
  metric: string; // 'profit_per_draw' | 'avg_best_hits'
  measure: { unit: string; text: string; capped: boolean | null };
  candidateRows: number;
  evaluated: number | null;
  best: ComboLine | null;
  note: string | null;
  bestSingle: { row: string; value: number | null; draws: number | null } | null;
  beatsBestSingle: boolean | null;
  // null (21 Dec 2026): 'fair' = fresh fair draws (lottery), 'shuffled' = the days' own outcomes reordered (markets),
  // 'timing' = an older report's shuffled lottery control (timing only, never a luck verdict)
  // draws, minEdge (22 Dec 2026): the draws the best set was scored on, and the smallest edge over the control's mean
  // it would find about 80% of the time (null where the stored control cannot say) - a p above 0.05 reads "not
  // distinguishable ... on N draws", never "no edge"
  control:
    | { null: ComboNull; replicates: number | null; bestMean: number | null; bestP95: number | null; pValue: number | null; consistentWithLuck: boolean; draws: number | null; minEdge: number | null }
    | { error: string }
    | null;
  ranking: ComboLine[];
}
// A lottery game's liveness as the daily report judged it (src/Liveness.py, 27 Oct 2026)
export interface GameLiveness {
  checked: string | null; // 'stamp+git' | 'stamp only' (git could not be read) | 'unchecked' (no evidence: not ranked on it)
  error: string | null;
  draws: number | null; // scored draws judged
  allLive: number | null; // draws whose every row was live as stored
  allCounted: number | null; // draws with no row back-built or late (the recovered ones in)
  rowsLive: number | null;
  rowsRecovered: number | null;
  rowsNotLive: number | null;
  newestNotLive: string | null;
  rewriteAudit: { rows: number | null; hitsAtClose: number | null; hitsStored: number | null };
  unscheduled: string[];
}
export interface ModelsGameView {
  game: string;
  group: GroupName;
  unit: string;
  builtAt: string | null;
  generatedAt: string | null;
  window: string;
  rankedOn: 'live' | 'all';
  metric: string;
  measure: Measure;
  minDraws: number; // the ranking's guard: on live draws when it ranks on the live record
  allMinDraws: number; // every stored draw's guard
  liveness: GameLiveness | null;
  scope: Scope;
  shown: number;
  of: number;
  top: string[];
  follows: Follows | null;
  chance: ModelsChance; // the game's Q0 row tests (27 Oct 2026, in place of the band)
  since: { date: string | null; label: string; none: boolean; minDraws: number | null; bestModel: string | null; live: string | null } | null;
  rows: RankRow[];
  multiPick: MultiPick | null;
  combination: Combination | null;
}

// GET /api/admin/phase-shift and /api/admin/phase-shift/:game
export interface LagMeta {
  lags: string;
  runsKept: number | null;
  trailShown: number | null;
  tracked: string;
  z: string;
  flat: string; // what "among flat" is (22 Dec 2026); '' from an older server
  flatAbove: number | null; // the share of flat profiles the summary counts rows above
  control: string;
}
// How a game's rows read among flat lag profiles (22 Dec 2026): rows with a quantile, how many lie above
// meta.flatAbove of the flat profiles and how many chance alone puts there, the rows' median z and a flat profile's.
export interface LagFlat {
  rows: number;
  above: number;
  expected: number | null;
  medianZ: number | null;
  medianFlat: number | null;
}
export interface PhaseShiftSummary {
  game: string;
  group: GroupName;
  unit: string;
  rows: number;
  tracked: number;
  topTracked: number;
  newestRun: string | null; // the newest run counted (a scan that added no draw is not a run)
  scanned: string | null; // the newest scan (the report's run date)
  runs: Range | null;
  commonLags: { lag: number; rows: number; tracked: number }[]; // over every row's most frequent peak
  flat: LagFlat | null; // null on a report from before 22 Dec 2026
}
export interface PhaseShiftView {
  builtAt: string | null;
  generatedAt: string | null;
  meta: LagMeta;
  games: PhaseShiftSummary[];
}
// one step of the peak trail: a run of runs that agreed on one lag; avg hits and z are those of its newest run
export interface TrailStep {
  lag: number | null;
  runs: number;
  from: string | null;
  to: string | null;
  avgHits: number | null;
  z: number | null;
  zQuantile: number | null; // the share of flat profiles with a lower z; null on a run from before 22 Dec 2026
}
export interface LagRow {
  row: string;
  top: boolean;
  // run: the run the peak dates from; scanned: the newest scan; unchanged: that scan added no draw, so it is no run
  // lags: the lags scored; zFlat: the median z of a flat profile of as many lags (about 2 on 30, never 1); zQuantile:
  // the share of flat profiles with a lower z - the three null on a report from before 22 Dec 2026
  peak: {
    lag: number | null; avgHits: number | null; z: number | null; n: number | null; profileMean: number | null;
    lags: number | null; zFlat: number | null; zQuantile: number | null;
    run: string | null; scanned: string | null; unchanged: boolean;
  };
  runs: number;
  mostFrequent: { lag: number | null; runs: number; share: number | null };
  tracked: boolean;
  trail: TrailStep[];
  earlierSteps: number;
}
export interface PhaseShiftGameView {
  game: string;
  group: GroupName;
  unit: string;
  builtAt: string | null;
  generatedAt: string | null;
  meta: LagMeta;
  scope: Scope;
  shown: number;
  of: number;
  top: string[];
  topMissing: string[]; // top rows with no lag record
  rows: LagRow[];
}

// GET /api/admin/randomness and /api/admin/randomness/:game
// Since 22 Dec 2026 no fixed tripwire: a lottery game carries three fair-count tests, each ringing on its falseAlarm
// share of fair looks, and the autoencoder's watch judges the newest draw by rank. Entropy and KL are figures.
export type WatchKey = 'window' | 'history' | 'change';
export interface RandomnessMeta {
  tests: Record<WatchKey, string>; // what each test asks
  rate: string;
  sees: string;
  window: string;
  figures: string;
  ae: string;
  aeOld: string;
  modelKl: string;
  q2: string;
  fewWindows: number | null; // Q2's power rule (controlRules.json): a record on fewer held-out windows reads "too few draws"
}
// One fair-count test: p (the chance of counts this uneven on fair draws), the draws counted, and the smallest bias
// of one number it finds in half of its looks (sees, in times the fair chance; null for the window against its past).
// The drawer adds the statistic, each digit position's own p and the number furthest from its expected count.
export interface WatchTest {
  p: number;
  draws: number | null;
  sees: number | null;
  baseDraws: number | null;
  from: string | null;
  source: 'training' | 'stored' | null;
  position: number | null;
  stat: number | null;
  df: number | null;
  positions: (number | null)[];
  skipped: number;
  most: { position: number | null; number: number | null; count: number | null; expected: number | null; z: number | null } | null;
}
// The autoencoder's watch. rule 2: the newest draw's NLL ranked in a pool of scored draws, a ring ('low' | 'high')
// on its own draw only, every ring counted once and dated. rule 1 (a record from before 22 Dec 2026): the old
// "lowest z of the last 30 draws under -3", shown as it read (oldAlert) and never a ring.
export interface AnomalyWatch {
  rule: number;
  date: string | null;
  latestZ: number | null;
  minZ: number | null;
  alert: boolean;
  oldAlert: boolean;
  window: number | null;
  judged: boolean;
  pool: number | null;
  poolMin: number | null;
  rank: number | null;
  falseAlarm: number | null;
  crossing: 'low' | 'high' | null;
  looks: number;
  crossingsTotal: number;
  expected: number | null;
  since: string | null;
  reset: string | null;
  crossings: { date: string | null; side: 'low' | 'high'; z: number | null }[];
}
export interface RandomnessLine {
  game: string;
  group: GroupName;
  unit: string;
  status: 'watch' | 'quiet' | 'untested'; // untested: nothing can ring for this game today
  reasons: string[]; // what rings: 'window' | 'history' | 'change' | 'ae' | 'q2'
  canRing: string[]; // what is able to
  window: number | null;
  drawsTotal: number | null;
  entropy: number | null;
  klHistory: number | null;
  klUniform: number | null;
  base: 'training' | 'stored' | null; // what klHistory is measured against: the draws before the window
  baseDraws: number | null;
  falseAlarm: number | null;
  tests: Record<WatchKey, WatchTest | null> | null;
  noTest: string | null; // why a game with figures has no test
  ae: AnomalyWatch | null;
  q2: (Q2 & { label: string; realSd: number | null; nullMean: number | null; nullSd: number | null }) | null;
  trend: { end: string | null; entropy: number | null; klHistory: number | null; klUniform: number | null; pFair: number | null }[];
  modelRows: number;
}
export interface RandomnessView {
  builtAt: string | null;
  generatedAt: string | null;
  meta: RandomnessMeta;
  games: RandomnessLine[];
}
export interface RandomnessGameView extends RandomnessLine {
  builtAt: string | null;
  generatedAt: string | null;
  meta: RandomnessMeta;
  scope: Scope;
  shown: number;
  of: number;
  top: string[];
  topMissing: string[]; // top rows with no KL row over the window
  models: { row: string; kl: number | null; top: boolean }[];
}

// GET /api/admin/week - This week: the weekend's runs, today's predictor, the tuners, the controls matrix, since Monday.
// Instants are ISO UTC (the page prints Brussels time); days 'YYYY-MM-DD' are Brussels days; durations in minutes.
export interface Usual {
  median: number | null;
  min: number | null;
  max: number | null;
  n: number; // earlier successful runs
  from: string | null;
  to: string | null;
  basis: string; // 'earlier runs in the job log' | 'earlier runs in the scheduler history'
}
// new: absent from every earlier slice of the same job the logs still hold; null: nothing earlier to compare with
export interface WarningSig {
  sig: string;
  n: number;
  new: boolean | null;
}
export interface RunLine {
  key: string;
  job: string;
  start: string | null;
  end: string | null;
  minutes: number | null;
  result: string; // 'ok' | 'exit N' | 'unknown'
  note: string | null;
  usual: Usual | null;
  overUsual: boolean | null;
  vsMedian: number | null;
  warnings: WarningSig[] | null; // null: the run's log slice is no longer in its log
  noiseFiltered: number | null;
  comparedWith: { runs: number; from: string | null; to: string | null } | null;
  // The lottery morning since 16 Nov 2026, a job per game read as one run a day (admin.js lotteryLine): each game's
  // last run of the day (result null: none yet), how many games there are and how many were made, and whether the
  // day is still open (a game runs, is queued or waits for a retry). null / false for a run of one job.
  games: GameRun[] | null;
  gamesOf: number | null;
  gamesMade: number | null;
  open: boolean;
}
export interface GameRun {
  key: string; // the game's job
  game: string | null;
  label: string;
  start: string | null;
  end: string | null;
  minutes: number | null;
  result: string | null;
  note: string | null;
  tries: number; // its runs that day: more than one after a run without data
  usual: Usual | null;
  overUsual: boolean | null;
}
export interface HeldFromLastWeekend {
  weekend: string;
  replaced: number;
  kept: number;
  replacedAgain: number;
  reverted: number;
  notDecided: number;
}
export interface TuningTiles {
  n: number;
  replaced: number;
  kept: number;
  reverted: number;
  marginZero: number;
  replacedUnder1Se: number;
  replacedUnder1SeVsBetterReference: number;
  under1SeTuners: string[];
  unattributed: number;
  notThisWeekend: number;
  games: number;
  from: string | null;
  to: string | null;
  heldFromLastWeekend: HeldFromLastWeekend | null;
}
export interface WeekTuner {
  tuner: string;
  job: string | null;
  n: number;
  replaced: number;
  kept: number;
  reverted: number;
  games: number | null;
  marginZero: number;
  marginOneSe: number | null;
  marginSeCounts: Record<string, number>; // records by their margin's k in standard errors ('1', '2.5'); {} from an older server
  replacedUnder1Se: number;
}
export interface MatrixGame {
  game: string;
  group: GroupName;
  unit: string;
  errors: string[];
  // Q0 (27 Oct 2026): the row test's cell; band - the NullControls records' times, for what that run wrote only
  q0: {
    test: Omit<Q0Test, 'alpha' | 'verdictAlpha' | 'permutations' | 'block' | 'running' | 'checkedThrough' | 'stored'> | null;
    error: string | null;
    confirmedRows: string[];
    followedRows: string[];
    inTile: boolean;
    ranking: 'hits' | 'profit';
    at: string | null; // the report that ran the tests
    band: { at: string | null; modes: { mode: string; at: string | null }[] } | null;
    bandUnreadable: boolean; // no band: a NullControls record is there but did not load
    history: PartHistory | null;
  } | null;
  // rule and histories: from rule 7 on only (the fair histories behind the threshold), null before
  q2: { status: Q2Status; real: number | null; threshold: number | null; seeds: number | null; windowsTest: number | null; fewWindows: boolean; minWindows: number | null; at: string | null; history: PartHistory | null; rule: number | null; histories: number | null } | null;
  fc: { fits: number; inconclusive: number; ignored: number; failed: number; variants: number; at: string | null; history: PartHistory | null } | null;
  rows: { beat: number; scored: number; reference: string; window: number | null; referenceVsUniform: string | null; referenceVsFrequency: string | null; at: string | null; history: PartHistory | null } | null;
  gates: { replaced: number; kept: number; reverted: number; notThisWeekend: number } | null;
}
export interface CouncilStatus {
  error: string | null; // the health probe failed or did not answer in time
  name: string;
  status: string;
  healthy: boolean | null;
  summary: string;
  since: string | null;
  restarts: number | null;
  lastExit: { code: number | null; signal: string | null; at: string | null } | null;
  lastError: string | null;
  checkedAt: string | null;
}
export interface WeekView {
  builtAt: string | null;
  rankingAt: string | null;
  weekend: { saturday: string | null; from: string | null; until: string | null };
  tiles: {
    weekend: {
      runs: number;
      ok: number;
      expected: number;
      missing: { key: string; day: string | null }[];
      // a monthly job, or one that runs every `everyWeeks` weeks (the tuners since 26 Dec 2026), that this weekend does not run (not missing), and its next plan day
      notDue: { key: string; next: string | null; everyWeeks: number | null }[];
      running: { key: string; start: string | null } | null;
      notOk: { key: string; result: string; note: string | null }[];
      from: string | null;
      to: string | null;
      hours: number | null;
      slowest: { key: string; minutes: number | null; usual: Usual | null } | null;
      newWarnings: { key: string; sig: string; n: number }[];
    };
    today: { day: string | null; run: RunLine | null; running: { start: string | null; key: string | null; name: string | null } | null };
    tuners: (TuningTiles & { weekend: string | null; cadence: TuningCadence | null; byTuner: WeekTuner[] }) | null;
  } & ControlTiles;
  runs: RunLine[];
  matrix: { fewWindows: number | null; games: MatrixGame[] }; // fewWindows: Q2's power rule, "too few draws" under this many test windows
  readings: ReadingsMeta | null;
  since: {
    from: string | null;
    predictorRuns: RunLine[];
    queue: { key: string; name: string; queuedAt: string | null; manual: boolean }[];
    running: { key: string; name: string; start: string | null } | null;
    lock: { held: boolean; pid: number | null; script: string | null; key: string | null } | null; // null: not known here
    council: CouncilStatus | null; // null: not known here
    signIns: { failed: number; locked: number; ok: number; last7Days: { failed: number; locked: number }; scanned: number; oldestScanned: string | null } | null;
  };
}

// GET /api/admin/tuning and /api/admin/tuning/:game - the champion/challenger gate's decisions of the newest weekend
export interface TunerSummary {
  tuner: string; // 'statistical' | 'boosting' | 'RL ticket' | 'ensemble' | 'quantum' | 'keno sub-selections' | 'unattributed'
  job: string | null;
  n: number;
  replaced: number;
  kept: number;
  reverted: number;
  marginZero: number;
  marginOneSe: number;
  marginSeCounts: Record<string, number>; // records by their margin's k in standard errors ('1', '2.5'); {} from an older server
  selectionAware: number; // records whose margin carries the selection term for the trials their challenger was the best of (since 2026-12-22)
  outOfSample: number; // records that carry an out-of-sample score of what they serve
  replacedUnder1Se: number;
  replacedUnder1SeVsBetterReference: number;
  games: number;
  kinds: string[];
  aboveFair: number; // records whose capped-profit score is measured above a fair ticket (keno)
  fairPerBet: Range | null; // that fair ticket's capped value per bet
  windowDays: Range | null;
  windowByUnit: Record<string, Range>; // the gate window per unit: draws, days, trading days, weeks
  runTrials: Range | null;
  studyTrials: Range | null;
  run: { start: string | null; end: string | null; minutes: number | null; result: string } | null;
  replacedRows: Record<string, string[]>; // game -> rows
  revertedRows: Record<string, string[]>;
}
export interface GameGates {
  game: string;
  group: GroupName;
  n: number;
  replaced: number;
  kept: number;
  reverted: number;
  marginZero: number;
  notThisWeekend: number;
  noFile: boolean;
  replacedRows: string[];
  revertedRows: string[];
}
export interface TuningView {
  builtAt: string | null;
  weekend: string | null;
  tiles: TuningTiles;
  byTuner: TunerSummary[];
  byGame: GameGates[];
  unattributed: { game: string; row: string; weekend: string | null; family: string | null; why: string }[];
  history: { weekends: string[]; commits: number; error: string | null; source: string };
  cadence: TuningCadence | null;
  meta: Record<string, string>;
}
// The tuners' rhythm (26 Dec 2026): they run every `weeks` weeks, next on the Saturday `next`; null from an older server
export type TuningCadence = { weeks: number; next: string | null };
const cadenceOf = (v: unknown): TuningCadence | null => (has(v) && num(o(v).weeks, 0) > 0 ? { weeks: num(o(v).weeks, 0), next: ostr(o(v).next) } : null);
export interface GateSide {
  score: number | null;
  se: number | null;
  days: number | null; // backtest days the score covers (can be fewer than the window)
  fairPerBet: number | null; // keno: the score is capped profit above a fair ticket of this capped value per bet, not money
  profitPerBet: number | null; // keno: the raw, uncapped profit per bet in EUR
}
// the margin against one reference (since 2026-12-22): in score units, the standard error it was taken in, its basis
// and the days both sides were scored (a paired difference)
export interface GateMargin {
  margin: number | null;
  se: number | null;
  basis: string | null;
  days: number | null;
  factor: number | null; // the standard errors the margin is: marginTotalSe, widened for a short paired window (22 Dec 2026)
}
// the served parameters' out-of-sample side: scored draws dated after their install, of the number needed for a score
export interface GateOos {
  score: number | null;
  mean: number | null;
  se: number | null;
  days: number;
  needed: number;
  since: string | null;
  kind: string | null; // 'installed' (the gate wrote them then) | 'first seen' (the first record that follows installs)
  basis: string | null; // 'dates' | 'index'
  reason: string | null;
}
// a weekend's decision: 'replaced' | 'kept' | 'reverted'; null: that weekend did not decide the row; 'not read': git could not be read
export type GateLetter = string | null;
export interface GateRow {
  row: string;
  tuner: string;
  by: string | null; // how it was attributed: 'record' | 'family + commit' | 'family + run'
  decision: string;
  thisWeekend: boolean;
  weekend: string | null;
  date: string | null;
  kind: string | null;
  windowDays: number | null;
  // the lockbox days no score of the decision counts (since 26 Oct 2026; null before): out of windowDays ('window', a row
  // tuner scores the other days), or out of the quantum tuner's score table before its holdout was cut ('table')
  lockboxDays: number | null;
  lockboxFrom: 'window' | 'table' | null;
  runTrials: number | null;
  studyTrials: number | null;
  default: GateSide;
  incumbent: GateSide;
  challenger: GateSide;
  margin: number | null;
  marginSe: number | null;
  // the k standard errors the tuner asked for (since 27 Oct 2026; null before): with k > 0 and no challenger SE the
  // gate kept the incumbent for want of one
  marginK: number | null;
  // the margin of the revert's default-over-incumbent comparison (since 27 Oct 2026): 0 = none (statistical, RL,
  // ensemble - the default is not picked from trials); null on an older record, whose revert took the margin
  revertMargin: number | null;
  // since 2026-12-22 (null on an older record): the trials the challenger is the best of, what being chosen among them
  // is worth in standard errors, that plus k, and the margin against each reference with the standard error it was
  // taken in (basis: 'paired' day by day, 'unpaired', or the challenger's 'own')
  nTrials: number | null;
  selectionSe: number | null;
  marginTotalSe: number | null;
  marginBasis: string | null;
  margins: { incumbent: GateMargin | null; default: GateMargin | null } | null;
  // the other kind of score: what is served, scored on the draws dated after the record that installed it; null until
  // oos.needed of them were scored. The challenger's, incumbent's and default's scores are in-sample (the decision's window)
  servedScoreOos: number | null;
  oos: GateOos | null;
  installed: { date: string; kind: string } | null;
  // the RL Position row: whether the served sizing sits out, and why (null on every other row)
  sitOut: boolean | null;
  sitOutReason: string | null;
  bar: number | null;
  gainSe: number | null;
  gainBestSe: number | null;
  gainBarSe: number | null;
  history: GateLetter[];
  why: string | null;
  family: string | null;
}
export interface TuningGameView {
  game: string;
  group: GroupName;
  unit: string;
  builtAt: string | null;
  weekend: string | null;
  n: number;
  replaced: number;
  kept: number;
  reverted: number;
  notThisWeekend: number;
  weekends: string[];
  historyError: string | null;
  untuned: boolean; // no bestParams file yet: no tuner has written this game's settings
  rows: GateRow[];
}

export const getAdminControls = async (): Promise<ControlsView> => normControls(await getJson<unknown>('/api/admin/controls'));
// --- What is running (27 Dec 2026, activity.js): the administrator's line on Home. idle is the only state in which every
// source answered and nothing runs or waits; unsure names the sources that did not answer.
export interface Activity {
  state: 'busy' | 'waiting' | 'unknown' | 'idle';
  running: { what: string; where: string; since: string | null; byHand: boolean }[];
  queued: { what: string; where: string }[];
  unsure: string[];
  schedule: string | null; // on | dry | off; null: not known
  next: { what: string; at: string } | null;
  checkedAt: string | null;
}
export const getAdminActivity = async (): Promise<Activity> => {
  const r = o(await getJson<unknown>('/api/admin/activity'));
  const next = o(r.next);
  return {
    // anything else than a known state is never read as "nothing is running"
    state: r.state === 'busy' || r.state === 'waiting' || r.state === 'idle' ? r.state : 'unknown',
    running: arr(r.running as unknown[]).filter(has).map((x) => ({ what: str(o(x).what), where: str(o(x).where), since: ostr(o(x).since), byHand: bool(o(x).byHand) })),
    queued: arr(r.queued as unknown[]).filter(has).map((x) => ({ what: str(o(x).what), where: str(o(x).where) })),
    unsure: strs(r.unsure), schedule: ostr(r.schedule),
    next: ostr(next.at) ? { what: str(next.what), at: str(next.at) } : null, checkedAt: ostr(r.checkedAt),
  };
};

// --- Signals (27 Dec 2026, signals.js): per game what a check found that chance does not easily explain, and how weak a
// pattern the checks could have seen. confirmed: held on new draws; lead: to be confirmed there.
export interface Signal {
  key: string;
  kind: string;
  state: 'confirmed' | 'lead';
  row: string | null;
  words: string;
  why: string;
  since: string | null; // when a finished run first saw it; null: none has looked since it appeared
}
export interface GameSignals {
  game: string;
  group: GroupName;
  unit: string;
  market: boolean;
  state: 'confirmed' | 'lead' | 'none' | 'untested';
  signals: Signal[];
  notes: string[]; // a fact beside "nothing found" that is no signal
  checked: string[];
  notChecked: string[];
  rowsSee: { state: 'seen' | 'blind' | 'unknown'; words: string | null; rows: string[]; ownShape: boolean };
  drawsSee: { times: number; draws: number | null } | null; // null: no fair draw to count against (markets), or no test yet
}
export interface SignalsView {
  reportAt: string | null;
  confirmed: number;
  leads: number;
  games: GameSignals[];
}
export const getAdminSignals = async (): Promise<SignalsView> => normSignals(await getJson<unknown>('/api/admin/signals'));
function normSignals(raw: unknown): SignalsView {
  const r = o(raw);
  const games = arr(r.games as unknown[]).filter(has).map((x): GameSignals => {
    const g = o(x);
    const game = str(g.game);
    const see = o(g.rowsSee);
    const draws = o(g.drawsSee);
    const times = opt(draws.times);
    return {
      game, group: groupName(g.group, game), unit: unitOf(g.unit, game), market: bool(g.market),
      // an unknown state is never read as "nothing found"
      state: g.state === 'confirmed' || g.state === 'lead' || g.state === 'none' ? g.state : 'untested',
      signals: arr(g.signals as unknown[]).filter(has).map((y) => {
        const s = o(y);
        return { key: str(s.key), kind: str(s.kind), state: s.state === 'confirmed' ? 'confirmed' : 'lead', row: ostr(s.row), words: str(s.words), why: str(s.why), since: ostr(s.since) };
      }),
      notes: strs(g.notes), checked: strs(g.checked), notChecked: strs(g.notChecked),
      rowsSee: { state: see.state === 'seen' || see.state === 'blind' ? see.state : 'unknown', words: ostr(see.words), rows: strs(see.rows), ownShape: bool(see.ownShape) },
      drawsSee: times !== null ? { times, draws: opt(draws.draws) } : null,
    };
  });
  return { reportAt: ostr(r.reportAt), confirmed: num(r.confirmed, 0), leads: num(r.leads, 0), games };
}
export const getAdminControlsGame = async (game: string): Promise<ControlsGameView> =>
  normControlsGame(await getJson<unknown>(`/api/admin/controls/${encodeURIComponent(game)}`), game);
export const getAdminModels = async (): Promise<ModelsView> => normModels(await getJson<unknown>('/api/admin/models'));
export const getAdminModelsGame = async (game: string, scope: Scope): Promise<ModelsGameView> =>
  normModelsGame(await getJson<unknown>(`/api/admin/models/${encodeURIComponent(game)}?scope=${scope}`), game, scope);
export const getAdminPhaseShift = async (): Promise<PhaseShiftView> => normPhaseShift(await getJson<unknown>('/api/admin/phase-shift'));
export const getAdminPhaseShiftGame = async (game: string, scope: Scope): Promise<PhaseShiftGameView> =>
  normPhaseShiftGame(await getJson<unknown>(`/api/admin/phase-shift/${encodeURIComponent(game)}?scope=${scope}`), game, scope);
// GET /api/admin/phase-shift/:game/what-if (roadmap item 17): a lottery game's rows played at their peak lag, in euro
export interface WhatIfRow {
  row: string;
  draws: number;
  from: string | null;
  to: string | null;
  stake: number;
  played: number; // the row's own tickets (lag +1) over those draws
  whatIf: number; // the tickets made lag - 1 draws earlier
  anyLag: number; // the average over every lag: what a lag picked at random pays
  gain: number; // whatIf - played
  overAnyLag: number; // whatIf - anyLag
  betterDraws: number;
  lagNow: number | null;
  lags: { lag: number; draws: number }[];
  lagsUsed: number;
}
export interface WhatIfView {
  game: string;
  lagMax: number;
  rows: WhatIfRow[];
  total: { rows: number; draws: number; stake: number; played: number; whatIf: number; anyLag: number; gain: number; overAnyLag: number; aheadOfPlayed: number; aheadOfAnyLag: number } | null;
}
export const getAdminWhatIf = async (game: string): Promise<WhatIfView> => {
  const r = o(await getJson<unknown>(`/api/admin/phase-shift/${encodeURIComponent(game)}/what-if`));
  const t = o(r.total);
  const n = (v: unknown) => num(v, 0);
  return {
    game: str(r.game, game), lagMax: num(r.lagMax, 30),
    rows: arr(r.rows as unknown[]).filter(has).map((x) => {
      const w = o(x);
      return { row: str(w.row), draws: n(w.draws), from: ostr(w.from), to: ostr(w.to), stake: n(w.stake), played: n(w.played), whatIf: n(w.whatIf), anyLag: n(w.anyLag), gain: n(w.gain),
        overAnyLag: n(w.overAnyLag), betterDraws: n(w.betterDraws), lagNow: opt(w.lagNow), lagsUsed: n(w.lagsUsed),
        lags: arr(w.lags as unknown[]).filter(has).map((l) => ({ lag: n(o(l).lag), draws: n(o(l).draws) })) };
    }),
    total: has(r.total) ? { rows: n(t.rows), draws: n(t.draws), stake: n(t.stake), played: n(t.played), whatIf: n(t.whatIf), anyLag: n(t.anyLag), gain: n(t.gain), overAnyLag: n(t.overAnyLag),
      aheadOfPlayed: n(t.aheadOfPlayed), aheadOfAnyLag: n(t.aheadOfAnyLag) } : null,
  };
};
export const getAdminRandomness = async (): Promise<RandomnessView> => normRandomness(await getJson<unknown>('/api/admin/randomness'));
export const getAdminRandomnessGame = async (game: string, scope: Scope): Promise<RandomnessGameView> =>
  normRandomnessGame(await getJson<unknown>(`/api/admin/randomness/${encodeURIComponent(game)}?scope=${scope}`), game, scope);
export const getAdminWeek = async (): Promise<WeekView> => normWeek(await getJson<unknown>('/api/admin/week'));
export const getAdminTuning = async (): Promise<TuningView> => normTuning(await getJson<unknown>('/api/admin/tuning'));
export const getAdminTuningGame = async (game: string): Promise<TuningGameView> => normTuningGame(await getJson<unknown>(`/api/admin/tuning/${encodeURIComponent(game)}`), game);

// --- normalisation of the admin views ---
type Raw = Record<string, unknown>;
const o = (v: unknown): Raw => (v && typeof v === 'object' && !Array.isArray(v) ? (v as Raw) : {});
const has = (v: unknown): boolean => Boolean(v) && typeof v === 'object' && !Array.isArray(v);
const nums = (v: unknown): number[] => arr(v as number[]).filter((x): x is number => typeof x === 'number' && Number.isFinite(x));
const strs = (v: unknown): string[] => arr(v as string[]).filter((x): x is string => typeof x === 'string');
const ostr = (v: unknown): string | null => (typeof v === 'string' && v ? v : null);
const bool = (v: unknown): boolean => v === true;
const onum = (v: unknown): number | null => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const unitOf = (v: unknown, game: string): string => str(v, MARKET_GAMES.includes(game) ? 'days' : 'draws');
const groupName = (v: unknown, game: string): GroupName => (v === 'Lottery' || v === 'Markets' ? v : groupOf(game));
const rangeOf = (v: unknown): Range | null => {
  const r = o(v);
  return opt(r.min) !== null && opt(r.max) !== null ? { min: r.min as number, max: r.max as number } : null;
};
const intervalOf = (v: unknown): Interval | null => {
  if (!has(v)) return null;
  const r = o(v);
  return { mean: opt(r.mean), lo: opt(r.lo), hi: opt(r.hi), verdict: str(r.verdict) };
};
const seedsOf = (v: unknown): Record<string, number[]> => Object.fromEntries(Object.entries(o(v)).map(([k, x]) => [k, nums(x)]));
const scopeOf = (v: unknown, fallback: Scope): Scope => (isScope(v) ? v : fallback);
const missingOf = (v: unknown): MissingControl[] => arr(v as unknown[]).filter(has).map((x) => ({ mode: str(o(x).mode), unreadable: bool(o(x).unreadable) }));
const modesOf = (v: unknown): { mode: string; at: string | null }[] => arr(v as unknown[]).filter(has).map((x) => ({ mode: str(o(x).mode), at: ostr(o(x).at) }));

const FRESH_STATES: FreshState[] = ['running', 'stopped', 'confirmed', 'not confirmed'];
// a fresh state this page does not know is no fresh record: never a verdict it cannot read
function q0FreshOf(v: unknown): Q0Fresh | null {
  const f = o(v);
  if (!FRESH_STATES.includes(f.state as FreshState)) return null;
  const past: Q0Past[] = arr(f.past as unknown[]).filter(has).map((x) => {
    const q = o(x);
    return {
      attempt: opt(q.attempt), state: FRESH_STATES.includes(q.state as FreshState) ? (q.state as FreshState) : null, since: ostr(q.since), verdictAt: ostr(q.verdictAt),
      verdictLength: opt(q.verdictLength), p: opt(q.p), mean: opt(q.mean), null: opt(q.null), reopened: bool(q.reopened),
    };
  });
  return {
    state: f.state as FreshState, since: ostr(f.since), flagDraws: opt(f.flagDraws), flagP: opt(f.flagP), flagMean: opt(f.flagMean), flagNull: opt(f.flagNull),
    verdictLength: opt(f.verdictLength), draws: num(f.draws, 0), last: ostr(f.last), verdictAt: ostr(f.verdictAt), decidedOn: ostr(f.decidedOn),
    p: opt(f.p), mean: opt(f.mean), null: opt(f.null),
    attempt: opt(f.attempt), attempts: opt(f.attempts), alpha: opt(f.alpha), power: opt(f.power), edge: opt(f.edge), reopened: bool(f.reopened),
    freshFrom: ostr(f.freshFrom), setAside: num(f.setAside, 0), past, flagForwardP: opt(f.flagForwardP), forwardP: opt(f.forwardP), forwardDiff: opt(f.forwardDiff),
  };
}
function q0ForwardOf(v: unknown): Q0Forward | null {
  if (!has(v)) return null;
  const f = o(v);
  const k = o(f.persistence);
  return { diff: opt(f.diff), p: opt(f.p), days: opt(f.days), seen: opt(f.seen), unseen: opt(f.unseen), gap: opt(f.gap), persistence: { diff: opt(k.diff), p: opt(k.p) } };
}
function q0LineOf(v: unknown): Q0Line | null {
  if (!has(v)) return null;
  const r = o(v);
  return {
    row: str(r.row), mean: opt(r.mean), live: num(r.live, 0), notLive: num(r.notLive, 0), null: opt(r.null), p: opt(r.p), pHolm: opt(r.pHolm), inFamily: bool(r.inFamily),
    recovered: opt(r.recovered), fresh: has(r.fresh) ? q0FreshOf(r.fresh) : null, forward: q0ForwardOf(r.forward), seriesBreak: ostr(r.seriesBreak),
  };
}
const q0LinesOf = (v: unknown): Q0Line[] => arr(v as unknown[]).map(q0LineOf).filter((x): x is Q0Line => x !== null);
function q0TestOf(v: unknown): Q0Test | null {
  if (!has(v)) return null;
  const t = o(v);
  return {
    method: t.method === 'permutation' ? 'permutation' : 'exact', alpha: num(t.alpha, 0.05), verdictAlpha: num(t.verdictAlpha, 0.01), minDraws: opt(t.minDraws),
    permutations: opt(t.permutations), block: opt(t.block), family: num(t.family, 0), liveMax: num(t.liveMax, 0), under: num(t.under, 0), expected: num(t.expected, 0),
    holds: num(t.holds, 0), followed: num(t.followed, 0), running: num(t.running, 0), stopped: num(t.stopped, 0), confirmed: num(t.confirmed, 0),
    notConfirmed: num(t.notConfirmed, 0), checkedThrough: ostr(t.checkedThrough), stored: ostr(t.stored),
    verdictLevels: nums(t.verdictLevels), edge: opt(t.edge), powerWanted: opt(t.powerWanted), minVerdict: opt(t.minVerdict), maxVerdict: opt(t.maxVerdict),
    series: ostr(t.series), forward: opt(t.forward), forwardUnder: opt(t.forwardUnder),
  };
}
function q0Of(v: unknown): Q0 {
  const r = o(v);
  const b = o(r.band);
  return {
    ranking: r.ranking === 'profit' ? 'profit' : 'hits',
    inTile: r.inTile !== false,
    test: q0TestOf(r.test),
    error: ostr(r.error),
    lowest: q0LineOf(r.lowest),
    rows: q0LinesOf(r.rows),
    confirmed: strs(r.confirmed),
    followed: strs(r.followed),
    leader: has(r.leader) ? { row: str(o(r.leader).row), draws: opt(o(r.leader).draws) } : null,
    allRows: num(r.allRows, 0),
    minDraws: num(r.minDraws, 0),
    band: has(r.band)
      ? { ceiling: opt(b.ceiling), from: str(b.from), rows: opt(b.rows), seeds: opt(b.seeds), history: opt(b.history), metric: str(b.metric, 'hits per draw'), at: ostr(b.at), modes: modesOf(b.modes), missing: missingOf(b.missing) }
      : null,
    bandUnreadable: bool(r.bandUnreadable),
  };
}
const Q2_STATUS: Q2Status[] = ['above', 'within', 'too few draws', 'above band, not shuffled', 'cannot be decided', 'failed'];
// a status this page does not know is no reading: 'failed', never a clean 'within'
const q2StatusOf = (v: unknown): Q2Status => (Q2_STATUS.includes(v as Q2Status) ? (v as Q2Status) : 'failed');
function q2SeesOf(v: unknown): Q2Sees | null {
  if (!has(v)) return null;
  const s = o(v);
  const kind = (x: unknown) => (has(x) ? { smallest: opt(o(x).smallest), unit: str(o(x).unit) } : null);
  return { share: opt(s.share), measured: ostr(s.measured), frequency: kind(s.frequency), serial: kind(s.serial) };
}
function sizeClusterOf(v: unknown): SizeCluster | null {
  const r = o(v);
  const size = opt(r.size);
  const p = opt(r.p);
  return size === null || p === null ? null : { clusters: bool(r.clusters), size, p, sees: opt(r.sees), alpha: opt(r.alpha), draws: opt(r.draws), block: opt(r.block) };
}
function q2Of(v: unknown): Q2 | null {
  if (!has(v)) return null;
  const r = o(v);
  return {
    status: q2StatusOf(r.status),
    rule: num(r.rule, 1),
    real: opt(r.real),
    threshold: opt(r.threshold),
    thresholdSe: opt(r.thresholdSe),
    shuffled: opt(r.shuffled),
    shuffledThreshold: opt(r.shuffledThreshold),
    bandK: opt(r.bandK),
    seeds: opt(r.seeds),
    histories: opt(r.histories),
    reorderings: opt(r.reorderings),
    fairAbove: opt(r.fairAbove),
    rankAllowed: opt(r.rankAllowed),
    rankOneIn: opt(r.rankOneIn),
    windowsTest: opt(r.windowsTest),
    fewWindows: bool(r.fewWindows),
    minWindows: opt(r.minWindows),
    window: opt(r.window),
    drawsCap: opt(r.drawsCap),
    drawsUsed: opt(r.drawsUsed),
    quantum: bool(r.quantum),
    at: ostr(r.at),
    direct: sizeClusterOf(r.direct),
  };
}
function fcOf(v: unknown): Fc | null {
  if (!has(v)) return null;
  const r = o(v);
  return {
    fits: num(r.fits, 0),
    inconclusive: num(r.inconclusive, 0),
    ignored: num(r.ignored, 0),
    failed: num(r.failed, 0),
    columns: opt(r.columns),
    chanceShare: opt(r.chanceShare),
    tableRows: opt(r.tableRows),
    lockboxRows: opt(r.lockboxRows),
    behind: opt(r.behind),
    positional: bool(r.positional),
    repeats: opt(r.repeats),
    noiseColumns: opt(r.noiseColumns),
    columnsAbove: num(r.columnsAbove, 0),
    at: ostr(r.at),
    variants: arr(r.variants as unknown[]).map((x) => {
      const w = o(x);
      const auc = arr(w.auc as unknown[]);
      return { key: str(w.key), verdict: str(w.verdict), share: opt(w.share), auc: [opt(auc[0]), opt(auc[1])], above: strs(w.above) };
    }),
  };
}
// exported for test/marketRowsApi.test.js (21 Dec 2026)
export function rowsOf(v: unknown): MarketRows | null {
  if (!has(v)) return null;
  const r = o(v);
  return {
    window: opt(r.window),
    requested: opt(r.requested),
    firstDay: ostr(r.firstDay),
    lastDay: ostr(r.lastDay),
    lockboxWithheld: opt(r.lockboxWithheld),
    reference: str(r.reference, 'GARCH Model'),
    rowsTotal: num(r.rowsTotal, 0),
    rowsScored: num(r.rowsScored, 0),
    baselines: num(r.baselines, 0),
    betterThanUniform: strs(r.betterThanUniform),
    betterThanReference: strs(r.betterThanReference),
    noDifferenceVsReference: num(r.noDifferenceVsReference, 0),
    referenceVsUniform: intervalOf(r.referenceVsUniform),
    frequency: ostr(r.frequency),
    betterThanFrequency: strs(r.betterThanFrequency),
    referenceVsFrequency: intervalOf(r.referenceVsFrequency),
    frequencyVsUniform: intervalOf(r.frequencyVsUniform),
    referenceVsBaselines: ostr(r.referenceVsBaselines),
    frequencyBelowUniform: typeof r.frequencyBelowUniform === 'boolean' ? r.frequencyBelowUniform : null,
    bootstrapBlock: opt(r.bootstrapBlock),
    comparisons: has(r.comparisons)
      ? Object.fromEntries(
          Object.entries(o(r.comparisons))
            .filter(([, x]) => has(x))
            .map(([key, x]) => [key, { rows: num(o(x).rows, 0), better: num(o(x).better, 0), chanceBetter: opt(o(x).chanceBetter) }]),
        )
      : null,
    notForecast: arr(r.notForecast as unknown[]).filter(has).map((x) => {
      const w = o(x);
      return { row: str(w.row), exact: opt(w.exact), vsFrequencyExact: intervalOf(w.vsFrequencyExact) };
    }),
    errors: num(r.errors, 0),
    hmmFeatures: ostr(r.hmmFeatures),
    at: ostr(r.at),
  };
}
function partHistoryOf(v: unknown): PartHistory | null {
  if (!has(v)) return null;
  const r = o(v);
  const since = o(r.sinceReading);
  return {
    state: str(r.state), sunday: ostr(r.sunday), weeks: num(r.weeks, 1), changed: typeof r.changed === 'boolean' ? r.changed : null, last: ostr(r.last), behind: bool(r.behind),
    noRunBefore: bool(r.noRunBefore), live: bool(r.live),
    sinceReading: has(r.sinceReading) ? { now: str(since.now), added: strs(since.added), dropped: strs(since.dropped), rankingAt: ostr(since.rankingAt) } : null,
    ruleChanged: r.ruleChanged === true ? { rule: num(r.lastRule, 1), seeds: opt(r.lastSeeds), now: opt(r.rule) } : null,
  };
}
function gameHistoryOf(v: unknown): GameHistory {
  const r = o(v);
  return { q0: partHistoryOf(r.q0), q2: partHistoryOf(r.q2), fc: partHistoryOf(r.fc), rows: partHistoryOf(r.rows) };
}
function readingsOf(v: unknown): ReadingsMeta | null {
  if (!has(v)) return null;
  const r = o(v);
  return { stored: num(r.stored, 0), sundays: strs(r.sundays), newestRecords: ostr(r.newestRecords), unreadable: strs(r.unreadable), rule: str(r.rule) };
}
function gameControlsOf(v: unknown): GameControls {
  const r = o(v);
  const game = str(r.game);
  return { game, unit: unitOf(r.unit, game), q0: q0Of(r.q0), q2: q2Of(r.q2), fc: fcOf(r.fc), rows: rowsOf(r.rows), errors: strs(r.errors), history: gameHistoryOf(r.history) };
}

// The four controls' tiles: the Controls page's, and the same objects on This week
export function controlTilesOf(v: unknown): ControlTiles {
  const t = o(v);
  const [q0, q2, fc, rows] = [o(t.q0), o(t.q2), o(t.fc), o(t.rows)];
  const pay = o(q0.payout);
  const band = o(q0.band);
  return {
    q0: {
      confirmed: num(q0.confirmed, 0),
      confirmedRows: arr(q0.confirmedRows as unknown[]).filter(has).map((x) => ({ game: str(o(x).game), row: str(o(x).row) })),
      holds: num(q0.holds, 0),
      under: num(q0.under, 0),
      expected: num(q0.expected, 0),
      family: num(q0.family, 0),
      followed: num(q0.followed, 0),
      stopped: num(q0.stopped, 0),
      notConfirmed: num(q0.notConfirmed, 0),
      games: num(q0.games, 0),
      hitRankedGames: num(q0.hitRankedGames, 0),
      tooFew: arr(q0.tooFew as unknown[]).filter(has).map((x) => ({ game: str(o(x).game), liveMax: num(o(x).liveMax, 0), minDraws: opt(o(x).minDraws) })),
      payout: { games: strs(pay.games), under: num(pay.under, 0), expected: num(pay.expected, 0), holds: num(pay.holds, 0), followed: num(pay.followed, 0),
        confirmed: num(pay.confirmed, 0), notConfirmed: num(pay.notConfirmed, 0) },
      noTest: arr(q0.noTest as unknown[]).filter(has).map((x) => ({ game: str(o(x).game), why: ostr(o(x).why) })),
      at: ostr(q0.at),
      band: { games: num(band.games, 0), from: ostr(band.from), at: ostr(band.at),
        oneControl: arr(band.oneControl as unknown[]).filter(has).map((x) => ({ game: str(o(x).game), from: str(o(x).from), missing: missingOf(o(x).missing) })) },
    },
    q2: {
      above: num(q2.above, 0),
      of: num(q2.of, 0),
      aboveGames: strs(q2.aboveGames),
      tooFewGames: strs(q2.tooFewGames),
      failedGames: strs(q2.failedGames),
      seeds: seedsOf(q2.seeds),
      missing: strs(q2.missing),
      unreadable: strs(q2.unreadable),
      from: ostr(q2.from),
      at: ostr(q2.at),
    },
    fc: {
      fits: num(fc.fits, 0),
      inconclusive: num(fc.inconclusive, 0),
      ignored: num(fc.ignored, 0),
      failed: num(fc.failed, 0),
      variants: num(fc.variants, 0),
      games: num(fc.games, 0),
      missing: strs(fc.missing),
      unreadable: strs(fc.unreadable),
      from: ostr(fc.from),
      at: ostr(fc.at),
    },
    rows: {
      beatReference: num(rows.beatReference, 0),
      games: num(rows.games, 0),
      referenceAboveUniform: num(rows.referenceAboveUniform, 0),
      frequencyGames: num(rows.frequencyGames, 0),
      referenceAboveFrequency: num(rows.referenceAboveFrequency, 0),
      frequencyBelowUniform: opt(rows.frequencyBelowUniform),
      windows: arr(rows.windows as unknown[]).filter(has).map((x) => ({ game: str(o(x).game), window: opt(o(x).window), unit: str(o(x).unit, 'days') })),
      missing: strs(rows.missing),
      unreadable: strs(rows.unreadable),
      from: ostr(rows.from),
      at: ostr(rows.at),
    },
  };
}

function normControls(raw: unknown): ControlsView {
  const r = o(raw);
  const m = o(r.meta);
  const axis = nums(o(m.q2).axis);
  return {
    builtAt: ostr(r.builtAt),
    rankingAt: ostr(r.rankingAt),
    readings: readingsOf(r.readings),
    meta: {
      q0: { rule: str(o(m.q0).rule), test: str(o(m.q0).test), under: str(o(m.q0).under), holds: str(o(m.q0).holds), followed: str(o(m.q0).followed),
        headline: str(o(m.q0).headline), band: str(o(m.q0).band), rows: rangeOf(o(m.q0).rows), history: rangeOf(o(m.q0).history), seeds: seedsOf(o(m.q0).seeds) },
      q2: { metric: str(o(m.q2).metric), axis: axis.length === 2 ? [axis[0], axis[1]] : [0.5, 1], fewWindows: opt(o(m.q2).fewWindows), rule: str(o(m.q2).rule) },
      fc: { share: str(o(m.fc).share), chanceShare: str(o(m.fc).chanceShare), auc: str(o(m.fc).auc), variants: Object.fromEntries(Object.entries(o(o(m.fc).variants)).map(([k, x]) => [k, str(x, k)])) },
      rows: { score: str(o(m.rows).score), pnl: str(o(m.rows).pnl) },
    },
    tiles: controlTilesOf(r.tiles),
    groups: arr(r.groups as unknown[]).map((g) => ({
      name: o(g).name === 'Markets' ? 'Markets' : 'Lottery',
      games: arr(o(g).games as unknown[]).filter(has).map(gameControlsOf),
    })),
  };
}

function normControlsGame(raw: unknown, game: string): ControlsGameView {
  const r = o(raw);
  const base = gameControlsOf({ ...r, game: str(r.game, game) });
  const modes: Record<string, Q0Mode> = {};
  Object.entries(o(o(r.q0).modes)).forEach(([name, x]) => {
    const m = o(x);
    modes[name] = {
      best: opt(m.best), sd: opt(m.sd), ceiling: opt(m.ceiling), rowMean: opt(m.rowMean), random: opt(m.random), selectionGain: opt(m.selectionGain),
      rows: opt(m.rows), seeds: opt(m.seeds), history: opt(m.history), winners: strs(m.winners), at: ostr(m.at),
      perRow: Object.fromEntries(Object.entries(o(m.perRow)).map(([k, y]) => [k, opt(y)])),
    };
  });
  let q2: Q2Full | null = null;
  const q2Base = q2Of(r.q2);
  if (q2Base) {
    const x = o(r.q2);
    const ps = o(x.perSeed);
    q2 = {
      ...q2Base, label: str(x.label), windowsTrain: opt(x.windowsTrain), features: opt(x.features),
      realMean: opt(x.realMean), realSd: opt(x.realSd), nullMean: opt(x.nullMean), nullSd: opt(x.nullSd), shuffledMean: opt(x.shuffledMean), shuffledSd: opt(x.shuffledSd),
      thresholdExact: opt(x.thresholdExact), shuffledK: opt(x.shuffledK),
      seedsScored: has(x.seedsScored) ? { real: opt(o(x.seedsScored).real), null: opt(o(x.seedsScored).null), shuffled: opt(o(x.seedsScored).shuffled) } : null,
      perSeed: { real: nums(ps.real), null: nums(ps.null), shuffled: nums(ps.shuffled) },
      historiesScored: has(x.historiesScored) ? { null: opt(o(x.historiesScored).null), shuffled: opt(o(x.historiesScored).shuffled) } : null,
      historiesAbove: has(x.historiesAbove) ? { null: opt(o(x.historiesAbove).null), shuffled: opt(o(x.historiesAbove).shuffled) } : null,
      perHistory: has(x.perHistory) ? { null: nums(o(x.perHistory).null), shuffled: nums(o(x.perHistory).shuffled) } : null,
      rankP: opt(x.rankP), thresholdNormal: opt(x.thresholdNormal),
      independentWindows: opt(x.independentWindows), sees: q2SeesOf(x.sees),
      aboveBand: bool(x.aboveBand), survivesShuffled: bool(x.survivesShuffled), scale: x.scale === 'logit' ? 'logit' : 'auc',
    };
  }
  const fcBase = fcOf(r.fc);
  const fc = fcBase
    ? {
        ...fcBase,
        rule: ostr(o(r.fc).rule),
        variants: arr(o(r.fc).variants as unknown[]).map((x) => {
          const w = o(x);
          return {
            key: str(w.key), label: str(w.label, str(w.key)), verdict: str(w.verdict), error: ostr(w.error), columns: opt(w.columns),
            noiseShare: opt(w.noiseShare), chanceShare: opt(w.chanceShare), ratio: opt(w.ratio), t: opt(w.t), band: opt(w.band), above: strs(w.above),
            aucWithout: opt(w.aucWithout), aucWith: opt(w.aucWith), cost: opt(w.cost), seconds: opt(w.seconds), rule: ostr(w.rule),
          };
        }),
      }
    : null;
  const rowsBase = rowsOf(r.rows);
  const rows = rowsBase
    ? {
        ...rowsBase,
        uniform: opt(o(r.rows).uniform),
        floor: opt(o(r.rows).floor),
        smoothing: opt(o(r.rows).smoothing),
        failed: arr(o(r.rows).failed as unknown[]).filter(has).map((x) => ({ row: str(o(x).row), reason: ostr(o(x).reason), days: opt(o(x).days) })),
        table: arr(o(r.rows).table as unknown[]).map((x) => {
          const w = o(x);
          return {
            row: str(w.row), kind: str(w.kind), reference: bool(w.reference), days: opt(w.days), logScore: opt(w.logScore), se: opt(w.se),
            vsReference: intervalOf(w.vsReference), vsUniform: intervalOf(w.vsUniform), frequency: bool(w.frequency), vsFrequency: intervalOf(w.vsFrequency),
            exact: opt(w.exact), adjacent: opt(w.adjacent), direction: opt(w.direction),
          };
        }),
      }
    : null;
  return {
    game: base.game,
    group: groupName(r.group, base.game),
    unit: base.unit,
    builtAt: ostr(r.builtAt),
    rankingAt: ostr(r.rankingAt),
    q0: { ...base.q0, table: q0LinesOf(o(r.q0).table), modes },
    q2,
    fc,
    rows,
    regimes: Array.isArray(r.regimes)
      ? r.regimes.map((x) => {
          const w = o(x);
          return { row: str(w.row), date: ostr(w.date), label: str(w.label), regimes: opt(w.regimes), probability: opt(w.probability), volatilityRank: opt(w.volatilityRank), history: opt(w.history) };
        })
      : null,
    errors: base.errors,
  };
}

function measureOf(v: unknown): Measure {
  const m = o(v);
  return { unit: str(m.unit, 'hits per draw'), text: str(m.text), capEur: opt(m.capEur), bound: ostr(m.bound), against: ostr(m.against) };
}
function modelsChanceOf(v: unknown): ModelsChance {
  const c = o(v);
  return { test: q0TestOf(c.test), error: ostr(c.error), inTile: c.inTile !== false };
}
function followsOf(v: unknown): Follows | null {
  if (!has(v)) return null;
  const f = o(v);
  return { row: str(f.row), waits: bool(f.waits), page: str(f.page), book: str(f.book), byBook: bool(f.byBook), rule: str(f.rule) };
}
function sinceSummaryOf(v: unknown): SinceSummary | null {
  if (!has(v)) return null;
  const s = o(v);
  const best = o(s.best);
  return {
    date: ostr(s.date), label: str(s.label), none: bool(s.none), minDraws: opt(s.minDraws), rows: opt(s.rows),
    best: has(s.best) ? { row: str(best.row), value: opt(best.value), draws: opt(best.draws), tooFew: bool(best.tooFew) } : null,
  };
}
// a verdict other than the three LearningCheck.py writes reads as no check at all
function trainingRecordOf(v: unknown): TrainingRecord | null {
  const t = o(v);
  const total = opt(t.cumulativeEpochs);
  if (total === null) return null;
  return {
    epochs: opt(t.epochs), cumulativeEpochs: total, runs: opt(t.runs), freshStart: ostr(t.freshStart), countedFrom: ostr(t.countedFrom),
    fittedThrough: ostr(t.fittedThrough), warmStart: bool(t.warmStart), liveWeights: t.liveWeights !== false, restored: bool(t.restored),
    validationShare: opt(t.validationShare), date: ostr(t.date), challenge: t.challenge === 'fresh' || t.challenge === 'stored' ? t.challenge : null,
  };
}
// {key: number} when every key holds a number, else null
function numbersOf<K extends string>(v: unknown, keys: K[]): Record<K, number> | null {
  const r = o(v);
  const out = keys.map((k) => [k, opt(r[k])] as const);
  return has(v) && out.every(([, x]) => x !== null) ? (Object.fromEntries(out) as Record<K, number>) : null;
}
function inputReadingOf(v: unknown): InputReading | null {
  const n = numbersOf(v, ['z', 'rowHit', 'countsHit', 'draws']);
  const reads = o(v).reads;
  return n && typeof reads === 'boolean' ? { ...n, reads } : null;
}
function learningCheckOf(v: unknown): LearningCheck | null {
  const l = o(v);
  if (l.verdict !== 'learns' && l.verdict !== 'counts-only' && l.verdict !== 'unchecked') return null;
  const basis = l.basis === 'training' ? 'training' : 'validation';
  // in-sample evidence never shows learning: a 'learns' on the training draws reads as no check (20 Dec 2026)
  if (basis === 'training' && l.verdict === 'learns') return null;
  return {
    verdict: l.verdict, valLoss: opt(l.valLoss), baselineLoss: opt(l.baselineLoss), margin: opt(l.margin), sameTicket: opt(l.sameTicket),
    inputBlind: bool(l.inputBlind), windows: opt(l.windows), date: ostr(l.date),
    spread: numbersOf(l.spread, ['max', 'mean']), bestCase: numbersOf(l.bestCase, ['rho', 'chance', 'fair']), inputReading: inputReadingOf(l.inputReading),
    specialReading: inputReadingOf(l.specialReading),
    basis, training: basis === 'training' && l.training ? trainingCheckOf(l.training) : null,
  };
}
function trainingCheckOf(v: unknown): TrainingCheck {
  const t = o(v);
  const list = (x: unknown) => arr(x as unknown[]).map(opt);
  const served = Array.isArray(t.servedTicket);
  return {
    windows: opt(t.windows), draws: opt(t.draws), loss: opt(t.loss), baselineLoss: opt(t.baselineLoss), margin: opt(t.margin),
    sameTicket: opt(t.sameTicket), inputBlind: bool(t.inputBlind), near: bool(t.near),
    countsTicket: list(t.countsTicket), servedTicket: served ? list(t.servedTicket) : null,
    servedIsCounts: served && typeof t.servedIsCounts === 'boolean' ? t.servedIsCounts : null,
    servedGap: served && Array.isArray(t.servedGap) ? list(t.servedGap) : null,
    countsAgree: list(t.countsAgree), topGap: list(t.topGap), meanKl: opt(t.meanKl), maxDiff: opt(t.maxDiff), maxSe: opt(t.maxSe),
  };
}

function normModels(raw: unknown): ModelsView {
  const r = o(raw);
  const since = o(r.since);
  return {
    builtAt: ostr(r.builtAt),
    generatedAt: ostr(r.generatedAt),
    window: str(r.window, 'every scored draw'),
    since: has(r.since) ? { date: ostr(since.date), label: str(since.label) } : null,
    topN: num(r.topN, 5),
    games: arr(r.games as unknown[]).filter(has).map((x) => {
      const g = o(x);
      const game = str(g.game);
      const b = o(g.best);
      return {
        game, group: groupName(g.group, game), unit: unitOf(g.unit, game), metric: str(g.metric, 'avg_hits'), measure: measureOf(g.measure),
        minDraws: num(g.minDraws, 0), rankedOn: g.rankedOn === 'live' ? 'live' : 'all', rows: num(g.rows, 0), rankedRows: num(g.rankedRows, 0),
        best: has(g.best)
          ? { row: str(b.row), value: opt(b.value), draws: opt(b.draws), young: bool(b.young), allValue: opt(b.allValue), liveDraws: opt(b.liveDraws), profitPerBet: opt(b.profitPerBet),
              bets: opt(b.bets), avgHits: opt(b.avgHits), live: opt(b.live), recovered: opt(b.recovered), chance: q0LineOf(b.chance) }
          : null,
        chance: modelsChanceOf(g.chance),
        since: sinceSummaryOf(g.since),
        top: strs(g.top),
        learning: Object.fromEntries(Object.entries(o(g.learning)).flatMap(([k, x]) => {
          const l = learningCheckOf(x);
          return l ? [[k, l] as const] : [];
        })),
        follows: followsOf(g.follows),
        combination: combinationOf(g.combination),
      };
    }),
  };
}

function comboLineOf(v: unknown): ComboLine {
  const c = o(v);
  return {
    members: strs(c.members), how: str(c.how), size: opt(c.size), value: opt(c.value), draws: opt(c.draws),
    profitPerBet: opt(c.profitPerBet), winDayRate: opt(c.winDayRate), avgHits: opt(c.avgHits), bestDay: opt(c.bestDay),
  };
}
function combinationOf(v: unknown): Combination | null {
  if (!has(v)) return null;
  const c = o(v);
  const m = o(c.measure);
  const ctl = o(c.control);
  const single = o(c.bestSingle);
  return {
    metric: str(c.metric),
    measure: { unit: str(m.unit), text: str(m.text), capped: typeof m.capped === 'boolean' ? m.capped : null },
    candidateRows: num(c.candidateRows, 0),
    evaluated: opt(c.evaluated),
    best: has(c.best) ? comboLineOf(c.best) : null,
    note: ostr(c.note),
    bestSingle: has(c.bestSingle) ? { row: str(single.row), value: opt(single.value), draws: opt(single.draws) } : null,
    beatsBestSingle: typeof c.beatsBestSingle === 'boolean' ? c.beatsBestSingle : null,
    control: !has(c.control)
      ? null
      : typeof ctl.error === 'string'
        ? { error: ctl.error }
        : {
            null: ctl.null === 'fair' || ctl.null === 'shuffled' ? ctl.null : 'timing',
            replicates: opt(ctl.replicates ?? ctl.shuffles),
            bestMean: opt(ctl.bestMean),
            bestP95: opt(ctl.bestP95),
            pValue: opt(ctl.pValue),
            consistentWithLuck: bool(ctl.consistentWithLuck),
            draws: opt(ctl.draws),
            minEdge: opt(ctl.minEdge),
          },
    ranking: arr(c.ranking as unknown[]).map(comboLineOf),
  };
}
function multiPickOf(v: unknown): MultiPick | null {
  if (!has(v)) return null;
  const m = o(v);
  return {
    draw: num(m.draw, 6), extra: num(m.extra, 3), minHits: opt(m.minHits), perExtraChance: opt(m.perExtraChance),
    chance: Object.fromEntries(Object.entries(o(m.chance)).map(([k, x]) => [k, opt(x)])), grids: opt(m.grids), price: opt(m.price),
    rowsWithExtras: num(m.rowsWithExtras, 0), draws: rangeOf(m.draws),
    rows: arr(m.rows as unknown[]).map((x) => {
      const w = o(x);
      return { row: str(w.row), draws: opt(w.draws), avgHits6: opt(w.avgHits6), avgHits9: opt(w.avgHits9), win6: opt(w.win6), win9: opt(w.win9), extraHits: arr(w.extraHits as unknown[]).map(opt) };
    }),
  };
}

function normModelsGame(raw: unknown, game: string, scope: Scope): ModelsGameView {
  const r = o(raw);
  const g = str(r.game, game);
  const s = o(r.since);
  return {
    game: g, group: groupName(r.group, g), unit: unitOf(r.unit, g), builtAt: ostr(r.builtAt), generatedAt: ostr(r.generatedAt), window: str(r.window, 'every scored draw'),
    rankedOn: r.rankedOn === 'live' ? 'live' : 'all', metric: str(r.metric, 'avg_hits'), measure: measureOf(r.measure), minDraws: num(r.minDraws, 0),
    allMinDraws: num(r.allMinDraws, num(r.minDraws, 0)), liveness: gameLivenessOf(r.liveness),
    scope: scopeOf(r.scope, scope), shown: num(r.shown, 0), of: num(r.of, 0), top: strs(r.top), follows: followsOf(r.follows),
    chance: modelsChanceOf(r.chance),
    since: has(r.since) ? { date: ostr(s.date), label: str(s.label), none: bool(s.none), minDraws: opt(s.minDraws), bestModel: ostr(s.bestModel), live: ostr(s.live) } : null,
    rows: arr(r.rows as unknown[]).filter(has).map((x, i) => {
      const w = o(x);
      const since = w.since === undefined ? undefined : has(w.since) ? { value: opt(o(w.since).value), draws: opt(o(w.since).draws), young: bool(o(w.since).young) } : null;
      return {
        rank: num(w.rank, i + 1), row: str(w.row), top: bool(w.top), value: opt(w.value), allValue: opt(w.allValue), liveDraws: opt(w.liveDraws), profitPerBet: opt(w.profitPerBet), bets: opt(w.bets),
        avgHits: opt(w.avgHits), bestDay: opt(w.bestDay), digitsShared: opt(w.digitsShared), draws: opt(w.draws), live: opt(w.live), recovered: opt(w.recovered), young: bool(w.young), chance: q0LineOf(w.chance), since,
        bySize: Array.isArray(w.bySize) ? w.bySize.map((y) => ({ size: num(o(y).size, 0), profitPerBet: opt(o(y).profitPerBet), bets: opt(o(y).bets) })) : null,
        learning: learningCheckOf(w.learning),
        trained: trainingRecordOf(w.trained),
        manual: Array.isArray(w.manual) && w.manual.length ? strs(w.manual) : null,
      };
    }),
    multiPick: multiPickOf(r.multiPick),
    combination: combinationOf(r.combination),
  };
}

function gameLivenessOf(v: unknown): GameLiveness | null {
  if (!has(v)) return null;
  const l = o(v);
  const a = o(l.rewriteAudit);
  return { checked: ostr(l.checked), error: ostr(l.error), draws: opt(l.draws), allLive: opt(l.allLive), allCounted: opt(l.allCounted), rowsLive: opt(l.rowsLive),
    rowsRecovered: opt(l.rowsRecovered), rowsNotLive: opt(l.rowsNotLive), newestNotLive: ostr(l.newestNotLive),
    rewriteAudit: { rows: opt(a.rows), hitsAtClose: opt(a.hitsAtClose), hitsStored: opt(a.hitsStored) }, unscheduled: strs(l.unscheduled) };
}

function lagMetaOf(v: unknown): LagMeta {
  const m = o(v);
  return { lags: str(m.lags), runsKept: opt(m.runsKept), trailShown: opt(m.trailShown), tracked: str(m.tracked), z: str(m.z), flat: str(m.flat), flatAbove: opt(m.flatAbove), control: str(m.control) };
}
function normPhaseShift(raw: unknown): PhaseShiftView {
  const r = o(raw);
  return {
    builtAt: ostr(r.builtAt), generatedAt: ostr(r.generatedAt), meta: lagMetaOf(r.meta),
    games: arr(r.games as unknown[]).filter(has).map((x) => {
      const g = o(x);
      const game = str(g.game);
      return {
        game, group: groupName(g.group, game), unit: unitOf(g.unit, game), rows: num(g.rows, 0), tracked: num(g.tracked, 0), topTracked: num(g.topTracked, 0),
        newestRun: ostr(g.newestRun), scanned: ostr(g.scanned), runs: rangeOf(g.runs),
        commonLags: arr(g.commonLags as unknown[]).map((y) => ({ lag: num(o(y).lag, 0), rows: num(o(y).rows, 0), tracked: num(o(y).tracked, 0) })),
        flat: has(g.flat) ? { rows: num(o(g.flat).rows, 0), above: num(o(g.flat).above, 0), expected: opt(o(g.flat).expected), medianZ: opt(o(g.flat).medianZ), medianFlat: opt(o(g.flat).medianFlat) } : null,
      };
    }),
  };
}
function normPhaseShiftGame(raw: unknown, game: string, scope: Scope): PhaseShiftGameView {
  const r = o(raw);
  const g = str(r.game, game);
  return {
    game: g, group: groupName(r.group, g), unit: unitOf(r.unit, g), builtAt: ostr(r.builtAt), generatedAt: ostr(r.generatedAt), meta: lagMetaOf(r.meta),
    scope: scopeOf(r.scope, scope), shown: num(r.shown, 0), of: num(r.of, 0), top: strs(r.top), topMissing: strs(r.topMissing),
    rows: arr(r.rows as unknown[]).filter(has).map((x) => {
      const w = o(x);
      const p = o(w.peak);
      const f = o(w.mostFrequent);
      return {
        row: str(w.row), top: bool(w.top),
        peak: {
          lag: opt(p.lag), avgHits: opt(p.avgHits), z: opt(p.z), n: opt(p.n), profileMean: opt(p.profileMean),
          lags: opt(p.lags), zFlat: opt(p.zFlat), zQuantile: opt(p.zQuantile),
          run: ostr(p.run), scanned: ostr(p.scanned), unchanged: bool(p.unchanged),
        },
        runs: num(w.runs, 0), mostFrequent: { lag: opt(f.lag), runs: num(f.runs, 0), share: opt(f.share) }, tracked: bool(w.tracked),
        // a step travels as [lag, runs, from, to, avgHits, z, zQuantile] (meta.trailFields); an older run's ends at z
        trail: arr(w.trail as unknown[]).filter(Array.isArray).map((s) => {
          const t = s as unknown[];
          return { lag: opt(t[0]), runs: num(t[1], 1), from: ostr(t[2]), to: ostr(t[3]), avgHits: opt(t[4]), z: opt(t[5]), zQuantile: opt(t[6]) };
        }),
        earlierSteps: num(w.earlierSteps, 0),
      };
    }),
  };
}

function randomnessMetaOf(v: unknown): RandomnessMeta {
  const m = o(v);
  const t = o(m.tests);
  return {
    tests: { window: str(t.window), history: str(t.history), change: str(t.change) }, rate: str(m.rate), sees: str(m.sees), window: str(m.window), figures: str(m.figures),
    ae: str(m.ae), aeOld: str(m.aeOld), modelKl: str(m.modelKl), q2: str(m.q2), fewWindows: opt(m.fewWindows),
  };
}
const WATCH_KEYS: WatchKey[] = ['window', 'history', 'change'];
const ringSide = (v: unknown): 'low' | 'high' | null => (v === 'low' || v === 'high' ? v : null);
function watchTestOf(v: unknown): WatchTest | null {
  const t = o(v);
  const p = opt(t.p);
  if (!has(v) || p === null) return null;
  const m = o(t.most);
  return {
    p, draws: opt(t.draws), sees: opt(t.sees), baseDraws: opt(t.baseDraws), from: ostr(t.from), source: t.source === 'training' || t.source === 'stored' ? t.source : null,
    position: opt(t.position), stat: opt(t.stat), df: opt(t.df), positions: arr(t.positions as unknown[]).map((x) => opt(x)), skipped: num(t.skipped, 0),
    most: has(t.most) ? { position: opt(m.position), number: opt(m.number), count: opt(m.count), expected: opt(m.expected), z: opt(m.z) } : null,
  };
}
function anomalyWatchOf(v: unknown): AnomalyWatch | null {
  if (!has(v)) return null;
  const a = o(v);
  return {
    rule: num(a.rule, 1), date: ostr(a.date), latestZ: opt(a.latestZ), minZ: opt(a.minZ), alert: bool(a.alert), oldAlert: bool(a.oldAlert), window: opt(a.window),
    judged: bool(a.judged), pool: opt(a.pool), poolMin: opt(a.poolMin), rank: opt(a.rank), falseAlarm: opt(a.falseAlarm), crossing: ringSide(a.crossing),
    looks: num(a.looks, 0), crossingsTotal: num(a.crossingsTotal, 0), expected: opt(a.expected), since: ostr(a.since), reset: ostr(a.reset),
    crossings: arr(a.crossings as unknown[]).filter((c) => ringSide(o(c).side) !== null).map((c) => ({ date: ostr(o(c).date), side: ringSide(o(c).side) as 'low' | 'high', z: opt(o(c).z) })),
  };
}
function randomnessLineOf(v: unknown, fallbackGame = ''): RandomnessLine {
  const r = o(v);
  const game = str(r.game, fallbackGame);
  const q2 = q2Of(r.q2);
  const q = o(r.q2);
  const tests = o(r.tests);
  return {
    game, group: groupName(r.group, game), unit: unitOf(r.unit, game),
    status: r.status === 'watch' ? 'watch' : r.status === 'quiet' ? 'quiet' : 'untested', reasons: strs(r.reasons), canRing: strs(r.canRing),
    window: opt(r.window), drawsTotal: opt(r.drawsTotal), entropy: opt(r.entropy), klHistory: opt(r.klHistory), klUniform: opt(r.klUniform),
    base: r.base === 'training' || r.base === 'stored' ? r.base : null, baseDraws: opt(r.baseDraws), falseAlarm: opt(r.falseAlarm),
    tests: has(r.tests) ? (Object.fromEntries(WATCH_KEYS.map((k) => [k, watchTestOf(tests[k])])) as Record<WatchKey, WatchTest | null>) : null,
    noTest: ostr(r.noTest),
    ae: anomalyWatchOf(r.ae),
    q2: q2 ? { ...q2, label: str(q.label), realSd: opt(q.realSd), nullMean: opt(q.nullMean), nullSd: opt(q.nullSd) } : null,
    trend: arr(r.trend as unknown[]).map((x) => ({ end: ostr(o(x).end), entropy: opt(o(x).entropy), klHistory: opt(o(x).klHistory), klUniform: opt(o(x).klUniform), pFair: opt(o(x).pFair) })),
    modelRows: num(r.modelRows, 0),
  };
}
function normRandomness(raw: unknown): RandomnessView {
  const r = o(raw);
  return { builtAt: ostr(r.builtAt), generatedAt: ostr(r.generatedAt), meta: randomnessMetaOf(r.meta), games: arr(r.games as unknown[]).filter(has).map((x) => randomnessLineOf(x)) };
}
function normRandomnessGame(raw: unknown, game: string, scope: Scope): RandomnessGameView {
  const r = o(raw);
  return {
    ...randomnessLineOf(r, game),
    builtAt: ostr(r.builtAt), generatedAt: ostr(r.generatedAt), meta: randomnessMetaOf(r.meta),
    scope: scopeOf(r.scope, scope), shown: num(r.shown, 0), of: num(r.of, 0), top: strs(r.top), topMissing: strs(r.topMissing),
    models: arr(r.models as unknown[]).map((x) => ({ row: str(o(x).row), kl: opt(o(x).kl), top: bool(o(x).top) })),
  };
}

// --- This week and the tuning gates ---
const DECISION_LETTERS = ['replaced', 'kept', 'reverted', 'not read'];
function usualOf(v: unknown): Usual | null {
  if (!has(v)) return null;
  const u = o(v);
  return { median: opt(u.median), min: opt(u.min), max: opt(u.max), n: num(u.n, 0), from: ostr(u.from), to: ostr(u.to), basis: str(u.basis) };
}
function runLineOf(v: unknown): RunLine {
  const r = o(v);
  const c = o(r.comparedWith);
  return {
    key: str(r.key), job: str(r.job, str(r.key)), start: ostr(r.start), end: ostr(r.end), minutes: opt(r.minutes), result: str(r.result, 'unknown'), note: ostr(r.note),
    usual: usualOf(r.usual), overUsual: typeof r.overUsual === 'boolean' ? r.overUsual : null, vsMedian: opt(r.vsMedian),
    warnings: Array.isArray(r.warnings)
      ? r.warnings.filter(has).map((x) => ({ sig: str(o(x).sig), n: num(o(x).n, 0), new: typeof o(x).new === 'boolean' ? (o(x).new as boolean) : null }))
      : null,
    noiseFiltered: opt(r.noiseFiltered),
    comparedWith: has(r.comparedWith) ? { runs: num(c.runs, 0), from: ostr(c.from), to: ostr(c.to) } : null,
    games: Array.isArray(r.games)
      ? r.games.filter(has).map((x) => {
          const g = o(x);
          return {
            key: str(g.key), game: ostr(g.game), label: str(g.label, str(g.key)), start: ostr(g.start), end: ostr(g.end), minutes: opt(g.minutes), result: ostr(g.result),
            note: ostr(g.note), tries: num(g.tries, 0), usual: usualOf(g.usual), overUsual: typeof g.overUsual === 'boolean' ? g.overUsual : null,
          };
        })
      : null,
    gamesOf: opt(r.gamesOf), gamesMade: opt(r.gamesMade), open: r.open === true,
  };
}
function tuningTilesOf(v: unknown): TuningTiles {
  const t = o(v);
  const h = o(t.heldFromLastWeekend);
  return {
    n: num(t.n, 0), replaced: num(t.replaced, 0), kept: num(t.kept, 0), reverted: num(t.reverted, 0), marginZero: num(t.marginZero, 0),
    replacedUnder1Se: num(t.replacedUnder1Se, 0), replacedUnder1SeVsBetterReference: num(t.replacedUnder1SeVsBetterReference, 0), under1SeTuners: strs(t.under1SeTuners),
    unattributed: num(t.unattributed, 0), notThisWeekend: num(t.notThisWeekend, 0), games: num(t.games, 0), from: ostr(t.from), to: ostr(t.to),
    heldFromLastWeekend: has(t.heldFromLastWeekend)
      ? { weekend: str(h.weekend), replaced: num(h.replaced, 0), kept: num(h.kept, 0), replacedAgain: num(h.replacedAgain, 0), reverted: num(h.reverted, 0), notDecided: num(h.notDecided, 0) }
      : null,
  };
}
const historyIn = (v: unknown) => partHistoryOf(o(v).history);
function matrixGameOf(v: unknown): MatrixGame {
  const r = o(v);
  const game = str(r.game);
  const [q0, q2, fc, rows, gates] = [o(r.q0), o(r.q2), o(r.fc), o(r.rows), o(r.gates)];
  return {
    game, group: groupName(r.group, game), unit: unitOf(r.unit, game), errors: strs(r.errors),
    q0: has(r.q0)
      ? (() => {
          const t = q0TestOf(q0.test);
          const b = o(q0.band);
          return {
            test: t, error: ostr(q0.error), confirmedRows: strs(q0.confirmedRows), followedRows: strs(q0.followedRows), inTile: q0.inTile !== false,
            ranking: q0.ranking === 'profit' ? ('profit' as const) : ('hits' as const), at: ostr(q0.at),
            band: has(q0.band) ? { at: ostr(b.at), modes: modesOf(b.modes) } : null, bandUnreadable: bool(q0.bandUnreadable), history: historyIn(r.q0),
          };
        })()
      : null,
    q2: has(r.q2)
      ? { status: q2StatusOf(q2.status), real: opt(q2.real), threshold: opt(q2.threshold), seeds: opt(q2.seeds),
          windowsTest: opt(q2.windowsTest), fewWindows: bool(q2.fewWindows), minWindows: opt(q2.minWindows), at: ostr(q2.at), history: historyIn(r.q2),
          rule: opt(q2.rule), histories: opt(q2.histories) }
      : null,
    fc: has(r.fc)
      ? { fits: num(fc.fits, 0), inconclusive: num(fc.inconclusive, 0), ignored: num(fc.ignored, 0), failed: num(fc.failed, 0), variants: num(fc.variants, 0), at: ostr(fc.at), history: historyIn(r.fc) }
      : null,
    rows: has(r.rows)
      ? { beat: num(rows.beat, 0), scored: num(rows.scored, 0), reference: str(rows.reference, 'GARCH Model'), window: opt(rows.window), referenceVsUniform: ostr(rows.referenceVsUniform),
          referenceVsFrequency: ostr(rows.referenceVsFrequency),
          at: ostr(rows.at), history: historyIn(r.rows) }
      : null,
    gates: has(r.gates) ? { replaced: num(gates.replaced, 0), kept: num(gates.kept, 0), reverted: num(gates.reverted, 0), notThisWeekend: num(gates.notThisWeekend, 0) } : null,
  };
}
function councilOf(v: unknown): CouncilStatus | null {
  if (!has(v)) return null;
  const c = o(v);
  const e = o(c.lastExit);
  return {
    error: ostr(c.error), name: str(c.name, 'Council API'), status: str(c.status), healthy: typeof c.healthy === 'boolean' ? c.healthy : null, summary: str(c.summary),
    since: ostr(c.since), restarts: opt(c.restarts), lastExit: has(c.lastExit) ? { code: opt(e.code), signal: ostr(e.signal), at: ostr(e.at) } : null,
    lastError: ostr(c.lastError), checkedAt: ostr(c.checkedAt),
  };
}

function normWeek(raw: unknown): WeekView {
  const r = o(raw);
  const w = o(r.weekend);
  const t = o(r.tiles);
  const we = o(t.weekend);
  const today = o(t.today);
  const tuners = o(t.tuners);
  const since = o(r.since);
  const lock = o(since.lock);
  const sign = o(since.signIns);
  const slowest = o(we.slowest);
  return {
    builtAt: ostr(r.builtAt),
    rankingAt: ostr(r.rankingAt),
    weekend: { saturday: ostr(w.saturday), from: ostr(w.from), until: ostr(w.until) },
    tiles: {
      weekend: {
        runs: num(we.runs, 0), ok: num(we.ok, 0), expected: num(we.expected, 0),
        missing: arr(we.missing as unknown[]).filter(has).map((x) => ({ key: str(o(x).key), day: ostr(o(x).day) })),
        notDue: arr(we.notDue as unknown[]).filter(has).map((x) => ({ key: str(o(x).key), next: ostr(o(x).next), everyWeeks: opt(o(x).everyWeeks) })),
        running: has(we.running) ? { key: str(o(we.running).key), start: ostr(o(we.running).start) } : null,
        notOk: arr(we.notOk as unknown[]).filter(has).map((x) => ({ key: str(o(x).key), result: str(o(x).result), note: ostr(o(x).note) })),
        from: ostr(we.from), to: ostr(we.to), hours: opt(we.hours),
        slowest: has(we.slowest) ? { key: str(slowest.key), minutes: opt(slowest.minutes), usual: usualOf(slowest.usual) } : null,
        newWarnings: arr(we.newWarnings as unknown[]).filter(has).map((x) => ({ key: str(o(x).key), sig: str(o(x).sig), n: num(o(x).n, 0) })),
      },
      today: { day: ostr(today.day), run: has(today.run) ? runLineOf(today.run) : null, running: has(today.running) ? { start: ostr(o(today.running).start), key: ostr(o(today.running).key), name: ostr(o(today.running).name) } : null },
      tuners: has(t.tuners)
        ? {
            ...tuningTilesOf(t.tuners),
            weekend: ostr(tuners.weekend), cadence: cadenceOf(tuners.cadence),
            byTuner: arr(tuners.byTuner as unknown[]).filter(has).map((x) => {
              const b = o(x);
              return { tuner: str(b.tuner), job: ostr(b.job), n: num(b.n, 0), replaced: num(b.replaced, 0), kept: num(b.kept, 0), reverted: num(b.reverted, 0), games: opt(b.games),
                marginZero: num(b.marginZero, 0), marginOneSe: opt(b.marginOneSe), marginSeCounts: countsOf(b.marginSeCounts), replacedUnder1Se: num(b.replacedUnder1Se, 0) };
            }),
          }
        : null,
      ...controlTilesOf(t),
    },
    runs: arr(r.runs as unknown[]).filter(has).map(runLineOf),
    matrix: { fewWindows: opt(o(r.matrix).fewWindows), games: arr(o(r.matrix).games as unknown[]).filter(has).map(matrixGameOf) },
    readings: readingsOf(r.readings),
    since: {
      from: ostr(since.from),
      predictorRuns: arr(since.predictorRuns as unknown[]).filter(has).map(runLineOf),
      queue: arr(since.queue as unknown[]).filter(has).map((x) => ({ key: str(o(x).key), name: str(o(x).name, str(o(x).key)), queuedAt: ostr(o(x).queuedAt), manual: bool(o(x).manual) })),
      running: has(since.running) ? { key: str(o(since.running).key), name: str(o(since.running).name), start: ostr(o(since.running).start) } : null,
      lock: has(since.lock) ? { held: bool(lock.held), pid: opt(lock.pid), script: ostr(lock.script), key: ostr(lock.key) } : null,
      council: councilOf(since.council),
      signIns: has(since.signIns)
        ? { failed: num(sign.failed, 0), locked: num(sign.locked, 0), ok: num(sign.ok, 0),
            last7Days: { failed: num(o(sign.last7Days).failed, 0), locked: num(o(sign.last7Days).locked, 0) }, scanned: num(sign.scanned, 0), oldestScanned: ostr(sign.oldestScanned) }
        : null,
    },
  };
}

const rowsByGame = (v: unknown): Record<string, string[]> => Object.fromEntries(Object.entries(o(v)).map(([g, x]) => [g, strs(x)]));
// {k: records} of a tuner's margin chips: counts only, a non-count dropped
const countsOf = (v: unknown): Record<string, number> =>
  Object.fromEntries(Object.entries(o(v)).filter((e): e is [string, number] => typeof e[1] === 'number' && Number.isFinite(e[1]) && e[1] > 0));
function normTuning(raw: unknown): TuningView {
  const r = o(raw);
  const h = o(r.history);
  return {
    builtAt: ostr(r.builtAt),
    weekend: ostr(r.weekend),
    cadence: cadenceOf(r.cadence),
    tiles: tuningTilesOf(r.tiles),
    byTuner: arr(r.byTuner as unknown[]).filter(has).map((x) => {
      const b = o(x);
      const run = o(b.run);
      return {
        tuner: str(b.tuner), job: ostr(b.job), n: num(b.n, 0), replaced: num(b.replaced, 0), kept: num(b.kept, 0), reverted: num(b.reverted, 0),
        marginZero: num(b.marginZero, 0), marginOneSe: num(b.marginOneSe, 0), marginSeCounts: countsOf(b.marginSeCounts), replacedUnder1Se: num(b.replacedUnder1Se, 0),
        selectionAware: num(b.selectionAware, 0), outOfSample: num(b.outOfSample, 0),
        replacedUnder1SeVsBetterReference: num(b.replacedUnder1SeVsBetterReference, 0), games: num(b.games, 0), kinds: strs(b.kinds),
        aboveFair: num(b.aboveFair, 0), fairPerBet: rangeOf(b.fairPerBet),
        windowDays: rangeOf(b.windowDays), runTrials: rangeOf(b.runTrials), studyTrials: rangeOf(b.studyTrials),
        windowByUnit: Object.fromEntries(Object.entries(o(b.windowByUnit)).map(([u, x]) => [u, rangeOf(x)]).filter((e): e is [string, Range] => e[1] !== null)),
        run: has(b.run) ? { start: ostr(run.start), end: ostr(run.end), minutes: opt(run.minutes), result: str(run.result, 'unknown') } : null,
        replacedRows: rowsByGame(b.replacedRows), revertedRows: rowsByGame(b.revertedRows),
      };
    }),
    byGame: arr(r.byGame as unknown[]).filter(has).map((x) => {
      const g = o(x);
      const game = str(g.game);
      return {
        game, group: groupName(g.group, game), n: num(g.n, 0), replaced: num(g.replaced, 0), kept: num(g.kept, 0), reverted: num(g.reverted, 0), marginZero: num(g.marginZero, 0),
        notThisWeekend: num(g.notThisWeekend, 0), noFile: bool(g.noFile), replacedRows: strs(g.replacedRows), revertedRows: strs(g.revertedRows),
      };
    }),
    unattributed: arr(r.unattributed as unknown[]).filter(has).map((x) => ({ game: str(o(x).game), row: str(o(x).row), weekend: ostr(o(x).weekend), family: ostr(o(x).family), why: str(o(x).why) })),
    history: { weekends: strs(h.weekends), commits: num(h.commits, 0), error: ostr(h.error), source: str(h.source) },
    meta: Object.fromEntries(Object.entries(o(r.meta)).map(([k, x]) => [k, str(x)])),
  };
}
const sideOf = (v: unknown): GateSide => ({ score: opt(o(v).score), se: opt(o(v).se), days: opt(o(v).days), fairPerBet: opt(o(v).fairPerBet), profitPerBet: opt(o(v).profitPerBet) });
const gateMarginOf = (v: unknown): GateMargin | null => (has(v) ? { margin: opt(o(v).margin), se: opt(o(v).se), basis: ostr(o(v).basis), days: opt(o(v).days), factor: opt(o(v).factor) } : null);
function normTuningGame(raw: unknown, game: string): TuningGameView {
  const r = o(raw);
  const g = str(r.game, game);
  return {
    game: g, group: groupName(r.group, g), unit: unitOf(r.unit, g), builtAt: ostr(r.builtAt), weekend: ostr(r.weekend),
    n: num(r.n, 0), replaced: num(r.replaced, 0), kept: num(r.kept, 0), reverted: num(r.reverted, 0), notThisWeekend: num(r.notThisWeekend, 0),
    weekends: strs(r.weekends), historyError: ostr(r.historyError), untuned: r.untuned === true,
    rows: arr(r.rows as unknown[]).filter(has).map((x) => {
      const w = o(x);
      return {
        row: str(w.row), tuner: str(w.tuner, 'unattributed'), by: ostr(w.by), decision: str(w.decision), thisWeekend: w.thisWeekend !== false, weekend: ostr(w.weekend), date: ostr(w.date),
        kind: ostr(w.kind), windowDays: opt(w.windowDays), runTrials: opt(w.runTrials), studyTrials: opt(w.studyTrials),
        lockboxDays: opt(w.lockboxDays), lockboxFrom: w.lockboxFrom === 'window' || w.lockboxFrom === 'table' ? w.lockboxFrom : null,
        default: sideOf(w.default), incumbent: sideOf(w.incumbent), challenger: sideOf(w.challenger),
        margin: opt(w.margin), marginSe: opt(w.marginSe), marginK: opt(w.marginK), revertMargin: opt(w.revertMargin),
        nTrials: opt(w.nTrials), selectionSe: opt(w.selectionSe), marginTotalSe: opt(w.marginTotalSe), marginBasis: ostr(w.marginBasis),
        margins: has(w.margins) ? { incumbent: gateMarginOf(o(w.margins).incumbent), default: gateMarginOf(o(w.margins).default) } : null,
        servedScoreOos: opt(w.servedScoreOos),
        oos: has(w.oos)
          ? { score: opt(o(w.oos).score), mean: opt(o(w.oos).mean), se: opt(o(w.oos).se), days: num(o(w.oos).days, 0), needed: num(o(w.oos).needed, 20),
              since: ostr(o(w.oos).since), kind: ostr(o(w.oos).kind), basis: ostr(o(w.oos).basis), reason: ostr(o(w.oos).reason) }
          : null,
        installed: has(w.installed) && ostr(o(w.installed).date) ? { date: str(o(w.installed).date), kind: str(o(w.installed).kind, 'first seen') } : null,
        sitOut: typeof w.sitOut === 'boolean' ? w.sitOut : null, sitOutReason: ostr(w.sitOutReason),
        bar: opt(w.bar), gainSe: opt(w.gainSe), gainBestSe: opt(w.gainBestSe), gainBarSe: opt(w.gainBarSe),
        history: arr(w.history as unknown[]).map((d) => (typeof d === 'string' && DECISION_LETTERS.includes(d) ? d : null)),
        why: ostr(w.why), family: ostr(w.family),
      };
    }),
  };
}

// --- System pages (system.js): Jobs & services, People, Account, What's new ----------------------------------------
// Jobs & services and People are the administrator's (a JSON 403 for a user); Account and What's new every signed-in
// reader's own. Instants are ISO UTC (the pages print Brussels time), durations minutes to one decimal. The actions
// (postJson) send the form token GET /api/me serves.

export type ScheduleMode = 'on' | 'dry' | 'off';
// a run as the tiles and the schedule name it: its log id (the run drawer's ?run=), its start, how long, how it ended
export interface RunShort {
  id: string;
  key: string;
  start: string | null;
  minutes: number | null;
  result: string; // 'ok' | 'exit N' | 'unknown' (killed, or ended without an exit code)
}
export interface JobLine {
  key: string;
  name: string;
  description: string;
  command: string;
  log: string | null; // the log file's name
  plan: string | null; // 'weeklyTuning' | 'weeklyControls' | null (the daily predictor)
  daily: boolean;
  group: string | null; // 'lottery': one of the lottery games' jobs, whose morning the pages read as one run
  game: string | null; // that job's game
  nextAt: string | null; // the daily job's next slot
  trigger: string | null; // a weekly job: "when Saturday's predictor finishes"
  monthly: { since: string | null } | null; // a job of a weekly plan that runs only on the plan's first weekday of the month (from since)
  everyWeeks: { weeks: number; since: string | null } | null; // a job of a weekly plan that runs every so many weeks (the tuners since 26 Dec 2026)
  dueDay: string | null; // a weekly plan's job: the first plan day from today on that it runs on, today included; null from an older server
  dueAfter: string | null; // ... and the first one after today
  usual: Usual | null; // its earlier successful runs, a weekly job's from its own log
  last: RunShort | null; // the newest run that ran
  canRun: boolean;
  refusal: string | null; // why Run now is refused now (the schedule is off, already running or queued)
}
export type RunKind = 'run' | 'dry' | 'blocked';
export interface RunItem {
  id: string;
  key: string;
  name: string;
  kind: RunKind; // dry: the schedule only recorded it; blocked: it waited 6 h on the lock
  start: string | null;
  end: string | null;
  minutes: number | null;
  result: string; // 'ok' | 'exit N' | 'unknown' | 'dry run' | 'waited on the lock' (it stayed queued)
  note: string | null;
  reason: string | null;
  usual: Usual | null; // the runs of this job before this one (kind run)
  overUsual: boolean | null;
  vsMedian: number | null;
  warnings: { signatures: number; new: number } | null;
  sliceGone: boolean; // a run whose log slice has rotated away: its warnings cannot be read
  sha: string | null; // the commit it ran at (git short sha)
  worker: string | null; // 'cpu': a Sunday control that ran on the DL360 (since 11 Nov 2026); null: this server
}
export interface Running {
  id: string; // its log id, for the run drawer
  runId: string; // what Stop names
  key: string;
  name: string;
  reason: string | null;
  start: string | null;
  minutes: number | null; // elapsed at builtAt
  pid: number | null;
  sha: string | null; // the commit it runs at
  usual: Usual | null;
  vsMedian: number | null;
  overUsual: boolean | null;
  log: string[];
}
export interface QueueItem {
  key: string;
  name: string;
  reason: string | null;
  queuedAt: string | null;
  waitedMinutes: number | null;
  manual: boolean;
}
export interface ServiceLine {
  key: string;
  name: string;
  description: string;
  status: string; // 'running' | 'external' | 'restarting' | 'stopped' | 'disabled' | 'failed'
  healthy: boolean;
  summary: string | null;
  // the models behind the service, apart from the service itself: ready | partial | off
  models: { state: 'ready' | 'partial' | 'off'; label: string; why: string } | null;
  command: string | null; // what it runs, without absolute paths
  cwd: string | null; // where: relative to the checkout (src/llmCouncil)
  pid: number | null;
  port: number | null;
  since: string | null;
  upMinutes: number | null;
  restarts: number;
  lastExit: { code: number | null; signal: string | null; at: string | null } | null;
  lastError: string | null;
  checkedAt: string | null;
  actions: { start: boolean; stop: boolean; restart: boolean };
  log: { lines: string[]; healthDropped: number; file: string | null; scanned: { lines: number; kb: number; whole: boolean } | null } | null;
}
export interface JobsView {
  builtAt: string | null;
  mode: { mode: ScheduleMode; reason: string } | null;
  lock: { held: boolean; pid: number | null; script: string | null; key: string | null; ours: boolean } | null;
  running: Running | null;
  queue: QueueItem[];
  // a run that got no data and is tried again later (jobs.js, 16 Nov 2026)
  retries: { key: string; name: string; attempt: number | null; of: number | null; at: string | null }[];
  // the Sunday controls on the DL360 (jobs.js, since 11 Nov 2026): their own run and queue; null when not set up
  remote: { configured: boolean; host: string | null; running: Running | null; queue: QueueItem[] } | null;
  jobs: JobLine[];
  runs: { kept: number | null; shown: number; ran: number; items: RunItem[] };
  // the lottery morning: one run a day over the games' jobs (system.js todayOf). run: from the first game's start,
  // its minutes all games together; games: each game's last run of the day (null: a day the one job made)
  today: {
    day: string | null; key: string; name: string | null; run: (RunShort & { end: string | null }) | null; running: boolean;
    runningJob: { key: string; name: string; start: string | null } | null;
    queued: { key: string; name: string }[];
    waiting: { key: string; name: string; attempt: number | null; of: number | null; at: string | null }[];
    games: { key: string; label: string; result: string | null; minutes: number | null; tries: number }[] | null;
    usual: Usual | null; nextAt: string | null;
  } | null;
  lastFailure: (RunShort & { name: string | null; note: string | null }) | null;
  services: ServiceLine[] | null;
  servicesError: string | null;
  errors: string[];
}
export interface LogWarning {
  sig: string;
  n: number;
  new: boolean | null; // null: no earlier run of the job in the log to compare with
  line: string | null; // its newest line
}
export interface RunLog {
  id: string;
  key: string;
  job: string;
  log: string | null;
  start: string | null;
  end: string | null;
  minutes: number | null;
  result: string; // 'ok' | 'exit N' | 'unknown' | 'running'
  note: string | null;
  sha: string | null; // the commit it ran at: the kept run's, or its start marker's
  inKeptRuns: boolean;
  running: boolean;
  warnings: LogWarning[];
  noiseFiltered: number | null;
  comparedWith: { runs: number; from: string | null; to: string | null } | null;
  lines: { shown: number; of: number | null; whole: boolean; readKb: number };
  tail: string[];
  error: string | null;
}

export interface AuditEntry {
  at: string | null;
  event: string;
  label: string;
  user: string | null;
  address: string | null;
  device: string | null; // "Chrome on Windows"
  detail: string | null;
}
export interface PersonLine {
  name: string;
  role: 'admin' | 'user';
  source: string; // 'environment' | 'users.json'
  created: string | null;
  passwordChangedAt: string | null;
  signIns: number | null;
  lastSignIn: { at: string | null; address: string | null; device: string | null; from: 'activity' | 'account' } | null;
}
export interface PeopleView {
  builtAt: string | null;
  auth: { enabled: boolean; writable: boolean; minPasswordLength: number; userName: string };
  tiles: {
    users: number;
    failed: number;
    lockouts: number; // an address and name whose failures reached the sign-in limit
    refusedWhileLocked: number; // sign-ins tried while locked (login.locked)
    newDeviceOrAddress: number;
    days: number;
    from: string | null;
    to: string | null;
    scanned: { events: number; oldest: string | null; all: boolean; complete: boolean };
  };
  users: PersonLine[];
  exceptions: { shown: number; of: number; compared: string; items: (AuditEntry & { kind: string })[] };
  activity: { shown: number; of: number | null; oldest: string | null; items: AuditEntry[] };
}
export interface AccountView {
  name: string;
  role: 'admin' | 'user';
  open: boolean;
  source: string; // 'open access' | 'environment' | 'users.json'
  created: string | null;
  passwordChangedAt: string | null;
  password: { canChange: boolean; why: string | null; minLength: number };
  lastSignIn: { at: string | null; address: string | null; device: string | null } | null;
  activity: { shown: number; max: number; items: AuditEntry[] };
}
export interface Note {
  id: string;
  date: string | null;
  level: 'major' | 'minor';
  audience: 'all' | 'admin';
  title: string;
  body: string[];
  link: { href: string; label: string } | null;
  seen: boolean | null; // null: open access, no account to record it against
}
export interface WhatsNewView {
  open: boolean;
  audience: 'admin' | 'all';
  unseen: number | null;
  of: number;
  pending: { kind: 'tour' | 'news'; ids: string[] } | null;
  tour: { done: boolean | null; title: string; intro: string; steps: { title: string; body: string }[] };
  items: Note[];
}

// --- Notifications for the administrator (GET /api/admin/notifications, notifications.js; 16 Nov 2026) ---------------
// What went wrong while nobody was looking, and what a check newly found: kept on the server, read per administrator.
export type AlertLevel = 'error' | 'warning' | 'info';
export interface Alert {
  id: string;
  at: number | null; // ms
  kind: string;
  level: AlertLevel;
  title: string;
  body: string[];
  link: { href: string; label: string } | null;
  read: boolean;
}
export interface AlertsView {
  unread: number;
  of: number;
  kept: number | null;
  items: Alert[];
}

export const MIN_PASSWORD = 8; // auth.js MIN_PASSWORD_LENGTH, when an answer does not name it

const runShortOf = (v: unknown): RunShort | null => {
  if (!has(v)) return null;
  const r = o(v);
  return { id: str(r.id), key: str(r.key), start: ostr(r.start), minutes: opt(r.minutes), result: str(r.result, 'unknown') };
};
const entryOf = (v: unknown): AuditEntry => {
  const e = o(v);
  return { at: ostr(e.at), event: str(e.event), label: str(e.label, str(e.event)), user: ostr(e.user), address: ostr(e.address), device: ostr(e.device), detail: ostr(e.detail) };
};
const signInOf = (v: unknown) => {
  if (!has(v)) return null;
  const s = o(v);
  return { at: ostr(s.at), address: ostr(s.address), device: ostr(s.device) };
};
const MODES: ScheduleMode[] = ['on', 'dry', 'off'];
const RUN_KINDS: RunKind[] = ['run', 'dry', 'blocked'];

function normJobs(raw: unknown): JobsView {
  const r = o(raw);
  const m = o(r.mode);
  const lock = o(r.lock);
  const runningOf = (v: unknown): Running | null => {
    if (!has(v)) return null;
    const c = o(v);
    return {
      id: str(c.id), runId: str(c.runId), key: str(c.key), name: str(c.name, str(c.key)), reason: ostr(c.reason), start: ostr(c.start),
      minutes: opt(c.minutes), pid: opt(c.pid), sha: ostr(c.sha), usual: usualOf(c.usual), vsMedian: opt(c.vsMedian),
      overUsual: typeof c.overUsual === 'boolean' ? c.overUsual : null, log: strs(c.log),
    };
  };
  const queueOf = (v: unknown): QueueItem[] =>
    arr(v as unknown[]).filter(has).map((x) => {
      const q = o(x);
      return { key: str(q.key), name: str(q.name, str(q.key)), reason: ostr(q.reason), queuedAt: ostr(q.queuedAt), waitedMinutes: opt(q.waitedMinutes), manual: bool(q.manual) };
    });
  const far = o(r.remote);
  const runs = o(r.runs);
  const today = o(r.today);
  const fail = o(r.lastFailure);
  return {
    builtAt: ostr(r.builtAt),
    mode: has(r.mode) ? { mode: MODES.includes(m.mode as ScheduleMode) ? (m.mode as ScheduleMode) : 'dry', reason: str(m.reason) } : null,
    lock: has(r.lock) ? { held: bool(lock.held), pid: opt(lock.pid), script: ostr(lock.script), key: ostr(lock.key), ours: bool(lock.ours) } : null,
    running: runningOf(r.running),
    queue: queueOf(r.queue),
    retries: arr(r.retries as unknown[]).filter(has).map((x) => {
      const t = o(x);
      return { key: str(t.key), name: str(t.name, str(t.key)), attempt: opt(t.attempt), of: opt(t.of), at: ostr(t.at) };
    }),
    remote: has(r.remote) ? { configured: bool(far.configured), host: ostr(far.host), running: runningOf(far.running), queue: queueOf(far.queue) } : null,
    jobs: arr(r.jobs as unknown[]).filter(has).map((x) => {
      const j = o(x);
      return {
        key: str(j.key), name: str(j.name, str(j.key)), description: str(j.description), command: str(j.command), log: ostr(j.log), plan: ostr(j.plan), daily: bool(j.daily), group: ostr(j.group), game: ostr(j.game),
        nextAt: ostr(j.nextAt), trigger: ostr(j.trigger), monthly: has(j.monthly) ? { since: ostr(o(j.monthly).since) } : null,
        everyWeeks: has(j.everyWeeks) ? { weeks: num(o(j.everyWeeks).weeks, 0), since: ostr(o(j.everyWeeks).since) } : null, dueDay: ostr(j.dueDay), dueAfter: ostr(j.dueAfter), usual: usualOf(j.usual), last: runShortOf(j.last), canRun: bool(j.canRun), refusal: ostr(j.refusal),
      };
    }),
    runs: {
      kept: opt(runs.kept), shown: num(runs.shown, 0), ran: num(runs.ran, 0),
      items: arr(runs.items as unknown[]).filter(has).map((x) => {
        const h = o(x);
        const w = o(h.warnings);
        const kind = RUN_KINDS.includes(h.kind as RunKind) ? (h.kind as RunKind) : 'run';
        return {
          id: str(h.id), key: str(h.key), name: str(h.name, str(h.key)), kind, start: ostr(h.start), end: ostr(h.end), minutes: opt(h.minutes),
          result: str(h.result, 'unknown'), note: ostr(h.note), reason: ostr(h.reason), usual: usualOf(h.usual),
          overUsual: typeof h.overUsual === 'boolean' ? h.overUsual : null, vsMedian: opt(h.vsMedian),
          warnings: has(h.warnings) ? { signatures: num(w.signatures, 0), new: num(w.new, 0) } : null,
          sliceGone: kind === 'run' && 'warnings' in h && h.warnings === null,
          sha: ostr(h.sha),
          worker: ostr(h.worker),
        };
      }),
    },
    today: has(r.today)
      ? {
          day: ostr(today.day), key: str(today.key, 'predictor'), name: ostr(today.name),
          run: has(today.run) ? { ...(runShortOf(today.run) as RunShort), end: ostr(o(today.run).end) } : null, running: bool(today.running),
          runningJob: has(today.runningJob) ? { key: str(o(today.runningJob).key), name: str(o(today.runningJob).name, str(o(today.runningJob).key)), start: ostr(o(today.runningJob).start) } : null,
          queued: arr(today.queued as unknown[]).filter(has).map((x) => ({ key: str(o(x).key), name: str(o(x).name, str(o(x).key)) })),
          waiting: arr(today.waiting as unknown[]).filter(has).map((x) => ({ key: str(o(x).key), name: str(o(x).name, str(o(x).key)), attempt: opt(o(x).attempt), of: opt(o(x).of), at: ostr(o(x).at) })),
          games: Array.isArray(today.games)
            ? today.games.filter(has).map((x) => ({ key: str(o(x).key), label: str(o(x).label, str(o(x).key)), result: ostr(o(x).result), minutes: opt(o(x).minutes), tries: num(o(x).tries, 0) }))
            : null,
          usual: usualOf(today.usual), nextAt: ostr(today.nextAt),
        }
      : null,
    lastFailure: has(r.lastFailure) ? { ...(runShortOf(r.lastFailure) as RunShort), name: ostr(fail.name), note: ostr(fail.note) } : null,
    services: Array.isArray(r.services)
      ? r.services.filter(has).map((x) => {
          const s = o(x);
          const e = o(s.lastExit);
          const a = o(s.actions);
          const l = o(s.log);
          const sc = o(l.scanned);
          return {
            key: str(s.key), name: str(s.name, str(s.key)), description: str(s.description), status: str(s.status, 'unknown'), healthy: bool(s.healthy), summary: ostr(s.summary),
            models: ((m) => (['ready', 'partial', 'off'].includes(str(m.state)) && str(m.label)
              ? { state: str(m.state) as 'ready' | 'partial' | 'off', label: str(m.label), why: str(m.why) } : null))(o(s.models)),
            command: ostr(s.command), cwd: ostr(s.cwd),
            pid: opt(s.pid), port: opt(s.port), since: ostr(s.since), upMinutes: opt(s.upMinutes), restarts: num(s.restarts, 0),
            lastExit: has(s.lastExit) ? { code: opt(e.code), signal: ostr(e.signal), at: ostr(e.at) } : null,
            lastError: ostr(s.lastError), checkedAt: ostr(s.checkedAt),
            actions: { start: bool(a.start), stop: bool(a.stop), restart: bool(a.restart) },
            log: has(s.log)
              ? { lines: strs(l.lines), healthDropped: num(l.healthDropped, 0), file: ostr(l.file), scanned: has(l.scanned) ? { lines: num(sc.lines, 0), kb: num(sc.kb, 0), whole: bool(sc.whole) } : null }
              : null,
          };
        })
      : null,
    servicesError: ostr(r.servicesError),
    errors: strs(r.errors),
  };
}

function normRunLog(raw: unknown, id: string): RunLog {
  const r = o(raw);
  const l = o(r.lines);
  const c = o(r.comparedWith);
  return {
    id: str(r.id, id), key: str(r.key), job: str(r.job, str(r.key)), log: ostr(r.log), start: ostr(r.start), end: ostr(r.end), minutes: opt(r.minutes),
    result: str(r.result, 'unknown'), note: ostr(r.note), sha: ostr(r.sha), inKeptRuns: bool(r.inKeptRuns), running: bool(r.running),
    warnings: arr(r.warnings as unknown[]).filter(has).map((x) => {
      const w = o(x);
      return { sig: str(w.sig), n: num(w.n, 0), new: typeof w.new === 'boolean' ? w.new : null, line: ostr(w.line) };
    }),
    noiseFiltered: opt(r.noiseFiltered),
    comparedWith: has(r.comparedWith) ? { runs: num(c.runs, 0), from: ostr(c.from), to: ostr(c.to) } : null,
    lines: { shown: num(l.shown, 0), of: opt(l.of), whole: bool(l.whole), readKb: num(l.readKb, 0) },
    tail: strs(r.tail),
    error: ostr(r.error),
  };
}

function normPeople(raw: unknown): PeopleView {
  const r = o(raw);
  const a = o(r.auth);
  const t = o(r.tiles);
  const sc = o(t.scanned);
  const ex = o(r.exceptions);
  const ac = o(r.activity);
  return {
    builtAt: ostr(r.builtAt),
    auth: { enabled: bool(a.enabled), writable: bool(a.writable), minPasswordLength: num(a.minPasswordLength, MIN_PASSWORD), userName: str(a.userName, '3-32 letters, digits, dots, underscores or dashes') },
    tiles: {
      users: num(t.users, 0), failed: num(t.failed, 0), lockouts: num(t.lockouts, 0), refusedWhileLocked: num(t.refusedWhileLocked, 0),
      newDeviceOrAddress: num(t.newDeviceOrAddress, 0), days: num(t.days, 7),
      from: ostr(t.from), to: ostr(t.to), scanned: { events: num(sc.events, 0), oldest: ostr(sc.oldest), all: bool(sc.all), complete: bool(sc.complete) },
    },
    users: arr(r.users as unknown[]).filter(has).map((x) => {
      const u = o(x);
      const s = o(u.lastSignIn);
      return {
        name: str(u.name), role: u.role === 'admin' ? 'admin' : 'user', source: str(u.source), created: ostr(u.created), passwordChangedAt: ostr(u.passwordChangedAt),
        signIns: opt(u.signIns), lastSignIn: has(u.lastSignIn) ? { ...(signInOf(u.lastSignIn) as { at: string | null; address: string | null; device: string | null }), from: s.from === 'account' ? 'account' : 'activity' } : null,
      };
    }),
    exceptions: { shown: num(ex.shown, 0), of: num(ex.of, 0), compared: str(ex.compared), items: arr(ex.items as unknown[]).filter(has).map((x) => ({ ...entryOf(x), kind: str(o(x).kind) })) },
    activity: { shown: num(ac.shown, 0), of: opt(ac.of), oldest: ostr(ac.oldest), items: arr(ac.items as unknown[]).filter(has).map(entryOf) },
  };
}

function normAccount(raw: unknown): AccountView {
  const r = o(raw);
  const p = o(r.password);
  const ac = o(r.activity);
  return {
    name: str(r.name), role: r.role === 'admin' ? 'admin' : 'user', open: bool(r.open), source: str(r.source), created: ostr(r.created), passwordChangedAt: ostr(r.passwordChangedAt),
    password: { canChange: bool(p.canChange), why: ostr(p.why), minLength: num(p.minLength, MIN_PASSWORD) },
    lastSignIn: signInOf(r.lastSignIn),
    activity: { shown: num(ac.shown, 0), max: num(ac.max, 15), items: arr(ac.items as unknown[]).filter(has).map(entryOf) },
  };
}

function normWhatsNew(raw: unknown): WhatsNewView {
  const r = o(raw);
  const t = o(r.tour);
  const p = o(r.pending);
  return {
    open: bool(r.open), audience: r.audience === 'admin' ? 'admin' : 'all', unseen: opt(r.unseen), of: num(r.of, 0),
    pending: has(r.pending) ? { kind: p.kind === 'tour' ? 'tour' : 'news', ids: strs(p.ids) } : null,
    tour: {
      done: typeof t.done === 'boolean' ? t.done : null, title: str(t.title, 'Welcome'), intro: str(t.intro),
      steps: arr(t.steps as unknown[]).filter(has).map((x) => ({ title: str(o(x).title), body: str(o(x).body) })),
    },
    items: arr(r.items as unknown[]).filter(has).map((x) => {
      const n = o(x);
      const l = o(n.link);
      return {
        id: str(n.id), date: ostr(n.date), level: n.level === 'major' ? 'major' : 'minor', audience: n.audience === 'admin' ? 'admin' : 'all', title: str(n.title), body: strs(n.body),
        link: has(n.link) && typeof l.href === 'string' ? { href: l.href, label: str(l.label, l.href) } : null, seen: typeof n.seen === 'boolean' ? n.seen : null,
      };
    }),
  };
}

function normAlerts(raw: unknown): AlertsView {
  const r = o(raw);
  const items = arr(r.items as unknown[]).filter(has).map((x): Alert => {
    const n = o(x);
    const l = o(n.link);
    return {
      id: str(n.id), at: opt(n.at), kind: str(n.kind, 'note'), level: n.level === 'error' ? 'error' : n.level === 'info' ? 'info' : 'warning', title: str(n.title), body: strs(n.body),
      link: has(n.link) && typeof l.href === 'string' ? { href: l.href, label: str(l.label, 'Open') } : null, read: bool(n.read),
    };
  });
  return { unread: items.filter((n) => !n.read).length, of: num(r.of, items.length), kept: opt(r.kept), items };
}
export const getAdminNotifications = async (): Promise<AlertsView> => normAlerts(await getJson<unknown>('/api/admin/notifications'));

export const getAdminJobs = async (): Promise<JobsView> => normJobs(await getJson<unknown>('/api/admin/jobs'));
export const getAdminRunLog = async (id: string): Promise<RunLog> => normRunLog(await getJson<unknown>(`/api/admin/jobs/run/${encodeURIComponent(id)}/log`), id);
export const getAdminPeople = async (all: boolean): Promise<PeopleView> => normPeople(await getJson<unknown>(`/api/admin/people${all ? '?limit=all' : ''}`));
export const getAccount = async (): Promise<AccountView> => normAccount(await getJson<unknown>('/api/account'));
export const getWhatsNew = async (): Promise<WhatsNewView> => normWhatsNew(await getJson<unknown>('/api/whats-new'));

// The actions' addresses (system.js), named once.
export const ACTIONS = {
  run: '/api/admin/jobs/run', // {key}
  cancel: '/api/admin/jobs/cancel', // {key}
  stop: '/api/admin/jobs/stop', // {runId}
  service: (name: string, action: 'start' | 'stop' | 'restart') => `/api/admin/services/${encodeURIComponent(name)}/${action}`,
  addUser: '/api/admin/people/add', // {username, password}
  setPassword: '/api/admin/people/password', // {username, password}
  deleteUser: '/api/admin/people/delete', // {username}
  ownPassword: '/api/account/password', // {current, password, confirm} -> csrf: the new session's token
  seen: '/api/whats-new/seen', // {ids?, all?, tour?}
  replay: '/api/whats-new/replay',
  notificationsRead: '/api/admin/notifications/read', // {ids} or {all: true}
};

// --- Admin › Parameters (GET /api/admin/parameters/:game, params.js) -------------------------------------------------
// One game's bestParams_<game>.json, one card per model. A value is whatever the file holds (number, string, boolean,
// list or object); a switch or shared setting the file does not have is "not set" (set false), and the model runs on
// its code default.
export type ParamValue = unknown;
export type ParamOverride = { value: ParamValue; by: string | null; at: string | null; note: string | null };
export type ParamKind = 'bool' | 'int' | 'float' | 'string' | null;
// unset: a setting the code has a default for and the file does not hold (the validation share); value is that default
export type ParamLine = { key: string; value: ParamValue; read: boolean; note: string | null; override: ParamOverride | null; editable: boolean; type: ParamKind; unset?: boolean };
export type ParamSwitch = { key: string; value: ParamValue; set: boolean; override: ParamOverride | null; editable: boolean };
export type ParamGate = { row: string; date: string | null; tuner: string | null; decision: string | null; reason: string | null;
  windowDays: number | null; runTrials: number | null; studyTrials: number | null; trial: number | null };
export type ParamCard = {
  id: string; title: string; group: string; rows: string[]; switches: ParamSwitch[]; params: ParamLine[]; stored: number;
  gates: ParamGate[]; scores: { row: string; score: number }[];
  variants: { sampled: { row: string; temperature: ParamValue; set: boolean; key: string; override: ParamOverride | null }[]; sampledWhy: string | null; memorise: { state: 'on' | 'off' | 'none'; why: string } };
  retrain: { row: string; asked: string; pending: boolean }[]; manual: number; deepLearning: boolean;
  backtest: string[]; // the card's rows a backtest can be started for
  backtestLimits: Record<string, BacktestLimits>; // their draw limits (deep-learning rows: on the GPU worker)
};
export type ParametersView = {
  game: string; group: string; builtAt: string | null;
  file: { name: string; exists: boolean; modified: string | null; keys: number };
  shared: { key: string; value: ParamValue; set: boolean; note: string; override: ParamOverride | null; editable: boolean; type: ParamKind; retrains: string[] }[];
  groups: { label: string; cards: ParamCard[] }[];
  empty: string[];
  unread: { key: string; value: ParamValue; note: string }[];
  unassigned: { key: string; value: ParamValue; note: string | null }[];
  variants: { sampled: boolean; memorise: boolean };
  // unread (23 Dec 2026): set when the key is one its rows store without reading - the manual value has no effect
  overrides: (ParamOverride & { key: string; tuned: ParamValue; rows: string[]; orphan: boolean; unread: string | null; retrains: string[] })[];
  nextRun: string;
};
export const getAdminParameters = async (game: string): Promise<ParametersView> =>
  normParameters(await getJson<unknown>(`/api/admin/parameters/${encodeURIComponent(game)}`), game);
function normParameters(raw: unknown, game: string): ParametersView {
  const r = o(raw);
  const f = o(r.file);
  const objs = (v: unknown): Raw[] => arr(v as unknown[]).filter((x) => x && typeof x === 'object').map(o);
  const ov = (v: unknown): ParamOverride | null => {
    if (!has(v)) return null;
    const x = o(v);
    return { value: x.value, by: ostr(x.by), at: ostr(x.at), note: ostr(x.note) };
  };
  const kind = (v: unknown): ParamKind => (v === 'bool' || v === 'int' || v === 'float' || v === 'string' ? v : null);
  return {
    game: str(r.game, game), group: str(r.group), builtAt: ostr(r.builtAt),
    file: { name: str(f.name, `bestParams_${game}.json`), exists: bool(f.exists), modified: ostr(f.modified), keys: num(f.keys, 0) },
    shared: objs(r.shared).map((s) => ({ key: str(s.key), value: s.value, set: bool(s.set), note: str(s.note), override: ov(s.override), editable: bool(s.editable), type: kind(s.type), retrains: strs(s.retrains) })),
    groups: objs(r.groups).map((g) => ({
      label: str(g.label),
      cards: objs(g.cards).map((c) => {
        const v = o(c.variants);
        const m = o(v.memorise);
        return {
          id: str(c.id), title: str(c.title), group: str(c.group), rows: strs(c.rows), stored: num(c.stored, 0),
          switches: objs(c.switches).map((s) => ({ key: str(s.key), value: s.value, set: bool(s.set), override: ov(s.override), editable: bool(s.editable) })),
          params: objs(c.params).map((p) => ({ key: str(p.key), value: p.value, read: p.read !== false, note: ostr(p.note), override: ov(p.override), editable: bool(p.editable), type: kind(p.type), ...(p.unset === true ? { unset: true } : {}) })),
          gates: objs(c.gates).map((x) => ({ row: str(x.row), date: ostr(x.date), tuner: ostr(x.tuner), decision: ostr(x.decision), reason: ostr(x.reason),
            windowDays: opt(x.windowDays), runTrials: opt(x.runTrials), studyTrials: opt(x.studyTrials), trial: opt(x.trial) })),
          scores: objs(c.scores).filter((x) => opt(x.score) !== null).map((x) => ({ row: str(x.row), score: num(x.score, 0) })),
          variants: {
            sampled: objs(v.sampled).map((x) => ({ row: str(x.row), temperature: x.temperature, set: bool(x.set), key: str(x.key), override: ov(x.override) })), sampledWhy: ostr(v.sampledWhy),
            memorise: { state: m.state === 'on' || m.state === 'off' ? m.state : 'none', why: str(m.why) },
          },
          retrain: objs(c.retrain).map((x) => ({ row: str(x.row), asked: str(x.asked), pending: bool(x.pending) })), manual: num(c.manual, 0), deepLearning: bool(c.deepLearning), backtest: strs(c.backtest), backtestLimits: limitsOf(c.backtestLimits),
        };
      }),
    })),
    empty: strs(r.empty),
    unread: objs(r.unread).map((x) => ({ key: str(x.key), value: x.value, note: str(x.note) })),
    unassigned: objs(r.unassigned).map((x) => ({ key: str(x.key), value: x.value, note: ostr(x.note) })),
    variants: { sampled: bool(o(r.variants).sampled), memorise: bool(o(r.variants).memorise) },
    overrides: objs(r.overrides).map((x) => ({ key: str(x.key), value: x.value, by: ostr(x.by), at: ostr(x.at), note: ostr(x.note), tuned: x.tuned, rows: strs(x.rows), orphan: bool(x.orphan), unread: ostr(x.unread), retrains: strs(x.retrains) })),
    nextRun: str(r.nextRun, 'the next run'),
  };
}

// --- Admin › Backtests (GET /api/admin/backtests[/:id], backtests.js; RunBacktest.py writes progress and result) -------
export type BacktestStatus = 'queued' | 'running' | 'done' | 'failed' | 'out of time' | 'stopped' | 'cancelled' | 'ended';
// sameTicket: a deep-learning draw's share of validation windows that got the most common ticket. A deep-learning draw
// since 17 Dec 2026 (src/BacktestBook.py): the ticket its retrain made for it and the drawn main numbers, hits = the
// numbers matched of `numbers` played, profit in euro where the game pays; empty on an older record
export type BacktestDay = {
  date: string | null; hits: number | null; profit: number | null; excess: number | null; verdict: string | null; sameTicket: number | null;
  numbers: number | null; ticket: number[]; result: number[];
};
export type BacktestWhere = 'gpu' | 'cpu' | 'server';
export type BacktestLimits = { daysDefault: number; daysMax: number; gpu: boolean; where: BacktestWhere };
const whereOf = (v: unknown): BacktestWhere => (v === 'gpu' || v === 'cpu' ? v : 'server');
function limitsOf(v: unknown): Record<string, BacktestLimits> {
  return Object.fromEntries(
    Object.entries(o(v)).map(([k, x]) => [k, { daysDefault: num(o(x).daysDefault, 90), daysMax: num(o(x).daysMax, 1000), gpu: bool(o(x).gpu), where: whereOf(o(x).where) }]),
  );
}
// The tickets of a try and of its reference on the same draws (backtests.js bookOf): the totals in euro of profit or
// in numbers matched, their difference per draw (null on records without a figure per draw), the numbers matched of
// the numbers played on each side
export type BacktestBook = {
  unit: 'eur' | 'hits'; mine: number; theirs: number; draws: number; diff: { mean: number; se: number | null; n: number } | null;
  matched: { mine: number; mineOf: number; theirs: number; theirsOf: number } | null;
};
export type BacktestReference = {
  id: string; status: string; comparable: boolean; why: string | null; score: number | null; tuning: Record<string, unknown>;
  diff: { mean: number; se: number | null; n: number } | null; book: BacktestBook | null; days: BacktestDay[];
};
// Run again (18 Dec 2026, backtests.js): a deep-learning backtest retrains from a random start, so a finished one can
// be repeated on the same draws with the same values. A run and its repeats are a group; the group's head carries it.
// A figure over the runs that count: se is between runs (null below two runs)
export type BacktestSpread = { n: number; mean: number; se: number | null; lowest: number; highest: number };
// One figure of the try against the served values, pooled over both sides' runs: difference = the try's mean minus the
// reference's (above 0: the try is higher), bar = what it has to clear (t * se), clears = whether it does. df: the
// Welch-Satterthwaite degrees of freedom of the two sides' own spreads, floored to a whole number of at least 1
// (18 Dec 2026; not nTry + nRef - 2). se is null unless both sides have two runs or more; df, t, bar and clears are
// null as well when neither side has any spread (se 0: 'no spread between the runs'). note is the line that says
// which case holds (null for 'spread').
// verdict: the words where a verdict stands, for a difference that has a bar (null without one - the note says why):
// 'above its bar', 'below its bar: not shown' (never "no difference": not shown is not proof of none), or 'too few
// runs to tell' with fewer than 3 runs on a side. The pages show it as it is; only 'above its bar' marks a change.
export type BacktestPooledKind = 'spread' | 'one run a side' | 'one reference run' | 'one try run' | 'no spread between the runs';
export type BacktestVerdict = 'above its bar' | 'below its bar: not shown' | 'too few runs to tell';
export type BacktestPooled = {
  difference: number; se: number | null; nTry: number; nRef: number; df: number | null; t: number | null; bar: number | null; clears: boolean | null;
  verdict: BacktestVerdict | null; kind: BacktestPooledKind; note: string | null; try: BacktestSpread; reference: BacktestSpread;
};
// One run of a group (the full view): counted = it is in the figures; reason = why not (its status while it is not
// done, 'no result', 'other draws', 'other values', 'other data'); tickets = the run's total in the group's unit; tuning = the variety keys
export type BacktestGroupRun = {
  id: string; status: BacktestStatus; requestedAt: string | null; startedAt: string | null; seconds: number | null; counted: boolean; reason: string | null; error: string | null;
  score: number | null; tickets: number | null; matched: number | null; matchedOf: number | null; tuning: Record<string, unknown>;
};
export type BacktestFigures<T> = { score: T | null; tickets: T | null; matched: T | null };
export type BacktestGroup = {
  first: string; head: string; draws: number; through: string | null;
  counts: { runs: number; done: number; counted: number; queued: number; running: number; leftOut: number };
  unit: 'eur' | 'hits'; // of figures.tickets: euro of profit, or numbers matched
  figures: BacktestFigures<BacktestSpread>;
  // null: not a try. why: no reference run can be used (yet), or 'the runs of the two sides hold no figure in common'
  // (runs on both sides, none of the three figures held by both); figures is then null
  comparison: {
    reference: string | null; head: string | null; why: string | null; unit: 'eur' | 'hits' | null; runs: { try: number; reference: number };
    figures: BacktestFigures<BacktestPooled> | null;
    noFingerprint: boolean; // the served values' side, when it holds a repeat (see the group's)
  } | null;
  // 20 Dec 2026: the group's first run holds no fingerprint of its data (a record from before 18 Dec 2026), so its
  // repeats are not known to have read the first run's data - the server's word, the pages derive nothing
  noFingerprint: boolean;
  runs: BacktestGroupRun[]; // GET /:id only; empty in the list
};
// POST /api/admin/backtests/start, Run again: the body and the answer. repeats 1 to 5; withReference false repeats no
// reference run (left out: repeated when the reference group holds a finished run that can be used - the group's
// oldest, whichever run of the group was clicked; the answer's message says what the runs are read against)
export const BACKTEST_START = '/api/admin/backtests/start';
export const BACKTEST_REPEATS_MAX = 5;
export type BacktestRerunBody = { rerunOf: string; repeats: number; withReference?: boolean };
export type BacktestRerunDone = Done & { id: string; ids: string[]; references: string[]; rerunOf: string; through: string; repeats: number; estimateSeconds: number | null };
export const backtestRerunBody = (id: string, repeats = 1, withReference?: boolean): BacktestRerunBody => ({
  rerunOf: id, repeats, ...(withReference === undefined ? {} : { withReference }),
});
export const rerunAdminBacktest = (csrf: string, id: string, repeats = 1, withReference?: boolean): Promise<BacktestRerunDone> =>
  postJson<BacktestRerunDone>(BACKTEST_START, csrf, backtestRerunBody(id, repeats, withReference));
export type Backtest = {
  id: string; game: string; row: string; days: number; values: 'served' | 'tuned'; by: string; requestedAt: string | null; worker: BacktestWhere; phase: string | null;
  status: BacktestStatus; place: number | null; runId: string | null; startedAt: string | null; finishedAt: string | null; seconds: number | null;
  error: string | null; progress: { done: number; total: number; seconds: number; eta: number | null } | null;
  manual: { key: string; value: ParamValue; tuned: ParamValue }[];
  // try settings (1 Dec 2026): the values this backtest tried over the served ones; served afterwards on request
  tried: { key: string; value: ParamValue; served: ParamValue }[]; servedAt: string | null; servedBy: string | null;
  // the reference of a deep-learning try (12 Dec 2026): the served values' backtest of the same draws. diff: the try's
  // score minus the reference's per draw (above 0 = the try is better); referenceFor: this run is a try's reference
  reference: BacktestReference | null; referenceFor: string | null;
  // a try proposed by a language model (13 Dec 2026): the proposal's reason
  note: string | null; guided: boolean;
  // Run again (18 Dec 2026). rerunOf: the first run of the group this run repeats (null: not a repeat); groupHead:
  // the id the list folds this run under (its own without a group); through: the newest draw a repeat may see;
  // group: on the head only, null without a repeat
  rerunOf: string | null; groupHead: string; through: string | null; group: BacktestGroup | null;
  // 20 Dec 2026: on a run that can be run again - its repeats, or those of the served values it would queue, have no
  // first run's fingerprint to be checked against
  noFingerprint: boolean;
  // 20 Dec 2026: noFingerprint is about the served values' side alone (the run's own side has a fingerprint to hand on)
  noFingerprintServedOnly: boolean;
  result: {
    score: number | null; tuning: Record<string, unknown>; lockboxWithheld: number; dayCount: number; fromDefault: string[];
    // the newest draw the run walked (deep-learning records since 18 Dec 2026): what a repeat is pinned on
    through: string | null;
    // what a deep-learning backtest's tuning.hits counts: euro of profit (keno, pick3, Joker+) or matching numbers
    hitsUnit: 'eur' | 'hits';
    // aim: the deep-learning gate's (variety is another score than a backtest's); null for the other gates
    // sameFit: a boosting gate that shared its fits and read its ticket as this backtest did (28 Dec 2026)
    gate: { date: string | null; windowDays: number | null; incumbent: number | null; default: number | null; decision: string | null; aim: string | null; sameFit: boolean } | null;
    // a boosting backtest: how many draws share one fit (null: another row, or a record from before 28 Dec 2026)
    refitEvery: number | null;
    days: BacktestDay[]; values: Record<string, ParamValue>; worker: string | null; triedUnused: string[];
  } | null;
};
export type BacktestList = {
  backtests: Backtest[]; rows: Record<string, string[]>; limits: Record<string, BacktestLimits>; daysDefault: number; daysMax: number;
  scheduler: { budget: number; nextSlotSeconds: number; running: string | null; queued: number } | null;
  gpu: { configured: boolean; host: string | null; running: string | null; queued: number };
  cpu: { configured: boolean; host: string | null; running: string | null; queued: number };
};
const BT_STATUS: BacktestStatus[] = ['queued', 'running', 'done', 'failed', 'out of time', 'stopped', 'cancelled', 'ended'];
function normBacktest(v: unknown): Backtest {
  const b = o(v);
  const p = has(b.progress) ? o(b.progress) : null;
  const r = has(b.result) ? o(b.result) : null;
  const g = r && has(r.gate) ? o(r.gate) : null;
  const f = has(b.reference) ? o(b.reference) : null;
  const dayOf = (x: unknown): BacktestDay => ({
    date: ostr(o(x).date), hits: opt(o(x).hits), profit: opt(o(x).profit), excess: opt(o(x).excess), verdict: ostr(o(x).verdict), sameTicket: opt(o(x).sameTicket),
    numbers: opt(o(x).numbers), ticket: nums(o(x).ticket), result: nums(o(x).result),
  });
  const diffOf = (x: unknown) => (has(x) && opt(o(x).mean) !== null ? { mean: num(o(x).mean, 0), se: opt(o(x).se), n: num(o(x).n, 0) } : null);
  const k = f && has(f.book) && opt(o(f.book).mine) !== null && opt(o(f.book).theirs) !== null ? o(f.book) : null;
  // Run again: the group on its head
  const status = (x: unknown): BacktestStatus => (BT_STATUS.includes(x as BacktestStatus) ? (x as BacktestStatus) : 'ended');
  const unitOf = (x: unknown): 'eur' | 'hits' => (x === 'eur' ? 'eur' : 'hits');
  const spreadOf = (x: unknown): BacktestSpread | null =>
    has(x) && opt(o(x).mean) !== null ? { n: num(o(x).n, 0), mean: num(o(x).mean, 0), se: opt(o(x).se), lowest: num(o(x).lowest, 0), highest: num(o(x).highest, 0) } : null;
  const pooledOf = (x: unknown): BacktestPooled | null => {
    const c = o(x);
    const a = spreadOf(c.try);
    const z = spreadOf(c.reference);
    if (!a || !z || opt(c.difference) === null) return null;
    const kind: BacktestPooledKind =
      c.kind === 'one run a side' || c.kind === 'one reference run' || c.kind === 'one try run' || c.kind === 'no spread between the runs' ? c.kind : 'spread';
    // the words as the server gives them; an answer without them (or without a bar) has no verdict
    const bar = opt(c.bar);
    const verdict: BacktestVerdict | null =
      bar !== null && (c.verdict === 'above its bar' || c.verdict === 'below its bar: not shown' || c.verdict === 'too few runs to tell') ? c.verdict : null;
    return {
      difference: num(c.difference, 0), se: opt(c.se), nTry: num(c.nTry, a.n), nRef: num(c.nRef, z.n), df: opt(c.df), t: opt(c.t), bar,
      clears: typeof c.clears === 'boolean' ? c.clears : null, verdict, kind, note: ostr(c.note), try: a, reference: z,
    };
  };
  const u = has(b.group) ? o(b.group) : null;
  const uc = u && has(u.comparison) ? o(u.comparison) : null;
  const group: BacktestGroup | null = u
    ? {
        first: str(u.first), head: str(u.head), draws: num(u.draws, 0), through: ostr(u.through),
        counts: {
          runs: num(o(u.counts).runs, 0), done: num(o(u.counts).done, 0), counted: num(o(u.counts).counted, 0), queued: num(o(u.counts).queued, 0),
          running: num(o(u.counts).running, 0), leftOut: num(o(u.counts).leftOut, 0),
        },
        unit: unitOf(u.unit),
        figures: { score: spreadOf(o(u.figures).score), tickets: spreadOf(o(u.figures).tickets), matched: spreadOf(o(u.figures).matched) },
        comparison: uc
          ? {
              reference: ostr(uc.reference), head: ostr(uc.head), why: ostr(uc.why), unit: uc.unit === 'eur' || uc.unit === 'hits' ? uc.unit : null,
              runs: { try: num(o(uc.runs).try, 0), reference: num(o(uc.runs).reference, 0) },
              figures: has(uc.figures) ? { score: pooledOf(o(uc.figures).score), tickets: pooledOf(o(uc.figures).tickets), matched: pooledOf(o(uc.figures).matched) } : null,
              noFingerprint: uc.noFingerprint === true,
            }
          : null,
        noFingerprint: u.noFingerprint === true,
        runs: arr(u.runs as unknown[]).filter(has).map((x) => ({
          id: str(o(x).id), status: status(o(x).status), requestedAt: ostr(o(x).requestedAt), startedAt: ostr(o(x).startedAt), seconds: opt(o(x).seconds),
          counted: bool(o(x).counted), reason: ostr(o(x).reason), error: ostr(o(x).error), score: opt(o(x).score), tickets: opt(o(x).tickets), matched: opt(o(x).matched),
          matchedOf: opt(o(x).matchedOf), tuning: o(o(x).tuning),
        })),
      }
    : null;
  const km = k && has(k.matched) && num(o(k.matched).mineOf, 0) > 0 && num(o(k.matched).theirsOf, 0) > 0 ? o(k.matched) : null;
  return {
    id: str(b.id), game: str(b.game), row: str(b.row), days: num(b.days, 0), values: b.values === 'tuned' ? 'tuned' : 'served', by: str(b.by), worker: whereOf(b.worker), phase: ostr(b.phase),
    requestedAt: ostr(b.requestedAt), status: BT_STATUS.includes(b.status as BacktestStatus) ? (b.status as BacktestStatus) : 'ended',
    place: opt(b.place), runId: ostr(b.runId), startedAt: ostr(b.startedAt), finishedAt: ostr(b.finishedAt), seconds: opt(b.seconds), error: ostr(b.error),
    progress: p ? { done: num(p.done, 0), total: num(p.total, 0), seconds: num(p.seconds, 0), eta: opt(p.eta) } : null,
    manual: arr(b.manual as unknown[]).filter(has).map((x) => ({ key: str(o(x).key), value: o(x).value, tuned: o(x).tuned })),
    // queued: the request's table {key: value}; once running: the script's lines with what was served instead
    tried: Array.isArray(b.tried)
      ? arr(b.tried as unknown[]).filter(has).map((x) => ({ key: str(o(x).key), value: o(x).value, served: o(x).served }))
      : Object.entries(o(b.tried)).map(([key, value]) => ({ key, value, served: undefined })),
    servedAt: ostr(b.servedAt), servedBy: ostr(b.servedBy), referenceFor: ostr(b.referenceFor), note: ostr(b.note), guided: bool(b.guided),
    rerunOf: ostr(b.rerunOf), groupHead: str(b.groupHead, str(b.id)), through: ostr(b.through), group, noFingerprint: b.noFingerprint === true,
    noFingerprintServedOnly: b.noFingerprintServedOnly === true,
    reference: f
      ? {
          id: str(f.id), status: str(f.status), comparable: bool(f.comparable), why: ostr(f.why), score: opt(f.score), tuning: o(f.tuning),
          diff: diffOf(f.diff),
          book: k
            ? {
                unit: k.unit === 'eur' ? 'eur' : 'hits', mine: num(k.mine, 0), theirs: num(k.theirs, 0), draws: num(k.draws, 0), diff: diffOf(k.diff),
                matched: km ? { mine: num(km.mine, 0), mineOf: num(km.mineOf, 0), theirs: num(km.theirs, 0), theirsOf: num(km.theirsOf, 0) } : null,
              }
            : null,
          days: arr(f.days as unknown[]).filter(has).map(dayOf),
        }
      : null,
    result: r
      ? {
          score: opt(r.score), tuning: o(r.tuning), lockboxWithheld: num(r.lockboxWithheld, 0), fromDefault: strs(r.fromDefault), hitsUnit: r.hitsUnit === 'eur' ? 'eur' : 'hits',
          dayCount: Array.isArray(r.days) ? r.days.length : num(r.dayCount, 0), through: ostr(r.through),
          gate: g ? { date: ostr(g.date), windowDays: opt(g.windowDays), incumbent: opt(g.incumbent), default: opt(g.default), decision: ostr(g.decision), aim: ostr(g.aim), sameFit: g.sameFit !== false } : null,
          refitEvery: opt(r.refitEvery),
          days: arr(r.days as unknown[]).filter(has).map(dayOf),
          values: o(r.values), worker: ostr(r.worker), triedUnused: strs(r.triedUnused),
        }
      : null,
  };
}
export const getAdminBacktests = async (): Promise<BacktestList> => {
  const r = o(await getJson<unknown>('/api/admin/backtests'));
  const s = has(r.scheduler) ? o(r.scheduler) : null;
  return {
    backtests: arr(r.backtests as unknown[]).filter(has).map(normBacktest),
    rows: Object.fromEntries(Object.entries(o(r.rows)).map(([k, v]) => [k, strs(v)])), limits: limitsOf(r.limits),
    daysDefault: num(r.daysDefault, 90), daysMax: num(r.daysMax, 1000),
    scheduler: s ? { budget: num(s.budget, 0), nextSlotSeconds: num(s.nextSlotSeconds, 0), running: ostr(s.running), queued: num(s.queued, 0) } : null,
    gpu: { configured: bool(o(r.gpu).configured), host: ostr(o(r.gpu).host), running: ostr(o(r.gpu).running), queued: num(o(r.gpu).queued, 0) },
    cpu: { configured: bool(o(r.cpu).configured), host: ostr(o(r.cpu).host), running: ostr(o(r.cpu).running), queued: num(o(r.cpu).queued, 0) },
  };
};
// Proposals from a language model for a deep-learning row (backtestGuide.js, 13 Dec 2026): the prompt to paste into
// one, and its answer's proposals as the server checked them (tried: null = cannot be queued, problem says why).
export type BacktestGuide = { game: string; row: string; count: number; days: number; runs: number; settings: number; prompt: string };
export type GuideSet = { reason: string; values: Record<string, ParamValue>; tried: Record<string, ParamValue> | null; problem: string | null; notes: string[] };
export const getAdminBacktestGuide = async (game: string, row: string, count: number): Promise<BacktestGuide> => {
  const r = o(await getJson<unknown>(`/api/admin/backtests/guide?game=${encodeURIComponent(game)}&row=${encodeURIComponent(row)}&count=${count}`));
  return { game: str(r.game), row: str(r.row), count: num(r.count, 4), days: num(r.days, 30), runs: num(r.runs, 0), settings: num(r.settings, 0), prompt: str(r.prompt) };
};
export const normGuideSets = (v: unknown): GuideSet[] =>
  arr(v as unknown[]).filter(has).map((x) => ({
    reason: str(o(x).reason), values: o(o(x).values) as Record<string, ParamValue>, tried: has(o(x).tried) ? (o(o(x).tried) as Record<string, ParamValue>) : null,
    problem: ostr(o(x).problem), notes: strs(o(x).notes),
  }));
// A local model as the one that answers (GET/POST /api/admin/backtests/guide/ask, 14 Dec 2026): one question at a
// time, in the background - the DL360 is switched on, the model thinks, the answer's proposals come back checked.
export type GuideAsk = {
  id: string; game: string; row: string; count: number; model: string; by: string; status: 'waking' | 'asking' | 'done' | 'failed' | 'stopped';
  startedAt: number | null; askedAt: number | null; finishedAt: number | null; thinking: number; answerChars: number; error: string | null;
  sets: GuideSet[] | null; message: string | null;
};
export const getAdminGuideAsk = async (): Promise<{ ask: GuideAsk | null; models: string[] }> => {
  const r = o(await getJson<unknown>('/api/admin/backtests/guide/ask'));
  const a = has(r.ask) ? o(r.ask) : null;
  const status = a ? str(a.status) : '';
  return {
    models: strs(r.models),
    ask: a
      ? {
          id: str(a.id), game: str(a.game), row: str(a.row), count: num(a.count, 4), model: str(a.model), by: str(a.by),
          status: status === 'waking' || status === 'asking' || status === 'done' || status === 'stopped' ? status : 'failed',
          startedAt: onum(a.startedAt), askedAt: onum(a.askedAt), finishedAt: onum(a.finishedAt), thinking: num(a.thinking, 0), answerChars: num(a.answerChars, 0),
          error: ostr(a.error), sets: has(a.sets) ? normGuideSets(a.sets) : null, message: ostr(a.message),
        }
      : null,
  };
};
// --- the language models (GET /api/admin/llm, llmManager.js, 14 Dec 2026) ---------------------------------------------
// Not the prediction models: the local models that can be asked for proposals, the model files on the share, and a
// download from Hugging Face (one at a time, on the GPU worker).
export type LlmView = {
  models: { configured: boolean; models: { id: string; loaded: boolean; own: boolean; file: string | null }[]; live: boolean; at: number | null; error: string | null };
  store: { configured: boolean; host: string | null; dir: string | null; size: number | null; free: number | null; files: { path: string; size: number; at: number | null; served: string | null }[]; error: string | null };
  download: { repo: string; folder: string; by: string; at: number | null; running: boolean; files: { name: string; size: number; have: number; done: boolean }[] } | null;
  otherDownload: string[];
};
export const getAdminLlm = async (): Promise<LlmView> => {
  const r = o(await getJson<unknown>('/api/admin/llm'));
  const m = o(r.models);
  const s = o(r.store);
  const d = has(r.download) ? o(r.download) : null;
  return {
    models: { configured: bool(m.configured), models: arr(m.models as unknown[]).filter(has).map((x) => ({ id: str(o(x).id), loaded: bool(o(x).loaded), own: bool(o(x).own), file: ostr(o(x).file) })), live: bool(m.live), at: onum(m.at), error: ostr(m.error) },
    store: {
      configured: bool(s.configured), host: ostr(s.host), dir: ostr(s.dir), size: onum(s.size), free: onum(s.free), error: ostr(s.error),
      files: arr(s.files as unknown[]).filter(has).map((x) => ({ path: str(o(x).path), size: num(o(x).size, 0), at: onum(o(x).at), served: ostr(o(x).served) })),
    },
    download: d
      ? {
          repo: str(d.repo), folder: str(d.folder), by: str(d.by), at: onum(d.at), running: bool(d.running),
          files: arr(d.files as unknown[]).filter(has).map((x) => ({ name: str(o(x).name), size: num(o(x).size, 0), have: num(o(x).have, 0), done: bool(o(x).done) })),
        }
      : null,
    otherDownload: strs(r.otherDownload),
  };
};
export type LlmRepo = { repo: string; likes: number; downloads: number; created: string | null };
export const searchAdminLlm = async (q: string): Promise<LlmRepo[]> =>
  arr(o(await getJson<unknown>(`/api/admin/llm/search?q=${encodeURIComponent(q)}`)).models as unknown[]).filter(has)
    .map((x) => ({ repo: str(o(x).repo), likes: num(o(x).likes, 0), downloads: num(o(x).downloads, 0), created: ostr(o(x).created) }));
export type LlmFileSet = { name: string; paths: string[]; size: number };
export const getAdminLlmRepo = async (repo: string): Promise<LlmFileSet[]> =>
  arr(o(await getJson<unknown>(`/api/admin/llm/repo?repo=${encodeURIComponent(repo)}`)).sets as unknown[]).filter(has)
    .map((x) => ({ name: str(o(x).name), paths: strs(o(x).paths), size: num(o(x).size, 0) }));
// --- the worker machines (GET /api/admin/workers, workers.js) -------------------------------------------------------
export type WorkersView = {
  gpu: { configured: boolean; host: string | null; running: string | null; runningType: 'backtest' | 'hyperopt' | null; queued: number };
  cpu: {
    configured: boolean; host: string | null; idleMinutes: number; power: 'on' | 'off' | 'unknown'; reachable: boolean | null; woken: boolean;
    wokenAt: number | null; lastBusy: number | null; readAt: number | null; error: string | null; note: string | null;
    switching: { action: 'on' | 'off'; by: string; at: number } | null; running: string | null; queued: number;
    control: { running: string | null; queued: number } | null; // the Sunday controls the schedule runs there (since 11 Nov 2026)
  } | null;
};
export const getAdminWorkers = async (): Promise<WorkersView> => {
  const r = o(await getJson<unknown>('/api/admin/workers'));
  const g = o(r.gpu);
  const c = has(r.cpu) ? o(r.cpu) : null;
  const sw = c && has(c.switching) ? o(c.switching) : null;
  return {
    gpu: {
      configured: bool(g.configured), host: ostr(g.host), running: ostr(g.running),
      runningType: g.runningType === 'hyperopt' ? 'hyperopt' : g.running ? 'backtest' : null, queued: num(g.queued, 0),
    },
    cpu: c
      ? {
          configured: bool(c.configured), host: ostr(c.host), idleMinutes: num(c.idleMinutes, 10),
          power: c.power === 'on' || c.power === 'off' ? c.power : 'unknown', reachable: typeof c.reachable === 'boolean' ? c.reachable : null,
          woken: bool(c.woken), wokenAt: opt(c.wokenAt), lastBusy: opt(c.lastBusy), readAt: opt(c.readAt), error: ostr(c.error), note: ostr(c.note),
          switching: sw ? { action: sw.action === 'off' ? 'off' : 'on', by: str(sw.by), at: num(sw.at, 0) } : null,
          running: ostr(c.running), queued: num(c.queued, 0),
          control: has(c.control) ? { running: ostr(o(c.control).running), queued: num(o(c.control).queued, 0) } : null,
        }
      : null,
  };
};
export const getAdminBacktest = async (id: string): Promise<Backtest> => normBacktest(await getJson<unknown>(`/api/admin/backtests/${encodeURIComponent(id)}`));
// --- Admin › Hyperopts (GET /api/admin/hyperopts[/:id[/log]], hyperopts.js; every Hyperopt*.py --result-file) ---
// Since 12 Nov 2026 all six tuners: deep learning on the GPU worker, the other five on the DL360 (or this server).
export type HyperoptStatus = 'queued' | 'running' | 'done' | 'failed' | 'out of time' | 'stopped' | 'lost' | 'cancelled' | 'ended';
export type HyperoptField = { default: number; min: number; max: number; integer: boolean };
export type HyperoptChange = { key: string; served: ParamValue; value: ParamValue; removed: boolean };
export type HyperoptApplySide = { changes: HyperoptChange[]; changedSince: string[]; rows: string[] } | null;
export type HyperoptApplied = { by: string; at: string; what: 'gate' | 'challenger'; keys: number };
// The planted positive control of a deep-learning row (23 Dec 2026; src/PlantedControl.py, hyperopts.js plantedView): the row trained at
// some settings on histories with a known dependency. blind: the strongest plant was not learned - a 'counts-only' reading at these
// settings says nothing about the draws. current: the settings it ran at are the ones served (always true on a study: the settings
// that study would write). label: 'blind at these settings', 'sees a planted signal down to rho ...', or 'not checked at the served
// settings' when it is not current; verdict: the control's own words whatever is served. words (25 Dec 2026): the same in the reader's
// terms, 'sees a digit that follows the previous one 28% of the time instead of 10%, not 19%'; far: what the plant five draws back showed,
// on its own (null: not run); special (2026-12-29): the same of a pattern in the special numbers alone; outdated: why it is not current - the row's settings, or its code, changed since, or the row is another network on this game. status 'error' / 'not run': no verdict (note says why).
export type PlantedCell = { plant: string; rho: number; learns: number; seeds: number; passed: boolean; recovered: number | null };
export type PlantedControl = {
  model: string | null; row: string | null; status: 'passed' | 'blind' | 'error' | 'not run'; current: boolean; blind: boolean; passed: boolean;
  weakest: number | null; strongest: number | null; cross: boolean | null; fair: boolean | null; label: string | null; verdict: string | null; note: string | null;
  words: string | null; far: { seen: boolean; words: string } | null; special: { seen: boolean; words: string } | null; outdated: 'settings' | 'code' | 'network' | null;
  at: string | null; of: string | null; shape: string | null; mode: string | null; seeds: number | null; days: number | null; epochs: number | null;
  trainSeconds: number | null; device: string | null; seconds: number | null; validationShare: number | null;
  cells: PlantedCell[]; settings: Record<string, ParamValue>;
};
const PLANTED_STATUS = ['passed', 'blind', 'error', 'not run'];
function normPlanted(v: unknown): PlantedControl | null {
  if (!has(v)) return null;
  const c = o(v);
  if (!PLANTED_STATUS.includes(str(c.status))) return null;
  const tri = (x: unknown): boolean | null => (typeof x === 'boolean' ? x : null);
  return {
    model: ostr(c.model), row: ostr(c.row), status: str(c.status) as PlantedControl['status'], current: bool(c.current), blind: bool(c.blind), passed: bool(c.passed),
    weakest: opt(c.weakest), strongest: opt(c.strongest), cross: tri(c.cross), fair: tri(c.fair), label: ostr(c.label), verdict: ostr(c.verdict), note: ostr(c.note),
    words: ostr(c.words), far: has(c.far) ? { seen: bool(o(c.far).seen), words: str(o(c.far).words) } : null,
    special: has(c.special) ? { seen: bool(o(c.special).seen), words: str(o(c.special).words) } : null,
    outdated: c.outdated === 'settings' || c.outdated === 'code' || c.outdated === 'network' ? c.outdated : null,
    at: ostr(c.at), of: ostr(c.of), shape: ostr(c.shape), mode: ostr(c.mode), seeds: opt(c.seeds), days: opt(c.days), epochs: opt(c.epochs),
    trainSeconds: opt(c.trainSeconds), device: ostr(c.device), seconds: opt(c.seconds), validationShare: opt(c.validationShare),
    cells: arr(c.cells as unknown[]).filter(has).map((x) => ({ plant: str(o(x).plant), rho: num(o(x).rho, 0), learns: num(o(x).learns, 0), seeds: num(o(x).seeds, 0), passed: bool(o(x).passed), recovered: opt(o(x).recovered) })),
    settings: has(c.settings) ? (o(c.settings) as Record<string, ParamValue>) : {},
  };
}
// {game: {row name: control}} of every game's deep-learning rows that have one (GET /api/admin/hyperopts?view=planted): the Models page's line
export type PlantedByGame = Record<string, Record<string, PlantedControl>>;
export const getAdminPlanted = async (): Promise<PlantedByGame> => {
  const r = o(o(await getJson<unknown>('/api/admin/hyperopts?view=planted')).planted);
  return Object.fromEntries(Object.entries(r).map(([game, rows]) => [game,
    Object.fromEntries(Object.entries(o(rows)).map(([row, x]) => [row, normPlanted(x)]).filter(([, x]) => x)) as Record<string, PlantedControl>]));
};
export type HyperoptStudy = {
  key: string; row: string | null; status: string; wanted: number | null; days: number | null; error: string | null; varietyLine: number | null;
  // the planted control of this study's result (23 Dec 2026; deep learning only, null before then and for the other tuners)
  planted: PlantedControl | null;
  progress: { done: number; states: Record<string, number>; best: { trial: number; score: number | null; params: Record<string, ParamValue> } | null } | null;
  decision: string | null; reason: string | null; params: Record<string, ParamValue> | null; challengerParams: Record<string, ParamValue> | null;
  record: Record<string, unknown> | null; rows: Record<string, Record<string, unknown>> | null; summary: string | null; startedAt: string | null; finishedAt: string | null;
  // what is scored now (since 11 Nov 2026): a trial (its study-wide number) or one of the gate's references, and its draws done (null: per trial only)
  current: { role: string; trial: number | null; day: number | null; days: number | null; at: string | null } | null;
  // History (22 Dec 2026): set when this run started the study fresh - the stamp, the trials archived and removed, the archive's file name
  history: { from: string; archivedTrials: number; archive: string | null } | null;
};
export type Hyperopt = {
  id: string; tuner: string; tunerLabel: string; worker: 'gpu' | 'cpu'; where: string | null;
  game: string; model: string; row: string; trials: number; days: number; trainSeconds: number; pruneAfterDays: number; trialTimeout: number;
  // fresh: History "start fresh" - with historyFrom, the stamp(s) the run's studies are started fresh for (a run that continues carries
  // the row's last one). A record from before 22 Dec 2026 with fresh and no stamp is the deep-learning form's old "new run counter".
  // defaulted (23 Dec 2026): the numbers left to the tuner's own tables ('trials', 'days'): the run passed no -t / -d for them
  gate: boolean; gateSeMargin: number; fresh: boolean; historyFrom: string | null; varietyLine: number | null; defaulted: string[];
  // the deep-learning tuner's aim (null for the other tuners; a record from before 14 Nov 2026 is skill) and, for variety, its loss tolerance
  aim: 'variety' | 'skill' | null; lossTolerance: number | null;
  // search ranges this run changed (1 Dec 2026) with the tuner's own, and the tag of its own study (r…: these ranges, n…: a new one)
  ranges: HyperoptRange[]; studyTag: string | null;
  budget: number; by: string; requestedAt: string | null; startedAt: string | null; finishedAt: string | null;
  status: HyperoptStatus; place: number | null; runId: string | null; phase: string | null; error: string | null;
  applied: HyperoptApplied | null;
  appliedStudies: Record<string, HyperoptApplied>;
  // the table's line (the running study, else the first) and every study of the run
  study: HyperoptStudy | null;
  studies: HyperoptStudy[];
  apply: Record<string, { gate: HyperoptApplySide; challenger: HyperoptApplySide }>;
};
// a changed number range, or (6 Dec 2026) a list knob held to some of its values: choices and defaultChoices are then set
export type HyperoptChoice = string | number | boolean | null;
export type HyperoptRange = { key: string; low: number; high: number; defaultLow: number; defaultHigh: number; choices: HyperoptChoice[] | null; defaultChoices: HyperoptChoice[] | null };
export const choiceName = (c: HyperoptChoice): string => (c === null ? 'none' : String(c));
const choices = (v: unknown): HyperoptChoice[] | null =>
  Array.isArray(v) ? v.filter((c): c is HyperoptChoice => c === null || ['string', 'number', 'boolean'].includes(typeof c)) : null;
// a number a row's objective searches, with the tuner's own minimum and maximum, or a list it picks from (choices set;
// hyperoptSpaces.json - a list with a value a command line cannot name is left out). A knob with one value - low equal to
// high, a list of one - is one the default search holds fixed (22 Dec 2026): isFixedKnob
export type HyperoptKnob = { key: string; integer: boolean; low: number; high: number; step: number | null; log: boolean; choices: HyperoptChoice[] | null };
export const isFixedKnob = (k: HyperoptKnob) => (k.choices ? k.choices.length === 1 : k.low === k.high);
export type HyperoptTuner = {
  label: string; script: string; lane: 'gpu' | 'cpu'; rowWord: string; rows: Record<string, string>; games: string[]; rowGames: Record<string, string[]>;
  fields: Record<string, HyperoptField>; references: number; fixedBudget: number | null;
  // what a run of a row on a game does when the form leaves trials and draws alone (23 Dec 2026; the tuners' own tables - deep
  // learning's draws follow the aim: daysByAim), and whether a row's study continues or starts fresh by itself (alwaysFresh: it cannot continue)
  own: Record<string, Record<string, { trials: number; days: number }>>; history: Record<string, 'fresh' | 'continue'>; alwaysFresh: boolean;
  // fits a trial is the mean of (the time limit is one fit's), and the trainings of a deep-learning run's planted control
  seeds: number; plantedRuns: number;
};
export type HyperoptLane = { configured: boolean; host: string | null; running: string | null; local: boolean; queued: number };
export type HyperoptList = {
  hyperopts: Hyperopt[]; games: string[]; models: Record<string, string>; fields: Record<string, HyperoptField>; budgetMaxSeconds: number;
  tuners: Record<string, HyperoptTuner>;
  variety: HyperoptField & { varietyLine: number };
  aims: Record<string, string>; aimDefault: 'variety' | 'skill'; lossTolerance: HyperoptField;
  // the deep-learning form's days per trial under each aim (23 Dec 2026: 3 for skill, 5 for variety)
  daysByAim: { skill: number; variety: number };
  // per tuner, the rows whose search ranges the form can change
  ranged: Record<string, string[]>;
  gpu: HyperoptLane; cpu: HyperoptLane;
};
const HO_STATUS: HyperoptStatus[] = ['queued', 'running', 'done', 'failed', 'out of time', 'stopped', 'lost', 'cancelled', 'ended'];
function normApplySide(v: unknown): HyperoptApplySide {
  if (!has(v)) return null;
  const s = o(v);
  return {
    changes: arr(s.changes as unknown[]).filter(has).map((x) => ({ key: str(o(x).key), served: o(x).served as ParamValue, value: o(x).value as ParamValue, removed: bool(o(x).removed) })),
    changedSince: strs(s.changedSince), rows: strs(s.rows),
  };
}
function normApplied(v: unknown): HyperoptApplied | null {
  if (!has(v)) return null;
  const a = o(v);
  return { by: str(a.by), at: str(a.at), what: a.what === 'challenger' ? 'challenger' : 'gate', keys: num(a.keys, 0) };
}
function normStudy(v: unknown, key = ''): HyperoptStudy {
  const s = o(v);
  const p = has(s.progress) ? o(s.progress) : null;
  const best = p && has(p.best) ? o(p.best) : null;
  const c = has(s.current) ? o(s.current) : null;
  return {
    key: str(s.key) || key, row: ostr(s.row), status: str(s.status), wanted: opt(s.wanted), days: opt(s.days), error: ostr(s.error), varietyLine: opt(s.varietyLine),
    progress: p
      ? { done: num(p.done, 0), states: Object.fromEntries(Object.entries(o(p.states)).map(([k, x]) => [k, num(x, 0)])),
          best: best ? { trial: num(best.trial, 0), score: opt(best.score), params: o(best.params) as Record<string, ParamValue> } : null }
      : null,
    decision: ostr(s.decision), reason: ostr(s.reason), params: has(s.params) ? (o(s.params) as Record<string, ParamValue>) : null,
    challengerParams: has(s.challengerParams) ? (o(s.challengerParams) as Record<string, ParamValue>) : null,
    record: has(s.record) ? o(s.record) : null,
    rows: has(s.rows) ? (Object.fromEntries(Object.entries(o(s.rows)).filter(([, x]) => has(x)).map(([k, x]) => [k, o(x)])) as Record<string, Record<string, unknown>>) : null,
    summary: ostr(s.summary), startedAt: ostr(s.startedAt), finishedAt: ostr(s.finishedAt),
    current: c ? { role: str(c.role), trial: opt(c.trial), day: opt(c.day), days: opt(c.days), at: ostr(c.at) } : null,
    history: has(s.history) && str(o(s.history).from) ? { from: str(o(s.history).from), archivedTrials: num(o(s.history).archivedTrials, 0), archive: ostr(o(s.history).archive) } : null,
    planted: normPlanted(s.planted),
  };
}
function normHyperopt(v: unknown): Hyperopt {
  const h = o(v);
  const ap = has(h.apply) ? o(h.apply) : {};
  return {
    id: str(h.id), tuner: str(h.tuner) || 'deeplearning', tunerLabel: str(h.tunerLabel) || 'Deep learning', worker: h.worker === 'cpu' ? 'cpu' : 'gpu', where: ostr(h.where),
    game: str(h.game), model: str(h.model), row: str(h.row), trials: num(h.trials, 0), days: num(h.days, 0), trainSeconds: num(h.trainSeconds, 0),
    pruneAfterDays: num(h.pruneAfterDays, 0), trialTimeout: num(h.trialTimeout, 0), gate: h.gate !== false, gateSeMargin: num(h.gateSeMargin, 1), fresh: bool(h.fresh), historyFrom: ostr(h.historyFrom),
    varietyLine: opt(h.varietyLine), defaulted: strs(h.defaulted),
    aim: (str(h.tuner) || 'deeplearning') !== 'deeplearning' ? null : h.aim === 'variety' ? 'variety' : 'skill', lossTolerance: h.aim === 'variety' ? opt(h.lossTolerance) : null,
    ranges: arr(h.ranges as unknown[]).filter(has).map((x) => ({ key: str(o(x).key), low: num(o(x).low, 0), high: num(o(x).high, 0), defaultLow: num(o(x).defaultLow, 0), defaultHigh: num(o(x).defaultHigh, 0), choices: choices(o(x).choices), defaultChoices: choices(o(x).defaultChoices) })),
    studyTag: ostr(h.studyTag),
    budget: num(h.budget, 0), by: str(h.by), requestedAt: ostr(h.requestedAt), startedAt: ostr(h.startedAt), finishedAt: ostr(h.finishedAt),
    status: HO_STATUS.includes(h.status as HyperoptStatus) ? (h.status as HyperoptStatus) : 'ended', place: opt(h.place), runId: ostr(h.runId), phase: ostr(h.phase), error: ostr(h.error),
    applied: normApplied(h.applied),
    appliedStudies: Object.fromEntries(Object.entries(o(h.appliedStudies)).map(([k, x]) => [k, normApplied(x)]).filter(([, x]) => x)) as Record<string, HyperoptApplied>,
    study: has(h.study) ? normStudy(h.study) : null,
    studies: arr(h.studies as unknown[]).filter(has).map((x) => normStudy(x)),
    apply: Object.fromEntries(Object.entries(ap).filter(([, x]) => has(x)).map(([k, x]) => [k, { gate: normApplySide(o(x).gate), challenger: normApplySide(o(x).challenger) }])),
  };
}
const normField = (v: unknown): HyperoptField => ({ default: num(o(v).default, 0), min: num(o(v).min, 0), max: num(o(v).max, 0), integer: o(v).integer !== false });
const normFields = (v: unknown) => Object.fromEntries(Object.entries(o(v)).map(([k, x]) => [k, normField(x)]));
const normLane = (v: unknown): HyperoptLane => {
  const g = o(v);
  return { configured: bool(g.configured), host: ostr(g.host), running: ostr(g.running), local: bool(g.local), queued: num(g.queued, 0) };
};
const strMap = (v: unknown) => Object.fromEntries(Object.entries(o(v)).map(([k, x]) => [k, str(x)]));
export const getAdminHyperopts = async (): Promise<HyperoptList> => {
  const r = o(await getJson<unknown>('/api/admin/hyperopts'));
  const vr = o(r.variety);
  return {
    hyperopts: arr(r.hyperopts as unknown[]).filter(has).map(normHyperopt), games: strs(r.games),
    models: strMap(r.models), fields: normFields(r.fields),
    budgetMaxSeconds: num(r.budgetMaxSeconds, 14 * 24 * 3600),
    tuners: Object.fromEntries(Object.entries(o(r.tuners)).map(([k, x]) => {
      const t = o(x);
      return [k, {
        label: str(t.label), script: str(t.script), lane: t.lane === 'cpu' ? 'cpu' : 'gpu', rowWord: str(t.rowWord), rows: strMap(t.rows), games: strs(t.games),
        rowGames: Object.fromEntries(Object.entries(o(t.rowGames)).map(([rk, g]) => [rk, strs(g)])), fields: normFields(t.fields), references: num(t.references, 0), fixedBudget: opt(t.fixedBudget),
        own: Object.fromEntries(Object.entries(o(t.own)).map(([row, games]) => [row, Object.fromEntries(Object.entries(o(games)).map(([g, x]) => [g, { trials: num(o(x).trials, 0), days: num(o(x).days, 0) }]))])),
        history: Object.fromEntries(Object.entries(o(t.history)).map(([row, x]) => [row, x === 'fresh' ? 'fresh' : 'continue'])), alwaysFresh: bool(t.alwaysFresh),
        seeds: num(t.seeds, 1), plantedRuns: num(t.plantedRuns, 0),
      } as HyperoptTuner];
    })),
    variety: { ...normField(vr), integer: false, varietyLine: num(vr.varietyLine, 95) },
    aims: strMap(r.aims), aimDefault: r.aimDefault === 'skill' ? 'skill' : 'variety',
    lossTolerance: has(r.lossTolerance) ? { ...normField(r.lossTolerance), integer: false } : { default: 0.025, min: 0.001, max: 1, integer: false },
    daysByAim: { skill: num(o(r.daysByAim).skill, 3), variety: num(o(r.daysByAim).variety, 5) },
    ranged: Object.fromEntries(Object.entries(o(r.ranged)).map(([k, x]) => [k, strs(x)])),
    gpu: normLane(r.gpu), cpu: normLane(r.cpu),
  };
};
// the row's remembered search ranges (7 Dec 2026): what the start form opens with, who kept them and when
export type HyperoptSaved = { ranges: { key: string; low: number; high: number; choices: HyperoptChoice[] | null }[]; by: string | null; at: string | null };
export type HyperoptSpace = { knobs: HyperoptKnob[]; saved: HyperoptSaved | null };
export const getAdminHyperoptSpace = async (tuner: string, game: string, model: string): Promise<HyperoptSpace> => {
  const r = o(await getJson<unknown>(`/api/admin/hyperopts/space?tuner=${encodeURIComponent(tuner)}&game=${encodeURIComponent(game)}&model=${encodeURIComponent(model)}`));
  const sv = has(r.saved) ? o(r.saved) : null;
  const saved: HyperoptSaved | null = sv
    ? { ranges: arr(sv.ranges as unknown[]).filter(has).map(o).map((x) => ({ key: str(x.key), low: num(x.low, 0), high: num(x.high, 0), choices: choices(x.choices) })), by: typeof sv.by === 'string' ? sv.by : null, at: typeof sv.at === 'string' ? sv.at : null }
    : null;
  const knobs = arr(r.knobs as unknown[]).filter(has).map(o)
    .map((k) => ({ key: str(k.key), integer: k.kind === 'int', low: num(k.low, 0), high: num(k.high, 0), step: opt(k.step), log: bool(k.log), choices: k.kind === 'choice' ? choices(k.choices) : null, kind: k.kind }))
    .filter((k) => k.kind === 'int' || k.kind === 'float' || (k.choices !== null && k.choices.length > 0 && k.choices.every((c) => /^[A-Za-z0-9._-]+$/.test(choiceName(c)))))
    .map(({ kind: _kind, ...k }) => k);
  return { knobs, saved: saved && saved.ranges.length ? saved : null };
};
// The paper trader's rules from the market workbench (traderRules.js, src/MarketTrader.py; 1 Dec 2026). stop and take
// are shares of the price (0.08 = 8%), null = off. A served change counts from its `from` day on.
export interface TraderRuleSet { persist: number; stop: number | null; trail: boolean; take: number | null; longest: number }
export interface TraderRuleChange { from: string; rules: TraderRuleSet; builtin: boolean; by: string | null; at: string | null; note: string | null; pending: boolean }
export interface TraderRulesView {
  market: string;
  builtin: TraderRuleSet;
  served: TraderRuleSet; // what the card's day is decided by
  next: TraderRuleSet; // after every served change
  nextDay: string; // the first day a change served now counts from
  changes: TraderRuleChange[];
  record: { from: string; lastDay: string | null; days: number; running: string | null } | null;
}
// one side of a replay: the long positions (what a reader can follow), and with the shorts where the market has them
export interface TraderTrySide {
  rules: TraderRuleSet;
  total: number | null; positions: number; wins: number; daysIn: number; randomBeaten: number | null;
  randomShifted: boolean; // the reference is the shifted predictions (22 Dec 2026); false: an answer from before it
  allTotal: number | null; allPositions: number;
  hold: number | null; daysPossible: number;
}
export interface TraderTry { market: string; from: string | null; to: string | null; days: number; randomRuns: number; served: TraderTrySide; tried: TraderTrySide }
const normRuleSet = (v: unknown): TraderRuleSet => {
  const r = o(v);
  return { persist: num(r.persist, 0), stop: opt(r.stop), trail: bool(r.trail), take: opt(r.take), longest: num(r.longest, 0) };
};
export const getAdminTraderRules = async (market: string): Promise<TraderRulesView> => {
  const r = o(await getJson<unknown>(`/api/admin/trader-rules/${encodeURIComponent(market)}`));
  const rec = has(r.record) ? o(r.record) : null;
  return {
    market: str(r.market, market), builtin: normRuleSet(r.builtin), served: normRuleSet(r.served), next: normRuleSet(r.next), nextDay: str(r.nextDay),
    changes: arr(r.changes as unknown[]).filter(has).map(o).map((c) => ({ from: str(c.from), rules: normRuleSet(c.rules), builtin: bool(c.builtin), by: ostr(c.by), at: ostr(c.at), note: ostr(c.note), pending: bool(c.pending) })),
    record: rec ? { from: str(rec.from), lastDay: ostr(rec.lastDay), days: num(rec.days, 0), running: ostr(rec.running) } : null,
  };
};
export const normTraderTry = (v: unknown): TraderTry => {
  const r = o(v);
  const side = (x: unknown): TraderTrySide => {
    const s = o(x);
    const long = o(s.long);
    const all = o(s.all);
    return { rules: normRuleSet(s.rules), total: opt(long.total), positions: num(long.positions, 0), wins: num(long.wins, 0), daysIn: num(long.days_in, 0),
      // only the shifted reference's share is shown: an older answer's is the positions laid on random days
      randomBeaten: long.random_method === 'shift' ? opt(long.random_beaten) : null, randomShifted: long.random_method === 'shift',
      allTotal: opt(all.total), allPositions: num(all.positions, 0), hold: opt(s.hold), daysPossible: num(s.days_possible, 0) };
  };
  return { market: str(r.market), from: ostr(r.from), to: ostr(r.to), days: num(r.days, 0), randomRuns: num(r.random_runs, 0), served: side(r.served), tried: side(r.tried) };
};
export const getAdminHyperopt = async (id: string): Promise<Hyperopt> => normHyperopt(await getJson<unknown>(`/api/admin/hyperopts/${encodeURIComponent(id)}`));
export const getAdminHyperoptLog = async (id: string): Promise<{ size: number; text: string; truncated: boolean }> => {
  const r = o(await getJson<unknown>(`/api/admin/hyperopts/${encodeURIComponent(id)}/log`));
  return { size: num(r.size, 0), text: str(r.text), truncated: bool(r.truncated) };
};

// --- Admin › Wiki (GET /api/admin/docs[/:page], docs.js): README.md and docs/*.md as markdown text ---
export type WikiEntry = { id: string; title: string; file: string; bytes: number; updatedAt: string | null };
export type WikiList = { name: string; pages: WikiEntry[] };
export type WikiDoc = { id: string; title: string; file: string; updatedAt: string | null; text: string };
export const getAdminWiki = async (): Promise<WikiList> => {
  const r = o(await getJson<unknown>('/api/admin/docs'));
  return {
    name: str(r.name, 'Wiki'),
    pages: arr(r.pages as unknown[]).map(o).filter((p) => typeof p.id === 'string' && p.id !== '')
      .map((p) => ({ id: str(p.id), title: str(p.title, str(p.id)), file: str(p.file), bytes: num(p.bytes, 0), updatedAt: typeof p.updatedAt === 'string' ? p.updatedAt : null })),
  };
};
export const getAdminWikiPage = async (id: string): Promise<WikiDoc> => {
  const r = o(await getJson<unknown>(`/api/admin/docs/${encodeURIComponent(id)}`));
  return { id: str(r.id, id), title: str(r.title, id), file: str(r.file), updatedAt: typeof r.updatedAt === 'string' ? r.updatedAt : null, text: str(r.text) };
};
