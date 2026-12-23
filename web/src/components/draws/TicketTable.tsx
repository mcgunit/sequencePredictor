import type { ReactNode } from 'react';
import { DASH, isNum, money, pct, rate, short, stamp, unsigned } from '../../format';
import { binInterval, type DrawResult, type LiveMark, type MarketDay, type Row, type Shape, type Ticket } from '../../workbench';
import { Legend, Scroll } from '../admin/Card';
import Chip, { ManualChip } from '../admin/Chip';
import { MonthStrip, backtestTip, backtestWords, heldTip, heldWords } from '../lottery/Marks';
import { specialsLabel, type Mode } from './text';

// Every row's tickets in the old History table's grid (24 Oct 2026: "the table with the hits like it was"):
// one column per number - Num 1..n, then the special columns, Joker+'s Sign, a market's instruments -, lotto's
// 7th-9th multi-pick numbers in their shaded columns, and a cell coloured the way the game scores it (draws.js
// marks): green a hit, amber the lotto bonus and Joker+'s sign, blue Joker+'s trailing run, pale green a market's
// bin one off or a pick3 digit drawn in another place. The Hits and Profit columns say in words what the colours
// show. Wide tables scroll inside their card, as the old ones did.

interface Props {
  shape: Shape;
  rows: Row[];
  result: DrawResult | null; // null: the coming draw (no hits yet)
  market: MarketDay | null; // a market day's figures per row (the newest 30 settled days)
  mode: Mode;
  currency?: string; // a market game's paper money
  ranked: boolean; // the rows carry a rank (a ranking existed for this draw)
  showTop: boolean; // mark the rows in the draw's top five (All)
  rankWhose?: string; // whose ranking the rank is in: the one before a past draw, today's for the coming draw
}

const plural = (n: number | null | undefined, one: string, many = `${one}s`) => `${isNum(n) ? n : DASH} ${n === 1 ? one : many}`;
// a draws.js mark letter -> the cell's colour class: hit, bonus/sign, trailing run, one off
const CELL: Record<string, string> = { m: 'hm', l: 'hm', s: 'hm', b: 'hb', z: 'hb', r: 'hr', a: 'ha' };
const ordinal = (n: number) => `${n}${n === 1 ? 'st' : n === 2 ? 'nd' : n === 3 ? 'rd' : 'th'}`;

// What the live record makes of a row on this draw (the admin; src/Liveness.py, 27 Oct 2026), in words: "back-built or
// late (first saved after the close): first saved Sat 13 Jun 08:49, 232.8 h after the Wed 3 Jun 18:00 sales close";
// "rewritten after the draw: the live record scores the ticket saved Thu 21 May 09:06 (c284c5b5): 3 7 12 … · 1 hit"
function liveMarkText(mark: LiveMark): string {
  if (mark.status === 'duplicate') return 'a second row of this name on the draw: not live';
  if (mark.status === 'unchecked') return `not checked: ${mark.reason ?? 'no evidence'}`;
  if (mark.status === 'late') {
    // the file keeps one first save per draw: with several rows added after the close it is the earliest's, said so
    const saved = isNum(mark.lateRows) && mark.lateRows > 1 ? `the earliest of the draw's ${mark.lateRows} late rows saved` : 'first saved';
    const when = mark.firstSaved ? `${saved} ${stamp(mark.firstSaved)}${isNum(mark.delayHours) ? `, ${mark.delayHours} h after the ${stamp(mark.close)} sales close` : ''}` : `after the ${stamp(mark.close)} sales close`;
    return `back-built or late${mark.reason ? ` (${mark.reason})` : ''}: ${when}`;
  }
  const t = mark.atClose?.tickets[0];
  const numbers = t ? [...t.mains, ...(t.specials ?? [])].join(' ') : DASH;
  const h = t?.hits;
  const hits = !h ? DASH : isNum(h.left) ? `${h.left}/${h.right ?? 0} (L/R)` : isNum(h.positional) ? `${h.positional} in place` : plural(h.mains, 'hit');
  return `rewritten after the draw: the live record scores the ticket saved ${stamp(mark.savedAt)}${mark.commit ? ` (${mark.commit})` : ''}: ${numbers} · ${hits}`;
}

function NameCell({ row, mode, ranked, showTop, rankWhose, first }: { row: Row; mode: Mode; ranked: boolean; showTop: boolean; rankWhose: string; first: boolean }) {
  if (!first) return <td className="mdl mut">{short(row.name)}</td>;
  return (
    <td className="mdl">
      <span className="strong">{short(row.name)}</span>
      {showTop && row.top ? (
        <>
          {' '}
          <Chip kind="model">top 5</Chip>
        </>
      ) : null}
      {row.backtest || row.standing ? (
        <>
          {row.standing && row.standing.tracked ? (
            <span className="sub" title={heldTip(row.standing)}>
              in the top 5 for {heldWords(row.standing)}
            </span>
          ) : null}
          {row.backtest ? (
            <span className="sub" title={backtestTip(row.backtest)}>
              backtest: {backtestWords(row.backtest)}
            </span>
          ) : null}
          <MonthStrip b={row.backtest} />
        </>
      ) : null}
      {mode === 'admin' && ranked ? <span className="sub">{row.rank ? `#${row.rank} ${rankWhose}` : `not ${rankWhose}`}</span> : null}
      {mode === 'admin' && row.liveMark ? <span className="sub">{liveMarkText(row.liveMark)}</span> : null}
      {mode === 'admin' ? <ManualChip keys={row.manual} /> : null}
    </td>
  );
}

// The grid's columns for this table: how many main cells, which special/sign columns, whether lotto's extras show
function columnsOf(shape: Shape, rows: Row[]) {
  const tickets = rows.flatMap((r) => r.tickets);
  const mains = Math.max(0, ...tickets.map((t) => t.mains.length));
  const specials = shape.family === 'specials' ? Math.max(0, ...tickets.map((t) => (t.specials ? t.specials.length : 0))) : 0;
  const sign = shape.family === 'jokerplus';
  const extras = shape.family === 'lotto' && rows.some((r) => r.multiPick) ? Math.max(3, ...rows.map((r) => (r.multiPick ? r.multiPick.numbers.length : 0))) : 0;
  return { mains, specials, sign, extras };
}

function headCells(shape: Shape, cols: ReturnType<typeof columnsOf>): ReactNode[] {
  const out: ReactNode[] = [];
  for (let i = 0; i < cols.mains; i += 1) {
    const label = shape.family === 'market' ? (shape.slots[i] ?? `Slot ${i + 1}`) : `Num ${i + 1}`;
    out.push(<th key={`m${i}`} className="c">{label}</th>);
  }
  const special = specialsLabel(shape).replace(/s$/, '');
  for (let i = 0; i < cols.specials; i += 1) out.push(<th key={`s${i}`} className="c sp">{cols.specials > 1 ? `${special} ${i + 1}` : special}</th>);
  if (cols.sign) out.push(<th key="sign" className="c sp">Sign</th>);
  const base = cols.mains;
  for (let i = 0; i < cols.extras; i += 1) out.push(<th key={`x${i}`} className="c x">{ordinal(base + i + 1)}</th>);
  return out;
}

// A market bin's cell on a settled day (the old Day by day, markets.js): the position the paper books take on it -
// ▲ long (a bin in the upper half), ▼ not long; a sized row (the RL Position Model) is read by its size, ▲×size or
// sits out at 0, whatever half its bin is in - and a hover with the bin as moves and as prices from the close before.
// The day's slots are in the ticket's order (MarketSettle.day_records).
function marketCell(market: MarketDay, row: Row, i: number, b: number): { mark: ReactNode; title: string } {
  const inst = market.instruments[i];
  const [lo, hi] = binInterval(b, inst ? inst.edges : []);
  const base = inst && isNum(inst.before) ? inst.before : null;
  const move = (x: number) => pct(x * 100, 2);
  const price = (x: number) => (base === null ? '' : rate(base * Math.exp(x)));
  let range = '';
  if (lo !== null && hi !== null) range = `: ${move(lo)} to ${move(hi)}${base !== null ? `, a close between about ${price(lo)} and ${price(hi)}` : ''}`;
  else if (hi !== null) range = `: below ${move(hi)}${base !== null ? `, a close below about ${price(hi)}` : ''}`;
  else if (lo !== null) range = `: above ${move(lo)}${base !== null ? `, a close above about ${price(lo)}` : ''}`;
  const size = market.models[row.name]?.sizes?.[i] ?? null;
  let mark: ReactNode;
  let rule: string;
  if (size !== null) {
    mark = size > 0 ? <span className="pz up">▲×{size}</span> : <span className="pz out">sits out</span>;
    rule = size > 0 ? `long, size ×${size}` : 'size 0: sits out';
  } else {
    const up = b >= market.k / 2;
    mark = <span className={`pz ${up ? 'up' : 'dn'}`}>{up ? '▲' : '▼'}</span>;
    rule = up ? 'long (upper half)' : 'not long (lower half; a paper short with shorts on)';
  }
  return { mark, title: `bin ${b}${range} · ${rule}` };
}

// One ticket's number cells, coloured by its marks; a shorter ticket's missing cells stay empty. In the admin's table a
// market row on a settled day carries its position after the bin and the bin's range as the cell's hover.
function bodyCells(shape: Shape, row: Row, t: Ticket, ti: number, cols: ReturnType<typeof columnsOf>, result: DrawResult | null, market: MarketDay | null, mode: Mode): ReactNode[] {
  const out: ReactNode[] = [];
  for (let i = 0; i < cols.mains; i += 1) {
    const v = t.mains[i];
    if (v === undefined) {
      out.push(<td key={`m${i}`} className="c none" />);
      continue;
    }
    let cls = CELL[t.mark[i] ?? ''] ?? '';
    // a market's bin one off the drawn one (pale green); a pick3 digit drawn in another place (pale green)
    if (!cls && shape.family === 'market' && result && isNum(result.mains[i]) && Math.abs(v - (result.mains[i] as number)) === 1) cls = 'ha';
    if (!cls && shape.family === 'pick3' && (t.markMember[i] ?? '') === 'm') cls = 'ha';
    const pos = mode === 'admin' && shape.family === 'market' && market && market.models[row.name] ? marketCell(market, row, i, v) : null;
    out.push(
      <td key={`m${i}`} className={`c ${cls}${pos ? ' word' : ''}`} title={pos?.title}>
        {v}
        {pos ? <> {pos.mark}</> : null}
      </td>,
    );
  }
  for (let i = 0; i < cols.specials; i += 1) {
    const v = t.specials ? t.specials[i] : undefined;
    out.push(
      <td key={`s${i}`} className={`c sp ${v === undefined ? 'none' : (CELL[t.markSpecials[i] ?? ''] ?? '')}`}>
        {v === undefined ? (i === 0 && t.specials && !t.specials.length ? '–' : '') : v}
      </td>,
    );
  }
  if (cols.sign) {
    const sign = t.signName ?? (t.specials && t.specials.length ? String(t.specials[0]) : null);
    out.push(<td key="sign" className={`c sp word ${CELL[t.markSpecials[0] ?? ''] ?? ''}`}>{sign ?? '–'}</td>);
  }
  // lotto's 7th-9th: the main ticket's (the first) extras only, as the old table had them
  const mp = ti === 0 ? row.multiPick : null;
  for (let i = 0; i < cols.extras; i += 1) {
    const v = mp ? mp.numbers[i] : undefined;
    out.push(
      <td key={`x${i}`} className={`c x ${v !== undefined && (mp?.mark[i] ?? '') === 'm' ? 'hm' : ''}${v === undefined ? ' none' : ''}`}>{v === undefined ? '–' : v}</td>,
    );
  }
  return out;
}

// The Hits cell in words: "2 (1) · of 9: 3", "1/2 (0)", "2 in place", "2 of 5"
function hitsOf(shape: Shape, row: Row, t: Ticket, market: MarketDay | null, mode: Mode): { main: string; sub: string | null } {
  const h = t.hits;
  const n = (v: number | null | undefined) => (isNum(v) ? String(v) : DASH);
  if (!h) return { main: DASH, sub: null };
  switch (shape.family) {
    case 'lotto': {
      const nine = row.multiPick && isNum(row.multiPick.nine) ? `of 9: ${row.multiPick.nine}` : null;
      return { main: `${n(h.mains)} (${n(h.specials)})`, sub: nine };
    }
    case 'specials':
      return t.specials && !t.specials.length ? { main: n(h.mains), sub: 'numbers only' } : { main: `${n(h.mains)} (${n(h.specials)})`, sub: null };
    case 'jokerplus':
      return { main: `${n(h.left)}/${n(h.right)} (${n(h.sign)})`, sub: null };
    case 'pick3':
      // the admin also sees the old page's membership count; a user the digits in place only
      return { main: `${n(h.positional)} in place`, sub: mode === 'admin' ? `membership ${n(h.membership)} (the old Hits)` : null };
    case 'market': {
      const m = market?.models[row.name];
      const of = shape.slots.length || t.mains.length;
      return { main: `${n(m?.exact ?? h.mains)} of ${of}`, sub: m ? `within one bin ${n(m.adjacent)} · direction ${n(m.direction)} of ${n(m.positions)}` : null };
    }
    default:
      return { main: n(h.mains), sub: null };
  }
}

const BET_WORDS: [keyof NonNullable<Ticket['bets']>, string][] = [
  ['straight', 'straight'],
  ['box', 'box'],
  ['frontPair', 'front pair'],
  ['backPair', 'back pair'],
  ['consolation', 'consolation'],
];
function betsWon(t: Ticket): string | null {
  if (!t.bets) return null;
  const won = BET_WORDS.filter(([k]) => (t.bets?.[k] ?? 0) > 0).map(([k, w]) => `${w} ${unsigned(t.bets?.[k], 0)}`);
  return won.length ? `won: ${won.join(', ')} EUR` : 'no bet won';
}

function legendOf(shape: Shape, extras: boolean) {
  switch (shape.family) {
    case 'lotto':
      return [
        { mark: 'nbm', label: 'a drawn number' },
        { mark: 'nbb', label: 'the bonus ball' },
        ...(extras ? [{ mark: 'nbx', label: '7th-9th: the multi-pick extras' }] : []),
      ];
    case 'specials':
      return [{ mark: 'nbm', label: `a hit, among the numbers or the ${specialsLabel(shape).toLowerCase()}` }];
    case 'jokerplus':
      return [
        { mark: 'nbm', label: 'leading run' },
        { mark: 'nbr', label: 'trailing run' },
        { mark: 'nbb', label: 'the sign' },
      ];
    case 'pick3':
      return [
        { mark: 'nbm', label: 'the right digit in place' },
        { mark: 'nba', label: 'drawn, in another place' },
      ];
    case 'market':
      return [
        { mark: 'nbm', label: 'the right bin' },
        { mark: 'nba', label: 'one bin off' },
      ];
    default:
      return [{ mark: 'nbm', label: 'a drawn number' }];
  }
}

export default function TicketTable({ shape, rows, result, market, mode, currency, ranked, showTop, rankWhose = 'in that ranking' }: Props) {
  const scored = result !== null;
  if (!rows.length) return <div className="empty">No rows in this scope.</div>;
  const keno = shape.family === 'keno';
  const cols = columnsOf(shape, rows);
  // the prize-table games: the profit of one grid by the draw's own table, next to the hits (null: no table, or not a
  // full grid - an RL ticket stored before 3 Nov 2026 without its stars, dream or viking)
  const money_ = (shape.money || shape.prizes) && scored;
  const pnl = shape.family === 'market' && scored && market !== null;
  const hitsHead =
    shape.family === 'lotto' || shape.family === 'specials'
      ? `Hits${cols.extras ? ' · of 9' : ''}`
      : shape.family === 'jokerplus'
        ? 'Hits L/R (Z)'
        : shape.family === 'market'
          ? 'Exact'
          : 'Hits';
  return (
    <>
      <Scroll>
        <table className="tbl tix">
          <thead>
            <tr>
              <th>Model</th>
              <th className="rk" title={keno ? 'the ticket: its size, or the row\'s ranking (not played)' : 'the row\'s ticket'}>
                {keno ? 'Ticket' : '#'}
              </th>
              {headCells(shape, cols)}
              {scored ? <th>{hitsHead}</th> : null}
              {money_ ? <th className="num">Profit EUR</th> : null}
              {pnl ? <th className="num">P&amp;L {currency ?? ''}, long</th> : null}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, ri) =>
              row.tickets.map((t, i) => {
                const h = hitsOf(shape, row, t, market, mode);
                const m = market?.models[row.name];
                const ranking = keno && t.kind === 'ranking';
                return (
                  <tr key={`${ri}-${row.name}-${i}`} className={i === 0 ? 'first' : undefined}>
                    <NameCell row={row} mode={mode} ranked={ranked} showTop={showTop} rankWhose={rankWhose} first={i === 0} />
                    <td className="rk">{keno ? (ranking ? 'ranking' : t.mains.length) : i + 1}</td>
                    {bodyCells(shape, row, t, i, cols, result, market, mode)}
                    {scored ? (
                      <td className="hits">
                        <span className="strong">{keno ? plural(t.hits?.mains, 'hit') : h.main}</span>
                        {!keno && h.sub ? <span className="sub">{h.sub}</span> : null}
                      </td>
                    ) : null}
                    {money_ ? (
                      <td className="num hits">
                        {ranking ? (
                          <span className="mut">not played</span>
                        ) : shape.prizes && !isNum(t.profit) ? (
                          <span className="mut" title="no prize table for this draw, or the ticket is not a full grid (an RL ticket before 3 Nov 2026 has no stars, dream or viking number)">
                            {DASH}
                          </span>
                        ) : (
                          <>
                            <span className={isNum(t.profit) && t.profit > 0 ? 'strong' : undefined}>{money(t.profit)}</span>
                            <span className="sub">
                              stake {unsigned(t.stake)}
                              {shape.family === 'pick3' ? ` · ${betsWon(t)}` : ''}
                            </span>
                          </>
                        )}
                      </td>
                    ) : null}
                    {pnl ? (
                      <td className="num hits">
                        {m ? money(m.pnlCash) : DASH}
                        {m ? <span className="sub">{plural(m.trades, 'long position')}</span> : null}
                      </td>
                    ) : null}
                  </tr>
                );
              }),
            )}
          </tbody>
        </table>
      </Scroll>
      <div className="card-b">
        <Legend items={keno ? [{ mark: 'nbm', label: 'a drawn number' }] : legendOf(shape, cols.extras > 0)} />
      </div>
    </>
  );
}
