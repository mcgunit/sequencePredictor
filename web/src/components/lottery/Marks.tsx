import type { ReactNode } from 'react';
import type { Backtest, Standing } from '../../workbench';

// A row's backtest record (roadmap item 13) and how long it has held its place (roadmap item 16), in plain words.
// 29 Nov 2026: labelled lines, one figure each. The chips of 24 and 28 Nov put three counts on one line (draws
// played, months backtested, draws in a row) and a percentage or a strip beside them; each needed explaining.
// Nothing here is a verdict: the tooltips carry what was counted and its limits.

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const monthName = (m: string) => `${MONTHS[Number(m.slice(5, 7)) - 1] ?? m} ${m.slice(0, 4)}`;

// "profit in 2 of 9 months" | "no month outside the tuning window yet (first: Jan 2027)" | "not done yet" | "too slow to run"
// | "not backtested for this type of model" (a row the record does not cover, 23 Dec 2026: the server's words)
export function backtestWords(b: Backtest | null): string {
  if (!b) return 'not done yet';
  if (b.inProfit !== null && b.months !== null) return `profit in ${b.inProfit} of ${b.months} month${b.months === 1 ? '' : 's'}${b.changed ? ' (settings changed since)' : ''}`;
  // backtested, but its settings were chosen on every one of those months (23 Dec 2026): nothing to count yet
  if (b.tested) return `no month outside the tuning window yet${b.firstClean ? ` (first: ${monthName(b.firstClean)})` : ''}`;
  if (b.uncovered) return b.text;
  return b.slow ? 'too slow to run' : 'not done yet';
}
export const backtestTip = (b: Backtest | null): string => (b ? `Backtest: ${b.text}. ${b.detail}` : '');
// Every backtested month by its short name, bold when it ended in profit; a month the settings were chosen on is greyed
// and does not count (23 Dec 2026). The hover says which month and why.
export function MonthStrip({ b }: { b: Backtest | null }) {
  if (!b || !b.leftOut || !b.strip.length) return null;
  return (
    <span className="btm">
      {b.strip.map((m) => {
        const result = m.profit ? 'profit' : 'no profit';
        const why = m.counts ? 'counts' : `not counted, ${m.tuned ? 'the settings were tuned on it' : 'the settings may have been chosen on it'}`;
        return (
          <span key={m.month} className={`${m.profit ? 'up' : ''}${m.counts ? '' : ' off'}`} title={`${monthName(m.month)}: ${result} (${why})`}>
            {MONTHS[Number(m.month.slice(5, 7)) - 1]}
          </span>
        );
      })}
    </span>
  );
}
// "9 draws in a row" | "1 draw (new)" | "not tracked yet"
export function heldWords(s: Standing | null): string {
  if (!s || !s.tracked || s.streak === null) return 'not tracked yet';
  return s.streak === 1 ? '1 draw (new)' : `${s.streak} draws in a row`;
}
export const heldTip = (s: Standing | null): string => (s ? (s.detail === s.text ? s.text : `${s.text}. ${s.detail}`) : '');

// One of Home's five rows: the one fact beside the name, with the backtest in the tooltip
export function TopFact({ backtest, standing }: { backtest: Backtest | null; standing: Standing | null }) {
  const tracked = standing && standing.tracked && standing.streak !== null;
  const tip = [tracked ? heldTip(standing) : '', backtest ? `Backtest: ${backtestWords(backtest)}.` : ''].filter(Boolean).join(' ');
  if (!tracked) return null;
  return (
    <span className="fact" title={tip}>
      {' · '}
      {standing.streak === 1 ? 'new in the top 5' : `in the top 5 for ${standing.streak} draws`}
    </span>
  );
}

// Labelled lines under a name: [label, value, tooltip]
export function Facts({ lines }: { lines: [string, ReactNode, string?][] }) {
  return (
    <span className="facts">
      {lines.map(([label, value, tip]) => (
        <span key={label} className="fl" title={tip || undefined}>
          <span className="k">{label}</span>
          <span className="v">{value}</span>
        </span>
      ))}
    </span>
  );
}
