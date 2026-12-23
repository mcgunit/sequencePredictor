import { useState } from 'react';
import { getAdminTraderRules, normTraderTry, type TraderRuleSet, type TraderTry, type TraderTrySide } from '../../../api';
import { Card, Scroll } from '../../../components/admin/Card';
import Confirm from '../../../components/admin/Confirm';
import Toast from '../../../components/admin/Toast';
import { DASH, day, money, plural, share as shareText, signClass, stamp } from '../../../format';
import { useLoad } from '../../../hooks/useLoad';
import { useSend } from '../../../hooks/useSend';
import type { Workbench } from '../../../workbench';

// The paper trader's rules (1 Dec 2026; traderRules.js, src/MarketTrader.py): what they are now, a replay of the
// trader's record under other values (read-only), and serving them. A served change counts from the next decision
// on; what is in the record stays as it was booked. There is no tuner for these rules: the record is too short.
type Form = { persist: string; stop: string; trail: string; take: string; longest: string };
const share = (v: number | null) => (v === null ? '' : String(Math.round(v * 10000) / 100));
const formOf = (r: TraderRuleSet): Form => ({ persist: String(r.persist), stop: share(r.stop), trail: r.trail ? 'yes' : 'no', take: share(r.take), longest: String(r.longest) });
const stopText = (r: TraderRuleSet) => (r.stop === null ? 'off' : `${share(r.stop)}%${r.trail ? ', follows the price' : ', fixed at the buy price'}`);
const lineOf = (r: TraderRuleSet) =>
  `buy after ${plural(r.persist, 'up day')} · stop ${stopText(r)} · sell limit ${r.take === null ? 'off' : `${share(r.take)}%`} · longest hold ${r.longest} days`;
const same = (a: TraderRuleSet, b: TraderRuleSet) => a.persist === b.persist && a.stop === b.stop && a.trail === b.trail && a.take === b.take && a.longest === b.longest;

// The form as rules, or the first field that is not a value
function parse(f: Form): { rules?: TraderRuleSet; error?: string } {
  const whole = (text: string, label: string, min: number, max: number) => {
    const n = Number(text);
    return text.trim() !== '' && Number.isInteger(n) && n >= min && n <= max ? n : `${label}: a whole number from ${min} to ${max}`;
  };
  const part = (text: string, label: string, max: number) => {
    if (text.trim() === '') return null;
    const n = Number(text);
    return Number.isFinite(n) && n >= 1 && n <= max ? Math.round(n * 100) / 10000 : `${label}: from 1 to ${max} percent, or empty for off`;
  };
  const persist = whole(f.persist, 'Up days before a buy', 1, 10);
  const stop = part(f.stop, 'Stop', 50);
  const take = part(f.take, 'Sell limit', 100);
  const longest = whole(f.longest, 'Longest hold', 1, 365);
  const bad = [persist, stop, take, longest].find((x) => typeof x === 'string');
  if (typeof bad === 'string') return { error: bad };
  return { rules: { persist: persist as number, stop: stop as number | null, trail: f.trail === 'yes', take: take as number | null, longest: longest as number } };
}

export default function TraderRulesCard({ w }: { w: Workbench }) {
  const load = useLoad(() => getAdminTraderRules(w.market), [w.market]);
  const sender = useSend(() => load.kind !== 'loading' && load.retry());
  const [form, setForm] = useState<Form | null>(null);
  const [result, setResult] = useState<TraderTry | null>(null);
  const [ask, setAsk] = useState<'serve' | 'builtin' | null>(null);
  const d = load.kind === 'ok' ? load.data : null;
  const f = form ?? (d ? formOf(d.next) : null);
  const parsed = f ? parse(f) : {};
  const set = (k: keyof Form) => (ev: { target: { value: string } }) => { setForm({ ...(f as Form), [k]: ev.target.value }); setResult(null); };
  const replay = async () => {
    if (!parsed.rules) return;
    const done = await sender.send<{ ok: true; message: string; result?: unknown }>(`/api/admin/trader-rules/${w.market}/try`, { rules: parsed.rules });
    if (done) setResult(normTraderTry(done.result));
  };
  const serve = async () => {
    const body = ask === 'builtin' ? { builtin: true } : { rules: parsed.rules };
    const done = await sender.send(`/api/admin/trader-rules/${w.market}/serve`, body);
    if (done) { setAsk(null); setForm(null); setResult(null); }
  };
  const cell = (s: TraderTrySide, pick: (x: TraderTrySide) => string, cls?: (x: TraderTrySide) => string) => <td className={`num ${cls ? cls(s) : ''}`}>{pick(s)}</td>;
  const rows: [string, (x: TraderTrySide) => string, ((x: TraderTrySide) => string)?][] = [
    ['Result', (x) => `${money(x.total)} ${w.currency}`, (x) => signClass(x.total)],
    ['Positions', (x) => String(x.positions)],
    ['Sold with a gain', (x) => String(x.wins)],
    ['Days in the market', (x) => `${x.daysIn} of ${x.daysPossible}`],
    // against chance (22 Dec 2026): the share of the shifted reruns beaten, only where the record can be read
    ['Against chance', (x) => (x.randomBeaten !== null ? shareText(x.randomBeaten) : x.randomShifted && x.positions ? 'too short to read' : DASH)],
    ...(result && (result.served.allPositions !== result.served.positions || result.tried.allPositions !== result.tried.positions)
      ? [['With the short positions', (x: TraderTrySide) => `${money(x.allTotal)} ${w.currency} · ${x.allPositions}`] as [string, (x: TraderTrySide) => string]] : []),
  ];
  return (
    <Card
      id="trader-rules"
      title="Trader rules"
      help="The paper trader buys when the day call has been up for the set number of days and the week and month calls are up, and sells when the week and month calls are both down, at the stop, at the sell limit or after the longest hold. Replay shows what the trader's record would have been under other values; nothing changes until you serve them. Served rules count from the next decision on: what is already in the record stays as it was booked."
      meta={d?.record ? [`record since ${day(d.record.from)}`, plural(d.record.days, 'day')] : ['no trader record yet']}
      flush
    >
      {load.kind === 'loading' ? <p className="note">Loading the rules…</p> : null}
      {load.kind === 'error' ? <p className="note">The rules could not be read: {load.error.message}</p> : null}
      {d && f ? (
        <div className="tr-rules">
          <dl className="kv">
            <dt>Now</dt>
            <dd>{lineOf(d.served)}{same(d.served, d.builtin) ? <span className="sub">the built-in rules</span> : null}</dd>
            {!same(d.served, d.next) ? (
              <>
                <dt>Coming</dt>
                <dd>{lineOf(d.next)}<span className="sub">from the decision of {day(d.changes[d.changes.length - 1]?.from)} on</span></dd>
              </>
            ) : null}
          </dl>
          <div className="tr-form">
            <label className="field">
              <span>Up days before a buy</span>
              <input value={f.persist} onChange={set('persist')} inputMode="numeric" autoComplete="off" />
            </label>
            <label className="field">
              <span>Stop, %</span>
              <input value={f.stop} onChange={set('stop')} inputMode="decimal" autoComplete="off" placeholder="off" />
            </label>
            <label className="field">
              <span>Stop follows the price</span>
              <select value={f.trail} onChange={set('trail')}>
                <option value="yes">yes</option>
                <option value="no">no, fixed at the buy price</option>
              </select>
            </label>
            <label className="field">
              <span>Sell limit, %</span>
              <input value={f.take} onChange={set('take')} inputMode="decimal" autoComplete="off" placeholder="off" />
            </label>
            <label className="field">
              <span>Longest hold, days</span>
              <input value={f.longest} onChange={set('longest')} inputMode="numeric" autoComplete="off" />
            </label>
          </div>
          {parsed.error ? <p className="ferr">{parsed.error}</p> : null}
          {sender.error && !ask ? <p className="ferr">{sender.error}</p> : null}
          <div className="pc-acts">
            <button type="button" className="btn" disabled={!parsed.rules || sender.busy || !d.record} onClick={() => void replay()}>
              {sender.busy && !ask ? 'Replaying…' : 'Replay with these rules'}
            </button>
            <button type="button" className="btn" disabled={!parsed.rules || parsed.rules.take !== null || same(parsed.rules, d.next)} onClick={() => { sender.reset(); setAsk('serve'); }}>
              Serve these rules
            </button>
            {!same(d.next, d.builtin) ? (
              <button type="button" className="btn" onClick={() => { sender.reset(); setAsk('builtin'); }}>
                Back to the built-in rules
              </button>
            ) : null}
            <span className="mut">
              {!d.record ? 'Replay needs a trader record: it comes with the next run.'
                : parsed.rules && parsed.rules.take !== null ? 'A sell limit can be replayed, not served: the users\u2019 card has no instruction for it yet.'
                  : `A change counts from ${day(d.nextDay)}.`}
            </span>
          </div>
          {result ? (
            <>
              <Scroll>
                <table className="tbl">
                  <thead>
                    <tr>
                      <th>{day(result.from)} to {day(result.to)}</th>
                      <th className="num">As served</th>
                      <th className="num">These rules</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map(([label, pick, cls]) => (
                      <tr key={label}>
                        <td>{label}</td>
                        {cell(result.served, pick, cls)}
                        {cell(result.tried, pick, cls)}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </Scroll>
              <p className="note">
                Holding everything over these days: {money(result.served.hold)} {w.currency}. The record is {plural(result.days, 'day')}: too few to choose rules from, and rules picked
                because they did best here are fitted to these days.
              </p>
            </>
          ) : null}
          {d.changes.length ? (
            <Scroll>
              <table className="tbl">
                <thead>
                  <tr>
                    <th>From</th>
                    <th>Rules</th>
                    <th className="hide-sm">Set</th>
                  </tr>
                </thead>
                <tbody>
                  {[...d.changes].reverse().map((c) => (
                    <tr key={`${c.from}-${c.at}`}>
                      <td>{day(c.from)}{c.pending ? <span className="sub">not in the record yet</span> : null}</td>
                      <td>{c.builtin ? 'the built-in rules' : lineOf(c.rules)}{c.note ? <span className="sub">{c.note}</span> : null}</td>
                      <td className="hide-sm">{c.by ?? DASH}{c.at ? ` · ${stamp(c.at)}` : ''}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Scroll>
          ) : null}
        </div>
      ) : null}
      {ask && d ? (
        <Confirm
          title={ask === 'builtin' ? `Back to the built-in ${w.market} rules` : `Serve these ${w.market} rules`}
          lines={[
            ask === 'builtin' ? lineOf(d.builtin) : parsed.rules ? lineOf(parsed.rules) : null,
            `They count from the decision of ${day(d.nextDay)} on. Positions and decisions already in the record stay as they were booked.`,
            'An open position gets the new stop, sell limit and longest hold from that day.',
            'Users see the result on their page: the trader card follows these rules.',
          ]}
          action={ask === 'builtin' ? 'Use the built-in rules' : 'Serve these rules'}
          busy={sender.busy}
          error={sender.error}
          onConfirm={() => void serve()}
          onCancel={() => setAsk(null)}
        />
      ) : null}
      <Toast toast={sender.toast} onClose={sender.dismiss} />
    </Card>
  );
}
