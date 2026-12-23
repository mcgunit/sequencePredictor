import { getAdminTuningGame, type GateRow, type GateSide, type TuningGameView } from '../../api';
import { DASH, count, day, fixed, isNum, perUnit, short, signedFixed, weekday } from '../../format';
import { useLoad } from '../../hooks/useLoad';
import Drawer, { Section } from '../../components/admin/Drawer';
import Chip from '../../components/admin/Chip';
import { Legend } from '../../components/admin/Card';
import DotStrip, { Axis, niceScale } from '../../components/admin/DotStrip';
import { Failed, Loading } from '../../components/admin/States';
import { isMarketGame, joinParts, units } from './bits';
import { IN_SAMPLE, OUT_OF_SAMPLE, kText, kindLong, letterOf, marginKOf, marginText } from './gates';

// One game's tuning gates (GET /api/admin/tuning/:game): one line per tuned row - the decision, the default ◆, the
// incumbent ○ with ± 1 SE and the challenger ● on one axis per tuner and score kind, the bar the challenger had to
// clear, the score kind with its window and trials, and the row's last four weekends as letters. The scores are the
// tuners' own gate scores, never hits per draw; keno's capped profit is above a fair ticket, with the raw profit per bet
// next to it. The two kinds of score are labelled (22 Dec 2026): the three on the axis are in-sample - the window the
// decision is taken on - and each row says what its served set scores out of sample, on the draws after its install.
export default function TuningDrawer({ game, onClose }: { game: string; onClose: () => void }) {
  const load = useLoad(() => getAdminTuningGame(game), [game]);
  const d = load.kind === 'ok' ? load.data : null;
  return (
    <Drawer
      title={game}
      sub={
        d
          ? `${d.group} · tuning gates · weekend of ${weekday(d.weekend)} · ${d.rows.length} rows`
          : `${isMarketGame(game) ? 'Markets' : 'Lottery'} · tuning gates`
      }
      onClose={onClose}
    >
      {load.kind === 'loading' ? <Loading /> : null}
      {load.kind === 'error' ? <Failed error={load.error} retry={load.retry} bare /> : null}
      {d ? <Body d={d} /> : null}
    </Drawer>
  );
}

function Body({ d }: { d: TuningGameView }) {
  // one axis per tuner and score kind: two kinds are never on one scale
  const groups: { key: string; tuner: string; kind: string | null; rows: GateRow[] }[] = [];
  d.rows.forEach((r) => {
    const key = `${r.tuner}|${r.kind ?? ''}`;
    const g = groups.find((x) => x.key === key);
    if (g) g.rows.push(r);
    else groups.push({ key, tuner: r.tuner, kind: r.kind, rows: [r] });
  });
  if (d.untuned && !d.rows.length) {
    return (
      <section className="dsec">
        <p className="line">Not tuned yet: no tuner has written this game&apos;s settings, so its rows run on their defaults until the next tuning weekend (every fourth Saturday).</p>
      </section>
    );
  }
  return (
    <>
      <section className="dsec">
        <p className="line">
          <b>{d.replaced}</b> replaced · {d.kept} kept · {d.reverted} reverted on the weekend of {weekday(d.weekend)}
          {d.notThisWeekend ? ` · ${d.notThisWeekend} rows last decided on an earlier weekend (not counted)` : ''}
        </p>
        <Legend
          items={[
            { mark: 'dia', label: `default (${IN_SAMPLE})` },
            { mark: 'hol', label: `incumbent (${IN_SAMPLE})` },
            { mark: 'se', label: '± 1 SE of the incumbent' },
            { mark: 'dot', label: `challenger (${IN_SAMPLE})` },
            { mark: 'tick', label: 'bar: the higher of incumbent and default, each + its margin' },
          ]}
        />
        <p className="line">
          <b>In-sample</b>: all three scores are taken on the window the decision is made on. The incumbent was picked on nearly the same draws, so it
          keeps the luck it was picked for: an incumbent above its default is not evidence that it is better. <b>Out-of-sample</b>: each row&apos;s last line
          gives what its served set scores on the draws dated after the record that installed it, once 20 of them were scored - the figure to judge a
          served set by. A record from before 22 Dec 2026 does not say when its set was installed, so that count starts at the first record that does.
        </p>
        <p className="line">
          Each score is its tuner&apos;s gate score over the gate window, not hits per draw: a bound is the mean minus one standard error, so it sits below the
          row&apos;s own mean; the quantum tuner&apos;s holdout scores are means on its own holdout. &quot;Over the bar&quot; is the gain that decided, in standard errors
          of the challenger&apos;s score; &quot;over the incumbent&quot; is the one the under-1-SE count reads. The gate window counts backtest days, one per {d.unit === 'draws' ? 'draw' : d.unit === 'weeks' ? 'week' : d.unit === 'trading days' ? 'trading day' : 'day'} of {d.game}.
          {d.rows.some((r) => isNum(r.challenger.fairPerBet))
            ? ' A capped-profit score here is the capped profit per bet above a fair ticket of the same size (its own capped value per bet is given): a positive score is not money won, and the raw, uncapped profit per bet stands next to it.'
            : ''}
          {d.rows.some((r) => isNum(r.lockboxDays) && r.lockboxDays > 0)
            ? ' The lockbox days (lockbox.json) are never scored: a row tuner leaves them out of its window, the quantum tuner out of the table it cuts its holdout from.'
            : ''}
        </p>
        <p className="line">
          Last tuning weekends, newest first: {d.weekends.length ? d.weekends.map((w) => weekday(w)).join(' · ') : DASH} · R replaced · K kept · V reverted · – not decided
          that weekend · ? not read
          {d.historyError ? ` · earlier weekends not available: ${d.historyError}` : ''}
        </p>
      </section>
      {groups.map((g) => (
        <Group key={g.key} tuner={g.tuner} kind={g.kind} rows={g.rows} d={d} />
      ))}
    </>
  );
}

function Group({ tuner, kind, rows, d }: { tuner: string; kind: string | null; rows: GateRow[]; d: TuningGameView }) {
  const values = rows.flatMap((r) => [
    r.default.score,
    r.challenger.score,
    r.bar,
    isNum(r.incumbent.score) && isNum(r.incumbent.se) ? r.incumbent.score - r.incumbent.se : r.incumbent.score,
    isNum(r.incumbent.score) && isNum(r.incumbent.se) ? r.incumbent.score + r.incumbent.se : r.incumbent.score,
  ]);
  const { scale, ticks } = niceScale(values);
  // the margin chip: the rows by the k of their margin in standard errors (1, 2.5 for the quantum tuner since 27 Oct
  // 2026), a row that asked for k but had no challenger SE counted at its k - kept for want of one, not "any gain"
  const marginSeCounts: Record<string, number> = {};
  rows.forEach((r) => {
    const k = marginKOf(r);
    if (k !== null) marginSeCounts[kText(k)] = (marginSeCounts[kText(k)] ?? 0) + 1;
  });
  const margins = {
    n: rows.length,
    marginZero: rows.filter((r) => !(isNum(r.margin) && r.margin > 0) && !(isNum(r.marginK) && r.marginK > 0)).length,
    marginOneSe: rows.filter((r) => isNum(r.marginSe) && Math.abs(r.marginSe - 1) < 0.01).length,
    marginSeCounts,
    // the rows whose k sits on top of the selection term (since 22 Dec 2026)
    selectionAware: rows.filter((r) => isNum(r.marginTotalSe) && isNum(r.marginK) && r.marginK > 0).length,
  };
  // a keno capped-profit group: every score above a fair ticket of this capped value per bet
  const fair = rows.map((r) => r.challenger.fairPerBet).find(isNum) ?? null;
  return (
    <Section
      title={`${tuner} · ${kindLong(kind, fair)}`}
      aside={
        <>
          <Chip kind="flat">{marginText(margins)}</Chip>
          <Chip kind="flat">
            {rows.length} row{rows.length === 1 ? '' : 's'}
          </Chip>
        </>
      }
    >
      <div className="gates">
        <div className="gate axrow">
          <span />
          <Axis scale={scale} ticks={ticks} />
        </div>
        {rows.map((r) => (
          <GateLine key={r.row} r={r} scale={scale} grid={ticks.map((t) => t.at)} d={d} />
        ))}
      </div>
    </Section>
  );
}

// The gate window and, since 26 Oct 2026, the lockbox days no score counts: a row tuner withheld them from its window
// ("window 90 draws: 68 scored - 22 lockbox draws withheld"); the quantum tuner took them out of its score table before
// cutting its holdout, so its window holds none. An older record has no count and reads as before.
function windowOf(r: GateRow, unit: string): string {
  if (!isNum(r.windowDays)) return '';
  const window = `window ${count(r.windowDays, unit)}`;
  if (!isNum(r.lockboxDays) || r.lockboxDays <= 0) return window;
  const n = `${r.lockboxDays} lockbox ${r.lockboxDays === 1 ? perUnit(unit) : units(unit)}`;
  return r.lockboxFrom === 'table'
    ? `${window} · ${n} left the table before the split, none in the window`
    : `${window}: ${r.windowDays - r.lockboxDays} scored - ${n} withheld`;
}
// a side scored on other days than the window's scored ones (the window less a row tuner's lockbox days)
const scoredDays = (r: GateRow) => (isNum(r.windowDays) && isNum(r.lockboxDays) && r.lockboxFrom === 'window' ? r.windowDays - r.lockboxDays : r.windowDays);
const sideDays = (name: string, s: GateSide, r: GateRow) => (isNum(s.days) && isNum(r.windowDays) && s.days !== scoredDays(r) ? `${name} scored on ${s.days} of ${r.windowDays}` : '');
const se = (v: number | null) => (isNum(v) ? `${signedFixed(v, 2)} SE` : DASH);
// the margin in score units and in the challenger's standard errors (2.5 for the quantum tuner since 27 Oct 2026); a
// row that asked for k SE but whose challenger had no SE was kept for want of one (TuningGate fails closed). A run
// without a scored trial records its k too, with no challenger at all - kept for that reason, not for an SE
// Since 22 Dec 2026 the k sits on top of the selection term - what the best of the run's N trials gains by being chosen -
// and both are standard errors of the difference against the reference: "(margin 0.1212 = 1.42 for the best of 8 trials
// + 1 SE, of the paired difference)"; the basis is said when it is not the paired one. On a short paired window the sum
// is widened to the Student-t value for the days compared (the record's factor), and the line says to what
function marginWords(r: GateRow): string {
  if (isNum(r.marginK) && r.marginK > 0 && !isNum(r.marginSe)) {
    const asked = `margin ${kText(r.marginK)} SE asked`;
    if (!isNum(r.challenger.score)) return `(${asked}, no trial scored this run)`;
    return r.decision === 'kept' ? `(${asked}, the challenger has no SE: kept)` : `(${asked}, the challenger has no SE)`;
  }
  if (isNum(r.margin) && r.margin > 0 && isNum(r.marginTotalSe) && isNum(r.marginK) && r.marginK > 0) {
    const n = isNum(r.nTrials) ? r.nTrials : null;
    const selection = isNum(r.selectionSe) && r.selectionSe > 0 ? `${fixed(r.selectionSe, 2)} for the best of ${n ?? 'its'} trials + ` : '';
    const basis =
      r.marginBasis === 'paired' ? 'of the paired difference'
      : r.marginBasis === 'unpaired' ? 'of the unpaired difference (no shared day series)'
      : r.marginBasis === 'own' ? 'of the challenger’s own score (the reference has no SE)'
      : 'of the difference';
    const sides = [r.margins?.incumbent, r.margins?.default].filter((m): m is NonNullable<typeof m> => Boolean(m) && isNum(m?.factor));
    const widest = sides.length ? sides.reduce((a, b) => ((b.factor ?? 0) > (a.factor ?? 0) ? b : a)) : null;
    const widened =
      widest && isNum(widest.factor) && widest.factor - r.marginTotalSe >= 0.005
        ? `, widened to ${fixed(widest.factor, 2)} SE${isNum(widest.days) ? ` for ${widest.days} paired days` : ''}`
        : '';
    return `(margin ${fixed(r.margin)} = ${selection}${kText(r.marginK)} SE, ${basis}${widened})`;
  }
  if (isNum(r.margin) && r.margin > 0) return `(margin ${fixed(r.margin)}${isNum(r.marginSe) ? ` = ${kText(r.marginSe)} SE` : ''})`;
  return '(margin 0)';
}
// What the served set scores out of sample, in one line: its score on the draws dated after its install once enough
// were scored; until then how many there are; on a record from before 22 Dec 2026, that it was not followed yet
function oosWords(r: GateRow, unit: string): string {
  const head = `served set, ${OUT_OF_SAMPLE}`;
  if (!r.oos && !r.installed) return `${head}: not recorded yet - this record is from before 22 Dec 2026, the count starts at the row's next decision`;
  if (r.decision !== 'kept') return `${head}: not yet - installed by this decision, ${r.oos?.needed ?? 20} scored ${units(unit)} needed`;
  const o = r.oos;
  if (!o) return `${head}: not yet`;
  const since = o.since ? ` since ${day(o.since)}${o.kind === 'first seen' ? ' (first followed then)' : ''}` : '';
  if (isNum(r.servedScoreOos)) return `${head}: ${fixed(r.servedScoreOos)} (mean ${fixed(o.mean)} − 1 SE ${fixed(o.se)}) over ${count(o.days, unit)}${since}`;
  if (o.since) return `${head}: not yet - ${o.days} of ${o.needed} scored ${units(unit)}${since}`;
  return `${head}: not yet - ${o.reason ?? 'counted from this record on'}`;
}

function GateLine({ r, scale, grid, d }: { r: GateRow; scale: { min: number; max: number }; grid: number[]; d: TuningGameView }) {
  const inc = r.incumbent;
  const under = r.decision === 'replaced' && isNum(r.gainSe) && r.gainSe < 1;
  const short1 = short(r.row);
  return (
    <div className="gate">
      <span className="gh">
        {short1}
        <Chip kind={r.decision === 'replaced' ? 'hi' : 'flat'}>{r.decision}</Chip>
        {r.sitOut ? <Chip kind="flat">sits out</Chip> : null}
        {under ? <Chip kind="flat">under 1 SE over the incumbent</Chip> : null}
        {!r.thisWeekend ? <Chip kind="dim">decided {weekday(r.weekend)}</Chip> : null}
      </span>
      <DotStrip
        scale={scale}
        grid={grid}
        spans={[{ from: isNum(inc.score) && isNum(inc.se) ? inc.score - inc.se : null, to: isNum(inc.score) && isNum(inc.se) ? inc.score + inc.se : null, kind: 'se' }]}
        marks={[
          { at: r.bar, kind: 'tick' },
          { at: inc.score, kind: 'hollow' },
          { at: r.default.score, kind: 'diamond' },
          { at: r.challenger.score, kind: 'dot' },
        ]}
        label={`${short1}, in-sample scores: default ${fixed(r.default.score)}, incumbent ${fixed(inc.score)} plus or minus ${fixed(inc.se)}, challenger ${fixed(r.challenger.score)}, bar ${fixed(r.bar)}, ${r.decision}`}
      />
      <span className="gf">
        {joinParts([
          kindLong(r.kind, r.challenger.fairPerBet),
          windowOf(r, d.unit),
          sideDays('default', r.default, r),
          sideDays('incumbent', inc, r),
          sideDays('challenger', r.challenger, r),
          isNum(r.runTrials) ? `${r.runTrials} trials this run${isNum(r.studyTrials) ? ` (${r.studyTrials} in the study)` : ''}` : '',
          r.date ? `decided ${day(r.date)}` : '',
        ])}
        <br />
        {IN_SAMPLE}: ◆ {fixed(r.default.score)} ○ {fixed(inc.score)} ± {fixed(inc.se)} ● {fixed(r.challenger.score)} ± {fixed(r.challenger.se)} · bar {fixed(r.bar)}{' '}
        {marginWords(r)}: <b>{se(r.gainBarSe)} over the bar</b> · {se(r.gainSe)} over the incumbent
        <br />
        {oosWords(r, d.unit)}
        {r.decision === 'reverted' && r.revertMargin === 0 && isNum(r.default.score) && isNum(inc.score) && r.default.score > inc.score ? (
          <>
            <br />
            reverted: the untuned default scores above the incumbent - no margin, the default is not picked from trials
          </>
        ) : null}
        {r.sitOutReason ? (
          <>
            <br />
            {r.sitOut ? 'sits out' : 'sizing served'}: {r.sitOutReason}
          </>
        ) : null}
        {isNum(r.challenger.fairPerBet) ? (
          <>
            <br />
            raw profit per bet, uncapped, in EUR: ● {signedFixed(r.challenger.profitPerBet, 2)} ○ {signedFixed(r.incumbent.profitPerBet, 2)}
          </>
        ) : null}
        <br />
        <Letters history={r.history} weekends={d.weekends} />
        {r.why ? (
          <>
            <br />
            unattributed: {r.why}
          </>
        ) : null}
      </span>
    </div>
  );
}

function Letters({ history, weekends }: { history: (string | null)[]; weekends: string[] }) {
  if (!weekends.length) return <span className="mut">no weekend in git</span>;
  const words = weekends.map((w, i) => `${weekday(w)} ${history[i] ?? 'not decided'}`).join(', ');
  return (
    <span className="letters" role="img" aria-label={`last weekends: ${words}`}>
      {weekends.map((w, i) => (
        <span key={w} className="lt">
          <b>{letterOf(history[i] ?? null)}</b>
          <small>{day(w)}</small>
        </span>
      ))}
    </span>
  );
}
