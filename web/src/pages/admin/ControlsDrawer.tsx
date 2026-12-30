import { getAdminControlsGame, type ControlsGameView, type Interval, type Q0Past, type Q2Sees } from '../../api';
import { DASH, count, day, dayYear, fixed, perUnit, short, signedFixed, stamp, weekday } from '../../format';
import { useLoad } from '../../hooks/useLoad';
import Drawer, { Section } from '../../components/admin/Drawer';
import Chip from '../../components/admin/Chip';
import { Legend, Scroll } from '../../components/admin/Card';
import DotStrip, { Axis, niceScale, type Scale } from '../../components/admin/DotStrip';
import { ordinal } from '../../components/admin/Streak';
import { Failed, Loading } from '../../components/admin/States';
import { Q2_RANK_ONE_IN, correctedText, freshText, isMarketGame, liveCount, nullWord, oneControlText, pText, tableNote, units } from './bits';
import { hmmFeaturesText } from '../../components/draws/text';

// One game's four controls in full (GET /api/admin/controls/:game): Q0's row tests, every tested row with its p and its
// fresh record (the old null band below them as context, with both fair-history controls and each row's own level), Q2
// per seed (from rule 7 on the real draws per seed, the controls per history), the feature-control variants as numbers,
// and for a market game the rows against the reference and uniform
// with the regimes.
export default function ControlsDrawer({ game, onClose }: { game: string; onClose: () => void }) {
  const load = useLoad(() => getAdminControlsGame(game), [game]);
  const d = load.kind === 'ok' ? load.data : null;
  return (
    <Drawer
      title={game}
      sub={
        d
          ? `${d.group} · all four controls · ${weekday(d.q2?.at ?? d.q0.band?.at ?? null)} · report ${stamp(d.rankingAt)} · Brussels time`
          : isMarketGame(game)
            ? 'Markets · all four controls'
            : 'Lottery · all four controls'
      }
      onClose={onClose}
    >
      {load.kind === 'loading' ? <Loading /> : null}
      {load.kind === 'error' ? <Failed error={load.error} retry={load.retry} bare /> : null}
      {d ? (
        <>
          <Q0Section d={d} />
          <Q2Section d={d} />
          <FcSection d={d} />
          <RowsSection d={d} />
        </>
      ) : null}
    </Drawer>
  );
}

const BASELINES = ['random', 'global_frequency', 'column_frequency'];

// Q0 (27 Oct 2026): every row the test reads - the family, lowest p first, and any followed or judged row - each with
// its own figures on its line; then the old band as context, nothing read against it.
// 22 Dec 2026 (src/RowChance.py), each only on a report that carries it:
//   pick3      the hits are digits in place (test.series: the day the scale changed), and the column says so
//   markets    a Forward column beside the block p - the row's hits on its own day minus the same ticket's on the next
//              days, with its p, how far the row leans on days it has seen (seen - unseen) and the row against
//              yesterday's outcome played today. Recorded: the block p stays the flag's and the verdict's test.
//   verdicts   re-testable: a row's earlier verdicts under its line, "not confirmed" with its power (bits.freshText)
//   a method change: the day a row's flags and follow-ups read from
function Q0Section({ d }: { d: ControlsGameView }) {
  const q = d.q0;
  const t = q.test;
  const vs = nullWord(t?.method);
  const inPlace = d.game === 'pick3' && Boolean(t?.series);
  const hitsHead = inPlace ? `In place per ${perUnit(d.unit)}` : `Hits per ${perUnit(d.unit)}`;
  const forward = t?.forward ?? null;
  const levels = t?.verdictLevels ?? [];
  const help = !t ? undefined : (
    <>
      {inPlace ? `Pick3 hits are digits in place (rule of ${day(t.series)}, applied to every stored draw): a digit counts in its own position only, 0.3 per draw by chance. Flags and verdicts taken on the digits shared were dropped and the Sundays tested again. ` : ''}
      {forward !== null
        ? `The block p is conservative for a row that follows recent outcomes: shuffled, its tickets meet days they were made from, so the shuffled level sits above what a row without skill reaches and p leans to 1. Forward: the row's hits on its own ${perUnit(d.unit)} minus the same ticket's on the next ${forward}, which it cannot have seen, with a one-sided sign-flip p; ${t.forwardUnder ?? 0} of ${t.family} compared rows read under 5% there. Seen − unseen: the ticket's hits on the ${forward} ${units(d.unit)} before its own minus those after - large for a row that follows recent outcomes. The forward p is recorded beside the block p and decides nothing yet: flags and verdicts stay on the block p until both have run side by side. `
        : ''}
      {levels.length
        ? `A followed row is judged on new live ${units(d.unit)} only: as many as give ${Math.round((t.powerWanted ?? 0.5) * 100)}% power at +${Math.round((t.edge ?? 0.2) * 100)}% hits, at least ${t.minVerdict ?? DASH}, at most a year of the game's ${units(d.unit)} (${t.maxVerdict ?? DASH}). "Not confirmed" is not "random": the power beside it says how often that verdict would have confirmed a row with the stated edge. After it the row can be flagged again, on the ${units(d.unit)} after that verdict only, and is judged at a stricter level each time (${levels.join(', ')}). A verdict taken on fewer than ${count(t.minDraws, d.unit)} was reopened. When a row's method changes, its flags and follow-ups read from the first ${perUnit(d.unit)} of the new method.`
        : ''}
    </>
  );
  return (
    <Section
      title="Q0 chance per row"
      help={help}
      aside={
        t && t.family ? (
          <>
            <Chip kind="flat">
              {t.under} of {t.family} under 5% · ≈{fixed(t.expected, 2)} by chance
            </Chip>
            <Chip kind="flat">{t.holds} hold</Chip>
            {/* only a confirmed row is coloured */}
            <Chip kind={t.confirmed ? 'hi' : 'flat'}>
              {t.confirmed} confirmed · {t.followed} followed
            </Chip>
          </>
        ) : (
          <Chip kind="dim">{!t ? 'no row test' : `too few live ${units(d.unit)}`}</Chip>
        )
      }
    >
      {!t ? (
        <p className="line">No row test for this game in the report of {stamp(d.rankingAt)}: {q.error ?? 'not in the report'}.</p>
      ) : (
        <p className="line">
          {t.method === 'permutation'
            ? `Each row's hits per ${perUnit(d.unit)} on its live ${units(d.unit)} against its own tickets shuffled among them within blocks of ${t.block ?? 7}, the outcomes fixed (${t.permutations ?? DASH} permutations): the bins a few ${units(d.unit)} favour stay with them; a row that times the volatility regime within a block can still pass.`
            : `Each row's hits per ${perUnit(d.unit)} on its live ${units(d.unit)} against what fair draws give its own tickets, computed exactly.`}{' '}
          {t.family
            ? `${t.family} of ${q.allRows} rows have ≥ ${count(t.minDraws, d.unit)} live and are compared (Holm over them).`
            : `No row has ${count(t.minDraws, d.unit)} live yet (the most: ${t.liveMax}): none is tested.`}{' '}
          {q.ranking === 'profit' ? `Ranks on a profit bound: tested on hits, information only${q.leader ? `; profit-bound leader ${short(q.leader.row)}` : ''}. ` : ''}
          Followed rows: Sundays tested through {weekday(t.checkedThrough)}
          {t.stored?.startsWith('read only') ? `, nothing kept this run (${t.stored.replace(/^read only:?\s*/, '') || 'read only'})` : ''}. Report {stamp(d.rankingAt)}.
        </p>
      )}
      {q.table.length ? (
        <Scroll>
          <table className="tbl">
            <thead>
              <tr>
                <th>Row</th>
                <th className="num hide-sm">Live</th>
                <th className="num">{hitsHead}</th>
                <th className="num hide-sm">{vs}</th>
                <th className="num">p</th>
                <th className="num hide-sm">Corrected</th>
                {forward !== null ? <th className="num hide-sm">Forward</th> : null}
                <th className="hide-sm">New {units(d.unit)}</th>
              </tr>
            </thead>
            <tbody>
              {q.table.map((r) => (
                <tr key={r.row}>
                  <td className="w-name">
                    {short(r.row)}
                    <span className="sub show-sm">
                      {liveCount(r.live, d.unit)} vs {vs} {fixed(r.null)}
                      {r.inFamily ? ` · corrected ${correctedText(r.pHolm)}` : ''}
                    </span>
                    {r.fresh ? <span className="sub show-sm">{freshText(r.fresh, d.unit, t?.method, t?.verdictAlpha)}</span> : null}
                    {r.seriesBreak ? <span className="sub">method changed: flags read from {day(r.seriesBreak)}</span> : null}
                  </td>
                  <td className="num hide-sm">
                    {r.live}
                    {r.notLive || r.recovered ? (
                      <span className="sub">
                        {[r.recovered ? `${r.recovered} as saved before the close` : '', r.notLive ? `+${r.notLive} not live` : ''].filter(Boolean).join(' · ')}
                      </span>
                    ) : null}
                  </td>
                  <td className="num">{fixed(r.mean)}</td>
                  <td className="num hide-sm">{fixed(r.null)}</td>
                  <td className="num">
                    <b>{pText(r.p)}</b>
                  </td>
                  <td className="num hide-sm">{r.inFamily ? correctedText(r.pHolm) : <span className="mut">not compared</span>}</td>
                  {forward !== null ? (
                    <td className="num hide-sm">
                      {r.forward ? (
                        <>
                          p {pText(r.forward.p)}
                          <span className="sub">
                            own − next {signedFixed(r.forward.diff)} · seen − unseen {signedFixed(r.forward.gap)}
                          </span>
                          <span className="sub">
                            vs yesterday&apos;s outcome {signedFixed(r.forward.persistence.diff)}, p {pText(r.forward.persistence.p)}
                          </span>
                        </>
                      ) : (
                        <span className="fnt">{DASH}</span>
                      )}
                    </td>
                  ) : null}
                  <td className="hide-sm">
                    {r.fresh ? freshText(r.fresh, d.unit, t?.method, t?.verdictAlpha) : <span className="fnt">{DASH}</span>}
                    {r.fresh?.flagP !== null && r.fresh ? (
                      <span className="sub">
                        flagged on {count(r.fresh.flagDraws, d.unit)}: {fixed(r.fresh.flagMean)} vs {vs} {fixed(r.fresh.flagNull)}, p {pText(r.fresh.flagP)}
                        {r.fresh.flagForwardP !== null ? ` · forward p ${pText(r.fresh.flagForwardP)}` : ''}
                      </span>
                    ) : null}
                    {r.fresh && r.fresh.forwardP !== null ? (
                      <span className="sub">
                        verdict&apos;s forward p {pText(r.fresh.forwardP)} (own − next {signedFixed(r.fresh.forwardDiff)}), recorded
                      </span>
                    ) : null}
                    {(r.fresh?.past ?? []).map((x, i) => (
                      <span className="sub" key={i}>
                        {pastText(x, d.unit, vs)}
                      </span>
                    ))}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Scroll>
      ) : null}
      <BandContext d={d} />
    </Section>
  );
}

// A row's earlier verdict in one line (22 Dec 2026): "attempt 1: not confirmed on 10 draws · 1.200 vs fair 0.800 ·
// p 0.083 · draw of 12 Dec · too few draws: reopened".
function pastText(x: Q0Past, unit: string, vs: string): string {
  return [
    `attempt ${x.attempt ?? 1}: ${x.state ?? 'judged'} on ${count(x.verdictLength, unit)}`,
    `${fixed(x.mean)} vs ${vs} ${fixed(x.null)}`,
    `p ${pText(x.p)}`,
    x.verdictAt ? `${perUnit(unit)} of ${day(x.verdictAt)}` : '',
    x.reopened ? `too few ${units(unit)}: reopened` : '',
  ]
    .filter(Boolean)
    .join(' · ');
}

// The old Q0 band, as context only: the best of 8 untuned rows on 120 fair draws plus 2 sd across seeds - what a
// leaderboard over noise reaches, the selection effect. No row is read against it.
function BandContext({ d }: { d: ControlsGameView }) {
  const q = d.q0;
  const b = q.band;
  const modes = Object.entries(q.modes);
  const { scale, ticks } = niceScale(modes.flatMap(([, m]) => [m.random, m.best !== null && m.sd !== null ? m.best - 2 * m.sd : m.best, m.ceiling]));
  // every row the control runs, with its own level in each control, baselines last
  const names = [...new Set(modes.flatMap(([, m]) => Object.keys(m.perRow)))].sort((x, y) => Number(BASELINES.includes(x)) - Number(BASELINES.includes(y)) || x.localeCompare(y));
  // pick3 since 22 Dec 2026: the band counts digits in place too (its record's own metric); a record from before is on
  // the digits shared and is not read (controls.js), so the band is absent until the next control run
  const inPlace = d.game === 'pick3' && Boolean(q.test?.series);
  const perUnitText = inPlace ? `digits in place per ${perUnit(d.unit)}` : `hits per ${perUnit(d.unit)}`;
  return (
    <>
      <p className="line" style={{ marginTop: 12 }}>
        <b>Context: the null band</b> - the best of the untuned rows on fair histories, the selection effect (NullControls.py); no row is read against
        it.{' '}
        {b ? (
          <>
            Band {fixed(b.ceiling)} {perUnitText} from the {b.from} control · {b.rows ?? DASH} rows · {b.seeds ?? DASH} seeds · histories of {count(b.history, d.unit)} ·
            records {modes.map(([name, m]) => `${name} ${stamp(m.at)}`).join(', ')}
            {b.missing.length ? ` · ${oneControlText(b)}: the rule takes the higher of synthetic and shuffled, so this band can be lower than the rule's` : ''}.
          </>
        ) : q.bandUnreadable ? (
          inPlace ? (
            'Its record counts the digits shared, the scale until 22 Dec 2026, or could not be read: the next control run writes one on digits in place.'
          ) : (
            'Its record could not be read.'
          )
        ) : (
          'No band record for this game yet.'
        )}
      </p>
      {b && modes.length ? (
        <>
          <div className="lanes">
            <div className="lane axrow">
              <span />
              <Axis scale={scale} ticks={ticks} />
              <span />
            </div>
            {modes.map(([name, m]) => (
              <div className="lane" key={name}>
                <span className="lab">
                  {name} control
                  <small>
                    best ± 2 sd · {m.seeds ?? DASH} seeds · {m.rows ?? DASH} rows
                  </small>
                </span>
                <DotStrip
                  scale={scale}
                  grid={ticks.map((x) => x.at)}
                  spans={[{ from: m.best !== null && m.sd !== null ? m.best - 2 * m.sd : null, to: m.ceiling, kind: 'se' }]}
                  marks={[
                    { at: m.random, kind: 'diamond' },
                    { at: m.best, kind: 'hollow' },
                    { at: m.ceiling, kind: 'tickOwn' },
                    { at: b.ceiling, kind: 'tick' },
                  ]}
                  label={`${name}: best ${fixed(m.best)} plus or minus 2 sd, ceiling ${fixed(m.ceiling)}, random ${fixed(m.random)}`}
                />
                <span className="val">
                  {fixed(m.best)} → {fixed(m.ceiling)}
                </span>
              </div>
            ))}
          </div>
          <Legend
            items={[
              { mark: 'hol', label: 'control best' },
              { mark: 'se', label: '± 2 sd' },
              { mark: 'dia', label: 'random baseline' },
              { mark: 'tick', label: `band ${fixed(b.ceiling)}` },
              { mark: 'tick own', label: 'this control’s ceiling' },
            ]}
          />
        </>
      ) : null}
      {names.length ? (
        <>
          <p className="line">Own levels of the rows the control runs, mean {perUnitText} on the fair histories:</p>
          <Scroll>
            <table className="tbl">
              <thead>
                <tr>
                  <th>Row</th>
                  {modes.map(([name]) => (
                    <th key={name} className="num">
                      {name}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {names.map((n) => (
                  <tr key={n}>
                    <td>
                      {BASELINES.includes(n) ? n.replace(/_/g, ' ') : short(n)}
                      {BASELINES.includes(n) ? <span className="tag">baseline</span> : null}
                    </td>
                    {modes.map(([name, m]) => (
                      <td key={name} className="num">
                        {fixed(m.perRow[n])}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </Scroll>
        </>
      ) : null}
      {modes.length ? (
        <p className="line" style={{ marginTop: 8 }}>
          Winners per seed: {modes.map(([name, m]) => `${name} ${m.winners.map(short).join(', ') || DASH}`).join(' · ')}. Selection gain{' '}
          {modes.map(([, m]) => fixed(m.selectionGain)).join(' / ')}.
        </p>
      ) : null}
    </>
  );
}

// Rule 7 (2026-12-30): the real mean is over the seeds; the threshold is made from fair histories and the shuffled bound
// from reorderings of the real draws, each read over the same seeds. So the null and shuffled dots are history means and
// their ± is across histories - another kind of spread than the real lane's, which is across seeds: each lane says which.
// Rule 8 (2026-12-31): the threshold is a rank - the fair history mean the real one must be above (the highest of 39),
// with no k and no ± of its own - so the line that counts the fair histories at or above the real one is the deciding
// one. The lanes are as under rule 7; the null lane's mean ± sd is context there. Rule 7's bound over the same means
// (thresholdNormal) comes with the record and is not shown.
export function Q2Section({ d }: { d: ControlsGameView }) {
  const q = d.q2;
  if (!q) {
    return (
      <Section title="Q2 randomness">
        <p className="line">{d.errors.includes('q2') ? 'The Q2 record could not be read.' : 'No Q2 record for this game yet.'}</p>
      </Section>
    );
  }
  const grid = q.rule >= 7;
  const ranked = q.rule >= 8;
  const fair = q.historiesScored?.null ?? q.histories;
  const reordered = q.historiesScored?.shuffled ?? null;
  const realSeeds = q.seedsScored?.real ?? q.seeds;
  // over: what the lane's ± is taken across (rule 7 only: before, every lane was across seeds)
  const lanes: { name: string; what: string; values: number[]; mean: number | null; sd: number | null; kind: 'small' | 'smallHollow' | 'null'; dots: string; over: string }[] = [
    { name: 'real', what: grid ? 'real vs fair draws · one dot a seed' : 'real vs fair draws', values: q.perSeed.real, mean: q.realMean, sd: q.realSd, kind: 'small', dots: 'per seed', over: `over ${many(realSeeds, 'seed', 'seeds')}` },
    {
      name: 'shuffled',
      what: grid ? 'real draws reordered · means per reordering' : 'real draws reordered',
      values: grid ? (q.perHistory?.shuffled ?? []) : q.perSeed.shuffled,
      mean: q.shuffledMean,
      sd: q.shuffledSd,
      kind: 'smallHollow',
      dots: 'means per reordering',
      over: `over ${many(reordered, 'reordering', 'reorderings')}`,
    },
    {
      name: 'null',
      what: grid ? 'fair vs fair draws · history means' : 'fair vs fair draws',
      values: grid ? (q.perHistory?.null ?? []) : q.perSeed.null,
      mean: q.nullMean,
      sd: q.nullSd,
      kind: 'null',
      dots: 'history means',
      over: `over ${many(fair, 'history', 'histories')}`,
    },
  ];
  const above = q.historiesAbove;
  const fairText = many(fair, 'fair history', 'fair histories');
  const reorderedText = many(reordered, 'reordering', 'reorderings');
  const threshold = q.thresholdExact ?? q.threshold;
  // rule 8: what the threshold is. "1 in 40" is exact when the fair histories fill the level (39, 79, ...) and an
  // upper limit otherwise; a record without a rank (failed, or no fair history scored) says how many it needs
  const oneIn = q.rankOneIn ?? Q2_RANK_ONE_IN;
  const byLuck = `${fair !== null && q.rankAllowed !== null && fair + 1 === (q.rankAllowed + 1) * oneIn ? '' : 'at most '}1 fair history in ${oneIn} passes it by luck`;
  const rankBound =
    q.rankAllowed === null
      ? `no rank: ${fairText} scored${fair === null || fair < oneIn - 1 ? `, it needs ${oneIn - 1}` : ''}`
      : `the ${q.rankAllowed >= 1 ? `${ordinal(q.rankAllowed + 1)} ` : ''}highest of ${fairText}, each read over the same seeds: ${byLuck}`;
  // the first tick's own verdict, left out where the status is not one of above or within
  const rankVerdict = q.status === 'too few draws' || q.status === 'cannot be decided' ? '' : q.aboveBand ? ': passes' : ': within';
  const { scale, ticks } = niceScale([...lanes.flatMap((l) => [...l.values, l.mean]), threshold, q.shuffledThreshold]);
  // rule 2 (the records from 1 Nov 2026 on): k from the record's own seed count, the threshold's error, the shuffled
  // control's own bound; rule 1: mean + 2 sd and the bare shuffled mean. A failed rule-2 run has no k: a dash, not "2"
  const k = q.bandK !== null ? fixed(q.bandK, 2) : q.rule >= 2 ? DASH : '2';
  const scored = q.seedsScored;
  // 2026-12-30: a history counts when one of its seeds scored, and its mean is over the seeds that did. So when fits
  // failed, "each read over the same seeds" is not so: the fewest seeds scored in one fair history or one reordering
  // (seedsScored.null / .shuffled under rule 7) is then said under the rank
  // Rule 8 (2026-12-31): both controls are read over the seeds the real history scored on, so that count is the full
  // one there - a real history that lost a seed does not make every control history read as one that lost fits
  const readOn = ranked ? (scored?.real ?? q.seeds) : q.seeds;
  const fewer = (n: number | null | undefined) => n !== null && n !== undefined && readOn !== null && n > 0 && n < readOn;
  const thin = grid && q.status !== 'failed' && (fewer(scored?.null) || fewer(scored?.shuffled));
  // Rule 8 (2026-12-31): what a "within" rules out was measured with every seed read. A record whose real history lost
  // seeds was read over fewer - the controls too - and comes without a figure: the sentence says which design has none
  const lostSeeds = ranked && scored !== null && scored.real !== null && q.seeds !== null && scored.real < q.seeds ? scored.real : null;
  return (
    <Section
      title="Q2 randomness"
      aside={
        q.status === 'too few draws' || q.status === 'failed' || q.status === 'cannot be decided' ? (
          <Chip kind={q.status === 'failed' ? 'flat' : 'dim'}>{q.status}</Chip>
        ) : (
          <>
            <Chip kind={q.aboveBand ? 'hi' : 'flat'}>{q.aboveBand ? 'above the band' : 'within the band'}</Chip>
            <Chip kind={q.survivesShuffled ? 'hi' : 'flat'}>{q.survivesShuffled ? 'beats shuffled' : 'not clearly above shuffled'}</Chip>
          </>
        )
      }
    >
      <p className="line">
        <b>{fixed(q.real)}</b>
        {grid ? ` (the real mean over ${many(realSeeds, 'seed', 'seeds')})` : ''} vs threshold <b>{fixed(q.threshold)}</b>
        {q.thresholdSe !== null ? ` ± ${fixed(q.thresholdSe)}` : ''}{' '}
        {ranked
          ? `(${rankBound})`
          : grid
            ? `(the mean of ${fairText}, each read over the same seeds, + ${k} sd across them: the 97.7% bound for one more fair history)`
            : q.rule >= 2
              ? `(null mean + ${k} sd: the 97.7% bound for one fair run, from ${scored?.null ?? q.seeds ?? DASH} seeds)`
              : '(null mean + 2 sd, the rule before 1 Nov 2026)'}{' '}
        · windows of {q.window ?? DASH} · the newest {q.drawsUsed !== null ? count(q.drawsUsed, d.unit) : `${count(q.drawsCap, d.unit)} at most`}
        {q.drawsUsed !== null && q.drawsCap !== null && q.drawsUsed < q.drawsCap ? ` (of ${q.drawsCap} asked: the history is shorter)` : ''} ·{' '}
        {q.windowsTrain ?? DASH} train / {q.windowsTest ?? DASH} test windows
        {q.independentWindows !== null ? `, ${fixed(q.independentWindows, 0)} that share no ${perUnit(d.unit)}` : ''}
        {q.fewWindows ? ` (under ${q.minWindows ?? DASH}: too few draws, fixed by the history before the run)` : ''} · {q.features ?? DASH} features ·{' '}
        {q.seeds ?? DASH} seeds · {q.quantum ? 'quantum suite included' : 'classical suite only'} · {stamp(q.at)}
      </p>
      {/* rule 7: the real history's exact rank among the fair ones, and among its own reorderings. 2026-12-30: only when
          the record has one - a game with too few draws whose run scored no fair history keeps that status and has no rank */}
      {grid && above && above.null !== null && q.status !== 'failed' ? (
        ranked ? (
          <p className="line">
            <b>
              {above.null} of {fairText}
            </b>{' '}
            at or above the real one{rankVerdict}
            {q.rankAllowed ? ` (${q.rankAllowed} allowed)` : ''}
            {above.shuffled !== null ? ` · ${above.shuffled} of ${reorderedText} at or above` : ''}
          </p>
        ) : (
          <p className="line">
            {above.null ?? DASH} of {fairText} read at least as high as the real {units(d.unit)}
            {above.shuffled !== null ? `; ${above.shuffled} of ${reorderedText} of the real ${units(d.unit)} did` : ''}.
          </p>
        )
      ) : null}
      {thin ? (
        <p className="line">
          Not every history was read over all {readOn} seeds: the fewest that scored in one fair history is {scored?.null ?? DASH}, in one reordering{' '}
          {scored?.shuffled ?? DASH}. Such a history&apos;s mean stands on the seeds that scored - the run&apos;s log says which fits failed.
        </p>
      ) : null}
      <p className="line">
        {ranked && q.shuffledThreshold === null
          ? `Shuffled control: no bound (${reorderedText} of the real ${units(d.unit)} scored).`
          : grid
            ? `Shuffled control: bound ${fixed(q.shuffledThreshold)} (the mean of ${reorderedText} of the real ${units(d.unit)}, each read over the same seeds, + ${q.shuffledK !== null ? fixed(q.shuffledK, 2) : DASH} sd across them, plus two standard errors of that bound) - above needs the real mean past it as well as past the threshold.`
            : q.rule >= 2
              ? `Shuffled control: bound ${fixed(q.shuffledThreshold)} (shuffled mean + ${q.shuffledK !== null ? fixed(q.shuffledK, 2) : DASH} sd, the same bound from its own seeds${q.rule >= 3 ? ', plus two standard errors of that bound: it moves by about one from run to run' : ''}) - above needs the real mean past it as well as past the threshold.`
              : 'Shuffled control under the old rule: the real mean against the shuffled mean itself.'}
        {q.scale === 'logit' ? ' The means and bounds are worked out on the logit scale and given back as AUCs, since a score stops at 1.' : ''}
        {q.status === 'above band, not shuffled' ? ' The real draws differ from fair ones; whether their order adds to it, this test cannot tell.' : ''}
        {q.status === 'cannot be decided' ? ' A bound is not under 1, the highest score there is, so no draws could have passed it: this record says nothing either way.' : ''}
        {q.status === 'failed' && ranked
          ? ` Failed: fewer than 2 real seeds, ${oneIn - 1} fair histories or 2 reorderings scored (${scored?.real ?? DASH} of ${q.seeds ?? DASH} real seeds, ${fairText}, ${reorderedText}), so there is no bound - the run's log says why.`
          : ''}
        {q.status === 'failed' && grid && !ranked
          ? ` Failed: fewer than 2 real seeds, fair histories or reorderings scored (${scored?.real ?? DASH} of ${q.seeds ?? DASH} real seeds, ${fairText}, ${reorderedText}), so there is no band - the run's log says why.`
          : ''}
        {q.status === 'failed' && !grid
          ? ` Failed: a comparison scored fewer than 2 seeds${scored ? ` (real ${scored.real ?? DASH}, null ${scored.null ?? DASH}, shuffled ${scored.shuffled ?? DASH} of ${q.seeds ?? DASH})` : ''}, so there is no band - the run's log says why.`
          : ''}
      </p>
      {/* 2026-12-23: "within" is worth what the experiment can see, so the smallest planted bias it saw stands with it */}
      {q.sees ? (
        <p className="line">
          What &ldquo;within&rdquo; rules out: a bias this test saw in {share(q.sees.share)} of planted histories - {seesText(q.sees)}. A weaker one reads within too.
        </p>
      ) : q.rule >= 4 && q.status === 'within' ? (
        <p className="line">
          What &ldquo;within&rdquo; rules out was not measured for this game{lostSeeds !== null ? ` as this record was read: over ${lostSeeds} of its ${q.seeds} seeds` : ''}.
        </p>
      ) : null}
      {q.direct ? (
        <p className="line">
          Size of moves, a direct test beside Q2: from one {perUnit(d.unit)} to the next it {q.direct.clusters ? <b>clusters</b> : 'shows no clustering'}, correlation{' '}
          {fixed(q.direct.size)} (p {pText(q.direct.p)}; seen from {fixed(q.direct.sees)} on; {count(q.direct.draws, d.unit)}, shuffled inside stretches of{' '}
          {q.direct.block ?? DASH} so that a slow drift is not counted). It says nothing about up or down.
        </p>
      ) : null}
      <div className="lanes">
        <div className="lane axrow">
          <span />
          <Axis scale={scale} ticks={ticks} />
          <span />
        </div>
        {lanes.map((l) => (
          <div className="lane" key={l.name}>
            <span className="lab">
              {l.name}
              <small>{l.what}</small>
            </span>
            <DotStrip
              scale={scale}
              grid={ticks.map((t) => t.at)}
              spans={[{ from: l.mean !== null && l.sd !== null ? l.mean - l.sd : null, to: l.mean !== null && l.sd !== null ? l.mean + l.sd : null, kind: 'se' }]}
              marks={[
                ...l.values.map((v) => ({ at: v, kind: l.kind })),
                { at: threshold, kind: 'tick' as const },
                ...(l.name === 'shuffled' ? [{ at: q.shuffledThreshold, kind: 'tickOwn' as const }] : []),
              ]}
              label={`${l.name}${grid ? ` (${l.dots})` : ''}: ${l.values.map((v) => fixed(v)).join(', ')}`}
            />
            <span className="val">
              {/* rule 8: a lane without a spread (a failed run) shows no ± */}
              {ranked && (l.mean === null || l.sd === null) ? fixed(l.mean) : <>{fixed(l.mean)} ± {fixed(l.sd)}</>}
              {grid ? <small>{l.over}</small> : null}
            </span>
          </div>
        ))}
      </div>
      <Legend
        items={[
          ...(grid
            ? [
                { mark: 'dot sm', label: 'real: one seed' },
                { mark: 'hol', label: 'shuffled: one reordering, its mean over the seeds' },
                { mark: 'dot sm nul', label: 'null: one fair history, its mean over the seeds' },
                { mark: 'se', label: "mean ± 1 sd of the lane's own dots" },
              ]
            : [
                { mark: 'dot sm', label: 'one seed' },
                { mark: 'se', label: 'mean ± 1 sd' },
              ]),
          { mark: 'tick', label: `threshold ${fixed(threshold)}` },
          ...(q.shuffledThreshold !== null ? [{ mark: 'tick own', label: `shuffled bound ${fixed(q.shuffledThreshold)}` }] : []),
        ]}
      />
    </Section>
  );
}

// "12 fair histories", "1 fair history", "— fair histories"
const many = (n: number | null, one: string, more: string) => `${n ?? DASH} ${n === 1 ? one : more}`;
// "5 numbers this many times as likely per pick: 1.75; this share of the draws keep 2 numbers of the draw before: 0.25"
function seesText(s: Q2Sees): string {
  return [s.frequency, s.serial]
    .filter((k) => k !== null)
    .map((k) => `${k.unit}: ${k.smallest === null ? 'not seen at any strength tried' : k.smallest}`)
    .join('; ');
}
const share = (v: number | null) => (v === null ? DASH : `${Math.round(v * 100)}%`);
// a row that is no probability forecast: its exact hit rate minus the frequencies' ticket's, in points (2026-12-23)
export function hitRateText(x: Interval | null): string {
  if (!x || x.mean === null) return 'not compared (no frequency ticket)';
  const points = (v: number | null) => signedFixed(v === null ? null : v * 100, 1);
  return `${points(x.mean)} (${points(x.lo)} to ${points(x.hi)}, ${x.verdict})`;
}

// One week in how many at least one of n base-model columns clears the noise band (mean + 2 sd, one-sided: 2.28%
// each) by chance alone: 1 / (1 - 0.9772^n), at least 2 - the old card's weeksFor.
const chanceWeeks = (n: number) => Math.max(2, Math.round(1 / (1 - Math.pow(1 - 0.0228, n))));
// that figure for the column counts at hand (per variant, or per game): null when no count is known
export function chanceText(counts: (number | null | undefined)[]): string | null {
  const n = counts.filter((x): x is number => typeof x === 'number' && x > 0);
  if (!n.length) return null;
  const lo = Math.min(...n);
  const hi = Math.max(...n);
  return lo === hi
    ? `with ${hi} base-model columns per variant, one clears the band by chance about one week in ${chanceWeeks(hi)}`
    : `with ${lo} to ${hi} base-model columns per variant, one clears the band by chance about one week in ${chanceWeeks(hi)} to ${chanceWeeks(lo)}`;
}

function FcSection({ d }: { d: ControlsGameView }) {
  const f = d.fc;
  if (!f) {
    return (
      <Section title="Feature control">
        <p className="line">{d.errors.includes('fc') ? 'The feature-control record could not be read.' : 'No feature-control record for this game yet.'}</p>
      </Section>
    );
  }
  const counts = [`${f.fits} fit`, f.inconclusive ? `${f.inconclusive} inconcl.` : '', f.ignored ? `${f.ignored} ignored` : '', f.failed ? `${f.failed} failed` : ''].filter(Boolean).join(' · ');
  const chance = chanceText(f.variants.map((v) => v.columns));
  return (
    <Section title="Feature control" aside={<Chip>{counts}</Chip>}>
      <p className="line">
        {f.noiseColumns ?? DASH} noise columns · {f.repeats ?? DASH} repeats · {count(f.tableRows, d.unit)} in the table, {f.lockboxRows ?? DASH} lockbox{' '}
        {units(d.unit)} withheld{tableNote(f, d.unit) ? ` · ${tableNote(f, d.unit)}` : ''} · chance share {share(f.chanceShare)} · {stamp(f.at)}
      </p>
      <Scroll>
        <table className="tbl">
          <thead>
            <tr>
              <th>Variant</th>
              <th className="num">Noise share</th>
              <th className="num last-sm">Ratio</th>
              <th className="num hide-sm">AUC w/o → with</th>
              <th className="hide-sm">Above band</th>
            </tr>
          </thead>
          <tbody>
            {f.variants.map((v) => (
              <tr key={v.key}>
                <td>
                  <b>{v.label}</b>
                  <span className="sub">
                    <Chip kind={v.verdict === 'inconclusive' ? 'dim' : 'flat'}>{v.verdict}</Chip>
                  </span>
                  {v.error ? <span className="sub">error: {v.error}</span> : null}
                  {v.rule ? <span className="sub">rule: {v.rule}</span> : null}
                  <span className="sub show-sm">
                    AUC {fixed(v.aucWithout, 2)} → {fixed(v.aucWith, 2)} · cost {signedFixed(v.cost, 4)}
                  </span>
                  <span className="sub show-sm">above band: {v.above.length ? v.above.map(short).join(', ') : DASH}</span>
                </td>
                <td className="num">
                  {share(v.noiseShare)}
                  <span className="sub">chance {share(v.chanceShare)}</span>
                </td>
                <td className="num last-sm">
                  {fixed(v.ratio, 2)}
                  <span className="sub">
                    t {fixed(v.t, 2)} · band {fixed(v.band, 4)}
                  </span>
                </td>
                <td className="num hide-sm">
                  {fixed(v.aucWithout, 2)} → {fixed(v.aucWith, 2)}
                  <span className="sub">cost {signedFixed(v.cost, 4)}</span>
                </td>
                <td className="hide-sm">{v.above.length ? v.above.map(short).join(', ') : <span className="fnt">{DASH}</span>}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Scroll>
      {/* a column above the band is the figure read most; how often one gets there by chance stands with it */}
      {f.columnsAbove && chance ? (
        <p className="line" style={{ marginTop: 8 }}>
          Above band: {chance}. A column counts when it stays above week after week, not when it appears once.
        </p>
      ) : null}
      <details className="help">
        <summary>How to read this table</summary>
        <p>
          Noise columns: shuffled copies of real base-model scores, so they look exactly like a base model and mean nothing. Noise share: their share of the
          variant&apos;s training importance, against the chance share a model that cannot tell them apart would give them. Importance is the ranking power lost
          when a column is scrambled (the drop in |AUC − 0.5|), so a model whose probabilities came out inverted still shows what it leans on. Above band: base
          models whose held-out importance beats the noise columns&apos; mean + 2 sd. AUC: held-out, without the noise columns and with them; the cost is the
          difference.
        </p>
        {f.rule ? <p>Verdict rule: {f.rule}</p> : null}
      </details>
    </Section>
  );
}

const intervalText = (x: Interval | null) => (x ? `${signedFixed(x.mean)} (${signedFixed(x.lo)} to ${signedFixed(x.hi)}) · ${x.verdict}` : DASH);

// The forest plot's axis: the plot is there to show which intervals reach zero, so it is drawn over the rows
// within OFF_SCALE_WIDTHS median interval widths of zero. A row far beyond (Markov sits near -4 to -5.7 against
// GARCH while every other row is within -1) would squeeze every other interval onto the zero tick; it is named off
// the axis instead, its interval in the text line as always.
const OFF_SCALE_WIDTHS = 5;
function forestScale(intervals: Interval[]): { values: number[]; off: (x: Interval) => boolean } {
  const ends = (x: Interval) => [x.lo, x.hi, x.mean].filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
  const widths = intervals
    .map((x) => (x.lo !== null && x.hi !== null ? x.hi - x.lo : null))
    .filter((w): w is number => w !== null && Number.isFinite(w))
    .sort((a, b) => a - b);
  const median = widths.length ? widths[Math.floor((widths.length - 1) / 2)] : 0;
  const limit = OFF_SCALE_WIDTHS * median;
  // how far the interval is from zero: 0 when it reaches zero, else its nearer end
  const distance = (x: Interval) => {
    if (x.lo !== null && x.hi !== null) return x.lo <= 0 && x.hi >= 0 ? 0 : Math.min(Math.abs(x.lo), Math.abs(x.hi));
    return x.mean !== null ? Math.abs(x.mean) : 0;
  };
  const far = (x: Interval) => limit > 0 && distance(x) > limit;
  const kept = intervals.filter((x) => !far(x));
  // every row far off (or no width to go by): the whole range, nothing named off the axis
  if (!kept.length) return { values: [0, ...intervals.flatMap(ends)], off: () => false };
  return { values: [0, ...kept.flatMap(ends)], off: far };
}

// a market-rows row's kind (MarketRows.py): a market model, a lottery model run on the market, or a baseline
const ROW_KIND: Record<string, string> = { market: 'market row', base: 'lottery row', baseline: 'baseline' };

function RowsSection({ d }: { d: ControlsGameView }) {
  if (!isMarketGame(d.game)) {
    return (
      <Section title="Market rows">
        <p className="line">{d.game} is not a market game: no market-rows report and no regimes.</p>
      </Section>
    );
  }
  const r = d.rows;
  const reference = short(r?.reference ?? 'GARCH Model');
  const scored = r ? r.table.filter((x) => x.vsReference) : [];
  const forest = forestScale(scored.map((x) => x.vsReference as Interval));
  const { scale, ticks } = niceScale(forest.values);
  const offScale = scored.filter((x) => x.vsReference && forest.off(x.vsReference));
  const notForecast = new Map((r?.notForecast ?? []).map((x) => [x.row, x])); // 2026-12-23: read on the exact hit rate
  return (
    <>
      <Section title="Market rows">
        {!r ? (
          <p className="line">{d.errors.includes('rows') ? 'The market-rows report could not be read.' : 'No market-rows report for this game yet.'}</p>
        ) : (
          <>
            <p className="line">
              <b>{r.window ?? DASH}</b> {units(d.unit)} scored · {dayYear(r.firstDay)} → {dayYear(r.lastDay)} · {r.lockboxWithheld ?? DASH} lockbox {units(d.unit)} withheld
              {/* a game shorter than the request keeps its earliest draws as the models' history (MarketRows.py) */}
              {r.window !== null && r.lockboxWithheld !== null && r.requested !== null && r.window + r.lockboxWithheld < r.requested
                ? ` · ${r.window + r.lockboxWithheld} backtested of ${r.requested} asked: the game is shorter and keeps its earliest ${units(d.unit)} as history`
                : ` of ${r.requested ?? DASH} asked`}{' '}
              · reference {reference} · uniform log-score {signedFixed(r.uniform)} per {perUnit(d.unit)}
              {r.frequency ? ` · frequencies: ${r.frequency.replace(/_/g, ' ')}` : ''}
              {r.hmmFeatures ? ` · HMM features ${r.hmmFeatures}` : ''}
              {/* the bootstrap's block in game days (21 Dec 2026; a report from before resampled them singly and has none) */}
              {r.bootstrapBlock !== null ? ` · intervals over blocks of ${r.bootstrapBlock} ${r.bootstrapBlock === 1 ? perUnit(d.unit) : units(d.unit)}` : ''} · {stamp(r.at)}
            </p>
            <Scroll>
              <table className="tbl">
                <thead>
                  <tr>
                    <th>Row</th>
                    <th className="w-strip">
                      vs {reference}
                      <Axis scale={scale} ticks={ticks} />
                    </th>
                    <th className="last-sm">vs uniform</th>
                    <th className="hide-sm">vs frequencies</th>
                    <th className="hide-sm">Hit rates</th>
                  </tr>
                </thead>
                <tbody>
                  {r.table.map((x) => (
                    <tr key={x.row}>
                      <td className="w-name">
                        {short(x.row).replace(/_/g, ' ')}
                        {x.reference ? <span className="tag">reference</span> : null}
                        {x.frequency ? <span className="tag">the frequencies</span> : null}
                        {x.kind ? <span className="tag">{ROW_KIND[x.kind] ?? x.kind}</span> : null}
                        <span className="sub">
                          {notForecast.has(x.row) ? 'not a probability forecast' : x.logScore === null ? 'no log-score' : `log-score ${signedFixed(x.logScore)} ± ${fixed(x.se)}`}
                        </span>
                        <span className="sub show-sm">
                          exact {share(x.exact)} · adjacent {share(x.adjacent)} · direction {share(x.direction)}
                        </span>
                      </td>
                      <td className="w-strip mid">
                        {x.vsReference && forest.off(x.vsReference) ? (
                          <>
                            <span className="mut">{(x.vsReference.mean ?? 0) < 0 ? '← off the axis' : 'off the axis →'}</span>
                            <span className="sub">{intervalText(x.vsReference)}</span>
                          </>
                        ) : x.vsReference ? (
                          <>
                            <Forest scale={scale} grid={ticks.map((t) => t.at)} x={x.vsReference} label={`${short(x.row)} vs ${reference}`} />
                            <span className="sub">{intervalText(x.vsReference)}</span>
                          </>
                        ) : (
                          <span className="mut">{x.reference ? 'the reference' : DASH}</span>
                        )}
                      </td>
                      <td className="last-sm">
                        {x.vsUniform ? signedFixed(x.vsUniform.mean) : DASH}
                        {x.vsUniform ? (
                          <span className="sub">
                            {signedFixed(x.vsUniform.lo)} to {signedFixed(x.vsUniform.hi)} · {x.vsUniform.verdict}
                          </span>
                        ) : null}
                        {x.vsFrequency ? <span className="sub show-sm">vs frequencies {signedFixed(x.vsFrequency.mean)} · {x.vsFrequency.verdict}</span> : null}
                      </td>
                      <td className="hide-sm">
                        {x.vsFrequency ? signedFixed(x.vsFrequency.mean) : x.frequency ? <span className="mut">the frequencies</span> : DASH}
                        {x.vsFrequency ? (
                          <span className="sub">
                            {signedFixed(x.vsFrequency.lo)} to {signedFixed(x.vsFrequency.hi)} · {x.vsFrequency.verdict}
                          </span>
                        ) : null}
                      </td>
                      <td className="hide-sm">
                        exact {share(x.exact)}
                        <span className="sub">
                          adjacent {share(x.adjacent)} · direction {share(x.direction)}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Scroll>
            <Legend
              items={[
                { mark: 'dot', label: 'mean' },
                { mark: 'ci', label: '95% interval' },
                { mark: 'tick', label: 'zero' },
              ]}
            />
            {r.failed.length ? (
              <p className="line">
                <b>
                  {r.failed.length} {r.failed.length === 1 ? 'row' : 'rows'} failed
                </b>
                :{' '}
                {r.failed
                  .map((f) => `${short(f.row).replace(/_/g, ' ')} ${f.reason ? `scored no ${perUnit(d.unit)} (${f.reason})` : f.days !== null ? `raised on ${f.days} ${f.days === 1 ? perUnit(d.unit) : units(d.unit)}` : '(no reason recorded)'}`)
                  .join('; ')}
                .
              </p>
            ) : r.errors ? (
              <p className="line">
                <b>{r.errors} failed</b> (the report names none).
              </p>
            ) : null}
            {r.notForecast.length ? (
              <p className="line">
                Not a probability forecast, so read on the exact hit rate minus that of the frequencies&apos; ticket (points, 95% interval):{' '}
                {r.notForecast.map((x) => `${short(x.row)} ${hitRateText(x.vsFrequencyExact)}`).join('; ')}.
              </p>
            ) : null}
            {offScale.length ? (
              <p className="line">
                Off the axis (more than {OFF_SCALE_WIDTHS} median interval widths from zero, so the others stay readable):{' '}
                {offScale.map((x) => `${short(x.row).replace(/_/g, ' ')} ${signedFixed(x.vsReference?.mean ?? null)}`).join(', ')} per {perUnit(d.unit)} against {reference}.
              </p>
            ) : null}
            <details className="help">
              <summary>How to read this table</summary>
              <p>
              Mean log-score difference per {perUnit(d.unit)} against {reference}, against uniform and against the frequencies, with a 95% interval: a row
              beats {reference} only when the whole interval is above zero. The interval is read on runs of consecutive{' '}
              {units(d.unit)} rather than single ones (since 21 Dec 2026; a Student&apos;s t on the runs&apos; means since 28 Dec), since a good or bad stretch carries over from one {perUnit(d.unit)} to the next. Each column holds
              many rows at once: about one in forty reads better by chance alone.{r.floor !== null ? ` A probability under ${r.floor} is scored as ${r.floor}.` : ''} Hit
              rates over the same {units(d.unit)}: the exact bin, the bin or a neighbour, and the direction. Profit and loss is left out (price units). Market
              rows are the market models, lottery rows the lottery models run on this market, baselines the random and frequency picks. A row that gives some
              bin no chance at all is not a probability forecast: its log-score would measure the floor, so it has none and is read on its exact hit rate.
              </p>
              <p>
              In reports from 26 Oct 2026 on, the baselines are scored like every row: random gives every bin the same chance; column frequency gives each
              instrument&apos;s bins a chance in proportion to how often they came up on the {units(d.unit)} before
              {r.smoothing !== null ? `, counting ${r.smoothing} extra for every bin so that none is impossible` : ''}; global frequency does the same with
              the counts of all instruments together. Beating uniform can be no more than knowing which bins the period favoured - the frequencies do that
              without forecasting anything - so a row has shown something only when its interval against the frequencies (column frequency) is above zero too.
              The frequencies can score below uniform when the period&apos;s bins shift; beating them then shows nothing, so a row is counted as beating the
              frequencies only when its intervals against uniform and against the frequencies are both above zero.
              </p>
              <p>
              The two ablation rows say what the Regime HMM&apos;s regimes are made of: if the full row is not better than ZeroMean, the regimes carry variance
              only; if it is not better than Single, there are no regimes worth the name. {hmmFeaturesText(r.hmmFeatures)}
              </p>
            </details>
          </>
        )}
      </Section>
      <Section title="Regimes">
        {d.regimes && d.regimes.length ? (
          <Scroll>
            <table className="tbl">
              <thead>
                <tr>
                  <th>Row</th>
                  <th>Newest regime</th>
                  <th className="num">Regimes</th>
                  <th className="num">Readings kept</th>
                </tr>
              </thead>
              <tbody>
                {d.regimes.map((x) => (
                  <tr key={x.row}>
                    <td>{short(x.row)}</td>
                    <td>
                      {x.label || DASH}
                      <span className="sub">
                        p {fixed(x.probability)} · volatility rank {x.volatilityRank ?? DASH} · {x.date ?? DASH}
                      </span>
                    </td>
                    <td className="num">{x.regimes ?? DASH}</td>
                    <td className="num">{x.history ?? DASH}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </Scroll>
        ) : (
          <p className="line">{d.errors.includes('regimes') ? 'The regime record could not be read.' : 'No regime reading for this game yet.'}</p>
        )}
      </Section>
    </>
  );
}

function Forest({ scale, grid, x, label }: { scale: Scale; grid: number[]; x: Interval; label: string }) {
  return (
    <DotStrip
      scale={scale}
      grid={grid}
      spans={[{ from: x.lo, to: x.hi, kind: 'ci' }]}
      marks={[
        { at: 0, kind: 'tick' },
        { at: x.mean, kind: 'dot' },
      ]}
      label={`${label}: ${intervalText(x)}`}
    />
  );
}
