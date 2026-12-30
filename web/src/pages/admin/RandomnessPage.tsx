import { useEffect } from 'react';
import { getAdminRandomness, getAdminRandomnessGame, type AnomalyWatch, type RandomnessGameView, type RandomnessLine, type RandomnessView, type WatchKey, type WatchTest } from '../../api';
import { DASH, count, day, dayYear, fixed, isNum, short, signedFixed, stamp } from '../../format';
import { useLoad } from '../../hooks/useLoad';
import { useDrawerParam, useScope } from '../../hooks/useUrlState';
import { Card, Scroll } from '../../components/admin/Card';
import Chip from '../../components/admin/Chip';
import Drawer, { Section } from '../../components/admin/Drawer';
import ScopeSwitch from '../../components/admin/ScopeSwitch';
import { Failed, Loading, PageHead } from '../../components/admin/States';
import { GameButton, GroupRow, historiesText, q2FailedText, q2RankRule, units } from './bits';

// /admin/randomness: the Randomness watch. Per game what can ring on the newest draws and the weekly Q2 verdict next
// to it. Since 22 Dec 2026 no fixed tripwire (entropy under 0.95 and KL above 0.1 could not ring on the set games, so
// "normal" said nothing): a lottery game carries three fair-count tests, each with its p and ringing on a stated
// share of fair looks, and the autoencoder judges the newest draw by its rank among the scored draws. The status
// names what rings; when nothing does it says how many could, never a chip that cannot change. A game's drawer
// (?game=lotto) holds each test's detail, the figures (entropy, KL), the dated rings of the autoencoder, the trend and
// the per-model KL rows, which have no reference value and are information only.
const REASON: Record<string, string> = { window: 'newest vs fair', history: 'all draws vs fair', change: 'newest vs before', ae: 'autoencoder', q2: 'Q2' };
const TESTS: WatchKey[] = ['window', 'history', 'change'];

// A p value: three decimals, "1e−17" under 0.001.
const pv = (p: unknown): string => (isNum(p) ? (p >= 0.001 ? p.toFixed(3) : p.toExponential(0).replace('-', '−')) : DASH);
// "1%" / "0.5%"
const rate = (v: unknown): string => (isNum(v) ? `${Number((v * 100).toFixed(1))}%` : DASH);
const times = (v: unknown): string => (isNum(v) ? `×${v.toFixed(2)}` : DASH);

export default function RandomnessPage() {
  const load = useLoad(getAdminRandomness, []);
  const drawer = useDrawerParam();

  useEffect(() => {
    document.title = 'Randomness watch · Predictor';
  }, []);

  if (load.kind !== 'ok') {
    return (
      <>
        <PageHead title="Randomness watch" />
        {load.kind === 'loading' ? <Loading /> : <Failed error={load.error} retry={load.retry} />}
      </>
    );
  }
  const d = load.data;
  return (
    <div className="admin">
      <PageHead title="Randomness watch" sub="Daily fair-draw tests · the weekly Q2 test next to them" meta={[`ranking ${stamp(d.generatedAt)}`, 'Brussels time']} />
      <div className="stack">
        <WatchCard d={d} onOpen={drawer.open} />
      </div>
      {drawer.game ? <RandomnessDrawer key={drawer.game} game={drawer.game} meta={d.meta} onClose={drawer.close} /> : null}
    </div>
  );
}

// What rings, by name; when nothing does, how many could - plain text, no chip that cannot change.
function StatusCell({ g }: { g: RandomnessLine }) {
  if (g.status === 'watch') {
    return (
      <span className="chips">
        <Chip kind="hi">rings</Chip>
        {g.reasons.map((r) => (
          <Chip key={r}>{REASON[r] ?? r}</Chip>
        ))}
      </span>
    );
  }
  return <span className="fnt">{g.status === 'untested' ? 'no test' : `0 of ${g.canRing.length}`}</span>;
}

// One test's cell: its p, and under it what the test counted.
function TestCell({ t, sub }: { t: WatchTest | null; sub: (t: WatchTest) => string }) {
  if (!t) return <span className="fnt">{DASH}</span>;
  return (
    <>
      {pv(t.p)}
      <span className="sub">{sub(t)}</span>
    </>
  );
}

function aeLine(ae: AnomalyWatch): string {
  if (ae.rule < 2) return `old rule: lowest z ${signedFixed(ae.minZ, 2)}`;
  if (!ae.judged) return `not judged: ${ae.pool ?? DASH} of ${ae.poolMin ?? DASH} draws`;
  return `rank ${ae.rank ?? DASH} of ${ae.pool ?? DASH}`;
}
function aeSub(ae: AnomalyWatch): string {
  if (ae.rule < 2) return 'not counted';
  return `${ae.crossingsTotal} ${ae.crossingsTotal === 1 ? 'ring' : 'rings'} in ${ae.looks} · ${fixed(ae.expected, 1)} by chance`;
}

function WatchCard({ d, onOpen }: { d: RandomnessView; onOpen: (g: string) => void }) {
  const groups = (['Lottery', 'Markets'] as const).map((name) => ({ name, games: d.games.filter((g) => g.group === name) })).filter((g) => g.games.length);
  const alarm = d.games.map((g) => g.falseAlarm).find((x) => x !== null) ?? null;
  return (
    <Card
      title="Randomness watch"
      flush
      help={
        <>
          Each figure is a p: the chance of counts this uneven on fair draws. A test rings when its p is under {rate(alarm)}; {d.meta.rate}. <b>Newest vs fair</b>:{' '}
          {d.meta.tests.window}. <b>All draws vs fair</b>: {d.meta.tests.history}. <b>Newest vs before</b>: {d.meta.tests.change}. Over {d.meta.window}. <b>Sees</b>:{' '}
          {d.meta.sees}. <b>Autoencoder</b>: {d.meta.ae}. <b>Q2</b>: {d.meta.q2}. A market game has no fair draw, so no test. A ring is a reason to look, not
          proof of manipulation: rule changes and data artefacts ring too.
        </>
      }
      meta={[alarm !== null ? `each test rings on ${rate(alarm)} of fair looks` : 'no test in this report yet']}
    >
      <Scroll>
        <table className="tbl">
          <thead>
            <tr>
              <th>Game</th>
              <th>Rings</th>
              <th className="num hide-sm">Newest vs fair</th>
              <th className="num hide-sm">All draws vs fair</th>
              <th className="num hide-sm">Newest vs before</th>
              <th className="num hide-sm">Autoencoder</th>
              <th className="num">Q2</th>
            </tr>
          </thead>
          <tbody>
            {groups.map((grp) => (
              <Lines key={grp.name} name={grp.name} games={grp.games} onOpen={onOpen} />
            ))}
          </tbody>
        </table>
      </Scroll>
    </Card>
  );
}

function Lines({ name, games, onOpen }: { name: string; games: RandomnessLine[]; onOpen: (g: string) => void }) {
  return (
    <>
      <GroupRow cols={7}>{name}</GroupRow>
      {games.map((g) => (
        <tr key={g.game}>
          <td className="sym">
            <GameButton game={g.game} onOpen={onOpen} />
            {/* the phone line keeps each test's p, as the hidden columns do */}
            <span className="sub show-sm">
              {g.tests ? `p: newest ${pv(g.tests.window?.p)} · all ${pv(g.tests.history?.p)} · change ${pv(g.tests.change?.p)}` : 'no fair-draw test'}
              {g.ae ? ` · AE ${aeLine(g.ae)}` : ''}
            </span>
          </td>
          <td>
            <StatusCell g={g} />
          </td>
          <td className="num hide-sm">
            <TestCell t={g.tests?.window ?? null} sub={(t) => `${count(t.draws, g.unit)} · sees ${times(t.sees)}`} />
          </td>
          <td className="num hide-sm">
            <TestCell t={g.tests?.history ?? null} sub={(t) => `${count(t.draws, g.unit)} · sees ${times(t.sees)}`} />
          </td>
          <td className="num hide-sm">
            <TestCell t={g.tests?.change ?? null} sub={(t) => `${count(t.baseDraws, g.unit)} before`} />
          </td>
          <td className="num hide-sm">
            {g.ae ? (
              <>
                {aeLine(g.ae)}
                <span className="sub">{aeSub(g.ae)}</span>
              </>
            ) : (
              <span className="fnt">{DASH}</span>
            )}
          </td>
          <td className="num">
            {g.q2 ? (
              <>
                {fixed(g.q2.real)} vs {fixed(g.q2.threshold)}
                <span className="sub">
                  {g.q2.status} · {g.q2.seeds ?? DASH} seeds
                  {historiesText(g.q2.rule, g.q2.histories)}
                  {g.q2.fewWindows ? ` · ${g.q2.windowsTest ?? DASH} test windows (under ${g.q2.minWindows ?? DASH})` : ''}
                </span>
              </>
            ) : (
              <span className="fnt">{DASH}</span>
            )}
          </td>
        </tr>
      ))}
    </>
  );
}

const TEST_TITLE: Record<WatchKey, string> = { window: 'Newest vs fair', history: 'All draws vs fair', change: 'Newest vs before' };

// One test in the drawer: p and whether it rings, what it counted, the number furthest from its expected count.
function TestLine({ k, d }: { k: WatchKey; d: RandomnessGameView }) {
  const t = d.tests ? d.tests[k] : null;
  if (!t) {
    return (
      <p className="line">
        {TEST_TITLE[k]}: {DASH} {d.window === null ? '(fewer stored draws than a window)' : k === 'change' ? '(too few draws before the window)' : ''}
      </p>
    );
  }
  const rings = d.falseAlarm !== null && t.p < d.falseAlarm;
  const m = t.most;
  return (
    <p className="line">
      {TEST_TITLE[k]}: p <b>{pv(t.p)}</b> {rings ? <Chip kind="hi">rings</Chip> : null} · {count(t.draws, d.unit)}
      {t.from ? ` since ${dayYear(t.from)}${t.source === 'stored' ? ' (stored draws only)' : ''}` : ''}
      {t.baseDraws !== null ? ` against ${count(t.baseDraws, d.unit)} before` : ''}
      {t.position !== null ? ` · position ${t.position}` : ''}
      {t.positions.length ? ` (per position ${t.positions.map(pv).join(', ')})` : ''}
      {m ? ` · furthest: ${m.position !== null ? `position ${m.position}, ` : ''}number ${m.number ?? DASH} came ${m.count ?? DASH}×, ${fixed(m.expected, 1)} expected (z ${signedFixed(m.z, 2)})` : ''}
      {t.sees !== null ? ` · sees a number from ${times(t.sees)} its fair chance` : ''}
      {t.skipped ? ` · ${t.skipped} rows of another rule skipped` : ''}
    </p>
  );
}

function AnomalySection({ d, meta }: { d: RandomnessGameView; meta: RandomnessView['meta'] }) {
  const ae = d.ae;
  if (!ae) return null;
  if (ae.rule < 2) {
    return (
      <Section title="Autoencoder" help={meta.aeOld}>
        <p className="line">
          Old rule: lowest z <b>{signedFixed(ae.minZ, 2)}</b> over the last {ae.window ?? DASH} {units(d.unit)}, latest z {signedFixed(ae.latestZ, 2)} on {day(ae.date)}
          {ae.oldAlert ? ' · read “alert” then' : ''} · not counted as a ring. The rank rule starts with the next run.
        </p>
      </Section>
    );
  }
  return (
    <Section title="Autoencoder" aside={ae.alert ? <Chip kind="hi">rings</Chip> : null} help={meta.ae}>
      {ae.judged ? (
        <p className="line">
          Newest draw ({day(ae.date)}): rank <b>{ae.rank ?? DASH}</b> of {ae.pool ?? DASH} (1 = the lowest NLL), z {signedFixed(ae.latestZ, 2)}
          {ae.crossing ? ` · the ${ae.crossing === 'low' ? 'lowest' : 'highest'} of the pool` : ''} · rings on the lowest or the highest: {rate(ae.falseAlarm)} of fair
          draws
        </p>
      ) : (
        <p className="line">
          Not judged: {ae.pool ?? DASH} scored {units(d.unit)}, {ae.poolMin ?? DASH} needed · latest z {signedFixed(ae.latestZ, 2)} on {day(ae.date)}
        </p>
      )}
      <p className="line">
        Since {day(ae.since)}: <b>{ae.crossingsTotal}</b> {ae.crossingsTotal === 1 ? 'ring' : 'rings'} in {ae.looks} judged {units(d.unit)}, about {fixed(ae.expected, 1)} by
        chance
        {ae.reset ? ` · count restarted on ${day(ae.reset)}: the history was re-cut` : ''}
      </p>
      {ae.crossings.length ? (
        <Scroll>
          <table className="tbl">
            <thead>
              <tr>
                <th>Rang on</th>
                <th>Side</th>
                <th className="num">z</th>
              </tr>
            </thead>
            <tbody>
              {ae.crossings.map((c, i) => (
                <tr key={`${c.date}-${i}`}>
                  <td>{day(c.date)}</td>
                  <td>{c.side === 'low' ? 'lowest NLL' : 'highest NLL'}</td>
                  <td className="num">{signedFixed(c.z, 2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Scroll>
      ) : null}
    </Section>
  );
}

function RandomnessDrawer({ game, meta, onClose }: { game: string; meta: RandomnessView['meta']; onClose: () => void }) {
  const [scope, setScope] = useScope();
  const load = useLoad(() => getAdminRandomnessGame(game, scope), [game, scope]);
  const d = load.kind === 'ok' ? load.data : null;
  const tested = d ? d.trend.some((x) => x.pFair !== null) : false;
  return (
    <Drawer title={game} sub={d ? `${d.group} · randomness watch · ranking ${stamp(d.generatedAt)} · Brussels time` : 'Randomness watch'} onClose={onClose}>
      {load.kind === 'loading' ? <Loading /> : null}
      {load.kind === 'error' ? <Failed error={load.error} retry={load.retry} bare /> : null}
      {d ? (
        <>
          <Section title="Fair-draw tests" aside={<StatusCell g={d} />} help={`${meta.rate}. Sees: ${meta.sees}.`}>
            {d.tests ? (
              <>
                <p className="line">
                  Each rings under p {fixed(d.falseAlarm, 2)}: on {rate(d.falseAlarm)} of fair looks.
                  {d.window !== null ? ` Newest: the last ${d.window} of ${d.drawsTotal ?? DASH} stored ${units(d.unit)}.` : ''}
                </p>
                {TESTS.map((k) => (
                  <TestLine key={k} k={k} d={d} />
                ))}
              </>
            ) : (
              <p className="line">{d.noTest ? `No fair-draw test: ${d.noTest}.` : 'No fair-draw test: this game carries the autoencoder only.'}</p>
            )}
          </Section>
          {d.entropy !== null ? (
            <Section title="Figures" help={meta.figures}>
              <p className="line">
                Entropy <b>{fixed(d.entropy, 4)}</b> (1 = even) · KL vs uniform {fixed(d.klUniform, 4)} · KL vs the draws before{' '}
                {d.klHistory !== null ? <b>{fixed(d.klHistory, 4)}</b> : DASH}
                {d.base ? ` (${d.baseDraws ?? DASH} ${d.base === 'stored' ? 'stored ' : ''}${units(d.unit)})` : ''} · no tripwire
              </p>
            </Section>
          ) : null}
          <AnomalySection d={d} meta={meta} />
          {d.trend.length ? (
            <Section title="Trend">
              <p className="line">Each line: the newest {d.window ?? DASH} {units(d.unit)} up to that day.</p>
              <Scroll>
                <table className="tbl">
                  <thead>
                    <tr>
                      <th>Up to</th>
                      {tested ? <th className="num">p vs fair</th> : null}
                      <th className="num">Entropy</th>
                      <th className="num">KL vs before</th>
                      <th className="num">KL vs uniform</th>
                    </tr>
                  </thead>
                  <tbody>
                    {d.trend.map((x, i) => (
                      <tr key={`${x.end}-${i}`}>
                        <td>{day(x.end)}</td>
                        {tested ? <td className="num">{pv(x.pFair)}</td> : null}
                        <td className="num">{fixed(x.entropy)}</td>
                        <td className="num">{fixed(x.klHistory, 4)}</td>
                        <td className="num">{fixed(x.klUniform, 4)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </Scroll>
            </Section>
          ) : null}
          <Section title="Q2 randomness" aside={d.q2 ? <Chip kind={d.q2.status === 'above' ? 'hi' : d.q2.status === 'too few draws' || d.q2.status === 'cannot be decided' ? 'dim' : 'flat'}>{d.q2.status}</Chip> : null}>
            {d.q2 ? (
              <p className="line">
                {/* k: the record's own, from its seed count (rule 2, 1 Nov 2026 on); 2 under the old rule */}
                <b>{fixed(d.q2.real)}</b> vs threshold <b>{fixed(d.q2.threshold)}</b>
                {d.q2.thresholdSe !== null ? ` ± ${fixed(d.q2.thresholdSe)}` : ''}{' '}
                {d.q2.rule >= 8 ? (
                  // rule 8 (2026-12-31): the threshold is a rank among the fair histories - no mean + k sd, no ±
                  d.q2.rankAllowed === null ? (
                    `(no rank: ${d.q2.histories ?? DASH} fair ${d.q2.histories === 1 ? 'history' : 'histories'} scored)`
                  ) : (
                    `(the real history must score ${q2RankRule(d.q2.histories, d.q2.rankAllowed)} read over the same seeds: ${d.q2.fairAbove ?? DASH} at or above)`
                  )
                ) : (
                  <>
                    (
                    {/* rule 7 (2026-12-30): the null mean and its sd are over fair histories, each read over the same seeds as the real one */}
                    {d.q2.rule >= 7 ? `${d.q2.histories ?? DASH} fair ${d.q2.histories === 1 ? 'history' : 'histories'}, each read over the same seeds: mean` : 'null'} {fixed(d.q2.nullMean)} ± {fixed(d.q2.nullSd)}
                    {d.q2.rule >= 7 ? ' across them' : ''}, +{' '}
                    {d.q2.bandK !== null ? fixed(d.q2.bandK, 2) : d.q2.rule >= 2 ? DASH : '2'} sd)
                  </>
                )}{' '}
                · shuffled {fixed(d.q2.shuffled)}
                {d.q2.shuffledThreshold !== null ? `, bound ${fixed(d.q2.shuffledThreshold)}` : ''} · {d.q2.seeds ?? DASH} seeds · {d.q2.windowsTest ?? DASH} test windows
                {d.q2.fewWindows ? ` (under ${d.q2.minWindows ?? DASH}: too few draws)` : ''}
                {d.q2.status === 'cannot be decided' ? ' · cannot be decided: no score could have passed the bound' : ''}
                {d.q2.status === 'failed' ? ` · ${q2FailedText(d.q2.rule)}` : ''} · {stamp(d.q2.at)}
              </p>
            ) : (
              <p className="line">No Q2 record for this game yet.</p>
            )}
          </Section>
          <Section
            title="Per-model KL"
            aside={
              <>
                <Chip>
                  {d.shown} of {d.of} KL rows{load.busy ? ' · updating' : ''}
                </Chip>
                {d.of ? <ScopeSwitch scope={scope} onChange={setScope} /> : null}
              </>
            }
          >
            {d.of === 0 ? (
              <p className="line">No per-model KL for this game.</p>
            ) : (
              <>
                <p className="line">{meta.modelKl}: information only, lowest first. Over the same {d.window ?? DASH} {units(d.unit)}.</p>
                {d.scope === 'top' && d.topMissing.length ? (
                  <p className="line">
                    {d.topMissing.length} of the top 5 {d.topMissing.length === 1 ? 'has' : 'have'} no KL row over this window: {d.topMissing.map(short).join(', ')}.
                  </p>
                ) : null}
                <Scroll>
                  <table className="tbl">
                    <thead>
                      <tr>
                        <th>Row</th>
                        <th className="num">KL (predicted || real)</th>
                      </tr>
                    </thead>
                    <tbody>
                      {d.models.map((m) => (
                        <tr key={m.row}>
                          <td>
                            {short(m.row)}
                            {m.top && d.scope === 'all' ? <span className="tag">top 5</span> : null}
                          </td>
                          <td className="num">{fixed(m.kl, 4)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </Scroll>
              </>
            )}
          </Section>
        </>
      ) : null}
    </Drawer>
  );
}
