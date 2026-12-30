import { useEffect } from 'react';
import { getAdminModels, type Combination, type ModelsGameSummary, type ModelsView } from '../../api';
import { DASH, count, day, fixed, perUnit, short, signedFixed, stamp } from '../../format';
import { useLoad } from '../../hooks/useLoad';
import { getStanding, type TopRun } from '../../lottery';
import { gameTitle } from '../../components/draws/text';
import { useDrawerParam } from '../../hooks/useUrlState';
import { Card, Scroll } from '../../components/admin/Card';
import Chip from '../../components/admin/Chip';
import { Failed, Loading, PageHead } from '../../components/admin/States';
import ModelsDrawer, { LearningTag } from './ModelsDrawer';
import { PlantedProvider, reacts, reactsSpecial, reactsText } from './planted';
import { GameButton, GroupRow, chanceLine, freshText, isMarketGame, pText, recordText, sinceValue, topWhose, valueCell } from './bits';

// /admin/models: the Best model per game card of the old History page, one row per game, with its top five (a
// lottery game's are the rows the users see today; a market game's users' page follows its best book); a game's drawer (?game=lotto) holds its whole ranking with the All / Top 5 switch, the lotto
// multi-pick table and the best combination.
export default function ModelsPage() {
  const load = useLoad(getAdminModels, []);
  const drawer = useDrawerParam();

  useEffect(() => {
    document.title = 'Best model & rankings · Predictor';
  }, []);

  if (load.kind !== 'ok') {
    return (
      <>
        <PageHead title="Best model & rankings" />
        {load.kind === 'loading' ? <Loading /> : <Failed error={load.error} retry={load.retry} />}
      </>
    );
  }
  const d = load.data;
  // the planted controls of the deep-learning rows (23 Dec 2026): read by every learning tag under this provider
  return (
    <PlantedProvider>
      <div className="admin">
        <PageHead
          title="Best model & rankings"
          sub={`${d.games.length} games · every scored draw`}
          meta={[`ranking ${stamp(d.generatedAt)}`, 'Brussels time']}
        />
        <div className="stack">
          <BestCard d={d} onOpen={drawer.open} />
          <CombinationCard d={d} onOpen={drawer.open} />
          <StandingCard />
        </div>
        {drawer.game ? <ModelsDrawer key={drawer.game} game={drawer.game} onClose={drawer.close} /> : null}
      </div>
    </PlantedProvider>
  );
}

function BestCard({ d, onOpen }: { d: ModelsView; onOpen: (g: string) => void }) {
  const since = d.since?.date ? day(d.since.date) : null;
  const groups = (['Lottery', 'Markets'] as const).map((name) => ({ name, games: d.games.filter((g) => g.group === name) })).filter((g) => g.games.length);
  return (
    <Card
      title="Best model per game"
      flush
      help={
        <>
          Best row: the first row of the game&apos;s History ranking, with its record: the live draws apart from the back-built or late ones. The lottery games
          rank on the live record since 27 Oct 2026 (the decision): only the tickets saved before each draw&apos;s sales close count, a ticket
          rewritten after the draw as it stood at the close (&ldquo;as saved before the close&rdquo;), with every stored draw&apos;s value under the live one;
          the market games rank on every scored draw. Lotto, EuroMillions, EuroDreams, Vikinglotto and the market games rank on average hits; jokerplus, pick3 and keno on a capped
          profit bound, the mean minus 1 SE per bet: keno&apos;s bound is measured against a fair ticket of its size (0 is a fair ticket, not money won), so the raw
          profit per bet stands under it. Keno is tuned by this bound; pick3 and jokerplus are tuned by slot hits, with the bound only a tie-breaker. Until 13 Oct
          2026 the payout games ranked on the raw profit per bet, on which one winning ticket could crown a row. Since: the best row of the forward record from
          the design freeze, the same ranking over the draws on or after the declared date, with its own minimum of draws (the date is a filter, nothing is
          rebuilt); &ldquo;no record since&rdquo; until a game&apos;s first draw on or after the date is scored, &ldquo;not declared&rdquo; until a date is set in
          since.json. Q0 chance (27 Oct 2026): the best row tested on its own live draws - lottery against what fair draws give its own tickets, markets
          against its own tickets shuffled within blocks of 7 live days - with its hits per draw, live draws and null on the p&apos;s line, the p corrected
          for the rows compared (Holm), how many of the game&apos;s rows are under 5% next to what chance puts there, and, for a followed row, its record on new
          draws: only a row confirmed there has shown something. Nothing is greyed. For the payout games the test is on hits, information only. Top 5: for a lottery game the five rows a user sees today, the first five ranked rows in the newest day&apos;s table
          (a ranked row missing from it is passed over); for a market game the first five of its History game view, while the users&apos; Crypto and Stocks pages
          follow the row named under them, by best book. No better than the frequencies (deep-learning rows, from 25 Oct 2026): on the newest day it ran, the
          row&apos;s validation loss did not get below that of the training split&apos;s frequencies per position by more than an output that ignores its input
          gets on the same windows (a row that does reads &ldquo;sees a pattern, to be confirmed&rdquo;, one whose numbers, or whose stars, dream number,
          Viking number or zodiac sign alone, follow the last draws reads that they &ldquo;react to the last draws, to be confirmed&rdquo;); the tag&apos;s title gives the losses and whether the row ignores its input, and it is a label only, read by neither the
          ranking nor the users&apos; five. A row with validation share 0 is read on its training draws instead and marked so (&ldquo;on its training
          draws&rdquo;, &ldquo;(training draws)&rdquo;): its loss there is not below the frequencies&apos;, which can never show that it learns, and a weak
          signal it does not fit can still read so. A game opens its whole ranking.
        </>
      }
      meta={[`ranking ${stamp(d.generatedAt)}`, d.window, since ? `since ${since}${d.since?.label ? `: ${d.since.label}` : ''}` : '']}
    >
      <Scroll>
        <table className="tbl">
          <thead>
            <tr>
              <th>Game</th>
              <th>Best row</th>
              <th className="num last-sm">Value</th>
              <th className="hide-sm">Since {since ?? DASH}</th>
              <th className="hide-sm last-1col">Q0 chance</th>
              <th className="hide-1col">Top 5</th>
            </tr>
          </thead>
          <tbody>
            {groups.map((grp) => (
              <BestGroup key={grp.name} name={grp.name} games={grp.games} onOpen={onOpen} />
            ))}
          </tbody>
        </table>
      </Scroll>
    </Card>
  );
}

const KEEP_TOGETHER = { display: 'inline-flex', alignItems: 'center', maxWidth: '100%' };

function BestGroup({ name, games, onOpen }: { name: string; games: ModelsGameSummary[]; onOpen: (g: string) => void }) {
  return (
    <>
      <GroupRow cols={6}>{name}</GroupRow>
      {games.map((g) => {
        const b = g.best;
        const v = b ? valueCell(g, b.value, b.profitPerBet, b.bets) : null;
        // ranked on the live record: the value is the live one, every stored draw's under it
        const allText = b && b.allValue !== null ? `live record · every ${perUnit(g.unit)} ${g.metric === 'avg_hits' ? fixed(b.allValue) : signedFixed(b.allValue)}` : '';
        const s = g.since;
        // a profit bound carries what it is measured against on its own line (keno: a fair ticket, not money won); no
        // since record at all means no date is declared in since.json
        const sinceText = !s ? 'not declared' : s.none || !s.best ? 'no record since' : `${short(s.best.row)} ${sinceValue(g, s.best.value)}`;
        // the since record counts only live draws: a market game's days, a lottery game's tickets saved before the close (Since.py)
        const liveSince = isMarketGame(g.game) || g.rankedOn === 'live';
        const sinceSub = s && s.best ? `${count(s.best.draws, g.unit)}${liveSince ? ' live' : ''}${s.best.tooFew ? ' · too few' : ''} · ranked from ${count(s.minDraws, g.unit)}` : '';
        // the best row's Q0 test: its p with its own figures, the card's count against chance, a followed row's new draws
        const t = g.chance.test;
        const c = b?.chance ?? null;
        const tested = Boolean(t && c && c.inFamily && c.p !== null);
        const notTested = !t
          ? `no row test: ${g.chance.error ?? 'not in the report'}`
          : !tested
            ? `not tested: ${c ? c.live : 0} of ${count(t.minDraws, g.unit)} live`
            : '';
        const cardText = t && t.family ? `${t.under} of ${t.family} rows under 5% · ≈${fixed(t.expected, 1)} by chance` : '';
        // the top five rows whose newest learning check reads no better than the frequencies; a row read on its training
        // draws (validation share 0, 20 Dec 2026) is marked so
        const flagged = g.top.filter((n) => g.learning[n]?.verdict === 'counts-only' && !reacts(g.learning[n]) && !reactsSpecial(g.learning[n]));
        const reacting = g.top.filter((n) => reacts(g.learning[n]) || reactsSpecial(g.learning[n]));
        const says = (n: string) => reactsText(g.learning[n], g.game);
        const learns = g.top.filter((n) => g.learning[n]?.verdict === 'learns');
        const flaggedName = (n: string) => `${short(n)}${g.learning[n]?.basis === 'training' ? ' (training draws)' : ''}`;
        return (
          <tr key={g.game}>
            <td className="sym">
              <GameButton game={g.game} onOpen={onOpen} />
              <span className="sub">{g.metric === 'avg_hits' ? 'average hits' : 'profit bound'}</span>
            </td>
            <td>
              {b ? short(b.row) : DASH}
              {b ? <LearningTag l={g.learning[b.row]} game={g.game} row={b.row} /> : null}
              {b?.young ? (
                <>
                  {' '}
                  <Chip kind="dim">short record</Chip>
                </>
              ) : null}
              {b ? <span className="sub">{recordText(b.draws, g.unit, b.live, b.recovered)}</span> : null}
              <span className="sub show-sm">
                since: {sinceText}
                {sinceSub ? ` (${sinceSub})` : ''}
              </span>
              <span className="sub show-sm">
                Q0: {tested && c && t ? chanceLine(c, g.unit, t.method, false) : notTested}
                {!g.chance.inTile ? ' · on hits, information only' : ''}
              </span>
              <span className="sub show-1col">
                top 5: {g.top.map(short).join(', ') || DASH} ({topWhose(g)})
                {learns.length ? ` · sees a pattern, to be confirmed: ${learns.map(short).join(', ')}` : ''}
                {[...new Set(reacting.map(says))].map((t) => ` · ${t}: ${reacting.filter((n) => says(n) === t).map(short).join(', ')}`).join('')}
                {flagged.length ? ` · no better than the frequencies: ${flagged.map(flaggedName).join(', ')}` : ''}
              </span>
            </td>
            <td className="num last-sm">
              <b>{v ? v.main : DASH}</b>
              {v?.sub.map((x) => (
                <span key={x} className="sub">
                  {x}
                </span>
              ))}
              {allText ? <span className="sub">{allText}</span> : null}
            </td>
            <td className="hide-sm">
              {sinceText}
              {sinceSub ? <span className="sub">{sinceSub}</span> : null}
            </td>
            <td className="hide-sm last-1col">
              {tested && c && t ? (
                <>
                  <b>p {pText(c.p)}</b> <span className="mut">alone</span>
                  <span className="sub">{chanceLine(c, g.unit, t.method, false)}</span>
                  <span className="sub">
                    {c.pHolm !== null && c.pHolm < t.alpha ? 'holds' : 'does not hold'} after the correction for the {t.family} rows compared
                  </span>
                </>
              ) : (
                <span className="mut">{notTested}</span>
              )}
              {cardText ? <span className="sub">{cardText}</span> : null}
              {c?.fresh && t ? <span className="sub">{freshText(c.fresh, g.unit, t.method, t.verdictAlpha)}</span> : null}
              {!g.chance.inTile && t ? <span className="sub">on hits, information only</span> : null}
            </td>
            <td className="hide-1col">
              <span className="chips">
                {g.top.map((n) =>
                  g.learning[n] ? (
                    // the chip and its tag wrap as one, so a tag never starts a line under another row's chip
                    <span key={n} style={KEEP_TOGETHER}>
                      <Chip kind="model">{short(n)}</Chip>
                      <LearningTag l={g.learning[n]} game={g.game} row={n} />
                    </span>
                  ) : (
                    <Chip key={n} kind="model">
                      {short(n)}
                    </Chip>
                  ),
                )}
              </span>
              <span className="sub">{topWhose(g)}</span>
            </td>
          </tr>
        );
      })}
    </>
  );
}

// The old History page's Best combination per game card: per game the best set of rows played together, its value
// with its control's p value on the same line, the draws its members share and the best single row on those draws;
// a game opens its drawer, where the set's top ten are.
function CombinationCard({ d, onOpen }: { d: ModelsView; onOpen: (g: string) => void }) {
  const groups = (['Lottery', 'Markets'] as const).map((name) => ({ name, games: d.games.filter((g) => g.group === name) })).filter((g) => g.games.length);
  if (!d.games.some((g) => g.combination)) return null;
  return (
    <Card
      title="Best combination per game"
      flush
      help={
        <>
          The best set of established rows played together over the draws they all have: for the payout games the net profit per draw of playing every
          member (uncapped), for the others the best line held per draw (the average of the best member&apos;s hits). Its p value comes from the same search on
          shuffled draws: above 0.05 the set is no better than the best set luck finds. The best single row is scored on the same draws, so it can differ from
          its ranking value. The best line held grows with every extra line, so a set is at least as good as any of its own rows by construction: pairs and
          triples are ranked within their size, and the hit games give the best single row no verdict. A game opens the set&apos;s top ten.
        </>
      }
      meta={[`ranking ${stamp(d.generatedAt)}`, 'every established row, not filtered by a switch']}
    >
      <Scroll>
        <table className="tbl">
          <thead>
            <tr>
              <th>Game</th>
              <th>Rows played together</th>
              <th className="num last-sm">Value</th>
              <th className="num hide-sm">Shared draws</th>
              <th className="hide-sm">Best single row on the same draws</th>
            </tr>
          </thead>
          <tbody>
            {groups.map((grp) => (
              <CombinationGroup key={grp.name} name={grp.name} games={grp.games} onOpen={onOpen} />
            ))}
          </tbody>
        </table>
      </Scroll>
    </Card>
  );
}

function comboValue(c: Combination, unit: string, v: number | null): string {
  const per = `per ${perUnit(unit)}`;
  return c.metric === 'profit_per_draw' ? `${signedFixed(v, 2)} EUR ${per}` : `${fixed(v)} hits ${per}`;
}

function CombinationGroup({ name, games, onOpen }: { name: string; games: ModelsGameSummary[]; onOpen: (g: string) => void }) {
  return (
    <>
      <GroupRow cols={5}>{name}</GroupRow>
      {games.map((g) => {
        const c = g.combination;
        const best = c?.best ?? null;
        const control = c?.control ?? null;
        // the value's control on the value's line. Fair draws (lottery) or the days shuffled (markets) since 21 Dec 2026; an
        // older report's lottery p saw timing only. A p above 0.05 says what was looked at and on how much (22 Dec 2026):
        // "not distinguishable ... on N draws" - on 20 to 100 draws the control misses most real edges, so it is no
        // finding of "no edge", and the row is not greyed for it
        const on = control && !('error' in control) && control.draws !== null ? ` on ${count(control.draws, g.unit)}` : '';
        const verdict =
          control && !('error' in control)
            ? control.null === 'timing'
              ? ' · timing only'
              : control.consistentWithLuck
                ? control.null === 'fair'
                  ? ` · not distinguishable from a fair draw${on}`
                  : ` · not distinguishable from the outcomes shuffled${on}`
                : ''
            : '';
        const controlText = !control ? 'no control' : 'error' in control ? 'control not available' : `p = ${fixed(control.pValue)}${verdict}`;
        const single = c?.bestSingle ?? null;
        const singleText = single ? `${short(single.row)} ${comboValue(c as Combination, g.unit, single.value)}` : DASH;
        // the best line held never falls when a line is added, so the hit games get no verdict, and say why
        const beats =
          c?.beatsBestSingle === true
            ? 'the set beats it'
            : c?.beatsBestSingle === false
              ? 'the set does not beat it'
              : single && c?.metric === 'avg_best_hits'
                ? 'no verdict: a set scores at least its own rows by construction'
                : '';
        return (
          <tr key={g.game} className={control && ('error' in control || control.null === 'timing') ? 'grey' : undefined}>
            <td className="sym">
              <GameButton game={g.game} onOpen={onOpen} />
              <span className="sub">{c ? (c.metric === 'profit_per_draw' ? 'profit per draw' : 'best line held') : DASH}</span>
            </td>
            <td>
              {best ? (
                best.members.map(short).join(' + ')
              ) : (
                <span className="mut">
                  {c ? `${c.note ?? 'no combination scored'} (${c.candidateRows} established ${c.candidateRows === 1 ? 'row' : 'rows'})` : 'no combination scored'}
                </span>
              )}
              {best ? <span className="sub">{`${best.how}${best.size !== null ? `, ${best.size} rows` : ''}`}</span> : null}
              {best ? <span className="sub show-sm">{`${count(best.draws, g.unit)} shared · best single: ${singleText}${beats ? ` (${beats})` : ''}`}</span> : null}
            </td>
            <td className="num last-sm">
              <b>{best ? comboValue(c as Combination, g.unit, best.value) : DASH}</b>
              {best ? <span className="sub">{`${controlText}${c?.metric === 'profit_per_draw' && c.measure.capped === false ? ' · uncapped' : ''}`}</span> : null}
            </td>
            <td className="num hide-sm">{best ? count(best.draws, g.unit) : DASH}</td>
            <td className="hide-sm">
              {singleText}
              {beats ? <span className="sub">{beats}</span> : null}
            </td>
          </tr>
        );
      })}
    </>
  );
}

// Who held the top (roadmap item 16): per lottery game the runs of the best model, as Home names it, and of the best
// combination over the rankings saved before each draw; the newest first. Folded per game.
function StandingCard() {
  const load = useLoad(getStanding, []);
  if (load.kind !== 'ok') return null;
  const games = load.data.filter((g) => g.best.length || g.combination.length);
  if (!games.length) return null;
  return (
    <Card
      title="Who held the top"
      help={
        <>
          Read from the ranking saved before each draw (the first was saved on 25 Aug 2026), with today&apos;s ranking for the coming draw. Best model: the
          row Home names, the highest total profit (or average hits) among the rows with enough live draws. A combination is the same one when its members
          are the same. Users see the count for today&apos;s holders only, as draws in a row and a score. How long a place was held says nothing about the
          next draw.
        </>
      }
    >
      {games.map((g) => (
        <details className="fold" key={g.game}>
          <summary>
            {gameTitle(g.game)}: {g.draws} draws{g.from ? ` since ${day(g.from)}` : ''}
          </summary>
          <TopRuns title="Best model" runs={g.best} />
          <TopRuns title="Best combination" runs={g.combination} />
        </details>
      ))}
    </Card>
  );
}
function TopRuns({ title, runs }: { title: string; runs: TopRun[] }) {
  if (!runs.length) return null;
  return (
    <Scroll>
      <table className="tbl">
        <thead>
          <tr>
            <th>{title}</th>
            <th>From</th>
            <th>To</th>
            <th className="num">Draws</th>
          </tr>
        </thead>
        <tbody>
          {runs.map((r, i) => (
            <tr key={`${r.from ?? 'now'}-${i}`}>
              <td>{r.names.map(short).join(' + ')}</td>
              <td>{r.from ? day(r.from) : 'the coming draw'}</td>
              <td>{r.to ? day(r.to) : 'the coming draw'}</td>
              <td className="num">{r.draws}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Scroll>
  );
}
