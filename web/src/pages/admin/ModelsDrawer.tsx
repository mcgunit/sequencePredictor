import { Fragment, useState } from 'react';
import { getAdminModelsGame, type Combination, type GameLiveness, type LearningCheck, type ModelsGameView, type MultiPick, type RankRow, type TrainingRecord } from '../../api';
import { DASH, cap, count, day, fixed, isNum, perUnit, plural, range, share, short, signedFixed, stamp } from '../../format';
import { useLoad } from '../../hooks/useLoad';
import { useScope } from '../../hooks/useUrlState';
import Drawer, { Section } from '../../components/admin/Drawer';
import Chip, { ManualChip } from '../../components/admin/Chip';
import { Scroll } from '../../components/admin/Card';
import ScopeSwitch from '../../components/admin/ScopeSwitch';
import { Failed, Loading } from '../../components/admin/States';
import { boundWord, chanceLine, freshText, isMarketGame, recordText, sinceValue, topWhose, units, valueCell } from './bits';
import { MARGIN_MIN, aboveLevel } from '../../margin';
import { SeesLines, UNCHECKED_TITLE, plantedTitle, reacts, reactsSpecial, reactsText, reactsTitle, specialTitle, specialsOf, usePlanted, useUnchecked } from './planted';
import { FieldHelp } from '../../components/Help';

// One game's ranking (GET /api/admin/models/:game?scope=all|top): every row, or its top five, with its
// value, record, since-freeze value and average hits or best day, and its Q0 row test on its own line; the lotto
// multi-pick table; the best combination, whose value always travels with its control's p value.
export default function ModelsDrawer({ game, onClose }: { game: string; onClose: () => void }) {
  const [scope, setScope] = useScope();
  const load = useLoad(() => getAdminModelsGame(game, scope), [game, scope]);
  const d = load.kind === 'ok' ? load.data : null;
  return (
    <Drawer
      title={game}
      sub={d ? `${d.group} · ranked by ${d.measure.text} · ${d.window} · ranking ${stamp(d.generatedAt)} · Brussels time` : 'Ranking'}
      onClose={onClose}
    >
      {load.kind === 'loading' ? <Loading /> : null}
      {load.kind === 'error' ? <Failed error={load.error} retry={load.retry} bare /> : null}
      {d ? (
        <>
          <RankingSection d={d} scope={scope} setScope={setScope} busy={load.busy} />
          {d.multiPick ? <MultiPickSection mp={d.multiPick} unit={d.unit} scope={d.scope} /> : null}
          {d.combination ? <CombinationSection c={d.combination} unit={d.unit} /> : null}
        </>
      ) : null}
    </Drawer>
  );
}

function RankingSection({ d, scope, setScope, busy }: { d: ModelsGameView; scope: 'all' | 'top'; setScope: (s: 'all' | 'top') => void; busy: boolean }) {
  const [sizes, setSizes] = useState<string | null>(null);
  const hits = d.metric === 'avg_hits';
  const t = d.chance.test;
  // the since record counts live draws only: a market game's days, a lottery game's tickets saved before the close
  const liveSince = Boolean(d.since && d.since.live);
  const live = d.rankedOn === 'live';
  const since = d.since && !d.since.none ? d.since : null;
  const checked = d.rows.filter((r) => r.learning);
  // the rows read on their training draws (validation share 0, 20 Dec 2026) are named apart: no validation loss
  // explains their tag
  // a bare 'unchecked' label (no check on either basis) is counted in neither sentence (20 Dec 2026)
  const onValidation = checked.filter((r) => r.learning?.basis !== 'training' && r.learning?.verdict !== 'unchecked');
  const onTraining = checked.filter((r) => r.learning?.basis === 'training');
  const flagged = onValidation.filter((r) => r.learning?.verdict === 'counts-only' && !reacts(r.learning) && !reactsSpecial(r.learning)).length;
  const reacting = onValidation.filter((r) => reacts(r.learning)).map((r) => short(r.row));
  // the special numbers read apart (2026-12-29); a row of both is in both lists
  const reactingSpecial = onValidation.filter((r) => reactsSpecial(r.learning)).map((r) => short(r.row));
  const learns = onValidation.filter((r) => r.learning?.verdict === 'learns').map((r) => short(r.row));
  const flaggedTraining = onTraining.filter((r) => r.learning?.verdict === 'counts-only').length;
  // too few validation windows to read (21 Dec 2026): named apart, counted in neither sentence above
  const tooFew = checked.filter((r) => fewValidationWindows(r.learning)).length;
  return (
    <Section
      title="Ranking"
      aside={
        <>
          <Chip>
            {d.shown} of {d.of} rows{busy ? ' · updating' : ''}
          </Chip>
          <ScopeSwitch scope={scope} onChange={setScope} />
        </>
      }
    >
      <p className="line">
        {hits ? (
          <>
            Value: <b>average hits per {perUnit(d.unit)}</b> over {live ? `the live record: the ${units(d.unit)} whose ticket was saved before the sales close` : `every scored ${perUnit(d.unit)}`};
            ranked from {count(d.minDraws, d.unit)}{live ? ' live' : ''}, shorter records are marked &ldquo;short record&rdquo;.
          </>
        ) : (
          <>
            Value: <b>{d.measure.text}</b>
            {d.measure.bound ? `, ${d.measure.bound}` : ''}
            {d.measure.capEur !== null ? `, capped at ${d.measure.capEur} EUR` : ''}, measured against {d.measure.against ?? DASH}
            {live ? `, over the live record: the ${units(d.unit)} whose ticket was saved before the sales close` : ''}. The raw profit per bet stands under it; ranked
            from {count(d.minDraws, d.unit)}{live ? ' live' : ''}, shorter records are marked &ldquo;short record&rdquo;.
          </>
        )}
        {live
          ? ` Ranked on the live record since 27 Oct 2026 (the decision): a ticket rewritten after the draw is scored as it stood at the close; every stored ${perUnit(d.unit)}'s value stands under the live one (ranked from ${count(d.allMinDraws, d.unit)} there). The users' Top 5 follows this order.`
          : ''}
      </p>
      {d.liveness ? <LivenessLine l={d.liveness} unit={d.unit} /> : null}
      <p className="line">
        {t ? (
          <>
            Q0 chance (under each row): its hits per {perUnit(d.unit)} on its live {units(d.unit)} against{' '}
            {t.method === 'permutation' ? `its own tickets shuffled within blocks of ${t.block ?? 7} live ${units(d.unit)}` : 'what fair draws give its own tickets'}, p
            and - for the {t.family} rows with ≥ {count(t.minDraws, d.unit)} live - corrected for the rows compared (Holm).{' '}
            {t.family ? `${t.under} under 5%, ≈${fixed(t.expected, 2)} by chance; ${t.holds} hold; ${t.followed} followed, ${t.confirmed} confirmed on new ${units(d.unit)}.` : `No row has ${count(t.minDraws, d.unit)} live yet.`}{' '}
            Only a confirmed row has shown something; nothing here is greyed{d.chance.inTile ? '' : ', and for this payout game the test is on hits, information only'}.
          </>
        ) : (
          `Q0 chance: no row test (${d.chance.error ?? 'not in the report'}).`
        )}
      </p>
      {since ? (
        <p className="line">
          Since {day(since.date)} ({since.label}): from {count(since.minDraws, d.unit)}
          {since.live ? `, ${since.live}` : ''}; best {short(since.bestModel)}.
        </p>
      ) : null}
      <p className="line">
        Top 5{d.scope === 'all' ? ' (tagged)' : ''}: {d.top.map(short).join(', ') || DASH}, {topWhose(d)}
        {isMarketGame(d.game) ? '.' : ': the first five ranked rows in the newest day\'s table, a ranked row missing from it passed over.'}
      </p>
      {checked.length ? (
        // one line of counts since 25 Dec 2026; what the tags and the lines under the rows mean is behind its "?"
        <FieldHelp
          title="the learning check"
          label={
            <p className="line">
              Learning check:{' '}
              {[
                learns.length ? `${learns.join(', ')} ${learns.length === 1 ? 'sees' : 'see'} a pattern, to be confirmed` : '',
                reacting.length ? `${reacting.join(', ')} ${reacting.length === 1 ? 'reacts' : 'react'} to the last draws, to be confirmed` : '',
                reactingSpecial.length ? `${reactingSpecial.join(', ')} ${reactingSpecial.length === 1 ? 'reacts' : 'react'} to the last draws with ${reactingSpecial.length === 1 ? 'its' : 'their'} ${specialsOf(d.game).name}, to be confirmed` : '',
                onValidation.length ? `${flagged} of ${plural(onValidation.length, 'deep-learning row')} no better than the frequencies` : '',
                onTraining.length ? `${flaggedTraining} of ${onTraining.length} so on ${onTraining.length === 1 ? 'its' : 'their'} training draws` : '',
                tooFew ? `${tooFew} not checked, too few validation windows` : '',
              ]
                .filter(Boolean)
                .join('; ') || 'no row could be checked'}
              .
            </p>
          }
        >
          <p>
            &ldquo;No better than the frequencies&rdquo;: on the newest day the row ran, its validation loss did not get below that of the training
            split&apos;s frequencies per position by more than an output that ignores its input gets on the same windows. It says that this row showed no
            pattern, not that the draws hold none. A row that did get below it reads &ldquo;sees a pattern, to be confirmed&rdquo;. One ticket on every window says no more than that either.
          </p>
          <p>
            What the row could have shown stands under its name. It is trained on made-up draws with a known pattern, a digit that follows the previous one:
            one higher than the digit before it in the same position. The line gives how often that has to happen before the row sees it, and how often it
            still missed it. A weaker pattern, or one of another kind, can pass unseen. Rows that read a draw of Lotto, EuroMillions, EuroDreams, Vikinglotto
            or Keno as a set of numbers are tested on draws of that game&apos;s size, with a number that follows one of the previous draw, and so is every boosting row on
            its own game. The others are tested on draws of the Pick3 shape (Joker+ has its own), so there the line speaks of the row&apos;s settings, not of the game.
            &ldquo;A rule in the stars alone&rdquo; (or the dream number, Viking number or zodiac sign): the same test on draws of the game&apos;s own size, with
            fair numbers and a pattern in those only. It stands there once it was run.
          </p>
          <p>
            &ldquo;Reacts to the last draws, to be confirmed&rdquo;, on those five games: its loss is no better than the frequencies&apos;, but the numbers it leans
            towards after a draw came more often than by chance. It says that the row reads its input, not that its tickets win; new draws have to confirm it.
            The stars, dream number, Viking number and zodiac sign (Joker+) are read apart, and the tag then names them.
          </p>
          <p>
            &ldquo;Not checked yet at the served settings&rdquo;: no test since the row&apos;s settings or code last changed. On the server,{' '}
            <code>python3 -m src.PlantedControl --game {d.game} --record</code> tests every row that needs it. A
            boosting row is tested by its name (<code>--row &quot;XGBoost Model&quot;</code>), and its line stands here once that was done.
          </p>
          <p>
            &ldquo;Its probabilities move with its input&rdquo;: the largest difference of one probability between two validation windows. A row can serve one
            ticket on all of them and still read its input.
          </p>
          {onTraining.length ? (
            <p>
              A row that trains on every draw (validation share 0) is read on its training draws. That can never show that it learns, and a weak pattern that a
              regularised row does not fit can still read &ldquo;no better than the frequencies&rdquo; there; the others read &ldquo;not checked: trains on
              every draw&rdquo;.
            </p>
          ) : null}
          {tooFew ? (
            <p>
              Under {MIN_VALIDATION_WINDOWS} validation windows the check gives no verdict; the tag&apos;s title gives the losses.
            </p>
          ) : null}
          <p>A label only (from 25 Oct 2026): the ranking does not read it, and the users&apos; pages do not show it. Controls › Signals lists every row that sees a pattern and still runs.</p>
        </FieldHelp>
      ) : null}
      <Scroll>
        <table className="tbl">
          <thead>
            <tr>
              <th className="rk">#</th>
              <th>Row</th>
              <th className="num last-sm">Value</th>
              <th className="num hide-sm">{cap(units(d.unit))}</th>
              <th className="num hide-sm">Since {since ? day(since.date) : ''}</th>
              {/* pick3 since 22 Dec 2026: digits in place (a report from before has no digitsShared and keeps the old label) */}
              <th className="num hide-sm">{hits ? 'Best' : d.rows.some((r) => r.digitsShared !== null) ? 'In place' : 'Avg hits'}</th>
            </tr>
          </thead>
          <tbody>
            {d.rows.map((r) => (
              <Fragment key={r.row}>
                <RankLine d={d} r={r} liveSince={liveSince} sizesOpen={sizes === r.row} onSizes={() => setSizes((x) => (x === r.row ? null : r.row))} />
                {sizes === r.row && r.bySize ? <SizesRow r={r} /> : null}
              </Fragment>
            ))}
          </tbody>
        </table>
      </Scroll>
    </Section>
  );
}

// A lottery game's liveness, as the daily report judged it (src/Liveness.py, 27 Oct 2026): how many draws were live as
// stored, how many more with a ticket rewritten after the draw (the live record scores the ticket that stood at the close,
// and the audit says what the rewrites changed), the rows back-built or late and the newest, and how it was judged. The
// counts are the draw pages' markers.
function LivenessLine({ l, unit }: { l: GameLiveness; unit: string }) {
  const how =
    l.checked === 'stamp+git'
      ? 'judged by the tickets\' stamps and git'
      : l.checked === 'stamp only'
        ? `git could not be read (${l.error ?? DASH}): judged by the stamps and the last check`
        : `not judged (${l.error ?? 'no evidence'}): every row counts as not live and the ranking stays on every stored ${perUnit(unit)}`;
  // not judged, or 'unchecked' (no git and no earlier check): no counts - an unchecked row is no evidence of a late ticket
  if (l.draws === null || l.checked === 'unchecked') {
    return <p className="line">Live record: {how}.</p>;
  }
  const rewritten = (l.allCounted ?? 0) - (l.allLive ?? 0);
  const a = l.rewriteAudit;
  // each count with what it is over in its own sentence (27 Oct 2026 review: the rewritten rows' count stood next to
  // the draws rewritten with no other row late, though most of those rows sit on draws with a late row as well)
  const parts = [
    `Live record (${how}): ${l.allCounted ?? DASH} of ${count(l.draws, unit)} with every row in it - ${l.allLive ?? DASH} live as stored${
      rewritten > 0 ? `, ${rewritten} with a ticket rewritten after the draw, scored as it stood at the close` : ''}.`,
    l.rowsRecovered
      ? `${plural(l.rowsRecovered, 'row')} rewritten after the draw in all, scored as they stood at the close: ${a.hitsAtClose ?? DASH} hits, where the rewrites score ${a.hitsStored ?? DASH}.`
      : '',
    l.rowsNotLive
      ? `${plural(l.rowsNotLive, 'row')} not live (back-built or late, or a second row of one name) on ${count((l.draws ?? 0) - (l.allCounted ?? 0), unit)}, newest ${
        l.newestNotLive ? day(l.newestNotLive) : DASH}; every later ${perUnit(unit)} has every row in the live record.`
      : 'No row back-built or late.',
    `The users' history leaves a ${perUnit(unit)} out of its totals when a ticket of its five was not out before the close, a rewritten one included.`,
    l.unscheduled.length ? `${count(l.unscheduled.length, unit)} on a weekday src/drawClose.json does not list: check the schedule.` : '',
  ];
  return <p className="line">{parts.filter(Boolean).join(' ')}</p>;
}

function RankLine({ d, r, liveSince, sizesOpen, onSizes }: { d: ModelsGameView; r: RankRow; liveSince: boolean; sizesOpen: boolean; onSizes: () => void }) {
  const hits = d.metric === 'avg_hits';
  const v = valueCell(d, r.value, r.profitPerBet, r.bets);
  // its Q0 test on its own line (its live mean, draws and null with its p), and a followed row's new draws
  const t = d.chance.test;
  const chance = t && r.chance && r.chance.p !== null ? `Q0: ${chanceLine(r.chance, d.unit, t.method, false)}` : '';
  const fresh = t && r.chance?.fresh ? freshText(r.chance.fresh, d.unit, t.method, t.verdictAlpha) : '';
  const sinceText = r.since === undefined ? '' : r.since === null ? 'no draw since' : hits ? fixed(r.since.value) : signedFixed(r.since.value);
  // a profit bound says what it is measured against under the number, as the Value column does
  const sinceBound = r.since && !hits ? boundWord(d) : '';
  const sinceSub = r.since ? `${count(r.since.draws, d.unit)}${liveSince ? ' live' : ''}${r.since.young ? ' · few' : ''}${sinceBound ? ` · ${sinceBound}` : ''}` : '';
  // ranked on the live record: every stored draw's value under the live one
  const allText = r.allValue !== null ? `every ${perUnit(d.unit)} ${hits ? fixed(r.allValue) : signedFixed(r.allValue)}` : '';
  const last = hits ? (r.bestDay === null ? DASH : `${r.bestDay} ${r.bestDay === 1 ? 'hit' : 'hits'}`) : fixed(r.avgHits);
  // pick3 (22 Dec 2026): avgHits and bestDay count digits in place - "best draw 3" is a straight; the distinct digits
  // shared, whichever their place (the old count), stand under it by name
  const inPlace = !hits && r.digitsShared !== null;
  const lastSub = hits ? `on one ${perUnit(d.unit)}` : `best ${perUnit(d.unit)} ${r.bestDay ?? DASH}${inPlace ? ' in place' : ''}`;
  return (
    <tr>
      <td className="rk">{r.rank}</td>
      <td className="w-name">
        {short(r.row)}
        {r.top && d.scope === 'all' ? <span className="tag">top 5</span> : null}
        <LearningTag l={r.learning} game={d.game} row={r.row} />
        <ManualChip keys={r.manual} now />
        {r.young ? (
          <>
            {' '}
            <Chip kind="dim">short record</Chip>
          </>
        ) : null}
        {chance ? <span className="sub">{chance}</span> : null}
        {fresh ? <span className="sub">{fresh}</span> : null}
        <SeesLines l={r.learning} game={d.game} row={r.row} />
        {r.trained ? (
          <span className="sub" title={trainedTitle(r.trained)}>
            {trainedText(r.trained)}
          </span>
        ) : null}
        <span className="sub show-sm">
          {recordText(r.draws, d.unit, r.live, r.recovered)}
          {sinceText ? ` · since ${r.since ? sinceValue(d, r.since.value) : sinceText}${r.since ? ` (${count(r.since.draws, d.unit)}${liveSince ? ' live' : ''}${r.since.young ? ' · few' : ''})` : ''}` : ''} ·{' '}
          {hits ? `best ${last}` : inPlace ? `in place ${last} · digits shared ${fixed(r.digitsShared)}` : `avg hits ${last}`}
        </span>
        {r.bySize ? (
          <span className="sub">
            <button type="button" className="linkbtn" aria-expanded={sizesOpen} onClick={onSizes}>
              {sizesOpen ? 'Hide ticket sizes' : 'Per ticket size'}
            </button>
          </span>
        ) : null}
      </td>
      <td className="num last-sm">
        <b>{v.main}</b>
        {hits ? null : <span className="sub">{`raw ${signedFixed(r.profitPerBet)} · ${r.bets ?? DASH} bets`}</span>}
        {allText ? <span className="sub">{allText}</span> : null}
      </td>
      <td className="num hide-sm">
        {count(r.draws, d.unit)}
        {r.live !== null && r.draws !== null ? (
          <span className="sub">
            {r.live >= r.draws ? 'all live' : `${r.live} live`}
            {r.recovered ? `, ${r.recovered} as saved before the close` : ''}
          </span>
        ) : null}
      </td>
      <td className="num hide-sm">
        {sinceText || DASH}
        {sinceSub ? <span className="sub">{sinceSub}</span> : null}
      </td>
      <td className="num hide-sm">
        {last}
        <span className="sub">{lastSub}</span>
        {inPlace ? <span className="sub">digits shared {fixed(r.digitsShared)}</span> : null}
      </td>
    </tr>
  );
}

// How much the weights behind a deep-learning row's newest ticket were trained (src/WeightsStamp.py, 2026-12-22): one
// short line under the row - the epochs since the weights' last fresh start and that start's date - with the rest in
// its title. A row that trains on every draw (validation share 0) has no stopping rule but its time budget, so this
// count is the amount of training it serves with; a backtest or a tuner trial starts from fresh weights instead.
// A day made again (liveWeights false) trained from fresh weights in a temporary folder: said, with its own epochs.
export function trainedText(t: TrainingRecord): string {
  if (!t.liveWeights) return `Newest ticket: made again from fresh weights, ${plural(t.cumulativeEpochs, 'epoch')}`;
  const since = t.freshStart ? ` since its fresh start, ${day(t.freshStart)}` : t.countedFrom ? ` counted from ${day(t.countedFrom)} (fresh start earlier)` : '';
  return `Trained ${plural(t.cumulativeEpochs, 'epoch')}${since}`;
}
export function trainedTitle(t: TrainingRecord): string {
  const zero = t.validationShare === 0;
  return [
    t.liveWeights
      ? `The weights behind this row's newest ticket: ${plural(t.cumulativeEpochs, 'epoch')} in ${isNum(t.runs) ? plural(t.runs, 'run') : 'its runs'}${
        t.freshStart ? ` since they were started fresh on the draw of ${day(t.freshStart)}` : t.countedFrom ? `, counted from the draw of ${day(t.countedFrom)}: their fresh start was before the count existed` : ''
      }; the newest run trained ${isNum(t.epochs) ? plural(t.epochs, 'epoch') : DASH}${t.restored ? ', which the warm-start guard discarded (the loaded weights were better on the validation draws)' : ''}.${
          t.challenge ? ` It also tried a fresh start, after seven runs in a row above the frequencies, and kept the ${t.challenge} weights.` : ''}`
      : `This day was made again (a rebuild, or a run repeated on the same draw): the row trained from fresh weights for ${isNum(t.epochs) ? plural(t.epochs, 'epoch') : DASH} in a temporary folder, and its stored weights were left as they are.`,
    t.fittedThrough ? `Fitted through the draw of ${day(t.fittedThrough)}.` : '',
    zero
      ? 'No draw is held back (validation share 0, or too few draws to check on): the row trains on every draw and each day continues from the day before, so only the time budget ends a day\'s training. A backtest or a tuner trial starts from fresh weights and has had less training than this.'
      : 'Each day continues from the stored weights; a run that does not beat them on the validation draws is discarded and adds no epochs.',
    t.date ? `From the day file of ${day(t.date)}; a record only, the ranking does not read it.` : 'A record only, the ranking does not read it.',
  ]
    .filter(Boolean)
    .join(' ');
}

// The "no better than the frequencies" tag of a deep-learning row (25 Oct 2026, src/LearningCheck.py): on a
// counts-only verdict, its title giving the row's validation loss against the frequencies' loss, the bar it had
// to clear, whether it ignores its input and the date its data runs to. A row that learns gets an outlined chip since
// 27 Dec 2026; a row without a check (every other row) gets nothing. The Models page tags its best row and top five with it too. Since 20 Dec 2026 a
// row with validation share 0 is read on its training draws: its tag says so and its title (trainingTitle) gives
// those numbers; the unchecked text is chosen on the window count, not on the rounded losses.
// src/LearningCheck.check_predictions reads no verdict under this many validation windows (21 Dec 2026)
const MIN_VALIDATION_WINDOWS = 20;
// unchecked on its validation windows, too few of them (21 Dec 2026): the only unchecked label with a window count
// on the validation basis - the bare one (no validation draws) carries 0
export function fewValidationWindows(l: LearningCheck | null | undefined): boolean {
  return Boolean(l && l.verdict === 'unchecked' && l.basis !== 'training' && isNum(l.windows) && l.windows > 0);
}
function fewWindowsTitle(l: LearningCheck): string {
  return [
    `Not checked: ${l.windows} validation windows, under the ${MIN_VALIDATION_WINDOWS} the check needs - on so few the bar a row has to clear is out of reach and one or two equal tickets would read as input-blind, so no verdict and no input-blind fact are read.`,
    `Validation loss ${fixed(l.valLoss, 4)} against ${fixed(l.baselineLoss, 4)} for the training split's frequencies (margin ${fixed(l.margin, 4)}); the same ticket on ${share(l.sameTicket)} of them.`,
    `Data up to ${day(l.date)}; a label only, the ranking does not read it.`,
  ].join(' ');
}

// The planted control (23 Dec 2026, ./planted.tsx): with `row`, a counts-only tag of a row whose control - at the
// served settings - failed the strongest plant reads 'blind at these settings' instead, and every tag's title ends
// with what the control read (or that the served settings were not checked; since 25 Dec 2026 also for a row that never
// had a control).
export function LearningTag({ l, game, row }: { l: LearningCheck | null | undefined; game?: string; row?: string }) {
  const planted = usePlanted(game, row);
  const unchecked = useUnchecked(game, row);
  const withPlanted = (title: string) => (planted ? `${title} ${plantedTitle(planted, game)}` : unchecked ? `${title} ${UNCHECKED_TITLE}` : title);
  // 2026-12-28: before the blind tag and the frequencies', since a row that reacts here is neither
  if (l && (reacts(l) || reactsSpecial(l))) {
    return (
      <span className="learns" title={withPlanted(learningTitle(l, game))}>
        <Chip kind="hi">{reactsText(l, game)}</Chip>
      </span>
    );
  }
  if (l && l.verdict === 'counts-only' && planted && planted.current && planted.blind) {
    return (
      <span className="tag" title={withPlanted(l.basis === 'training' && l.training ? trainingTitle(l, game) : learningTitle(l, game))}>
        blind at these settings
      </span>
    );
  }
  if (l && fewValidationWindows(l)) {
    return (
      <span className="tag" title={fewWindowsTitle(l)}>
        not checked: too few validation windows
      </span>
    );
  }
  // a row that trains on every draw (validation share 0, 15 Dec 2026) cannot be checked: said, not left blank; since
  // 20 Dec 2026 its title gives what its training draws show
  if (l && l.verdict === 'unchecked') {
    return (
      <span className="tag" title={withPlanted(l.training ? trainingTitle(l, game) : `This row holds no draw back from training (validation share 0, or too few draws to hold any back), so there is no validation loss to check it on${l.date ? `. Data up to ${l.date}` : ''}.`)}>
        not checked: trains on every draw
      </span>
    );
  }
  // a row that learns, said since 27 Dec 2026 (until then shown by the absence of a tag): outlined, never a proof - it
  // counts once the row's hits hold on new draws (Controls › Signals)
  if (l && l.verdict === 'learns') {
    return (
      <span className="learns" title={withPlanted(learningTitle(l, game))}>
        <Chip kind="hi">sees a pattern, to be confirmed</Chip>
      </span>
    );
  }
  if (!l || l.verdict !== 'counts-only') return null;
  if (l.basis === 'training' && l.training) {
    return (
      <span className="tag" title={withPlanted(trainingTitle(l, game))}>
        no better than the frequencies on its training draws
      </span>
    );
  }
  return (
    <span className="tag" title={withPlanted(learningTitle(l, game))}>
      no better than the frequencies
    </span>
  );
}

function learningTitle(l: LearningCheck, game?: string): string {
  const bar = isNum(l.baselineLoss) && isNum(l.margin) ? l.baselineLoss - l.margin : null;
  // above the frequencies' own loss: the row memorises its training windows rather than collapsing onto the counts
  const worse = isNum(l.valLoss) && isNum(l.baselineLoss) && l.valLoss > l.baselineLoss;
  const ticket = `the same ticket on ${share(l.sameTicket)} of ${l.windows ?? DASH} validation windows`;
  return [
    `Validation loss ${fixed(l.valLoss, 4)} against ${fixed(l.baselineLoss, 4)} for the training split's frequencies per position${worse ? ' (worse than them)' : ''}.`,
    `A row that learns gets below ${fixed(bar, 4)}: the margin ${fixed(l.margin, 4)} is what an output that ignores its input gets below the frequencies on the same windows.`,
    l.inputBlind ? `Input-blind: ${ticket}.` : `Not input-blind: ${ticket}${worse ? ', so its ticket follows its input but does worse on held-out draws (memorising)' : ''}.`,
    l.spread ? `Between two of those windows a probability differs by at most ${(100 * l.spread.max).toFixed(2)} points, ${(100 * l.spread.mean).toFixed(2)} on average${l.inputBlind && l.spread.max >= 0.0005 ? ': one ticket, but its output does read its input' : ''}.` : '',
    l.bestCase ? `On these windows even a perfect reader would show a pattern only half of the time when at every position a value follows the previous one on ${share(l.bestCase.chance)} of the draws instead of ${share(l.bestCase.fair)}.` : '',
    reactsTitle(l),
    specialTitle(l, game),
    `Checked on the data up to ${day(l.date)}; a label only, the ranking does not read it.`,
  ]
    .filter(Boolean)
    .join(' ');
}

// A row read on its training draws (validation share 0, 20 Dec 2026, src/LearningCheck.check_training): in-sample,
// so it can say counts-only - by its loss alone - but never that the row learns; the ticket and the distance are
// facts beside the verdict
const TRAINING_RULE = "its loss on its training draws is not below the frequencies'";
const TRAINING_FACTS = { inputBlind: 'serves one ticket whatever its input', near: 'output within two standard errors of the frequencies' };
// the number games decode their ticket from the output (deduplicated, ordered): there the per-position argmax is not
// the ticket served, so the title names it as what it is (20 Dec 2026)
const DECODED_GAMES = ['lotto', 'euromillions', 'eurodreams', 'vikinglotto', 'keno'];
function trainingTitle(l: LearningCheck, game?: string): string {
  const t = l.training;
  if (!t) return '';
  const ticket = (v: (number | null)[] | null) => (v && v.length ? v.map((x) => (isNum(x) ? String(x) : DASH)).join('-') : DASH);
  const per = (v: (number | null)[], f: (x: number | null) => string) => v.map(f).join(' / ');
  const draws = (x: number | null) => (isNum(x) ? String(x) : DASH);
  const bar = isNum(t.baselineLoss) && isNum(t.margin) ? t.baselineLoss - t.margin : null;
  const facts = [t.inputBlind ? `${TRAINING_FACTS.inputBlind} (the same ticket on ${share(t.sameTicket)} of the windows)` : '', t.near ? TRAINING_FACTS.near : ''].filter(Boolean);
  const served = game && DECODED_GAMES.includes(game) ? 'per-position argmax of the served output (the ticket is decoded from it)' : 'served';
  const same = t.servedIsCounts === null ? '' : t.servedIsCounts ? ' (the same)' : ` (different; ${per(t.servedGap ?? [], draws)} draws behind the counts value)`;
  return [
    l.verdict === 'counts-only'
      ? `Counts-only on its training draws: ${TRAINING_RULE}.`
      : isNum(t.windows) && t.windows < 20
        ? 'Unchecked: trains on every draw, with too few training windows to read (under 20).'
        : "Unchecked: trains on every draw, and its loss on its training draws is below the frequencies' - by reading its input or by memorising those draws, which they cannot tell apart.",
    `Read on all ${t.windows ?? DASH} of its training windows (validation share 0, or too few draws to hold any back): in-sample, so this can never show that the row learns, and a weak signal that a regularised row does not fit can still read counts-only here.`,
    `Loss ${fixed(t.loss, 4)} against ${fixed(t.baselineLoss, 4)} for the training frequencies${isNum(t.margin) && t.margin > 0 ? `; an output that ignores its input gets to ${fixed(bar, 4)}` : ''}.`,
    facts.length ? `Beside the verdict, not deciding it: ${facts.join('; ')}.` : '',
    `Counts ticket ${ticket(t.countsTicket)}, ${served} ${ticket(t.servedTicket)}${same}; gap between the two most frequent values ${per(t.topGap, draws)} of ${t.draws ?? DASH} draws.`,
    `Argmax on the counts value per position: ${per(t.countsAgree, share)} of the windows; the same ticket on ${share(t.sameTicket)}.`,
    `Distance from the frequencies: mean KL ${fixed(t.meanKl, 5)} nats, at most ${fixed(t.maxDiff, 4)} (${fixed(t.maxSe, 1)} standard errors).`,
    `Data up to ${day(l.date)}; a label only, the ranking does not read it.`,
  ]
    .filter(Boolean)
    .join(' ');
}

// keno: the row's profit per bet at each playable ticket size, in place of the old one-line string
function SizesRow({ r }: { r: RankRow }) {
  return (
    <tr className="sizes">
      <td />
      <td colSpan={5}>
        <table className="tbl">
          <thead>
            <tr>
              <th>Ticket size</th>
              <th className="num">Profit per bet</th>
              <th className="num">Bets</th>
            </tr>
          </thead>
          <tbody>
            {(r.bySize ?? []).map((s) => (
              <tr key={s.size}>
                <td>{s.size} numbers</td>
                <td className="num">{signedFixed(s.profitPerBet)} EUR</td>
                <td className="num">{s.bets ?? DASH}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </td>
    </tr>
  );
}

// a multi-pick rate with a text tag when it is above its chance level (more numbers win more by arithmetic alone).
// Tagged (decision 2026-12-22) only beyond a one-sided binomial margin over the row's n draws and with the minimum of
// draws (margin.ts aboveLevel): a bare rate > level tagged about half of the rows that have nothing.
function Rate({ v, level, n }: { v: number | null; level: number | null; n: number | null }) {
  return (
    <>
      {share(v)}
      {aboveLevel(v, level, n) ? <span className="tag">above chance</span> : null}
    </>
  );
}

function MultiPickSection({ mp, unit, scope }: { mp: MultiPick; unit: string; scope: 'all' | 'top' }) {
  const six = mp.chance[String(mp.draw)] ?? null;
  const nine = mp.chance[String(mp.draw + mp.extra)] ?? null;
  const extras = (xs: (number | null)[], n: number | null) =>
    xs.map((x, i) => (
      <Fragment key={i}>
        {i ? ' · ' : null}
        <Rate v={x} level={mp.perExtraChance} n={n} />
      </Fragment>
    ));
  return (
    <Section title={`Multi-pick (${mp.draw} + ${mp.extra} extra numbers)`} aside={<Chip>{mp.draws ? `${range(mp.draws)} ${units(unit)} per row` : 'no draws yet'}</Chip>}>
      <p className="line">
        Chance of {mp.minHits ?? DASH} or more hits per {perUnit(unit)}: <b>{share(six)}</b> with {mp.draw} numbers, <b>{share(nine)}</b> with {mp.draw + mp.extra} (
        {mp.grids ?? DASH} grids, {mp.price ?? DASH} EUR). Each extra number hits {share(mp.perExtraChance)} by chance. {mp.rowsWithExtras} rows have extras
        {scope === 'top' ? `; ${mp.rows.length} of the top 5 shown` : ''}.
      </p>
      <p className="line">
        More numbers win more by arithmetic alone, so each rate is read against its chance level, over the {units(unit)} with extras; a rate is tagged
        &ldquo;above chance&rdquo; only beyond a one-sided margin over at least {MARGIN_MIN} {units(unit)}. With this many rows a tag or two is still expected by
        luck; a row that stays tagged for many {units(unit)} is the finding, and the ground for rethinking its first {mp.draw} numbers (README roadmap item 10).
      </p>
      <Scroll>
        <table className="tbl">
          <thead>
            <tr>
              <th>Row</th>
              <th className="num">Avg hits {mp.draw} → {mp.draw + mp.extra}</th>
              <th className="num">
                ≥ {mp.minHits ?? DASH} hits, {mp.draw}
              </th>
              <th className="num last-sm">
                ≥ {mp.minHits ?? DASH} hits, {mp.draw + mp.extra}
              </th>
              <th className="hide-sm">Extras hit (7th · 8th · 9th)</th>
            </tr>
          </thead>
          <tbody>
            {mp.rows.map((r) => (
              <tr key={r.row}>
                <td className="w-name">
                  {short(r.row)}
                  {mp.draws && mp.draws.min !== mp.draws.max ? <span className="sub">{count(r.draws, unit)}</span> : null}
                  <span className="sub show-sm">extras hit {extras(r.extraHits, r.draws)}</span>
                </td>
                <td className="num">
                  {fixed(r.avgHits6, 2)} → {fixed(r.avgHits9, 2)}
                </td>
                <td className="num">
                  <Rate v={r.win6} level={six} n={r.draws} />
                </td>
                <td className="num last-sm">
                  <Rate v={r.win9} level={nine} n={r.draws} />
                </td>
                <td className="hide-sm">{extras(r.extraHits, r.draws)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Scroll>
    </Section>
  );
}

function CombinationSection({ c, unit }: { c: Combination; unit: string }) {
  const profit = c.metric === 'profit_per_draw';
  const per = `per ${perUnit(unit)}`;
  const value = (v: number | null) => (profit ? `${signedFixed(v, 2)} EUR ${per}` : `${fixed(v)} hits ${per}`);
  // the measure in the game's own unit, as one clause: "best line held per week, the average of the best member's hits"
  const what = c.measure.text.replace(/per draw/g, per).replace(' (', ', the ').replace(/\)$/, '');
  const control = c.control;
  // what the best set is held against (21 Dec 2026): fresh fair draws (lottery), the days' own outcomes shuffled
  // (markets), or an older report's shuffled lottery draws, which see timing only
  const against =
    control && !('error' in control)
      ? control.null === 'fair'
        ? `${control.replicates ?? DASH} runs of fair draws`
        : control.null === 'shuffled'
          ? `${control.replicates ?? DASH} shuffles of the ${units(unit)}' outcomes`
          : `${control.replicates ?? DASH} shuffles of the real draws (timing only: an older report, no edge test)`
      : '';
  // a p above 0.05 (22 Dec 2026): what it could not tell apart and on how much - never "no edge", which this many
  // draws cannot show
  const on = control && !('error' in control) && control.draws !== null ? ` on ${count(control.draws, unit)}` : '';
  const verdict = control && !('error' in control) && control.consistentWithLuck
    ? control.null === 'fair'
      ? `: not distinguishable from a fair draw${on}`
      : `: not distinguishable from the outcomes shuffled${on}`
    : '';
  // what the control could have seen at this record length (admin.js comboMinEdge): the smallest edge over its own
  // mean it finds about 4 times in 5
  const minEdge = control && !('error' in control) && control.minEdge !== null ? value(control.minEdge) : null;
  const help =
    control && !('error' in control) && control.null !== 'timing'
      ? `The p value is the share of the control's runs whose best set did at least as well. Above 0.05 the best set cannot be told from ${
          control.null === 'fair' ? 'a fair draw' : 'the outcomes shuffled'
        } on this many ${units(unit)}: that is not a finding that there is no edge.${
          minEdge !== null
            ? ` The smallest edge is how far over the control's own average (${fixed(control.bestMean, profit ? 2 : 3)}) a set has to be for this control to find it about 4 times in 5, from the spread of its runs; approximate.`
            : ''
        }`
      : undefined;
  const controlText = !control
    ? 'no control'
    : 'error' in control
      ? `control not available (${control.error})`
      : `p = ${fixed(control.pValue)} against ${against}${verdict}`;
  return (
    <Section title="Best combination" aside={<Chip>every established row · not filtered by the switch</Chip>} help={help}>
      {!c.best ? (
        <p className="line">
          {cap(c.note ?? 'no combination could be scored')} ({c.candidateRows} established {c.candidateRows === 1 ? 'row' : 'rows'}).
        </p>
      ) : (
        <>
          {/* the value, its uncapped state and its p value on one line (plan decision 8) */}
          <p className="line">
            <b>{value(c.best.value)}</b>: {what}
            {profit && c.measure.capped === false ? ', uncapped' : ''} · over {count(c.best.draws, unit)} · {controlText}
          </p>
          {minEdge !== null ? <p className="line">Smallest edge found 4 times in 5: about {minEdge}</p> : null}
          <div className="chips" style={{ marginBottom: 10 }}>
            {c.best.members.map((m) => (
              <Chip key={m} kind="model">
                {short(m)}
              </Chip>
            ))}
            <span className="note">
              {c.best.how}
              {c.best.size !== null ? `, ${c.best.size} rows` : ''}
            </span>
          </div>
          {/* scored on the best set's own draws (those every member has), so it can differ from the row's ranking value */}
          {c.bestSingle ? (
            <p className="line">
              On the same {count(c.bestSingle.draws, unit)} the best set is scored on (those all its members have), the best single row is{' '}
              {short(c.bestSingle.row)} at {value(c.bestSingle.value)}
              {c.beatsBestSingle === true ? ' · the set beats it' : c.beatsBestSingle === false ? ' · the set does not beat it' : ''}; its ranking value above is over
              its own record.
              {profit
                ? ''
                : ' No verdict: the best line held grows with every extra line, so a set is at least as good as any of its own rows by construction.'}
            </p>
          ) : null}
          {profit ? (
            <p className="line">
              Profit per bet {signedFixed(c.best.profitPerBet, 2)} EUR · winning {units(unit)} {share(c.best.winDayRate)} · best {perUnit(unit)} {c.best.bestDay ?? DASH} hits
            </p>
          ) : null}
          <p className="line">
            {c.evaluated ?? DASH} sets searched over {c.candidateRows} established rows
            {control && !('error' in control)
              ? ` · on ${control.null === 'fair' ? 'fair draws' : control.null === 'shuffled' ? `shuffled ${units(unit)}` : 'shuffled draws'} the best set averages ${value(control.bestMean)}, 95th percentile ${value(control.bestP95)}`
              : ''}
            {profit ? '' : ' · the table holds the best pairs, then the best triples, each ranked within its size'}
          </p>
          {c.ranking.length ? (
            <Scroll>
              <table className="tbl">
                <thead>
                  <tr>
                    <th className="rk">#</th>
                    <th>Members</th>
                    <th className="num">Value, {profit ? 'EUR' : 'hits'} {per}</th>
                    <th className="num hide-sm">{cap(units(unit))}</th>
                  </tr>
                </thead>
                <tbody>
                  {c.ranking.map((x, i) => (
                    <tr key={i}>
                      <td className="rk">{i + 1}</td>
                      <td>
                        {x.members.map(short).join(' + ')}
                        <span className="sub">{x.how}</span>
                        <span className="sub show-sm">{count(x.draws, unit)}</span>
                      </td>
                      <td className="num">
                        {profit ? signedFixed(x.value, 2) : fixed(x.value)}
                        {/* the old card's per-set figures: profit per bet and winning share, or average and best hits */}
                        {profit ? (
                          <span className="sub">
                            {signedFixed(x.profitPerBet, 2)} EUR per bet · winning {units(unit)} {share(x.winDayRate)}
                          </span>
                        ) : (
                          <span className="sub">
                            avg {fixed(x.avgHits)} per line · best {perUnit(unit)} {x.bestDay ?? DASH} hits
                          </span>
                        )}
                      </td>
                      <td className="num hide-sm">{x.draws ?? DASH}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Scroll>
          ) : null}
        </>
      )}
    </Section>
  );
}
