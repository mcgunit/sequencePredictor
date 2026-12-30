import type { GameSignals, Signal, SignalsView } from '../../api';
import { DASH, count, day, short, stamp } from '../../format';
import type { Load } from '../../hooks/useLoad';
import { Card, Scroll } from '../../components/admin/Card';
import Chip from '../../components/admin/Chip';
import { Failed, Loading } from '../../components/admin/States';
import { GameButton, GroupRow } from './bits';

// The first card of Admin › Controls (27 Dec 2026): per game whether any check found something chance does not easily
// explain (signals.js gathers them and writes the words), and beside it how weak a pattern the checks could have seen,
// so that "nothing found" is never read as "nothing there". It has its own fetch: a failure there costs only this card.
export default function SignalsCard({ load, onOpen }: { load: Load<SignalsView> & { retry: () => void }; onOpen: (game: string) => void }) {
  const d = load.kind === 'ok' ? load.data : null;
  return (
    <Card
      id="signals"
      title="Signals"
      flush={Boolean(d)}
      help={
        <>
          <p>
            <b>Confirmed</b>: a row hit above chance, and it held on new draws it had not been picked on. Only this counts as found.
          </p>
          <p>
            <b>To be confirmed</b>: a deep-learning row beats the plain frequencies on draws it was not trained on, or its numbers follow the last draws there
            (z above 3, set games), or its stars, dream number, Viking number or zodiac sign do, read apart; a row&apos;s hits stay under 5% after the correction for the rows compared; the drawn numbers are uneven; Q2 tells the real draws from fair ones by their order; or the newest draw stands
            out for the autoencoder. With this many rows and games, chance gives one now and then.
          </p>
          <p>
            <b>Nothing found</b> covers only what the checks can see. <i>Rows can see</i>: the weakest made-up pattern a deep-learning row was shown to see at
            its served settings, and the strength it missed; what it can see in the special numbers alone stands under
            its name on Best model &amp; rankings, once tested. <i>Count test sees</i>: how much likelier than the others one number has to be picked before the
            test over all draws notices in half of its looks. Weaker patterns and other kinds stay open.
          </p>
          <p>
            Rows under 5% before the correction, followed rows and market rows against GARCH are on the cards below: chance alone fills those every week. A new
            signal raises a notification when a prediction run or Q2 ends, except the autoencoder&apos;s.
          </p>
          <p>
            On a market, large and small moves come in clusters. That is known volatility clustering: it says nothing about up or down and is no signal, so
            it stands as a note. The market-rows report is not read here: which rows beat uniform and the frequencies is on the Market rows card.
          </p>
        </>
      }
      meta={d ? [`${d.confirmed} confirmed`, `${d.leads} to be confirmed`, d.reportAt ? `report ${stamp(d.reportAt)}` : 'no report yet'] : undefined}
    >
      {load.kind === 'loading' ? (
        <Loading />
      ) : load.kind === 'error' ? (
        <Failed error={load.error} retry={load.retry} />
      ) : (
        <Scroll>
          <table className="tbl">
            <thead>
              <tr>
                <th>Game</th>
                <th className="last-sm">Found</th>
                <th className="hide-sm">Rows can see</th>
                <th className="hide-sm">Count test sees</th>
              </tr>
            </thead>
            <tbody>
              {(['Lottery', 'Markets'] as const).map((name) => (
                <Group key={name} name={name} games={load.data.games.filter((g) => g.group === name)} onOpen={onOpen} />
              ))}
            </tbody>
          </table>
        </Scroll>
      )}
    </Card>
  );
}

function Group({ name, games, onOpen }: { name: string; games: GameSignals[]; onOpen: (game: string) => void }) {
  if (!games.length) return null;
  return (
    <>
      <GroupRow cols={4}>{name}</GroupRow>
      {games.map((g) => {
        const rows = rowsText(g);
        const over = g.drawsSee && g.drawsSee.draws !== null ? `over all ${count(g.drawsSee.draws, g.unit)}` : '';
        return (
          <tr key={g.game}>
            <td className="sym">
              <GameButton game={g.game} onOpen={onOpen} />
            </td>
            <td className="last-sm">
              {g.signals.map((s) => (
                <Found key={s.key} s={s} />
              ))}
              {g.state === 'none' ? <span className="mut">nothing found</span> : null}
              {g.state === 'untested' ? <Chip kind="dim">not checked yet</Chip> : null}
              {g.notes.map((n) => (
                <span key={n} className="sub">
                  {n}
                </span>
              ))}
              {g.checked.length ? <span className="sub">Checked: {g.checked.join(' · ')}</span> : null}
              {g.notChecked.length ? <span className="sub">Not checked: {g.notChecked.join(' · ')}</span> : null}
              <span className="sub show-sm">
                Rows can see: {rows.main}
                {rows.sub ? ` (${rows.sub})` : ''}
              </span>
              {g.market ? null : (
                <span className="sub show-sm">
                  Count test sees: {drawsText(g)}
                  {over ? `, ${over}` : ''}
                </span>
              )}
            </td>
            <td className="hide-sm">
              {g.rowsSee.state === 'seen' ? rows.main : <span className="mut">{rows.main}</span>}
              {rows.sub ? <span className="sub">{rows.sub}</span> : null}
            </td>
            <td className="hide-sm">
              {g.drawsSee ? drawsText(g) : <span className="mut">{drawsText(g)}</span>}
              {over ? <span className="sub">{over}</span> : null}
            </td>
          </tr>
        );
      })}
    </>
  );
}

function Found({ s }: { s: Signal }) {
  return (
    <div className="found">
      <Chip kind={s.state === 'confirmed' ? 'hi' : 'flat'}>{s.state === 'confirmed' ? 'confirmed' : 'to be confirmed'}</Chip> <b>{s.words}</b>
      <span className="sub">
        {s.why}
        {s.since ? ` First seen ${day(s.since.slice(0, 10))}.` : ''}
      </span>
    </div>
  );
}

function rowsText(g: GameSignals): { main: string; sub: string } {
  const r = g.rowsSee;
  if (r.state === 'blind') return { main: 'not even a strong one', sub: r.rows.map(short).join(', ') };
  if (r.state !== 'seen' || !r.words) return { main: 'not known yet', sub: '' };
  return { main: r.words, sub: [r.rows.map(short).join(', '), r.ownShape ? '' : 'on Pick3-shaped draws, not this game’s own'].filter(Boolean).join(' · ') };
}

const drawsText = (g: GameSignals) => (g.drawsSee ? `a number picked ${g.drawsSee.times.toFixed(2)} times as readily as the others` : g.market ? DASH : 'not known yet');
