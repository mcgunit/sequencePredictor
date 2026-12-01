import { Link } from 'react-router-dom';
import { getAdminParameters, type ParamCard, type ParametersView } from '../../../api';
import { Card, Scroll } from '../../../components/admin/Card';
import { DASH, stamp } from '../../../format';
import { useLoad } from '../../../hooks/useLoad';
import type { Workbench } from '../../../workbench';

// Settings and tuning (1 Dec 2026): what steers this market's models, made visible from the workbench. One line per
// model and game from the Parameters view (GET /api/admin/parameters/:game): when a tuner last judged it and what it
// decided (the gate record), and how many manual values are in force. The settings themselves, a backtest of them and
// a tuner run are one link away: the market games use the same three pages as the lottery games.
const newest = (c: ParamCard) => [...c.gates].sort((a, b) => (b.date ?? '').localeCompare(a.date ?? ''))[0] ?? null;

export default function TuningCard({ w }: { w: Workbench }) {
  const games = [w.market, w.weekGame].filter((g): g is string => Boolean(g));
  const load = useLoad(() => Promise.all(games.map((g) => getAdminParameters(g).catch(() => null))), [games.join(',')]);
  const views = load.kind === 'ok' ? load.data.filter((v): v is ParametersView => Boolean(v && v.file.exists)) : [];
  return (
    <Card
      id="tuning"
      title="Settings and tuning"
      help="Each model's settings are tuned in Saturday's weekly tuning, after the morning run: a tuner only replaces a model's settings when the new ones clearly beat the ones in use (the gate). A manual value wins over the tuners until it is released. To steer by hand: open Parameters to see or set a value, or to try other values in a backtest first; open Hyperopts to start a tuner run yourself."
      meta={['tuned weekly, on Saturday', 'the same Parameters, Backtests and Hyperopts pages as the lottery games']}
      flush
    >
      <p className="statusline mut">
        <span className="wb-links">
          {games.map((g) => (
            <Link key={g} to={`/admin/parameters?game=${g}`}>
              {g} parameters ›
            </Link>
          ))}
          <Link to="/admin/backtests">Backtests ›</Link>
          <Link to="/admin/hyperopts">Hyperopts ›</Link>
          <Link to="/admin/tuning">Tuning gates ›</Link>
        </span>
      </p>
      {load.kind === 'loading' ? <p className="note">Loading the settings…</p> : null}
      {load.kind === 'error' ? <p className="note">The settings could not be read: {load.error.message}</p> : null}
      {load.kind === 'ok' && !views.length ? <p className="note">No settings file for this market yet: every model runs on its code defaults until the first weekly tuning.</p> : null}
      {views.length ? (
        <Scroll>
          <table className="tbl">
            <thead>
              <tr>
                <th>Model</th>
                <th>Game</th>
                <th>Last judged by a tuner</th>
                <th className="hide-sm">Decision</th>
                <th className="num">Manual values</th>
              </tr>
            </thead>
            <tbody>
              {views.flatMap((v) =>
                v.groups.flatMap((g) =>
                  g.cards.map((c) => {
                    const gate = newest(c);
                    return (
                      <tr key={`${v.game}-${c.id}`}>
                        <td>
                          <Link to={`/admin/parameters?game=${v.game}#pm-${c.id}`}>{c.title} ›</Link>
                          <span className="sub show-sm">{gate?.decision ?? 'no tuning record'}</span>
                        </td>
                        <td>{v.game}</td>
                        <td>{gate ? `${stamp(gate.date)}${gate.tuner ? ` · ${gate.tuner}` : ''}` : <span className="mut">no tuning record</span>}</td>
                        <td className="hide-sm">{gate?.decision ?? DASH}</td>
                        <td className="num">{c.manual || DASH}</td>
                      </tr>
                    );
                  }),
                ),
              )}
            </tbody>
          </table>
        </Scroll>
      ) : null}
    </Card>
  );
}
