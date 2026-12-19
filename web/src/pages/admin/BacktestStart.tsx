import { useId, useState } from 'react';
import { GAMES, type BacktestLimits, type ParamLine, type ParamValue } from '../../api';
import { short } from '../../format';
import type { Sender } from '../../hooks/useSend';
import { FieldHelp } from '../../components/Help';
import Confirm from '../../components/admin/Confirm';
import { parseValue } from './paramValue';

// Starting a backtest (POST /api/admin/backtests/start, backtests.js): one row on one game over the newest N draws,
// with the served values (the tuned file and the manual values, as the daily run) or the tuned ones alone. Opened
// from a Parameters card (game and row fixed, `rows` the card's backtestable rows) or from the Backtests page (both
// chosen from `table`, {row: [games]}). `limits` gives each row's draws: the deep-learning rows run on the GPU worker,
// 3 draws by default and 30 at most (each draw is a retrain); the others take the props' 90 / 1000.
// Try other values (1 Dec 2026): from a card, `settings` are the model's editable settings; a changed one is sent as
// `tried` and used for this backtest only (backtests.js triedOf). `tryValues` opens the form on that choice.
// Little text in view (18 Dec 2026): what the score is and how the run is queued sit behind the title's "?", what a
// field means behind the "?" beside its name; in view stay one line for where it runs and how long, and the lines
// that prevent a mistake.
const WIKI = '/admin/wiki/tuning';
// about four minutes a draw on the GPU worker
const drawTime = (n: number) => (n * 4 < 90 ? `${n * 4} min` : `${((n * 4) / 60).toFixed(1)} h`);
const text = (v: ParamValue) => (v === null || v === undefined ? '' : String(v));
const servedOf = (l: ParamLine): ParamValue => (l.override ? l.override.value : l.value);
export default function BacktestStart({
  sender,
  game: fixedGame,
  rows: cardRows,
  table,
  daysDefault = 90,
  daysMax = 1000,
  limits,
  settings = [],
  tryValues = false,
  onStarted,
  onCancel,
}: {
  sender: Sender;
  game?: string;
  rows?: string[];
  table?: Record<string, string[]>;
  daysDefault?: number;
  daysMax?: number;
  limits?: Record<string, BacktestLimits>;
  settings?: ParamLine[];
  tryValues?: boolean;
  onStarted: (id: string | null) => void;
  onCancel: () => void;
}) {
  const allRows = cardRows ?? Object.keys(table ?? {});
  const [row, setRow] = useState(allRows[0] ?? '');
  const gamesOf = (r: string) => (fixedGame ? [fixedGame] : (table?.[r] ?? GAMES));
  const [game, setGame] = useState(fixedGame ?? gamesOf(allRows[0] ?? '')[0] ?? 'lotto');
  const limitOf = (r: string): BacktestLimits => limits?.[r] ?? { daysDefault, daysMax, gpu: false, where: 'server' };
  const lim = limitOf(row);
  const [days, setDays] = useState(String(limitOf(allRows[0] ?? '').daysDefault));
  const canTry = settings.length > 0;
  const [values, setValues] = useState<'served' | 'tuned' | 'try'>(tryValues && canTry ? 'try' : 'served');
  const [typed, setTyped] = useState<Record<string, string>>(() => Object.fromEntries(settings.map((l) => [l.key, text(servedOf(l))])));
  const n = Number(days);
  // the changed settings, each parsed as its kind: {tried} or the first one that is not a value
  const tried: Record<string, ParamValue> = {};
  let badValue: string | null = null;
  if (values === 'try') {
    settings.forEach((l) => {
      const raw = typed[l.key] ?? '';
      if (raw.trim() === text(servedOf(l))) return;
      const p = parseValue(l.type, raw);
      if ('error' in p) badValue = badValue ?? `${l.key}: ${p.error}`;
      else tried[l.key] = p.value;
    });
  }
  const changed = Object.keys(tried).length;
  const uid = useId();
  const bad =
    !Number.isInteger(n) || n < 1 || n > lim.daysMax
      ? `a whole number of draws from 1 to ${lim.daysMax}`
      : badValue ?? (values === 'try' && !changed ? 'change at least one value to try' : null);
  const start = async () => {
    if (bad) return;
    const body = values === 'try' ? { game, row, days: n, values: 'served', tried } : { game, row, days: n, values };
    const done = await sender.send<{ ok: true; message: string; id?: string }>('/api/admin/backtests/start', body);
    if (done) onStarted(done.id ?? null);
  };
  return (
    <Confirm
      title={fixedGame && allRows.length === 1 ? `${values === 'try' ? 'Try other values for' : 'Backtest'} ${short(row)} on ${game}` : 'Start a backtest'}
      action={values === 'try' ? `Backtest with ${changed || 'the'} changed ${changed === 1 ? 'value' : 'values'}` : 'Start backtest'}
      busy={sender.busy}
      error={sender.error ?? (days !== '' && !(values === 'try' && !changed && !badValue) ? bad : null)}
      disabled={Boolean(bad) || !row}
      onConfirm={() => void start()}
      onCancel={onCancel}
      // what the score is and how the run is queued, behind the title's "?" (18 Dec 2026)
      help={
        <>
          <p>
            {lim.gpu
              ? 'The deep-learning tuner’s own score: each draw is a retrain on the history before it (240 s of training, as the daily run), scored by how much better than the counts it predicts (0 = no better). The lockbox draws are left out of the score.'
              : 'The weekend tuner’s own score: each draw predicted from the history before it only. The lockbox draws are backtested but never scored or shown.'}
          </p>
          <p>
            {lim.gpu
              ? 'It runs on the GPU worker, one at a time, beside the schedule: it does not wait for the scheduled jobs. A few minutes a draw (2 for the LSTM on lotto; the training stops at 240 s).'
              : lim.where === 'cpu'
                ? 'It runs on the DL360, one at a time, beside the schedule (12 hours at most). The DL360 is switched on if it is off (5 to 10 minutes) and switches itself off after its idle minutes. It is about half this server’s speed: boosting rows can take two hours or more.'
                : 'It waits behind every scheduled job and only starts when it can finish before the next scheduled run (crypto 00:05 UTC, lottery 06:00, stocks 18:05); boosting rows can take an hour or more.'}
          </p>
          {values === 'try' ? (
            <p>
              The tried values are used for this backtest only.
              {lim.gpu ? ' The try is read against the served values on the same draws. When no such backtest exists for today’s draws, one is queued in front of it.' : ''}{' '}
              When the backtest is done, its result shows these values beside the score, with a button to serve them as manual values.
            </p>
          ) : null}
        </>
      }
      helpMore={{ to: `${WIKI}#backtests-from-the-admin-pages`, label: 'Backtests in the wiki' }}
      // in view: where it runs and how long
      lines={[
        lim.gpu
          ? `On the GPU worker, about 4 min a draw${Number.isInteger(n) && n > 0 ? `: about ${drawTime(n)}` : ''}${values === 'try' ? ', and as long again when the served values have no backtest of these draws yet' : ''}.`
          : lim.where === 'cpu'
            ? 'On the DL360 (switched on if it is off), 12 h at most. Boosting rows: 2 h or more.'
            : 'On this server, behind the scheduled jobs. Boosting rows: 1 h or more.',
      ]}
    >
      {!fixedGame || allRows.length > 1 ? (
        <label className="field">
          <span>Model</span>
          <select
            value={row}
            onChange={(e) => {
              setRow(e.target.value);
              if (limitOf(e.target.value).gpu !== lim.gpu || Number(days) > limitOf(e.target.value).daysMax) setDays(String(limitOf(e.target.value).daysDefault));
              if (!fixedGame && !gamesOf(e.target.value).includes(game)) setGame(gamesOf(e.target.value)[0] ?? game);
            }}
          >
            {allRows.map((r) => (
              <option key={r} value={r}>
                {short(r)}
              </option>
            ))}
          </select>
        </label>
      ) : null}
      {!fixedGame ? (
        <label className="field">
          <span>Game</span>
          <select value={game} onChange={(e) => setGame(e.target.value)}>
            {gamesOf(row).map((g) => (
              <option key={g} value={g}>
                {g}
              </option>
            ))}
          </select>
        </label>
      ) : null}
      {/* a <div>, not a <label>: the "?" is a button, and a button inside a wrapping label would become the label's control */}
      <div className="field">
        <FieldHelp label="Draws" htmlFor={`${uid}days`}>
          {lim.gpu
            ? 'The newest draws to retrain, each one a retrain of about 4 minutes.'
            : `The newest draws to walk through. ${lim.daysDefault} is the weekend tuners’ window, so the score compares with the gate’s.`}
        </FieldHelp>
        <input id={`${uid}days`} value={days} onChange={(e) => setDays(e.target.value)} inputMode="numeric" autoComplete="off" />
      </div>
      <div className="field">
        <FieldHelp label="Values" htmlFor={`${uid}values`}>
          <b>Served</b>: the tuned values with the manual ones, as the daily run. <b>Tuned only</b>: the tuners’ values, no manual ones.
          {canTry ? (
            <>
              {' '}
              <b>Try other values</b>: other values, for this backtest only.
            </>
          ) : null}
        </FieldHelp>
        <select id={`${uid}values`} value={values} onChange={(e) => setValues(e.target.value === 'tuned' ? 'tuned' : e.target.value === 'try' && canTry ? 'try' : 'served')}>
          <option value="served">Served (tuned + manual)</option>
          <option value="tuned">Tuned only</option>
          {canTry ? <option value="try">Try other values</option> : null}
        </select>
        {canTry ? null : <small>Other values: from the model’s card on Parameters.</small>}
      </div>
      {values === 'try' ? (
        <fieldset className="tryvals">
          <legend>
            Values to try <span className="mut">· {changed ? `${changed} changed` : 'change one or more'} · the others stay as served</span>
          </legend>
          {settings.map((l) => {
            const raw = typed[l.key] ?? '';
            const isChanged = raw.trim() !== text(servedOf(l));
            const set = (v: string) => setTyped((t) => ({ ...t, [l.key]: v }));
            return (
              <label key={l.key} className={isChanged ? 'tryval on' : 'tryval'}>
                <span>
                  <code>{l.key}</code>
                  {isChanged ? <small> served {text(servedOf(l)) || 'not set'}</small> : null}
                </span>
                {l.type === 'bool' ? (
                  <select value={raw} onChange={(e) => set(e.target.value)}>
                    <option value="true">true</option>
                    <option value="false">false</option>
                  </select>
                ) : (
                  <input value={raw} onChange={(e) => set(e.target.value)} inputMode={l.type === 'int' ? 'numeric' : l.type === 'float' ? 'decimal' : 'text'} autoComplete="off" />
                )}
              </label>
            );
          })}
          <small className="mut">Nothing that is served changes.</small>
        </fieldset>
      ) : null}
    </Confirm>
  );
}
