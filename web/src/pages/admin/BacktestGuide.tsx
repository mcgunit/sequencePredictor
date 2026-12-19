import { useEffect, useId, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { getAdminBacktestGuide, getAdminGuideAsk, normGuideSets, type BacktestLimits, type GuideSet } from '../../api';
import { short } from '../../format';
import { useLoad } from '../../hooks/useLoad';
import { usePoll } from '../../hooks/usePoll';
import type { Sender } from '../../hooks/useSend';
import { FieldHelp } from '../../components/Help';
import Confirm from '../../components/admin/Confirm';

// Proposals from a language model for a deep-learning row (backtestGuide.js, 13 Dec 2026), in three steps in one
// dialog: copy the prompt the server built (the served settings, the tuner's ranges, every finished backtest of the
// row), paste the model's answer, tick the proposals to queue as tries. No model is called from the server: the
// administrator carries the prompt and the answer. The answer is checked by the server (POST .../guide/check) before
// anything can be queued (POST .../guide/start); editing it asks for a new check.
// Who answers (14 Dec 2026): "I carry it myself" (as above) or one of the local models (the LLM manager lists them).
// A local model is asked in the background (POST .../guide/ask): the DL360 is switched on, the model thinks, and
// the dialog reads the state every 5 s (it can be closed meanwhile: the answer waits). Its proposals arrive checked.
// Little text in view (18 Dec 2026): how the three steps work sits behind the title's "?"; in view stay the line that
// says what leaves the network and how long a local model takes, the states, the counts and the time estimate.
const WIKI = '/admin/wiki/tuning';
const ASK_POLL_MS = 5000;
const mins = (ms: number) => `${Math.max(0, Math.round(ms / 60000))} min`;
const ANSWER_MAX = 12000;
const COUNTS = [1, 2, 3, 4, 5, 6, 7, 8];
const hours = (min: number) => (min < 90 ? `${min} minutes` : `${(min / 60).toFixed(1)} hours`);

export default function BacktestGuide({
  sender,
  table,
  limits,
  onStarted,
  onCancel,
}: {
  sender: Sender;
  table: Record<string, string[]>;
  limits: Record<string, BacktestLimits>;
  onStarted: () => void;
  onCancel: () => void;
}) {
  const rows = Object.keys(table).filter((r) => limits[r]?.gpu);
  const [row, setRow] = useState(rows[0] ?? '');
  const [game, setGame] = useState((table[rows[0] ?? ''] ?? [])[0] ?? '');
  const [count, setCount] = useState(4);
  const guide = useLoad(() => getAdminBacktestGuide(game, row, count), [game, row, count]);
  const g = guide.kind === 'ok' && guide.data.game === game && guide.data.row === row ? guide.data : null;
  const [days, setDays] = useState('');
  const [copied, setCopied] = useState<'yes' | 'select' | null>(null);
  const [answer, setAnswer] = useState('');
  const [sets, setSets] = useState<GuideSet[] | null>(null);
  const [picked, setPicked] = useState<boolean[]>([]);
  const promptBox = useRef<HTMLTextAreaElement>(null);
  const uid = useId();
  // a local model: the last question asked (for any row), read again while the dialog is open
  const [who, setWho] = useState('');   // '' = carried by hand, else a local model's id
  const asked = usePoll(getAdminGuideAsk, ASK_POLL_MS);
  const ask = asked.data?.ask ?? null;
  const models = asked.data?.models ?? [];
  const asking = ask && (ask.status === 'waking' || ask.status === 'asking') ? ask : null;
  const mine = ask && ask.game === game && ask.row === row ? ask : null;   // the question about what is chosen here
  const shownAsk = useRef<string | null>(null);
  // another row or game: its own prompt, so the pasted answer and its proposals no longer belong
  // (before the next effect, which shows a local model's answer for the new choice)
  useEffect(() => {
    setSets(null);
    setCopied(null);
    shownAsk.current = shownAsk.current === null ? null : '';
  }, [game, row, who]);
  // an answer of a local model for this row and game: its proposals, once (a later edit of the ticks stays)
  useEffect(() => {
    if (!who || !mine || mine.status !== 'done' || !mine.sets || shownAsk.current === mine.id) return;
    shownAsk.current = mine.id;
    setSets(mine.sets);
    setPicked(mine.sets.map((s) => Boolean(s.tried)));
  }, [who, mine]);
  // a question is running or answered: open on it
  useEffect(() => {
    if (ask && who === '' && shownAsk.current === null && (asking || (ask.status === 'done' && ask.finishedAt && Date.now() - ask.finishedAt < 12 * 3600 * 1000))) {
      if (rows.includes(ask.row) && (table[ask.row] ?? []).includes(ask.game)) {
        setRow(ask.row);
        setGame(ask.game);
        setWho(ask.model);
      }
    }
    // once, when the first reading arrives
  }, [ask?.id]);

  useEffect(() => {
    if (g) setDays((d) => (d === '' ? String(g.days) : d));
  }, [g]);

  const copy = async () => {
    if (!g) return;
    try {
      await navigator.clipboard.writeText(g.prompt);
      setCopied('yes');
    } catch {
      // no clipboard here (not a secure page): select the text, the reader copies it
      promptBox.current?.focus();
      promptBox.current?.select();
      setCopied('select');
    }
  };

  const n = Number(days);
  const max = limits[row]?.daysMax ?? 1000;
  const chosen = sets ? sets.filter((s, i) => s.tried && picked[i]) : [];
  const badDays = !Number.isInteger(n) || n < 1 || n > max ? `a whole number of draws from 1 to ${max}` : null;
  const bad = !sets && who
    ? asking
      ? 'a model is being asked'
      : null
    : !sets
    ? answer.trim() === ''
      ? 'paste the answer first'
      : answer.length > ANSWER_MAX
        ? `the answer is longer than ${ANSWER_MAX} characters: paste only its JSON`
        : null
    : badDays ?? (chosen.length ? null : 'tick at least one proposal');

  const act = async () => {
    if (bad) return;
    if (!sets && who) {
      shownAsk.current = '';
      const done = await sender.send('/api/admin/backtests/guide/ask', { game, row, count, model: who });
      if (done) void asked.refresh();
      return;
    }
    if (!sets) {
      const done = await sender.send<{ ok: true; message: string; sets?: unknown }>('/api/admin/backtests/guide/check', { game, row, answer });
      if (done) {
        const read = normGuideSets(done.sets);
        setSets(read);
        setPicked(read.map((s) => Boolean(s.tried)));
      }
      return;
    }
    const done = await sender.send('/api/admin/backtests/guide/start', { game, row, days: n, sets: chosen.map((s) => ({ reason: s.reason, values: s.tried })) });
    if (done) onStarted();
  };

  return (
    <Confirm
      title="Ask a language model what to try"
      action={sets ? `Queue ${chosen.length || ''} ${chosen.length === 1 ? 'try' : 'tries'}`.replace(/\s+/g, ' ') : who ? (asking ? 'Asking…' : `Ask ${who}`) : 'Check the answer'}
      busy={sender.busy}
      error={sender.error ?? (sets && days !== '' ? badDays : !sets && answer.length > ANSWER_MAX ? bad : null)}
      disabled={Boolean(bad) || !g}
      onConfirm={() => void act()}
      onCancel={onCancel}
      help={
        <>
          <p>
            For a deep-learning row. The server builds a prompt from the row&apos;s served settings, the tuner&apos;s range for each and every finished backtest of the row;
            a language model answers with proposals of values to try.
          </p>
          <p>
            {who
              ? 'A local model on the DL360 answers. The machine is switched on first (5 to 10 minutes), then the model reads the prompt and thinks: a quarter of an hour or more. You can close this and come back: the answer waits.'
              : 'No model is called from this server: you carry the prompt to a model of your choice and paste its answer back.'}
          </p>
          <p>
            Only the proposals are read from the answer, and each value is checked as a try is. The ticked ones are queued as tries: each is read against the served
            values on the same draws, and a result is served from its own line. More tries on the same draws is more selection on chance: repeat a result (Run again)
            before serving it.
          </p>
        </>
      }
      helpMore={{ to: `${WIKI}#proposals-from-a-language-model`, label: 'Proposals from a language model in the wiki' }}
      // in view: what leaves the network, and how long a local model takes
      lines={[
        who
          ? 'A local model on the DL360: nothing leaves the network. Slow: 5 to 10 min to switch on, then 15 min or more; you can close this meanwhile.'
          : 'Nothing is sent from this server: you carry the prompt and the answer.',
      ]}
    >
      <label className="field">
        <span>Model</span>
        <select
          value={row}
          onChange={(e) => {
            setRow(e.target.value);
            if (!(table[e.target.value] ?? []).includes(game)) setGame((table[e.target.value] ?? [])[0] ?? game);
          }}
        >
          {rows.map((r) => (
            <option key={r} value={r}>
              {short(r)}
            </option>
          ))}
        </select>
      </label>
      <label className="field">
        <span>Game</span>
        <select value={game} onChange={(e) => setGame(e.target.value)}>
          {(table[row] ?? []).map((x) => (
            <option key={x} value={x}>
              {x}
            </option>
          ))}
        </select>
      </label>
      <label className="field">
        <span>Proposals to ask for</span>
        <select value={count} onChange={(e) => setCount(Number(e.target.value))}>
          {COUNTS.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
      </label>

      <label className="field">
        <span>Who answers</span>
        <select value={who} onChange={(e) => setWho(e.target.value)}>
          <option value="">A model of my choice (copy and paste)</option>
          {models.map((m) => (
            <option key={m} value={m}>
              {m} (local, DL360)
            </option>
          ))}
        </select>
        <small>
          {models.length ? 'Local models: ' : 'No local model yet: '}
          <Link to="/admin/llm" onClick={onCancel}>
            LLM manager
          </Link>
        </small>
      </label>

      {who && asking ? (
        <p className="guideask" role="status">
          <b>{asking.status === 'waking' ? 'Switching the DL360 on…' : `${asking.model} is answering…`}</b>
          <span className="sub">
            {asking.game !== game || asking.row !== row ? `for ${short(asking.row)} on ${asking.game} · ` : ''}
            asked by {asking.by}
            {asking.startedAt ? ` · ${mins(Date.now() - asking.startedAt)} ago` : ''}
            {asking.status === 'asking' ? (asking.answerChars ? ` · writing the answer (${asking.answerChars} characters)` : asking.thinking ? ` · thinking (${asking.thinking} characters)` : ' · loading the model and reading the prompt') : ''}
          </span>
          <button type="button" className="btn" disabled={sender.busy} onClick={() => void sender.send('/api/admin/backtests/guide/ask/stop', {}).then(() => asked.refresh())}>
            Stop waiting
          </button>
        </p>
      ) : null}
      {who && !asking && mine && mine.status !== 'done' && mine.error ? (
        <p className="guideask" role="status">
          <b>No answer</b>
          <span className="sub guidebad">{mine.error}</span>
        </p>
      ) : null}
      {who && !asking && mine && mine.status === 'done' ? (
        <p className="guideask" role="status">
          <b>{mine.model} answered</b>
          <span className={mine.error ? 'sub guidebad' : 'sub'}>
            {mine.error ?? mine.message}
            {mine.startedAt && mine.finishedAt ? ` · after ${mins(mine.finishedAt - mine.startedAt)}` : ''}
          </span>
        </p>
      ) : null}

      <label className="field">
        <span>{who ? 'The prompt it gets' : '1 · The prompt'}</span>
        <textarea ref={promptBox} readOnly rows={5} value={g ? g.prompt : guide.kind === 'error' ? '' : 'Building…'} />
        <small>
          {guide.kind === 'error'
            ? guide.error.message
            : g
              ? `${g.settings} settings and ${g.runs} finished ${g.runs === 1 ? 'backtest' : 'backtests'} of this row.`
              : ''}
        </small>
      </label>
      {who ? null : (
      <p className="guidecopy">
        <button type="button" className="btn" onClick={() => void copy()} disabled={!g}>
          Copy the prompt
        </button>{' '}
        <span className="mut" role="status">
          {copied === 'yes' ? 'Copied.' : copied === 'select' ? 'Selected: copy it with Ctrl+C.' : ''}
        </span>
      </p>
      )}

      {who ? null : (
      <div className="field">
        {/* a <div>, not a <label>: the "?" is a button, and a button inside a wrapping label would become the label's control */}
        <FieldHelp label="2 · The model’s answer" title="the model’s answer" htmlFor={`${uid}answer`}>
          Paste the model&apos;s whole answer, or only its JSON. Only the proposals are read from it, and each value is checked as a try is.
        </FieldHelp>
        <textarea
          id={`${uid}answer`}
          rows={5}
          value={answer}
          onChange={(e) => {
            setAnswer(e.target.value);
            setSets(null);
          }}
          placeholder={'{"proposals": [{"reason": "…", "values": {…}}]}'}
          spellCheck={false}
          autoComplete="off"
        />
      </div>
      )}

      {sets ? (
        <fieldset className="tryvals">
          <legend>
            3 · Proposals <span className="mut">· {chosen.length} of {sets.length} ticked</span>
          </legend>
          {sets.map((s, i) => (
            <label key={i} className={s.tried ? 'guideset' : 'guideset off'}>
              <input type="checkbox" checked={Boolean(s.tried) && Boolean(picked[i])} disabled={!s.tried} onChange={(e) => setPicked((p) => p.map((v, j) => (j === i ? e.target.checked : v)))} />
              <span>
                <b>
                  {Object.entries(s.tried ?? s.values)
                    .map(([k, v]) => `${k} = ${String(v)}`)
                    .join(' · ') || 'no values'}
                </b>
                {s.reason ? <span className="sub">{s.reason}</span> : null}
                {s.problem ? <span className="sub guidebad">Cannot be queued: {s.problem}</span> : null}
                {s.notes.map((t) => (
                  <span key={t} className="sub">
                    {t}
                  </span>
                ))}
              </span>
            </label>
          ))}
          <label className="field">
            <span>Draws for each try</span>
            <input value={days} onChange={(e) => setDays(e.target.value)} inputMode="numeric" autoComplete="off" />
            <small>
              {Number.isInteger(n) && n > 0 && chosen.length
                ? `About ${hours(n * 4)} a try, so about ${hours(n * 4 * chosen.length)} for ${chosen.length === 1 ? 'this one' : `these ${chosen.length}`}, and ${hours(n * 4)} more when the served values have no backtest of the same draws yet.`
                : 'About 4 minutes a draw.'}
            </small>
          </label>
          <small className="mut">Nothing that is served changes.</small>
        </fieldset>
      ) : null}
    </Confirm>
  );
}
