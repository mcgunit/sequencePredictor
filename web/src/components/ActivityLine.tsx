import { useEffect, useRef, useState } from 'react';
import { getAdminActivity, type Activity } from '../api';
import { stamp } from '../format';
import { usePoll } from '../hooks/usePoll';
import { Help } from './Help';
import { runningFor, useRefreshWhile } from './RunBanner';

// The administrator's line on Home (27 Dec 2026, activity.js): what runs or waits on this server, the DL360 and the GPU
// worker, asked again every half minute. It always says something: an empty spot could also be a check that failed, and
// this line is read before a machine is shut down. "Safe" only when every source has just answered.
const POLL_MS = 30 * 1000;
const STALE_MS = 90 * 1000;
const AGE_MS = 10 * 1000;
const SOON_MS = 15 * 60 * 1000;

export default function ActivityLine({ homeRunning, refresh }: { homeRunning: boolean; refresh: () => void }) {
  const poll = usePoll(getAdminActivity, POLL_MS);
  // the page's own figures: read again while a job holds the lock, and when what runs has changed
  useRefreshWhile(homeRunning, refresh);
  const a = poll.data;
  const key = a ? a.running.map((r) => `${r.what}@${r.where}`).join('|') : null;
  const last = useRef<string | null>(null);
  useEffect(() => {
    if (key === null) return;
    if (last.current !== null && last.current !== key) refresh();
    last.current = key;
  }, [key, refresh]);

  // an answer from before the tab slept, or while a new one hangs, says nothing about now: its age is looked at again
  // every few seconds, also when no answer comes in
  const [, tick] = useState(0);
  useEffect(() => {
    const timer = setInterval(() => tick((n) => n + 1), AGE_MS);
    return () => clearInterval(timer);
  }, []);
  const old = poll.at === null || Date.now() - poll.at > STALE_MS;
  if (poll.error) return <Line kind="unknown" title="Can't tell if something is running." text="The server did not answer. Don't shut anything down on this." />;
  if (!a || old) return <Line kind="checking" title="Checking what is running…" />;
  return <Shown a={a} />;
}

export function Shown({ a, now = Date.now() }: { a: Activity; now?: number }) {
  const checked = a.checkedAt ? ` Checked ${stamp(a.checkedAt)}.` : '';
  const no = a.unsure.length ? `No answer from ${a.unsure.join(', ')}.` : '';
  const waits = a.queued.length ? (
    <span className="act-i">
      <span className="mut">Waiting:</span> {a.queued.map((q) => `${q.what}${q.what.includes(q.where) ? '' : ` (${q.where})`}`).join(' · ')}
    </span>
  ) : null;
  if (a.state === 'busy') {
    return (
      <Line kind="busy" title="Something is running: don't shut down or restart.">
        {a.running.map((r, i) => {
          const length = runningFor(r.since);
          return (
            <span key={i} className="act-i">
              <b>{r.what}</b>
              {r.what.includes(r.where) ? '' : ` on ${r.where}`}
              {r.byHand ? ', started by hand' : ''}
              {r.since ? `, since ${stamp(r.since)}${length ? ` (${length})` : ''}` : ''}
            </span>
          );
        })}
        {waits}
        {no ? <span className="act-i mut">{no}</span> : null}
      </Line>
    );
  }
  if (a.state === 'waiting') {
    return (
      <Line kind="wait" title="Nothing runs yet, but something waits to start.">
        {waits}
        {no ? <span className="act-i mut">{no}</span> : null}
      </Line>
    );
  }
  if (a.state === 'unknown') {
    return <Line kind="unknown" title="Can't tell if something is running." text={`${no || 'Not every machine answered.'} What did answer runs nothing.${checked}`} />;
  }
  const soon = a.next && Date.parse(a.next.at) - now < SOON_MS;
  if (soon && a.next) {
    return <Line kind="wait" title="Nothing is running, but a start is close." text={`${stamp(a.next.at)}: ${a.next.what}.${checked}`} />;
  }
  const next = a.next ? `Next: ${a.next.what}, ${stamp(a.next.at)}.` : a.schedule === 'on' ? '' : 'The schedule is off: nothing starts by itself.';
  return <Line kind="idle" title="Nothing is running: safe to shut down or restart." text={`${next}${checked}`.trim()} />;
}

function Line({ kind, title, text, children }: { kind: 'busy' | 'wait' | 'unknown' | 'idle' | 'checking'; title: string; text?: string; children?: React.ReactNode }) {
  return (
    <div className={`runbanner act act-${kind}`} role="status">
      <span className={kind === 'busy' || kind === 'checking' ? 'spin' : 'act-dot'} aria-hidden="true" />
      <div>
        <b>{title}</b>{' '}
        {kind === 'checking' ? null : (
          <Help title="what this covers">
            <p>
              This app&apos;s work on this server, the DL360 and the GPU worker: scheduled jobs, controls, backtests, hyperopts, model downloads, questions to
              the language models, and programs of this project started by hand, also in the development folder on this server.
            </p>
            <p>It does not see other projects on these machines.</p>
          </Help>
        )}
        {text ? <span className="act-i mut">{text}</span> : null}
        {children}
      </div>
    </div>
  );
}
