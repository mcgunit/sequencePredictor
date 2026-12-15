import { useEffect, useState } from 'react';
import { getAdminLlm, getAdminLlmRepo, searchAdminLlm, type LlmFileSet, type LlmRepo, type LlmView } from '../../api';
import { stamp } from '../../format';
import { usePoll } from '../../hooks/usePoll';
import { useSend, type Sender } from '../../hooks/useSend';
import { Card } from '../../components/admin/Card';
import Chip from '../../components/admin/Chip';
import Confirm from '../../components/admin/Confirm';
import Toast from '../../components/admin/Toast';
import { Failed, Loading, PageHead } from '../../components/admin/States';

// /admin/llm - LLM manager (llmManager.js, 14 Dec 2026). The language models, not the prediction models: the local
// models that can be asked for proposals (Backtests › Ask a language model), the model files on the share, and a
// download from Hugging Face. A download runs on the GPU worker, one at a time at 950 kB/s (the line to the outside
// carries 1 MB/s in total). A file is deleted from the share behind a confirmation, a split file's parts together,
// never while a download runs (14 Dec 2026). Serve puts a file on the list of the guide's llama.cpp server, which makes
// it a model that can be asked; Stop serving takes it off, the file stays (15 Dec 2026). Read every 15 s.
const POLL_MS = 15000;
const gb = (bytes: number | null) => (bytes === null ? '?' : bytes >= 1e12 ? `${(bytes / 1e12).toFixed(2)} TB` : bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(bytes / 1e6))} MB`);
// a split file's parts belong together: "X-00001-of-00002.gguf" -> "X.gguf" (wholeOf in llmManager.js)
const wholeOf = (p: string) => p.replace(/-\d{5}-of-\d{5}(?=\.gguf$)/, '');
// the name a served file gets unless another is typed (nameOf in llmManager.js)
const nameOf = (p: string) => (wholeOf(p).split('/').pop() ?? '').replace(/\.gguf$/i, '').toLowerCase().replace(/[^a-z0-9_.-]/g, '-').slice(0, 60);
const firstPart = (p: string) => wholeOf(p) === p || /-00001-of-\d{5}\.gguf$/.test(p);
const duration = (bytes: number) => {
  const h = bytes / 950e3 / 3600;
  return h < 1.5 ? `${Math.max(1, Math.round(h * 60))} minutes` : `${h.toFixed(1)} hours`;
};

export default function LlmPage() {
  const poll = usePoll(getAdminLlm, POLL_MS);
  const sender = useSend(() => poll.refresh(), { errorToast: 'Not done: ' });
  const [stopping, setStopping] = useState(false);
  const [deleting, setDeleting] = useState<LlmView['store']['files'] | null>(null);
  const [serving, setServing] = useState<{ path: string; name: string } | null>(null);
  const [unserving, setUnserving] = useState<string | null>(null);
  useEffect(() => {
    document.title = 'LLM manager · Predictor';
  }, []);
  const d = poll.data;
  if (!d) {
    return (
      <>
        <PageHead title="LLM manager" />
        {poll.error ? <Failed error={poll.error} retry={() => void poll.refresh()} /> : <Loading />}
      </>
    );
  }
  const busy = Boolean(d.download?.running) || d.otherDownload.length > 0;
  return (
    <div className="admin">
      <PageHead title="LLM manager" sub="the language models that can be asked for proposals, not the prediction models" />
      <Answering m={d.models} sending={sender.busy} onStop={(id) => { sender.reset(); setUnserving(id); }} />
      <Download d={d} sender={sender} onStop={() => { sender.reset(); setStopping(true); }} />
      <Find free={d.store.free} busy={busy} sender={sender} />
      <Files s={d.store} busy={busy} sending={sender.busy} onDelete={(list) => { sender.reset(); setDeleting(list); }} onServe={(path) => { sender.reset(); setServing({ path, name: nameOf(path) }); }} />
      {serving ? (
        <Confirm
          title="Serve this file as a model?"
          lines={[serving.path, 'It can then be chosen under Who answers (Backtests › Ask a language model). It is loaded on the DL360 only when it is asked.']}
          action="Serve"
          busy={sender.busy}
          error={sender.error}
          disabled={!serving.name.trim()}
          onConfirm={() => void sender.send('/api/admin/llm/serve', { path: serving.path, name: serving.name.trim() }).then((done) => done && setServing(null))}
          onCancel={() => setServing(null)}
        >
          <label className="field">
            <span>Name of the model</span>
            <input value={serving.name} onChange={(e) => setServing({ path: serving.path, name: e.target.value })} autoComplete="off" spellCheck={false} maxLength={60} />
            <small>small letters, digits and . - _</small>
          </label>
        </Confirm>
      ) : null}
      {unserving ? (
        <Confirm
          title={`Stop serving ${unserving}?`}
          lines={['It can no longer be chosen under Who answers. Its file stays on the share and can be served again.']}
          action="Stop serving"
          danger
          busy={sender.busy}
          error={sender.error}
          onConfirm={() => void sender.send('/api/admin/llm/unserve', { name: unserving }).then((done) => done && setUnserving(null))}
          onCancel={() => setUnserving(null)}
        />
      ) : null}
      {deleting ? (
        <Confirm
          title={deleting.length === 1 ? 'Delete this file from the share?' : `Delete these ${deleting.length} files from the share?`}
          lines={[
            ...deleting.map((f) => `${f.path} · ${gb(f.size)}`),
            ...(deleting.length > 1 ? ['They are the parts of one split file: they go together.'] : []),
            'The share keeps no copy: this cannot be undone.',
          ]}
          action={`Delete ${gb(deleting.reduce((sum, f) => sum + f.size, 0))}`}
          danger
          busy={sender.busy}
          error={sender.error}
          onConfirm={() => void sender.send('/api/admin/llm/delete', { paths: deleting.map((f) => f.path) }).then((done) => done && setDeleting(null))}
          onCancel={() => setDeleting(null)}
        />
      ) : null}
      {stopping ? (
        <Confirm
          title="Stop the download?"
          lines={['What it fetched stays on the share. Starting the same download again resumes it.']}
          action="Stop the download"
          danger
          busy={sender.busy}
          error={sender.error}
          onConfirm={() => void sender.send('/api/admin/llm/download/stop', {}).then((done) => done && setStopping(false))}
          onCancel={() => setStopping(false)}
        />
      ) : null}
      <Toast toast={sender.toast} onClose={sender.dismiss} />
    </div>
  );
}

function Answering({ m, sending, onStop }: { m: LlmView['models']; sending: boolean; onStop: (id: string) => void }) {
  return (
    <Card id="answering" title="Models that answer" help="The served models: the row council's, and the files served from this page (Serve, under Files on the share). One of them can be chosen on Backtests › Ask a language model. The DL360 is off unless there is work, so the list is the last one read.">
      {m.error ? <p className="note">{m.error}</p> : null}
      {m.models.length ? (
        <table className="tbl">
          <thead>
            <tr>
              <th>Model</th>
              <th>File</th>
              <th>State</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {m.models.map((x) => (
              <tr key={x.id}>
                <td>{x.id}</td>
                <td style={{ overflowWrap: 'anywhere' }}>{x.file ?? (x.own ? '' : <span className="mut">row council</span>)}</td>
                <td>{!m.live ? <Chip kind="dim">DL360 off</Chip> : x.loaded ? <Chip kind="flat">in memory</Chip> : <Chip kind="dim">loaded when asked</Chip>}</td>
                <td>
                  {x.own && x.file ? (
                    <button type="button" className="btn" disabled={sending} onClick={() => onStop(x.id)}>
                      Stop serving
                    </button>
                  ) : null}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : null}
      <p className="fnote">
        {m.live ? 'Read from the DL360 just now.' : m.at ? `The DL360 does not answer: the list as read ${stamp(m.at)}.` : ''} A file on the share becomes a model with Serve, under Files on the share.
      </p>
    </Card>
  );
}

function Download({ d, sender, onStop }: { d: LlmView; sender: Sender; onStop: () => void }) {
  const dl = d.download;
  if (!dl && !d.otherDownload.length) return null;
  const total = dl ? dl.files.reduce((s, f) => s + f.size, 0) : 0;
  const have = dl ? dl.files.reduce((s, f) => s + Math.min(f.have, f.size), 0) : 0;
  const whole = dl ? dl.files.every((f) => f.done) : false;
  return (
    <Card id="download" title="Download" meta={['Brussels time']}>
      {d.otherDownload.length ? (
        <p className="note">
          <Chip kind="chg">running</Chip> A download started by hand runs on the GPU worker ({d.otherDownload.join(', ')}). No other can start until it is done; its files grow in the list below.
        </p>
      ) : null}
      {dl ? (
        <>
          <p className="note">
            <Chip kind={dl.running ? 'chg' : whole ? 'flat' : 'down'}>{dl.running ? 'running' : whole ? 'done' : 'stopped'}</Chip> <b>{dl.repo}</b> to {dl.folder}/ · {gb(have)} of {gb(total)}
            {dl.running && total > have ? ` · about ${duration(total - have)} left` : ''}
            {dl.at ? ` · started ${stamp(dl.at)} by ${dl.by}` : ''}
          </p>
          <table className="tbl">
            <tbody>
              {dl.files.map((f) => (
                <tr key={f.name}>
                  <td>
                    {f.name}
                    <span className="llm-bar" aria-hidden="true">
                      <i style={{ width: `${f.size ? Math.min(100, (100 * f.have) / f.size) : 0}%` }} />
                    </span>
                  </td>
                  <td className="num">
                    {f.done ? 'whole' : `${gb(f.have)} of ${gb(f.size)}`}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {dl.running ? (
            <div className="acts">
              <button type="button" className="btn danger" disabled={sender.busy} onClick={onStop}>
                Stop the download
              </button>
            </div>
          ) : !whole ? (
            <p className="fnote">Not whole. Start the same download again to resume it.</p>
          ) : null}
        </>
      ) : null}
    </Card>
  );
}

function Find({ free, busy, sender }: { free: number | null; busy: boolean; sender: Sender }) {
  const [typed, setTyped] = useState('');
  const [found, setFound] = useState<LlmRepo[] | null>(null);
  const [repo, setRepo] = useState<string | null>(null);
  const [sets, setSets] = useState<LlmFileSet[] | null>(null);
  const [picked, setPicked] = useState<string[]>([]);
  const [state, setState] = useState<{ busy: boolean; error: string | null }>({ busy: false, error: null });
  const [asking, setAsking] = useState(false);

  const run = async <T,>(what: () => Promise<T>): Promise<T | null> => {
    setState({ busy: true, error: null });
    try {
      const v = await what();
      setState({ busy: false, error: null });
      return v;
    } catch (e) {
      setState({ busy: false, error: (e as Error).message });
      return null;
    }
  };
  const find = async () => {
    setRepo(null);
    setSets(null);
    // owner/name typed: that repository's files at once
    if (/^[\w.-]+\/[\w.-]+$/.test(typed.trim())) return open(typed.trim());
    const v = await run(() => searchAdminLlm(typed.trim()));
    if (v) setFound(v);
    return null;
  };
  const open = async (name: string) => {
    setPicked([]);
    const v = await run(() => getAdminLlmRepo(name));
    if (v) {
      setRepo(name);
      setSets(v);
    }
    return null;
  };
  const chosen = (sets ?? []).filter((s) => picked.includes(s.name));
  const bytes = chosen.reduce((s, x) => s + x.size, 0);
  const paths = chosen.flatMap((s) => s.paths);

  return (
    <Card id="find" title="Download from Hugging Face" help="GGUF files that llama.cpp runs. A download goes to the share, on the GPU worker, one at a time at 950 kB/s: the line to the outside carries 1 MB/s in total, so nothing else should download meanwhile.">
      <form
        className="llm-find"
        onSubmit={(e) => {
          e.preventDefault();
          void find();
        }}
      >
        <label className="field">
          <span>Search, or a repository (owner/name)</span>
          <input value={typed} onChange={(e) => setTyped(e.target.value)} autoComplete="off" spellCheck={false} placeholder="qwen4 35b" />
        </label>
        <button type="submit" className="btn" disabled={state.busy}>
          {state.busy ? 'Looking…' : 'Search'}
        </button>
      </form>
      {state.error ? (
        <p className="note" role="alert">
          <Chip kind="down">not found</Chip> {state.error}
        </p>
      ) : null}
      {found && !repo ? (
        found.length ? (
          <table className="tbl">
            <thead>
              <tr>
                <th>Repository</th>
                <th className="num">Likes</th>
                <th className="num">Since</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {found.map((f) => (
                <tr key={f.repo}>
                  <td>{f.repo}</td>
                  <td className="num">{f.likes}</td>
                  <td className="num">{f.created ?? ''}</td>
                  <td>
                    <button type="button" className="btn" disabled={state.busy} onClick={() => void open(f.repo)}>
                      Files
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p className="note">Nothing found.</p>
        )
      ) : null}
      {repo && sets ? (
        <>
          <p className="note">
            <b>{repo}</b> · {sets.length} {sets.length === 1 ? 'file' : 'files'}{' '}
            {found ? (
              <button type="button" className="linkbtn" onClick={() => { setRepo(null); setSets(null); }}>
                ‹ back to the search
              </button>
            ) : null}
          </p>
          <table className="tbl">
            <tbody>
              {sets.map((s) => (
                <tr key={s.name}>
                  <td>
                    <label>
                      <input type="checkbox" checked={picked.includes(s.name)} onChange={(e) => setPicked((p) => (e.target.checked ? [...p, s.name] : p.filter((x) => x !== s.name)))} /> {s.name}
                      {s.paths.length > 1 ? <span className="mut"> · {s.paths.length} parts</span> : null}
                    </label>
                  </td>
                  <td className="num">{gb(s.size)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="acts">
            <button type="button" className="btn" disabled={!chosen.length || busy} onClick={() => { sender.reset(); setAsking(true); }}>
              Download {chosen.length ? `${gb(bytes)}` : ''}
            </button>
          </div>
          {busy ? <p className="fnote">A download is running: the next one can start when it is done.</p> : chosen.length ? <p className="fnote">About {duration(bytes)} at 950 kB/s{free !== null ? ` · ${gb(free)} free on the share` : ''}.</p> : null}
        </>
      ) : null}
      {asking && repo ? (
        <Confirm
          title={`Download ${gb(bytes)} from Hugging Face?`}
          lines={[
            `${paths.length} ${paths.length === 1 ? 'file' : 'files'} of ${repo}, to the share. About ${duration(bytes)}.`,
            'The line to the outside carries 1 MB/s in total: nothing else should download until it is done.',
            'A stopped download is resumed by starting it again.',
          ]}
          action="Start the download"
          busy={sender.busy}
          error={sender.error}
          onConfirm={() => void sender.send('/api/admin/llm/download', { repo, paths }).then((done) => done && setAsking(false))}
          onCancel={() => setAsking(false)}
        />
      ) : null}
    </Card>
  );
}

function Files({ s, busy, sending, onDelete, onServe }: { s: LlmView['store']; busy: boolean; sending: boolean; onDelete: (list: LlmView['store']['files']) => void; onServe: (path: string) => void }) {
  const servedSet = new Set(s.files.filter((f) => f.served).map((f) => wholeOf(f.path)));
  const [open, setOpen] = useState(false);
  return (
    <Card id="files" title="Files on the share" help="Every GGUF file in the models folder of the share, as the GPU worker sees it. A file being downloaded grows here. Serve makes a file a model that can be asked. Delete removes a file from the share for good; the parts of a split file go together." meta={[s.free !== null ? `${gb(s.free)} free of ${gb(s.size)}` : null]}>
      {s.error ? <p className="note">{s.error}</p> : null}
      {s.files.length ? (
        <details open={open} onToggle={(e) => setOpen((e.target as HTMLDetailsElement).open)}>
          <summary>
            {s.files.length} files · {gb(s.files.reduce((sum, f) => sum + f.size, 0))}
          </summary>
          {open ? (
            <table className="tbl">
              <thead>
                <tr>
                  <th>File</th>
                  <th className="num">Size</th>
                  <th />
                </tr>
              </thead>
              <tbody>
                {s.files.map((f) => (
                  <tr key={f.path}>
                    <td style={{ overflowWrap: 'anywhere' }}>
                      {f.path} {f.served ? <Chip kind="flat">served as {f.served}</Chip> : null}
                    </td>
                    <td className="num">{gb(f.size)}</td>
                    <td>
                      {!servedSet.has(wholeOf(f.path)) && firstPart(f.path) ? (
                        <button type="button" className="btn" disabled={sending} onClick={() => onServe(f.path)}>
                          Serve
                        </button>
                      ) : null}{' '}
                      <button type="button" className="btn danger" disabled={busy || sending || servedSet.has(wholeOf(f.path))} onClick={() => onDelete(s.files.filter((x) => wholeOf(x.path) === wholeOf(f.path)))}>
                        Delete
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : null}
          {open && busy ? <p className="fnote">A download is running: files can be deleted when it is done or stopped.</p> : null}
        </details>
      ) : null}
    </Card>
  );
}
