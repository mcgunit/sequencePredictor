import { useEffect, type ReactNode } from 'react';
import { Link } from 'react-router-dom';
import { DASH, day, fixed, money, plural, share, short, signClass, unsigned, weekday } from '../format';
import { useLoad } from '../hooks/useLoad';
import { useMe } from '../hooks/useMe';
import { getHome, type HomeGame, type HomeSummary, type MarketHeadline } from '../lottery';
import { Card } from '../components/admin/Card';
import { Failed, Loading, PageHead } from '../components/admin/States';
import { gameTitle } from '../components/draws/text';
import { TicketNums, lotteryHref, nextText } from '../components/lottery/bits';
import { Facts, TopFact, backtestTip, backtestWords, heldTip, heldWords } from '../components/lottery/Marks';
import ActivityLine from '../components/ActivityLine';
import RunBanner from '../components/RunBanner';

// / : the three sections (the rule of 1 Oct: Lottery games, Crypto, Stocks), each with its headline and a link,
// and the Council below. One answer (/api/home, about 6 KB): the Lottery's figures are the Lottery page's, the markets'
// are the paper trader's status tiles of /crypto and /shares (api.js traderView through marketView, 22 Dec 2026; the
// day and week plan's record before it, which those pages dropped on 18 Nov), so the pages cannot disagree. Every
// figure says whose it is and since when. While a pipeline job runs, a line says so and the page is read again every
// minute until it ends. The administrator's line (27 Dec 2026) says what runs on every machine, also when nothing does.
export default function HomePage() {
  const load = useLoad(getHome, []);
  const me = useMe();
  const admin = Boolean(me?.user?.admin);

  useEffect(() => {
    document.title = 'Predictor';
  }, []);

  const head = (
    <PageHead
      title="Predictor"
      sub="the same models on lottery draws, crypto and stocks, and how their picks did"
      meta={['Brussels time']}
      aside={
        admin ? (
          <Link className="btn" to="/admin">
            This week ›
          </Link>
        ) : undefined
      }
    />
  );
  if (load.kind !== 'ok') {
    return (
      <>
        {head}
        {admin ? <ActivityLine homeRunning={false} refresh={load.retry} /> : null}
        {load.kind === 'loading' ? <Loading /> : <Failed error={load.error} retry={load.retry} />}
      </>
    );
  }
  const h = load.data;
  return (
    <div className="home">
      {head}
      {admin ? <ActivityLine homeRunning={h.running !== null} refresh={load.retry} /> : <RunBanner running={h.running} refresh={load.retry} />}
      <div className="hgrid">
        <LotterySection games={h.lottery} />
        <MarketSection m={h.crypto} />
        <MarketSection m={h.shares} />
      </div>
      <div className="card hcouncil">
        <div className="card-b">
          <p>
            <b>Council</b>: put one question to several language models at once; a head model weighs their answers. Your sessions are kept for your account.
          </p>
          <Link className="btn" to="/council">
            Ask the council ›
          </Link>
        </div>
      </div>
      <p className="note foot-note">Not advice. The models are not expected to beat the draw or the market; these pages measure whether they do.</p>
    </div>
  );
}

function LotterySection({ games }: { games: HomeGame[] }) {
  return (
    <Card
      title="Lottery"
      className="hsec"
      meta={[plural(games.length, 'game')]}
      help="Per game today's top 5: the tickets of the 5 models with the best record in the History ranking, best first. Each game's page has the models' names and how they did."
      foot={
        <Link className="more" to="/lottery">
          Every game&apos;s top 5 ›
        </Link>
      }
    >
      <div className="hgames">
        {games.map((g) => (
          <GameLine key={g.game} g={g} />
        ))}
      </div>
    </Card>
  );
}

// One game: its name, the next draw and today's five tickets, each with its model's name (2 Nov 2026: the users'
// Home carries little text), and beside them the game's summary
function GameLine({ g }: { g: HomeGame }) {
  const title = gameTitle(g.game);
  return (
    <div className="hgame">
      <div className="hgame-h">
        {g.empty ? <b>{title}</b> : <Link to={lotteryHref(g.game)}>{title}</Link>}
        {g.next ? <small>next draw {nextText(g.next)}</small> : null}
      </div>
      <div className="hgame-b">
        {g.tops.length ? (
          <div className="htops">
            {g.tops.map((r) => (
              <div key={r.name} className="htop">
                <TicketNums shape={g.shape} row={r} numbers />
                <small>
                  {short(r.name)}
                  <TopFact backtest={r.backtest} standing={r.standing} />
                </small>
              </div>
            ))}
          </div>
        ) : (
          <small>{g.empty ?? 'No top 5 today.'}</small>
        )}
        {g.summary ? <GameSummary s={g.summary} /> : null}
      </div>
    </div>
  );
}

// The best row by total profit on its live tickets (by average hits where no row has money) and the best combination
// as the admin's Best combination per game card has it; the details are in the tooltips. The best row is compared
// over each row's newest draws (22 Dec 2026: b.window of them, the ranking's minimum) - the whole-record total, which
// decided until then, mostly said how few draws a row had played; it stays on the line beside the draws played.
function GameSummary({ s }: { s: HomeSummary }) {
  const euro = (v: number) => `${money(v, 0)} EUR`;
  const b = s.best;
  const c = s.combination;
  const figure = (v: number | null) => (v === null ? DASH : <b className={s.unit === 'EUR' ? signClass(v) : ''}>{s.unit === 'EUR' ? euro(v) : `${fixed(v, 2)} hits a draw`}</b>);
  const played = b && b.draws !== null ? `Played ${plural(b.draws, 'draw')}` : 'Played';
  const measure = s.unit === 'EUR' ? 'total profit' : 'average hits per draw';
  return (
    <dl className="hsum">
      <dt>Best model</dt>
      <dd
        title={
          b
            ? b.window !== null
              ? `${measure} over each row's newest ${plural(b.window, 'draw')}, on the tickets saved before each draw's sales close; rows with at least ${s.minDraws} such draws; equal figures: the row ranked higher`
              : `${measure} on the tickets saved before each draw's sales close, rows with at least ${s.minDraws} such draws`
            : undefined
        }
      >
        {b ? (
          <>
            <span className="hname">{short(b.name)}</span>
            <Facts
              lines={[
                ...(b.window !== null ? [[`Newest ${plural(b.window, 'draw')}`, figure(b.value)] as [string, ReactNode]] : []),
                [played, figure(b.window !== null ? b.total : b.value)],
                ['Best model for', heldWords(b.standing), heldTip(b.standing)],
                ['Backtest', backtestWords(b.backtest), backtestTip(b.backtest)],
              ]}
            />
          </>
        ) : (
          DASH
        )}
      </dd>
      <dt>Best combination</dt>
      <dd
        title={
          c
            ? `as on Best combination per game: ${c.unit === 'EUR' ? 'total profit of playing every member' : 'the best line held per draw'} over the draws they share${c.pValue !== null ? `; fair-draw control p ${fixed(c.pValue, 2)}${c.pValue > 0.05 ? `, not distinguishable from a fair draw${c.draws !== null ? ` on ${plural(c.draws, 'draw')}` : ''}` : ''}` : ''}`
            : undefined
        }
      >
        {c ? (
          <>
            <span className="hname">{c.members.map(short).join(' + ')}</span>
            <Facts
              lines={[
                [c.draws !== null ? `Played ${plural(c.draws, 'draw')}` : 'Played', <b className={c.unit === 'EUR' ? signClass(c.value) : ''}>{c.unit === 'EUR' ? euro(c.value) : `${fixed(c.value, 2)} hits a draw`}</b>],
                ['Best combination for', heldWords(c.standing), heldTip(c.standing)],
                ['Backtest', backtestWords(c.backtest), backtestTip(c.backtest)],
              ]}
            />
          </>
        ) : (
          DASH
        )}
      </dd>
    </dl>
  );
}

// The trader's card is for a game day, named by its own date, not "Today": the weekend's runs decide Monday's session,
// and before the morning run the day shown is the one that has just closed
const BRUSSELS_DAY = new Intl.DateTimeFormat('en-CA', { timeZone: 'Europe/Brussels', year: 'numeric', month: '2-digit', day: '2-digit' });
function dayLabel(market: string, date: string | null): string {
  if (!date) return 'Today';
  const today = BRUSSELS_DAY.format(new Date());
  if (date === today) return `Today (${weekday(date)})`;
  if (date > today) return `Next ${market === 'crypto' ? 'day' : 'session'} (${weekday(date)})`;
  return weekday(date);
}

// Crypto and Stocks (22 Dec 2026): the paper trader's record as the market page's tiles have it - its total, against
// holding, against chance, and what it holds, buys and sells on its card's day. The trader's figures, never a
// reader's: the instructions are on the market page.
function MarketSection({ m }: { m: MarketHeadline }) {
  const link = (
    <Link className="more" to={`/${m.market}`}>
      Open {m.title} ›
    </Link>
  );
  if (m.empty || !m.trader) {
    return (
      <Card title={m.title} className="hsec" foot={link}>
        <p className="note">{m.empty ? `${m.empty[0].toUpperCase()}${m.empty.slice(1)}.` : 'No trader record yet: it comes with the next run.'}</p>
      </Card>
    );
  }
  const t = m.trader;
  const none = t.positions === 0;
  const since = t.since ? `since ${day(t.since)}` : '';
  return (
    <Card
      title={m.title}
      className="hsec"
      meta={['paper money']}
      help="The paper trader's long positions: the sold ones, and the open ones as if sold at the last close, costs included. It is the rules' record, not what a reader made. Against holding: the same stake in everything from the trader's first day. Against chance: the trader's own predictions moved to other days and traded by the same rules."
      foot={link}
    >
      <div className="hfig">
        <span className="k">The trader&apos;s record</span>
        <span className={`v ${none ? 'mut' : signClass(t.total)}`}>
          {none ? DASH : money(t.total)}
          {none ? null : <small>{m.unit}</small>}
        </span>
        <small>{none ? ['no position yet', since].filter(Boolean).join(' · ') : [since, plural(t.days, 'day'), plural(t.positions, 'position')].filter(Boolean).join(' · ')}</small>
      </div>
      {t.ahead !== null ? (
        <p className="line" title={`trader ${money(t.total)} · holding ${money(t.hold)} ${m.unit}`}>
          Against holding: <b className={signClass(t.ahead)}>{unsigned(t.ahead)}</b> {m.unit} {t.ahead >= 0 ? 'better' : 'worse'}
        </p>
      ) : null}
      {t.randomBeaten !== null ? (
        <p className="line">
          Against chance: better than <b>{share(t.randomBeaten)}</b> of {plural(t.randomRuns, 'shift')}
        </p>
      ) : t.randomNote ? (
        <p className="line">Against chance: {t.randomNote.replace(/ against chance$/, '')}</p>
      ) : null}
      <p className="line">
        {t.past ? `Last card (${weekday(t.day)})` : dayLabel(m.market, t.day)}: the trader holds <b>{t.open}</b> · <b>{t.toBuy}</b> to buy · <b>{t.toSell}</b> to sell
      </p>
    </Card>
  );
}
