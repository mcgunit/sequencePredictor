import type { ReactNode } from 'react';
import { Card, Scroll } from '../../../components/admin/Card';
import { DASH, day, money, share, short } from '../../../format';
import type { BookFigures, Workbench } from '../../../workbench';

// Models over the scored days (C12): each row's accuracy against its own line and its paper books under every rule. The
// old table's hover-only figures (trades, win rate, money per position) are on the lines under each total.
// A rate is bold (22 Dec 2026) only beyond a one-sided binomial margin over the row's own line - the hit rate, on the
// row's scored days, of always naming each instrument's most frequent bin so far - and with the minimum days. Until
// then a rate above 10% / 28% / 50% was bold: the stored bins are not equally full, so nearly every row was.

function Rate({ v, above, line }: { v: number | null; above: boolean; line: number | null }) {
  return (
    <>
      {above ? <b>{share(v)}</b> : <span>{share(v)}</span>}
      {line !== null ? <span className="sub">line {share(line)}</span> : null}
    </>
  );
}

function Book({ b, cur, sub }: { b: BookFigures | null; cur: string; sub?: ReactNode }) {
  if (!b) return <span className="mut">{DASH}</span>;
  return (
    <>
      <span className={b.total !== null && b.total > 0 ? 'strong' : undefined}>{money(b.total)}</span>
      <span className="sub">{b.trades ? `${b.trades} trades · ${share(b.winRate)} won · ${money(b.perTrade)} ${cur} a trade` : 'no trade'}</span>
      {sub}
    </>
  );
}

export default function ModelsCard({ w }: { w: Workbench }) {
  const cur = w.currency;
  const open = w.models.some((m) => m.open);
  const cl = w.chanceLine;
  return (
    <Card
      id="models"
      title="Models"
      help={`Exact: the right bin; within one bin: the bin or a neighbour; direction: the predicted bin's middle on the right side of zero. Each row over its own scored days. ${cl ? `The line under a rate is what always naming each ${w.noun}'s most frequent bin so far scored on the same days: the bins are not equally full over a stretch of days, so 1 in ${w.k} is not the level to beat. A rate is bold only when it is above its line by a one-sided margin (${cl.z.toFixed(2)} standard errors) over at least ${cl.minDays} days; the calls of one day move together, so bold is the least a row has to clear, not proof.` : 'This record has no line per row yet, so no rate is bold.'} Edge: the row's money a position minus the market's on the same ${w.noun}s and days, with its standard error - the figure the plan picks on. The books trade ${w.costsText && w.feePerLeg === null ? w.costsText : `${w.stake ?? 100} ${cur} a position with a fee on each leg`}; a book's total is in ${cur}. The RL Position Model sizes its positions (0 to 2 times the stake) and is long only, so its long-and-short figures are its long-only ones.`}
      meta={[`${w.models.length} rows`, `${w.scoredDays ?? DASH} scored days`, cl ? 'bold: above the row’s own line by a margin' : 'no line yet: nothing bold']}
      flush
    >
      <Scroll>
        <table className="tbl">
          <thead>
            <tr>
              <th>Model</th>
              <th className="num">Exact</th>
              <th className="num hide-sm">Within one</th>
              <th className="num hide-sm">Direction</th>
              <th className="num">Daily {cur}</th>
              <th className="num hide-sm">Hold while up</th>
              {open ? <th className="num hide-sm">Open to close</th> : null}
              <th className="num hide-sm">Long &amp; short</th>
            </tr>
          </thead>
          <tbody>
            {w.models.map((m) => (
              <tr key={m.name}>
                <td>
                  {short(m.name)}
                  {m.name === w.best ? <span className="tag">best exact</span> : null}
                  <span className="sub">
                    {m.days ?? DASH} days, {day(m.firstDay)} – {day(m.lastDay)}
                    {m.sized ? ' · sized, long only' : ''}
                  </span>
                  {m.edge && m.edge.mean !== null ? (
                    <span className="sub">
                      edge {money(m.edge.mean)} ± {m.edge.se !== null ? Math.abs(m.edge.se).toFixed(2) : DASH} {cur} a position ({m.edge.positions ?? DASH})
                    </span>
                  ) : null}
                  <span className="sub show-sm">
                    within one {share(m.adjacent)} · direction {share(m.direction)} · hold {money(m.hold?.total)}
                    {m.open ? ` · open ${money(m.open.total)}` : ''} · long &amp; short {money(m.longShort?.total)}
                  </span>
                </td>
                <td className="num">
                  <Rate v={m.exact} above={m.aboveExact} line={m.line.exact} />
                </td>
                <td className="num hide-sm">
                  <Rate v={m.adjacent} above={m.aboveAdjacent} line={m.line.adjacent} />
                </td>
                <td className="num hide-sm">
                  <Rate v={m.direction} above={m.aboveDirection} line={m.line.direction} />
                </td>
                <td className="num">
                  <Book b={m.daily} cur={cur} />
                </td>
                <td className="num hide-sm">
                  <Book b={m.hold} cur={cur} />
                </td>
                {open ? (
                  <td className="num hide-sm">
                    <Book b={m.open} cur={cur} />
                  </td>
                ) : null}
                <td className="num hide-sm">
                  <Book
                    b={m.longShort}
                    cur={cur}
                    sub={m.longShort ? <span className="sub">hold {money(m.longShort.hold)}{m.longShort.open !== null ? ` · open ${money(m.longShort.open)}` : ''}{m.sized ? ' · long only' : ''}</span> : null}
                  />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </Scroll>
    </Card>
  );
}
