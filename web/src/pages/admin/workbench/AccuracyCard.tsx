import { useCallback } from 'react';
import { Card, Legend } from '../../../components/admin/Card';
import { day, isNum, pct, share, short } from '../../../format';
import { useEChart, type ChartOption, type Tokens } from '../../../hooks/useEChart';
import type { Workbench } from '../../../workbench';
import { frame, lineSeries, tooltip } from './chart';

// Accuracy per day (C13): the mean exact rate over every row each scored day, the best row's that day as a bar, and
// the level to beat as a dashed line, on one 0-100% scale. The level (22 Dec 2026) is the frequency baseline's exact
// rate over the same days - always naming each instrument's most frequent bin so far - not 1 in K: the stored bins are
// not equally full, and the card used to count nearly every day as "above chance". The reading is the mean difference
// per day with its standard error, said to be above only beyond the margin. A record without the line shows the
// design's 1 in K as what it is and reads nothing from it.
export default function AccuracyCard({ w }: { w: Workbench }) {
  const a = w.accuracy;
  const dates = a.days.map((d) => d.date);
  const g = a.against;
  const design = a.chance ?? w.chance.exact ?? 0.1;
  const chance = g && isNum(g.baseline) ? g.baseline : design;
  const levelName = g ? 'Frequency baseline' : `By design (1 in ${w.k})`;
  const build = useCallback(
    (t: Tokens): ChartOption => ({
      ...frame(t, dates, { left: 40, right: 16, percent: true, min: 0, max: 1 }),
      tooltip: tooltip(t, dates, (i) => {
        const d = a.days[i];
        return `Mean over every row: ${share(d.mean)}<br/>Best row: ${share(d.best)}${d.bestModel ? ` (${short(d.bestModel)})` : ''}<br/>${g ? `Frequency baseline that day: ${share(d.line)}` : `${levelName}: ${share(chance)}`}`;
      }),
      series: [
        { name: 'Best row', type: 'bar', barMaxWidth: 10, data: a.days.map((d) => d.best), itemStyle: { color: t.barB, borderRadius: [2, 2, 0, 0] } },
        lineSeries(levelName, dates.map(() => chance), t.muted, 'dashed'),
        { ...lineSeries('Mean', a.days.map((d) => d.mean), t.accent, 'main'), symbol: 'circle', symbolSize: 4, showSymbol: dates.length <= 60 },
      ],
    }),
    [a, chance, levelName],
  );
  const ref = useEChart(dates.length ? build : null);
  const means = a.days.map((d) => d.mean).filter(isNum);
  const avg = means.length ? means.reduce((s, x) => s + x, 0) / means.length : null;
  const reading = !g || !isNum(g.diff)
    ? ''
    : !isNum(g.se)
      ? 'one day, too few to read'
      : g.above
        ? 'above the baseline'
        : g.days < g.minDays
          ? `under ${g.minDays} days, too few to read`
          : 'not above the baseline';
  return (
    <Card id="accuracy" title="Accuracy per day" meta={[`${a.days.length} scored days`, a.days.length ? `${day(dates[0])} – ${day(dates[dates.length - 1])}` : '']}>
      {a.days.length ? (
        <>
          <p className="line">
            Mean exact rate over every row: <b>{share(avg)}</b> on average over the {a.days.length} days.{' '}
            {g ? (
              <>
                Always naming each {w.noun}&apos;s most frequent bin so far: {share(g.baseline)} on the same {g.days} days. Difference {pct(isNum(g.diff) ? g.diff * 100 : null)}
                {isNum(g.se) ? ` ± ${(g.se * 100).toFixed(1)}` : ''} points: {reading}.
              </>
            ) : (
              <>This record has no baseline line yet; by design a blind pick is right 1 time in {w.k}, which the stored days do not hold to.</>
            )}{' '}
            A day is {w.instruments.filter((i) => i.active).length} calls per row: the best row of a day is luck as often as not.
          </p>
          <div ref={ref} className="chart" role="img" aria-label={`Mean exact rate per day over ${a.days.length} days, average ${share(avg)}, ${levelName.toLowerCase()} ${share(chance)}`} />
          <Legend
            items={[
              { mark: '', label: 'mean exact rate, every row' },
              { mark: 'ci', label: "the day's best row" },
              { mark: 'dash', label: g ? 'the frequency baseline, average over these days' : `by design, 1 in ${w.k}` },
            ]}
          />
        </>
      ) : (
        <div className="empty">No scored day yet.</div>
      )}
    </Card>
  );
}
