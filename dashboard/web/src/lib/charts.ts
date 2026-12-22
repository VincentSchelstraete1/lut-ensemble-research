/** Builders that turn data into chart options. They hold every visual rule, so pages only pass data. */
import type { EChartsCoreOption } from 'echarts/core'
import type { Num } from './types'

export const INK = '#26223A', MUTED = '#635E78', GRID = '#ECE9F3', AXIS = '#C9C4D8', SURFACE = '#FFFFFF', TRAIN = '#8B859C'
export const FONT = "'Instrument Sans Variable', system-ui, sans-serif"

const escape = (s: string) => s.replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`)

/** Tooltip body. Values lead, names follow. All text is escaped because names come from files. */
export function tip(title: string, rows: { color?: string; value: string; label: string }[]) {
  return `<div class="tip"><div class="tip-title">${escape(title)}</div>${rows.map(r =>
    `<div class="tip-row"><i style="background:${escape(r.color ?? 'transparent')}"></i><b>${escape(r.value)}</b><span>${escape(r.label)}</span></div>`).join('')}</div>`
}

const text = { color: MUTED, fontFamily: FONT, fontSize: 12 }
interface Entry { name: string; icon?: string; itemStyle?: object }
const base = (legend: Entry[] | null): EChartsCoreOption => ({
  animation: false, backgroundColor: 'transparent', textStyle: text,
  // The plot shrinks until its labels and axis titles fit, so long numbers are never cut.
  grid: { left: 4, right: 20, top: legend ? 44 : 20, bottom: 4, outerBoundsMode: 'same', outerBoundsContain: 'all', outerBounds: { left: 4, right: 4, top: 0, bottom: 4 } },
  legend: legend ? { data: legend, top: 0, left: 0, itemWidth: 16, itemHeight: 9, itemGap: 18, textStyle: { ...text, color: INK }, type: 'scroll' } : undefined,
  tooltip: {
    backgroundColor: SURFACE, borderColor: '#E3DFEE', borderWidth: 1, padding: 0, confine: true,
    textStyle: { ...text, color: INK }, extraCssText: 'border-radius:12px;box-shadow:0 8px 24px rgba(38,34,58,.10)',
  },
})
const axis = (name: string, extra: object = {}) => ({
  name, nameLocation: 'middle', nameGap: 30, nameTextStyle: text, axisLabel: text, axisTick: { show: false },
  axisLine: { lineStyle: { color: AXIS } }, splitLine: { show: false }, ...extra,
})
const yAxis = (name: string, format: (v: number) => string, extra: object = {}) => ({
  ...axis(name, { nameGap: 14, nameMoveOverlap: true }),
  type: 'value', scale: true, axisLine: { show: false }, splitLine: { lineStyle: { color: GRID } },
  axisLabel: { ...text, formatter: format }, ...extra,
})

/** Around a single value the library would draw a huge range, so it gets a small one. */
const around = (ys: number[], format: (v: number) => string) => {
  const low = Math.min(...ys), high = Math.max(...ys), room = Math.max(Math.abs(high) * 0.02, 1e-6)
  return ys.length && low === high ? { min: low - room, max: high + room, axisLabel: { ...text, showMinLabel: false, showMaxLabel: false, formatter: format } } : {}
}

export interface Line {
  /** Shown in the legend. `detail` replaces it in the tooltip. */
  name: string; detail?: string; color: string; points: [number, Num][]; mark?: { x: number; y: number; label: string }; wash?: boolean
}

/** Values over epochs, with one readout for all lines. */
export function lineChart(o: {
  lines: Line[]; x: string; y: string; format: (v: number) => string; legend?: boolean; reference?: { x: number; label: string }[]
}): EChartsCoreOption {
  const named = o.legend ?? new Set(o.lines.map(l => l.name)).size > 1
  const b = base(named ? [...new Map(o.lines.map(l => [l.name, { name: l.name, itemStyle: { color: l.color } }])).values()] : null)
  return {
    ...b,
    xAxis: axis(o.x, { type: 'value', min: 'dataMin', max: 'dataMax', minInterval: 1 }),
    legend: named ? { ...(b.legend as object), icon: 'roundRect', itemHeight: 4 } : undefined,
    grid: { ...(b.grid as object), top: named ? 44 : o.reference?.length || o.lines.some(l => l.mark) ? 30 : 16 },
    yAxis: yAxis(o.y, o.format),
    tooltip: {
      ...(b.tooltip as object), trigger: 'axis', axisPointer: { type: 'line', lineStyle: { color: AXIS } },
      formatter: (ps: { seriesIndex: number; value: [number, Num] }[]) => tip(`${o.x} ${ps[0]?.value[0]}`, ps
        .filter(p => p.value[1] !== null && o.lines[p.seriesIndex])
        .map(p => ({ color: o.lines[p.seriesIndex].color, value: o.format(p.value[1]!), label: o.lines[p.seriesIndex].detail ?? o.lines[p.seriesIndex].name }))),
    },
    series: o.lines.map((l, i) => ({
      type: 'line', name: l.name, data: l.points, showSymbol: l.points.length === 1, symbolSize: 8, connectNulls: false,
      lineStyle: { width: 2, color: l.color, join: 'round', cap: 'round' }, itemStyle: { color: l.color },
      areaStyle: l.wash ? { color: l.color, opacity: 0.1 } : undefined, emphasis: { disabled: true },
      markPoint: l.mark ? {
        symbol: 'circle', symbolSize: 10, silent: true, itemStyle: { color: l.color, borderColor: SURFACE, borderWidth: 2 },
        label: { show: true, position: 'top', distance: 7, formatter: l.mark.label, color: INK, fontWeight: 600, fontFamily: FONT, fontSize: 12 },
        data: [{ coord: [l.mark.x, l.mark.y] }],
      } : undefined,
      markLine: i === 0 && o.reference?.length ? {
        symbol: 'none', silent: true, lineStyle: { color: MUTED, width: 1.5, type: [6, 4] },
        label: { formatter: (p: { name: string }) => p.name, color: MUTED, fontFamily: FONT, position: 'end', distance: 6 },
        data: o.reference.map(r => ({ xAxis: r.x, name: r.label })),
      } : undefined,
    })),
  }
}

export interface Dot { x: number; y: number; label: string; detail?: string }
export interface DotSeries {
  name: string; color: string; symbol: string; dots: Dot[]
  /** Joined mean with an optional range, drawn behind the dots. */
  trend?: { x: number; y: number; low: Num; high: Num }[]
  /** Hollow marks carry a second meaning, such as "estimated". */
  fill?: 'solid' | 'half' | 'hollow'
  hideDots?: boolean
  dashed?: boolean
}

/** The legend repeats the mark itself: its colour, shape and filling. */
const entry = (s: DotSeries): Entry => ({ name: s.name, icon: s.symbol, itemStyle: { ...marker(s.color, s.fill), borderWidth: s.fill && s.fill !== 'solid' ? 1.5 : 0 } })

/** Individual results over an ordered set of sizes, with means and ranges. */
export function sizeChart(o: {
  series: DotSeries[]; sizes: number[]; x: string; y: string; format: (v: number) => string; range: string; zero?: boolean
}): EChartsCoreOption {
  const at = new Map(o.sizes.map((s, i) => [s, i]))
  // Series are set side by side, so equal sizes do not hide each other.
  const shift = (i: number) => (o.series.length < 2 ? 0 : (i / (o.series.length - 1) - 0.5) * Math.min(0.36, 0.12 * o.series.length))
  const b = base(o.series.length > 1 ? o.series.map(entry) : null)
  return {
    ...b,
    xAxis: axis(o.x, {
      type: 'value', min: -0.5, max: o.sizes.length - 0.5, interval: 0.5,
      axisLabel: { ...text, formatter: (v: number) => (Number.isInteger(v) && v >= 0 ? String(o.sizes[v] ?? '') : '') },
    }),
    yAxis: yAxis(o.y, o.format, o.zero ? { scale: false } : around(o.series.flatMap(s => [...s.dots.map(d => d.y), ...(s.trend ?? []).map(t => t.y)]), o.format)),
    tooltip: { ...(b.tooltip as object), trigger: 'item', formatter: (p: { data: { html?: string } }) => p.data.html ?? '' },
    series: o.series.flatMap((s, i) => {
      const x = (size: number) => at.get(size)! + shift(i)
      const trend = (s.trend ?? []).filter(t => at.has(t.x))
      const html = (t: { x: number; y: number; low: Num; high: Num }) => tip(`${s.name}, ${o.x.toLowerCase()} ${t.x}`, [
        { color: s.color, value: o.format(t.y), label: 'mean' },
        ...(t.low !== null && t.high !== null ? [{ value: `${o.format(t.low)} to ${o.format(t.high)}`, label: o.range }] : [])])
      return [
        {
          type: 'custom', name: s.name, itemStyle: { color: s.color }, silent: true, z: 1, clip: true, encode: { x: 0, y: [1, 2] },
          data: trend.filter(t => t.low !== null && t.high !== null && t.low !== t.high).map(t => [x(t.x), t.low, t.high]),
          renderItem: (_: unknown, api: { value: (i: number) => number; coord: (v: number[]) => number[] }) => {
            const a = api.coord([api.value(0), api.value(1)]), c = api.coord([api.value(0), api.value(2)])
            const style = { stroke: s.color, lineWidth: 1.5, opacity: 0.55 }
            const cap = (p: number[]) => ({ type: 'line', shape: { x1: p[0] - 5, y1: p[1], x2: p[0] + 5, y2: p[1] }, style })
            return { type: 'group', children: [{ type: 'line', shape: { x1: a[0], y1: a[1], x2: c[0], y2: c[1] }, style }, cap(a), cap(c)] }
          },
        },
        {
          type: 'line', name: s.name, z: 2, symbol: s.hideDots ? s.symbol : 'none', symbolSize: 9, showSymbol: true,
          data: trend.map(t => ({ value: [x(t.x), t.y], html: html(t) })), lineStyle: { width: 2, color: s.color, type: s.dashed ? [5, 5] : 'solid' },
          itemStyle: { color: s.color, borderColor: SURFACE, borderWidth: s.hideDots ? 2 : 0 },
        },
        {
          type: 'scatter', name: s.name, z: 3, symbol: s.symbol, symbolSize: 11,
          itemStyle: marker(s.color, s.fill),
          data: s.hideDots ? [] : s.dots.filter(d => at.has(d.x)).map(d => ({
            value: [x(d.x), d.y], html: tip(d.label, [{ color: s.color, value: o.format(d.y), label: d.detail ?? o.y }]),
          })),
        },
      ]
    }),
  }
}

export const marker = (color: string, fill: DotSeries['fill'] = 'solid') =>
  fill === 'solid' ? { color, borderColor: SURFACE, borderWidth: 2, opacity: 1 }
    : { color: fill === 'half' ? `${color}66` : SURFACE, borderColor: color, borderWidth: 2, opacity: 1 }

/** Accuracy against a resource, with one frontier per group. */
export function tradeoffChart(o: {
  series: DotSeries[]; frontier: { name: string; points: [number, number][] }[]; x: string; y: string; log: boolean; limit: Num
  formatX: (v: number) => string; formatY: (v: number) => string
}): EChartsCoreOption {
  const b = base([...o.series.map(entry), ...o.frontier.map(f => ({ name: f.name, icon: 'path://M0 4h16v2H0z' }))])
  return {
    ...b,
    xAxis: axis(o.x, {
      type: o.log ? 'log' : 'value', scale: true, splitLine: { show: true, lineStyle: { color: GRID } },
      axisLabel: { ...text, formatter: (v: number) => o.formatX(v), hideOverlap: true },
    }),
    yAxis: yAxis(o.y, o.formatY, around(o.series.flatMap(s => s.dots.map(d => d.y)), o.formatY)),
    tooltip: { ...(b.tooltip as object), trigger: 'item', formatter: (p: { data: { html?: string } }) => p.data.html ?? '' },
    series: [
      ...o.frontier.map(f => ({
        type: 'line', name: f.name, step: 'end', data: f.points, symbol: 'none', silent: true, z: 1,
        lineStyle: { color: INK, width: 1.5, opacity: 0.55 }, itemStyle: { color: INK },
      })),
      ...o.series.map((s, i) => ({
        type: 'scatter', name: s.name, symbol: s.symbol, symbolSize: 13, itemStyle: marker(s.color, s.fill), z: 3,
        data: s.dots.map(d => ({ value: [d.x, d.y], html: tip(d.label, [
          { color: s.color, value: o.formatY(d.y), label: d.detail ?? o.y }, { value: o.formatX(d.x), label: o.x }]) })),
        markLine: i === 0 && o.limit !== null ? {
          symbol: 'none', silent: true, lineStyle: { color: MUTED, width: 1.5, type: [6, 4] },
          label: { formatter: `Budget ${o.formatX(o.limit)}`, color: MUTED, fontFamily: FONT }, data: [{ xAxis: o.limit }],
        } : undefined,
      })),
    ],
  }
}
