import { BarChart, CustomChart, LineChart, ScatterChart } from 'echarts/charts'
import { GridComponent, LegendComponent, LegendScrollComponent, MarkLineComponent, MarkPointComponent, TooltipComponent } from 'echarts/components'
import { init, use, type EChartsCoreOption } from 'echarts/core'
import { SVGRenderer } from 'echarts/renderers'

use([BarChart, CustomChart, LineChart, ScatterChart, GridComponent, LegendComponent, LegendScrollComponent, MarkLineComponent,
  MarkPointComponent, TooltipComponent, SVGRenderer])

export const createChart = (el: HTMLElement) => init(el, null, { renderer: 'svg' })

/** On paper nobody can page through a legend, so it wraps, and the plot moves down to make room. */
function printed(option: EChartsCoreOption, width: number, warning?: string): EChartsCoreOption {
  const legend = option.legend as { data?: { name: string }[] } | undefined
  const axis = option.xAxis as { name: string }
  const out: EChartsCoreOption = { ...option, backgroundColor: '#FFFFFF', xAxis: warning ? { ...axis, name: `${axis.name} (${warning})` } : axis }
  if (!legend?.data) return out
  let rows = 1, used = 0
  for (const { name } of legend.data) {
    const need = 16 + 5 + name.length * 7 + 18   // mark, gap, text at 12 px, space between entries
    if (used && used + need > width) { rows += 1; used = 0 }
    used += need
  }
  return { ...out, legend: { ...legend, type: 'plain', width: width - 8 }, grid: { ...(option.grid as object), top: 22 + rows * 22 } }
}

/** Draw the same chart off screen at a chosen size, on white, with a font that every program has. */
export function chartSvg(option: EChartsCoreOption, width: number, height: number, warning?: string): string {
  const chart = init(null, null, { renderer: 'svg', ssr: true, width, height })
  chart.setOption(printed(option, width, warning))
  const svg = chart.renderToSVGString().replaceAll(/font-family:[^;"]+/g, 'font-family:Helvetica, Arial, sans-serif')
    .replaceAll(/font-family="[^"]*"/g, 'font-family="Helvetica, Arial, sans-serif"')
  chart.dispose()
  return svg
}
