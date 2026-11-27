// The running chart of the demo page: tokens per second over one run, on a log scale,
// with a line and a label at every switch and the typical speed written over each stretch.

export interface Run {
  startedAt: number;
  /** When each decode token finished, since the last switch or prefill. */
  stamps: number[];
  /** The rolling rate, sampled ten times a second, and where each switch happened, in seconds since the start. */
  samples: { t: number; rate: number }[];
  marks: { t: number; label: string }[];
  /** What the page showed just before the last switch, for the before and after figures: tokens/sec, and when the weight precision changed, the gauge's GB/s and the MB of weights a token reads. */
  before: { rate: number | null; gauge: number | null; megabytes: number | null } | null;
  /** GPU milliseconds the matmuls took in each profiled decode pass since the last switch. */
  matmulMs: number[];
  coarseTimestamps: boolean;
  decodeTokens: number;
  decodeMs: number;
  generated: number;
  context: number;
  prefill: { rows: number; ms: number } | null;
  /** Decode passes since the last switch, newest last, at most RECENT_PASSES: rows, draft tokens, accepted ones, wall-clock ms. */
  passes: { rows: number; drafted: number; accepted: number; ms: number }[];
  /** Wall-clock ms of recent one-token decode passes since the engine's options last changed: what a token costs without drafting. */
  oneRowMs: number[];
  /** Totals over the passes of this run that ran with speculative decoding on. */
  speculation: { passes: number; tokens: number; drafted: number; accepted: number };
  /** Every token generated so far. */
  ids: number[];
}

export const median = (values: number[]): number | null => {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[sorted.length >> 1];
};

export const formatRate = (rate: number) => (rate >= 100 ? rate.toFixed(0) : rate.toFixed(1));

/** The typical rate since the last switch of a run (or since its start). */
export function sinceLastSwitch(run: Run): number | null {
  const from = run.marks.length ? run.marks[run.marks.length - 1].t : 0;
  return median(run.samples.filter((sample) => sample.t >= from).map((sample) => sample.rate));
}

// The tour's camera enlarges the page up to this much, so the chart is drawn with that many more pixels.
const OVERSAMPLE = 1.6;

export function drawChart(canvas: HTMLCanvasElement, run: Run | null) {
  const style = getComputedStyle(document.documentElement);
  const unit = parseFloat(style.fontSize) / 16;
  const ink = style.getPropertyValue("--ink").trim();
  const quiet = style.getPropertyValue("--ink-3").trim();
  const accent = style.getPropertyValue("--accent").trim();
  const sans = style.getPropertyValue("--sans").trim();
  const scale = (window.devicePixelRatio || 1) * OVERSAMPLE;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (width === 0 || height === 0) return;
  if (canvas.width !== Math.round(width * scale)) canvas.width = Math.round(width * scale);
  if (canvas.height !== Math.round(height * scale)) canvas.height = Math.round(height * scale);
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const plot = { left: 38 * unit, right: width - 10 * unit, top: 30 * unit, bottom: height - 16 * unit };
  const tMax = Math.max(10, run && run.samples.length ? run.samples[run.samples.length - 1].t : 0);
  const x = (t: number) => plot.left + (t / tMax) * (plot.right - plot.left);
  // Log scale from 1 to 2,000 tokens/sec.
  const y = (rate: number) => plot.bottom - (Math.log10(Math.min(2000, Math.max(1, rate))) / Math.log10(2000)) * (plot.bottom - plot.top);
  const small = "500 " + 10 * unit + "px " + sans;
  ctx.font = small;
  ctx.lineWidth = unit;
  for (const decade of [1, 10, 100, 1000]) {
    ctx.globalAlpha = decade === 1 ? 0.3 : 0.12;
    ctx.strokeStyle = ink;
    ctx.beginPath();
    ctx.moveTo(plot.left, y(decade));
    ctx.lineTo(plot.right, y(decade));
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.fillStyle = quiet;
    ctx.textAlign = "right";
    ctx.fillText(decade.toLocaleString("en-US"), plot.left - 6 * unit, y(decade) + 3.5 * unit);
  }
  const step = tMax <= 20 ? 2 : tMax <= 60 ? 10 : tMax <= 180 ? 20 : 60;
  ctx.textAlign = "center";
  for (let t = step; t <= tMax; t += step) ctx.fillText(t + " s", x(t), height - 3 * unit);
  if (!run || run.samples.length === 0) return;

  // Switches: a dashed line each, labelled above the plot on the first of two rows where the label fits.
  ctx.font = "600 " + 10 * unit + "px " + sans;
  ctx.textAlign = "left";
  const rowEnds = [0, 0];
  for (const mark of run.marks) {
    const labelWidth = ctx.measureText(mark.label).width;
    const left = Math.min(x(mark.t) + 4 * unit, width - 2 * unit - labelWidth);
    const row = rowEnds.findIndex((end) => end + 8 * unit <= left);
    if (row !== -1) rowEnds[row] = left + labelWidth;
    ctx.globalAlpha = 0.45;
    ctx.strokeStyle = ink;
    ctx.setLineDash([3 * unit, 3 * unit]);
    ctx.beginPath();
    ctx.moveTo(x(mark.t), plot.top - (row === 0 ? 26 : row === 1 ? 14 : 2) * unit);
    ctx.lineTo(x(mark.t), plot.bottom);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;
    ctx.fillStyle = ink;
    // A switch too close to the ones before it for either row gets its line and no label.
    if (row !== -1) ctx.fillText(mark.label, left, plot.top - (row === 0 ? 18 : 6) * unit);
  }

  // The line, with a faint wash under it.
  ctx.beginPath();
  run.samples.forEach((sample, i) => (i ? ctx.lineTo(x(sample.t), y(sample.rate)) : ctx.moveTo(x(sample.t), y(sample.rate))));
  const last = run.samples[run.samples.length - 1];
  ctx.strokeStyle = accent;
  ctx.lineWidth = 2 * unit;
  ctx.lineJoin = "round";
  ctx.stroke();
  ctx.lineTo(x(last.t), plot.bottom);
  ctx.lineTo(x(run.samples[0].t), plot.bottom);
  ctx.closePath();
  ctx.globalAlpha = 0.08;
  ctx.fillStyle = accent;
  ctx.fill();
  ctx.globalAlpha = 1;
  ctx.beginPath();
  ctx.arc(x(last.t), y(last.rate), 3.5 * unit, 0, 2 * Math.PI);
  ctx.fill();

  // The typical tokens/sec between one switch and the next, written above the line.
  ctx.fillStyle = ink;
  ctx.font = "650 " + 11 * unit + "px " + sans;
  ctx.textAlign = "center";
  const edges = [0, ...run.marks.map((mark) => mark.t), Infinity];
  for (let i = 0; i + 1 < edges.length; i++) {
    const typical = median(run.samples.filter((sample) => sample.t >= edges[i] && sample.t < edges[i + 1]).map((sample) => sample.rate));
    if (typical === null) continue;
    const text = formatRate(typical);
    const from = x(edges[i]);
    const to = x(Math.min(edges[i + 1], last.t));
    if (to - from >= ctx.measureText(text).width + 6 * unit) ctx.fillText(text, (from + to) / 2, y(typical) - 7 * unit);
  }
}
