import { describeAdapter, REPORTED_LIMITS, type GpuReport } from "../gpu/device.ts";

const escapeHtml = (s: string) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);

export function gpuPanel(report: GpuReport): string {
  const yesNo = (v: boolean) => (v ? '<span class="ok">available</span>' : '<span class="bad">not available</span>');
  const rows = REPORTED_LIMITS.map(
    (name) => `<tr><td>${name}</td><td>${report.adapterLimits[name].toLocaleString("en-US")}</td><td>${report.deviceLimits[name].toLocaleString("en-US")}</td></tr>`,
  ).join("");
  return `
    <p><strong>Adapter:</strong> <span class="mono">${escapeHtml(describeAdapter(report))}</span><br />
    <strong>shader-f16:</strong> ${yesNo(report.shaderF16)} &nbsp; <strong>timestamp-query:</strong> ${yesNo(report.timestampQuery)}<br />
    <span class="muted mono">${escapeHtml(report.userAgent)}</span></p>
    <details><summary>Limits and features</summary>
      <table><tr><th>limit</th><th>adapter supports</th><th>device created with</th></tr>${rows}</table>
      <p class="mono muted">${escapeHtml(report.features.join(", "))}</p>
    </details>`;
}

export { escapeHtml };
