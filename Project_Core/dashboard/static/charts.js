/* Hand-built SVG charts. No chart library: the demo has to run offline. */
(function () {
"use strict";

const NS = "http://www.w3.org/2000/svg";
const ARM = {
  Original:    { label: "Original",    color: "#AFA07F", shape: "circle" },
  no_repair:   { label: "No repair",   color: "#282E2E", shape: "circle" },
  proxy_P25:   { label: "Proxy P25",   color: "#A60000", shape: "triangle" },
  real_B25:    { label: "Real B25",    color: "#E56800", shape: "square" },
  uniform_B3R: { label: "Uniform B3R", color: "#574034", shape: "diamond" },
};
const STRATUM = {
  high:   { label: "High (16 images)",  color: "#E56800", shape: "square" },
  medium: { label: "Medium (8 images)", color: "#574034", shape: "diamond" },
  low:    { label: "Low (4 images)",    color: "#A60000", shape: "triangle" },
  pooled: { label: "Pooled",            color: "#282E2E", shape: "circle" },
};
const INK = "#090D10", INK2 = "#4B3623", MUTED = "#7A5E43", GRID = "#EFEAE3", LINE = "#D6CCBF", ACCENT = "#551317";

function el(tag, attrs = {}, parent = null, text = null) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== null && v !== undefined) node.setAttribute(k, v);
  if (text !== null) node.textContent = text;
  if (parent) parent.appendChild(node);
  return node;
}

function scale(d0, d1, r0, r1) {
  const f = (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);
  f.domain = [d0, d1];
  return f;
}

function niceTicks(min, max, count = 5) {
  const span = max - min || 1;
  const raw = span / count;
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= count) || 10 * mag;
  const ticks = [];
  for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-9; v += step) ticks.push(+v.toFixed(10));
  return { ticks, step };
}

function niceDomain(values, pad = 0.08, include = []) {
  const all = values.concat(include).filter((v) => v !== null && Number.isFinite(v));
  let lo = Math.min(...all), hi = Math.max(...all);
  const span = hi - lo || Math.abs(hi) || 1;
  lo -= span * pad; hi += span * pad;
  const { step } = niceTicks(lo, hi, 5);
  return [Math.floor(lo / step) * step, Math.ceil(hi / step) * step];
}

function fmt(v, d = 3, sign = false) {
  if (v === null || v === undefined || !Number.isFinite(v)) return "–";
  const s = v.toFixed(d);
  return sign && v > 0 ? "+" + s : s.replace("-", "−");
}

function mark(parent, shape, x, y, size, color, hollow = false) {
  const fill = hollow ? "#FFFFFF" : color, stroke = color, sw = hollow ? 1.5 : 1;
  const s = size;
  let node;
  if (shape === "circle") node = el("circle", { cx: x, cy: y, r: s * 0.55 }, parent);
  else if (shape === "square") node = el("rect", { x: x - s * 0.48, y: y - s * 0.48, width: s * 0.96, height: s * 0.96 }, parent);
  else if (shape === "diamond") node = el("path", { d: `M${x},${y - s * 0.68}L${x + s * 0.62},${y}L${x},${y + s * 0.68}L${x - s * 0.62},${y}Z` }, parent);
  else if (shape === "triangle") node = el("path", { d: `M${x},${y - s * 0.62}L${x + s * 0.62},${y + s * 0.5}L${x - s * 0.62},${y + s * 0.5}Z` }, parent);
  else if (shape === "cross") {
    node = el("path", { d: `M${x - s * .45},${y - s * .45}L${x + s * .45},${y + s * .45}M${x + s * .45},${y - s * .45}L${x - s * .45},${y + s * .45}` }, parent);
    node.setAttribute("stroke", color); node.setAttribute("stroke-width", 1.8); node.setAttribute("fill", "none");
    return node;
  } else node = el("circle", { cx: x, cy: y, r: s * 0.55 }, parent);
  node.setAttribute("fill", fill); node.setAttribute("stroke", stroke); node.setAttribute("stroke-width", sw);
  return node;
}

/* ---------------------------------------------------------------- tooltip */
const tip = document.getElementById("tooltip");
function showTip(evt, html) {
  tip.innerHTML = html;
  tip.style.opacity = 1;
  const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
  let x = evt.clientX + pad, y = evt.clientY + pad;
  if (x + w > window.innerWidth - 8) x = evt.clientX - w - pad;
  if (y + h > window.innerHeight - 8) y = evt.clientY - h - pad;
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
function hideTip() { tip.style.opacity = 0; }
function hover(node, html) {
  node.style.cursor = "default";
  node.addEventListener("mousemove", (e) => showTip(e, typeof html === "function" ? html() : html));
  node.addEventListener("mouseleave", hideTip);
}
/* a transparent, larger hit target than the mark itself */
function hit(parent, x, y, r, html) {
  const c = el("circle", { cx: x, cy: y, r, fill: "transparent" }, parent);
  hover(c, html);
  return c;
}

function legend(container, items) {
  container.innerHTML = "";
  for (const it of items) {
    const span = document.createElement("span");
    const svg = el("svg", { width: it.line ? 22 : 12, height: 12, viewBox: it.line ? "0 0 22 12" : "0 0 12 12" });
    if (it.line) el("line", { x1: 1, x2: 21, y1: 6, y2: 6, stroke: it.color, "stroke-width": 1.5, "stroke-dasharray": it.dash || null }, svg);
    else mark(svg, it.shape, 6, 6, 9, it.color, it.hollow);
    span.appendChild(svg);
    span.appendChild(document.createTextNode(it.label));
    container.appendChild(span);
  }
}

function axisY(g, y, x0, x1, ticks, format) {
  const grid = el("g", { class: "grid" }, g), ax = el("g", { class: "axis" }, g);
  for (const t of ticks) {
    el("line", { x1: x0, x2: x1, y1: y(t), y2: y(t) }, grid);
    el("text", { x: x0 - 8, y: y(t) + 4, "text-anchor": "end" }, ax, format(t));
  }
}
function axisX(g, x, y0, y1, ticks, format) {
  const grid = el("g", { class: "grid" }, g), ax = el("g", { class: "axis" }, g);
  for (const t of ticks) {
    el("line", { x1: x(t), x2: x(t), y1: y0, y2: y1 }, grid);
    el("text", { x: x(t), y: y1 + 16, "text-anchor": "middle" }, ax, format(t));
  }
}

function frame(container, height) {
  container.innerHTML = "";
  const width = Math.max(container.clientWidth, 640);
  const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, width, height, role: "img" }, container);
  return { svg, width, height };
}

/* ---------------------------------------------------------------- 1. saturation */
function chartSaturation(container, panels, arms, ariaLabel) {
  const strata = ["high", "medium", "low"];
  const H = 300, top = 30, bottom = 46, left = 56, gap = 36;
  const { svg, width } = frame(container, H);
  svg.setAttribute("aria-label", ariaLabel);
  const values = [];
  for (const s of strata) {
    const p = panels[s];
    values.push(p.original);
    for (const a of arms) if (p.arms[a]) values.push(p.arms[a].low, p.arms[a].high);
  }
  const [d0, d1] = niceDomain(values, 0.06);
  const pw = (width - left - gap * 2 - 8) / 3;
  const y = scale(d0, d1, H - bottom, top);
  const { ticks } = niceTicks(d0, d1, 5);
  strata.forEach((s, i) => {
    const x0 = left + i * (pw + gap), g = el("g", {}, svg), p = panels[s];
    axisY(g, y, x0, x0 + pw, ticks, (t) => (i === 0 ? t.toFixed(2) : ""));
    el("text", { x: x0, y: 14, class: "panel-title" }, g, STRATUM[s].label + " targets");
    // Original reference line
    el("line", { x1: x0, x2: x0 + pw, y1: y(p.original), y2: y(p.original), stroke: INK, "stroke-dasharray": "2 3", "stroke-width": 1.2 }, g);
    el("text", { x: x0 + pw, y: y(p.original) - 6, "text-anchor": "end", class: "data-label" }, g, "Original " + fmt(p.original));
    const step = pw / arms.length;
    arms.forEach((a, j) => {
      const cx = x0 + step * (j + 0.5), r = p.arms[a];
      el("text", { x: cx, y: H - bottom + 18, "text-anchor": "middle", class: "axis" }, g, ARM[a].label).setAttribute("style", "font-size:11px;fill:" + MUTED);
      if (!r) {
        el("text", { x: cx, y: y((d0 + d1) / 2), "text-anchor": "middle", class: "data-label" }, g, "no data");
        return;
      }
      el("line", { x1: cx, x2: cx, y1: y(r.low), y2: y(r.high), stroke: ARM[a].color, "stroke-width": 2 }, g);
      for (const v of [r.low, r.high]) el("line", { x1: cx - 4, x2: cx + 4, y1: y(v), y2: y(v), stroke: ARM[a].color, "stroke-width": 2 }, g);
      mark(g, ARM[a].shape, cx, y(r.mean), 11, ARM[a].color);
      el("text", { x: cx + 9, y: y(r.mean) + 4, class: "data-label" }, g, fmt(r.mean));
      hit(g, cx, y(r.mean), 16, `<b>${ARM[a].label}</b>, ${STRATUM[s].label.toLowerCase()} targets<br>mean ${fmt(r.mean, 4)}<br>95% CI ${fmt(r.low, 4)} to ${fmt(r.high, 4)}<br><span class="t-muted">${r.n} cells with a feasible operating point</span>`);
    });
  });
  el("text", { x: 12, y: (H - bottom + top) / 2, transform: `rotate(-90 12 ${(H - bottom + top) / 2})`, "text-anchor": "middle", class: "axis" }, svg, "Retained mAP").setAttribute("style", "font-size:11px;fill:" + MUTED);
}

/* ---------------------------------------------------------------- 2. paired differences */
function chartPaired(container, points, margin, labels) {
  const strata = ["high", "medium", "low"];
  const H = 300, top = 20, bottom = 40, left = 64, right = 24;
  const { svg, width } = frame(container, H);
  const ds = points.map((p) => p.diff).filter((v) => v !== null);
  const [d0, d1] = niceDomain(ds, 0.1, [0, margin]);
  const y = scale(d0, d1, H - bottom, top);
  const { ticks } = niceTicks(d0, d1, 6);
  axisY(svg, y, left, width - right, ticks, (t) => fmt(t, 3, true));
  el("line", { x1: left, x2: width - right, y1: y(0), y2: y(0), stroke: LINE, "stroke-width": 1.2 }, svg);
  el("line", { x1: left, x2: width - right, y1: y(margin), y2: y(margin), stroke: ACCENT, "stroke-dasharray": "5 4", "stroke-width": 1.3 }, svg);
  el("text", { x: left + 6, y: y(margin) - 6, class: "data-label" }, svg, `margin ${fmt(margin, 2, true)}`).setAttribute("fill", ACCENT);
  const band = (width - left - right) / 3;
  strata.forEach((s, i) => {
    const cx = left + band * (i + 0.5), pts = points.filter((p) => p.stratum === s && p.diff !== null);
    el("text", { x: cx, y: H - bottom + 22, "text-anchor": "middle", class: "axis" }, svg, `${STRATUM[s].label} · n = ${pts.length}`).setAttribute("style", "font-size:12px;fill:" + INK2);
    pts.forEach((p, k) => {
      const jitter = ((k * 37) % 17) / 16 - 0.5;   // deterministic spread
      const px = cx + jitter * band * 0.45, py = y(p.diff);
      mark(svg, STRATUM[s].shape, px, py, 10, STRATUM[s].color, !p.matched);
      hit(svg, px, py, 9, `<b>${p.cell}</b><br>difference ${fmt(p.diff, 4, true)}<br>${p.matched ? "matched on forgetting" : "<b>not matched</b> on forgetting"}`);
    });
    if (pts.length) {
      const m = pts.reduce((a, p) => a + p.diff, 0) / pts.length;
      el("line", { x1: cx - band * 0.28, x2: cx + band * 0.28, y1: y(m), y2: y(m), stroke: INK, "stroke-width": 2 }, svg);
      el("text", { x: cx + band * 0.3, y: y(m) + 4, class: "data-label" }, svg, "mean " + fmt(m, 4, true));
    }
  });
  el("text", { x: 14, y: (H - bottom + top) / 2, transform: `rotate(-90 14 ${(H - bottom + top) / 2})`, "text-anchor": "middle" }, svg, labels.y).setAttribute("style", "font-size:11px;fill:" + MUTED);
}

/* ---------------------------------------------------------------- 3. forest (views, robustness) */
function chartForest(container, rows, opt) {
  const rowH = opt.rowH || 30, top = 34, bottom = 36;
  const labelW = opt.labelW || 260, rightW = opt.rightW || 0;
  const panels = opt.panels;   // [{title, key, ref, refLabel}]
  const H = top + rows.length * rowH + bottom;
  const { svg, width } = frame(container, H);
  const gap = 56, pw = (width - labelW - rightW - gap * (panels.length - 1)) / panels.length;
  rows.forEach((r, i) => {
    const cy = top + i * rowH + rowH / 2;
    if (r.group) el("rect", { x: 0, y: cy - rowH / 2, width, height: rowH, fill: "#FAF8F5" }, svg);
    const t = el("text", { x: 0, y: cy + 4, class: "data-label" }, svg, r.label);
    t.setAttribute("style", `font-size:12px;fill:${r.emph ? ACCENT : INK};font-weight:${r.emph ? 600 : 400}`);
    if (rightW && r.right) {
      const rt = el("text", { x: width, y: cy + 4, "text-anchor": "end", class: "data-label" }, svg, r.right);
      if (r.rightEmph) rt.setAttribute("style", `fill:${ACCENT};font-weight:600`);
    }
  });
  panels.forEach((p, j) => {
    const x0 = labelW + j * (pw + gap), x1 = x0 + pw;
    const vals = [];
    rows.forEach((r) => { const v = r[p.key]; if (v) vals.push(v.low ?? v.mean, v.high ?? v.mean, v.mean, v.frozen, v.hier, v.seedMin, v.seedMax); });
    const [d0, d1] = p.domain || niceDomain(vals.filter((v) => v !== undefined && v !== null), 0.06, [p.ref ?? 0]);
    const x = scale(d0, d1, x0, x1);
    const { ticks } = niceTicks(d0, d1, 5);
    axisX(svg, x, top - 6, H - bottom + 4, ticks, (t) => fmt(t, Math.abs(d1 - d0) < 0.08 ? 3 : 2, true));
    el("text", { x: x0, y: 14, class: "panel-title" }, svg, p.title);
    if (p.ref !== undefined) {
      el("line", { x1: x(p.ref), x2: x(p.ref), y1: top - 6, y2: H - bottom + 4, stroke: p.refColor || INK, "stroke-dasharray": p.refDash || null, "stroke-width": 1.2 }, svg);
      if (p.refLabel) el("text", { x: x(p.ref) + 4, y: top - 10, class: "data-label" }, svg, p.refLabel).setAttribute("fill", p.refColor || INK);
    }
    rows.forEach((r, i) => {
      const v = r[p.key];
      if (!v) return;
      const cy = top + i * rowH + rowH / 2, color = r.color || INK;
      if (v.seedMin !== undefined && v.seedMin !== null) el("rect", { x: x(v.seedMin), y: cy - 6, width: Math.max(2, x(v.seedMax) - x(v.seedMin)), height: 12, fill: "#E7E1D9" }, svg);
      if (v.low !== undefined) el("line", { x1: x(v.low), x2: x(v.high), y1: cy, y2: cy, stroke: color, "stroke-width": 2 }, svg);
      if (v.frozen !== undefined) el("line", { x1: x(v.frozen), x2: x(v.frozen), y1: cy - 8, y2: cy + 8, stroke: color, "stroke-width": 2.4 }, svg);
      if (v.hier !== undefined && v.hier !== null) mark(svg, "cross", x(v.hier), cy, 9, INK);
      mark(svg, r.shape || "circle", x(v.mean), cy, 10, color);
      if (p.labels) el("text", { x: x(v.high ?? v.mean) + 8, y: cy + 4, class: "data-label" }, svg, fmt(v.mean, 3, true));
      hit(svg, x(v.mean), cy, 12, () => opt.tip(r, p, v));
    });
  });
}

/* ---------------------------------------------------------------- 4. small-multiple bars (attacks) */
function chartBars(container, rows, metrics) {
  const H = 210, top = 28, bottom = 12, labelW = 96, gap = 40;
  const { svg, width } = frame(container, H);
  const pw = (width - gap * (metrics.length - 1)) / metrics.length;
  const rowH = (H - top - bottom) / rows.length;
  metrics.forEach((m, j) => {
    const x0 = j * (pw + gap), xa = x0 + labelW, xb = x0 + pw - 44;
    const x = scale(0, 1, xa, xb);
    el("text", { x: x0, y: 14, class: "panel-title" }, svg, m.title);
    for (const t of [0, 0.5, 1]) {
      el("line", { x1: x(t), x2: x(t), y1: top - 4, y2: H - bottom, stroke: GRID }, svg);
    }
    rows.forEach((r, i) => {
      const cy = top + i * rowH + rowH / 2, v = r[m.key];
      el("text", { x: x0, y: cy + 4, class: "data-label" }, svg, r.label).setAttribute("style", "font-size:12px;fill:" + INK);
      const color = (ARM[r.arm] || ARM.no_repair).color;
      const bar = el("rect", { x: xa, y: cy - 7, width: Math.max(1, x(v) - xa), height: 14, fill: color }, svg);
      if (m.tick && r[m.tick] !== undefined) el("line", { x1: x(r[m.tick]), x2: x(r[m.tick]), y1: cy - 10, y2: cy + 10, stroke: INK, "stroke-width": 1.5 }, svg);
      el("text", { x: Math.max(x(v), xa) + 6, y: cy + 4, class: "data-label" }, svg, v.toFixed(2)).setAttribute("style", "font-size:12px;fill:" + INK2 + ";font-variant-numeric:tabular-nums");
      hover(bar, `<b>${r.label}</b><br>${m.title}: ${v.toFixed(3)}${m.tick ? `<br>after 25 updates: ${r[m.tick].toFixed(3)}` : ""}<br><span class="t-muted">${r.n} cells</span>`);
    });
  });
}

window.Charts = { ARM, STRATUM, fmt, legend, chartSaturation, chartPaired, chartForest, chartBars, hideTip };
})();
