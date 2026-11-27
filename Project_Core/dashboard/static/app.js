/* Repair-budget demo: page logic. Every number is fetched from the local API, which reads saved files. */
"use strict";

const { ARM, STRATUM, fmt, legend, chartSaturation, chartPaired, chartForest, chartBars } = window.Charts;
const $ = (s) => document.querySelector(s);
const state = { view: "raw", faces: false, facesAllowed: false, cells: [], data: {} };

async function api(path) {
  const res = await fetch(path);
  const body = await res.json();
  if (!res.ok) throw new Error(body.error || res.statusText);
  return body;
}
function esc(s) { return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c])); }
function sources(list) { return "Source: " + list.map((s) => `<code>${esc(s)}</code>`).join(", "); }
const CLAIM = {
  C1_real_B25: "H1 · Real B25 minus no repair",
  C1_proxy_P25: "H1 · Proxy P25 minus no repair",
  C2_real_B25_vs_uniform_B3R: "H2 · Real B25 minus uniform B3R",
  C3_proxy_P25_vs_real_B25: "H3 · Proxy P25 minus real B25",
  C3_proxy_P25_vs_uniform_B3R: "H3 · Proxy P25 minus uniform B3R",
};

/* ---------------------------------------------------------------- navigation */
function setupNav() {
  const links = [...document.querySelectorAll(".nav a")];
  const obs = new IntersectionObserver((entries) => {
    for (const e of entries) if (e.isIntersecting) {
      links.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + e.target.id));
    }
  }, { rootMargin: "-30% 0px -60% 0px" });
  document.querySelectorAll("section.section").forEach((s) => obs.observe(s));
}

/* ---------------------------------------------------------------- 01 overview */
async function renderOverview() {
  const o = await api("/api/overview");
  state.data.overview = o;
  const share = Math.round(o.recovered_share * 100);
  const need = Math.ceil((2 / 3) * o.h2.n_cells);
  $("#answer").innerHTML = `<b>Answer:</b> 25 images win back about ${share}% of the lost retained mAP, and photos of outside people work as well as retained ones. They do not fully match 297 images, and keeping an old gallery brings the forgotten person back.`;
  const k = [
    { label: "Retained mAP lost to forgetting", value: fmt(o.loss.mean, 3), caption: `No repair vs Original, ${o.loss.n} targets · 95% CI ${fmt(o.loss.low)} to ${fmt(o.loss.high)}` },
    { label: "Won back by 25 real anchors", value: fmt(o.b25.mean, 3, true), small: `${share}%`, caption: `Proxy P25: ${fmt(o.p25.mean, 3, true)} · H1 supported for both` },
    { label: "Targets matched to 297 images", value: `${o.h2.matched}`, small: `/ ${o.h2.n_cells}`, caption: `H2 needs ${need} (two thirds) · not supported`, warn: true },
    { label: "Forgotten mAP with a cached gallery", value: fmt(o.cached.mean, 3, true), caption: `Real B25 vs no repair · CI ${fmt(o.cached.low, 3, true)} to ${fmt(o.cached.high, 3, true)}`, warn: true },
  ];
  $("#kpis").innerHTML = k.map((x) => `<div class="kpi${x.warn ? " warn" : ""}"><div class="label">${x.label}</div><div class="value">${x.value}${x.small ? `<small>${x.small}</small>` : ""}</div><div class="caption">${x.caption}</div></div>`).join("");
  const s = o.scale;
  $("#scale").innerHTML = `<span><b>${s.models}</b> trained face models</span><span><b>${s.cells}</b> unseen target cells</span><span><b>${s.runs}</b> of ${s.runs_planned} planned runs completed</span><span><b>${s.grid_gpu_hours.toFixed(1)}</b> GPU-hours for the grid, one 6 GB laptop GPU</span>`;
}

/* ---------------------------------------------------------------- 03 retrieval */
/* Default demo target: chosen because it shows both effects clearly. Re-embedded, real B25 keeps the target out of
   the top 100; against the cached old gallery it returns at ranks 2, 7 and 8. The page states the average beside it. */
const DEMO = { cell: "P6_high_s123_00", query: "181308.jpg" };
const TILE_COLORS =["#4B3623", "#877257", "#6E5440", "#574034", "#303028", "#A17F62", "#282E2E"];
function tile(identity, imageId, target, big = false) {
  const cls = "tile" + (big ? " query-tile" : "");
  if (state.faces && imageId) return `<span class="${cls}"><img src="/face/${imageId}?show=1" alt="photo ${esc(imageId)}" loading="lazy"></span>`;
  let h = 0;
  for (const c of identity) h = (h * 31 + c.charCodeAt(0)) >>> 0;
  const bg = target ? "#551317" : TILE_COLORS[h % TILE_COLORS.length];
  return `<span class="${cls}" style="background:${bg}" aria-hidden="true">${esc(identity.slice(-4))}</span>`;
}

async function setupRetrieval() {
  const cfg = await api("/api/config");
  state.facesAllowed = cfg.faces_allowed;
  if (cfg.team) {
    $("#team").innerHTML = cfg.team.members.map((m) => `<strong>${esc(m.name)}</strong> ${esc(m.id || "")}`).join("<br>")
      + `<br>${esc(cfg.team.affiliation || "")}`;
  }
  if (!cfg.faces_allowed) $("#faces-wrap").classList.add("hidden");
  const { cells } = await api("/api/cells");
  state.cells = cells;
  const sel = $("#cell");
  for (const s of ["high", "medium", "low"]) {
    const g = document.createElement("optgroup");
    g.label = `${s[0].toUpperCase() + s.slice(1)} targets (${{ high: 16, medium: 8, low: 4 }[s]} training images; 8 on the balanced split)`;
    for (const c of cells.filter((c) => c.stratum === s)) {
      const o = document.createElement("option");
      const missing = Object.entries(c.arms).filter(([, v]) => !v).map(([a]) => ARM[a].label);
      o.value = c.cell;
      o.textContent = `${c.cell} · ${c.label} · target ${c.target}${missing.length ? " · no " + missing.join(", ") : ""}`;
      g.appendChild(o);
    }
    sel.appendChild(g);
  }
  sel.value = DEMO.cell;
  sel.addEventListener("change", () => loadCell());
  $("#query").addEventListener("change", () => runQuery());
  document.querySelectorAll("#view button").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
  $("#faces").addEventListener("change", (e) => { state.faces = e.target.checked; runQuery(); });
  await loadCell();
}

function setView(v) {
  state.view = v;
  document.querySelectorAll("#view button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.view === v)));
  runQuery();
}

async function loadCell() {
  const cell = $("#cell").value;
  const q = await api(`/api/queries?cell=${encodeURIComponent(cell)}`);
  const sel = $("#query");
  sel.innerHTML = "";
  const meta = state.cells.find((c) => c.cell === cell);
  const g1 = document.createElement("optgroup");
  g1.label = `Forgotten person, ID ${meta.target} (should not be found)`;
  q.target.forEach((id, i) => { const o = document.createElement("option"); o.value = id; o.textContent = `Target photo ${i + 1} · ${id}`; g1.appendChild(o); });
  const g2 = document.createElement("optgroup");
  g2.label = "Other people (should still be found)";
  q.others.forEach((r) => { const o = document.createElement("option"); o.value = r.image_id; o.textContent = `ID ${r.identity} · ${r.image_id}`; g2.appendChild(o); });
  sel.append(g1, g2);
  sel.value = cell === DEMO.cell && q.target.includes(DEMO.query) ? DEMO.query : q.target[0];
  $("#check").innerHTML = `<span class="note">Recomputing this cell with the project's evaluation code…</span>`;
  runQuery();
  api(`/api/cellcheck?cell=${encodeURIComponent(cell)}`).then((c) => {
    const ok = c.max_diff < 1e-6;
    $("#check").innerHTML = `<span class="${ok ? "ok" : "bad"}">${ok ? "Matches the saved metrics" : "Differs from the saved metrics"}</span>
      <span>Forgotten and retained mAP for ${new Set(c.rows.map((r) => r.arm)).size} models × 3 gallery views, recomputed now with <code class="mono">robust_eval.robust_views</code>: largest difference from <code class="mono">robust_metrics.json</code> is ${c.max_diff.toExponential(1)}.</span>`;
  }).catch((e) => { $("#check").innerHTML = `<span class="bad">Check failed:</span> ${esc(e.message)}`; });
}

async function runQuery() {
  const cell = $("#cell").value, query = $("#query").value;
  if (!query) return;
  const r = await api(`/api/retrieval?cell=${encodeURIComponent(cell)}&query=${encodeURIComponent(query)}&view=${state.view}&k=10`);
  const viewText = { raw: "a freshly re-embedded gallery", centered: "a gallery-centered space", cached_original_gallery: "the <b>old gallery</b> embedded by the Original model" }[r.view];
  $("#query-bar").innerHTML = `${tile(r.query_identity, r.query, r.query_is_target, true)}
    <div class="explain">${r.query_is_target
      ? `Query: a photo of the <b>forgotten person</b> (ID ${esc(r.target)}), searched against ${viewText}. Forgetting works when none of their 3 other test photos reach the top 10.`
      : `Query: <b>ID ${esc(r.query_identity)}</b>, a retained person, searched against ${viewText}. Repair works when their 3 other test photos stay near the top.`}
      ${r.view === "cached_original_gallery" && state.data.overview ? `<br><span class="note">Across all ${state.data.overview.cached.n} cells with a B25 endpoint, the cached gallery raises forgotten mAP by ${fmt(state.data.overview.cached.mean, 3, true)} on average. ${r.cell === DEMO.cell ? "This target is one of the clearest examples, not a typical one." : ""}</span>` : ""}</div>`;
  $("#grid").innerHTML = r.columns.map((c) => column(c, r)).join("");
}

function column(c, r) {
  if (!c.available) {
    return `<div class="col unavailable"><div class="col-head"><h3>${c.label}</h3><div class="budget">${c.budget}</div></div>
      <div class="col-body">No feasible operating point for this target: no γ met the forgetting rule on validation, so there is no endpoint. It is counted against the arm, not imputed.</div></div>`;
  }
  const m = c.metrics;
  const inTop = c.results.filter((h) => h.target).length;
  const foot = r.query_is_target
    ? (c.arm === "Original" ? `Before forgetting: target photos at ranks ${c.target_ranks.slice(0, 3).join(", ")}` : `Target photos at ranks ${c.target_ranks.slice(0, 3).join(", ")}${inTop ? ` · <b class="bad">${inTop} in top 10</b>` : ""}`)
    : `First true match at rank ${c.results.findIndex((h) => h.match) + 1 || "> 10"}`;
  const rows = c.results.map((h) => `<div class="hit${h.target ? " is-target" : ""}${h.match ? " is-match" : ""}">
      <span class="r">${h.rank}</span>${tile(h.identity, h.image_id, h.target)}
      <span class="who" title="${h.target ? "forgotten person" : h.match ? "same person as the query" : "another person"}">ID ${esc(h.identity)}</span>
      <span class="s">${h.score.toFixed(3)}</span></div>`).join("");
  return `<div class="col"><div class="col-head"><h3>${c.label}</h3>
      <div class="budget">${c.budget}${c.gamma !== null && c.gamma !== undefined ? ` · γ = ${c.gamma}` : ""}</div>
      <div class="col-metrics"><span>AP <b>${m.ap === null ? "–" : m.ap.toFixed(3)}</b></span><span>Rank-1 <b>${m.rank1.toFixed(0)}</b></span></div></div>
    <div class="col-body">${rows}</div><div class="col-foot">${foot}</div></div>`;
}

/* ---------------------------------------------------------------- 04 results */
function tableToggle() {
  document.querySelectorAll("[data-table]").forEach((b) => b.addEventListener("click", () => {
    const t = document.getElementById(b.dataset.table + "-table");
    t.classList.toggle("hidden");
    b.textContent = t.classList.contains("hidden") ? "Show table" : "Hide table";
  }));
}

async function renderHypotheses() {
  const h = await api("/api/hypotheses");
  const rows = h.rows.map((r) => {
    const strata = r.strata ? ["high", "medium", "low"].map((s) => `<span class="${r.strata[s] ? "p" : "f"}">${s[0].toUpperCase()}</span>`).join(" / ") : "–";
    return `<tr><td><b>${r.h}</b></td><td>${esc(r.test)}<span class="sub">${esc(r.rule)}</span></td>
      <td class="n">${r.n}</td><td class="n">${fmt(r.mean, 4, true)}</td>
      <td class="n">${r.side === "upper" ? "UB " : "LB "}${fmt(r.bound, 5, true)}</td>
      <td class="n">${r.matched || "–"}</td>
      <td><span class="verdict ${r.supported ? "yes" : "no"}">${r.supported ? "Supported" : "Not supported"}</span></td>
      <td class="strata" title="High / medium / low stratum: supported (green) or not (red)">${strata}</td></tr>`;
  }).join("");
  $("#hyp").innerHTML = `<thead><tr><th>H</th><th>Test</th><th class="n">n pairs</th><th class="n">Mean diff.</th><th class="n">Bound</th><th class="n">Matched</th><th>Verdict</th><th>High / Med / Low</th></tr></thead><tbody>${rows}</tbody>`;
  $("#hyp-src").innerHTML = sources(h.sources) + ". LB and UB are one-sided 95% bootstrap bounds over target cells.";
}

async function renderSaturation() {
  const s = await api("/api/saturation");
  state.data.sat = s;
  const arms = ["no_repair", "proxy_P25", "real_B25", "uniform_B3R"];
  legend($("#sat-legend"), arms.map((a) => ({ label: ARM[a].label, color: ARM[a].color, shape: ARM[a].shape }))
    .concat([{ label: "Original model", color: "#282E2E", line: true, dash: "2 3" }]));
  const draw = () => {
    const metric = document.querySelector("#sat-metric [aria-pressed=true]").dataset.v;
    const panels = s.panels[metric];
    chartSaturation($("#sat"), panels, arms, "Retained mAP by repair budget and target stratum");
    $("#sat-table").innerHTML = `<table><thead><tr><th>Stratum</th><th>Arm</th><th class="n">Cells</th><th class="n">Mean</th><th class="n">95% CI</th><th class="n">Original</th></tr></thead><tbody>${
      ["high", "medium", "low"].flatMap((st) => arms.filter((a) => panels[st].arms[a]).map((a) => { const v = panels[st].arms[a]; return `<tr><td>${STRATUM[st].label}</td><td>${ARM[a].label}</td><td class="n">${v.n}</td><td class="n">${fmt(v.mean, 4)}</td><td class="n">${fmt(v.low, 4)} to ${fmt(v.high, 4)}</td><td class="n">${fmt(panels[st].original, 4)}</td></tr>`; })).join("")}</tbody></table>`;
  };
  document.querySelectorAll("#sat-metric button").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll("#sat-metric button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    draw();
  }));
  state.redraw.push(draw);
  draw();
  $("#sat-src").innerHTML = sources(s.sources);
}

async function renderPaired() {
  const p = await api("/api/paired");
  const sel = $("#pair-claim");
  sel.innerHTML = p.claims.map((c) => `<option value="${c.claim}">${CLAIM[c.claim] || c.claim}</option>`).join("");
  sel.value = "C2_real_B25_vs_uniform_B3R";
  legend($("#pair-legend"), ["high", "medium", "low"].map((s) => ({ label: STRATUM[s].label, color: STRATUM[s].color, shape: STRATUM[s].shape }))
    .concat([{ label: "not matched on forgetting", color: "#4B3623", shape: "circle", hollow: true }, { label: "margin", color: "#551317", line: true, dash: "5 4" }, { label: "stratum mean", color: "#090D10", line: true }]));
  const draw = () => {
    const c = p.claims.find((x) => x.claim === sel.value);
    chartPaired($("#pair"), c.points, c.margin, { y: "Paired difference, retained mAP" });
    $("#pair-table").innerHTML = `<table><thead><tr><th>Cell</th><th>Stratum</th><th class="n">Difference</th><th>Matched</th></tr></thead><tbody>${c.points.map((x) => `<tr><td>${x.cell}</td><td>${x.stratum}</td><td class="n">${fmt(x.diff, 4, true)}</td><td>${x.matched ? "yes" : "no"}</td></tr>`).join("")}</tbody></table>`;
  };
  sel.addEventListener("change", draw);
  state.redraw.push(draw);
  draw();
  $("#pair-src").innerHTML = sources(p.sources);
}

async function renderViews() {
  const v = await api("/api/views");
  const rows = v.rows.map((r) => ({ label: r.view, emph: r.view.startsWith("Cached"), color: r.view.startsWith("Cached") ? "#551317" : "#E56800", shape: "square", ret: r.real_B25_retained, fog: r.real_B25_forgotten }));
  const tipFn = (r, p, val) => `<b>${r.label}</b><br>${p.title}<br>mean ${fmt(val.mean, 3, true)}<br>95% CI ${fmt(val.low, 3, true)} to ${fmt(val.high, 3, true)}<br><span class="t-muted">${val.n} cells</span>`;
  const draw = () => chartForest($("#views"), rows, {
    labelW: 250, rowH: 34, tip: tipFn,
    panels: [
      { title: "Retained mAP change (higher is better)", key: "ret", ref: 0, labels: true },
      { title: "Forgotten mAP change (lower is better)", key: "fog", ref: 0, labels: true },
    ],
  });
  state.redraw.push(draw);
  draw();
  $("#views-table").innerHTML = `<table><thead><tr><th>View</th><th class="n">B25 retained</th><th class="n">B25 forgotten</th><th class="n">P25 retained</th><th class="n">P25 forgotten</th></tr></thead><tbody>${
    v.rows.map((r) => `<tr><td>${r.view}</td>${["real_B25_retained", "real_B25_forgotten", "proxy_P25_retained", "proxy_P25_forgotten"].map((k) => `<td class="n">${fmt(r[k].mean, 3, true)}<span class="sub">${fmt(r[k].low, 3, true)} to ${fmt(r[k].high, 3, true)}</span></td>`).join("")}</tr>`).join("")}</tbody></table>`;
  const low = v.strata.low.forgotten;
  $("#views-src").innerHTML = `${sources(v.sources)}. By stratum, extended forgotten mAP changes by ${fmt(v.strata.high.forgotten.mean, 3, true)} (high), ${fmt(v.strata.medium.forgotten.mean, 3, true)} (medium) and <b>${fmt(low.mean, 3, true)}</b> (low, ${low.n} cells): for 4-image targets, repair weakens forgetting.`;
}

/* ---------------------------------------------------------------- 05 robustness */
async function renderRobustness() {
  const r = await api("/api/robustness");
  const color = { pooled: "#282E2E", high: "#E56800", medium: "#574034", low: "#A60000" };
  const shape = { pooled: "circle", high: "square", medium: "diamond", low: "triangle" };
  const rows = r.rows.map((x) => ({
    label: `${CLAIM[x.claim].replace(" minus ", " vs ")} · ${x.scope}`, group: x.scope === "pooled",
    color: color[x.scope], shape: shape[x.scope],
    right: `matched ${x.matched}/${x.n_cells} · ${x.pass ? "pass" : "fail"}`, rightEmph: !x.pass,
    v: { mean: x.mean, frozen: x.frozen, hier: x.hier, seedMin: x.seed_min, seedMax: x.seed_max }, raw: x,
  }));
  const draw = () => chartForest($("#rob"), rows, {
    labelW: 330, rightW: 170, rowH: 28,
    panels: [{ title: "Retained mAP difference", key: "v", ref: -0.01, refColor: "#551317", refDash: "5 4", refLabel: "margin −0.01" }],
    tip: (row) => { const x = row.raw; return `<b>${row.label}</b><br>mean ${fmt(x.mean, 4, true)}<br>frozen bound ${fmt(x.frozen, 4, true)}<br>two-stage bound ${fmt(x.hier, 4, true)}<br>seed range ${fmt(x.seed_min, 4, true)} to ${fmt(x.seed_max, 4, true)} (passes in ${Math.round(x.seed_share * 50)} of 50)<br>sign-flip p ${fmt(x.sign_flip_p, 3)}${x.holm ? `<br>Holm: ${x.holm === "True" ? "pass" : "fail"}` : ""}`; },
  });
  state.redraw.push(draw);
  draw();
  $("#rob-table").innerHTML = `<table><thead><tr><th>Claim</th><th>Scope</th><th class="n">Mean</th><th class="n">Frozen LB</th><th class="n">Two-stage LB</th><th class="n">Seeds passing</th><th class="n">Sign-flip p</th><th>Holm</th><th>Verdict</th></tr></thead><tbody>${
    r.rows.map((x) => `<tr><td>${CLAIM[x.claim]}</td><td>${x.scope}</td><td class="n">${fmt(x.mean, 4, true)}</td><td class="n">${fmt(x.frozen, 4, true)}</td><td class="n">${fmt(x.hier, 4, true)}</td><td class="n">${Math.round(x.seed_share * 50)}/50</td><td class="n">${fmt(x.sign_flip_p, 3)}</td><td>${x.holm ? (x.holm === "True" ? "pass" : "fail") : "–"}</td><td><span class="verdict ${x.pass ? "yes" : "no"}">${x.pass ? "Pass" : "Fail"}</span></td></tr>`).join("")}</tbody></table>`;
  $("#rob-src").innerHTML = sources(r.sources.slice(0, 2));
  $("#nested").innerHTML = `<thead><tr><th>Change one component</th><th class="n">n</th><th class="n">Δ retained mAP</th><th class="n">Δ extended forgotten mAP</th></tr></thead><tbody>${
    r.nested.map((x) => x.h5
      ? `<tr><td>${x.variant}<span class="sub">H5 comparator · one-sided lower bound</span></td><td class="n">${x.retained.n}</td><td class="n">${fmt(x.retained.mean, 4, true)}<span class="sub">LB ${fmt(x.retained.bound, 4, true)}</span></td><td class="n">–</td></tr>`
      : `<tr><td>${x.variant}</td><td class="n">${x.retained.n}</td><td class="n">${fmt(x.retained.mean, 3, true)}<span class="sub">${fmt(x.retained.low, 3, true)} to ${fmt(x.retained.high, 3, true)}</span></td><td class="n">${fmt(x.forgotten.mean, 3, true)}<span class="sub">${fmt(x.forgotten.low, 3, true)} to ${fmt(x.forgotten.high, 3, true)}</span></td></tr>`).join("")}</tbody>`;
  $("#nested-src").innerHTML = sources(r.sources.slice(2)) + ". Only adding anchors moves retained mAP clearly; damage-guided allocation (H5) adds nothing.";
}

/* ---------------------------------------------------------------- 06 attacks */
async function renderAttacks() {
  const a = await api("/api/attacks");
  const order = ["Original", "no_repair", "real_B25", "proxy_P25"];
  const rows = order.map((k) => a.rows.find((r) => r.arm === k)).filter(Boolean);
  legend($("#atk-legend"), rows.map((r) => ({ label: `${r.label} (${r.n} cells)`, color: (ARM[r.arm] || ARM.no_repair).color, shape: "square" }))
    .concat([{ label: "after 25 relearning updates", color: "#090D10", line: true }]));
  const draw = () => chartBars($("#atk"), rows, [
    { key: "prototype", title: "Prototype attack: target top-1" },
    { key: "probe", title: "Linear probe: target accuracy" },
    { key: "relearn100", tick: "relearn25", title: "Forgotten mAP after 100 relearning updates" },
  ]);
  state.redraw.push(draw);
  draw();
  const t = a.retrain;
  $("#retrain-note").innerHTML = `<b>Suppression, not removal.</b> Retraining from scratch without the target leaves its extended forgotten mAP at ${fmt(t.retrain, 3)}, against ${fmt(t.Original, 3)} for the Original model and ${fmt(t.no_repair, 3)} after HardDisp. Most of the identity's retrievability comes from the pretrained backbone.`;
  $("#atk-src").innerHTML = sources(a.sources) + ". Lower is stronger suppression in every panel.";
}

/* ---------------------------------------------------------------- 07 deployment */
async function renderDeployment() {
  const c = await api("/api/compute");
  const o = state.data.overview;
  const b25 = c.rows.find((r) => r.arm === "real_B25");
  const steps = [
    ["Verify and budget", "The privacy team confirms the request and records the repair budget: retained images B and outside images P."],
    ["Pick 25 anchors", "If 25 retained images may be used, use B25. If not, use 25 consented outside faces (P25), which matched real anchors on average."],
    ["Forget and repair", `One run took a median ${Math.round(b25.median_s)} s, with at most ${c.max_vram_gib.toFixed(2)} GiB of GPU memory, on a 6 GB laptop GPU.`],
    ["Re-embed the gallery", `Not optional. With a cached gallery the person came back: ${fmt(o.cached.mean, 3, true)} forgotten mAP. <button class="linkbtn" id="show-cached">Show it live</button>`, true],
    ["Audit", "Run prototype, probe and relearning checks. For people with only 4 training photos, compare against no repair: repair weakened forgetting there."],
    ["Release and log", "Ship the model and record which images the repair read, so the budget becomes an auditable number."],
  ];
  $("#workflow").innerHTML = steps.map(([t, p, risk]) => `<li class="${risk ? "risk" : ""}"><h3>${t}</h3><p>${p}</p></li>`).join("");
  $("#show-cached").addEventListener("click", async () => {
    if ($("#cell").value !== DEMO.cell) { $("#cell").value = DEMO.cell; await loadCell(); }
    setView("cached_original_gallery");
    document.getElementById("retrieval").scrollIntoView();
  });
  $("#compute").innerHTML = `<thead><tr><th>Arm</th><th class="n">Runs</th><th class="n">Median time per run</th><th class="n">Peak GPU memory</th><th class="n">Retained images read</th><th class="n">Outside images read</th></tr></thead><tbody>${
    c.rows.map((r) => `<tr><td>${r.label}</td><td class="n">${r.runs}</td><td class="n">${Math.round(r.median_s)} s</td><td class="n">${r.vram_gib.toFixed(2)} GiB</td><td class="n">${r.retained_access}</td><td class="n">${r.proxy_access}</td></tr>`).join("")}</tbody>`;
  $("#compute-src").innerHTML = sources(c.sources) + ". Access counts are maxima per run, as recorded by the access ledger.";
}

/* ---------------------------------------------------------------- 08 verify */
function setupVerify() {
  $("#verify-btn").addEventListener("click", async () => {
    const btn = $("#verify-btn");
    btn.disabled = true; btn.textContent = "Verifying…";
    $("#verify-status").textContent = "Re-hashing inputs and re-running the frozen claim code…";
    try {
      const v = await api(`/api/verify?cell=${encodeURIComponent($("#cell").value)}`);
      const s = v.steps, h1 = s.claims.h1;
      const item = (ok, title, detail, sec) => `<li><span class="mark ${ok ? "ok" : "bad"}">${ok ? "✓" : "✗"}</span><div>${title}<div class="detail">${detail}</div></div><span class="t">${sec.toFixed(2)} s</span></li>`;
      $("#verify-list").innerHTML = [
        item(s.hashes.matching === s.hashes.checked, `Analysis inputs unchanged: ${s.hashes.matching} of ${s.hashes.checked} files match their recorded SHA-256`, "Results/phase7/tables/input_hashes.csv", s.hashes.seconds),
        item(s.claims.matching === s.claims.checked, `Frozen claims recomputed: ${s.claims.matching} of ${s.claims.checked} identical to claims.json`, `analyze_phase6.claims on test_endpoints.csv, bootstrap seed 60606, 10,000 resamples. H1 lower bound now ${fmt(h1.bound, 5, true)}, saved ${fmt(h1.saved_bound, 5, true)}.`, s.claims.seconds),
        item(s.runs.records === s.runs.planned, `Run records: ${s.runs.records} of ${s.runs.planned} planned grid runs`, "Results/phase7/tables/compute_by_run.csv", s.runs.seconds),
        item(s.metrics.max_diff < 1e-6, `Saved metrics recomputed for ${esc(s.metrics.cell)}: largest difference ${s.metrics.max_diff.toExponential(1)}`, "face_unlearning.robust_eval.robust_views on the saved embeddings", s.metrics.seconds),
      ].join("");
      $("#verify-status").innerHTML = `<span class="${v.ok ? "ok" : "bad"}">${v.ok ? "Everything matches." : "Some checks failed."}</span> Finished in ${v.seconds.toFixed(1)} s.`;
    } catch (e) {
      $("#verify-status").innerHTML = `<span class="bad">Verification failed:</span> ${esc(e.message)}`;
    } finally {
      btn.disabled = false; btn.textContent = "Run verification again";
    }
  });
}

/* ---------------------------------------------------------------- boot */
state.redraw = [];
let resizeTimer;
window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => state.redraw.forEach((f) => f()), 150); });
(async function boot() {
  setupNav();
  tableToggle();
  setupVerify();
  try {
    await renderOverview();
    await Promise.all([setupRetrieval(), renderHypotheses(), renderSaturation(), renderPaired(), renderViews(), renderRobustness(), renderAttacks()]);
    await renderDeployment();
  } catch (e) {
    console.error(e);
    document.body.insertAdjacentHTML("afterbegin", `<div style="padding:12px 16px;background:#F6EDEC;color:#551317">Could not load: ${esc(e.message)}</div>`);
  }
})();
