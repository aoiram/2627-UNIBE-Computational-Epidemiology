import json
import urllib.request
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
import streamlit.components.v1 as components

from data import load_swiss_vineyards, calibrate_params_from_data
from model import build_vineyard_graph, precompute_player_data, run_spatial_simulation, gillespie_sir


st.set_page_config(page_title="Flavescence Dorée — Switzerland", layout="wide")
st.title("Flavescence dorée Spread in Swiss Vineyards")

if "vineyard_df" not in st.session_state:
    st.session_state["vineyard_df"] = load_swiss_vineyards()

df_vineyards = st.session_state["vineyard_df"]
cal_params, cal_notes = calibrate_params_from_data(df_vineyards)

for k, v in cal_params.items():
    if k not in st.session_state:
        st.session_state[k] = v


def reset_to_data():
    new_p, _ = calibrate_params_from_data(st.session_state["vineyard_df"])
    for k, v in new_p.items():
        st.session_state[k] = v


@st.cache_data
def load_swiss_border():
    urls = [
        "https://raw.githubusercontent.com/ZHB/switzerland-geojson/master/country/switzerland.geojson",
        "https://raw.githubusercontent.com/johan/world.geo.json/master/countries/CHE.geo.json",
    ]
    for url in urls:
        try:
            with urllib.request.urlopen(url, timeout=4) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            continue

    coords = [
        [5.96, 46.13], [6.05, 46.30], [6.18, 46.48], [6.35, 46.75], [6.50, 46.92],
        [6.82, 47.15], [6.95, 47.37], [7.02, 47.49], [7.58, 47.59], [8.10, 47.57],
        [8.55, 47.78], [8.86, 47.69], [9.40, 47.50], [9.63, 47.49], [9.56, 47.27],
        [9.53, 47.06], [9.85, 47.00], [10.49, 46.85], [10.45, 46.54], [10.05, 46.25],
        [9.55, 46.33], [9.25, 46.15], [9.03, 45.82], [8.85, 45.95], [8.65, 46.12],
        [8.40, 46.45], [8.05, 46.15], [7.66, 45.97], [7.12, 45.87], [6.95, 46.02],
        [6.80, 46.28], [6.82, 46.40], [6.50, 46.40], [6.22, 46.26], [5.96, 46.13],
    ]
    return {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [coords]}}],
    }


@st.cache_data
def cached_graph(df, max_km):
    return build_vineyard_graph(df, max_km)


@st.cache_data
def cached_sim(df, edges, params, seeds, mode, steps, seed):
    return run_spatial_simulation(df, edges, params, seeds, mode=mode, n_steps=steps, seed=seed)


@st.cache_data
def cached_player_json(df, edges, history_df, summary_df, ref_summary_df, events, params, mode, seed_ids):
    payload = precompute_player_data(
        df, edges, history_df, summary_df, ref_summary_df, events, params, mode, seed_ids
    )
    return json.dumps(payload)


@st.cache_data
def cached_gillespie_batch(n_runs, n_demo, beta, gamma, seed):
    return [gillespie_sir(N=n_demo, beta=beta, gamma=gamma, I0=1, tmax=30.0, seed=seed + i) for i in range(n_runs)]


PLAYER_TEMPLATE = r"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<link href="https://unpkg.com/maplibre-gl@2.1.9/dist/maplibre-gl.css" rel="stylesheet" />
<link href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" rel="stylesheet" />
<script src="https://unpkg.com/maplibre-gl@2.1.9/dist/maplibre-gl.js"></script>
<script src="https://unpkg.com/deck.gl@8.9.35/dist.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<style>
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; overflow: hidden; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; color: #0f172a; background: transparent; }
  #appRoot { padding-bottom: 12px; }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; padding: 8px 12px; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; margin-bottom: 10px; }
  .btn { padding: 6px 14px; border-radius: 6px; border: 1px solid #cbd5e1; background: #ffffff; cursor: pointer; font-weight: 600; font-size: 13px; color: #0f172a; }
  .btn.primary { background: #ef4444; color: #ffffff; border-color: #ef4444; }
  .btn.small { padding: 4px 10px; font-size: 12px; }
  .ctrl-group { display: flex; align-items: center; gap: 5px; font-size: 13px; }
  .ctrl-group select { padding: 3px 6px; border-radius: 5px; border: 1px solid #cbd5e1; background: #fff; font-size: 12.5px; }
  .slider-wrap { flex: 1; min-width: 150px; display: flex; align-items: center; gap: 8px; font-size: 13px; }
  .slider-wrap input { flex: 1; }
  .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 10px; }
  .kpis-5 { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin-bottom: 10px; }
  .kpi { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px 12px; }
  .kpi-label { font-size: 12px; color: #64748b; }
  .kpi-val { font-size: 20px; font-weight: 700; margin-top: 2px; }
  .kpi-sub { font-size: 11px; color: #475569; margin-top: 2px; }
  .map-card { border: 1px solid #e2e8f0; border-radius: 10px; overflow: hidden; margin-bottom: 12px; background: #ffffff; }
  .map-legend { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px 12px; padding: 8px 12px; background: #f8fafc; border-bottom: 1px solid #e2e8f0; font-size: 12px; color: #334155; }
  .legend-items { display: flex; flex-wrap: wrap; align-items: center; gap: 7px; }
  .pill { display: inline-flex; align-items: center; gap: 5px; padding: 3px 8px; border-radius: 999px; font-weight: 600; font-size: 11.5px; border: 1px solid transparent; }
  .pill-s { background: #ecfdf5; color: #166534; border-color: #bbf7d0; }
  .pill-i { background: #fef2f2; color: #991b1b; border-color: #fecaca; }
  .pill-r { background: #eff6ff; color: #1e40af; border-color: #bfdbfe; }
  .pill-e { background: #fff7ed; color: #9a3412; border-color: #fed7aa; }
  .pill-f { background: #fef2f2; color: #b91c1c; border-color: #fca5a5; }
  .pill-re { background: #fffbeb; color: #b45309; border-color: #fde68a; }
  .pill-n { background: #faf5ff; color: #7e22ce; border-color: #d8b4fe; }
  .pill-meta { background: #ffffff; color: #475569; border-color: #e2e8f0; font-weight: 500; }
  .dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
  .dot-s { background: #22a046; }
  .dot-i { background: #dc2626; }
  .dot-r { background: #2563eb; }
  .dash-alps { width: 12px; height: 2.5px; background: #ea580c; border-radius: 2px; display: inline-block; }
  .ring-ico { width: 10px; height: 10px; border-radius: 50%; border: 1.5px solid #475569; display: inline-block; box-shadow: inset 0 0 0 2px #fff, inset 0 0 0 3px #94a3b8; }
  .legend-tip { font-size: 11.5px; color: #64748b; }
  #map { width: 100%; height: 460px; position: relative; }
  .panel { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; margin-bottom: 12px; }
  .panel-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }
  .panel-title { font-size: 16px; font-weight: 700; margin: 0; }
  .origin-tag { font-size: 12px; color: #475569; margin: 0 0 10px 0; }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 12px; }
  .chart-box { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 8px 10px; }
  .chart-title { font-size: 13px; font-weight: 600; margin: 0 0 4px 4px; color: #1e293b; }
  .chart-box svg { width: 100%; height: auto; display: block; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 10px; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #e2e8f0; }
  th { background: #f8fafc; color: #475569; font-weight: 600; }
  .hint { padding: 10px 12px; background: #f8fafc; border: 1px dashed #cbd5e1; border-radius: 8px; font-size: 13px; color: #475569; margin-bottom: 12px; }
  details.math-box { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 14px; }
  details.math-box summary { cursor: pointer; font-weight: 700; font-size: 14px; color: #0f172a; list-style: none; display: flex; align-items: center; justify-content: space-between; }
  details.math-box summary::-webkit-details-marker { display: none; }
  .math-badge { font-size: 12px; font-weight: 600; color: #475569; background: #f1f5f9; padding: 3px 9px; border-radius: 999px; }
  .math-content { margin-top: 12px; padding-top: 10px; border-top: 1px solid #e2e8f0; }
  .math-step { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 12px; margin-bottom: 10px; }
  .math-step h4 { margin: 0 0 6px 0; font-size: 13px; color: #1e293b; }
  .math-note { font-size: 12px; color: #475569; margin: 4px 0; }
  .eq { overflow-x: auto; padding: 4px 0; text-align: center; }
  .katex-display { margin: 0.35em 0 !important; }
</style>
</head>
<body>
<div id="appRoot">
  <div class="controls">
    <button id="playBtn" class="btn primary">▶ Play</button>
    <button id="resetBtn" class="btn">⏮ Reset</button>
    <div class="ctrl-group">
      <span>Delay:</span>
      <input id="speedSlider" type="range" min="0.05" max="1.00" step="0.05" value="0.20" style="width:85px" />
      <span id="speedVal">0.20s</span>
    </div>
    <div class="ctrl-group">
      <span>Jump:</span>
      <select id="jumpSel">
        <option value="1" selected>1</option>
        <option value="2">2</option>
        <option value="5">5</option>
        <option value="10">10</option>
      </select>
    </div>
    <div class="ctrl-group">
      <span>Flow:</span>
      <select id="flowSel">
        <option value="live" selected>Live</option>
        <option value="tree">Initial tree</option>
        <option value="all">All flows</option>
        <option value="off">Off</option>
      </select>
    </div>
    <label class="ctrl-group" style="cursor:pointer;">
      <input id="edgesChk" type="checkbox" checked />
      <span>Edges</span>
    </label>
    <label class="ctrl-group" style="cursor:pointer;">
      <input id="labelsChk" type="checkbox" checked />
      <span>Labels</span>
    </label>
    <div class="slider-wrap">
      <span><b>t = <span id="tVal">0</span></b></span>
      <input id="stepSlider" type="range" min="0" max="1" value="0" />
    </div>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="kpi-label">Healthy (Green)</div><div class="kpi-val" id="kH">-</div><div class="kpi-sub" id="kHc">-</div></div>
    <div class="kpi"><div class="kpi-label">Infected (Red)</div><div class="kpi-val" id="kI">-</div><div class="kpi-sub" id="kIc">-</div></div>
    <div class="kpi"><div class="kpi-label">Uprooted / Recovered (Blue)</div><div class="kpi-val" id="kR">-</div><div class="kpi-sub" id="kRc">-</div></div>
    <div class="kpi"><div class="kpi-label">Graph Edges</div><div class="kpi-val" id="kE">-</div><div class="kpi-sub" id="kEc">-</div></div>
  </div>

  <div class="map-card">
    <div class="map-legend">
      <div class="legend-items">
        <span class="pill pill-s"><span class="dot dot-s"></span>Healthy (S)</span>
        <span class="pill pill-i"><span class="dot dot-i"></span>Infected (I)</span>
        <span class="pill pill-r"><span class="dot dot-r"></span>Recovered (R)</span>
        <span class="pill pill-f">➜ New spread</span>
        <span class="pill pill-re">➜ Re-migration</span>
        <span class="pill pill-n">➜ Long-range</span>
        <span class="pill pill-e"><span class="dash-alps"></span>Alps edge</span>
        <span class="pill pill-meta"><span class="ring-ico"></span>Size = area</span>
      </div>
      <div class="legend-tip">Zoom in for labels • Click cluster to inspect</div>
    </div>
    <div id="map"></div>
  </div>

  <div id="clusterPanel"></div>

  <div class="grid-2">
    <div class="chart-box">
      <div class="chart-title">Switzerland — Vineyard compartments (ha)</div>
      <div id="natSirChart"></div>
    </div>
    <div class="chart-box">
      <div class="chart-title">Spatial vs. well-mixed reference (cumulative affected ha)</div>
      <div id="natRefChart"></div>
    </div>
  </div>

  <details id="mathDropdown" class="math-box">
    <summary>
      <span>▾ Model math &amp; live calculations</span>
      <span id="mathBadge" class="math-badge">t = 0</span>
    </summary>
    <div id="mathContent" class="math-content"></div>
  </details>
</div>

<script>
  const DATA = __PAYLOAD__;
  const PARAMS = __PARAMS__;
  const BORDER_GEOJSON = __BORDER_GEOJSON__;
  const SHOW_BORDER = __SHOW_BORDER__;
  const IS_WELL_MIXED = DATA.mode_name === "Well-Mixed Reference (T5)";
  const IS_BOOLEAN = DATA.mode_name === "Boolean Graph (Prof. Simplified)";
  const maxStep = DATA.frames.length - 1;

  const appRoot = document.getElementById("appRoot");
  const stepSlider = document.getElementById("stepSlider");
  const speedSlider = document.getElementById("speedSlider");
  const speedVal = document.getElementById("speedVal");
  const jumpSel = document.getElementById("jumpSel");
  const flowSel = document.getElementById("flowSel");
  const edgesChk = document.getElementById("edgesChk");
  const labelsChk = document.getElementById("labelsChk");
  const playBtn = document.getElementById("playBtn");
  const resetBtn = document.getElementById("resetBtn");
  const tVal = document.getElementById("tVal");
  const mathDropdown = document.getElementById("mathDropdown");
  const mathBadge = document.getElementById("mathBadge");
  const mathContent = document.getElementById("mathContent");

  let lastIframeH = 0;
  function syncIframeHeight() {
    try {
      const h = Math.ceil(appRoot.getBoundingClientRect().height) + 4;
      if (window.frameElement && Math.abs(h - lastIframeH) > 2) {
        lastIframeH = h;
        window.frameElement.style.height = h + "px";
        window.frameElement.setAttribute("height", String(h));
      }
    } catch (e) {}
  }

  if (window.ResizeObserver) {
    new ResizeObserver(syncIframeHeight).observe(appRoot);
  }

  if (IS_WELL_MIXED) edgesChk.checked = false;
  stepSlider.max = maxStep;

  let currentStep = Math.min(15, maxStep);
  let selectedIdx = DATA.default_selected;
  let currentZoom = 7.1;
  let playing = false;
  let timer = null;

  document.getElementById("kE").textContent = DATA.n_edges;
  document.getElementById("kEc").textContent = DATA.n_alps + " cross Alps";

  const N_SEG = 24;
  const UNIT = Array.from({ length: N_SEG }, (_, k) => [
    Math.cos((2 * Math.PI * k) / N_SEG),
    Math.sin((2 * Math.PI * k) / N_SEG),
  ]);
  const COLORS = [
    [34, 160, 70, 225],
    [220, 38, 38, 235],
    [37, 99, 235, 225],
  ];
  const NBR_PALETTE = ["#2563eb", "#16a34a", "#d97706", "#9333ea", "#0891b2", "#db2777"];

  function shortLabel(name) {
    let s = name.split(" (")[0];
    if (s.length > 18 && s.includes(" & ")) s = s.split(" & ")[0];
    return s;
  }

  const NODES = DATA.nodes.map((n, idx) => {
    const dlat = n.radius / 111320.0;
    const dlon = n.radius / (111320.0 * Math.cos((n.lat * Math.PI) / 180.0));
    return { ...n, idx, dlat, dlon, short_name: shortLabel(n.name) };
  });

  const SEED_SET = new Set(DATA.seed_idxs || []);

  const sortedAreas = NODES.map(n => n.area_ha).sort((a, b) => a - b);
  const MEDIAN_AREA = sortedAreas.length % 2 === 1
    ? sortedAreas[(sortedAreas.length - 1) / 2]
    : 0.5 * (sortedAreas[sortedAreas.length / 2 - 1] + sortedAreas[sortedAreas.length / 2]);
  const TOTAL_HA = NODES.reduce((acc, n) => acc + n.area_ha, 0);

  const ADJ = NODES.map(() => []);
  DATA.edges.forEach(e => {
    ADJ[e.src_idx].push({ idx: e.dst_idx, dist: e.distance_km, barrier: e.crosses_barrier });
    ADJ[e.dst_idx].push({ idx: e.src_idx, dist: e.distance_km, barrier: e.crosses_barrier });
  });

  // Precompute curved 2D Bezier flow paths and arrowheads for every migration jump
  const FLOW_GEOMS = (DATA.events || []).map(ev => {
    if (ev.src_idx < 0 || ev.src_idx === ev.dst_idx) return null;
    const src = NODES[ev.src_idx];
    const dst = NODES[ev.dst_idx];
    const cosLat = Math.cos(((src.lat + dst.lat) * 0.5 * Math.PI) / 180.0);

    const dx = (dst.lon - src.lon) * cosLat;
    const dy = dst.lat - src.lat;
    const distDeg = Math.hypot(dx, dy);
    if (distDeg < 1e-4) return null;

    const nx = -dy / distDeg;
    const ny = dx / distDeg;
    const bend = (ev.is_noise ? 0.28 : (ev.is_reintro ? 0.22 : 0.16)) * distDeg;
    const cx = (src.lon + dst.lon) * 0.5 + (nx * bend) / cosLat;
    const cy = (src.lat + dst.lat) * 0.5 + ny * bend;

    function bezPt(u) {
      const m = 1 - u;
      return [
        m * m * src.lon + 2 * m * u * cx + u * u * dst.lon,
        m * m * src.lat + 2 * m * u * cy + u * u * dst.lat,
      ];
    }

    const targetRadDeg = (dst.radius + 1400) / 111320.0;
    const uEnd = Math.max(0.55, Math.min(0.95, 1.0 - targetRadDeg / (distDeg * 1.05)));
    const nPts = 18;
    const path = [];
    for (let k = 0; k <= nPts; k++) {
      path.push(bezPt(uEnd * (k / nPts)));
    }

    const tip = bezPt(uEnd);
    const prev = bezPt(Math.max(0, uEnd - 0.04));
    const tx = (tip[0] - prev[0]) * cosLat;
    const ty = tip[1] - prev[1];
    const tLen = Math.hypot(tx, ty) || 1;
    const ux = tx / tLen, uy = ty / tLen;
    const px = -uy, py = ux;

    const headLen = Math.min(0.085, Math.max(0.045, distDeg * 0.08));
    const headW = headLen * 0.52;
    const bx = tip[0] - (ux * headLen) / cosLat;
    const by = tip[1] - uy * headLen;
    const left = [bx + (px * headW) / cosLat, by + py * headW];
    const right = [bx - (px * headW) / cosLat, by - py * headW];

    return {
      step: ev.step,
      src_idx: ev.src_idx,
      dst_idx: ev.dst_idx,
      is_noise: Boolean(ev.is_noise),
      is_reintro: Boolean(ev.is_reintro),
      path,
      arrow: [tip, left, right, tip],
    };
  }).filter(Boolean);

  const ALL_SLICES = DATA.frames.map(frame => {
    const slices = [];
    for (let i = 0; i < NODES.length; i++) {
      const n = NODES[i];
      const sir = frame.sir[i];
      let angle = Math.PI / 2.0;
      for (let c = 0; c < 3; c++) {
        const frac = sir[c];
        if (frac < 0.002) continue;
        let pts;
        if (frac >= 0.998) {
          pts = UNIT.map(([cx, cy]) => [n.lon + n.dlon * cx, n.lat + n.dlat * cy]);
          pts.push(pts[0]);
        } else {
          const span = 2 * Math.PI * frac;
          const steps = Math.max(3, Math.round(N_SEG * frac));
          pts = [[n.lon, n.lat]];
          for (let k = 0; k <= steps; k++) {
            const a = angle - span * (k / steps);
            pts.push([n.lon + n.dlon * Math.cos(a), n.lat + n.dlat * Math.sin(a)]);
          }
          pts.push(pts[0]);
          angle -= span;
        }
        slices.push({ nodeIdx: i, polygon: pts, color: COLORS[c] });
      }
    }
    return slices;
  });

  function tex(expr) {
    if (window.katex) {
      return `<div class="eq">${window.katex.renderToString(expr, { displayMode: true, throwOnError: false })}</div>`;
    }
    return `<div class="eq"><code>${expr}</code></div>`;
  }

  function renderLiveMath(step) {
    const idx = selectedIdx !== null ? selectedIdx : DATA.default_selected;
    const n = NODES[idx];
    mathBadge.textContent = `t = ${step} • ${n.short_name} • ${DATA.mode_name.split(" (")[0]}`;
    if (!mathDropdown.open) return;

    const frame = DATA.frames[step];
    const nextFrame = step < maxStep ? DATA.frames[step + 1] : null;
    const [S, I, R] = frame.sir[idx];
    const nbrs = ADJ[idx];

    let kEff = 0.0;
    let step2Html = "";
    if (IS_WELL_MIXED) {
      const meanI = frame.sir.reduce((acc, v) => acc + v[1], 0) / NODES.length;
      kEff = 4.0 * meanI * PARAMS.severity_weight;
      step2Html =
        tex(String.raw`k_{\text{eff}, i}(t) = 4 \cdot \overline{I}(t) \cdot w_{\text{sev}}`) +
        tex(String.raw`k_{\text{eff}}(${step}) = 4 \times ${meanI.toFixed(4)} \times ${PARAMS.severity_weight.toFixed(2)} = ${kEff.toFixed(4)}`);
    } else {
      const terms = [];
      for (const nb of nbrs) {
        const jI = frame.sir[nb.idx][1];
        if (jI <= 0) continue;
        const df = Math.exp(-PARAMS.distance_decay * nb.dist);
        const bf = nb.barrier ? (1.0 - PARAMS.alpine_barrier_penalty) : 1.0;
        const sev = IS_BOOLEAN
          ? 1.0
          : Math.min(1.0, (jI / Math.max(PARAMS.breakthrough_threshold, 0.01)) * PARAMS.severity_weight) * (2.5 * jI);
        const contrib = df * bf * sev;
        kEff += contrib;
        terms.push(`${NODES[nb.idx].short_name} (${nb.dist.toFixed(0)} km${nb.barrier ? ", Alps" : ""}): ${contrib.toFixed(4)}`);
      }
      const formula2 = IS_BOOLEAN
        ? String.raw`k_{\text{eff}, i}(t) = \sum_{j \in \mathcal{N}(i),\, I_j = 1} e^{-\lambda d_{ij}} \bigl(1 - b \cdot \mathbf{1}_{\text{Alps}}(i,j)\bigr)`
        : String.raw`k_{\text{eff}, i}(t) = \sum_{j \in \mathcal{N}(i),\, I_j > 0} e^{-\lambda d_{ij}} \bigl(1 - b \cdot \mathbf{1}_{\text{Alps}}(i,j)\bigr) \min\!\left(1,\, \frac{I_j}{\theta} w_{\text{sev}}\right) \cdot 2.5\, I_j`;
      const sumNote = terms.length > 0
        ? `Active infected neighbors at t = ${step}: ${terms.join(" + ")}`
        : `No infected graph neighbors of ${n.short_name} at t = ${step}.`;
      step2Html =
        tex(formula2) +
        `<div class="math-note">${sumNote}</div>` +
        tex(String.raw`k_{\text{eff}, i}(${step}) = ${kEff.toFixed(4)}`);
    }

    const pNbr = kEff > 0 ? 1.0 - Math.pow(1.0 - PARAMS.graph_transmission_p, kEff) : 0.0;
    const pJump = 1.0 - (1.0 - pNbr) * (1.0 - PARAMS.random_noise_prob);
    const migDelta = PARAMS.initial_infected_portion * S;
    const step3Html =
      tex(String.raw`p_{\text{nbr}, i}(t) = 1 - (1 - p)^{k_{\text{eff}, i}(t)}, \qquad p_{\text{jump}, i}(t) = 1 - (1 - p_{\text{nbr}, i}(t))(1 - p_{\text{noise}})`) +
      tex(String.raw`p_{\text{nbr}} = 1 - (1 - ${PARAMS.graph_transmission_p.toFixed(2)})^{${kEff.toFixed(4)}} = ${pNbr.toFixed(4)} \;\Rightarrow\; p_{\text{jump}} = ${pJump.toFixed(4)} \; (${(pJump * 100).toFixed(2)}\%)`) +
      (IS_BOOLEAN ? "" : `<div class="math-note">If a migration arrives at t = ${step} (while S &gt; 5%), it adds I₀·S = ${(migDelta * 100).toFixed(2)}% newly infected vines.</div>`);

    let step4Html = "";
    if (IS_BOOLEAN) {
      const qRaw = PARAMS.cluster_recovery_rate * Math.sqrt(MEDIAN_AREA / n.area_ha);
      const qI = Math.min(0.95, Math.max(0.02, qRaw));
      const nextStr = nextFrame
        ? `Actual state transition: (${S.toFixed(0)}, ${I.toFixed(0)}, ${R.toFixed(0)}) → (${nextFrame.sir[idx][0].toFixed(0)}, ${nextFrame.sir[idx][1].toFixed(0)}, ${nextFrame.sir[idx][2].toFixed(0)})`
        : "End of simulation.";
      step4Html =
        tex(String.raw`P(S_i \to I_i) = p_{\text{jump}, i}(t), \qquad P(I_i \to R_i) = q_i = \operatorname{clip}\!\left(\gamma_0 \sqrt{\frac{\tilde{A}}{A_i}},\, 0.02,\, 0.95\right)`) +
        tex(String.raw`q_i = ${PARAMS.cluster_recovery_rate.toFixed(2)} \sqrt{\frac{${MEDIAN_AREA.toFixed(0)}}{${n.area_ha.toFixed(0)}}} = ${qI.toFixed(4)} \; (${(qI * 100).toFixed(1)}\%\text{ / step})`) +
        `<div class="math-note">${nextStr}</div>`;
    } else {
      const betaI = PARAMS.base_beta * PARAMS.vector_density * n.suitability;
      const sizeScale = Math.pow(MEDIAN_AREA / n.area_ha, 0.35);
      const isBreak = I >= PARAMS.breakthrough_threshold;
      const gammaPost = PARAMS.cluster_recovery_rate * sizeScale;
      const gammaNow = gammaPost * (isBreak ? 1.0 : 0.15);
      const r0Post = betaI / Math.max(gammaPost, 1e-6);
      const pTakeoff = r0Post > 1.0 ? 1.0 - 1.0 / r0Post : 0.0;

      const dt = 0.5;
      const dS = -betaI * S * I;
      const dI = betaI * S * I - gammaNow * I;
      const dR = gammaNow * I;
      let s1 = Math.max(0, S + dS * dt);
      let i1 = Math.max(0, I + dI * dt);
      let r1 = Math.min(1, R + dR * dt);
      const tot = s1 + i1 + r1 || 1;
      s1 /= tot; i1 /= tot; r1 /= tot;

      let stepNote = "";
      if (I === 0) {
        stepNote = `At t = ${step}, I = 0 so SIR is dormant (awaiting introduction with probability ${(pJump * 100).toFixed(2)}%).`;
      } else if (nextFrame) {
        const [nS, nI, nR] = nextFrame.sir[idx];
        stepNote = `Euler step (dt = 0.5, ${isBreak ? "post-breakthrough" : "pre-breakthrough"}): (${S.toFixed(3)}, ${I.toFixed(3)}, ${R.toFixed(3)}) → (${s1.toFixed(3)}, ${i1.toFixed(3)}, ${r1.toFixed(3)}) | Simulated t+1: (${nS.toFixed(3)}, ${nI.toFixed(3)}, ${nR.toFixed(3)})`;
      } else {
        stepNote = `Final step t = ${step}: (S, I, R) = (${S.toFixed(3)}, ${I.toFixed(3)}, ${R.toFixed(3)}).`;
      }

      step4Html =
        tex(String.raw`\beta_i = \beta_0 \cdot v \cdot s_i = ${PARAMS.base_beta.toFixed(2)} \times ${PARAMS.vector_density.toFixed(2)} \times ${n.suitability.toFixed(2)} = ${betaI.toFixed(4)}`) +
        tex(String.raw`\gamma_i(I_i) = \gamma_0 \left(\frac{\tilde{A}}{A_i}\right)^{0.35} \cdot ${isBreak ? "1.0" : "0.15"} = ${PARAMS.cluster_recovery_rate.toFixed(2)} \left(\frac{${MEDIAN_AREA.toFixed(0)}}{${n.area_ha.toFixed(0)}}\right)^{0.35} \cdot ${isBreak ? "1.0" : "0.15"} = ${gammaNow.toFixed(4)}`) +
        tex(String.raw`S_{t+1} = S_t - \beta_i S_t I_t \Delta t, \quad I_{t+1} = I_t + (\beta_i S_t I_t - \gamma_i I_t)\Delta t, \quad R_{t+1} = R_t + \gamma_i I_t \Delta t`) +
        `<div class="math-note">${stepNote}</div>` +
        tex(String.raw`R_{0,i} = \frac{\beta_i}{\gamma_{i,\text{post}}} = \frac{${betaI.toFixed(3)}}{${gammaPost.toFixed(3)}} = ${r0Post.toFixed(2)}, \qquad P(\text{takeoff}) = 1 - \frac{1}{R_{0,i}} = ${(pTakeoff * 100).toFixed(1)}\%`);
    }

    const step5Html =
      tex(String.raw`H(t) = \sum_{i=1}^{N} S_i(t) A_i, \qquad I_{\text{tot}}(t) = \sum_{i=1}^{N} I_i(t) A_i, \qquad R_{\text{tot}}(t) = \sum_{i=1}^{N} R_i(t) A_i`) +
      tex(String.raw`H(${step}) = ${frame.h_ha.toLocaleString()}\text{ ha}, \quad I_{\text{tot}}(${step}) = ${frame.i_ha.toLocaleString()}\text{ ha}, \quad R_{\text{tot}}(${step}) = ${frame.r_ha.toLocaleString()}\text{ ha} \quad (\text{Total} = ${Math.round(TOTAL_HA).toLocaleString()}\text{ ha})`);

    mathContent.innerHTML = `
      <div class="math-step">
        <h4>1. Spatial Contact Graph</h4>
        ${tex(String.raw`d_{ij} = 2 R_\oplus \arcsin\!\left(\sqrt{\sin^2\!\frac{\Delta\phi}{2} + \cos\phi_i \cos\phi_j \sin^2\!\frac{\Delta\lambda}{2}}\right), \qquad (i,j) \in E \iff d_{ij} \le ${PARAMS.max_connection_km.toFixed(0)}\text{ km}`)}
        <div class="math-note">${DATA.n_edges} edges across ${NODES.length} clusters (${DATA.n_alps} cross Alps). <b>${n.name}</b> has <b>${nbrs.length}</b> direct neighbor(s).</div>
      </div>
      <div class="math-step">
        <h4>2. Effective Neighbor Pressure — ${n.name} at t = ${step}</h4>
        ${step2Html}
      </div>
      <div class="math-step">
        <h4>3. Between-Cluster Spread &amp; Long-Range Noise (T5)</h4>
        ${step3Html}
      </div>
      <div class="math-step">
        <h4>4. Within-Cluster Update — ${n.name} (A = ${n.area_ha} ha, median = ${MEDIAN_AREA.toFixed(0)} ha)</h4>
        ${step4Html}
      </div>
      <div class="math-step">
        <h4>5. National Area Aggregation at t = ${step}</h4>
        ${step5Html}
      </div>
    `;
    syncIframeHeight();
  }

  function lonLatToPixel(lon, lat, zoom) {
    const scale = 256 * Math.pow(2, zoom);
    const x = ((lon + 180) / 360) * scale;
    const sinLat = Math.sin((lat * Math.PI) / 180);
    const y = (0.5 - Math.log((1 + sinLat) / (1 - sinLat)) / (4 * Math.PI)) * scale;
    return [x, y];
  }

  function pixelToLonLat(x, y, zoom) {
    const scale = 256 * Math.pow(2, zoom);
    const lon = (x / scale) * 360 - 180;
    const n = Math.PI - (2 * Math.PI * y) / scale;
    const lat = (180 / Math.PI) * Math.atan(0.5 * (Math.exp(n) - Math.exp(-n)));
    return [lon, lat];
  }

  function computeLabelData(zoom, selIdx) {
    const circles = NODES.map(n => {
      const [px, py] = lonLatToPixel(n.lon, n.lat, zoom);
      const mpp = (156543.03392 * Math.cos((n.lat * Math.PI) / 180)) / Math.pow(2, zoom);
      return { px, py, rPx: n.radius / mpp };
    });

    const order = NODES.map(n => n.idx).sort((a, b) => {
      if (a === selIdx) return -1;
      if (b === selIdx) return 1;
      return NODES[b].area_ha - NODES[a].area_ha;
    });

    const placedBoxes = [];
    const texts = [];
    const lines = [];
    const labelH = 16;
    const pad = 3;

    function boxOverlaps(box) {
      for (const b of placedBoxes) {
        if (!(box.x2 + pad < b.x1 || box.x1 - pad > b.x2 || box.y2 + pad < b.y1 || box.y1 - pad > b.y2)) {
          return true;
        }
      }
      for (const c of circles) {
        const nx = Math.max(box.x1, Math.min(c.px, box.x2));
        const ny = Math.max(box.y1, Math.min(c.py, box.y2));
        const dx = c.px - nx, dy = c.py - ny;
        if (dx * dx + dy * dy < (c.rPx + 2) * (c.rPx + 2)) {
          return true;
        }
      }
      return false;
    }

    for (const i of order) {
      const n = NODES[i];
      const { px, py, rPx } = circles[i];
      const w = n.short_name.length * 6.4 + 10;
      const gap = 10;

      const candidates = [
        [px, py - rPx - gap - labelH / 2],
        [px, py + rPx + gap + labelH / 2],
        [px + rPx + gap + w / 2, py],
        [px - rPx - gap - w / 2, py],
        [px + rPx * 0.75 + gap + w / 2, py - rPx * 0.75 - labelH / 2],
        [px - rPx * 0.75 - gap - w / 2, py - rPx * 0.75 - labelH / 2],
        [px + rPx * 0.75 + gap + w / 2, py + rPx * 0.75 + labelH / 2],
        [px - rPx * 0.75 - gap - w / 2, py + rPx * 0.75 + labelH / 2],
      ];

      let chosen = null;
      for (const [lx, ly] of candidates) {
        const box = { x1: lx - w / 2, y1: ly - labelH / 2, x2: lx + w / 2, y2: ly + labelH / 2 };
        if (!boxOverlaps(box)) {
          chosen = { lx, ly, box };
          break;
        }
      }

      if (!chosen && i === selIdx) {
        const [lx, ly] = candidates[0];
        chosen = { lx, ly, box: { x1: lx - w / 2, y1: ly - labelH / 2, x2: lx + w / 2, y2: ly + labelH / 2 } };
      }
      if (!chosen) continue;

      placedBoxes.push(chosen.box);
      const [labelLon, labelLat] = pixelToLonLat(chosen.lx, chosen.ly, zoom);

      const vx = chosen.lx - px, vy = chosen.ly - py;
      const dist = Math.hypot(vx, vy) || 1;
      const [startLon, startLat] = pixelToLonLat(px + (vx / dist) * (rPx + 1.5), py + (vy / dist) * (rPx + 1.5), zoom);

      lines.push({ src: [startLon, startLat], dst: [labelLon, labelLat], selected: i === selIdx });
      texts.push({ nodeIdx: i, lon: labelLon, lat: labelLat, text: n.short_name, selected: i === selIdx });
    }

    return { texts, lines };
  }

  let labelLineLayer = null;
  let labelTextLayer = null;

  function updateLabelLayers() {
    const ld = computeLabelData(currentZoom, selectedIdx);
    labelLineLayer = new deck.LineLayer({
      id: "label_lines",
      data: ld.lines,
      getSourcePosition: d => d.src,
      getTargetPosition: d => d.dst,
      getColor: d => (d.selected ? [217, 119, 6, 230] : [71, 85, 105, 165]),
      getWidth: d => (d.selected ? 2 : 1.2),
      widthUnits: "pixels",
      pickable: false,
    });
    labelTextLayer = new deck.TextLayer({
      id: "cluster_labels",
      data: ld.texts,
      getPosition: d => [d.lon, d.lat],
      getText: d => d.text,
      getSize: 11,
      sizeUnits: "pixels",
      getColor: d => (d.selected ? [146, 64, 14, 255] : [15, 23, 42, 240]),
      fontFamily: "-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif",
      fontWeight: 600,
      characterSet: "auto",
      background: true,
      getBackgroundColor: d => (d.selected ? [254, 249, 195, 245] : [255, 255, 255, 225]),
      getBorderColor: d => (d.selected ? [245, 158, 11, 255] : [203, 213, 225, 220]),
      getBorderWidth: 1,
      backgroundPadding: [4, 2, 4, 2],
      getTextAnchor: "middle",
      getAlignmentBaseline: "center",
      pickable: true,
      onClick: info => {
        if (info.object) {
          selectedIdx = info.object.nodeIdx;
          updateLabelLayers();
          renderFrame(currentStep);
        }
      },
    });
  }

  const STEPS = DATA.frames.map(f => f.t);
  const NAT_H = DATA.frames.map(f => f.h_ha);
  const NAT_I = DATA.frames.map(f => f.i_ha);
  const NAT_R = DATA.frames.map(f => f.r_ha);
  const NAT_CUM = DATA.frames.map(f => f.cum_ha);
  const NAT_REF = DATA.frames.map(f => f.ref_cum_ha);
  const MAX_HA = Math.max(100, ...NAT_H, ...NAT_I, ...NAT_R, ...NAT_CUM, ...NAT_REF);

  function getStatus(I, R) {
    if (I >= DATA.breakthrough) return "Infected (Breakthrough)";
    if (I >= 0.01) return "Infected (Early)";
    if (R >= 0.50) return "Recovered (Uprooted)";
    return "Healthy";
  }

  function renderLineChart(containerId, series, yMax, yFmt, curT, hLine = null) {
    const W = 520, H = 200;
    const padL = 48, padR = 12, padT = 18, padB = 28;
    const pw = W - padL - padR, ph = H - padT - padB;
    const xMap = t => padL + (maxStep > 0 ? (t / maxStep) * pw : 0);
    const yMap = v => padT + ph - (Math.max(0, Math.min(yMax, v)) / yMax) * ph;

    let svg = `<svg viewBox="0 0 ${W} ${H}">`;
    for (let k = 0; k <= 4; k++) {
      const val = (yMax * k) / 4;
      const y = yMap(val);
      svg += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#f1f5f9" stroke-width="1"/>`;
      svg += `<text x="${padL - 6}" y="${y + 3}" text-anchor="end" font-size="10" fill="#64748b">${yFmt(val)}</text>`;
    }
    for (let k = 0; k <= 5; k++) {
      const t = Math.round((maxStep * k) / 5);
      const x = xMap(t);
      svg += `<text x="${x}" y="${H - 8}" text-anchor="middle" font-size="10" fill="#64748b">${t}</text>`;
    }
    svg += `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + ph}" stroke="#cbd5e1" stroke-width="1"/>`;
    svg += `<line x1="${padL}" y1="${padT + ph}" x2="${W - padR}" y2="${padT + ph}" stroke="#cbd5e1" stroke-width="1"/>`;

    if (hLine !== null) {
      const hy = yMap(hLine);
      svg += `<line x1="${padL}" y1="${hy}" x2="${W - padR}" y2="${hy}" stroke="#dc2626" stroke-width="1" stroke-dasharray="3,3" opacity="0.6"/>`;
    }

    series.forEach(s => {
      const pts = s.values.map((v, i) => `${xMap(STEPS[i]).toFixed(1)},${yMap(v).toFixed(1)}`).join(" ");
      const dash = s.dash ? ` stroke-dasharray="${s.dash}"` : "";
      svg += `<polyline fill="none" stroke="${s.color}" stroke-width="${s.width || 2}"${dash} opacity="${s.opacity || 1}" points="${pts}"/>`;
    });

    const cx = xMap(curT);
    svg += `<line x1="${cx}" y1="${padT}" x2="${cx}" y2="${padT + ph}" stroke="#0f172a" stroke-width="1.3" stroke-dasharray="4,3" opacity="0.55"/>`;

    let lx = padL + 4;
    series.slice(0, 5).forEach(s => {
      const shortLbl = s.label.length > 22 ? s.label.slice(0, 21) + "…" : s.label;
      svg += `<line x1="${lx}" y1="9" x2="${lx + 12}" y2="9" stroke="${s.color}" stroke-width="2.2"${s.dash ? ` stroke-dasharray="${s.dash}"` : ""}/>`;
      svg += `<text x="${lx + 15}" y="12" font-size="10" fill="#334155">${shortLbl}</text>`;
      lx += 15 + shortLbl.length * 5.6 + 10;
    });

    svg += `</svg>`;
    document.getElementById(containerId).innerHTML = svg;
  }

  function renderClusterPanel(step) {
    const panel = document.getElementById("clusterPanel");
    if (selectedIdx === null) {
      panel.innerHTML = `<div class="hint">Click any vineyard pie-chart or label on the map to inspect its SIR curve, local R0, and connected neighbors.</div>`;
      syncIframeHeight();
      return;
    }

    const n = NODES[selectedIdx];
    const [S, I, R] = DATA.frames[step].sir[selectedIdx];
    const status = getStatus(I, R);
    const nbrs = ADJ[selectedIdx];

    const incoming = (DATA.events || []).filter(e => e.dst_idx === selectedIdx && e.step <= step);
    const firstEv = incoming.find(e => !e.is_reintro);
    const reintros = incoming.filter(e => e.is_reintro);

    let originText = "Not yet infected at t = " + step;
    if (SEED_SET.has(selectedIdx)) {
      originText = "Starting outbreak seed (t = 0)";
    } else if (firstEv) {
      const via = firstEv.is_noise ? "long-range jump" : "local spread";
      const fromName = firstEv.src_idx >= 0 ? NODES[firstEv.src_idx].name : "external introduction";
      originText = `First infected at t = ${firstEv.step} from ${fromName} (${via})`;
    }
    if (reintros.length > 0) {
      const last = reintros[reintros.length - 1];
      const lastFrom = last.src_idx >= 0 ? NODES[last.src_idx].short_name : "external";
      originText += ` • +${reintros.length} migration(s) while infected (last at t = ${last.step} from ${lastFrom})`;
    }

    let nbrTableHtml = `<div class="math-note">No direct graph neighbors at the current max edge distance.</div>`;
    if (nbrs.length > 0) {
      const rows = nbrs.map(nb => {
        const mn = NODES[nb.idx];
        const [, nI, nR] = DATA.frames[step].sir[nb.idx];
        return `<tr>
          <td><b>${mn.name}</b> (${mn.canton})</td>
          <td>${nb.dist.toFixed(1)} km</td>
          <td>${nb.barrier ? "Yes" : "No"}</td>
          <td>${getStatus(nI, nR)}</td>
          <td>${(nI * 100).toFixed(1)}%</td>
        </tr>`;
      }).join("");
      nbrTableHtml = `<table>
        <thead><tr><th>Neighbor</th><th>Distance</th><th>Crosses Alps</th><th>Status (t=${step})</th><th>Infected (t=${step})</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>`;
    }

    panel.innerHTML = `
      <div class="panel">
        <div class="panel-header">
          <h3 class="panel-title">Cluster Details: ${n.name} (${n.canton})</h3>
          <button id="closePanelBtn" class="btn small">Close</button>
        </div>
        <div class="origin-tag"><b>Migration history:</b> ${originText}</div>
        <div class="kpis-5">
          <div class="kpi"><div class="kpi-label">Status</div><div class="kpi-val" style="font-size:15px">${status}</div><div class="kpi-sub">t = ${step}</div></div>
          <div class="kpi"><div class="kpi-label">Healthy (S)</div><div class="kpi-val">${(S * 100).toFixed(1)}%</div><div class="kpi-sub">${Math.round(S * n.area_ha)} ha</div></div>
          <div class="kpi"><div class="kpi-label">Infected (I)</div><div class="kpi-val">${(I * 100).toFixed(1)}%</div><div class="kpi-sub">${Math.round(I * n.area_ha)} ha</div></div>
          <div class="kpi"><div class="kpi-label">Recovered (R)</div><div class="kpi-val">${(R * 100).toFixed(1)}%</div><div class="kpi-sub">${Math.round(R * n.area_ha)} ha</div></div>
          <div class="kpi"><div class="kpi-label">Local R0</div><div class="kpi-val">${n.local_r0.toFixed(2)}</div><div class="kpi-sub">${n.area_ha} ha | suit. ${n.suitability}</div></div>
        </div>
        <div class="grid-2" style="margin-bottom:0">
          <div class="chart-box">
            <div class="chart-title">SIR dynamics — ${n.name}</div>
            <div id="clusterSirChart"></div>
          </div>
          <div class="chart-box">
            <div class="chart-title">Selected cluster vs. graph neighbors (I)</div>
            <div id="clusterNbrChart"></div>
          </div>
        </div>
        ${nbrTableHtml}
      </div>
    `;

    document.getElementById("closePanelBtn").addEventListener("click", () => {
      selectedIdx = null;
      updateLabelLayers();
      renderFrame(currentStep);
    });

    const cS = DATA.frames.map(f => f.sir[selectedIdx][0]);
    const cI = DATA.frames.map(f => f.sir[selectedIdx][1]);
    const cR = DATA.frames.map(f => f.sir[selectedIdx][2]);

    renderLineChart("clusterSirChart", [
      { label: "Healthy (S)", values: cS, color: "#22a046" },
      { label: "Infected (I)", values: cI, color: "#dc2626" },
      { label: "Recovered (R)", values: cR, color: "#2563eb" },
    ], 1.0, v => Math.round(v * 100) + "%", step, DATA.breakthrough);

    const nbrSeries = [{ label: n.short_name, values: cI, color: "#dc2626", width: 2.5 }];
    nbrs.slice(0, 4).forEach((nb, k) => {
      nbrSeries.push({
        label: NODES[nb.idx].short_name,
        values: DATA.frames.map(f => f.sir[nb.idx][1]),
        color: NBR_PALETTE[k % NBR_PALETTE.length],
        width: 1.5,
        dash: nb.barrier ? "4,3" : null,
        opacity: 0.85,
      });
    });
    renderLineChart("clusterNbrChart", nbrSeries, 1.0, v => Math.round(v * 100) + "%", step);
    syncIframeHeight();
  }

  const borderLayer = (SHOW_BORDER && BORDER_GEOJSON)
    ? new deck.GeoJsonLayer({
        id: "ch_border",
        data: BORDER_GEOJSON,
        filled: false,
        stroked: true,
        getLineColor: [51, 65, 85, 210],
        getLineWidth: 2,
        lineWidthUnits: "pixels",
        pickable: false,
      })
    : null;

  const edgeLayer = DATA.edges.length > 0
    ? new deck.LineLayer({
        id: "edges",
        data: DATA.edges,
        getSourcePosition: d => [d.lon1, d.lat1],
        getTargetPosition: d => [d.lon2, d.lat2],
        getColor: d => d.edge_color,
        getWidth: d => d.edge_width,
        pickable: false,
      })
    : null;

  const baseRingsLayer = new deck.ScatterplotLayer({
    id: "base_rings",
    data: NODES,
    getPosition: d => [d.lon, d.lat],
    getRadius: d => d.radius,
    filled: false,
    stroked: true,
    getLineColor: [25, 25, 25, 190],
    getLineWidth: 450,
    lineWidthUnits: "meters",
    lineWidthMinPixels: 1.5,
    lineWidthMaxPixels: 2,
    pickable: false,
  });

  function buildFlowLayers(step) {
    const mode = flowSel.value;
    if (mode === "off" || FLOW_GEOMS.length === 0) return [];

    const fadeWindow = 10;
    const active = [];
    for (const fg of FLOW_GEOMS) {
      const age = step - fg.step;
      if (age < 0) continue;
      if (mode === "live" && age > fadeWindow) continue;
      if (mode === "tree" && fg.is_reintro) continue;

      let alpha, width;
      if (mode === "live") {
        const fade = Math.max(0.18, 1.0 - age / (fadeWindow + 1));
        alpha = Math.round((fg.is_reintro ? 215 : 245) * fade);
        width = age <= 2 ? (fg.is_reintro ? 3.0 : 3.8) : (fg.is_reintro ? 2.1 : 2.6);
      } else {
        alpha = age <= 3 ? 235 : (fg.is_reintro ? 95 : 155);
        width = age <= 3 ? 3.2 : (fg.is_reintro ? 1.8 : 2.2);
      }

      const rgb = fg.is_noise
        ? [147, 51, 234]
        : (fg.is_reintro ? [245, 158, 11] : [220, 38, 38]);

      active.push({
        path: fg.path,
        arrow: fg.arrow,
        color: [rgb[0], rgb[1], rgb[2], alpha],
        width,
      });
    }

    if (active.length === 0) return [];

    return [
      new deck.PathLayer({
        id: "flow_paths",
        data: active,
        getPath: d => d.path,
        getColor: d => d.color,
        getWidth: d => d.width,
        widthUnits: "pixels",
        capRounded: true,
        jointRounded: true,
        pickable: false,
      }),
      new deck.PolygonLayer({
        id: "flow_arrows",
        data: active,
        getPolygon: d => d.arrow,
        getFillColor: d => d.color,
        filled: true,
        stroked: false,
        pickable: false,
      }),
    ];
  }

  function buildLayers(step) {
    const layers = [];
    if (borderLayer) layers.push(borderLayer);
    if (edgesChk.checked && !IS_WELL_MIXED && edgeLayer) layers.push(edgeLayer);

    layers.push(new deck.PolygonLayer({
      id: "pie_slices",
      data: ALL_SLICES[step],
      getPolygon: d => d.polygon,
      getFillColor: d => d.color,
      filled: true,
      stroked: false,
      pickable: true,
      autoHighlight: false,
      onClick: info => {
        if (info.object) {
          selectedIdx = info.object.nodeIdx;
          updateLabelLayers();
          renderFrame(currentStep);
        }
      },
    }));

    layers.push(baseRingsLayer);

    if (selectedIdx !== null) {
      layers.push(new deck.ScatterplotLayer({
        id: "selected_ring",
        data: [NODES[selectedIdx]],
        getPosition: d => [d.lon, d.lat],
        getRadius: d => d.radius,
        filled: false,
        stroked: true,
        getLineColor: [245, 180, 0, 255],
        getLineWidth: 1600,
        lineWidthUnits: "meters",
        lineWidthMinPixels: 4,
        lineWidthMaxPixels: 5,
        pickable: false,
      }));
    }

    const flowLayers = buildFlowLayers(step);
    for (const fl of flowLayers) layers.push(fl);

    if (labelsChk.checked && labelLineLayer && labelTextLayer) {
      layers.push(labelLineLayer);
      layers.push(labelTextLayer);
    }

    return layers;
  }

  updateLabelLayers();

  const deckgl = new deck.DeckGL({
    container: "map",
    map: maplibregl,
    mapStyle: "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
    initialViewState: { latitude: 46.80, longitude: 8.00, zoom: currentZoom, pitch: 0, bearing: 0 },
    controller: true,
    layers: buildLayers(currentStep),
    getCursor: ({ isHovering }) => (isHovering ? "pointer" : "grab"),
    onViewStateChange: ({ viewState }) => {
      if (Math.abs(viewState.zoom - currentZoom) >= 0.15) {
        currentZoom = viewState.zoom;
        updateLabelLayers();
        deckgl.setProps({ layers: buildLayers(currentStep) });
      }
    },
    getTooltip: ({ object }) => {
      if (!object || object.nodeIdx === undefined) return null;
      const n = NODES[object.nodeIdx];
      const [S, I, R] = DATA.frames[currentStep].sir[object.nodeIdx];
      return {
        html: `<b>${n.name} (${n.canton})</b><br/>` +
              `${n.area_ha} ha (${n.n_plants.toLocaleString()} vines)<br/>` +
              `${getStatus(I, R)}<br/>` +
              `S: ${(S * 100).toFixed(1)}% | I: ${(I * 100).toFixed(1)}% | R: ${(R * 100).toFixed(1)}%<br/>` +
              `<i>Click to inspect</i>`,
        style: { backgroundColor: "#1e293b", color: "white", fontSize: "12px" },
      };
    },
  });

  function renderFrame(step) {
    currentStep = step;
    const f = DATA.frames[step];
    tVal.textContent = step;
    stepSlider.value = step;

    document.getElementById("kH").textContent = f.h_ha.toLocaleString() + " ha";
    document.getElementById("kHc").textContent = f.h_c + " clusters";
    document.getElementById("kI").textContent = f.i_ha.toLocaleString() + " ha";
    document.getElementById("kIc").textContent = f.i_c + " clusters";
    document.getElementById("kR").textContent = f.r_ha.toLocaleString() + " ha";
    document.getElementById("kRc").textContent = f.r_c + " clusters";

    deckgl.setProps({ layers: buildLayers(step) });
    renderClusterPanel(step);
    renderLiveMath(step);

    renderLineChart("natSirChart", [
      { label: "Healthy (S)", values: NAT_H, color: "#22a046" },
      { label: "Infected (I)", values: NAT_I, color: "#dc2626" },
      { label: "Recovered (R)", values: NAT_R, color: "#2563eb" },
    ], MAX_HA, v => Math.round(v).toLocaleString(), step);

    renderLineChart("natRefChart", [
      { label: DATA.mode_name.split(" (")[0], values: NAT_CUM, color: "#dc2626" },
      { label: "Well-mixed ref", values: NAT_REF, color: "#64748b", dash: "5,4" },
    ], MAX_HA, v => Math.round(v).toLocaleString(), step);

    syncIframeHeight();
  }

  function startLoop() {
    clearInterval(timer);
    const delayMs = Math.max(50, Math.round(parseFloat(speedSlider.value) * 1000));
    timer = setInterval(() => {
      const jump = parseInt(jumpSel.value, 10);
      if (currentStep >= maxStep) {
        playing = false;
        playBtn.textContent = "▶ Play";
        clearInterval(timer);
        return;
      }
      renderFrame(Math.min(maxStep, currentStep + jump));
    }, delayMs);
  }

  playBtn.addEventListener("click", () => {
    playing = !playing;
    if (playing) {
      if (currentStep >= maxStep) renderFrame(0);
      playBtn.textContent = "⏸ Pause";
      startLoop();
    } else {
      playBtn.textContent = "▶ Play";
      clearInterval(timer);
    }
  });

  resetBtn.addEventListener("click", () => {
    playing = false;
    playBtn.textContent = "▶ Play";
    clearInterval(timer);
    renderFrame(0);
  });

  stepSlider.addEventListener("input", e => {
    renderFrame(parseInt(e.target.value, 10));
  });

  speedSlider.addEventListener("input", e => {
    speedVal.textContent = parseFloat(e.target.value).toFixed(2) + "s";
    if (playing) startLoop();
  });

  flowSel.addEventListener("change", () => {
    deckgl.setProps({ layers: buildLayers(currentStep) });
  });

  edgesChk.addEventListener("change", () => {
    deckgl.setProps({ layers: buildLayers(currentStep) });
  });

  labelsChk.addEventListener("change", () => {
    deckgl.setProps({ layers: buildLayers(currentStep) });
  });

  mathDropdown.addEventListener("toggle", () => {
    if (mathDropdown.open) renderLiveMath(currentStep);
    requestAnimationFrame(syncIframeHeight);
  });

  renderFrame(currentStep);
  window.addEventListener("load", syncIframeHeight);
</script>
</body>
</html>
"""


# --- Sidebar parameters ---

with st.sidebar:
    st.header("Parameters")

    all_names = df_vineyards["name"].tolist()
    default_seed = ["Sottoceneri (Lugano/Mendrisio)"] if "Sottoceneri (Lugano/Mendrisio)" in all_names else [all_names[0]]
    seed_names = st.multiselect("Starting outbreaks (t = 0)", all_names, default=default_seed)
    seed_ids = df_vineyards[df_vineyards["name"].isin(seed_names)]["id"].tolist()

    with st.expander("Advanced parameters", expanded=False):
        st.caption("Model setup")
        n_steps = st.slider("Time steps", 10, 500, 250, 5)
        model_mode = st.selectbox(
            "Model mode",
            ["Two-Level (Cluster SIR + Graph)", "Boolean Graph (Prof. Simplified)", "Well-Mixed Reference (T5)"],
        )
        random_seed = st.number_input("Random seed", 0, 9999, 42, 1)

        st.divider()
        st.caption("Within-cluster (vineyard)")
        initial_infected_portion = st.slider("Initial infected fraction (I0)", 0.01, 0.50, step=0.01, key="initial_infected_portion")
        plants_per_ha = st.slider("Vines per hectare", 2000, 10000, step=500, key="plants_per_ha")
        vector_density = st.slider("Carrier vector density", 0.10, 3.00, step=0.05, key="vector_density")
        base_beta = st.slider("Base transmission (beta)", 0.05, 1.50, step=0.05, key="base_beta")
        breakthrough_threshold = st.slider("Breakthrough threshold", 0.02, 0.50, step=0.02, key="breakthrough_threshold")
        cluster_recovery_rate = st.slider("Recovery / uprooting rate (gamma)", 0.02, 0.80, step=0.02, key="cluster_recovery_rate")

        st.divider()
        st.caption("Between-cluster (graph)")
        max_connection_km = st.slider("Max edge distance (km)", 20.0, 200.0, step=5.0, key="max_connection_km")
        distance_decay = st.slider("Distance penalty (/km)", 0.000, 0.080, step=0.002, format="%.3f", key="distance_decay")
        alpine_barrier_penalty = st.slider("Alpine barrier penalty", 0.00, 1.00, step=0.05, key="alpine_barrier_penalty")
        graph_transmission_p = st.slider("Edge transmission prob (p)", 0.02, 0.90, step=0.02, key="graph_transmission_p")
        severity_weight = st.slider("Severity scaling", 0.20, 3.00, step=0.10, key="severity_weight")
        random_noise_prob = st.slider("Long-range random jump", 0.000, 0.050, step=0.001, format="%.3f", key="random_noise_prob")

        st.divider()
        st.button("Adapt parameters to data", on_click=reset_to_data, use_container_width=True, type="primary")
        show_ch_border = st.checkbox("Show Switzerland border", value=True)

active_params = {
    "vector_density": vector_density,
    "base_beta": base_beta,
    "plants_per_ha": plants_per_ha,
    "initial_infected_portion": initial_infected_portion,
    "breakthrough_threshold": breakthrough_threshold,
    "cluster_recovery_rate": cluster_recovery_rate,
    "max_connection_km": max_connection_km,
    "distance_decay": distance_decay,
    "alpine_barrier_penalty": alpine_barrier_penalty,
    "graph_transmission_p": graph_transmission_p,
    "severity_weight": severity_weight,
    "random_noise_prob": random_noise_prob,
}

# --- Precompute simulation once per parameter change ---

swiss_border = load_swiss_border()
border_json = json.dumps(swiss_border)

edges_df = cached_graph(df_vineyards, max_connection_km)
history_df, summary_df, sim_events = cached_sim(
    df_vineyards, edges_df, active_params, seed_ids, model_mode, n_steps, int(random_seed)
)
_, ref_summary_df, _ = cached_sim(
    df_vineyards, edges_df, active_params, seed_ids, "Well-Mixed Reference (T5)", n_steps, int(random_seed)
)
player_json = cached_player_json(
    df_vineyards, edges_df, history_df, summary_df, ref_summary_df, sim_events, active_params, model_mode, seed_ids
)

tab_sim, tab_data, tab_t2 = st.tabs(["Simulation Map", "Data & Calibration", "Cluster Stochasticity (T2)"])

# --- Tab 1: Unified smooth map, playback, click-to-inspect, and live math ---

with tab_sim:
    html_code = (
        PLAYER_TEMPLATE
        .replace("__PAYLOAD__", player_json)
        .replace("__PARAMS__", json.dumps(active_params))
        .replace("__BORDER_GEOJSON__", border_json)
        .replace("__SHOW_BORDER__", "true" if show_ch_border else "false")
    )
    components.html(html_code, height=1300, scrolling=False)

# --- Tab 2: Empirical data and CSV upload ---

with tab_data:
    st.caption("Sources: BLW (Das Weinjahr 2025) & Agroscope/BLW Flavescence dorée surveillance.")

    c_up, c_dl = st.columns(2)
    with c_up:
        uploaded = st.file_uploader("Upload custom CSV", type=["csv"])
        if uploaded is not None:
            custom_df = pd.read_csv(uploaded)
            req = {"id", "name", "canton", "lat", "lon", "area_ha", "topo_zone", "fd_status", "vector_suitability"}
            if req.issubset(custom_df.columns):
                st.session_state["vineyard_df"] = custom_df
                st.success("Loaded CSV. Open 'Advanced parameters' in the sidebar and click 'Adapt parameters to data'.")
            else:
                st.error(f"Missing columns: {sorted(req - set(custom_df.columns))}")

    with c_dl:
        st.download_button(
            "Download Swiss dataset (CSV)",
            data=df_vineyards.to_csv(index=False).encode("utf-8"),
            file_name="swiss_vineyards_fd.csv",
            mime="text/csv",
        )

    raw_df = df_vineyards.copy()
    def raw_color(s):
        if "FD Confirmed" in s:
            return [220, 38, 38, 220]
        if "Vector" in s:
            return [245, 158, 11, 220]
        return [34, 160, 70, 210]

    raw_df["color"] = raw_df["fd_status"].astype(str).apply(raw_color)
    raw_df["radius"] = raw_df["area_ha"].apply(lambda a: int(3000 + 160 * np.sqrt(a)))

    data_layers = []
    if show_ch_border:
        data_layers.append(pdk.Layer(
            "GeoJsonLayer",
            data=swiss_border,
            filled=False,
            stroked=True,
            get_line_color=[51, 65, 85, 210],
            get_line_width=1000,
            line_width_min_pixels=1.5,
            line_width_max_pixels=2.5,
            pickable=False,
        ))
    data_layers.append(pdk.Layer(
        "ScatterplotLayer",
        data=raw_df,
        get_position="[lon, lat]",
        get_fill_color="color",
        get_radius="radius",
        stroked=True,
        get_line_color=[30, 30, 30, 180],
        get_line_width=450,
        line_width_min_pixels=1,
        line_width_max_pixels=2,
        pickable=True,
    ))

    st.pydeck_chart(pdk.Deck(
        map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
        initial_view_state=pdk.ViewState(latitude=46.80, longitude=8.00, zoom=7.0),
        layers=data_layers,
        tooltip={"html": "<b>{name} ({canton})</b><br/>{area_ha} ha<br/>{fd_status}"},
    ))
    st.caption("Red = FD confirmed | Orange = Vector present | Green = Surveillance")

    st.subheader("Calibration from data")
    for note in cal_notes:
        st.markdown(f"- {note}")

    st.dataframe(df_vineyards, use_container_width=True, hide_index=True)

# --- Tab 3: Within-cluster Gillespie takeoff (T2) ---

with tab_t2:
    chosen = st.selectbox("Cluster to inspect", all_names)
    row = df_vineyards[df_vineyards["name"] == chosen].iloc[0]

    beta_loc = base_beta * vector_density * float(row["vector_suitability"])
    gamma_loc = cluster_recovery_rate
    r0_loc = beta_loc / max(gamma_loc, 1e-6)
    p_takeoff = max(0.0, 1.0 - 1.0 / r0_loc) if r0_loc > 1.0 else 0.0

    m1, m2, m3 = st.columns(3)
    m1.metric("Local beta", f"{beta_loc:.2f}")
    m2.metric("Local R0", f"{r0_loc:.2f}")
    m3.metric("P(takeoff) = 1 - 1/R0", f"{p_takeoff * 100:.1f}%")

    n_demo = 500
    sims = cached_gillespie_batch(15, n_demo, beta_loc, gamma_loc, int(random_seed))

    fig_g, ax_g = plt.subplots(figsize=(8, 3.6))
    takeoffs = 0
    for sim in sims:
        if sim["I"].max() >= 25:
            takeoffs += 1
        ax_g.step(sim["time"], sim["I"], color="#dc2626", alpha=0.55, lw=1.2)

    ax_g.set_title(f"{chosen} — 15 runs from I0=1 (N={n_demo}, {takeoffs}/15 took off)")
    ax_g.set_xlabel("Time")
    ax_g.set_ylabel("Infected vines")
    ax_g.spines[["top", "right"]].set_visible(False)
    st.pyplot(fig_g)
    plt.close(fig_g)