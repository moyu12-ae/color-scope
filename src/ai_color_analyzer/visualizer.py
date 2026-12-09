"""Self-contained DaVinci-style interactive HTML visualization report generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .analyzer import analyze_image, compare_images

# CIE 1931 2-degree spectral locus (380nm - 700nm, 10nm step) for accurate horseshoe boundary
_CIE1931_LOCUS = [
    [0.1741, 0.0050], [0.1740, 0.0050], [0.1738, 0.0049], [0.1733, 0.0048],
    [0.1726, 0.0048], [0.1714, 0.0051], [0.1689, 0.0069], [0.1644, 0.0109],
    [0.1566, 0.0177], [0.1440, 0.0297], [0.1241, 0.0578], [0.0913, 0.1327],
    [0.0454, 0.2950], [0.0082, 0.5384], [0.0139, 0.7502], [0.0743, 0.8338],
    [0.1547, 0.8059], [0.2296, 0.7543], [0.3016, 0.6923], [0.3731, 0.6245],
    [0.4441, 0.5547], [0.5125, 0.4866], [0.5752, 0.4242], [0.6270, 0.3725],
    [0.6658, 0.3340], [0.6915, 0.3083], [0.7079, 0.2920], [0.7190, 0.2809],
    [0.7260, 0.2740], [0.7300, 0.2700], [0.7320, 0.2680], [0.7334, 0.2666],
    [0.7347, 0.2653],
]


def _safe_json_for_html(data: Any) -> str:
    raw = json.dumps(data, ensure_ascii=False)
    return raw.replace("</", "<\\/")


def generate_html_report(
    report_data: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Render single-image or comparison analysis dict into a self-contained HTML report."""
    dst = Path(output_path).resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "report": report_data,
        "cie_locus": _CIE1931_LOCUS,
    }
    embedded_json = _safe_json_for_html(payload)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>AI Color Scope — 专业色彩科学分析报告</title>
<style>
  :root {{
    --bg: #0c0e13;
    --panel: #141821;
    --panel-alt: #1a1f2b;
    --border: #262d3d;
    --text: #e6ebf5;
    --muted: #8b95aa;
    --accent: #38bdf8;
    --green: #22c55e;
    --red: #ef4444;
    --blue: #3b82f6;
    --amber: #f59e0b;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "PingFang SC", "Microsoft YaHei", sans-serif;
    line-height: 1.5;
  }}
  .container {{
    max-width: 1480px;
    margin: 0 auto;
    padding: 20px 24px 60px;
  }}
  .topbar {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    padding-bottom: 16px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 20px;
  }}
  .title-block h1 {{
    margin: 0;
    font-size: 20px;
    font-weight: 650;
    letter-spacing: 0.3px;
  }}
  .title-block .sub {{
    color: var(--muted);
    font-size: 12px;
    font-family: var(--mono);
    margin-top: 4px;
  }}
  .tabs {{
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
  }}
  .tab-btn {{
    background: var(--panel);
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 14px;
    font-size: 13px;
    cursor: pointer;
    transition: all 0.15s;
  }}
  .tab-btn:hover {{ color: var(--text); border-color: #3d4860; }}
  .tab-btn.active {{
    background: #1d283a;
    color: var(--accent);
    border-color: var(--accent);
    font-weight: 600;
  }}
  .grid-2 {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
  }}
  .grid-3 {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 16px;
  }}
  .grid-overview {{
    display: grid;
    grid-template-columns: 360px 1fr;
    gap: 16px;
  }}
  @media (max-width: 1080px) {{
    .grid-2, .grid-3, .grid-overview {{ grid-template-columns: 1fr; }}
  }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 16px;
  }}
  .card-header {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 12px;
  }}
  .card-title {{
    font-size: 14px;
    font-weight: 650;
    color: var(--text);
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .card-badge {{
    font-size: 11px;
    font-family: var(--mono);
    color: var(--accent);
    background: rgba(56, 189, 248, 0.12);
    padding: 2px 8px;
    border-radius: 999px;
  }}
  .thumb-box {{
    width: 100%;
    border-radius: 8px;
    overflow: hidden;
    background: #07080b;
    border: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 220px;
  }}
  .thumb-box img {{
    max-width: 100%;
    max-height: 300px;
    object-fit: contain;
    display: block;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(155px, 1fr));
    gap: 10px;
  }}
  .kpi {{
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
  }}
  .kpi .label {{
    font-size: 11px;
    color: var(--muted);
    margin-bottom: 4px;
  }}
  .kpi .val {{
    font-size: 16px;
    font-family: var(--mono);
    font-weight: 650;
  }}
  .kpi .sub {{
    font-size: 11px;
    color: var(--muted);
    font-family: var(--mono);
    margin-top: 2px;
  }}
  canvas.scope-canvas {{
    width: 100%;
    height: auto;
    display: block;
    background: #08090c;
    border: 1px solid var(--border);
    border-radius: 8px;
  }}
  .warper-wrap {{
    display: grid;
    grid-template-columns: 1fr 1fr 340px;
    gap: 14px;
    align-items: start;
  }}
  @media (max-width: 1180px) {{
    .warper-wrap {{ grid-template-columns: 1fr; }}
  }}
  .palette-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(185px, 1fr));
    gap: 10px;
  }}
  .swatch-card {{
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
    cursor: pointer;
    transition: transform 0.12s;
  }}
  .swatch-card:hover {{ transform: translateY(-2px); border-color: var(--accent); }}
  .swatch-color {{
    height: 54px;
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    padding: 6px 8px;
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 700;
  }}
  .swatch-meta {{
    padding: 8px 10px;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    line-height: 1.55;
  }}
  table.data-table {{
    width: 100%;
    border-collapse: collapse;
    font-family: var(--mono);
    font-size: 12px;
    margin-top: 10px;
  }}
  table.data-table th, table.data-table td {{
    padding: 6px 8px;
    border-bottom: 1px solid var(--border);
    text-align: right;
  }}
  table.data-table th:first-child, table.data-table td:first-child {{
    text-align: left;
  }}
  table.data-table th {{ color: var(--muted); font-weight: 600; }}
  .controls-row {{
    display: flex;
    gap: 12px;
    align-items: center;
    font-size: 12px;
    color: var(--muted);
  }}
  .controls-row label {{
    display: inline-flex;
    align-items: center;
    gap: 5px;
    cursor: pointer;
  }}
  .section-panel {{ display: none; }}
  .section-panel.active {{ display: block; }}
  pre.json-box {{
    background: #08090c;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px;
    font-family: var(--mono);
    font-size: 11.5px;
    max-height: 460px;
    overflow: auto;
    color: #b7c3d9;
  }}
  .toast {{
    position: fixed;
    bottom: 20px;
    right: 20px;
    background: #1e293b;
    color: var(--accent);
    border: 1px solid var(--accent);
    padding: 8px 14px;
    border-radius: 8px;
    font-size: 12px;
    opacity: 0;
    pointer-events: none;
    transition: opacity 0.2s;
  }}
  .toast.show {{ opacity: 1; }}
</style>
</head>
<body>
<div class="container">
  <div class="topbar">
    <div class="title-block">
      <h1>AI Color Scope — 专业客观色彩科学分析面板</h1>
      <div class="sub" id="subtitle">加载中...</div>
    </div>
    <div class="tabs" id="compare-switcher" style="display:none;"></div>
    <div class="tabs" id="view-tabs">
      <button class="tab-btn active" data-view="all">全景视图</button>
      <button class="tab-btn" data-view="scopes">四大示波器</button>
      <button class="tab-btn" data-view="warper">Color Warper 色彩球</button>
      <button class="tab-btn" data-view="hist-palette">直方图 &amp; 影调主色</button>
      <button class="tab-btn" data-view="delta" id="delta-tab-btn" style="display:none;">双图 Delta 差值</button>
      <button class="tab-btn" data-view="raw">AI 原始 JSON</button>
    </div>
  </div>

  <!-- Overview -->
  <div id="sec-overview" class="section-panel active">
    <div class="grid-overview">
      <div class="card">
        <div class="card-header">
          <span class="card-title">源图像预览</span>
          <span class="card-badge" id="meta-res">-</span>
        </div>
        <div class="thumb-box"><img id="preview-img" alt="Image Preview" /></div>
        <div style="margin-top:10px;font-size:12px;color:var(--muted);font-family:var(--mono);" id="meta-path"></div>
      </div>
      <div class="card">
        <div class="card-header">
          <span class="card-title">核心客观指标总览</span>
          <span class="card-badge">OBJECTIVE DATA ONLY</span>
        </div>
        <div class="kpi-grid" id="kpi-grid"></div>
      </div>
    </div>
  </div>

  <!-- Scopes -->
  <div id="sec-scopes" class="section-panel active">
    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <span class="card-title">Luma Waveform 亮度波形图</span>
          <span class="card-badge" id="wf-badge">IRE 0-100</span>
        </div>
        <canvas id="cv-waveform" class="scope-canvas" width="640" height="320"></canvas>
      </div>
      <div class="card">
        <div class="card-header">
          <span class="card-title">RGB Parade 分量图</span>
          <span class="card-badge">Lift / Gamma / Gain</span>
        </div>
        <canvas id="cv-parade" class="scope-canvas" width="640" height="320"></canvas>
        <table class="data-table" id="parade-table"></table>
      </div>
      <div class="card">
        <div class="card-header">
          <span class="card-title">Vectorscope 矢量示波器</span>
          <span class="card-badge" id="vec-badge">Rec.709 Cb/Cr + Skin Line</span>
        </div>
        <canvas id="cv-vectorscope" class="scope-canvas" width="520" height="420"></canvas>
      </div>
      <div class="card">
        <div class="card-header">
          <span class="card-title">CIE 1931 xy 色度图</span>
          <span class="card-badge" id="cie-badge">D65 &amp; sRGB Gamut</span>
        </div>
        <canvas id="cv-cie" class="scope-canvas" width="520" height="420"></canvas>
      </div>
    </div>
  </div>

  <!-- Color Warper -->
  <div id="sec-warper" class="section-panel active">
    <div class="card">
      <div class="card-header">
        <span class="card-title">Color Warper 色彩扭曲器 — 色度 - 亮度双正交切面 &amp; 色调 - 饱和度蜘蛛网</span>
        <span class="card-badge" id="warper-badge">HSV 6×6</span>
      </div>
      <div class="warper-wrap">
        <div>
          <div style="font-size:12px;color:var(--muted);margin-bottom:6px;font-family:var(--mono);" id="plane-a-title">Plane A</div>
          <canvas id="cv-warper-a" class="scope-canvas" width="420" height="420"></canvas>
        </div>
        <div>
          <div style="font-size:12px;color:var(--muted);margin-bottom:6px;font-family:var(--mono);" id="plane-b-title">Plane B</div>
          <canvas id="cv-warper-b" class="scope-canvas" width="420" height="420"></canvas>
        </div>
        <div>
          <div style="font-size:12px;color:var(--muted);margin-bottom:6px;font-family:var(--mono);">Hue-Saturation Spiderweb (12×6)</div>
          <canvas id="cv-spiderweb" class="scope-canvas" width="360" height="360"></canvas>
          <div style="margin-top:8px;font-size:12px;color:var(--muted);font-family:var(--mono);" id="warper-centroid"></div>
        </div>
      </div>
    </div>
  </div>

  <!-- Histogram & Palette -->
  <div id="sec-hist-palette" class="section-panel active">
    <div class="grid-2">
      <div class="card">
        <div class="card-header">
          <span class="card-title">四通道直方图 (256-Bin Histogram)</span>
          <div class="controls-row">
            <label><input type="checkbox" id="chk-l" checked /> Luma</label>
            <label><input type="checkbox" id="chk-r" checked /> R</label>
            <label><input type="checkbox" id="chk-g" checked /> G</label>
            <label><input type="checkbox" id="chk-b" checked /> B</label>
          </div>
        </div>
        <canvas id="cv-hist" class="scope-canvas" width="640" height="280"></canvas>
      </div>
      <div class="card">
        <div class="card-header">
          <span class="card-title">9 级明度分区 (Ansel Adams Zone 0–VIII)</span>
          <span class="card-badge" id="tone-badge">-</span>
        </div>
        <canvas id="cv-zones" class="scope-canvas" width="640" height="280"></canvas>
      </div>
    </div>
    <div class="card">
      <div class="card-header">
        <span class="card-title">MMCQ 主色提取 &amp; 客观和谐度评估</span>
        <span class="card-badge" id="harmony-badge">-</span>
      </div>
      <div class="palette-grid" id="palette-grid"></div>
    </div>
  </div>

  <!-- Delta Comparison -->
  <div id="sec-delta" class="section-panel">
    <div class="card">
      <div class="card-header">
        <span class="card-title">双图客观 Delta 差值报告 (Target − Reference)</span>
        <span class="card-badge">OBJECTIVE DIFF</span>
      </div>
      <div id="delta-tables"></div>
    </div>
  </div>

  <!-- Raw AI JSON -->
  <div id="sec-raw" class="section-panel">
    <div class="card">
      <div class="card-header">
        <span class="card-title">AI 专用紧凑 JSON 输出（已剥离视觉矩阵载荷）</span>
        <button class="tab-btn" id="copy-json-btn">复制 JSON</button>
      </div>
      <pre class="json-box" id="raw-json-pre"></pre>
    </div>
  </div>
</div>

<div class="toast" id="toast">已复制到剪贴板</div>

<script>
const PAYLOAD = {embedded_json};
const REPORT = PAYLOAD.report;
const CIE_LOCUS = PAYLOAD.cie_locus;
const IS_COMPARE = Boolean(REPORT.reference && REPORT.target);
let activeSide = IS_COMPARE ? "target" : "single";
let activeView = "all";

function showToast(msg) {{
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  setTimeout(() => el.classList.remove("show"), 1600);
}}

function getCurrentAnalysis() {{
  if (!IS_COMPARE) return REPORT;
  return activeSide === "reference" ? REPORT.reference : REPORT.target;
}}

function stripVisualPayload(obj) {{
  const copy = JSON.parse(JSON.stringify(obj));
  if (copy.visual_payload) delete copy.visual_payload;
  if (copy.reference && copy.reference.visual_payload) delete copy.reference.visual_payload;
  if (copy.target && copy.target.visual_payload) delete copy.target.visual_payload;
  return copy;
}}

function setupTopControls() {{
  const sub = document.getElementById("subtitle");
  if (IS_COMPARE) {{
    sub.textContent = `对比模式 | Ref: ${{REPORT.reference.image_meta.file_name}}  vs  Target: ${{REPORT.target.image_meta.file_name}}`;
    const sw = document.getElementById("compare-switcher");
    sw.style.display = "flex";
    sw.innerHTML = `
      <button class="tab-btn" data-side="reference">查看参考图 (Ref)</button>
      <button class="tab-btn active" data-side="target">查看目标图 (Target)</button>
    `;
    sw.querySelectorAll("button").forEach(btn => {{
      btn.addEventListener("click", () => {{
        sw.querySelectorAll("button").forEach(b => b.classList.remove("active"));
        btn.classList.add("active");
        activeSide = btn.dataset.side;
        renderAll();
      }});
    }});
    document.getElementById("delta-tab-btn").style.display = "inline-block";
  }} else {{
    sub.textContent = `单图分析 | ${{REPORT.image_meta.file_name}} | ${{REPORT.image_meta.original_resolution.join("×")}}`;
  }}

  document.querySelectorAll("#view-tabs .tab-btn").forEach(btn => {{
    btn.addEventListener("click", () => {{
      document.querySelectorAll("#view-tabs .tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      activeView = btn.dataset.view;
      updateViewVisibility();
    }});
  }});

  ["chk-l", "chk-r", "chk-g", "chk-b"].forEach(id => {{
    document.getElementById(id).addEventListener("change", () => renderHistogram(getCurrentAnalysis()));
  }});

  document.getElementById("copy-json-btn").addEventListener("click", () => {{
    const txt = JSON.stringify(stripVisualPayload(REPORT), null, 2);
    navigator.clipboard.writeText(txt).then(() => showToast("已复制 AI JSON 到剪贴板"));
  }});
}}

function updateViewVisibility() {{
  const showAll = activeView === "all";
  document.getElementById("sec-overview").classList.toggle("active", showAll || activeView === "scopes" || activeView === "warper" || activeView === "hist-palette");
  document.getElementById("sec-scopes").classList.toggle("active", showAll || activeView === "scopes");
  document.getElementById("sec-warper").classList.toggle("active", showAll || activeView === "warper");
  document.getElementById("sec-hist-palette").classList.toggle("active", showAll || activeView === "hist-palette");
  document.getElementById("sec-delta").classList.toggle("active", IS_COMPARE && (showAll || activeView === "delta"));
  document.getElementById("sec-raw").classList.toggle("active", activeView === "raw");
}}

function renderOverview(data) {{
  const meta = data.image_meta;
  const vp = data.visual_payload || {{}};
  document.getElementById("meta-res").textContent = `${{meta.original_resolution[0]}}×${{meta.original_resolution[1]}}`;
  document.getElementById("meta-path").textContent = meta.file_path;
  if (vp.thumbnail_data_url) {{
    document.getElementById("preview-img").src = vp.thumbnail_data_url;
  }}

  const wf = data.scopes?.luma_waveform;
  const cie = data.scopes?.cie_chromaticity;
  const vec = data.scopes?.vectorscope;
  const tone = data.palette_and_tone?.tone_and_zones;
  const harm = data.palette_and_tone?.harmony;

  const kpis = [
    ["平均亮度 (IRE)", wf ? `${{wf.mean_ire}}` : "-", wf ? `中位 ${{wf.percentiles_ire.p50_median}}` : ""],
    ["动态范围 (P99-P01)", wf ? `${{wf.dynamic_range_p99_p01}} IRE` : "-", wf ? `黑裁切 ${{wf.black_clip_pct_le_1}}% / 白 ${{wf.white_clip_pct_ge_99}}%` : ""],
    ["色温 / Tint (Duv)", cie ? `${{cie.estimated_cct_kelvin}} K` : "-", cie ? `Duv ${{cie.duv_tint}}` : ""],
    ["CIE 1931 (x, y)", cie ? `${{cie.cie1931_xy_weighted_mean[0].toFixed(4)}}, ${{cie.cie1931_xy_weighted_mean[1].toFixed(4)}}` : "-", "亮度加权均值"],
    ["平均饱和度 (HSV)", vec ? `${{vec.saturation_stats.mean}}%` : "-", vec ? `中性灰 ${{vec.neutral_achromatic_pct_s_le_5}}%` : ""],
    ["肤色线分布", vec ? `${{vec.skin_tone_line.pixel_pct}}%` : "-", vec && vec.skin_tone_line.mean_hue_offset_deg !== null ? `偏移 ${{vec.skin_tone_line.mean_hue_offset_deg}}°` : "无显著肤色"],
    ["影调基调 / 跨度", tone ? `${{tone.tone_key.toUpperCase()}} / ${{tone.tone_range.toUpperCase()}}` : "-", tone ? `主导 Zone ${{tone.dominant_zone}}` : ""],
    ["色彩和谐度", harm ? `${{harm.overall_score}} / 100` : "-", harm ? harm.harmony_type : ""],
  ];
  document.getElementById("kpi-grid").innerHTML = kpis.map(([l, v, s]) => `
    <div class="kpi"><div class="label">${{l}}</div><div class="val">${{v}}</div><div class="sub">${{s}}</div></div>
  `).join("");
}}

function drawDensityScope(ctx, w, h, matrix, colorFn, pad = {{l: 42, r: 12, t: 14, b: 22}}) {{
  const rows = matrix.length;
  const cols = matrix[0].length;
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  let maxVal = 1;
  for (let r = 0; r < rows; r++) {{
    for (let c = 0; c < cols; c++) {{
      if (matrix[r][c] > maxVal) maxVal = matrix[r][c];
    }}
  }}
  const logMax = Math.log1p(maxVal);
  const cellW = pw / cols;
  const cellH = ph / rows;

  for (let r = 0; r < rows; r++) {{
    // r=0 is bottom (value 0)
    const y = pad.t + ph - (r + 1) * cellH;
    for (let c = 0; c < cols; c++) {{
      const v = matrix[r][c];
      if (v <= 0) continue;
      const norm = Math.pow(Math.log1p(v) / logMax, 0.85);
      ctx.fillStyle = colorFn(norm);
      ctx.fillRect(pad.l + c * cellW, y, Math.ceil(cellW), Math.ceil(cellH));
    }}
  }}
}}

function renderWaveform(data) {{
  const cv = document.getElementById("cv-waveform");
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height;
  ctx.fillStyle = "#07090d";
  ctx.fillRect(0, 0, w, h);

  const pad = {{l: 44, r: 14, t: 14, b: 22}};
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const mat = data.visual_payload?.waveform_2d;
  if (mat) {{
    drawDensityScope(ctx, w, h, mat, a => `rgba(110, 245, 190, ${{Math.min(1, 0.12 + a * 0.88)}})`, pad);
  }}

  // Graticule lines (0, 25, 50, 75, 100 IRE)
  ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
  ctx.fillStyle = "#8b95aa";
  ctx.font = "11px monospace";
  [0, 25, 50, 75, 100].forEach(ire => {{
    const y = pad.t + ph * (1 - ire / 100);
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(pad.l + pw, y);
    ctx.stroke();
    ctx.fillText(String(ire), 10, y + 4);
  }});
}}

function renderParade(data) {{
  const cv = document.getElementById("cv-parade");
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height;
  ctx.fillStyle = "#07090d";
  ctx.fillRect(0, 0, w, h);

  const parade2d = data.visual_payload?.parade_2d;
  const padTop = 14, padBot = 22, padLeft = 36, padRight = 10, gap = 10;
  const totalW = w - padLeft - padRight - gap * 2;
  const colW = totalW / 3;
  const ph = h - padTop - padBot;

  const channels = [
    ["r", "rgba(255, 85, 85,", "#f87171"],
    ["g", "rgba(74, 222, 128,", "#4ade80"],
    ["b", "rgba(96, 165, 250,", "#60a5fa"],
  ];

  channels.forEach(([key, rgbaPrefix, labelCol], idx) => {{
    const x0 = padLeft + idx * (colW + gap);
    if (parade2d && parade2d[key]) {{
      drawDensityScope(
        ctx,
        x0 + colW,
        h,
        parade2d[key],
        a => `${{rgbaPrefix}} ${{Math.min(1, 0.12 + a * 0.88)}})`,
        {{l: x0, r: 0, t: padTop, b: padBot}}
      );
    }}
    ctx.fillStyle = labelCol;
    ctx.font = "bold 12px monospace";
    ctx.fillText(key.toUpperCase(), x0 + colW / 2 - 4, h - 6);
  }});

  ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
  ctx.fillStyle = "#8b95aa";
  ctx.font = "11px monospace";
  [0, 25, 50, 75, 100].forEach(ire => {{
    const y = padTop + ph * (1 - ire / 100);
    ctx.beginPath();
    ctx.moveTo(padLeft, y);
    ctx.lineTo(w - padRight, y);
    ctx.stroke();
    ctx.fillText(String(ire), 6, y + 4);
  }});

  // Table
  const rp = data.scopes?.rgb_parade;
  const tbl = document.getElementById("parade-table");
  if (!rp) {{ tbl.innerHTML = ""; return; }}
  const rows = [
    ["Global", rp.global],
    ["Lift (0-25%)", rp.lift_shadows_0_25],
    ["Gamma (25-75%)", rp.gamma_midtones_25_75],
    ["Gain (75-100%)", rp.gain_highlights_75_100],
  ];
  tbl.innerHTML = `
    <thead><tr><th>区间</th><th>占比</th><th>R均值</th><th>G均值</th><th>B均值</th><th>R-G</th><th>B-G</th></tr></thead>
    <tbody>
      ${{rows.map(([name, z]) => `
        <tr>
          <td>${{name}}</td>
          <td>${{z.pixel_pct}}%</td>
          <td style="color:#f87171">${{z.r_mean ?? "-"}}</td>
          <td style="color:#4ade80">${{z.g_mean ?? "-"}}</td>
          <td style="color:#60a5fa">${{z.b_mean ?? "-"}}</td>
          <td>${{z.rg_diff ?? "-"}}</td>
          <td>${{z.bg_diff ?? "-"}}</td>
        </tr>
      `).join("")}}
    </tbody>
  `;
}}

function renderVectorscope(data) {{
  const cv = document.getElementById("cv-vectorscope");
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height;
  ctx.fillStyle = "#07090d";
  ctx.fillRect(0, 0, w, h);

  const cx = w / 2, cy = h / 2;
  const radius = Math.min(w, h) * 0.42;

  // Graticule circles
  ctx.strokeStyle = "rgba(148, 163, 184, 0.2)";
  [0.25, 0.5, 0.75, 1.0].forEach(r => {{
    ctx.beginPath();
    ctx.arc(cx, cy, radius * r, 0, Math.PI * 2);
    ctx.stroke();
  }});
  ctx.beginPath();
  ctx.moveTo(cx - radius, cy); ctx.lineTo(cx + radius, cy);
  ctx.moveTo(cx, cy - radius); ctx.lineTo(cx, cy + radius);
  ctx.stroke();

  // Plot Cb/Cr density matrix (row=Cr [-1..1] bottom->top, col=Cb [-1..1] left->right)
  const mat = data.visual_payload?.vectorscope_cbcr_2d;
  if (mat) {{
    const rows = mat.length, cols = mat[0].length;
    let maxV = 1;
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) if (mat[r][c] > maxV) maxV = mat[r][c];
    const logMax = Math.log1p(maxV);
    const step = (radius * 2) / cols;
    for (let r = 0; r < rows; r++) {{
      const cr = -1 + (r + 0.5) * (2 / rows);
      const py = cy - cr * radius;
      for (let c = 0; c < cols; c++) {{
        const v = mat[r][c];
        if (v <= 0) continue;
        const cb = -1 + (c + 0.5) * (2 / cols);
        const px = cx + cb * radius;
        const norm = Math.pow(Math.log1p(v) / logMax, 0.75);
        ctx.fillStyle = `rgba(180, 245, 225, ${{Math.min(1, 0.18 + norm * 0.82)}})`;
        ctx.fillRect(px - step / 2, py - step / 2, Math.ceil(step), Math.ceil(step));
      }}
    }}
  }}

  // Skin-tone line (approx 123 deg in Cb/Cr plane)
  const skinRad = (123 * Math.PI) / 180;
  ctx.strokeStyle = "rgba(251, 191, 36, 0.75)";
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(cx + Math.cos(skinRad) * radius, cy - Math.sin(skinRad) * radius);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = "#fbbf24";
  ctx.font = "11px monospace";
  ctx.fillText("SKIN", cx + Math.cos(skinRad) * (radius + 8) - 12, cy - Math.sin(skinRad) * (radius + 8));

  // Primary & Secondary Rec.709 targets in Cb/Cr
  const targets = [
    ["R", -0.229, 1.000, "#ef4444"],
    ["Yl", -1.000, 0.172, "#eab308"],
    ["G", -0.771, -0.908, "#22c55e"],
    ["Cy", 0.229, -1.000, "#06b6d4"],
    ["B", 1.000, -0.092, "#3b82f6"],
    ["Mg", 0.771, 0.908, "#d946ef"],
  ];
  targets.forEach(([lbl, cb, cr, col]) => {{
    const tx = cx + cb * radius * 0.75;
    const ty = cy - cr * radius * 0.75;
    ctx.strokeStyle = col;
    ctx.strokeRect(tx - 6, ty - 6, 12, 12);
    ctx.fillStyle = col;
    ctx.fillText(lbl, tx + 9, ty + 4);
  }});
}}

function renderCIE(data) {{
  const cv = document.getElementById("cv-cie");
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height;
  ctx.fillStyle = "#07090d";
  ctx.fillRect(0, 0, w, h);

  const pad = {{l: 42, r: 20, t: 20, b: 36}};
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const toX = x => pad.l + (x / 0.8) * pw;
  const toY = y => pad.t + ph - (y / 0.9) * ph;

  // Grid
  ctx.strokeStyle = "rgba(148, 163, 184, 0.15)";
  ctx.fillStyle = "#8b95aa";
  ctx.font = "11px monospace";
  for (let gx = 0; gx <= 0.8; gx += 0.2) {{
    const px = toX(gx);
    ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, pad.t + ph); ctx.stroke();
    ctx.fillText(gx.toFixed(1), px - 10, h - 12);
  }}
  for (let gy = 0; gy <= 0.9; gy += 0.2) {{
    const py = toY(gy);
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(pad.l + pw, py); ctx.stroke();
    ctx.fillText(gy.toFixed(1), 8, py + 4);
  }}

  // Spectral locus horseshoe
  ctx.strokeStyle = "rgba(226, 232, 240, 0.5)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  CIE_LOCUS.forEach(([lx, ly], i) => {{
    if (i === 0) ctx.moveTo(toX(lx), toY(ly));
    else ctx.lineTo(toX(lx), toY(ly));
  }});
  ctx.closePath();
  ctx.stroke();

  // sRGB gamut triangle
  const srgbPrim = [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]];
  ctx.strokeStyle = "rgba(56, 189, 248, 0.6)";
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  srgbPrim.forEach(([px, py], i) => {{
    if (i === 0) ctx.moveTo(toX(px), toY(py));
    else ctx.lineTo(toX(px), toY(py));
  }});
  ctx.closePath();
  ctx.stroke();

  // Image CIE scatter density
  const mat = data.visual_payload?.cie1931_xy_2d;
  if (mat) {{
    const rows = mat.length, cols = mat[0].length;
    let maxV = 1;
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) if (mat[r][c] > maxV) maxV = mat[r][c];
    const logMax = Math.log1p(maxV);
    const cw = pw / cols, ch = ph / rows;
    for (let r = 0; r < rows; r++) {{
      const py = pad.t + ph - (r + 1) * ch;
      for (let c = 0; c < cols; c++) {{
        const v = mat[r][c];
        if (v <= 0) continue;
        const norm = Math.pow(Math.log1p(v) / logMax, 0.75);
        ctx.fillStyle = `rgba(250, 204, 21, ${{Math.min(0.95, 0.2 + norm * 0.8)}})`;
        ctx.fillRect(pad.l + c * cw, py, Math.ceil(cw + 1), Math.ceil(ch + 1));
      }}
    }}
  }}

  // D65 white point
  const d65x = toX(0.31271), d65y = toY(0.32902);
  ctx.strokeStyle = "#ffffff";
  ctx.beginPath();
  ctx.moveTo(d65x - 6, d65y); ctx.lineTo(d65x + 6, d65y);
  ctx.moveTo(d65x, d65y - 6); ctx.lineTo(d65x, d65y + 6);
  ctx.stroke();

  // Weighted mean point
  const cie = data.scopes?.cie_chromaticity;
  if (cie) {{
    const [mx, my] = cie.cie1931_xy_weighted_mean;
    const pmx = toX(mx), pmy = toY(my);
    ctx.fillStyle = "#38bdf8";
    ctx.beginPath(); ctx.arc(pmx, pmy, 5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = "#0f172a"; ctx.stroke();
    document.getElementById("cie-badge").textContent = `CCT ${{cie.estimated_cct_kelvin}}K | Duv ${{cie.duv_tint}}`;
  }}
}}

function drawWarperPlane(canvasId, hist2d, trajectory, gridSize, isPlaneA, pivotDeg) {{
  const cv = document.getElementById(canvasId);
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height;
  const pad = 28;
  const pw = w - pad * 2, ph = h - pad * 2;

  ctx.fillStyle = "#090b10";
  ctx.fillRect(0, 0, w, h);

  // Background color gradient mimicking DaVinci Color Warper Chroma-Luma plane
  const hueOffset = isPlaneA ? pivotDeg : pivotDeg + 90;
  const negHue = (hueOffset + 180) % 360;
  const posHue = ((hueOffset % 360) + 360) % 360;

  const imgData = ctx.createImageData(Math.round(pw), Math.round(ph));
  const iw = imgData.width, ih = imgData.height;
  function hslToRgb(hh, ss, ll) {{
    const c = (1 - Math.abs(2 * ll - 1)) * ss;
    const x = c * (1 - Math.abs((hh / 60) % 2 - 1));
    const m = ll - c / 2;
    let r = 0, g = 0, b = 0;
    if (hh < 60) {{ r = c; g = x; }}
    else if (hh < 120) {{ r = x; g = c; }}
    else if (hh < 180) {{ g = c; b = x; }}
    else if (hh < 240) {{ g = x; b = c; }}
    else if (hh < 300) {{ r = x; b = c; }}
    else {{ r = c; b = x; }}
    return [(r + m) * 255, (g + m) * 255, (b + m) * 255];
  }}
  for (let py = 0; py < ih; py++) {{
    const luma = 1.0 - py / ih;
    for (let px = 0; px < iw; px++) {{
      const u = (px / iw) * 2 - 1; // [-1, 1]
      const hh = u >= 0 ? posHue : negHue;
      const sat = Math.min(1, Math.abs(u)) * 0.55;
      const [rr, gg, bb] = hslToRgb(hh, sat, 0.08 + luma * 0.42);
      const idx = (py * iw + px) * 4;
      imgData.data[idx] = rr;
      imgData.data[idx + 1] = gg;
      imgData.data[idx + 2] = bb;
      imgData.data[idx + 3] = 255;
    }}
  }}
  ctx.putImageData(imgData, pad, pad);

  // Pixel density trace (white luminance-like smear from DaVinci Warper)
  if (hist2d) {{
    const rows = hist2d.length, cols = hist2d[0].length;
    let maxV = 1;
    for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) if (hist2d[r][c] > maxV) maxV = hist2d[r][c];
    const logMax = Math.log1p(maxV);
    const cw = pw / cols, ch = ph / rows;
    for (let r = 0; r < rows; r++) {{
      const y = pad + ph - (r + 1) * ch;
      for (let c = 0; c < cols; c++) {{
        const v = hist2d[r][c];
        if (v <= 0) continue;
        const norm = Math.pow(Math.log1p(v) / logMax, 0.72);
        ctx.fillStyle = `rgba(255, 255, 255, ${{Math.min(0.92, 0.14 + norm * 0.78)}})`;
        ctx.fillRect(pad + c * cw, y, Math.ceil(cw), Math.ceil(ch));
      }}
    }}
  }}

  // 6x6 Grid lines and control dots
  ctx.strokeStyle = "rgba(255, 255, 255, 0.45)";
  ctx.lineWidth = 1;
  for (let i = 0; i <= gridSize; i++) {{
    const gx = pad + (i / gridSize) * pw;
    const gy = pad + (i / gridSize) * ph;
    ctx.beginPath(); ctx.moveTo(gx, pad); ctx.lineTo(gx, pad + ph); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(pad, gy); ctx.lineTo(pad + pw, gy); ctx.stroke();
  }}
  for (let r = 0; r <= gridSize; r++) {{
    for (let c = 0; c <= gridSize; c++) {{
      const gx = pad + (c / gridSize) * pw;
      const gy = pad + (r / gridSize) * ph;
      ctx.fillStyle = "#ffffff";
      ctx.beginPath(); ctx.arc(gx, gy, 2.5, 0, Math.PI * 2); ctx.fill();
    }}
  }}

  // Mean chroma trajectory across luma layers
  if (trajectory) {{
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    let started = false;
    trajectory.forEach(pt => {{
      if (pt.mean_offset === null) return;
      const lMid = (pt.luma_range[0] + pt.luma_range[1]) * 0.5;
      const px = pad + ((pt.mean_offset + 1) * 0.5) * pw;
      const py = pad + (1 - lMid) * ph;
      if (!started) {{ ctx.moveTo(px, py); started = true; }}
      else ctx.lineTo(px, py);
    }});
    ctx.stroke();
  }}
}}

function renderWarper(data) {{
  const wp = data.color_warper;
  const vp = data.visual_payload?.warper_2d;
  if (!wp) return;
  document.getElementById("warper-badge").textContent = `${{wp.color_space.toUpperCase()}} ${{wp.grid_size}}×${{wp.grid_size}} | Pivot ${{wp.pivot_angle_deg}}°`;
  document.getElementById("plane-a-title").textContent = `Plane A: ${{wp.chroma_luma_plane_a.axis_description}}`;
  document.getElementById("plane-b-title").textContent = `Plane B: ${{wp.chroma_luma_plane_b.axis_description}}`;

  drawWarperPlane(
    "cv-warper-a",
    vp?.plane_a_hist,
    wp.chroma_luma_plane_a.luma_trajectory,
    wp.grid_size,
    true,
    wp.pivot_angle_deg
  );
  drawWarperPlane(
    "cv-warper-b",
    vp?.plane_b_hist,
    wp.chroma_luma_plane_b.luma_trajectory,
    wp.grid_size,
    false,
    wp.pivot_angle_deg
  );

  // Spiderweb
  const cv = document.getElementById("cv-spiderweb");
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height;
  ctx.fillStyle = "#08090c";
  ctx.fillRect(0, 0, w, h);
  const cx = w / 2, cy = h / 2, rad = Math.min(w, h) * 0.42;
  const mat = wp.hue_saturation_spiderweb.density_matrix_pct;
  const secs = wp.hue_saturation_spiderweb.hue_sectors;
  const rings = wp.hue_saturation_spiderweb.sat_rings;

  let maxPct = 0.01;
  mat.forEach(row => row.forEach(v => {{ if (v > maxPct) maxPct = v; }}));

  for (let s = 0; s < secs; s++) {{
    const a0 = (s / secs) * Math.PI * 2 - Math.PI / 2;
    const a1 = ((s + 1) / secs) * Math.PI * 2 - Math.PI / 2;
    const hueDeg = (s + 0.5) * (360 / secs);
    for (let r = 0; r < rings; r++) {{
      const r0 = (r / rings) * rad;
      const r1 = ((r + 1) / rings) * rad;
      const pct = mat[s][r];
      const alpha = Math.min(0.95, 0.08 + Math.sqrt(pct / maxPct) * 0.85);
      ctx.fillStyle = `hsla(${{hueDeg}}, 80%, 52%, ${{pct > 0 ? alpha : 0.04}})`;
      ctx.beginPath();
      ctx.arc(cx, cy, r1, a0, a1);
      ctx.arc(cx, cy, r0, a1, a0, true);
      ctx.closePath();
      ctx.fill();
      ctx.strokeStyle = "rgba(255,255,255,0.16)";
      ctx.stroke();
    }}
  }}

  const c = wp.sphere_centroid;
  document.getElementById("warper-centroid").textContent =
    `色球质心: AxisA=${{c.axis_a}}, AxisB=${{c.axis_b}}, Luma=${{c.luma}} (Hue ${{c.resultant_hue_deg}}°, Chroma ${{c.resultant_chroma}})`;
}}

function renderHistogram(data) {{
  const cv = document.getElementById("cv-hist");
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height;
  ctx.fillStyle = "#08090c";
  ctx.fillRect(0, 0, w, h);

  const h256 = data.visual_payload?.histogram_256;
  if (!h256) return;

  const active = [];
  if (document.getElementById("chk-l").checked) active.push(["luma", "rgba(226, 232, 240, 0.35)", "#e2e8f0"]);
  if (document.getElementById("chk-r").checked) active.push(["red", "rgba(239, 68, 68, 0.28)", "#ef4444"]);
  if (document.getElementById("chk-g").checked) active.push(["green", "rgba(34, 197, 94, 0.28)", "#22c55e"]);
  if (document.getElementById("chk-b").checked) active.push(["blue", "rgba(59, 130, 246, 0.28)", "#3b82f6"]);

  let maxVal = 1;
  active.forEach(([k]) => h256[k].forEach(v => {{ if (v > maxVal) maxVal = v; }}));

  const pad = {{l: 16, r: 16, t: 16, b: 22}};
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;

  active.forEach(([k, fillCol, strokeCol]) => {{
    const arr = h256[k];
    ctx.beginPath();
    ctx.moveTo(pad.l, pad.t + ph);
    for (let i = 0; i < 256; i++) {{
      const x = pad.l + (i / 255) * pw;
      const y = pad.t + ph - (arr[i] / maxVal) * ph;
      ctx.lineTo(x, y);
    }}
    ctx.lineTo(pad.l + pw, pad.t + ph);
    ctx.closePath();
    ctx.fillStyle = fillCol;
    ctx.fill();
    ctx.strokeStyle = strokeCol;
    ctx.lineWidth = 1.2;
    ctx.stroke();
  }});
}}

function renderZonesAndPalette(data) {{
  const pt = data.palette_and_tone;
  if (!pt) return;
  const tz = pt.tone_and_zones;
  document.getElementById("tone-badge").textContent = `${{tz.tone_key.toUpperCase()}} KEY / ${{tz.tone_range.toUpperCase()}} RANGE`;

  // 9 Zones canvas
  const cv = document.getElementById("cv-zones");
  const ctx = cv.getContext("2d");
  const w = cv.width, h = cv.height;
  ctx.fillStyle = "#08090c";
  ctx.fillRect(0, 0, w, h);

  const pad = {{l: 24, r: 20, t: 24, b: 42}};
  const pw = w - pad.l - pad.r, ph = h - pad.t - pad.b;
  const maxPct = Math.max(10, ...tz.zones_9.map(z => z.pixel_pct));
  const barW = pw / 9 - 10;

  tz.zones_9.forEach((z, idx) => {{
    const x = pad.l + idx * (pw / 9) + 5;
    const bh = (z.pixel_pct / maxPct) * ph;
    const y = pad.t + ph - bh;
    const gray = Math.round((idx / 8) * 235 + 10);
    ctx.fillStyle = `rgb(${{gray}}, ${{gray}}, ${{gray}})`;
    ctx.fillRect(x, y, barW, bh);
    ctx.strokeStyle = idx === tz.dominant_zone ? "#38bdf8" : "#334155";
    ctx.lineWidth = idx === tz.dominant_zone ? 2 : 1;
    ctx.strokeRect(x, y, barW, bh);

    ctx.fillStyle = "#e2e8f0";
    ctx.font = "11px monospace";
    ctx.fillText(`${{z.pixel_pct}}%`, x + 2, Math.max(14, y - 5));
    ctx.fillStyle = "#8b95aa";
    ctx.fillText(`Z${{idx}}`, x + barW / 2 - 8, h - 18);
  }});

  // Harmony & Swatches
  const harm = pt.harmony;
  document.getElementById("harmony-badge").textContent = `${{harm.harmony_type}} | 综合评分 ${{harm.overall_score}}`;

  document.getElementById("palette-grid").innerHTML = pt.dominant_colors.map(c => {{
    const lum = 0.2126 * c.rgb[0] + 0.7152 * c.rgb[1] + 0.0722 * c.rgb[2];
    const txtCol = lum > 140 ? "#0f172a" : "#f8fafc";
    return `
      <div class="swatch-card" onclick="navigator.clipboard.writeText('${{c.hex}}').then(()=>showToast('已复制 ${{c.hex}}'))">
        <div class="swatch-color" style="background:${{c.hex}};color:${{txtCol}}">
          <span>${{c.hex}}</span>
          <span>${{c.ratio_pct}}%</span>
        </div>
        <div class="swatch-meta">
          RGB: ${{c.rgb.join(", ")}}<br/>
          HSL: ${{c.hsl[0]}}°, ${{c.hsl[1]}}%, ${{c.hsl[2]}}%<br/>
          LAB: ${{c.cielab.join(", ")}}
        </div>
      </div>
    `;
  }}).join("");
}}

function renderDeltaTab() {{
  if (!IS_COMPARE) return;
  const d = REPORT.delta_target_minus_reference;
  let html = "";
  if (d.scopes_delta) {{
    const sd = d.scopes_delta;
    html += `
      <table class="data-table">
        <thead><tr><th>示波器维度</th><th>指标</th><th>Target − Reference 差值</th></tr></thead>
        <tbody>
          <tr><td>Luma Waveform</td><td>平均亮度 (IRE)</td><td>${{sd.luma_waveform.mean_ire_diff}}</td></tr>
          <tr><td>Luma Waveform</td><td>动态范围 (P99-P01)</td><td>${{sd.luma_waveform.dynamic_range_diff}}</td></tr>
          <tr><td>CIE Chromaticity</td><td>色温 ΔCCT (K)</td><td>${{sd.cie_chromaticity.cct_kelvin_diff}}</td></tr>
          <tr><td>CIE Chromaticity</td><td>色调偏移 ΔDuv</td><td>${{sd.cie_chromaticity.duv_tint_diff}}</td></tr>
          <tr><td>Vectorscope</td><td>平均饱和度差 (%)</td><td>${{sd.vectorscope.mean_saturation_diff}}</td></tr>
          <tr><td>RGB Parade (Lift)</td><td>Δ(R-G) / Δ(B-G)</td><td>${{sd.rgb_parade.lift_shadows_0_25.rg_diff_delta}} / ${{sd.rgb_parade.lift_shadows_0_25.bg_diff_delta}}</td></tr>
          <tr><td>RGB Parade (Gamma)</td><td>Δ(R-G) / Δ(B-G)</td><td>${{sd.rgb_parade.gamma_midtones_25_75.rg_diff_delta}} / ${{sd.rgb_parade.gamma_midtones_25_75.bg_diff_delta}}</td></tr>
          <tr><td>RGB Parade (Gain)</td><td>Δ(R-G) / Δ(B-G)</td><td>${{sd.rgb_parade.gain_highlights_75_100.rg_diff_delta}} / ${{sd.rgb_parade.gain_highlights_75_100.bg_diff_delta}}</td></tr>
        </tbody>
      </table>
    `;
  }}
  if (d.color_warper_delta) {{
    const cwd = d.color_warper_delta;
    html += `
      <h4 style="margin:18px 0 6px;font-size:13px;color:var(--muted);">Color Warper 亮度层色偏差值 (Target − Reference)</h4>
      <table class="data-table">
        <thead><tr><th>亮度层</th><th>区间</th><th>Plane A 均值偏移差</th><th>Plane B 均值偏移差</th></tr></thead>
        <tbody>
          ${{cwd.plane_a_trajectory_diff.map((pa, i) => {{
            const pb = cwd.plane_b_trajectory_diff[i];
            return `<tr><td>Layer ${{pa.luma_band}}</td><td>${{pa.luma_range.join(" - ")}}</td><td>${{pa.mean_offset_diff ?? "-"}}</td><td>${{pb.mean_offset_diff ?? "-"}}</td></tr>`;
          }}).join("")}}
        </tbody>
      </table>
    `;
  }}
  document.getElementById("delta-tables").innerHTML = html;
}}

function renderAll() {{
  const current = getCurrentAnalysis();
  renderOverview(current);
  renderWaveform(current);
  renderParade(current);
  renderVectorscope(current);
  renderCIE(current);
  renderWarper(current);
  renderHistogram(current);
  renderZonesAndPalette(current);
  renderDeltaTab();
  document.getElementById("raw-json-pre").textContent = JSON.stringify(stripVisualPayload(REPORT), null, 2);
  updateViewVisibility();
}}

setupTopControls();
renderAll();
</script>
</body>
</html>
"""
    dst.write_text(html, encoding="utf-8")
    return dst


def build_html_report_for_image(
    image_path: str | Path,
    output_html: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    """Analyze a single image with visual payload and write HTML report."""
    kwargs["include_visual_payload"] = True
    kwargs["sections"] = None  # HTML viewer expects all visual sections
    data = analyze_image(image_path, **kwargs)
    out = generate_html_report(data, output_html)
    return {
        "html_report": str(out),
        "image": str(Path(image_path).resolve()),
    }


def build_html_report_for_comparison(
    reference_path: str | Path,
    target_path: str | Path,
    output_html: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    """Compare two images with visual payload and write interactive HTML report."""
    kwargs["include_visual_payload"] = True
    kwargs["only_delta"] = False
    kwargs["sections"] = None
    data = compare_images(reference_path, target_path, **kwargs)
    out = generate_html_report(data, output_html)
    return {
        "html_report": str(out),
        "reference": str(Path(reference_path).resolve()),
        "target": str(Path(target_path).resolve()),
    }
