/* Graphiques SVG interactifs (sans bibliothèque) pour l'écran « Analyses ». */

export const M = {
  bicubic:          { name: "Bicubique", short: "Bicubique", v: "--m-bicubic", engine: "bicubic" },
  edsr_lite_100ep:  { name: "CNN (EDSR-lite)", short: "CNN", v: "--m-cnn", engine: "cnn" },
  edsr_gan:         { name: "GAN", short: "GAN", v: "--m-gan", engine: "gan" },
  diffusion_ddim10: { name: "Diffusion", short: "Diffusion", v: "--m-diffusion", engine: "diffusion" },
};
export const ENGINE_COLOR = { bicubic: "--m-bicubic", cnn: "--m-cnn", gan: "--m-gan", diffusion: "--m-diffusion" };
const KEYS = Object.keys(M);
const DATASETS = [["DIV2K_test_c512", "DIV2K (512×512)"], ["Set14", "Set14"], ["Set5", "Set5"]];
const METRICS = { psnr: { name: "PSNR", unit: " dB", dir: 1, nd: 2 }, ssim: { name: "SSIM", unit: "", dir: 1, nd: 3 },
                  lpips: { name: "LPIPS", unit: "", dir: -1, nd: 3 } };

export const css = (v) => getComputedStyle(document.querySelector(".viz-root")).getPropertyValue(v).trim();
export const col = (m) => css(M[m] ? M[m].v : ENGINE_COLOR[m]);
export const fr = (x, nd = 2) => x == null || isNaN(x) ? "–" : Number(x).toLocaleString("fr-FR", { minimumFractionDigits: nd, maximumFractionDigits: nd });
export const sgn = (x, nd) => (x > 0 ? "+" : x < 0 ? "−" : "") + fr(Math.abs(x), nd);
export const msFmt = (ms) => ms == null ? "–" : ms < 1 ? fr(ms, 2) + " ms" : ms < 1000 ? fr(ms, ms < 10 ? 1 : 0) + " ms" : fr(ms / 1000, ms < 10000 ? 2 : 1) + " s";
export function durFmt(ms) {
  const s = ms / 1000;
  if (s < 60) return fr(s, s < 10 ? 1 : 0) + " s";
  if (s < 3600) return fr(s / 60, 1) + " min";
  const h = Math.floor(s / 3600), m = Math.round((s - h * 3600) / 60);
  return `${h} h ${String(m).padStart(2, "0")} min`;
}
const SVGNS = "http://www.w3.org/2000/svg";
function S(tag, attrs = {}, parent) { const e = document.createElementNS(SVGNS, tag); for (const k in attrs) if (attrs[k] != null) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; }
function T(p, x, y, text, cls = "lbl", anchor = "start", extra = {}) { const t = S("text", { x, y, class: cls, "text-anchor": anchor, ...extra }, p); t.textContent = text; return t; }
const lin = (d0, d1, r0, r1) => { const f = (v) => r0 + (v - d0) / (d1 - d0) * (r1 - r0); f.inv = (p) => d0 + (p - r0) / (r1 - r0) * (d1 - d0); return f; };
const logS = (d0, d1, r0, r1) => { const a = Math.log10(d0), b = Math.log10(d1); return (v) => r0 + (Math.log10(v) - a) / (b - a) * (r1 - r0); };
function niceTicks(lo, hi, n = 5) {
  const step0 = (hi - lo) / n, p = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * p).find((s) => s >= step0) || step0;
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
function decimals(t) { const s = t.length > 1 ? Math.abs(t[1] - t[0]) : 1; return Math.max(0, -Math.floor(Math.log10(s) + 1e-9)) + (s / Math.pow(10, Math.floor(Math.log10(s))) === 2.5 ? 1 : 0); }
function extent(v, pad = 0.08) { let lo = Math.min(...v), hi = Math.max(...v); const p = (hi - lo || Math.abs(hi) || 1) * pad; return [lo - p, hi + p]; }
function mulberry32(a) { return function () { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }

// ---------------------------------------------------------------- infobulle
const tip = () => document.getElementById("tooltip");
export function showTip(e, html) {
  const t = tip(); t.innerHTML = html; t.classList.add("on");
  const w = t.offsetWidth, h = t.offsetHeight; let x = e.clientX + 14, y = e.clientY + 14;
  if (x + w > innerWidth - 8) x = e.clientX - w - 14; if (y + h > innerHeight - 8) y = e.clientY - h - 14;
  t.style.left = x + "px"; t.style.top = y + "px";
}
export const hideTip = () => tip().classList.remove("on");
const row = (k, v) => `<div class="tt-r"><span>${k}</span><span>${v}</span></div>`;
function hover(el, html) { el.style.cursor = "pointer"; el.addEventListener("pointermove", (e) => showTip(e, html)); el.addEventListener("pointerleave", hideTip); }

function frame(c, height, m = { t: 16, r: 24, b: 46, l: 58 }) {
  c.innerHTML = ""; const W = Math.max(300, c.clientWidth || 600);
  const svg = S("svg", { viewBox: `0 0 ${W} ${height}`, role: "img" }, c);
  return { svg, W, H: height, x0: m.l, x1: W - m.r, y0: height - m.b, y1: m.t };
}
function axes(f, { x, y, xt, yt, xf, yf, xl, yl }) {
  const g = S("g", { class: "axis" }, f.svg);
  for (const v of yt) { const p = y(v); S("line", { x1: f.x0, x2: f.x1, y1: p, y2: p, class: "gridline" }, g); T(g, f.x0 - 8, p + 4, yf(v), "lbl-2", "end"); }
  for (const v of xt) { const p = x(v); S("line", { x1: p, x2: p, y1: f.y0, y2: f.y0 + 5 }, g); T(g, p, f.y0 + 19, xf(v), "lbl-2", "middle"); }
  S("line", { x1: f.x0, x2: f.x1, y1: f.y0, y2: f.y0 }, g);
  if (xl) T(g, (f.x0 + f.x1) / 2, f.H - 6, xl, "lbl-2", "middle");
  if (yl) T(g, 13, (f.y0 + f.y1) / 2, yl, "lbl-2", "middle", { transform: `rotate(-90 13 ${(f.y0 + f.y1) / 2})` });
}
const dot = (p, cx, cy, fill, r = 7) => S("circle", { cx, cy, r, fill, stroke: css("--surface-1"), "stroke-width": 2 }, p);
function placeLabels(items, gap = 15) {
  items.sort((a, b) => a.y - b.y);
  for (let i = 1; i < items.length; i++) for (let j = 0; j < i; j++)
    if (Math.abs(items[i].x - items[j].x) < 110 && items[i].y - items[j].y < gap) items[i].y = items[j].y + gap;
  return items;
}
export function seg(container, label, options, value, onChange, cls = "") {
  const wrap = document.createElement("span");
  if (label) wrap.insertAdjacentHTML("beforeend", `<span class="ctl-label">${label}</span>`);
  const s = document.createElement("span"); s.className = "seg " + cls;
  for (const [v, txt] of options) {
    const b = document.createElement("button"); b.type = "button"; b.textContent = txt; b.setAttribute("aria-pressed", String(v === value));
    b.onclick = () => { s.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", "false")); b.setAttribute("aria-pressed", "true"); onChange(v); };
    s.appendChild(b);
  }
  wrap.appendChild(s); container.appendChild(wrap); return wrap;
}
function select(container, label, options, value, onChange) {
  const w = document.createElement("label"); w.className = "ctl-label"; w.textContent = label + " ";
  const s = document.createElement("select");
  for (const [v, t] of options) { const o = document.createElement("option"); o.value = v; o.textContent = t; o.selected = v === value; s.appendChild(o); }
  s.onchange = () => onChange(s.value); w.appendChild(s); container.appendChild(w);
}
const tableHTML = (head, rows) => "<table class='tbl'><thead><tr>" + head.map((h) => `<th>${h}</th>`).join("") + "</tr></thead><tbody>" +
  rows.map((r) => "<tr>" + r.map((c) => `<td>${c}</td>`).join("") + "</tr>").join("") + "</tbody></table>";

// ================================================================ écran Analyses
export function mountAnalytics(root, D) {
  const summary = (m, d) => D.summary.find((r) => r.method === m && r.dataset === d);
  const ci = (m, d, k) => D.methods_ci.find((r) => r.method === m && r.dataset === d && r.metric === k);
  const speed = (m, dev, size) => D.speed.find((r) => r.method === m && r.device === dev && r.lr_size === size);
  const $ = (id) => root.querySelector("#" + id);
  const d0 = "DIV2K_test_c512", cnn = summary("edsr_lite_100ep", d0), bic = summary("bicubic", d0), dif = summary("diffusion_ddim10", d0);
  const slow = speed("diffusion_ddim10", "cuda", "256x256").ms_median / speed("edsr_lite_100ep", "cuda", "256x256").ms_median;
  root.innerHTML = `
  <div class="kpis">
    <div class="card kpi"><div class="v">93,75 %</div><div class="l">des pixels de l'image agrandie sont à deviner (15 sur 16)</div></div>
    <div class="card kpi"><div class="v">${sgn(cnn.psnr - bic.psnr, 2)} dB</div><div class="l">gain de fidélité (PSNR) du CNN sur le bicubique · DIV2K</div></div>
    <div class="card kpi"><div class="v">−${fr((1 - dif.lpips / cnn.lpips) * 100, 0)} %</div><div class="l">d'erreur perçue (LPIPS) avec la diffusion, par rapport au CNN</div></div>
    <div class="card kpi"><div class="v">×${fr(slow, 0)}</div><div class="l">plus lente : la diffusion face au CNN (GPU, entrée 256×256)</div></div>
  </div>
  <div class="dash">
    <div class="card"><h2>Fidélité ou réalisme ?</h2><p class="sub">PSNR ↑ (fidélité au pixel) contre LPIPS ↓ (ressemblance perçue). Aucune méthode n'est en haut à droite.</p>
      <div class="controls" id="pd-ctl"></div><div class="chart" id="pd"></div>
      <details class="data"><summary>Voir les données</summary><div id="pd-tbl"></div></details></div>
    <div class="card"><h2>Qualité contre temps de calcul</h2><p class="sub">Axe horizontal logarithmique : chaque graduation = 10 fois plus lent.</p>
      <div class="controls" id="sp-ctl"></div><div class="chart" id="sp"></div></div>
    <div class="card wide"><h2>Image par image : l'écart est-il réel ?</h2><p class="sub">Chaque point est une image de test. Le bootstrap (10 000 tirages, calculé dans le navigateur) estime l'incertitude de l'écart moyen.</p>
      <div class="controls" id="pr-ctl"></div>
      <div class="g2"><div><div class="chart-title" id="strip-t"></div><div class="chart" id="strip"></div></div>
        <div><div class="chart-title">Distribution bootstrap de l'écart moyen</div><div class="chart" id="boot"></div></div></div>
      <div class="verdict" id="verdict"></div></div>
    <div class="card wide"><h2>Coût d'une minute de vidéo</h2><p class="sub">24 images/s, soit 1 440 images agrandies une par une (temps mesurés).</p><div id="video"></div></div>
    <div class="card wide"><h2>Diffusion : nombre d'étapes</h2><p class="sub">Plus d'étapes : plus réaliste, moins fidèle, plus lent.</p>
      <div class="g3"><div><div class="chart-title">PSNR (dB) ↑</div><div class="chart small" id="st-p"></div></div>
        <div><div class="chart-title">LPIPS ↓</div><div class="chart small" id="st-l"></div></div>
        <div><div class="chart-title">Temps GPU (estimé)</div><div class="chart small" id="st-t"></div></div></div></div>
    <div class="card wide"><h2>Entraînement</h2><p class="sub">Le CNN progresse jusqu'au bout ; le GAN culmine à l'époque 10, son discriminateur domine ensuite.</p>
      <div class="g4" id="train"></div></div>
    <div class="card wide"><h2>Exemples visuels</h2><p class="sub">Zooms produits pendant l'évaluation. Cliquez pour agrandir.</p><div class="gallery" id="gal"></div><div id="hal"></div></div>
  </div>`;

  // ---- 1. PSNR / LPIPS
  const pd = { d: d0 };
  function renderPD() {
    const d = pd.d, f = frame($("pd"), 330, { t: 22, r: 100, b: 48, l: 58 });
    const pts = KEYS.map((k) => ({ k, s: summary(k, d), cp: ci(k, d, "psnr"), cl: ci(k, d, "lpips") }));
    const [xl, xh] = extent(pts.flatMap((p) => p.cl ? [p.cl.ci95_low, p.cl.ci95_high] : [p.s.lpips]), 0.12);
    const [yl, yh] = extent(pts.flatMap((p) => p.cp ? [p.cp.ci95_low, p.cp.ci95_high] : [p.s.psnr]), 0.12);
    const x = lin(xh, xl, f.x0, f.x1), y = lin(yl, yh, f.y0, f.y1), xt = niceTicks(xl, xh, 5), yt = niceTicks(yl, yh, 5);
    axes(f, { x, y, xt, yt, xf: (v) => fr(v, decimals(xt)), yf: (v) => fr(v, decimals(yt)), xl: "LPIPS (plus réaliste →)", yl: "PSNR (dB) ↑" });
    T(f.svg, f.x1, f.y1 - 6, "idéal ↗", "lbl-2", "end");
    const labels = [];
    for (const p of pts) {
      const c = col(p.k), cx = x(p.s.lpips), cy = y(p.s.psnr);
      if (p.cl) S("line", { x1: x(p.cl.ci95_low), x2: x(p.cl.ci95_high), y1: cy, y2: cy, stroke: c, "stroke-width": 2, opacity: .5, "stroke-linecap": "round" }, f.svg);
      if (p.cp) S("line", { x1: cx, x2: cx, y1: y(p.cp.ci95_low), y2: y(p.cp.ci95_high), stroke: c, "stroke-width": 2, opacity: .5, "stroke-linecap": "round" }, f.svg);
      const hit = S("circle", { cx, cy, r: 16, fill: "transparent" }, f.svg); dot(f.svg, cx, cy, c).style.pointerEvents = "none";
      hover(hit, `<div class="tt-h">${M[p.k].name} — ${d}</div>` + row("PSNR", fr(p.s.psnr, 2) + " dB" + (p.cp ? ` [${fr(p.cp.ci95_low, 2)} ; ${fr(p.cp.ci95_high, 2)}]` : "")) +
        row("SSIM", fr(p.s.ssim, 3)) + row("LPIPS", fr(p.s.lpips, 3) + (p.cl ? ` [${fr(p.cl.ci95_low, 3)} ; ${fr(p.cl.ci95_high, 3)}]` : "")) + row("Images", p.s.n_images));
      labels.push({ x: cx + 10, y: cy - 10, text: M[p.k].short });
    }
    for (const l of placeLabels(labels)) T(f.svg, l.x, l.y, l.text);
    $("pd-tbl").innerHTML = tableHTML(["Méthode", "PSNR", "IC 95 %", "SSIM", "LPIPS", "IC 95 %"], pts.map((p) => [M[p.k].name, fr(p.s.psnr, 2),
      p.cp ? `${fr(p.cp.ci95_low, 2)} – ${fr(p.cp.ci95_high, 2)}` : "–", fr(p.s.ssim, 3), fr(p.s.lpips, 3), p.cl ? `${fr(p.cl.ci95_low, 3)} – ${fr(p.cl.ci95_high, 3)}` : "–"]));
  }
  seg($("pd-ctl"), "", DATASETS, pd.d, (v) => { pd.d = v; renderPD(); });

  // ---- 2. vitesse + vidéo
  const sp = { dev: "cuda", size: "256x256", metric: "lpips" };
  function renderSpeed() {
    const mt = METRICS[sp.metric], f = frame($("sp"), 330, { t: 20, r: 96, b: 48, l: 58 });
    const pts = KEYS.map((k) => ({ k, s: summary(k, d0), q: speed(k, sp.dev, sp.size) })).filter((p) => p.q);
    const ms = pts.map((p) => p.q.ms_median), lo = Math.pow(10, Math.floor(Math.log10(Math.min(...ms)))), hi = Math.pow(10, Math.ceil(Math.log10(Math.max(...ms))));
    const x = logS(lo, hi, f.x0, f.x1), [yl, yh] = extent(pts.map((p) => p.s[sp.metric]), 0.18);
    const y = mt.dir > 0 ? lin(yl, yh, f.y0, f.y1) : lin(yh, yl, f.y0, f.y1), yt = niceTicks(yl, yh, 5), xt = [];
    for (let v = lo; v <= hi * 1.0001; v *= 10) xt.push(v);
    axes(f, { x, y, xt, yt, xf: msFmt, yf: (v) => fr(v, decimals(yt)), xl: `temps par image (${sp.dev === "cuda" ? "GPU T4" : "CPU"}, entrée ${sp.size.replace("x", "×")})`, yl: `${mt.name} — mieux ↑` });
    const labels = [];
    for (const p of pts) {
      const cx = x(p.q.ms_median), cy = y(p.s[sp.metric]);
      const hit = S("circle", { cx, cy, r: 16, fill: "transparent" }, f.svg); dot(f.svg, cx, cy, col(p.k), 8).style.pointerEvents = "none";
      hover(hit, `<div class="tt-h">${M[p.k].name}</div>` + row("Temps médian", msFmt(p.q.ms_median)) + row("Images / s", fr(1000 / p.q.ms_median, p.q.ms_median > 1000 ? 2 : 0)) +
        row("Mémoire GPU", p.q.peak_mem_mb ? fr(p.q.peak_mem_mb, 0) + " Mo" : "–") + row("Paramètres", fr(p.q.params_m, 2) + " M"));
      labels.push({ x: cx + 12, y: cy + 4, text: M[p.k].short });
    }
    for (const l of placeLabels(labels)) T(f.svg, l.x, l.y, l.text);
    const miss = KEYS.filter((k) => !speed(k, sp.dev, sp.size));
    if (miss.length) T(f.svg, f.x0 + 4, f.y1 + 2, `non mesuré : ${miss.map((k) => M[k].short).join(", ")}`, "lbl-2");
    const tot = pts.map((p) => p.q.ms_median * 1440), lmax = Math.log10(Math.max(...tot)), lmin = Math.log10(Math.min(...tot)) - .5;
    $("video").innerHTML = pts.map((p, i) => `<div class="calc-row"><span><span class="swatch" style="background:${col(p.k)}"></span>${M[p.k].short}</span>
      <div class="calc-bar" style="width:${4 + 96 * (Math.log10(tot[i]) - lmin) / (lmax - lmin)}%;background:${col(p.k)}"></div><span class="calc-val">${durFmt(tot[i])}</span></div>`).join("") +
      `<p class="muted small">Barres en échelle logarithmique · ${sp.dev === "cuda" ? "GPU" : "CPU"}, entrée ${sp.size.replace("x", "×")} (réglages du graphique voisin).</p>`;
  }
  const sc = $("sp-ctl");
  seg(sc, "", [["cuda", "GPU"], ["cpu", "CPU"]], sp.dev, (v) => { sp.dev = v; renderSpeed(); });
  seg(sc, "", [["64x64", "64×64"], ["256x256", "256×256"]], sp.size, (v) => { sp.size = v; renderSpeed(); });
  seg(sc, "", [["lpips", "LPIPS"], ["psnr", "PSNR"], ["ssim", "SSIM"]], sp.metric, (v) => { sp.metric = v; renderSpeed(); });

  // ---- 3. image par image + bootstrap
  const pr = { a: "diffusion_ddim10", b: "edsr_gan", d: d0, metric: "lpips", seed: 1 };
  function renderPair() {
    const { a, b, d, metric } = pr, mt = METRICS[metric];
    if (a === b) { $("strip").innerHTML = $("boot").innerHTML = ""; $("verdict").textContent = "Choisissez deux méthodes différentes."; return; }
    const B = new Map(D.per_image.filter((r) => r.method === b && r.dataset === d).map((r) => [r.image, r]));
    const rows = D.per_image.filter((r) => r.method === a && r.dataset === d && B.has(r.image)).map((r) => ({ image: r.image, va: r[metric], vb: B.get(r.image)[metric], diff: r[metric] - B.get(r.image)[metric] }));
    const diffs = rows.map((r) => r.diff), n = diffs.length, mean = diffs.reduce((s, v) => s + v, 0) / n, wins = diffs.filter((v) => v * mt.dir > 0).length;
    $("strip-t").textContent = `Écart ${mt.name} par image : ${M[a].short} − ${M[b].short}`;
    const f = frame($("strip"), 270, { t: 32, r: 16, b: 44, l: 16 });
    const [lo, hi] = extent([...diffs, 0], .1), x = lin(lo, hi, f.x0, f.x1), xt = niceTicks(lo, hi, 6);
    axes(f, { x, y: () => 0, xt, yt: [], xf: (v) => sgn(v, decimals(xt)), yf: () => "" });
    S("line", { x1: x(0), x2: x(0), y1: f.y1 - 10, y2: f.y0, class: "zero" }, f.svg);
    const side = mt.dir > 0 ? 1 : -1;
    T(f.svg, x(0) + side * 8, f.y1 - 14, side > 0 ? `${M[a].short} mieux →` : `← ${M[a].short} mieux`, "lbl-2", side > 0 ? "start" : "end");
    T(f.svg, x(0) - side * 8, f.y1 - 14, side > 0 ? `← ${M[b].short} mieux` : `${M[b].short} mieux →`, "lbl-2", side > 0 ? "end" : "start");
    const r = n > 30 ? 5 : 7, placed = [], mid = (f.y0 + f.y1) / 2 + 4;
    rows.slice().sort((p, q) => p.diff - q.diff).forEach((p) => {
      const cx = x(p.diff); let k = 0, cy = mid;
      const free = (yy) => placed.every((q) => (q.x - cx) ** 2 + (q.y - yy) ** 2 >= (2 * r + 1) ** 2);
      while (!free(cy) && k < 60) { k++; cy = mid + (k % 2 ? -1 : 1) * Math.ceil(k / 2) * (r + 1); }
      placed.push({ x: cx, y: cy });
      hover(dot(f.svg, cx, cy, col(p.diff * mt.dir > 0 ? a : b), r), `<div class="tt-h">${p.image}</div>` + row(M[a].short, fr(p.va, mt.nd)) + row(M[b].short, fr(p.vb, mt.nd)) + row("Écart", sgn(p.diff, mt.nd + 1)));
    });
    const rnd = mulberry32(pr.seed), N = 10000, means = new Float64Array(N);
    for (let i = 0; i < N; i++) { let s = 0; for (let j = 0; j < n; j++) s += diffs[(rnd() * n) | 0]; means[i] = s / n; }
    means.sort(); const blo = means[Math.floor(.025 * N)], bhi = means[Math.floor(.975 * N) - 1];
    const g = frame($("boot"), 270, { t: 32, r: 16, b: 44, l: 16 });
    const [l2, h2] = extent([means[0], means[N - 1], 0], .06), bx = lin(l2, h2, g.x0, g.x1), bt = niceTicks(l2, h2, 5);
    const bins = 40, cnt = new Array(bins).fill(0), w = (h2 - l2) / bins;
    for (const v of means) cnt[Math.min(bins - 1, Math.max(0, Math.floor((v - l2) / w)))]++;
    const by = lin(0, Math.max(...cnt) * 1.1, g.y0, g.y1);
    axes(g, { x: bx, y: by, xt: bt, yt: [], xf: (v) => sgn(v, decimals(bt) + 1), yf: () => "" });
    S("rect", { x: bx(blo), y: g.y1, width: bx(bhi) - bx(blo), height: g.y0 - g.y1, fill: col(a), opacity: .1 }, g.svg);
    cnt.forEach((c, i) => { const c0 = l2 + (i + .5) * w, inside = c0 >= blo && c0 <= bhi;
      if (c) S("rect", { x: bx(l2 + i * w) + 1, y: by(c), width: Math.max(1, bx(l2 + (i + 1) * w) - bx(l2 + i * w) - 2), height: g.y0 - by(c), rx: 1.5, fill: inside ? col(a) : css("--text-muted"), opacity: inside ? .85 : .4 }, g.svg); });
    S("line", { x1: bx(0), x2: bx(0), y1: g.y1 - 10, y2: g.y0, class: "zero" }, g.svg);
    T(g.svg, bx(0), g.y1 - 14, "0 = aucun écart", "lbl-2", "middle"); T(g.svg, (bx(blo) + bx(bhi)) / 2, g.y1 + 12, "IC 95 %", "lbl-2", "middle");
    const net = blo > 0 || bhi < 0, aB = mean * mt.dir > 0;
    $("verdict").innerHTML = (net ? `<b>Écart net</b> en ${mt.name}, en faveur de : <b>${aB ? M[a].short : M[b].short}</b>. ` : `<b>Pas d'écart net</b> : l'intervalle contient 0. `) +
      `${M[a].short} gagne sur <b>${wins}/${n}</b> images · écart moyen ${sgn(mean, mt.nd + 1)} · IC 95 % [${sgn(blo, mt.nd + 1)} ; ${sgn(bhi, mt.nd + 1)}]` +
      (n < 10 ? " · <i>seulement " + n + " images : peu fiable</i>" : "") + ` <button class="ghost" id="reboot" style="margin-left:8px">Relancer le bootstrap</button>`;
    $("reboot").onclick = () => { pr.seed++; renderPair(); };
  }
  const pc = $("pr-ctl"), opts = KEYS.map((k) => [k, M[k].name]);
  select(pc, "A", opts, pr.a, (v) => { pr.a = v; renderPair(); });
  select(pc, "contre B", opts, pr.b, (v) => { pr.b = v; renderPair(); });
  seg(pc, "", DATASETS, pr.d, (v) => { pr.d = v; renderPair(); });
  seg(pc, "", [["lpips", "LPIPS"], ["psnr", "PSNR"], ["ssim", "SSIM"]], pr.metric, (v) => { pr.metric = v; renderPair(); });

  // ---- 4. étapes DDIM
  function lineChart(c, series, { xf, yf, marks = [] }) {
    const f = frame(c, 210, { t: 14, r: 52, b: 40, l: 50 });
    const xs = series.flatMap((s) => s.pts.map((p) => p[0])), ys = series.flatMap((s) => s.pts.map((p) => p[1]));
    const x = logS(Math.min(...xs) / 1.25, Math.max(...xs) * 1.25, f.x0, f.x1), [a, b] = extent(ys, .15), y = lin(a, b, f.y0, f.y1), yt = niceTicks(a, b, 4);
    axes(f, { x, y, xt: [...new Set(xs)].sort((p, q) => p - q), yt, xf, yf: yf || ((v) => fr(v, decimals(yt))), xl: "étapes" });
    for (const mk of marks) { S("line", { x1: x(mk), x2: x(mk), y1: f.y1, y2: f.y0, class: "zero" }, f.svg); }
    for (const s of series) {
      S("path", { d: s.pts.map((p, i) => (i ? "L" : "M") + x(p[0]) + "," + y(p[1])).join(""), fill: "none", stroke: s.color, "stroke-width": 2, "stroke-dasharray": s.dash || null }, f.svg);
      for (const p of s.pts) hover(dot(f.svg, x(p[0]), y(p[1]), s.color, 4.5), s.tip(p));
      const l = s.pts[s.pts.length - 1]; T(f.svg, x(l[0]) + 8, y(l[1]) + 4, s.name);
    }
  }
  function renderSteps() {
    const c = col("diffusion_ddim10");
    const ser = (k, nd) => [["Set5", null], ["Set14", "5 4"]].map(([d, dash]) => ({ name: d, color: c, dash,
      pts: D.steps.filter((r) => r.dataset === d).sort((p, q) => p.steps - q.steps).map((r) => [r.steps, r[k]]),
      tip: (p) => `<div class="tt-h">${d} — ${p[0]} étapes</div>` + row(METRICS[k].name, fr(p[1], nd)) }));
    lineChart($("st-p"), ser("psnr", 2), { xf: (v) => v, marks: [10] });
    lineChart($("st-l"), ser("lpips", 3), { xf: (v) => v, marks: [10] });
    const ms10 = speed("diffusion_ddim10", "cuda", "64x64").ms_median;
    lineChart($("st-t"), [{ name: "estimé", color: c, dash: "2 3", pts: [5, 10, 20, 50].map((s) => [s, ms10 / 10 * s]),
      tip: (p) => `<div class="tt-h">${p[0]} étapes</div>` + row("Estimé (entrée 64×64)", msFmt(p[1])) + row("Mesuré à 10 étapes", msFmt(ms10)) }], { xf: (v) => v, yf: msFmt, marks: [10] });
  }

  // ---- 5. entraînement
  function renderTrain() {
    const box = $("train"); box.innerHTML = "";
    const panels = [
      ["CNN · PSNR de validation (dB) ↑", D.train.cnn.filter((r) => r.val_psnr != null).map((r) => [r.epoch, r.val_psnr]), "époque", "edsr_lite_100ep", "max", 3],
      ["GAN · LPIPS de validation ↓ (écarts < 0,01)", D.train.gan.filter((r) => r.val_lpips != null).map((r) => [r.epoch, r.val_lpips]), "époque", "edsr_gan", "min", 4],
      ["GAN · perte du discriminateur", D.train.gan.map((r) => [r.epoch, r.d]), "époque", "edsr_gan", null, 3],
      ["Diffusion · LPIPS de validation ↓", D.train.diffusion.map((r) => [r.it, r.val_lpips]), "itération", "diffusion_ddim10", "min", 4],
    ];
    for (const [title, pts, xl, m, best, nd] of panels) {
      const w = document.createElement("div"); w.innerHTML = `<div class="chart-title">${title}</div>`;
      const c = document.createElement("div"); c.className = "chart small"; w.appendChild(c); box.appendChild(w);
      const f = frame(c, 210, { t: 22, r: 18, b: 40, l: 54 });
      const xs = pts.map((p) => p[0]), ys = pts.map((p) => p[1]);
      const x = lin(Math.min(...xs), Math.max(...xs), f.x0, f.x1), [a, b] = extent(ys, .15), y = lin(a, b, f.y0, f.y1), xt = niceTicks(Math.min(...xs), Math.max(...xs), 5), yt = niceTicks(a, b, 4);
      axes(f, { x, y, xt, yt, xf: (v) => v.toLocaleString("fr-FR"), yf: (v) => fr(v, decimals(yt)), xl });
      S("path", { d: pts.map((p, i) => (i ? "L" : "M") + x(p[0]) + "," + y(p[1])).join(""), fill: "none", stroke: col(m), "stroke-width": 2 }, f.svg);
      if (best) { const i = ys.indexOf(best === "max" ? Math.max(...ys) : Math.min(...ys)), right = x(xs[i]) > (f.x0 + f.x1) / 2;
        dot(f.svg, x(xs[i]), y(ys[i]), col(m), 5.5); T(f.svg, x(xs[i]) + (right ? -9 : 9), y(ys[i]) - 9, `meilleur : ${fr(ys[i], nd)} (${xl} ${xs[i].toLocaleString("fr-FR")})`, "lbl", right ? "end" : "start"); }
      const cross = S("line", { y1: f.y1, y2: f.y0, stroke: css("--text-secondary"), opacity: 0 }, f.svg), mk = S("circle", { r: 4.5, fill: col(m), stroke: css("--surface-1"), "stroke-width": 2, opacity: 0 }, f.svg);
      const hit = S("rect", { x: f.x0, y: f.y1, width: f.x1 - f.x0, height: f.y0 - f.y1, fill: "transparent" }, f.svg);
      hit.addEventListener("pointermove", (e) => {
        const pt = f.svg.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY; const xv = x.inv(pt.matrixTransform(f.svg.getScreenCTM().inverse()).x);
        let i = 0; xs.forEach((v, j) => { if (Math.abs(v - xv) < Math.abs(xs[i] - xv)) i = j; });
        cross.setAttribute("x1", x(xs[i])); cross.setAttribute("x2", x(xs[i])); cross.setAttribute("opacity", .5);
        mk.setAttribute("cx", x(xs[i])); mk.setAttribute("cy", y(ys[i])); mk.setAttribute("opacity", 1);
        showTip(e, `<div class="tt-h">${xl} ${xs[i].toLocaleString("fr-FR")}</div>` + row("valeur", fr(ys[i], nd)));
      });
      hit.addEventListener("pointerleave", () => { cross.setAttribute("opacity", 0); mk.setAttribute("opacity", 0); hideTip(); });
    }
  }

  // ---- 6. galerie + détails inventés
  function caption(n) {
    let m = n.match(/^zoom_halluc_\d+_(.+)_(\d+)\.png$/); if (m) return `${m[1]}, image ${m[2]} : zone où GAN et diffusion inventent le plus`;
    m = n.match(/^zoom_(.+?)_(\d+)_4methods\.png$/); if (m) return `${m[1].replace("div2k", "DIV2K").replace("set", "Set")}, image ${m[2]} : 4 méthodes et vérité`;
    m = n.match(/^card_(gan|diffusion)_(\d+)\.png$/); if (m) return `${m[1] === "gan" ? "GAN" : "Diffusion"} : zone suspecte n°${+m[2] + 1}`;
    return n;
  }
  function renderGallery() {
    const items = D.figures.map((n) => [`/api/figures/figures/${n}`, n]).concat(D.cards.map((n) => [`/api/figures/hallucinations/${n}`, n]));
    $("gal").innerHTML = items.map(([s, n]) => `<figure data-src="${s}"><img loading="lazy" src="${s}" alt="${caption(n)}"><figcaption>${caption(n)}</figcaption></figure>`).join("");
    $("gal").querySelectorAll("figure").forEach((fg) => fg.onclick = () => { const lb = document.getElementById("lightbox"); lb.querySelector("img").src = fg.dataset.src; lb.hidden = false; });
    if (!D.hallucinations.length) { $("hal").innerHTML = `<p class="muted small" style="margin-top:12px">Analyse des détails inventés (notebook 06) : pas encore lancée sur Kaggle.</p>`; return; }
    $("hal").innerHTML = `<div class="chart-title" style="margin-top:18px">Part des zones 64×64 où le modèle invente des détails</div><div class="chart" id="halc"></div>`;
    const keyMap = { edsr: "edsr_lite_100ep", gan: "edsr_gan", diffusion: "diffusion_ddim10" }, f = frame($("halc"), 280, { t: 20, r: 16, b: 40, l: 50 });
    const sets = DATASETS.map((d) => d[0]).filter((d) => D.hallucinations.some((r) => r.dataset === d));
    const ymax = Math.max(...D.hallucinations.map((r) => r.pct_flagged)) * 1.15 || 1, y = lin(0, ymax, f.y0, f.y1), band = (f.x1 - f.x0) / sets.length, bw = band / 4.2;
    axes(f, { x: (v) => v, y, xt: [], yt: niceTicks(0, ymax, 4), xf: () => "", yf: (v) => fr(v, 0) + " %" });
    sets.forEach((d, i) => { T(f.svg, f.x0 + band * (i + .5), f.y0 + 19, d, "lbl-2", "middle");
      ["edsr", "gan", "diffusion"].forEach((m, j) => { const r = D.hallucinations.find((q) => q.dataset === d && q.method === m); if (!r) return;
        const bx = f.x0 + band * i + band / 2 + (j - 1.5) * (bw + 2), v = r.pct_flagged;
        hover(S("rect", { x: bx, y: y(v), width: bw, height: Math.max(.5, f.y0 - y(v)), rx: 3, fill: col(keyMap[m]) }, f.svg),
          `<div class="tt-h">${M[keyMap[m]].short} — ${d}</div>` + row("Texture ajoutée", fr(r.pct_texture_added, 1) + " %") + row("Structure fausse", fr(r.pct_structure_wrong, 1) + " %"));
        T(f.svg, bx + bw / 2, y(v) - 5, fr(v, 0) + " %", "lbl-2", "middle"); }); });
  }

  const renderAll = () => { renderPD(); renderSpeed(); renderPair(); renderSteps(); renderTrain(); renderGallery(); };
  renderAll();
  return renderAll;                 // rappelé au changement de thème ou de taille
}
