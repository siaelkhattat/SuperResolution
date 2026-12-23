/* SuperRes Studio : navigation, écrans et dialogue avec l'API FastAPI. */
import { mountAnalytics, ENGINE_COLOR, fr, msFmt, hideTip } from "./charts.js";

const $ = (s, r = document) => r.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const view = $("#view");
const S = { health: null, engines: [], results: null, file: null, fileURL: null, fileSize: null, sample: false,
            mode: "upscale", engine: "cnn", steps: 10, seed: 0, unc: false, job: null, cmpJob: null, rerender: null,
            lib: null, libJobs: {}, library: null, autorun: false };

// ---------------------------------------------------------------- API
async function api(path, opts) {
  const r = await fetch(path, opts);
  const body = r.headers.get("content-type")?.includes("json") ? await r.json() : null;
  if (!r.ok) throw new Error(body?.detail ? (typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail)) : `erreur ${r.status}`);
  return body;
}
function toast(msg, err = false) {
  const t = document.createElement("div"); t.className = "toast" + (err ? " err" : ""); t.textContent = msg;
  $("#toasts").appendChild(t); setTimeout(() => t.remove(), err ? 7000 : 3500);
}
const color = (k) => `var(${ENGINE_COLOR[k]})`;
const eng = (k) => S.engines.find((e) => e.key === k);
const imgURL = (job, name, dl = false) => `/api/jobs/${job.id}/${name}.png${dl ? "?download=true" : ""}`;

// ---------------------------------------------------------------- statut serveur
async function refreshStatus() {
  try {
    [S.health, S.engines] = await Promise.all([api("/api/health"), api("/api/engines")]);
    const n = S.engines.filter((e) => e.available).length;
    $("#status-card").innerHTML = `
      <div class="st-row"><span class="pill ok">en ligne</span> serveur local</div>
      <div class="st-row">Calcul : <b>${S.health.device === "cuda" ? "GPU" : "CPU"}</b> · PyTorch ${esc(S.health.torch)}</div>
      <div class="st-row">Modèles prêts : <b>${n}/${S.engines.length}</b></div>
      ${S.engines.filter((e) => !e.available).length ? `<div class="st-row"><span class="pill bad">manquant</span> ${S.engines.filter((e) => !e.available).map((e) => esc(e.name)).join(", ")}</div>` : ""}`;
  } catch (e) {
    $("#status-card").innerHTML = `<div class="st-row"><span class="pill bad">hors ligne</span> serveur injoignable</div><div class="muted small">Lancer : <code>python -m app</code></div>`;
  }
}
async function refreshHistCount() {
  try { const j = await api("/api/jobs"); $("#hist-count").textContent = j.length || ""; } catch { /* serveur arrêté */ }
}

// ---------------------------------------------------------------- image d'exemple (dessinée, sans fichier)
function sampleBlob() {
  const c = document.createElement("canvas"); c.width = 320; c.height = 240; const g = c.getContext("2d");
  const sky = g.createLinearGradient(0, 0, 0, 240); sky.addColorStop(0, "#9fc9f2"); sky.addColorStop(1, "#f6e2c4"); g.fillStyle = sky; g.fillRect(0, 0, 320, 240);
  g.fillStyle = "#f2b84b"; g.beginPath(); g.arc(250, 60, 26, 0, 7); g.fill();
  g.fillStyle = "#4f6d7a"; g.beginPath(); g.moveTo(0, 170); g.lineTo(80, 90); g.lineTo(150, 160); g.lineTo(220, 100); g.lineTo(320, 175); g.lineTo(320, 240); g.lineTo(0, 240); g.fill();
  g.fillStyle = "#3d7a4a"; g.fillRect(0, 185, 320, 55);
  for (let i = 0; i < 18; i++) { g.strokeStyle = i % 2 ? "#2c5c37" : "#5d9a5c"; g.beginPath(); g.moveTo(i * 18, 240); g.lineTo(i * 18 + 9, 195); g.stroke(); }
  g.fillStyle = "#b5542e"; g.fillRect(40, 140, 60, 50); g.fillStyle = "#7a2f1b"; g.beginPath(); g.moveTo(34, 142); g.lineTo(70, 115); g.lineTo(106, 142); g.fill();
  g.fillStyle = "#fff6d6"; for (const [x, y] of [[50, 152], [78, 152]]) g.fillRect(x, y, 12, 12);
  g.strokeStyle = "#222"; g.lineWidth = 1; for (let i = 0; i < 9; i++) { g.beginPath(); g.moveTo(150 + i * 5, 200); g.lineTo(150 + i * 5, 232); g.stroke(); }
  g.fillStyle = "#111"; g.font = "bold 15px sans-serif"; g.fillText("SuperRes ×4", 180, 222); g.font = "9px sans-serif"; g.fillText("petit texte à retrouver", 180, 234);
  return new Promise((res) => c.toBlob(res, "image/png"));
}
async function setFile(file, sample = false, lib = null) {
  if (!file) return;
  if (!file.type.startsWith("image/")) { toast("Ce fichier n'est pas une image.", true); return; }
  if (S.fileURL) URL.revokeObjectURL(S.fileURL);
  S.file = file; S.sample = sample; S.lib = lib; S.fileURL = URL.createObjectURL(file);
  const im = new Image(); im.src = S.fileURL; await im.decode().catch(() => {});
  S.fileSize = [im.naturalWidth, im.naturalHeight];
}
function dropzone(onChange) {
  const d = document.createElement("div"); d.className = "drop"; d.tabIndex = 0;
  const inp = document.createElement("input"); inp.type = "file"; inp.accept = "image/*"; inp.hidden = true;
  const paint = () => {
    d.innerHTML = S.file ? `<img src="${S.fileURL}" alt="image choisie"><div class="file-meta"><span>${esc(S.sample ? "image d'exemple" : S.lib ? `${S.lib.set} · ${S.lib.name}` : S.file.name)}</span><span>${S.fileSize ? S.fileSize.join("×") + " px" : ""} · ${fr(S.file.size / 1024, 0)} Ko</span></div><div class="small" style="margin-top:6px">Cliquer ou déposer pour changer</div>`
      : `<div class="big">⇪</div><b>Déposez une image ici</b><div class="small">ou cliquez pour choisir (PNG, JPEG… 25 Mo max)</div>`;
    d.appendChild(inp);
  };
  d.onclick = () => inp.click(); d.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); inp.click(); } };
  inp.onchange = async () => { await setFile(inp.files[0]); paint(); onChange(); };
  d.ondragover = (e) => { e.preventDefault(); d.classList.add("over"); };
  d.ondragleave = () => d.classList.remove("over");
  d.ondrop = async (e) => { e.preventDefault(); d.classList.remove("over"); await setFile(e.dataTransfer.files[0]); paint(); onChange(); };
  paint();
  const wrap = document.createElement("div"); wrap.appendChild(d);
  const row = document.createElement("div"); row.className = "drop-actions";
  row.innerHTML = `<a class="ghost" href="#/bibliotheque">Bibliothèque</a><button class="ghost" type="button">Image d'exemple</button>`;
  row.querySelector("button").onclick = async () => { await setFile(new File([await sampleBlob()], "exemple.png", { type: "image/png" }), true); paint(); onChange(); };
  wrap.appendChild(row);
  return wrap;
}
function segCtl(options, value, onChange, cls = "full") {
  const s = document.createElement("div"); s.className = "seg " + cls;
  for (const [v, t] of options) {
    const b = document.createElement("button"); b.type = "button"; b.textContent = t; b.setAttribute("aria-pressed", String(v === value));
    b.onclick = () => { s.querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", "false")); b.setAttribute("aria-pressed", "true"); onChange(v); };
    s.appendChild(b);
  }
  return s;
}

// ---------------------------------------------------------------- estimation du temps
function lrSize(keys) {
  if (!S.fileSize) return null;
  const maxSide = Math.min(...keys.map((k) => eng(k)?.max_side ?? 384));
  let [w, h] = S.fileSize;
  if (S.mode === "test" && S.health?.device !== "cuda")      // sans GPU : zone centrale en pleine résolution
    return [Math.floor(Math.min(w, maxSide * 4) / 4), Math.floor(Math.min(h, maxSide * 4) / 4)];
  if (S.mode === "test") { w = Math.floor(w / 4); h = Math.floor(h / 4); }
  const f = Math.min(1, maxSide / Math.max(w, h));
  return [Math.max(1, Math.round(w * f)), Math.max(1, Math.round(h * f))];
}
function estimateMs(keys, unc = S.unc) {
  const lr = lrSize(keys); if (!lr) return null;
  const gpu = S.health?.device === "cuda"; let tot = 0;
  for (const k of keys) {
    const st = eng(k)?.stats; if (!st) continue;
    const ref = gpu ? st.gpu_ms_256 : st.cpu_ms_64, area = gpu ? 256 * 256 : 64 * 64;
    if (ref == null) continue;
    let ms = ref * (lr[0] * lr[1]) / area;
    if (k === "diffusion") ms *= S.steps / 10 * (unc ? 3 : 1);
    tot += ms;
  }
  return tot;
}

// ---------------------------------------------------------------- lancement et suivi d'un travail
async function launch(keys, onUpdate, extra = {}) {
  const fd = new FormData();
  fd.append("file", S.file, S.sample ? "exemple.png" : S.file.name);
  fd.append("engines", keys.join(",")); fd.append("mode", extra.mode ?? S.mode);
  fd.append("steps", S.steps); fd.append("seed", S.seed); fd.append("uncertainty", String(!!extra.unc));
  let job = await api("/api/jobs", { method: "POST", body: fd });
  if (S.lib) S.libJobs[job.id] = S.lib;
  onUpdate(job);
  while (job.state === "queued" || job.state === "running") {
    await new Promise((r) => setTimeout(r, 350));
    job = await api(`/api/jobs/${job.id}`);
    onUpdate(job);
  }
  refreshHistCount(); refreshStatus();
  if (job.state === "error") throw new Error(job.message);
  return job;
}
function progressHTML(job) {
  return `<div class="progress-wrap"><div class="progress-box"><h3 style="margin:0">Calcul en cours</h3>
    <div class="bar"><div style="width:${Math.round(job.progress * 100)}%"></div></div>
    <div class="muted small">${esc(job.message)} · ${Math.round(job.progress * 100)} %</div></div></div>`;
}

// ---------------------------------------------------------------- comparateur avant / après
function labelOf(job, name) {
  if (name === "lr_view") return `Entrée (${job.input.lr.join("×")} px, pixels agrandis)`;
  if (name === "hr") return job.zone && !job.zone.full ? "Zone originale (vérité)" : "Original (vérité)";
  if (name === "uncertainty") return "Carte d'incertitude";
  return job.results.find((r) => r.engine === name)?.name ?? name;
}
// mode Tester sans GPU : la vérité est une zone découpée au centre, en pleine résolution
const notesOf = (job) => job.notes.filter((n) => !n.startsWith("zone testée"));
function zoneHTML(job) {
  const z = job.zone; if (!z) return "";
  const [W, H] = z.image, k = 96 / Math.max(W, H), pct = (a, b) => (100 * a / b).toFixed(2) + "%";
  const slow = job.engines.reduce((a, b) => ((eng(b)?.max_side ?? 1e9) < (eng(a)?.max_side ?? 1e9) ? b : a));
  const lim = eng(slow)?.max_side;
  const map = `<div class="zone-map" style="width:${Math.round(W * k)}px;height:${Math.round(H * k)}px">
    <i style="left:${pct(z.x, W)};top:${pct(z.y, H)};width:${pct(z.w, W)};height:${pct(z.h, H)}"></i></div>`;
  if (z.full) return `<div class="zone-box">${map}<div><b>Image entière testée (${W}×${H} px)</b><br>
    <span class="muted">Assez petite pour le processeur : rien n'a été découpé ni réduit avant le test.</span></div></div>`;
  return `<div class="zone-box">${map}<div><b>Zone testée : ${z.w}×${z.h} px, au centre de votre image (${W}×${H} px)</b>
    · coin haut-gauche x = ${z.x}, y = ${z.y}<br><span class="muted">Pas de GPU : ${esc(eng(slow)?.name ?? slow)} est limité à ${lim} px
    par côté pour la petite image, donc la zone fait au plus ${lim * 4} px. Elle est découpée en <b>pleine résolution</b> (pas réduite),
    réduite ÷4 puis reconstruite ×4 par chaque méthode, et les notes la comparent à la zone originale. Même zone pour toutes les méthodes.</span></div></div>`;
}
function viewer(job, left, right) {
  const box = document.createElement("div");
  const names = ["lr_view", ...job.results.map((r) => r.engine), ...(job.images.includes("hr") ? ["hr"] : []), ...(job.images.includes("uncertainty") ? ["uncertainty"] : [])];
  const opts = (sel) => names.map((n) => `<option value="${n}" ${n === sel ? "selected" : ""}>${esc(labelOf(job, n))}</option>`).join("");
  box.innerHTML = `<div class="cmp-bar"><label class="ctl-label">Gauche <select class="sl">${opts(left)}</select></label>
      <label class="ctl-label">Droite <select class="sr">${opts(right)}</select></label>
      <span class="ctl-label">Zoom</span><span class="zoom"></span><span class="spacer"></span>
      <a class="dl" href="${imgURL(job, right, true)}">Télécharger l'image de droite</a></div>
    <div class="compare" style="--ar:${job.input.out[0] / job.input.out[1]}">
      <img class="l" alt=""><img class="r" alt=""><div class="split"></div><span class="tag l"></span><span class="tag r2"></span></div>
    <div class="muted small" style="margin-top:6px">Glissez sur l'image pour déplacer la séparation. Avec le zoom, la loupe suit la souris.</div>`;
  const cmp = $(".compare", box), L = $("img.l", box), R = $("img.r", box), dl = $(".dl", box);
  let z = 1;
  const set = () => {
    const l = $(".sl", box).value, r = $(".sr", box).value;
    L.src = imgURL(job, l); R.src = imgURL(job, r); dl.href = imgURL(job, r, true);
    $(".tag.l", box).textContent = labelOf(job, l); $(".tag.r2", box).textContent = labelOf(job, r);
  };
  $(".sl", box).onchange = set; $(".sr", box).onchange = set; set();
  $(".zoom", box).appendChild(segCtl([[1, "1×"], [2, "2×"], [4, "4×"]], 1, (v) => { z = v; [L, R].forEach((i) => i.style.transform = `scale(${z})`); }, ""));
  let drag = false;
  const move = (e) => {
    const b = cmp.getBoundingClientRect(), px = (e.clientX - b.left) / b.width, py = (e.clientY - b.top) / b.height;
    if (drag) cmp.style.setProperty("--split", Math.min(100, Math.max(0, px * 100)) + "%");
    if (z > 1) [L, R].forEach((i) => i.style.transformOrigin = `${px * 100}% ${py * 100}%`);
  };
  cmp.addEventListener("pointerdown", (e) => { drag = true; cmp.setPointerCapture(e.pointerId); move(e); });
  cmp.addEventListener("pointermove", move);
  cmp.addEventListener("pointerup", () => drag = false);
  box.setSides = (l, r) => { $(".sl", box).value = l; $(".sr", box).value = r; set(); };
  return box;
}
function chips(job, res) {
  const out = [`<span class="chip">Temps <b>${msFmt(res.ms)}</b></span>`, `<span class="chip">${job.input.lr.join("×")} → <b>${job.input.out.join("×")}</b> px</span>`];
  if (res.metrics) {
    out.push(`<span class="chip">PSNR <b>${fr(res.metrics.psnr, 2)} dB</b></span>`, `<span class="chip">SSIM <b>${fr(res.metrics.ssim, 3)}</b></span>`);
    if (res.metrics.lpips != null) out.push(`<span class="chip">LPIPS <b>${fr(res.metrics.lpips, 3)}</b></span>`);
  }
  const k = kaggleOf(job)?.[res.engine];
  if (k && res.metrics) out.push(`<span class="chip ref" title="Mesuré sur Kaggle (GPU T4, image entière, mêmes modèles)">Kaggle : <b>${fr(k.psnr, 2)} dB</b> · LPIPS ${fr(k.lpips, 3)}</span>`);
  if (job.uncertainty != null && res.engine === "diffusion") out.push(`<span class="chip">Incertitude moyenne <b>${fr(job.uncertainty, 4)}</b></span>`);
  return out.join("");
}

// ================================================================ écran Studio
function renderStudio() {
  view.innerHTML = `<div class="ws"><div>
      <div class="card"><h2><span class="step">1</span>Image</h2><div id="dz"></div></div>
      <div class="card"><h2><span class="step">2</span>Objectif</h2><div id="mode"></div><p class="muted small" id="mode-help" style="margin:8px 0 0"></p></div>
      <div class="card"><h2><span class="step">3</span>Méthode</h2><div class="engines" id="engines"></div><div id="opts"></div></div>
      <div class="card"><button class="primary" id="go">Agrandir ×4</button><div class="estimate" id="est"></div></div>
    </div><div class="card result" id="result"></div></div>`;
  const help = { upscale: "L'image est agrandie 4 fois. Sans original plus grand, aucune note de qualité n'est possible.",
                 test: "L'image est d'abord réduite 4 fois, puis agrandie : on compare le résultat à l'original, avec les notes PSNR, SSIM et LPIPS si disponible. Sans GPU, on teste une zone centrale en pleine résolution si l'image est grande." };
  const refresh = () => {
    const can = S.file && eng(S.engine)?.available;
    $("#go").disabled = !can; $("#go").textContent = S.mode === "test" ? "Tester la qualité" : "Agrandir ×4";
    const ms = estimateMs([S.engine]), lr = lrSize([S.engine]);
    $("#est").innerHTML = !S.file ? "Choisissez d'abord une image." : `Entrée ${lr.join("×")} → sortie ${lr[0] * 4}×${lr[1] * 4} px` + (ms != null ? ` · durée estimée ≈ ${msFmt(ms)}` : "");
    $("#mode-help").textContent = help[S.mode];
  };
  $("#dz").appendChild(dropzone(refresh));
  $("#mode").appendChild(segCtl([["upscale", "Agrandir ×4"], ["test", "Tester la qualité"]], S.mode, (v) => { S.mode = v; refresh(); }));
  const paintEngines = () => {
    $("#engines").innerHTML = S.engines.map((e) => `<label class="engine ${e.key === S.engine ? "sel" : ""} ${e.available ? "" : "off"}" data-k="${e.key}">
      <input type="radio" name="eng" value="${e.key}" ${e.key === S.engine ? "checked" : ""} ${e.available ? "" : "disabled"}>
      <span><span class="nm"><span class="dot" style="background:${color(e.key)}"></span>${esc(e.name)}</span>
      <span class="tg">${e.available ? esc(e.tagline) : "Indisponible : fichier " + esc(e.file) + " absent"}</span></span>
      <span class="kp">${e.stats ? `PSNR ${fr(e.stats.psnr, 2)}<br>LPIPS ${fr(e.stats.lpips, 3)}` : ""}</span></label>`).join("");
    $("#engines").querySelectorAll("input").forEach((i) => i.onchange = () => { S.engine = i.value; paintEngines(); paintOpts(); refresh(); });
  };
  const paintOpts = () => {
    if (S.engine !== "diffusion") { $("#opts").innerHTML = ""; return; }
    $("#opts").innerHTML = `<div class="opts"><label>Étapes de débruitage : <b id="st-v">${S.steps}</b> (entraîné et évalué à 10)</label>
      <input type="range" id="st" min="1" max="50" value="${S.steps}">
      <div class="row"><label style="margin:0">Graine</label><input type="number" id="sd" value="${S.seed}" style="width:90px"><button class="ghost" id="rnd" type="button">Au hasard</button></div>
      <label class="check"><input type="checkbox" id="unc" ${S.unc ? "checked" : ""}> Carte d'incertitude (3 tirages, 3× plus long)</label></div>`;
    $("#st").oninput = (e) => { S.steps = +e.target.value; $("#st-v").textContent = S.steps; refresh(); };
    $("#sd").onchange = (e) => S.seed = +e.target.value || 0;
    $("#rnd").onclick = () => { S.seed = Math.floor(Math.random() * 10000); $("#sd").value = S.seed; };
    $("#unc").onchange = (e) => { S.unc = e.target.checked; refresh(); };
  };
  paintEngines(); paintOpts(); refresh();
  const result = $("#result");
  const showJob = (job) => {
    const res = job.results.find((r) => r.engine !== "bicubic") ?? job.results[0];
    result.innerHTML = `<div class="res-head"><h2 style="margin:0">${esc(res.name)}</h2><div class="chips">${chips(job, res)}</div></div>`;
    const right = res.engine, left = job.images.includes("hr") ? "hr" : "lr_view";
    result.appendChild(viewer(job, left, right));
    result.insertAdjacentHTML("beforeend", zoneHTML(job));
    if (notesOf(job).length) result.insertAdjacentHTML("beforeend", `<div class="notes">${notesOf(job).map(esc).join(" · ")}</div>`);
    if (job.images.includes("uncertainty")) result.insertAdjacentHTML("beforeend", `<p class="muted small">Carte d'incertitude : plus c'est foncé, plus les 3 tirages diffèrent. Ces zones sont <b>inventées</b> par le modèle (choisissez-la à gauche ou à droite).</p>`);
  };
  const empty = () => result.innerHTML = `<div class="empty"><div><div class="ill"><i></i><i></i></div><h3>Votre résultat apparaîtra ici</h3>
    <div>Choisissez une image, un objectif et une méthode, puis lancez le calcul.<br>Le curseur avant / après permet de juger le gain.</div></div></div>`;
  if (S.job && S.job.state === "done") showJob(S.job); else empty();
  if (S.autorun) { S.autorun = false; if (!$("#go").disabled) setTimeout(() => $("#go").click(), 50); }
  $("#go").onclick = async () => {
    $("#go").disabled = true;
    try {
      const job = await launch([S.engine], (j) => { if (j.state !== "done") result.innerHTML = progressHTML(j); }, { unc: S.unc && S.engine === "diffusion" });
      S.job = job; if (location.hash.startsWith("#/studio") || location.hash === "") showJob(job);
      toast("Terminé : " + job.results[0].name);
    } catch (e) { toast(e.message, true); empty(); }
    refresh();
  };
}

// ================================================================ écran Comparer
function renderCompare() {
  view.innerHTML = `<div class="ws"><div>
      <div class="card"><h2><span class="step">1</span>Image</h2><div id="dz"></div></div>
      <div class="card"><h2><span class="step">2</span>Objectif</h2><div id="mode"></div>
        <p class="muted small" style="margin:8px 0 0">« Tester » réduit puis agrandit l'image : chaque méthode reçoit une note face à l'original. Sans GPU, une grande image est testée sur une zone centrale en pleine résolution, la même pour toutes.</p></div>
      <div class="card"><h2><span class="step">3</span>Méthodes</h2><div class="engines" id="engines"></div>
        <div class="opts small muted">La diffusion utilise ${S.steps} étapes (réglage du Studio).</div></div>
      <div class="card"><button class="primary" id="go">Comparer</button><div class="estimate" id="est"></div></div>
    </div><div class="card result" id="result"></div></div>`;
  const picked = new Set(S.engines.filter((e) => e.available).map((e) => e.key));
  let mode = S.mode === "upscale" && !S.cmpJob ? "test" : S.mode;
  const refresh = () => {
    const keys = [...picked];
    $("#go").disabled = !S.file || keys.length < 2;
    const prev = S.mode; S.mode = mode; const ms = estimateMs(keys, false), lr = keys.length ? lrSize(keys) : null; S.mode = prev;
    $("#est").innerHTML = !S.file ? "Choisissez d'abord une image." : keys.length < 2 ? "Choisissez au moins 2 méthodes."
      : `Entrée ${lr.join("×")} px (même taille pour toutes)` + (ms != null ? ` · durée estimée ≈ ${msFmt(ms)}` : "");
  };
  $("#dz").appendChild(dropzone(refresh));
  $("#mode").appendChild(segCtl([["test", "Tester la qualité"], ["upscale", "Agrandir ×4"]], mode, (v) => { mode = v; refresh(); }));
  $("#engines").innerHTML = S.engines.map((e) => `<label class="engine ${picked.has(e.key) ? "sel" : ""} ${e.available ? "" : "off"}">
    <input type="checkbox" value="${e.key}" ${picked.has(e.key) ? "checked" : ""} ${e.available ? "" : "disabled"}>
    <span><span class="nm"><span class="dot" style="background:${color(e.key)}"></span>${esc(e.name)}</span>
    <span class="tg">${e.available ? esc(e.tagline) : "fichier " + esc(e.file) + " absent"}</span></span><span class="kp"></span></label>`).join("");
  $("#engines").querySelectorAll("input").forEach((i) => i.onchange = () => { i.checked ? picked.add(i.value) : picked.delete(i.value); i.closest(".engine").classList.toggle("sel", i.checked); refresh(); });
  refresh();
  const result = $("#result");
  const show = (job) => {
    const hasM = job.results.some((r) => r.metrics);
    result.innerHTML = `<div class="res-head"><h2 style="margin:0">${job.results.length} méthodes sur la même image</h2>
      <div class="chips"><span class="chip">${job.input.lr.join("×")} → <b>${job.input.out.join("×")}</b> px</span></div></div>${zoneHTML(job)}
      ${notesOf(job).length ? `<div class="notes">${notesOf(job).map(esc).join(" · ")}</div>` : ""}<div id="vw"></div>
      <div class="grid-results" id="grid"></div><div id="rank" style="margin-top:16px"></div>`;
    const best = (k, dir) => hasM ? job.results.filter((r) => r.metrics?.[k] != null).reduce((a, b) => (dir * (b.metrics[k] - a.metrics[k]) > 0 ? b : a), job.results[0]).engine : null;
    const bP = best("psnr", 1), bL = best("lpips", -1), fast = job.results.reduce((a, b) => b.ms < a.ms ? b : a).engine;
    const first = job.results[0].engine, last = job.results[job.results.length - 1].engine;
    const vw = viewer(job, hasM ? "hr" : first, last); $("#vw").appendChild(vw);
    const cards = [...(hasM ? [{ engine: "hr", name: "Original (vérité)" }] : []), ...job.results];
    $("#grid").innerHTML = cards.map((r) => `<div class="rcard" data-k="${r.engine}"><img src="${imgURL(job, r.engine)}" alt="${esc(r.name)}" loading="lazy">
      <div class="b"><div class="n">${r.engine !== "hr" ? `<span class="dot" style="background:${color(r.engine)}"></span>` : ""}${esc(r.name)}</div>
      <div class="m">${r.ms != null ? msFmt(r.ms) : "référence"}${r.metrics ? ` · ${fr(r.metrics.psnr, 2)} dB` : ""}${r.metrics?.lpips != null ? ` · LPIPS ${fr(r.metrics.lpips, 3)}` : ""}</div></div></div>`).join("");
    let L = hasM ? "hr" : first, R = last;
    const mark = () => $("#grid").querySelectorAll(".rcard").forEach((c) => { c.classList.toggle("sel-l", c.dataset.k === L); c.classList.toggle("sel-r", c.dataset.k === R); });
    $("#grid").querySelectorAll(".rcard").forEach((c) => c.onclick = (e) => { if (e.shiftKey) L = c.dataset.k; else R = c.dataset.k; vw.setSides(L, R); mark(); });
    mark();
    const head = ["Méthode", "Temps", ...(hasM ? ["PSNR (dB) ↑", "SSIM ↑"] : []), ...(job.results.some((r) => r.metrics?.lpips != null) ? ["LPIPS ↓"] : [])];
    const cell = (v, isBest) => `<span class="${isBest ? "best" : ""}">${v}</span>`;
    $("#rank").innerHTML = `<table class="tbl"><thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>` + job.results.map((r) => `<tr>
      <td><span class="dot" style="background:${color(r.engine)};margin-right:6px"></span>${esc(r.name)}</td><td>${cell(msFmt(r.ms), r.engine === fast)}</td>
      ${hasM ? `<td>${cell(fr(r.metrics.psnr, 2), r.engine === bP)}</td><td>${fr(r.metrics.ssim, 3)}</td>` : ""}
      ${head.includes("LPIPS ↓") ? `<td>${cell(fr(r.metrics?.lpips, 3), r.engine === bL)}</td>` : ""}</tr>`).join("") + `</tbody></table>
      <p class="muted small">En vert : le meilleur de chaque colonne. Clic sur une vignette : image de droite · Maj + clic : image de gauche.
      ${hasM && !head.includes("LPIPS ↓") ? "LPIPS absent : installer le paquet <code>lpips</code> pour l'obtenir." : ""}
      Une seule image ne prouve rien : les moyennes sur les 69 images de test sont dans <a href="#/analyses">Analyses</a>.</p>`;
    const kg = kaggleOf(job);
    if (kg && hasM) $("#rank").insertAdjacentHTML("beforeend", `<div class="verdict small"><b>Mêmes images, mesurées sur Kaggle</b> (GPU, image entière) :
      ${job.results.filter((r) => kg[r.engine]).map((r) => `<span class="dot" style="background:${color(r.engine)};margin:0 4px 0 8px"></span>${esc(eng(r.engine)?.name ?? r.engine)} ${fr(kg[r.engine].psnr, 2)} dB · LPIPS ${fr(kg[r.engine].lpips, 3)}`).join("")}
      ${job.zone && !job.zone.full ? `<br>Ici, seule la zone centrale de ${job.zone.w}×${job.zone.h} px a été testée (pas de GPU) : les notes peuvent différer de celles de l'image entière.`
        : notesOf(job).length ? "<br>Ici l'image a été réduite pour aller vite sur CPU : les notes peuvent différer un peu." : ""}</div>`);
  };
  if (S.cmpJob) show(S.cmpJob);
  else result.innerHTML = `<div class="empty"><div><div class="ill"><i></i><i></i></div><h3>Comparer les méthodes côte à côte</h3>
    <div>Toutes les méthodes cochées traitent la même image.<br>Vous obtenez un classement, des notes et un curseur avant / après.</div></div></div>`;
  if (S.autorun) { S.autorun = false; if (!$("#go").disabled) setTimeout(() => $("#go").click(), 50); }
  $("#go").onclick = async () => {
    $("#go").disabled = true;
    try {
      const job = await launch([...picked], (j) => { if (j.state !== "done") result.innerHTML = progressHTML(j); }, { mode });
      S.cmpJob = job; if (location.hash.startsWith("#/comparer")) show(job); toast("Comparaison terminée");
    } catch (e) { toast(e.message, true); }
    refresh();
  };
}

// ================================================================ écran Analyses
async function renderAnalyses() {
  view.innerHTML = `<div class="card"><div class="muted">Chargement des résultats…</div></div>`;
  try { S.results ??= await api("/api/results"); }
  catch (e) { view.innerHTML = `<div class="card">Résultats indisponibles : ${esc(e.message)}</div>`; return; }
  if (!location.hash.startsWith("#/analyses")) return;
  view.innerHTML = `<div id="an"></div><p class="muted small" style="margin-top:16px">Chiffres tirés des tableaux de <code>results/tables/</code> (entraînement et évaluation sur Kaggle, GPU T4).
    Méthode : DIV2K 300/50/50, PSNR et SSIM sur la luminance avec bord de 4 px retiré, LPIPS (AlexNet).</p>`;
  S.rerender = mountAnalytics($("#an"), S.results);
}

// ================================================================ écran Modèles
function renderModels() {
  const desc = {
    bicubic: "Interpolation classique : chaque nouveau pixel est une moyenne pondérée de ses 16 voisins. Aucun apprentissage, sert de référence.",
    cnn: "Réseau de neurones convolutif (8 blocs résiduels, 64 canaux) entraîné à minimiser l'écart pixel à pixel (perte L1). Prédit la moyenne : fidèle mais un peu flou.",
    gan: "Même réseau que le CNN, affiné avec un discriminateur (PatchGAN) et une perte perceptuelle VGG19. Il apprend à produire des textures crédibles.",
    diffusion: "U-Net de débruitage conditionné par l'image bicubique : part d'un bruit et le retire en 10 étapes (DDIM). Le plus réaliste, et le plus lent.",
  };
  view.innerHTML = `<div class="models">${S.engines.map((e) => {
    const st = e.stats || {};
    return `<div class="card model"><div class="top"><h3><span class="dot" style="background:${color(e.key)}"></span>${esc(e.name)}</h3>
      <span class="state ${e.available ? "ok" : "off"}">${e.available ? (e.loaded ? "chargé en mémoire" : "prêt") : "fichier absent"}</span></div>
      <p>${desc[e.key]}</p><div class="kv">
      <span>Fichier</span><span>${e.file ? esc(e.file) + (e.size_mb ? ` (${fr(e.size_mb, 1)} Mo)` : "") : "aucun (calcul direct)"}</span>
      <span>Paramètres</span><span>${st.params_m ? fr(st.params_m, 2) + " M" : "0"}</span>
      <span>PSNR DIV2K ↑</span><span>${fr(st.psnr, 2)} dB</span><span>SSIM ↑</span><span>${fr(st.ssim, 3)}</span><span>LPIPS ↓</span><span>${fr(st.lpips, 3)}</span>
      <span>GPU T4, entrée 256²</span><span>${msFmt(st.gpu_ms_256)}</span><span>CPU, entrée 64²</span><span>${msFmt(st.cpu_ms_64)}</span>
      <span>Image max. ici (${S.health?.device === "cuda" ? "GPU" : "CPU"})</span><span>${e.max_side} px de côté</span></div></div>`;
  }).join("")}</div>
  ${S.engines.some((e) => !e.available) ? `<div class="card" style="margin-top:16px"><h2>Ajouter un modèle manquant</h2>
    <p class="muted small" style="margin:0">Téléchargez les fichiers <code>.pth</code> depuis l'onglet <i>Output</i> du notebook Kaggle, puis copiez-les dans
    <code>${esc(S.health?.checkpoints ?? "checkpoints/")}</code>. Rechargez ensuite la page : rien à relancer.</p></div>` : ""}`;
}

// ================================================================ écran Historique
async function renderHistory() {
  let list;
  try { list = await api("/api/jobs"); } catch (e) { view.innerHTML = `<div class="card">${esc(e.message)}</div>`; return; }
  if (!location.hash.startsWith("#/historique")) return;
  $("#hist-count").textContent = list.length || "";
  if (!list.length) { view.innerHTML = `<div class="card empty"><div><h3>Aucun calcul pour l'instant</h3><div>Les calculs de cette session apparaîtront ici. <a href="#/studio">Aller au Studio</a></div></div></div>`; return; }
  view.innerHTML = `<div class="card"><h2>Calculs de cette session <span class="muted small">(gardés en mémoire jusqu'à l'arrêt du serveur, 30 au plus)</span></h2>
    ${list.map((j) => {
      const thumb = j.images.includes(j.engines.at(-1)) ? j.engines.at(-1) : j.images.includes("lr") ? "lr" : null;
      const when = new Date(j.created * 1000).toLocaleTimeString("fr-FR", { hour: "2-digit", minute: "2-digit" });
      const st = j.state === "done" ? "" : j.state === "error" ? `<span class="state off">échec</span> ` : `<span class="state ok">${Math.round(j.progress * 100)} %</span> `;
      return `<div class="hist-row" data-id="${j.id}">${thumb ? `<img src="/api/jobs/${j.id}/${thumb}.png" alt="">` : "<span></span>"}
        <div><b>${esc(j.filename)}</b> · ${j.mode === "test" ? "test de qualité" : "agrandissement"}<div class="muted small">${st}${when} · ${j.engines.map((k) => esc(eng(k)?.name ?? k)).join(", ")}
        ${j.results.length ? " · " + j.results.map((r) => msFmt(r.ms)).join(" / ") : ""}${j.state === "error" ? " · " + esc(j.message) : ""}</div></div>
        <button class="ghost open" ${j.state === "done" ? "" : "disabled"}>Ouvrir</button><button class="ghost del" aria-label="Supprimer">Supprimer</button></div>`;
    }).join("")}</div>`;
  view.querySelectorAll(".hist-row").forEach((row) => {
    const j = list.find((x) => x.id === row.dataset.id);
    $(".open", row).onclick = () => { if (j.engines.length > 1) { S.cmpJob = j; location.hash = "#/comparer"; } else { S.job = j; location.hash = "#/studio"; } };
    $(".del", row).onclick = async () => { await api(`/api/jobs/${j.id}`, { method: "DELETE" }); if (S.job?.id === j.id) S.job = null; if (S.cmpJob?.id === j.id) S.cmpJob = null; renderHistory(); };
  });
}

// ================================================================ écran À propos
function renderAbout() {
  view.innerHTML = `<div class="card prose">
    <h2>Le problème</h2>
    <p>Agrandir une image 4 fois, c'est créer 16 pixels à partir d'un seul : <b>15 sur 16 sont à deviner</b>. Il existe une infinité d'images grandes qui,
    une fois réduites, donnent la même petite image. Chaque méthode fait donc un pari différent :</p>
    <ul><li><b>Bicubique</b> : moyenne des voisins. Flou, mais n'invente rien.</li>
      <li><b>CNN</b> : apprend la réponse « moyenne » la plus probable. Le meilleur PSNR, encore un peu lisse.</li>
      <li><b>GAN</b> : apprend à tromper un juge. Des textures nettes, parfois fausses.</li>
      <li><b>Diffusion</b> : tire <i>une</i> image plausible parmi toutes. La plus réaliste (meilleur LPIPS), environ 90 fois plus lente que le CNN.</li></ul>
    <p>Le projet mesure ce compromis <b>fidélité / réalisme / coût</b> avec des modèles légers (moins de 6 M de paramètres) entraînés en moins de 2 h sur un GPU gratuit.</p>
    <h3>Comment marche l'application</h3>
    <div class="arch"><div class="box"><b>Interface</b>HTML, CSS, JS</div><span class="arrow" title="HTTP / JSON">⟷</span>
      <div class="box"><b>API FastAPI</b>HTTP / JSON, métriques</div><span class="arrow">⟷</span>
      <div class="box"><b>PyTorch</b>modèles .pth (Kaggle)</div></div>
    <p>Tout tourne sur votre machine : aucune image n'est envoyée sur Internet. Documentation de l'API : <a href="/docs" target="_blank" rel="noopener">/docs</a>.</p>
    <h3>Limites à connaître</h3>
    <ul><li>Entraînement sur 300 images DIV2K, avec une seule graine : les écarts faibles (ex. GAN contre diffusion en PSNR) ne sont pas significatifs.</li>
      <li>Les modèles ont appris une réduction <b>bicubique</b> propre : sur une vraie photo floue, bruitée ou compressée, ils font moins bien.</li>
      <li>GAN et diffusion <b>inventent</b> des détails : à ne pas utiliser pour des preuves (visages, plaques, imagerie médicale).</li>
      <li>Sur CPU, la taille d'entrée est limitée (${S.engines.map((e) => `${esc(e.name)} ${e.max_side} px`).join(", ")}).</li></ul>
    <p class="muted small">Serveur : ${esc(S.health?.env ?? "?")} · ${S.health?.device === "cuda" ? "GPU" : "CPU"} · Python ${esc(S.health?.python ?? "?")} · PyTorch ${esc(S.health?.torch ?? "?")}</p></div>`;
}

// ================================================================ bibliothèque d'images de test
function kaggleOf(job) {
  const ref = S.libJobs[job.id]; if (!ref || !S.library) return null;
  return S.library.sets.find((s) => s.name === ref.set)?.images.find((i) => i.name === ref.name)?.kaggle ?? null;
}
async function loadLibrary(force = false) {
  if (!S.library || force) S.library = await api("/api/library");
  return S.library;
}
async function useLibraryImage(set, name, target) {
  const blob = await (await fetch(`/api/library/${set}/${encodeURIComponent(name)}`)).blob();
  await setFile(new File([blob], name, { type: blob.type || "image/png" }), false, { set, name });
  S.mode = "test"; S.autorun = true;
  location.hash = target;
}
function miniBars(kg, metric) {
  if (!kg) return `<div class="muted small">Pas de score Kaggle pour cette image.</div>`;
  const keys = ["bicubic", "cnn", "gan", "diffusion"].filter((k) => kg[k]);
  const vals = keys.map((k) => kg[k][metric]), lo = Math.min(...vals), hi = Math.max(...vals);
  const dir = metric === "lpips" ? -1 : 1, best = keys[vals.indexOf(dir > 0 ? hi : lo)];
  return `<div class="mini">${keys.map((k, i) => {
    const w = hi === lo ? 100 : 18 + 82 * (dir > 0 ? (vals[i] - lo) / (hi - lo) : (hi - vals[i]) / (hi - lo));
    return `<div class="mini-r"><span>${esc(eng(k)?.name.split(" ")[0] ?? k)}</span><i style="width:${w}%;background:${color(k)}"></i>
      <b class="${k === best ? "best" : ""}">${metric === "psnr" ? fr(vals[i], 2) : fr(vals[i], 3)}</b></div>`; }).join("")}</div>`;
}
async function renderLibrary() {
  view.innerHTML = `<div class="card"><div class="muted">Chargement…</div></div>`;
  let lib; try { lib = await loadLibrary(true); } catch (e) { view.innerHTML = `<div class="card">${esc(e.message)}</div>`; return; }
  if (!location.hash.startsWith("#/bibliotheque")) return;
  const ready = lib.sets.some((s) => s.downloaded), dl = lib.download;
  const intro = `<div class="card lib-intro"><div>
      <h2>D'où viennent les images de test ?</h2>
      <p>En super-résolution, tout le monde teste sur les mêmes petites collections d'images pour pouvoir comparer les résultats entre articles.
      <b>Set5</b> (5 images) et <b>Set14</b> (14 images) sont les deux plus connues. Vos modèles ne les ont <b>jamais vues</b> pendant l'entraînement
      (fait sur 300 images DIV2K) : c'est donc un vrai test. Pour chaque image, vous voyez les scores mesurés sur Kaggle, et vous pouvez la refaire ici en un clic.</p>
      <p class="muted small" style="margin:0">Vos propres photos marchent aussi : déposez-les dans le <a href="#/studio">Studio</a>. Rangement : <code>${esc(lib.folder)}</code> (jamais versionné).</p></div>
      <div class="lib-dl">${ready ? `<span class="state ok">${lib.sets.reduce((n, s) => n + s.images.length, 0)} images prêtes</span>`
        : dl.state === "running" ? `<div class="bar"><div class="indet"></div></div><div class="small muted">${esc(dl.message)}</div>`
        : `<button class="primary" id="dl">Télécharger Set5 et Set14</button><div class="small muted" style="margin-top:6px">19 images, quelques Mo, une seule fois</div>
           ${dl.state === "error" ? `<div class="notes">${esc(dl.message)}</div>` : ""}`}</div></div>`;
  let metric = "psnr";
  const body = () => lib.sets.filter((s) => s.downloaded).map((s) => `<div class="lib-set"><div class="lib-head"><h2>${s.name}</h2><span class="muted small">${esc(s.description)}</span></div>
    <div class="lib-grid">${s.images.map((im) => `<div class="card lib-card">
      <div class="lib-img"><img src="/api/library/${s.name}/${encodeURIComponent(im.name)}?thumb=true" alt="${esc(im.name)}" loading="lazy"><span class="lib-size">${im.size.join("×")}</span></div>
      <div class="lib-name">${esc(im.name.replace(/\.\w+$/, ""))}</div>
      <div class="chart-title">Kaggle · ${metric === "psnr" ? "PSNR (dB) ↑" : "LPIPS ↓"}</div>${miniBars(im.kaggle, metric)}
      <div class="lib-actions"><button class="ghost" data-a="#/studio" data-s="${s.name}" data-n="${esc(im.name)}">Tester</button>
        <button class="primary sm" data-a="#/comparer" data-s="${s.name}" data-n="${esc(im.name)}">Comparer les 4</button></div></div>`).join("")}</div></div>`).join("");
  const paint = () => {
    view.innerHTML = intro + (ready ? `<div class="controls" id="lib-ctl" style="margin-top:16px"></div><div id="lib-body">${body()}</div>` : "");
    if (ready) {
      $("#lib-ctl").appendChild(segCtl([["psnr", "Barres : PSNR (fidélité)"], ["lpips", "Barres : LPIPS (réalisme)"]], metric, (v) => { metric = v; $("#lib-body").innerHTML = body(); bind(); }, ""));
      bind();
    }
    const b = $("#dl"); if (b) b.onclick = async () => { await api("/api/library/download", { method: "POST" }); renderLibrary(); };
  };
  const bind = () => view.querySelectorAll(".lib-actions button").forEach((b) => b.onclick = async () => {
    b.disabled = true;
    try { await useLibraryImage(b.dataset.s, b.dataset.n, b.dataset.a); } catch (e) { toast(e.message, true); b.disabled = false; }
  });
  paint();
  if (dl.state === "running") setTimeout(() => { if (location.hash.startsWith("#/bibliotheque")) renderLibrary(); }, 1500);
  else if (dl.state === "done" && !ready) toast("Téléchargement terminé, mais aucune image trouvée.", true);
}

// ================================================================ écran Accueil
async function heroCanvases(box) {
  let src = null, label = "image d'exemple";
  try {
    const lib = await loadLibrary(); const pick = lib.sets.flatMap((s) => s.images.map((i) => [s.name, i]))
      .find(([, i]) => /butterfly|comic|baboon|bird/.test(i.name)) || lib.sets.flatMap((s) => s.images.map((i) => [s.name, i]))[0];
    if (pick) { src = `/api/library/${pick[0]}/${encodeURIComponent(pick[1].name)}`; label = `${pick[0]} · ${pick[1].name.replace(/\.\w+$/, "")}`; }
  } catch { /* pas de bibliothèque */ }
  const img = new Image(); img.src = src ?? URL.createObjectURL(await sampleBlob()); await img.decode();
  const side = Math.min(img.naturalWidth, img.naturalHeight), sx = (img.naturalWidth - side) / 2, sy = (img.naturalHeight - side) / 2;
  const hr = document.createElement("canvas"); hr.width = hr.height = 480; hr.getContext("2d").drawImage(img, sx, sy, side, side, 0, 0, 480, 480);
  const lr = document.createElement("canvas"); lr.width = lr.height = 120;
  const g = lr.getContext("2d"); g.imageSmoothingQuality = "high"; g.drawImage(hr, 0, 0, 120, 120);
  lr.className = "lo"; hr.className = "hi";
  box.prepend(lr, hr); box.querySelector(".hero-src").textContent = label;
}
function renderHome() {
  const n = S.engines.filter((e) => e.available).length, gpu = S.health?.device === "cuda";
  view.innerHTML = `<section class="hero">
      <div class="hero-txt"><div class="eyebrow">Super-résolution ×4 · modèles légers</div>
        <h2>Agrandir une image 4 fois,<br>et voir ce que l'IA <span class="grad">invente</span>.</h2>
        <p>Quatre méthodes, du simple calcul à la diffusion. Comparez leur fidélité, leur réalisme et leur temps de calcul sur vos propres images,
        avec les vrais modèles entraînés du projet.</p>
        <div class="hero-cta"><a class="primary inline" href="#/bibliotheque">Essayer sur une image de test</a><a class="ghost big" href="#/studio">Déposer ma photo</a></div></div>
      <div class="hero-cmp"><div class="hero-line"></div><span class="tag l">Entrée (16× moins de pixels)</span><span class="tag r2">Original</span><span class="hero-src"></span></div>
    </section>
    <div class="steps3">
      <div class="card"><span class="num">1</span><h3>Choisir une image</h3><p>Une image de test (Set5, Set14) ou votre photo.</p></div>
      <div class="card"><span class="num">2</span><h3>Choisir la méthode</h3><p>Bicubique, CNN, GAN ou diffusion, ou les quatre à la fois.</p></div>
      <div class="card"><span class="num">3</span><h3>Comparer</h3><p>Curseur avant / après, loupe, notes PSNR / SSIM, et carte des zones inventées.</p></div>
    </div>
    <h2 class="sec">Les quatre méthodes</h2>
    <div class="m4">${S.engines.map((e) => `<a class="card m-card" href="#/modeles" style="--c:${color(e.key)}">
      <div class="m-top"><span class="dot" style="background:${color(e.key)}"></span><b>${esc(e.name)}</b><span class="state ${e.available ? "ok" : "off"}">${e.available ? "prêt" : "absent"}</span></div>
      <div class="muted small">${esc(e.tagline)}</div>
      ${e.stats ? `<div class="m-nums"><div><b>${fr(e.stats.psnr, 2)}</b><span>PSNR dB ↑</span></div><div><b>${fr(e.stats.lpips, 3)}</b><span>LPIPS ↓</span></div>
        <div><b>${msFmt(gpu ? e.stats.gpu_ms_256 : e.stats.cpu_ms_64)}</b><span>${gpu ? "GPU 256²" : "CPU 64²"}</span></div></div>` : ""}</a>`).join("")}</div>
    <div class="g2" style="margin-top:16px">
      <div class="card"><h2>État de l'application</h2><div class="checks">
        <div class="${S.health ? "ok" : "ko"}">Serveur local en marche (${gpu ? "GPU" : "CPU"})</div>
        <div class="${n === S.engines.length ? "ok" : "ko"}">Modèles prêts : ${n}/${S.engines.length}${n < S.engines.length ? ` · copier les .pth dans <code>${esc(S.health?.checkpoints ?? "checkpoints/")}</code>` : ""}</div>
        <div id="lib-state" class="ko">Bibliothèque d'images…</div></div></div>
      <div class="card"><h2>Le résultat clé du projet</h2><p class="muted" style="margin:0 0 10px">Aucune méthode ne gagne partout : le CNN est le plus <b>fidèle</b>,
        la diffusion la plus <b>réaliste</b> mais environ 90 fois plus lente. Le GAN est un compromis rapide.</p><a href="#/analyses">Voir toutes les analyses →</a></div>
    </div>`;
  heroCanvases($(".hero-cmp")).catch(() => {});
  loadLibrary(true).then((lib) => {
    const c = lib.sets.reduce((k, s) => k + s.images.length, 0), el = $("#lib-state"); if (!el) return;
    el.className = c ? "ok" : "ko"; el.innerHTML = c ? `Bibliothèque : ${c} images de test` : `Bibliothèque vide · <a href="#/bibliotheque">télécharger Set5 et Set14</a>`;
  }).catch(() => {});
}

// ---------------------------------------------------------------- navigation
const ROUTES = {
  accueil: ["Accueil", "Bienvenue", renderHome], bibliotheque: ["Bibliothèque", "Images de test", renderLibrary],
  studio: ["Studio", "Agrandir une image", renderStudio], comparer: ["Comparer", "Toutes les méthodes sur la même image", renderCompare],
  analyses: ["Analyses", "Résultats de l'évaluation", renderAnalyses], modeles: ["Modèles", "Les 4 méthodes", renderModels],
  historique: ["Historique", "Calculs récents", renderHistory], apropos: ["À propos", "Le projet en bref", renderAbout],
};
function route() {
  hideTip(); S.rerender = null;
  const key = (location.hash.match(/^#\/(\w+)/) || [])[1];
  const r = ROUTES[key] ? key : "accueil";
  document.querySelectorAll("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.view === r));
  $("#crumb").textContent = "SuperRes Studio · " + ROUTES[r][0]; $("#title").textContent = ROUTES[r][1];
  document.title = ROUTES[r][0] + " · SuperRes Studio";
  ROUTES[r][2]();
}

// thème : clair / sombre, retenu d'une visite à l'autre
const savedTheme = localStorage.getItem("srs-theme");
if (savedTheme) document.documentElement.dataset.theme = savedTheme;
$("#theme-toggle").onclick = () => {
  const dark = document.documentElement.dataset.theme ? document.documentElement.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  document.documentElement.dataset.theme = dark ? "light" : "dark"; localStorage.setItem("srs-theme", document.documentElement.dataset.theme);
  S.rerender?.();
};
let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => S.rerender?.(), 150); });
$("#lightbox").onclick = () => $("#lightbox").hidden = true;
addEventListener("keydown", (e) => { if (e.key === "Escape") $("#lightbox").hidden = true; });
addEventListener("hashchange", route);

(async () => {
  await refreshStatus();
  if (!S.engines.find((e) => e.key === S.engine)?.available) S.engine = S.engines.find((e) => e.available)?.key ?? "bicubic";
  refreshHistCount(); route();
  setInterval(refreshStatus, 30000);
})();
