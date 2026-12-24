(() => {
"use strict";
const D = window.TCRI, $ = id => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";
const store = { get(k) { try { return localStorage.getItem(k); } catch { return null; } },
                set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode */ } } };
let lang = store.get("lang") || (/^zh/i.test(navigator.language) ? "zh" : "en");
let storm = null, step = 0, thr = 15, timer = null, sprite = null, grey = false, wanted = "";
const T = () => window.TEXT[lang];
const fill = (s, o) => s.replace(/\{(\w+)\}/g, (_, k) => o[k]);
const el = (tag, text, cls) => { const e = document.createElement(tag);
  if (text != null) e.textContent = text; if (cls) e.className = cls; return e; };
const svg = (tag, attrs, text) => { const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]); if (text != null) e.textContent = text; return e; };
const signed = v => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v);
const pct = p => p < 0.01 ? "<1%" : Math.round(p * 100) + "%";
const fmtTime = s => s.t.slice(0, 10).replace(/-/g, "/") + " " + s.t.slice(11, 16) + " UTC";
const stormName = slug => { const n = T().storms[slug][0], x = info(slug);
  return lang === "zh" ? `${n} ${x.name}` : n; };
const info = slug => D.index.storms.find(s => s.slug === slug);

function category(v) {
  const n = [64, 83, 96, 113, 137].filter(k => v >= k).length;
  return n ? fill(T().cat, { n }) : v >= 34 ? T().ts : T().td;
}
function outcome(s) {
  if (s.p == null) return "none";
  const alert = s.p >= thr / 100;
  return s.ri ? (alert ? "hit" : "miss") : (alert ? "false" : "quiet");
}
const WORD = { hit: "lHit", miss: "lMiss", false: "lFalse", quiet: "lQuiet" };
const VERDICT = { hit: "vHit", miss: "vMiss", false: "vFalse", quiet: "vQuiet", none: "vNone" };

/* ---------- satellite image ---------- */
const STOPS = [[-90,255,79,216],[-80,232,0,42],[-70,255,212,0],[-60,31,178,74],
               [-50,31,95,214],[-40,56,200,232],[-30,242,242,242],[30,16,16,16]];
function colour(c) {
  c = Math.max(-90, Math.min(30, c));
  if (grey) { const g = Math.round(255 - (c + 90) / 120 * 240); return [g, g, g]; }
  let i = 1; while (c > STOPS[i][0]) i++;
  const a = STOPS[i - 1], b = STOPS[i], f = (c - a[0]) / (b[0] - a[0]);
  return [1, 2, 3].map(k => Math.round(a[k] + f * (b[k] - a[k])));
}
const celsius = code => D.index.bt.min + (code - 1) * D.index.bt.step;
const PX = D.index.patch.px;
const small = document.createElement("canvas"); small.width = small.height = PX;

function loadSprite(s) {
  return new Promise((ok, bad) => {
    const im = new Image();
    im.onload = () => {
      const c = document.createElement("canvas"); c.width = PX; c.height = im.height;
      const g = c.getContext("2d", { willReadFrequently: true });
      g.drawImage(im, 0, 0);
      const rgba = g.getImageData(0, 0, PX, im.height).data;
      const out = new Uint8Array(PX * im.height);
      for (let i = 0; i < out.length; i++) out[i] = rgba[i * 4];
      ok(out);
    };
    im.onerror = bad; im.src = s.sprite;
  });
}
function drawSat() {
  const s = storm.steps[step], cv = $("sat"), g = cv.getContext("2d");
  g.clearRect(0, 0, 512, 512); $("sat-probe").hidden = true;
  const none = s.img == null;
  $("sat-empty").hidden = !none;
  cv.setAttribute("aria-label", none ? T().satEmpty.replace("\n", " ")
    : fill(T().satAlt, { name: stormName(storm.slug), time: fmtTime(s) }));
  if (none) { $("sat-empty").textContent = T().satEmpty; $("sat-empty").style.whiteSpace = "pre-line"; return; }
  const im = new ImageData(PX, PX), off = s.img * PX * PX;
  for (let i = 0; i < PX * PX; i++) {
    const code = sprite[off + i], c = code ? colour(celsius(code)) : [60, 60, 60];
    im.data.set([c[0], c[1], c[2], 255], i * 4);
  }
  small.getContext("2d").putImageData(im, 0, 0);
  g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
  g.drawImage(small, 0, 0, 512, 512);
  const line = (w, col) => { g.lineWidth = w; g.strokeStyle = col; g.beginPath();
    g.moveTo(244, 256); g.lineTo(268, 256); g.moveTo(256, 244); g.lineTo(256, 268);
    g.moveTo(20, 490); g.lineTo(120, 490); g.stroke(); };
  line(5, "rgba(0,0,0,.75)"); line(2, "#fff");       // 100 px = 200 km
  g.font = "600 16px system-ui"; g.lineWidth = 4; g.strokeStyle = "rgba(0,0,0,.75)";
  g.strokeText("200 km", 20, 480); g.fillStyle = "#fff"; g.fillText("200 km", 20, 480);
}
function drawBar() {
  const g = $("cbar").getContext("2d"), im = new ImageData(256, 1);
  for (let i = 0; i < 256; i++) im.data.set([...colour(-90 + i / 255 * 120), 255], i * 4);
  g.putImageData(im, 0, 0);
}
$("sat").addEventListener("pointermove", e => {
  if (!storm || storm.steps[step].img == null) return;
  const r = $("sat").getBoundingClientRect();
  const x = Math.floor((e.clientX - r.left) / r.width * PX), y = Math.floor((e.clientY - r.top) / r.height * PX);
  if (x < 0 || y < 0 || x >= PX || y >= PX) return;
  const code = sprite[storm.steps[step].img * PX * PX + y * PX + x], p = $("sat-probe");
  p.textContent = code ? Math.round(celsius(code)).toString().replace("-", "−") + "°C" : T().missing;
  p.hidden = false;
  p.style.left = Math.min(e.clientX - r.left + 14, r.width - 72) + "px";
  p.style.top = Math.max(e.clientY - r.top - 34, 4) + "px";
});
$("sat").addEventListener("pointerleave", () => { $("sat-probe").hidden = true; });

/* ---------- readout ---------- */
function drawNow() {
  const s = storm.steps[step], t = T(), o = outcome(s);
  $("now-time").textContent = fmtTime(s);
  $("now-wind").textContent = `${s.v} ${t.kt}`;
  $("now-cat").textContent = `(${Math.round(s.v * 0.5144)} ${t.ms}) · ${category(s.v)}`;
  $("now-prob").textContent = s.p == null ? t.noProb : pct(s.p);
  $("now-said").textContent = s.p == null ? t.noProbSub : t.saidSub;
  $("now-dv").textContent = s.dv == null ? t.noDv : `${signed(s.dv)} ${t.kt}`;
  $("now-happened").textContent = s.dv == null ? t.noDvSub : s.ri ? t.dvRi : t.dvNot;
  $("now-verdict").textContent = t[VERDICT[o]]; $("now-verdict").className = "verdict v-" + o;
  const cue = (k, v) => { const d = el("div"); d.append(el("dt", t[k]), el("dd", v ?? t.noCue)); return d; };
  const shear = s.shear == null ? null : fill(t.cShearV, { v: Math.round(s.shear) }) +
    (lang === "zh" ? "，" : ", ") + (s.shear < 10 ? t.shLow : s.shear <= 20 ? t.shMid : t.shHigh);
  $("cues").replaceChildren(
    cue("cSym", s.sym == null ? null : fill(t.cSymV, { v: s.sym })),
    cue("cCold", s.cold == null ? null : fill(t.cColdV, { v: s.cold })),
    cue("cEye", s.eye == null ? null : s.eye >= 5 ? fill(t.cEyeYes, { v: Math.round(s.eye) }) : t.cEyeNo),
    cue("cShear", shear));
  const tm = $("time"); tm.value = step; tm.setAttribute("aria-valuetext", `${fmtTime(s)}, ${s.v} ${t.kt}`);
  $("prev").disabled = step === 0; $("next").disabled = step === storm.steps.length - 1;
}

/* ---------- charts ---------- */
const M = { l: 40, r: 14, t: 18, b: 24 };
let geo = null;
function mark(o, x, y) {
  if (o === "hit") return svg("circle", { cx: x, cy: y, r: 5, fill: "var(--good)", stroke: "var(--surface)", "stroke-width": 1.5 });
  if (o === "miss") return svg("path", { d: `M${x-4.5} ${y-4.5}l9 9m0-9l-9 9`, stroke: "var(--bad)", "stroke-width": 2.6, fill: "none", "stroke-linecap": "round" });
  if (o === "false") return svg("path", { d: `M${x} ${y-6}l6 10.5h-12z`, fill: "var(--warn)", stroke: "var(--surface)", "stroke-width": 1.5 });
  return svg("circle", { cx: x, cy: y, r: 2.6, fill: "var(--none)" });
}
function riSpans() {
  const out = [];
  for (const s of storm.steps) if (s.ri) {
    const a = Date.parse(s.t), b = a + 864e5, last = out[out.length - 1];
    if (last && a <= last[1]) last[1] = b; else out.push([a, b]);
  }
  return out;
}
function frame(host, H, yMax, ticks, unit) {
  const W = Math.max(host.clientWidth, 280), t = storm.steps.map(s => Date.parse(s.t));
  const t0 = t[0], t1 = t[t.length - 1];
  const x = v => M.l + (v - t0) / (t1 - t0) * (W - M.l - M.r);
  const y = v => H - M.b - v / yMax * (H - M.t - M.b);
  const g = svg("svg", { viewBox: `0 0 ${W} ${H}`, height: H, "aria-hidden": "true" });
  for (const v of ticks) {
    g.append(svg("line", { x1: M.l, x2: W - M.r, y1: y(v), y2: y(v), stroke: v ? "var(--grid)" : "var(--axis)" }));
    g.append(svg("text", { x: M.l - 6, y: y(v) + 4, "text-anchor": "end" }, v + unit));
  }
  const days = (t1 - t0) / 864e5, every = Math.ceil(days / ((W - M.l) / 58));
  for (let d = Math.ceil(t0 / 864e5), i = 0; d * 864e5 <= t1; d++, i++) if (i % every === 0) {
    const dt = new Date(d * 864e5), px = x(d * 864e5);
    g.append(svg("line", { x1: px, x2: px, y1: H - M.b, y2: H - M.b + 4, stroke: "var(--axis)" }));
    if (px < W - 16) g.append(svg("text", { x: px, y: H - 6, "text-anchor": "middle" }, `${dt.getUTCMonth() + 1}/${dt.getUTCDate()}`));
  }
  host.replaceChildren(g);
  return { g, x, y, W, H, t };
}
function drawCharts() {
  const S = storm.steps, w = frame($("chart-wind"), 210, 180, [0, 60, 120, 180], "");
  const first = w.g.firstChild;
  for (const [i, [a, b]] of riSpans().entries()) {
    const x1 = w.x(a), x2 = Math.min(w.x(b), w.W - M.r);
    w.g.insertBefore(svg("rect", { x: x1, y: M.t, width: x2 - x1, height: w.H - M.t - M.b, fill: "var(--ri)" }), first);
    if (i === 0) w.g.append(svg("text", { x: Math.min(x1, w.W - 130), y: 12, class: "ri-label" }, T().riLabel));
  }
  w.g.append(svg("path", { d: S.map((s, i) => (i ? "L" : "M") + w.x(w.t[i]).toFixed(1) + " " + w.y(s.v).toFixed(1)).join(""),
    fill: "none", stroke: "var(--wind)", "stroke-width": 2, "stroke-linejoin": "round" }));

  const p = frame($("chart-prob"), 170, 1, [0, .5, 1], "");
  p.g.querySelectorAll("text[text-anchor=end]").forEach((n, i) => { n.textContent = [0, 50, 100][i] + "%"; });
  const ty = p.y(thr / 100);
  p.g.append(svg("line", { x1: M.l, x2: p.W - M.r, y1: ty, y2: ty, stroke: "var(--ink)", "stroke-dasharray": "5 4" }));
  p.g.append(svg("text", { x: p.W - M.r, y: ty - 6, "text-anchor": "end" }, fill(T().thrLine, { v: thr })));
  S.forEach((s, i) => { if (s.p == null) return; const o = outcome(s), px = p.x(p.t[i]), py = p.y(s.p);
    if (o !== "quiet") p.g.append(svg("line", { x1: px, x2: px, y1: p.y(0), y2: py, stroke: "var(--axis)" }));
    p.g.append(mark(o, px, py)); });

  const cur = [w, p].map(c => { const l = svg("line", { y1: M.t - 4, y2: c.H - M.b, stroke: "var(--ink)", "stroke-width": 1 }); c.g.append(l); return l; });
  const dot = svg("circle", { r: 5, fill: "var(--wind)", stroke: "var(--surface)", "stroke-width": 2 }); w.g.append(dot);
  geo = { w, p, cur, dot };
  for (const c of [w, p]) {
    const at = e => { const r = c.g.getBoundingClientRect(), px = (e.clientX - r.left) * c.W / r.width;
      let best = 0; c.t.forEach((v, i) => { if (Math.abs(c.x(v) - px) < Math.abs(c.x(c.t[best]) - px)) best = i; }); return best; };
    c.g.addEventListener("pointermove", e => showTip(at(e), c));
    c.g.addEventListener("pointerleave", () => { $("tip").hidden = true; });
    c.g.addEventListener("click", e => { stop(); go(at(e)); });
  }
  moveCursor();
}
function moveCursor() {
  if (!geo) return;
  const s = storm.steps[step], x = geo.w.x(geo.w.t[step]);
  geo.cur.forEach(l => { l.setAttribute("x1", x); l.setAttribute("x2", x); });
  geo.dot.setAttribute("cx", x); geo.dot.setAttribute("cy", geo.w.y(s.v));
}
function showTip(i, c) {
  const s = storm.steps[i], t = T(), tip = $("tip"), o = outcome(s);
  tip.replaceChildren(el("span", fmtTime(s)), el("b", `${s.v} ${t.kt} ${t.tipWind}`),
    el("b", s.p == null ? t.noProb : `${pct(s.p)} ${t.tipProb}`));
  if (WORD[o]) tip.append(el("span", t[WORD[o]]));
  tip.hidden = false;
  const box = $("tip").offsetParent.getBoundingClientRect(), r = c.g.getBoundingClientRect();
  const x = r.left - box.left + c.x(c.t[i]) * r.width / c.W;
  tip.style.left = (x + 14 + tip.offsetWidth > box.width ? Math.max(0, x - 14 - tip.offsetWidth) : x + 14) + "px";
  tip.style.top = r.top - box.top + 20 + "px";
}
function drawLegend() {
  $("legend").replaceChildren(...["hit", "miss", "false", "quiet"].map(o => {
    const li = el("li"), s = svg("svg", { viewBox: "0 0 16 16", "aria-hidden": "true" });
    s.append(mark(o, 8, 8)); li.append(s, T()[WORD[o]]); return li; }));
}
function drawTable() {
  const t = T(), head = el("tr");
  ["thTime", "thWind", "thProb", "thDv", "thResult"].forEach(k => { const h = el("th", t[k]); h.scope = "col"; head.append(h); });
  const rows = storm.steps.map(s => { const r = el("tr"), o = outcome(s);
    [fmtTime(s).replace(" UTC", ""), s.v, s.p == null ? "–" : pct(s.p), s.dv == null ? "–" : signed(s.dv), WORD[o] ? t[WORD[o]] : "–"]
      .forEach(v => r.append(el("td", v))); return r; });
  const h = el("thead"), b = el("tbody"); h.append(head); b.append(...rows); $("table").replaceChildren(h, b);
}

/* ---------- threshold and calibration ---------- */
function drawThreshold() {
  const t = T(), a = D.index.overall, k = a.thresholds[thr], n = { hit: 0, miss: 0, false: 0, quiet: 0, none: 0 };
  storm.steps.forEach(s => n[outcome(s)]++);
  $("thr-out").textContent = thr + "%";
  $("thr-here-title").textContent = stormName(storm.slug);
  $("thr-here").textContent = n.hit + n.miss
    ? fill(t.thrResult, { pos: n.hit + n.miss, hit: n.hit, miss: n.miss, fa: n.false }) : fill(t.thrNoPos, { fa: n.false });
  $("thr-all-title").textContent = fill(t.thrAll, { n: a.cases.toLocaleString("en") });
  $("thr-all").textContent = fill(t.thrResult, { pos: a.positives, hit: k.hits, miss: k.misses, fa: k.false_alarms.toLocaleString("en") }) +
    (lang === "en" ? " " : "") + fill(t.thrRate, { pod: Math.round(100 * k.hits / a.positives), far: Math.round(100 * k.false_alarms / (k.hits + k.false_alarms)) });
}
function drawBins() {
  const t = T(), a = D.index.overall;
  $("trust-intro").textContent = fill(t.trustIntro, { y0: a.seasons[0], y1: a.seasons[1], storms: a.storms, n: a.cases.toLocaleString("en") });
  $("bins").replaceChildren(...a.bins.map(b => {
    const r = el("div", null, "bin"), tr = el("div", null, "track"), f = el("div", null, "fill"), v = el("span");
    f.style.width = 100 * b.observed + "%"; tr.append(f);
    v.append(el("strong", fill(t.binValue, { v: Math.round(100 * b.observed) })), " ", el("small", fill(t.binN, { n: b.n.toLocaleString("en") })));
    r.append(el("span", fill(t.binLabel, { a: Math.round(b.lo * 100), b: Math.round(b.hi * 100) })), tr, v); return r; }));
}

/* ---------- state ---------- */
function go(i) { step = Math.max(0, Math.min(storm.steps.length - 1, i)); drawSat(); drawNow(); moveCursor(); }
function stop() { clearInterval(timer); timer = null; $("play").textContent = T().play; }
$("play").addEventListener("click", () => {
  if (!storm) return;
  if (timer) return stop();
  if (step === storm.steps.length - 1) go(0);
  $("play").textContent = T().pause;
  timer = setInterval(() => { if (step >= storm.steps.length - 1) return stop(); go(step + 1); }, 650);
});
$("prev").addEventListener("click", () => { if (storm) { stop(); go(step - 1); } });
$("next").addEventListener("click", () => { if (storm) { stop(); go(step + 1); } });
$("time").addEventListener("input", e => { if (storm) { stop(); go(+e.target.value); } });
$("grey").addEventListener("change", e => { grey = e.target.checked; drawBar(); if (storm) drawSat(); });
$("thr").addEventListener("input", e => { thr = +e.target.value; if (storm) { drawCharts(); drawNow(); drawTable(); drawThreshold(); } });
$("lang").addEventListener("click", () => { lang = lang === "zh" ? "en" : "zh"; store.set("lang", lang); applyText(); });

function drawPicker() {
  $("storms").replaceChildren(...D.index.storms.map(s => {
    const b = el("button"), t = T(); b.type = "button"; b.setAttribute("aria-pressed", s.slug === wanted);
    b.append(el("b", stormName(s.slug)), el("small", `${s.season} · ${t[s.basin]}`), el("br"), el("small", t.storms[s.slug][1]));
    b.addEventListener("click", () => { location.hash = s.slug; }); return b; }));
}
function drawStorm() {
  $("storm-name").textContent = `${stormName(storm.slug)} (${storm.season})`;
  $("storm-story").textContent = T().storms[storm.slug][2];
  $("time").max = storm.steps.length - 1;
  drawCharts(); drawTable(); drawThreshold(); go(step);
}
function applyText() {
  const t = T();
  document.documentElement.lang = lang === "zh" ? "zh-Hant" : "en"; document.title = t.docTitle;
  document.querySelectorAll("[data-i18n]").forEach(e => { e.textContent = t[e.dataset.i18n]; });
  document.querySelectorAll("[data-i18n-label]").forEach(e => e.setAttribute("aria-label", t[e.dataset.i18nLabel]));
  $("lang").textContent = t.langButton; $("lang").lang = lang === "zh" ? "en" : "zh-Hant";
  $("play").textContent = timer ? t.pause : t.play;
  $("limits").replaceChildren(...t.limits.map(x => el("li", x)));
  drawPicker(); drawLegend(); drawBins(); if (storm) drawStorm();
}
function script(slug) {
  if (D.storms[slug]) return Promise.resolve();
  return new Promise((ok, bad) => { const s = document.createElement("script");
    s.src = `data/${slug}.js`; s.onload = ok; s.onerror = bad; document.head.append(s); });
}
async function select() {
  const slug = info(location.hash.slice(1)) ? location.hash.slice(1) : D.index.storms[0].slug;
  if (slug === wanted) return;
  stop(); wanted = slug; drawPicker();
  document.querySelector(".storms [aria-pressed=true]").scrollIntoView({ block: "nearest", inline: "center" });
  if (!storm) { $("sat-empty").hidden = false; $("sat-empty").textContent = T().satLoading; }
  try {
    await script(slug);
    const px = await loadSprite(D.storms[slug]);
    if (slug !== wanted) return;                     // a later click won
    storm = D.storms[slug]; sprite = px;
    // Open where the story is: the first burst, or the highest probability.
    const first = storm.steps.findIndex(s => s.ri && s.p != null);
    step = first >= 0 ? first : storm.steps.reduce((b, s, i, a) => (s.p ?? -1) > (a[b].p ?? -1) ? i : b, 0);
    drawStorm();
  } catch (e) {
    console.error(e); if (slug !== wanted) return;
    wanted = storm ? storm.slug : ""; drawPicker();
    $("sat-empty").hidden = false; $("sat-empty").textContent = T().satFail;
  }
}
let raf; new ResizeObserver(() => { cancelAnimationFrame(raf); raf = requestAnimationFrame(() => { if (storm) drawCharts(); }); }).observe(document.querySelector(".charts"));
window.addEventListener("hashchange", select);
drawBar(); applyText(); select();
})();
