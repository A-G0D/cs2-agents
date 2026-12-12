const $ = id => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const setText = (e, v) => { v = String(v ?? ""); if (e._t !== v) { e._t = v; e.textContent = v; } };
const setCls = (e, c, on) => { on = !!on; if (e._c?.[c] !== on) { (e._c ??= {})[c] = on; e.classList.toggle(c, on); } };
const setHidden = (e, h) => { h = !!h; if (e._h !== h) { e._h = h; e.toggleAttribute("hidden", h); } }; // SVG elements have no .hidden property
const setAttr = (e, k, v) => { v = String(v); if (e._a?.[k] !== v) { (e._a ??= {})[k] = v; e.setAttribute(k, v); } };
const setDis = (e, d) => { d = !!d; if (e._d !== d) { e._d = d; e.disabled = d; } };
const setW = (e, pct) => { const v = pct.toFixed(1) + "%"; if (e._w !== v) { e._w = v; e.style.width = v; } };

const SITE = ["", "A", "B"];
const WHY = { t_elim: "all Terrorists eliminated", ct_elim: "all Counter-Terrorists eliminated", explode: "the bomb exploded", defuse: "the bomb was defused", timeout: "time ran out" };
const GLYPH = { t_elim: "×", ct_elim: "×", explode: "✸", defuse: "✓", timeout: "◔" };
const SIDES = ["t", "ct"];
const VISIONS = ["all", "t", "ct"];
const fmt = s => { s = Math.max(0, Math.ceil(s)); return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`; };
const place = s => (!s || s === "-" ? "" : s.replace("TopofMid", "TopOfMid").replace(/([a-z])([A-Z])/g, "$1 $2").replace("Bombsite", "Bombsite ").replace(/ +/g, " "));
const HDR ={ "X-Spectate": "1", "Content-Type": "application/json" };

let toastTimer;
const toast = msg => { const t = $("toast"); t.textContent = msg; clearTimeout(toastTimer); toastTimer = setTimeout(() => { t.textContent = ""; }, 6000); };

async function post(body) {
  try {
    const r = await fetch("/control", { method: "POST", headers: HDR, body: JSON.stringify(body) });
    if (!r.ok) { toast((await r.text()).trim() || `Request failed (${r.status})`); syncSelects(true); }
  } catch (e) { toast(`Control failed: ${e.message}`); }
}

let map, tmap;
try {
  const r = await fetch("/map");
  if (!r.ok) throw new Error(`/map returned ${r.status}`);
  map = await r.json();
  const { TacMap } = await import("./map.js");
  tmap = new TacMap($("map"), map);
} catch (e) {
  const f = $("fatal");
  f.hidden = false;
  f.textContent = `Could not load the map: ${e.message}. Is the simulator server still running?`;
  setText($("clock-label"), "Offline");
  throw e;
}

const S = { match: null, frame: null, sel: null, view: { vision: "all", trails: true, paths: false, labels: false }, tacMax: [{ k: "", m: 1 }, { k: "", m: 1 }], g: null, r: null, ann: "", seen: new Set() };
const TPS = map.tps || 16;
const ROUNDS = 24;

/* ---------- build panels ---------- */
function buildRow(idx, n, side, parent) {
  const li = el("li");
  const btn = el("button", "row");
  btn.type = "button";
  btn.setAttribute("aria-pressed", "false");
  const R = {
    idx, btn,
    tok: el("span", "tok", String(n + 1)), nm: el("span", "nm"), mny: el("span", "mny"),
    mid: el("span", "mid"), kd: el("span", "kd"), int: el("span", "int"), rd: el("span", "rd"),
    wp: el("span", "wp"),
    ar: el("span", "chip", "ARM"), kit: el("span", "chip", "KIT"), sm: el("span", "chip", "SMK"),
    fl: el("span", "chip"), bomb: el("span", "chip bomb", "BOMB"), bl: el("span", "chip bl", "BLIND"),
  };
  R.ar.title = "Armour"; R.kit.title = "Defuse kit"; R.sm.title = "Smoke"; R.fl.title = "Flashbangs"; R.bomb.title = "Carrying the bomb"; R.bl.title = "Blinded";
  R.mid.append(R.wp, R.ar, R.kit, R.sm, R.fl, R.bomb, R.bl);
  btn.append(R.tok, R.nm, R.mny, R.mid, R.kd, R.int, R.rd);
  btn.addEventListener("click", () => select(S.sel === idx ? null : idx));
  li.append(btn);
  parent.append(li);
  return R;
}

function buildPanel(s, si) {
  const root = $("pan-" + s);
  root.classList.add(s);
  const squad = el("span", "squad");
  const head = el("div", "ph"); head.append(el("span", "side-l", s === "t" ? "Terrorists" : "Counter-Terrorists"), squad);
  const pname = el("span", "pname"), psrc = el("span", "psrc");
  const plan = el("div", "plan"); plan.append(pname, psrc);
  const facts = el("ul", "facts");
  const tph = el("span"), tleft = el("span"), tdet = el("p", "tdet"), fill = el("i");
  const trow = el("div", "trow"); trow.append(tph, tleft);
  const bar = el("div", "bar"); bar.append(fill);
  const tac = el("div", "tac"); tac.append(trow, tdet, bar);
  const rowsEl = el("ol", "rows");
  const rows = [];
  for (let i = 0; i < 5; i++) rows.push(buildRow(si * 5 + i, i, s, rowsEl));
  const info = el("details", "strategy");
  info.append(el("summary", null, "Plan"), plan, facts, tac);
  root.append(rowsEl, info);
  return { s, squad, pname, psrc, facts, tph, tleft, tdet, fill, bar, rows };
}
const panels = SIDES.map(buildPanel);

const pips = SIDES.map(s => {
  const box = $("pips-" + s);
  box.classList.add(s + "p");
  return Array.from({ length: 5 }, () => { const i = el("i", "pip"); box.append(i); return i; });
});
const slots = Array.from({ length: ROUNDS }, (_, i) => {
  const s = el("div", "slot"); s.setAttribute("role", "listitem");
  if (i === 12) s.classList.add("half2");
  $("hist").append(s);
  return s;
});

/* ---------- selection ---------- */
function refreshSel() {
  for (const P of panels) for (const R of P.rows) {
    const on = R.idx === S.sel;
    setCls(R.btn, "sel", on);
    setAttr(R.btn, "aria-pressed", on);
  }
}
function select(i) { S.sel = i; tmap.select(i); refreshSel(); }
tmap.onSelect = i => { S.sel = i ?? null; refreshSel(); };

/* ---------- controls ---------- */
const speedBtns = map.speeds.map((v, i) => {
  const b = el("button", null, `${v}×`);
  b.type = "button";
  b.setAttribute("aria-label", `Speed ${v} times`);
  b.setAttribute("aria-pressed", "false");
  b.title = `Key ${i + 1}`;
  b.addEventListener("click", () => post({ cmd: "speed", v }));
  $("speeds").append(b);
  return b;
});
$("b-toggle").addEventListener("click", () => post({ cmd: "toggle" }));
$("b-step").addEventListener("click", () => post({ cmd: "step" }));
$("b-skip").addEventListener("click", () => post({ cmd: "skip" }));

const visBtns = [...$("vision").querySelectorAll("button")];
const layerBtns = { trails: $("t-trails"), paths: $("t-paths"), labels: $("t-labels") };
function applyView() {
  tmap.setView({ ...S.view });
  for (const b of visBtns) setAttr(b, "aria-pressed", b.dataset.v === S.view.vision);
  for (const k in layerBtns) setAttr(layerBtns[k], "aria-pressed", S.view[k]);
}
for (const b of visBtns) b.addEventListener("click", () => { S.view.vision = b.dataset.v; applyView(); });
for (const k in layerBtns) layerBtns[k].addEventListener("click", () => { S.view[k] = !S.view[k]; applyView(); });
applyView();

const sels = { t: $("sel-t"), ct: $("sel-ct") };
for (const s of SIDES) {
  for (const [key, label] of map.opts[s] || []) { const o = el("option", null, label); o.value = key; sels[s].append(o); }
  sels[s].addEventListener("change", () => post({ cmd: "plan", side: s, v: sels[s].value }));
}
function syncSelects(force) {
  const sel = S.match?.sel;
  if (!sel) return;
  for (const s of SIDES) if ((force || document.activeElement !== sels[s]) && sel[s] != null) sels[s].value = sel[s];
}

function newMatch() {
  const v = $("seed").value.trim();
  if (!v) return post({ cmd: "new" });
  const n = Number(v);
  if (!Number.isInteger(n) || n < 0 || n > 4294967295) return toast("Seed must be a whole number from 0 to 4294967295");
  post({ cmd: "new", seed: n });
}
$("b-new").addEventListener("click", newMatch);
$("seed").addEventListener("keydown", e => { if (e.key === "Enter") newMatch(); });

addEventListener("keydown", e => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;
  const tag = e.target.tagName;
  if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
  const k = e.key;
  if (k === " ") {
    if (tag === "BUTTON" || tag === "SUMMARY") return;
    e.preventDefault(); post({ cmd: "toggle" });
  } else if (k === ".") post({ cmd: "step" });
  else if (k === "n" || k === "N") post({ cmd: "skip" });
  else if (k >= "1" && k <= "5") { const v = map.speeds[Number(k) - 1]; if (v != null) post({ cmd: "speed", v }); }
  else if (k === "v" || k === "V") { S.view.vision = VISIONS[(VISIONS.indexOf(S.view.vision) + 1) % VISIONS.length]; applyView(); }
  else if (k === "Escape") select(null);
});

/* ---------- match event ---------- */
const squadName = i => map.squads?.[i]?.name ?? `Squad ${i + 1}`;
const winName = w => (w === 0 ? "Terrorists" : "Counter-Terrorists");

function addAgg(m, name, won) { const a = m.get(name) ?? { p: 0, w: 0 }; a.p++; if (won) a.w++; m.set(name, a); }
let recKey = "";
function renderRecord(m) {
  const key = `${m.g}:${m.hist.length}:${m.hist.at(-1)?.r}`;
  if (key === recKey) return;
  recKey = key;
  const agg = [new Map(), new Map()];
  for (const h of m.hist) { addAgg(agg[0], h.t, h.win === 0); addAgg(agg[1], h.ct, h.win === 1); }
  const body = $("rec-body");
  body.replaceChildren();
  SIDES.forEach((s, si) => {
    const tb = el("table", "rec-t");
    tb.append(el("caption", s, s === "t" ? "Terrorist plans" : "Counter-Terrorist plans"));
    const hr = el("tr"); hr.append(el("th", null, "Plan"), el("th", null, "Played"), el("th", null, "Won"));
    const th = el("thead"); th.append(hr); tb.append(th);
    const tbd = el("tbody");
    const list = [...agg[si]].sort((a, b) => b[1].p - a[1].p || a[0].localeCompare(b[0]));
    for (const [name, a] of list) { const tr = el("tr"); tr.append(el("td", null, name), el("td", null, a.p), el("td", null, a.w)); tbd.append(tr); }
    if (!list.length) { const tr = el("tr"); const td = el("td", "muted", "No rounds yet"); td.colSpan = 3; tr.append(td); tbd.append(tr); }
    tb.append(tbd);
    body.append(tb);
  });
}

function renderHistory(m) {
  const byR = new Map(m.hist.map(h => [h.r, h]));
  slots.forEach((s, i) => {
    const h = byR.get(i);
    setCls(s, "win-t", h && h.win === 0);
    setCls(s, "win-ct", h && h.win === 1);
    setCls(s, "cur", !h && i === m.round && !m.over);
    setText(s, h ? (GLYPH[h.why] ?? "") : "");
    const title = h
      ? `Round ${i + 1}: ${squadName(h.squad)} (${h.win === 0 ? "T" : "CT"}) won, ${WHY[h.why] ?? h.why}. T plan: ${h.t}. CT plan: ${h.ct}.${h.site ? ` Planted at ${SITE[h.site]}.` : ""} Kills T ${h.kills?.[0] ?? 0}, CT ${h.kills?.[1] ?? 0}. ${Math.round(h.len)} s.`
      : `Round ${i + 1}${i === m.round && !m.over ? " (current)" : ""}`;
    if (s.title !== title) s.title = title;
  });
}

function onMatch(m) {
  S.match = m;
  m.hist ??= [];
  const sq = m.squad_t;
  setText($("sb-l-name"), squadName(sq));
  setText($("sb-r-name"), squadName(1 - sq));
  setText($("sb-l-score"), m.score?.[sq] ?? 0);
  setText($("sb-r-score"), m.score?.[1 - sq] ?? 0);
  setText($("rnd"), `Round ${Math.min(m.round + 1, ROUNDS)}/${ROUNDS}`);
  setText($("half"), m.round < 12 ? "1st half" : "2nd half");
  panels.forEach((P, si) => {
    const cur = m.cur?.[P.s];
    setText(P.squad, squadName(si === 0 ? sq : 1 - sq));
    if (!cur) return;
    setText(P.pname, cur.name);
    setText(P.psrc, cur.src);
    const key = JSON.stringify(cur.facts);
    if (P.factsKey !== key) {
      P.factsKey = key;
      P.facts.replaceChildren(...(cur.facts || []).map(([k, v]) => { const li = el("li"); li.append(el("span", "fk", k), el("span", null, v)); return li; }));
    }
  });
  renderHistory(m);
  renderRecord(m);
  syncSelects();
  setText($("about-meta"), `Policy ${map.policy ?? "-"} · economy ${map.econ ?? "-"} · seed ${m.seed} · match ${m.g}`);
  renderOverlays();
}

/* ---------- frame ---------- */
function updRow(R, p, f) {
  if (!p) return;
  const alive = !!p.al;
  setCls(R.btn, "dead", !alive);
  setText(R.nm, p.n);
  setText(R.wp, p.w);
  setText(R.mny, "$" + p.m);
  setText(R.kd, `${p.k ?? 0}/${p.d ?? 0}`);
  setHidden(R.ar, !p.ar);
  setHidden(R.kit, !p.kit);
  setHidden(R.sm, !p.sm);
  setHidden(R.fl, !(p.fl > 0));
  setText(R.fl, "FLASH" + (p.fl > 1 ? ` ×${p.fl}` : ""));
  setHidden(R.bl, !(alive && p.bl > 0));
  const b = f.bomb;
  setHidden(R.bomb, !(alive && b?.s === "carried" && (b.by === R.idx || b.by === p.n)));
  const to = place(p.to), rt = place(p.read?.to);
  setText(R.int, alive ? (p.lab || "") + (to ? ` → ${to}` : "") : "Down");
  const rd = alive && p.read ? `model reads: ${p.read.it} ${Math.round(p.read.p * 100)}%${rt ? `, ${rt}` : ""}` : "";
  setText(R.rd, rd);
  setHidden(R.rd, !rd);
}

function renderPanels(f) {
  panels.forEach((P, si) => {
    const t = f.tac?.[si];
    if (t) {
      setText(P.tph, t.ph + (t.site ? ` · site ${SITE[t.site]}` : ""));
      setText(P.tdet, t.txt);
      const has = t.left != null;
      setText(P.tleft, has ? fmt(t.left) : "");
      setHidden(P.bar, !has);
      if (has) {
        const tm = S.tacMax[si], k = t.ph;
        if (tm.k !== k) { tm.k = k; tm.m = Math.max(t.left, 0.1); } else tm.m = Math.max(tm.m, t.left);
        setW(P.fill, Math.min(100, (t.left / tm.m) * 100));
      }
    }
    P.rows.forEach((R, i) => updRow(R, f.p?.[si * 5 + i], f));
  });
}

const sd = x => (typeof x === "number" ? (x < 5 ? "t" : "ct") : "");
function feedItem(e, f) {
  const nm = x => (x == null ? "world" : typeof x === "number" ? (f.p?.[x]?.n ?? `#${x}`) : x);
  const who = x => el("span", "n " + sd(x), nm(x));
  const li = el("li", "k-" + e.k);
  li.append(el("span", "ts", fmt(Math.floor((e.t ?? 0) / TPS))));
  const body = el("span", "body");
  const sideTxt = s => (s === 0 || s === "t" || s === "T" ? "T" : "CT");
  switch (e.k) {
    case "kill": {
      const m = typeof e.d === "number" ? ` ${Math.round(e.d * 0.0254)} m` : "";
      body.append(who(e.a), el("span", "w", ` [${e.w ?? "?"}] `), el("span", "x", "▸ "), who(e.b), el("span", "d", m));
      break;
    }
    case "smoke": body.append(who(e.a), " threw a smoke"); break;
    case "flash": body.append(who(e.a), ` flashed ${e.hit?.length ?? 0}`); break;
    case "plant": body.append(who(e.a), ` planted at ${SITE[e.site] || "?"}`); break;
    case "drop": body.append(who(e.a), " dropped the bomb"); break;
    case "pickup": body.append(who(e.a), " picked up the bomb"); break;
    case "defuse": body.append(who(e.a), " defused the bomb"); break;
    case "explode": body.append("Bomb exploded"); break;
    case "contact": body.append(`Contact: ${sideTxt(e.side)} side`); break;
    case "phase": body.append(`${sideTxt(e.side)}: ${e.txt}`); break;
    case "end": body.append(`Round to ${e.win === 0 ? "T" : "CT"}: ${WHY[e.why] ?? e.why}`); break;
    default: body.append(e.k);
  }
  li.append(body);
  return li;
}
function renderFeed(f) {
  if (f.g !== S.g || f.r !== S.r) {
    S.g = f.g; S.r = f.r; S.seen.clear(); S.ann = S.ann.startsWith("final") ? S.ann : "";
    $("feed").replaceChildren();
    S.tacMax.forEach(t => { t.k = ""; });
  }
  const feed = $("feed");
  for (const e of f.ev || []) {
    if (S.seen.has(e.id)) continue;
    S.seen.add(e.id);
    feed.prepend(feedItem(e, f));
  }
  while (feed.children.length > 40) feed.lastChild.remove();
}

function renderControls(f) {
  const paused = !!f.paused;
  setHidden($("ic-pause"), paused);
  setHidden($("ic-play"), !paused);
  setText($("l-toggle"), paused ? "Play" : "Pause");
  setAttr($("b-toggle"), "aria-label", paused ? "Play" : "Pause");
  setDis($("b-step"), !paused);
  map.speeds.forEach((v, i) => setAttr(speedBtns[i], "aria-pressed", v === f.speed));
}

function onFrame(f) {
  S.frame = f;
  tmap.push(f, performance.now());
  const clock = $("clock");
  setText(clock, f.fuse != null ? Math.max(0, f.fuse).toFixed(1) : fmt(f.clock));
  setCls(clock, "danger", f.fuse != null);
  setText($("clock-label"), f.ph === "final" ? "Final" : f.ph === "over" ? "Round over" : f.ph === "brief" ? "Briefing" : f.fuse != null ? "Bomb planted" : f.paused ? "Paused" : "Live");
  for (let i = 0; i < 5; i++) {
    setCls(pips[0][i], "off", !f.p?.[i]?.al);
    setCls(pips[1][i], "off", !f.p?.[5 + i]?.al);
  }
  renderPanels(f);
  renderFeed(f);
  renderControls(f);
  renderOverlays();
}

/* ---------- overlays ---------- */
function resultInfo(f, m) {
  const h = m.hist.find(x => x.r === f.r);
  const end = (f.ev || []).filter(e => e.k === "end").pop();
  const win = h ? h.win : end?.win;
  if (win == null) return null;
  const why = h?.why ?? end?.why;
  const sq = h ? h.squad : (win === 0 ? m.squad_t : 1 - m.squad_t);
  const planned = SITE.indexOf(/^([AB]) /.exec(h?.t ?? m.cur?.t?.name ?? "")?.[1] ?? ""); // T plan names start with the main site
  const planted = h ? h.site : (f.bomb?.s === "planted" ? f.bomb.site : 0);
  let plan;
  if (planted) plan = planned && planned !== planted ? `T planned site ${SITE[planned]} but planted at ${SITE[planted]}` : `T planted at ${SITE[planted]}${planned ? " as planned" : ""}`;
  else plan = `T did not plant${planned ? ` (planned site ${SITE[planned]})` : ""}`;
  return { win, why, sq, plan };
}

function announce(key, text) {
  if (S.ann === key) return;
  S.ann = key;
  $("live").textContent = text;
}

function renderOverlays() {
  const f = S.frame, m = S.match;
  if (!f || !m || f.g !== m.g) return;
  const final = f.ph === "final" || (m.over && f.ph !== "over");
  const brief = f.ph === "brief" && !final;
  const over = f.ph === "over" && !final;
  setHidden($("brief"), !brief);
  setHidden($("result"), !over);
  setHidden($("final"), !final);

  if (brief) {
    setText($("br-kick"), `Round ${Math.min(m.round + 1, ROUNDS)} of ${ROUNDS} · ${m.round < 12 ? "1st" : "2nd"} half`);
    setText($("br-t-sq"), `T · ${squadName(m.squad_t)}`);
    setText($("br-ct-sq"), `CT · ${squadName(1 - m.squad_t)}`);
    setText($("br-t-name"), m.cur?.t?.name);
    setText($("br-ct-name"), m.cur?.ct?.name);
    setText($("br-t-src"), m.cur?.t?.src);
    setText($("br-ct-src"), m.cur?.ct?.src);
    setText($("br-cnt"), f.hold != null ? `Starts in ${Math.ceil(f.hold)} s` : "");
  }
  if (over) {
    const ri = resultInfo(f, m);
    if (ri) {
      setText($("rs-kick"), `Round ${f.r + 1} result`);
      setText($("rs-title"), `${squadName(ri.sq)} win as ${ri.win === 0 ? "Terrorists" : "Counter-Terrorists"}`);
      setText($("rs-why"), (WHY[ri.why] ?? ri.why ?? "").replace(/^./, c => c.toUpperCase()));
      setText($("rs-plan"), ri.plan);
      setCls($("result"), "win-t", ri.win === 0);
      setCls($("result"), "win-ct", ri.win === 1);
      announce(`r${f.g}:${f.r}`, `Round ${f.r + 1}: ${squadName(ri.sq)} win, ${WHY[ri.why] ?? ri.why}. ${ri.plan}.`);
    }
    setText($("rs-next"), f.hold != null && f.hold > 0 ? `Next round in ${Math.ceil(f.hold)} s` : "");
  }
  if (final) {
    const s0 = m.score?.[0] ?? 0, s1 = m.score?.[1] ?? 0;
    const title = m.winner == null ? "Match drawn" : `${squadName(m.winner)} win the match`;
    setText($("fn-title"), title);
    setText($("fn-score"), `${squadName(0)} ${s0} – ${s1} ${squadName(1)}`);
    setText($("fn-note"), `Seed ${m.seed}. Next match in ${Math.ceil(f.hold ?? 0)} s.`);
    announce(`final${m.g}`, `${title}. ${s0} to ${s1}.`);
  }
}

/* ---------- stream ---------- */
const banner = $("banner");
const setBanner = msg => { setHidden(banner, !msg); if (msg) setText(banner, msg); };
setBanner("Connecting to the simulator…");
const es = new EventSource("/stream");
es.onopen = () => { setBanner(""); S.g = null; recKey = ""; }; // the server may have been restarted: rebuild feed and record
es.onerror = () => setBanner(es.readyState === EventSource.CLOSED ? "Stream closed. Reload the page." : "Connection lost. Reconnecting…");
es.addEventListener("match", ev => { try { onMatch(JSON.parse(ev.data)); } catch (e) { console.error(e); } });
es.addEventListener("frame", ev => {
  try { const f = JSON.parse(ev.data); setBanner(""); onFrame(f); } catch (e) { console.error(e); }
});

const loop = t => {
  requestAnimationFrame(loop);
  tmap.draw(t);
};
requestAnimationFrame(loop);
