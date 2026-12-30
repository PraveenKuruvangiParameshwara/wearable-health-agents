"use strict";
const $ = (id) => document.getElementById(id);
const state = { user: null };

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text; // textContent only: backend text is never parsed as HTML
  return e;
}

function showError(msg) {
  const t = $("error");
  t.textContent = msg;
  t.classList.remove("hidden");
  setTimeout(() => t.classList.add("hidden"), 6000);
}

async function api(path, body) {
  const res = await fetch("/api" + path, body
    ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
    : undefined);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(data.detail || data.error || res.statusText);
    throw err;
  }
  return data;
}

function guard(fn) {
  return async (...a) => { try { await fn(...a); } catch (e) { showError(e.message); } };
}

function fmt(v) {
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(2);
  if (v !== null && typeof v === "object") return JSON.stringify(v);
  return String(v);
}

function cards(container, obj) {
  container.replaceChildren();
  for (const [k, v] of Object.entries(obj || {})) {
    const c = el("div", "card");
    c.append(el("div", "label", k.replaceAll("_", " ")), el("div", "val", fmt(v)));
    container.append(c);
  }
}

async function loadSnapshot() {
  const r = await api(`/users/${encodeURIComponent(state.user)}/readiness`);
  $("readiness").textContent = fmt(r.readiness_score);
  cards($("components"), r.components);
}

function drawChart(values) {
  const svg = $("chart");
  svg.replaceChildren();
  if (!values.length) return;
  const min = Math.min(...values), max = Math.max(...values), span = max - min || 1;
  const pts = values.map((v, i) => [values.length === 1 ? 300 : (i / (values.length - 1)) * 600, 160 - ((v - min) / span) * 140]);
  const ns = "http://www.w3.org/2000/svg";
  const poly = (tag, points) => { const p = document.createElementNS(ns, tag); p.setAttribute("points", points); return p; };
  const line = pts.map((p) => p.join(",")).join(" ");
  svg.append(poly("polygon", `0,180 ${line} 600,180`), poly("polyline", line));
}

async function runForecast() {
  const btn = $("runForecast");
  btn.disabled = true;
  try {
    const r = await api("/forecast", { userId: state.user, metric: $("metric").value, horizon: Number($("horizon").value) });
    $("forecastMeta").textContent = `${r.metric.replaceAll("_", " ")} · best method: ${r.best_method}`;
    drawChart(r.forecast);
    const flat = {};
    r.forecast.forEach((v, i) => (flat[`day +${i + 1}`] = v));
    cards($("forecastMetrics"), { ...flat, ...Object.fromEntries(Object.entries(r.metrics || {}).map(([k, v]) => ["metric: " + k, v])) });
  } finally { btn.disabled = false; }
}

function addMsg(who, content, me) {
  const m = el("div", "msg" + (me ? " me" : ""));
  if (who) m.append(el("div", "who", who));
  if (typeof content === "string") m.append(document.createTextNode(content));
  else {
    const dl = el("dl");
    for (const [k, v] of Object.entries(content)) dl.append(el("dt", "", k.replaceAll("_", " ")), el("dd", "", fmt(v)));
    m.append(dl);
  }
  $("chatLog").append(m);
  m.scrollIntoView({ block: "end" });
}

async function sendChat(ev) {
  ev.preventDefault();
  const text = $("chatInput").value.trim();
  if (!text) return;
  $("chatInput").value = "";
  addMsg("", text, true);
  const r = await api("/chat", { userId: state.user, message: text });
  addMsg(r.agent.replaceAll("_", " "), r.result);
}

async function askRag(ev) {
  ev.preventDefault();
  const r = await api("/rag", { userId: state.user, query: $("ragInput").value.trim() });
  const a = $("ragAnswer");
  a.classList.remove("hidden");
  a.replaceChildren(el("div", "label", "answer · " + r.backend), el("div", "", r.answer));
  $("ragSources").replaceChildren(...(r.retrieved || []).map((p) => el("div", "src", "• " + (p.source || p.title || "") + " — " + (p.text || p.content || "").slice(0, 220))));
}

function switchTab(name) {
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === name));
}

async function init() {
  document.querySelectorAll("#tabs button").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
  $("runForecast").addEventListener("click", guard(runForecast));
  $("chatForm").addEventListener("submit", guard(sendChat));
  $("ragForm").addEventListener("submit", guard(askRag));
  $("user").addEventListener("change", guard(async () => { state.user = $("user").value; await loadSnapshot(); }));
  try {
    await api("/status");
    $("backend").textContent = "backend online";
    $("backend").classList.add("ok");
  } catch (e) {
    $("backend").textContent = "backend offline";
    $("backend").classList.add("bad");
    showError(e.message);
    return;
  }
  await guard(async () => {
    const [users, metrics] = await Promise.all([api("/users"), api("/metrics")]);
    $("user").replaceChildren(...users.users.map((u) => { const o = el("option", "", u); o.value = u; return o; }));
    $("metric").replaceChildren(...metrics.sort().map((m) => { const o = el("option", "", m.replaceAll("_", " ")); o.value = m; return o; }));
    state.user = $("user").value;
    await loadSnapshot();
  })();
}
init();
