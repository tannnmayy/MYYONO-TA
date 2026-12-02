// The chat page. It is only a view: the server holds the conversation and decides what counts as said.
// Every streamed piece carries its reply's turn number; a piece from a reply that has ended is never shown.
"use strict";

const $ = (id) => document.getElementById(id);
const log = $("log"), input = $("input"), stopBtn = $("stop");
let ws = null, sid = null, backoff = 500;
let activeTurn = null;          // the reply being streamed now
const ended = new Set();        // replies that are over: their late pieces are dropped
const bubbles = new Map();      // turn -> its assistant bubble
const texts = new Map();        // turn -> the text shown so far
let firstSince = null, slowTimer = null;

try { sid = localStorage.getItem("task4.session"); } catch (e) { sid = null; }
// Memory belongs to the user, not to a conversation: the id stays when "New conversation" starts a new one.
let user = null;
try { user = localStorage.getItem("task4.user"); } catch (e) {}
if (!user) { user = "user-" + Math.random().toString(36).slice(2, 10); try { localStorage.setItem("task4.user", user); } catch (e) {} }

// ---------------------------------------------------------------- connection
function connect() {
  setState("connecting…", false);
  ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws");
  ws.onopen = () => { backoff = 500; ws.send(JSON.stringify({ type: "hello", session: sid, user })); };
  ws.onmessage = (ev) => handle(JSON.parse(ev.data));
  ws.onclose = () => {
    setState("disconnected, reconnecting…", false);
    setTimeout(connect, backoff); backoff = Math.min(backoff * 2, 8000);
  };
}
function send(obj) { if (ws && ws.readyState === 1) ws.send(JSON.stringify(obj)); }
function setState(text, on) { $("state").textContent = text; $("conn").className = "dot " + (on ? "on" : "off"); }

// ---------------------------------------------------------------- rendering
function scroll() { log.scrollTop = log.scrollHeight; }
function add(cls, text) {
  const el = document.createElement("div"); el.className = cls; el.textContent = text;
  log.appendChild(el); scroll(); return el;
}
function botBubble(turn) {
  if (!bubbles.has(turn)) { const el = add("msg bot pending", ""); bubbles.set(turn, el); texts.set(turn, ""); }
  return bubbles.get(turn);
}
function tagTurn(turn, label) {
  const el = bubbles.get(turn); if (!el) return;
  el.classList.remove("pending");
  const t = document.createElement("span"); t.className = "tag"; t.textContent = label; el.appendChild(t);
}
const STATUS = { cut_off: "cut off by you", stopped: "stopped", failed: "connection dropped" };

function renderHistory(h) {
  log.innerHTML = ""; bubbles.clear(); texts.clear();
  if (h.summary) add("meta left", "Earlier conversation summarised: " + h.summary);
  for (const t of h.turns) {
    if (t.role === "user") { add("msg user", t.text); continue; }
    const el = add("msg bot", t.text || "");
    if (t.status !== "complete") { const s = document.createElement("span"); s.className = "tag"; s.textContent = STATUS[t.status] || t.status; el.appendChild(s); }
    for (const n of t.notes || []) add("action", n.replace(/^action: /, "✓ "));
  }
}
function renderReminders(items) {
  const ul = $("reminders"); ul.innerHTML = "";
  if (!items.length) { ul.innerHTML = '<li class="muted">none yet</li>'; return; }
  for (const r of items) { const li = document.createElement("li"); li.textContent = `#${r.id} ${r.time} · ${r.text}`; ul.appendChild(li); }
}
function renderContext(msg) {
  $("tokens").textContent = `· ~${msg.tokens} of ${msg.budget} tokens`;
  const ol = $("context"); ol.innerHTML = "";
  for (const m of msg.messages) {
    const li = document.createElement("li");
    const r = document.createElement("span"); r.className = "role"; r.textContent = m.role + ": ";
    li.appendChild(r); li.appendChild(document.createTextNode(m.text)); ol.appendChild(li);
  }
}
// The action timeline: one line per action, updated as it moves planned → waiting → done / never ran / ...
const actionEls = new Map();
const OUTCOME = {
  planned: "planned", waiting: "waiting", running: "running", retrying: "retrying", done: "done",
  never_ran: "never ran", not_repeated: "not repeated", unknown: "outcome unknown", failed: "failed",
};
function describe(a) {
  const args = a.args || {};
  if (a.tool === "set_reminder") return `set reminder: ${args.text ?? "?"} at ${args.time ?? "?"}`;
  if (a.tool === "update_reminder") return `change reminder #${args.reminder_id}${args.time ? " to " + args.time : ""}${args.text ? " · " + args.text : ""}`;
  if (a.tool === "cancel_reminder") return `cancel reminder #${args.reminder_id}`;
  if (a.tool === "send_message") return `send message to ${args.to}: "${args.text}"`;
  if (a.tool === "list_reminders") return "read reminders";
  if (a.tool === "remember") return `remember ${args.key} = ${args.value} (${args.kind})`;
  if (a.tool === "forget_memory") return `forget ${args.key}`;
  return a.tool;
}
function renderAction(a) {
  const ol = $("actions");
  if (!actionEls.size) ol.innerHTML = "";
  let li = actionEls.get(a.id);
  if (!li) { li = document.createElement("li"); actionEls.set(a.id, li); ol.prepend(li); }
  li.className = "o-" + a.outcome;
  const why = a.why || (a.deduplicated ? "retried after a lost reply: done once, not twice" : "") ||
              (a.attempts > 1 ? `${a.attempts} attempts` : "");
  li.innerHTML = "";
  const what = document.createElement("div"); what.className = "what"; what.textContent = `#${a.id} ${describe(a)}`;
  const badge = document.createElement("span"); badge.className = "badge"; badge.textContent = OUTCOME[a.outcome] || a.outcome;
  what.appendChild(badge); li.appendChild(what);
  if (why) { const w = document.createElement("div"); w.className = "why"; w.textContent = why; li.appendChild(w); }
  if (["done", "never_ran", "not_repeated", "unknown", "failed"].includes(a.outcome) && a.tool !== "list_reminders") {
    const mark = { done: "✓", never_ran: "⊘", not_repeated: "↺", unknown: "?", failed: "✗" }[a.outcome];
    add("action" + (a.outcome === "done" ? "" : " refused"), `${mark} ${describe(a)} · ${OUTCOME[a.outcome]}${why ? " (" + why + ")" : ""}`);
  }
}
function when(ts) { return new Date(ts * 1000).toLocaleString([], { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }); }
function renderMemories(items, pending, addOnly) {
  if (items) {
    const ul = $("memories"); ul.innerHTML = "";
    if (!items.length) ul.innerHTML = '<li class="muted">nothing yet</li>';
    for (const mem of items) {
      const li = document.createElement("li");
      const t = document.createElement("span");
      t.innerHTML = `<span class="k"></span> <b></b>` + (mem.kind === "temporary" ? ` <span class="tmp"></span>` : "");
      t.querySelector(".k").textContent = mem.key + ":"; t.querySelector("b").textContent = mem.value;
      if (mem.kind === "temporary") t.querySelector(".tmp").textContent = "temporary, until " + when(mem.expires_at);
      const del = document.createElement("button"); del.textContent = "✕"; del.title = "Forget this";
      del.addEventListener("click", () => send({ type: "memory_delete", id: mem.id }));
      li.appendChild(t); li.appendChild(del); ul.appendChild(li);
    }
  }
  const box = $("confirms"); if (!addOnly) box.innerHTML = "";
  for (const p of pending || []) {
    const d = document.createElement("div"); d.className = "confirm";
    d.textContent = `To confirm: ${p.key} is "${p.stored}", but you said "${p.heard}". The next reply asks you.`;
    box.appendChild(d);
  }
}
function renderNoticing(items) {
  const ul = $("noticing"); ul.innerHTML = "";
  if (!items.length) { ul.innerHTML = '<li class="muted">nothing yet</li>'; return; }
  for (const o of items) { const li = document.createElement("li"); li.textContent = `${o.key}: ${o.value} · ${o.seen} of ${o.needed} conversations`; ul.appendChild(li); }
}
function renderUsed(m) {
  $("memmode").textContent = m.mode ? "· " + m.mode : "";
  const ul = $("memused"); ul.innerHTML = "";
  if (!m.items.length) { ul.innerHTML = '<li class="muted">none</li>'; return; }
  for (const x of m.items) {
    const li = document.createElement("li");
    li.textContent = `${x.key}: ${x.value}  ·  ${x.why}${x.score != null ? " " + x.score.toFixed(2) : ""}`;
    ul.appendChild(li);
  }
}
function renderRoute(m) {
  const el = add("route" + (m.private ? " private" : m.where === "local" ? " local" : ""), "");
  const where = m.where === "local" ? (m.private ? "🔒 private · on-device" : "on-device") : m.where === "cloud" ? "cloud" : "no model";
  el.innerHTML = "→ <b></b> · <span></span>";
  el.querySelector("b").textContent = where; el.querySelector("span").textContent = m.why;
}
function renderMeter(m) {
  const turns = (m.turns_local || 0) + (m.turns_cloud || 0) + (m.turns_private || 0);
  const onDevice = (m.turns_local || 0) + (m.turns_private || 0);
  const rows = [["Turns on-device", onDevice], ["  of which private", m.turns_private || 0], ["Turns in the cloud", m.turns_cloud || 0],
                ["Handed up by the device", m.handovers || 0], ["Device plans refused by checks", m.vetoed_plans || 0],
                ["Cloud calls (replies, memory, summaries)", m.cloud_calls || 0], ["Cloud embeddings", m.cloud_embeddings || 0],
                ["Cloud tokens in / out", `${m.cloud_tokens_in || 0} / ${m.cloud_tokens_out || 0}`],
                ["On-device tokens in / out", `${m.local_tokens_in || 0} / ${m.local_tokens_out || 0}`]];
  const box = $("routing"); box.innerHTML = "";
  const big = document.createElement("div"); big.className = "big";
  big.textContent = turns ? `${Math.round(100 * onDevice / turns)}% on-device` : "no turns yet"; box.appendChild(big);
  for (const [k, v] of rows) { const a = document.createElement("span"); a.textContent = k; const b = document.createElement("span"); b.textContent = v; box.appendChild(a); box.appendChild(b); }
}
let privateOn = false;
function setPrivate(on) { privateOn = !!on; $("private").setAttribute("aria-pressed", String(privateOn)); }
$("private").addEventListener("click", () => send({ type: "private", on: !privateOn }));
function syncDrills(d) {
  $("d-slow").checked = d.delay_s > 0; $("d-lose").checked = d.lose_reply > 0; $("d-refuse").checked = d.refuse > 0;
  $("d-offline").checked = !!d.offline; $("d-localoff").checked = !!d.local_off; $("d-drop").checked = d.drop_stream_after > 0; $("d-repeat").checked = !!d.repeat_calls;
}
function renderOutbox(items) {
  const ul = $("outbox"); ul.innerHTML = "";
  if (!items.length) { ul.innerHTML = '<li class="muted">none yet</li>'; return; }
  for (const x of items) { const li = document.createElement("li"); li.textContent = `#${x.id} to ${x.recipient}: ${x.text}`; ul.appendChild(li); }
}
function busy(on) {
  stopBtn.disabled = !on;
  clearTimeout(slowTimer);
  if (on) {
    setState("thinking…", true);
    slowTimer = setTimeout(() => { if (activeTurn !== null) setState("still working…", true); }, 5000);
  } else setState("ready", true);
}

// ---------------------------------------------------------------- events from the server
function handle(m) {
  switch (m.type) {
    case "welcome":
      sid = m.session; try { localStorage.setItem("task4.session", sid); } catch (e) {}
      $("sid").textContent = sid; renderHistory(m.history); renderReminders(m.reminders); renderOutbox(m.outbox || []);
      $("actions").innerHTML = '<li class="muted">none yet</li>'; actionEls.clear();
      for (const a of m.actions || []) renderAction({ ...a, type: "action" });
      $("userid").textContent = m.user || user; renderMemories(m.memories || [], m.pending_confirms || []); renderNoticing(m.observations || []);
      renderUsed({ items: m.memory_used || [], mode: "" });
      setPrivate(!!m.private_mode); if (m.meter) renderMeter(m.meter);
      setState("ready", true); break;
    case "user":
      add("msg user", m.text);
      if (m.joined) add("joined", "joined to your previous message: no reply had reached you yet");
      break;
    case "turn_start":
      activeTurn = m.turn; firstSince = performance.now(); busy(true); botBubble(m.turn); hideError(); break;
    case "context": renderContext(m); break;
    case "delta":
      if (ended.has(m.turn) || m.turn !== activeTurn) return;     // a late piece of a reply that is over
      { const el = botBubble(m.turn); el.textContent += m.text; texts.set(m.turn, texts.get(m.turn) + m.text); }
      if (firstSince !== null) { setState("answering…", true); firstSince = null; }
      scroll(); voice.feed(m.turn, m.text); break;
    case "action": renderAction(m); break;
    case "reminders": renderReminders(m.items); if (m.outbox) renderOutbox(m.outbox); break;
    case "drills": syncDrills(m); break;
    case "memories": renderMemories(m.items, m.pending || []); renderNoticing(m.observing || []); break;
    case "route": renderRoute(m); break;
    case "meter": renderMeter(m); break;
    case "private": setPrivate(m.on); break;
    case "vet": add("action refused", `⊘ the on-device plan ${m.tool} was refused by the checks: ${m.why} → the cloud model takes it`); break;
    case "memory_used": renderUsed(m); break;
    case "memory_confirm": renderMemories(null, [m], true); break;
    case "turn_end": {
      ended.add(m.turn);
      if (m.turn === activeTurn) { activeTurn = null; busy(false); }
      const el = bubbles.get(m.turn);
      if (m.status === "complete") {
        if (el) el.classList.remove("pending");
        add("meta left", `${m.where === "local" ? "on-device" : "cloud"} · first words ${m.first_text_s ?? "–"} s · done ${m.total_s} s · ${m.model}`);
        voice.finish(m.turn);
      } else {
        if (el && !m.stored) el.remove();            // nothing of it reached you: it is not part of the conversation
        else {
          const shown = texts.get(m.turn) || "";
          if (el && m.kept_chars !== undefined && m.kept_chars < shown.length) el.textContent = shown.slice(0, m.kept_chars);
          tagTurn(m.turn, STATUS[m.status] || m.status);
        }
        if (m.stop_ms !== undefined) add("meta left", `reply ended ${m.stop_ms} ms after your ${m.status === "stopped" ? "Stop" : "interruption"}`);
        voice.cancel(m.turn);
      }
      break;
    }
    case "heard": {           // voice: only the part you heard is kept
      const el = bubbles.get(m.turn); if (el) { el.textContent = m.text; tagTurn(m.turn, "heard up to here"); }
      break;
    }
    case "summary":
      $("summary").hidden = !m.summary; $("summary").textContent = "Summary: " + m.summary;
      add("meta left", `${m.folded} older turns folded into the summary${m.ok ? "" : " (summary failed: dropped)"}`);
      break;
    case "error": showError(m.text, m.retry); break;
  }
}
function showError(text, retry) { $("errortext").textContent = text; $("retry").hidden = !retry; $("errorbar").hidden = false; }
function hideError() { $("errorbar").hidden = true; }

// ---------------------------------------------------------------- user actions
$("form").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = input.value.trim(); if (!text) return;
  input.value = ""; voice.silence(); send({ type: "message", text });
  typingPing = 0;      // the next keystroke is new typing, and must say so at once
});
stopBtn.addEventListener("click", () => { voice.silence(); send({ type: "stop" }); });
$("retry").addEventListener("click", () => { hideError(); send({ type: "retry" }); });
// Typing pauses any action that is waiting to run (it never cancels one: only a sent message does).
let typingPing = 0;
input.addEventListener("input", () => {
  const now = Date.now();
  if (input.value.trim() && now - typingPing > 1500) { typingPing = now; send({ type: "activity", on: true, source: "typing" }); }
  if (!input.value.trim()) { typingPing = 0; send({ type: "activity", on: false, source: "typing" }); }
});
input.addEventListener("blur", () => { if (typingPing) { typingPing = 0; send({ type: "activity", on: false, source: "typing" }); } });
// Drills: switch failures on, to see how each is handled
$("d-slow").addEventListener("change", (e) => send({ type: "drill", delay_s: e.target.checked ? 3 : 0 }));
$("d-lose").addEventListener("change", (e) => send({ type: "drill", lose_reply: e.target.checked ? 1 : 0 }));
$("d-refuse").addEventListener("change", (e) => send({ type: "drill", refuse: e.target.checked ? 1 : 0 }));
$("d-time").addEventListener("change", (e) => send({ type: "drill", clock_offset_days: e.target.checked ? 7 : 0 }));
$("d-offline").addEventListener("change", (e) => send({ type: "drill", offline: e.target.checked }));
$("d-localoff").addEventListener("change", (e) => send({ type: "drill", local_off: e.target.checked }));
$("d-drop").addEventListener("change", (e) => send({ type: "drill", drop_stream_after: e.target.checked ? 2 : 0 }));
$("d-repeat").addEventListener("change", (e) => send({ type: "drill", repeat_calls: e.target.checked }));
$("newsession").addEventListener("click", () => {
  try { localStorage.removeItem("task4.session"); } catch (e) {}
  sid = null; if (ws) ws.close();
});

// ---------------------------------------------------------------- voice (browser speech, optional)
// Speech in: the browser's speech recognition; its final words are sent as an ordinary message.
// Speech out: the reply is read sentence by sentence as it streams. Talking over it (words, not just sound)
// stops the voice and tells the server how much of the reply was actually heard, so only that is kept.
const voice = (() => {
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  const synth = window.speechSynthesis;
  let on = false, rec = null, bargedIn = false;
  let turn = null, buffer = "", consumed = 0;   // the reply being read, text not yet queued, chars queued so far
  let spoken = 0, current = null;                 // chars fully spoken; the sentence being spoken {start, len, at}
  const queue = [];

  function speaking() { return synth && (synth.speaking || synth.pending || queue.length > 0); }
  function heard() { return current ? current.start + Math.min(current.at, current.len) : spoken; }

  function speak(text, start) {
    const u = new SpeechSynthesisUtterance(text);
    const item = { start, len: text.length, at: 0 };
    u.onstart = () => { current = item; };
    u.onboundary = (e) => { item.at = e.charIndex; };
    u.onend = () => { spoken = item.start + item.len; if (current === item) current = null; queue.shift(); };
    queue.push(item); synth.speak(u);
  }
  function pump(final) {
    // whole sentences only: "3.5" or "Dr." mid-stream must not split a sentence
    let m;
    while ((m = buffer.match(/^([\s\S]*?[.!?])(\s+)/))) {
      const sentence = m[1]; speak(sentence.trim(), consumed + (sentence.length - sentence.trimStart().length));
      consumed += m[0].length; buffer = buffer.slice(m[0].length);
    }
    if (final && buffer.trim()) { speak(buffer.trim(), consumed + (buffer.length - buffer.trimStart().length)); consumed += buffer.length; buffer = ""; }
  }
  function reset(t) { turn = t; buffer = ""; consumed = 0; spoken = 0; current = null; queue.length = 0; }

  function bargeIn() {
    if (bargedIn) return;
    const live = activeTurn !== null || speaking();
    if (!live || turn === null) return;
    bargedIn = true;
    const h = heard();
    synth.cancel(); queue.length = 0;
    send({ type: "interrupt", turn, heard: h });
  }

  function startRec() {
    rec = new SR(); rec.continuous = true; rec.interimResults = true; rec.lang = navigator.language || "en-US";
    // Speaking pauses any action waiting to run (like typing); words over the reply interrupt it; the final
    // words are sent as a message, which is what voids an outdated plan.
    let speakPing = 0;
    rec.onspeechstart = () => { speakPing = Date.now(); send({ type: "activity", on: true, source: "voice" }); };
    rec.onresult = (e) => {
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const text = e.results[i][0].transcript.trim();
        if (!e.results[i].isFinal) {
          if (Date.now() - speakPing > 1500) { speakPing = Date.now(); send({ type: "activity", on: true, source: "voice" }); }
          if (text.replace(/\W/g, "").length >= 2) bargeIn();
          continue;
        }
        if (text) { bargedIn = false; send({ type: "message", text }); }
        else send({ type: "activity", on: false, source: "voice" });
      }
    };
    rec.onspeechend = () => send({ type: "activity", on: false, source: "voice" });
    rec.onend = () => { if (on) { try { rec.start(); } catch (e) {} } };
    rec.onerror = (e) => { if (e.error === "not-allowed") { toggle(false); showError("Microphone blocked: allow it in the browser to use voice.", false); } };
    rec.start();
  }
  function toggle(want) {
    if (!SR || !synth) { showError("This browser has no speech recognition: use Chrome or Edge for voice.", false); return; }
    on = want; $("mic").setAttribute("aria-pressed", String(on)); $("voicehint").hidden = !on;
    if (on) startRec(); else { if (rec) { rec.onend = null; rec.stop(); } synth.cancel(); queue.length = 0; }
  }
  $("mic").addEventListener("click", () => toggle(!on));

  return {
    feed(t, text) { if (!on) return; if (t !== turn) { reset(t); bargedIn = false; } buffer += text; pump(false); },
    finish(t) { if (on && t === turn) pump(true); },
    cancel(t) { if (on && t === turn) { synth.cancel(); queue.length = 0; } },
    silence() { if (on && speaking() && turn !== null) { const h = heard(); synth.cancel(); queue.length = 0; send({ type: "interrupt", turn, heard: h }); } },
  };
})();

connect();
