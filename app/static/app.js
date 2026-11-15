// Чат ИИ-консультанта EnergyTool: сессии, потоковые ответы (SSE), режим отладки, заявка.
const $ = (s) => document.querySelector(s);
const chat = $("#chat"), form = $("#form"), input = $("#input"), sendBtn = $("#sendBtn");
const params = new URLSearchParams(location.search);
if (params.get("embed")) document.body.classList.add("embed");

const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch {} },
};

let sessionId = null;
let busy = false;

const STARTERS = [
  "Вырос счёт за электроэнергию",
  "Хотим солнечную станцию",
  "Нужен учёт по объектам и цехам",
  "Ищем потери в электросети",
  "Подходит ли нам оптовый рынок?",
];
const WELCOME = "Здравствуйте! Я ИИ-консультант EnergyTool. Помогу разобраться, как снизить расходы на электроэнергию, " +
  "наладить учёт или найти потери, и подберу подходящее решение. Опишите вашу задачу своими словами.";

// ---------- отрисовка
function scrollDown() { chat.scrollTop = chat.scrollHeight; }

function addMsg(role, text) {
  const el = document.createElement("div");
  el.className = "msg " + (role === "user" ? "user" : "bot");
  el.textContent = text;
  chat.appendChild(el);
  scrollDown();
  return el;
}

function addChips(items, primary = []) {
  if (!items || !items.length) return;
  const box = document.createElement("div");
  box.className = "chips";
  for (const t of items) {
    const b = document.createElement("button");
    b.className = "chip" + (primary.includes(t) ? " primary" : "");
    b.type = "button";
    b.textContent = t;
    b.onclick = () => {
      box.remove();
      if (t === "Оставить заявку") startLead(); else send(t);
    };
    box.appendChild(b);
  }
  chat.appendChild(box);
  scrollDown();
}

function fmt(n) { return n == null ? "—" : n.toFixed(2) + " с"; }

function addDebug(meta) {
  if (!meta) return;
  const el = document.createElement("div");
  el.className = "debug";
  const parts = [`<b>Время ответа:</b> ${fmt(meta.t_total)}`];
  if (meta.t_retrieve != null) parts.push(`поиск ${fmt(meta.t_retrieve)}`);
  if (meta.t_first_token != null) parts.push(`первый токен ${fmt(meta.t_first_token)}`);
  if (meta.kind === "lead") parts.push("сценарий заявки (без RAG)");
  if (meta.rerank !== undefined) parts.push(`реранкер ${meta.rerank ? "✓" : "—"}`);
  if (meta.dense !== undefined) parts.push(`векторы ${meta.dense ? "✓" : "—"}`);
  if (meta.error) parts.push(`ошибка: ${meta.error}`);
  let html = parts.join(" · ");
  if (meta.sources && meta.sources.length) {
    html += "<ol>" + meta.sources.map((s) =>
      `<li>${esc(s.path)} <span class="s">(${esc(s.doc)})</span>` +
      (s.score != null ? ` <span class="score">${s.score.toFixed(3)}</span>` : "") + "</li>").join("") + "</ol>";
  }
  el.innerHTML = html;
  chat.appendChild(el);
  scrollDown();
}

function addLeadCard(card) {
  if (!card) return;
  const s = card.summary || {};
  const list = (a) => (a && a.length ? "<ul>" + a.map((x) => `<li>${esc(x)}</li>`).join("") + "</ul>" : "—");
  const el = document.createElement("div");
  el.className = "lead-card";
  el.innerHTML = `<h4>Заявка №${card.id ?? ""} передана менеджеру</h4><dl>
    <dt>Клиент</dt><dd>${esc(card.name)}</dd>
    <dt>Телефон</dt><dd>${esc(card.phone)}</dd>
    <dt>Компания</dt><dd>${esc(card.company)}</dd>
    <dt>Задача</dt><dd>${esc(s.task || "—")}</dd>
    <dt>Сведения</dt><dd>${list(s.facts)}</dd>
    <dt>Продукты</dt><dd>${list(s.products)}</dd>
    <dt>Уточнить</dt><dd>${list(s.open_questions)}</dd>
    <dt>Следующий шаг</dt><dd>${esc(s.next_step || "—")}</dd></dl>`;
  chat.appendChild(el);
  scrollDown();
}

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function welcome() {
  addMsg("bot", WELCOME);
  addChips(STARTERS);
}

// ---------- сессии
async function newSession() {
  const r = await fetch("/api/sessions", { method: "POST" });
  sessionId = (await r.json()).id;
  store.set("et_session", sessionId);
  chat.innerHTML = "";
  welcome();
  input.focus();
}

async function restore() {
  const saved = store.get("et_session");
  if (!saved) return newSession();
  const r = await fetch("/api/sessions/" + saved);
  if (!r.ok) return newSession();
  const data = await r.json();
  sessionId = saved;
  chat.innerHTML = "";
  welcome();
  for (const m of data.messages) {
    addMsg(m.role, m.content);
    if (m.role === "assistant") {
      addDebug(m.meta);
      if (m.meta && m.meta.lead_card) addLeadCard(m.meta.lead_card);
    }
  }
}

// ---------- отправка
async function send(text, action = null) {
  if (busy || (!text.trim() && !action)) return;
  busy = true;
  sendBtn.disabled = true;
  document.querySelectorAll(".chips").forEach((c) => c.remove());
  if (text.trim()) addMsg("user", text.trim());
  input.value = "";
  autosize();

  const bot = addMsg("bot", "");
  bot.classList.add("typing");
  let done = null;
  try {
    const r = await fetch(`/api/sessions/${sessionId}/messages`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, action }),
    });
    if (!r.ok) throw new Error("HTTP " + r.status);
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { value, done: end } = await reader.read();
      if (end) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const line = buf.slice(0, i).trim();
        buf = buf.slice(i + 2);
        if (!line.startsWith("data:")) continue;
        const ev = JSON.parse(line.slice(5));
        if (ev.type === "token") { bot.textContent += ev.text; scrollDown(); }
        else if (ev.type === "done") done = ev;
      }
    }
  } catch (e) {
    bot.textContent = "Не удалось получить ответ. Проверьте соединение и попробуйте ещё раз.";
  }
  bot.classList.remove("typing");
  if (done) {
    bot.textContent = done.text;
    addDebug(done.meta);
    if (done.lead_card) addLeadCard(done.lead_card);
    addChips(done.actions, ["Оставить заявку"]);
  }
  busy = false;
  sendBtn.disabled = false;
  input.focus();
}

function startLead() { send("Хочу оставить заявку", "lead_start"); }

// ---------- события UI
form.addEventListener("submit", (e) => { e.preventDefault(); send(input.value); });
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(input.value); }
});
function autosize() { input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 160) + "px"; }
input.addEventListener("input", autosize);
$("#newBtn").onclick = () => { if (!busy) newSession(); };
$("#leadBtn").onclick = () => startLead();
const dbg = $("#debugToggle");
dbg.checked = store.get("et_debug") === "1" || params.get("debug") === "1";
document.body.classList.toggle("debug-on", dbg.checked);
dbg.onchange = () => { document.body.classList.toggle("debug-on", dbg.checked); store.set("et_debug", dbg.checked ? "1" : "0"); };

restore();
