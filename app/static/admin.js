// Страница менеджера: заявки с резюме и история всех диалогов (включая диалоги без заявки).
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const when = (t) => new Date(t * 1000).toLocaleString("ru-RU");
const list = (a) => (a && a.length ? "<ul>" + a.map((x) => `<li>${esc(x)}</li>`).join("") + "</ul>" : "—");
let current = null;

async function loadLeads() {
  const leads = await (await fetch("/api/leads")).json();
  const box = $("#leads");
  if (!leads.length) { box.innerHTML = '<p class="empty">Заявок пока нет.</p>'; return; }
  box.innerHTML = `<table class="leads"><thead><tr>
      <th>№</th><th>Когда</th><th>Клиент</th><th>Задача</th><th>Продукты</th><th>Уточнить</th><th>Диалог</th>
    </tr></thead><tbody>${leads.map((l) => `<tr>
      <td>${l.id}</td><td>${when(l.created_at)}</td>
      <td><b>${esc(l.name)}</b><br>${esc(l.phone)}<br>${esc(l.company)}</td>
      <td>${esc(l.summary.task)}${l.summary.facts && l.summary.facts.length ? list(l.summary.facts) : ""}
          ${l.summary.next_step ? `<div><i>Шаг:</i> ${esc(l.summary.next_step)}</div>` : ""}</td>
      <td>${list(l.summary.products)}</td><td>${list(l.summary.open_questions)}</td>
      <td><button class="chip" data-open="${l.session_id}">Открыть</button></td></tr>`).join("")}</tbody></table>`;
  box.querySelectorAll("[data-open]").forEach((b) => (b.onclick = () => { tab("sessions"); openSession(b.dataset.open); }));
}

async function loadSessions() {
  const items = await (await fetch("/api/sessions")).json();
  const box = $("#sessionList");
  box.innerHTML = items.length ? items.map((s) => `
    <div class="item${s.id === current ? " active" : ""}" data-id="${s.id}">
      <div class="t">${esc(s.title || "(пустой диалог)")}${s.leads ? '<span class="badge">заявка</span>' : ""}</div>
      <div class="s">${when(s.updated_at)} · сообщений: ${s.messages}</div>
    </div>`).join("") : '<div class="item empty">Диалогов пока нет</div>';
  box.querySelectorAll("[data-id]").forEach((el) => (el.onclick = () => openSession(el.dataset.id)));
}

async function openSession(id) {
  current = id;
  document.querySelectorAll("#sessionList .item").forEach((el) => el.classList.toggle("active", el.dataset.id === id));
  const data = await (await fetch("/api/sessions/" + id)).json();
  const view = $("#sessionView");
  view.innerHTML = `<div class="s">Сессия ${esc(id)} · начата ${when(data.session.created_at)}</div>`;
  for (const m of data.messages) {
    const el = document.createElement("div");
    el.className = "msg " + (m.role === "user" ? "user" : "bot");
    el.textContent = m.content;
    view.appendChild(el);
    if (m.role === "assistant" && m.meta) {
      const d = document.createElement("div");
      d.className = "debug";
      const src = (m.meta.sources || []).map((s) => `<li>${esc(s.path)}</li>`).join("");
      d.innerHTML = `<b>Время:</b> ${m.meta.t_total ?? "—"} с` +
        (m.meta.kind === "lead" ? " · сценарий заявки" : "") + (src ? `<ol>${src}</ol>` : "");
      view.appendChild(d);
    }
  }
  if (!data.messages.length) view.insertAdjacentHTML("beforeend", '<div class="empty">Диалог пуст</div>');
}

function tab(name) {
  document.querySelectorAll("[data-tab]").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
  $("#leads").hidden = name !== "leads";
  $("#sessions").hidden = name !== "sessions";
}

document.querySelectorAll("[data-tab]").forEach((b) => (b.onclick = () => tab(b.dataset.tab)));
$("#refresh").onclick = () => { loadLeads(); loadSessions(); if (current) openSession(current); };
loadLeads();
loadSessions();
