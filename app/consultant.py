"""Логика консультанта: RAG-ответы, предложение связаться с менеджером, сбор заявки и резюме.

Каждый ход возвращает поток событий для SSE:
  {"type": "meta", ...}            — отладка до генерации (источники, время поиска)
  {"type": "token", "text": "…"}   — кусок ответа
  {"type": "done", ...}            — финальное сообщение, отладка, состояние заявки, быстрые кнопки
"""

from __future__ import annotations

import json
import os
import re
import threading
import time

import httpx

import energy_rag as rag
from storage import Storage

OFFER_AFTER_TURNS = 3      # после стольких вопросов клиента бот сам предлагает оставить заявку
WEBHOOK_URL = os.getenv("LEAD_WEBHOOK_URL", "").strip()

CONTACT_INTENT = re.compile(
    r"(свяж[иу]тесь|связаться|свяжется|соедините|перезвон|позвоните|созвон|"
    r"оставить (заявку|контакт|телефон|номер)|оформить заявку|хочу заявку|остав(лю|ить) заявк|"
    r"передайте менеджер|(нужен|позовите|хочу|дайте) (менеджер|специалист)|поговорить с (менеджер|специалист)|"
    r"коммерческое предложение|хочу (заказать|подключить|купить|расчёт|расчет))", re.I)
AFFIRMATIVE = re.compile(r"^\s*(да|давайте|давай|хорошо|ок|окей|ладно|согласен|согласна|можно|конечно|оставлю)\b", re.I)
REFUSAL = re.compile(
    r"(не (хочу|готов|буду|надо|нужно)|передумал|отмена|отменить|не сейчас|позже|потом|без заявки|не оставлю)", re.I)
PHONE = re.compile(r"(?:\+7|8|7)?[\s\-(]*\d{3}[\s\-)]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}")

FIELD_NAMES = {"name": "ФИО", "phone": "телефон", "company": "название компании"}

OFFER_TEXT = ("Если хотите, могу передать вашу задачу менеджеру МТС EnergyTool: он подготовит бесплатную "
              "предварительную оценку по вашему объекту.")
CONSENT = "Отправляя контакты, вы соглашаетесь на обработку персональных данных. В прототипе используйте тестовые данные."


def normalize_phone(raw: str | None) -> str | None:
    if not raw:
        return None
    digits = re.sub(r"\D", "", raw)
    if len(digits) == 11 and digits[0] in "78":
        digits = digits[1:]
    if len(digits) != 10:
        return None
    return f"+7 {digits[:3]} {digits[3:6]}-{digits[6:8]}-{digits[8:]}"


def parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except ValueError:
        return {}


class Consultant:
    def __init__(self, kb: rag.KnowledgeBase, api: rag.Api, storage: Storage):
        self.kb, self.api, self.storage = kb, api, storage

    # ------------------------------------------------------------ основной ход
    def handle(self, sid: str, text: str, action: str | None = None):
        session = self.storage.session(sid)
        if session is None:
            raise KeyError(sid)
        state = session["state"] or {}
        lead = state.setdefault("lead", {"status": "none"})
        state["turns"] = state.get("turns", 0) + 1
        text = (text or "").strip()

        if action == "lead_start":
            self.storage.add_message(sid, "user", text or "Хочу оставить заявку", {"kind": "lead"})
            yield from self._start_lead(sid, state, "")
            return

        if lead["status"] == "collecting":
            if REFUSAL.search(text) and not PHONE.search(text):
                self.storage.add_message(sid, "user", text, {"kind": "lead"})
                lead.update(status="none", declined_at=state["turns"])
                yield from self._say(sid, state, "Хорошо, заявку оформлять не будем. Если появятся вопросы по "
                                                  "энергопотреблению или продуктам EnergyTool — спрашивайте.",
                                     kind="lead", actions=["Оставить заявку"])
                return
            fields = self._extract(text, lead)
            if fields:
                self.storage.add_message(sid, "user", text, {"kind": "lead"})
                yield from self._continue_lead(sid, state, fields)
                return
            # клиент вернулся к вопросам — отвечаем, данные заявки сохраняем
            lead["status"] = "paused"

        elif lead["status"] != "done" and (
                CONTACT_INTENT.search(text) or (state.get("offer_pending") and AFFIRMATIVE.match(text))):
            self.storage.add_message(sid, "user", text, {"kind": "lead"})
            yield from self._start_lead(sid, state, text)
            return

        elif lead["status"] == "done" and CONTACT_INTENT.search(text):
            self.storage.add_message(sid, "user", text, {"kind": "lead"})
            yield from self._say(sid, state, f"Ваша заявка уже передана менеджеру, он свяжется с вами по номеру "
                                             f"{lead.get('phone')}. Могу ещё чем-то помочь по вашей задаче?",
                                 kind="lead")
            return

        state["offer_pending"] = False
        self.storage.add_message(sid, "user", text)
        yield from self._rag_turn(sid, state)

    # ------------------------------------------------------------ консультация
    def _history(self, sid: str) -> list[dict]:
        msgs = [{"role": m["role"], "content": m["content"]} for m in self.storage.messages(sid)
                if m["meta"].get("kind") != "lead"]  # контактные данные в модель не отправляем
        return msgs or [{"role": "user", "content": ""}]

    def _rag_turn(self, sid: str, state: dict):
        t0 = time.time()
        history = self._history(sid)
        dbg: dict = {}
        chunks = rag.retrieve(self.kb, self.api, history, dbg)
        t_retrieve = time.time() - t0
        sources = [{"path": c.path, "doc": c.doc} for c in chunks]
        scores = {p: s for p, s in dbg.get("rerank", [])}
        for s in sources:
            s["score"] = scores.get(s["path"])
        yield {"type": "meta", "sources": sources, "t_retrieve": round(t_retrieve, 2),
               "query": rag.search_query(history)[0]}

        prompt = rag.build_messages(history, chunks, max_history=16)
        parts, t_first = [], None
        try:
            for piece in self.api.chat_stream(prompt):
                if t_first is None:
                    t_first = time.time() - t0
                parts.append(piece)
                yield {"type": "token", "text": piece}
        except Exception as exc:
            rag.log(f"Генерация: {type(exc).__name__}: {exc}")
        answer = rag.clean_answer("".join(parts))
        if not answer:
            answer = rag.FALLBACK
            yield {"type": "token", "text": answer}

        lead = state["lead"]
        actions, extra = [], ""
        user_turns = sum(1 for m in history if m["role"] == "user")
        recently_declined = state["turns"] - lead.get("declined_at", -99) < 4
        if lead["status"] in ("none", "paused") and not recently_declined:
            if not state.get("offered") and user_turns >= OFFER_AFTER_TURNS:
                extra = " " + OFFER_TEXT
                state["offered"] = True
                state["offer_pending"] = True
                yield {"type": "token", "text": "\n\n" + OFFER_TEXT}
            if lead["status"] == "paused" or state.get("offer_pending") or "специалист" in answer.lower():
                actions.append("Оставить заявку")

        meta = {"sources": sources, "t_retrieve": round(t_retrieve, 2),
                "t_first_token": round(t_first, 2) if t_first else None,
                "t_total": round(time.time() - t0, 2), "model": rag.LLM_MODEL,
                "rerank": bool(dbg.get("rerank")), "dense": self.kb.vectors is not None}
        full = answer + (("\n\n" + OFFER_TEXT) if extra else "")
        if lead["status"] == "paused":
            missing = [FIELD_NAMES[f] for f in FIELD_NAMES if not lead.get(f)]
            full += "\n\nЧтобы завершить заявку, укажите: " + ", ".join(missing) + "."
            yield {"type": "token", "text": "\n\nЧтобы завершить заявку, укажите: " + ", ".join(missing) + "."}
            lead["status"] = "collecting"
        self.storage.add_message(sid, "assistant", full, meta)
        self.storage.save_state(sid, state)
        yield {"type": "done", "text": full, "meta": meta, "lead": self._public_lead(lead), "actions": actions}

    # ------------------------------------------------------------ заявка
    def _start_lead(self, sid: str, state: dict, text: str):
        lead = state["lead"]
        lead["status"] = "collecting"
        state["offer_pending"] = False
        fields = self._extract(text, lead) if text else {}
        if fields:
            yield from self._continue_lead(sid, state, fields)
            return
        yield from self._say(sid, state,
                             "С удовольствием передам вашу задачу менеджеру. Напишите, пожалуйста, ФИО, телефон и "
                             "название компании — можно одним сообщением, например: «Иван Петров, +7 900 000-00-00, "
                             "ООО Ромашка». " + CONSENT, kind="lead")

    def _continue_lead(self, sid: str, state: dict, fields: dict):
        lead = state["lead"]
        bad_phone = False
        for key, value in fields.items():
            if key == "phone":
                phone = normalize_phone(value)
                if phone:
                    lead["phone"] = phone
                else:
                    bad_phone = True
            elif value:
                lead[key] = value.strip()
        missing = [f for f in FIELD_NAMES if not lead.get(f)]
        if not missing:
            yield from self._finalize(sid, state)
            return
        lead["status"] = "collecting"
        names = ", ".join(FIELD_NAMES[f] for f in missing)
        msg = ("Похоже, номер телефона указан не полностью — проверьте, пожалуйста. " if bad_phone else "Спасибо! ")
        msg += f"Осталось указать: {names}."
        yield from self._say(sid, state, msg, kind="lead")

    def _extract(self, text: str, lead: dict) -> dict:
        """Достаёт ФИО, телефон и компанию из реплики (LLM + регулярки)."""
        if not text:
            return {}
        found: dict = {}
        m = PHONE.search(text)
        if m:
            found["phone"] = m.group(0)
        asked = [FIELD_NAMES[f] for f in FIELD_NAMES if not lead.get(f)]
        prompt = (
            "Извлеки из сообщения клиента контактные данные для заявки. Верни только JSON вида "
            '{"name": строка или null, "phone": строка или null, "company": строка или null}. '
            "name — ФИО или имя человека; company — название организации (ООО, АО, ИП, завод, СНТ, магазин и т.п.). "
            "Если данных нет — null. Не придумывай. Обычный вопрос клиента без контактов — все поля null.\n"
            f"Сейчас у клиента запрошено: {', '.join(asked) or 'ничего'}.\nСообщение: {text}")
        try:
            data = parse_json(self.api.chat([{"role": "user", "content": prompt}], max_tokens=200))
            for key in ("name", "phone", "company"):
                value = data.get(key)
                if isinstance(value, str) and value.strip() and value.strip().lower() != "null":
                    found.setdefault(key, value.strip())
        except Exception as exc:
            rag.log(f"Извлечение контактов: {type(exc).__name__}")
            # без LLM: короткий ответ без цифр на вопрос об одном поле
            if len(asked) == 1 and not re.search(r"\d|\?", text) and len(text) < 80:
                key = next(f for f in FIELD_NAMES if not lead.get(f))
                found[key] = text
        return found

    def _finalize(self, sid: str, state: dict):
        lead = state["lead"]
        summary = self._summary(sid)
        lead_id = self.storage.add_lead(sid, lead["name"], lead["phone"], lead["company"], summary)
        lead.update(status="done", id=lead_id)
        self._send_webhook(lead_id, sid, lead, summary)
        text = (f"Спасибо, {lead['name'].split()[0] if lead['name'] else ''}! Заявка передана менеджеру МТС EnergyTool "
                f"вместе с кратким описанием вашей задачи, чтобы не пересказывать всё заново. Менеджер свяжется "
                f"с вами по номеру {lead['phone']}. Пока можете продолжать задавать вопросы.")
        yield from self._say(sid, state, text, kind="lead", lead_card={**self._public_lead(lead), "summary": summary})

    def _summary(self, sid: str) -> dict:
        history = [m for m in self.storage.messages(sid) if m["meta"].get("kind") != "lead"]
        dialog = "\n".join(("Клиент: " if m["role"] == "user" else "Консультант: ") + m["content"]
                           for m in history[-20:])
        prompt = (
            "Составь резюме диалога для менеджера МТС EnergyTool, который будет звонить клиенту. Пиши кратко и по "
            "фактам из диалога, ничего не придумывай. Контакты клиента (ФИО, телефон, компания) уже получены и "
            "переданы менеджеру вместе с заявкой: не включай их в «что уточнить» и «следующий шаг», даже если "
            "в диалоге консультант их просил. Верни только JSON:\n"
            '{"task": "задача клиента одним-двумя предложениями", '
            '"facts": ["сведения об объекте и клиенте, которые он сообщил: тип организации, регион, мощность, '
            'ценовая категория, приборы учёта и т.п."], '
            '"products": ["подходящие продукты EnergyTool"], '
            '"open_questions": ["что менеджеру уточнить при звонке"], '
            '"next_step": "рекомендуемый следующий шаг"}\n\n'
            f"Диалог:\n{dialog or '(клиент сразу оставил контакты без вопросов)'}")
        try:
            data = parse_json(self.api.chat([{"role": "user", "content": prompt}], max_tokens=700))
            if data.get("task"):
                return data
        except Exception as exc:
            rag.log(f"Резюме: {type(exc).__name__}")
        first = next((m["content"] for m in history if m["role"] == "user"), "")
        return {"task": first or "Клиент оставил контакты без описания задачи", "facts": [], "products": [],
                "open_questions": ["Уточнить задачу клиента"], "next_step": "Связаться с клиентом"}

    def _send_webhook(self, lead_id, sid, lead, summary):
        if not WEBHOOK_URL:
            return

        def send():
            try:
                httpx.post(WEBHOOK_URL, timeout=10, json={
                    "lead_id": lead_id, "session_id": sid, "name": lead["name"], "phone": lead["phone"],
                    "company": lead["company"], "summary": summary})
            except httpx.HTTPError as exc:
                rag.log(f"Webhook: {type(exc).__name__}")
        threading.Thread(target=send, daemon=True).start()

    # ------------------------------------------------------------ служебное
    @staticmethod
    def _public_lead(lead: dict) -> dict:
        return {k: lead.get(k) for k in ("status", "name", "phone", "company", "id")}

    def _say(self, sid: str, state: dict, text: str, kind: str = "", actions=None, lead_card=None):
        t0 = time.time()
        meta = {"kind": kind, "t_total": round(time.time() - t0, 2), "sources": []}
        if lead_card:
            meta["lead_card"] = lead_card
        self.storage.add_message(sid, "assistant", text, meta)
        self.storage.save_state(sid, state)
        yield {"type": "token", "text": text}
        yield {"type": "done", "text": text, "meta": meta, "lead": self._public_lead(state["lead"]),
               "actions": actions or [], "lead_card": lead_card}
