"""Веб-сервис ИИ-консультанта МТС EnergyTool (FastAPI).

Страницы:  /            — чат (в т.ч. в iframe виджета: /?embed=1)
           /admin       — история всех диалогов и заявки
           /widget.js   — скрипт для встраивания в сайт
API:       POST /api/sessions, GET /api/sessions, GET /api/sessions/{id},
           POST /api/sessions/{id}/messages (SSE), GET /api/leads, GET /api/health
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
load_dotenv(HERE.parent / ".env")
# ядро RAG общее с сабмитом: лежит в submission/ (в Docker копируется рядом)
for candidate in (HERE, HERE.parent / "submission"):
    if (candidate / "energy_rag.py").is_file():
        sys.path.insert(0, str(candidate))
        break

import energy_rag as rag  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from consultant import Consultant  # noqa: E402
from storage import Storage  # noqa: E402

KB_PATH = os.getenv("KB_PATH", str(HERE.parent / "data" / "knowledge-base.zip"))
STORAGE_DIR = Path(os.getenv("STORAGE_DIR", str(HERE.parent / "storage")))
STATIC = HERE / "static"

rag.FOCUS_LAST = True  # в живом чате клиент часто меняет тему — учитываем последнюю реплику отдельно
STORAGE_DIR.mkdir(parents=True, exist_ok=True)
storage = Storage(str(STORAGE_DIR / "energytool.sqlite3"))
kb = rag.KnowledgeBase.from_zip(KB_PATH)
api = rag.Api()
consultant = Consultant(kb, api, storage)
STATUS = {"started": time.time(), "vectors": "building"}


CHAT_THINKING = os.getenv("CHAT_THINKING", "off").strip().lower()  # off — отвечать сразу, on — с размышлениями


def _probe_thinking():
    # Qwen3 по умолчанию размышляет перед ответом: на Cloud.ru это ~30 с до первого слова.
    # Проба подбирает способ отключить размышления, который принимает сервис (см. Api.probe_thinking).
    if CHAT_THINKING == "on":
        STATUS["thinking"] = "on"
        return
    STATUS["thinking"] = "probing"
    code = api.probe_thinking()
    STATUS["thinking"] = f"off (способ {code})" if code else "on (сервис не дал отключить)"


def _build_vectors():
    kb.build_vectors(api, cache_path=str(STORAGE_DIR / "embeddings_cache.json"))
    STATUS["vectors"] = "ready" if kb.vectors is not None else "unavailable (BM25 only)"


# индекс строится в фоне: сервис отвечает сразу, пока векторов нет — работает BM25
threading.Thread(target=_build_vectors, daemon=True).start()
threading.Thread(target=_probe_thinking, daemon=True).start()

app = FastAPI(title="МТС EnergyTool — ИИ-консультант")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class MessageIn(BaseModel):
    text: str = Field("", max_length=4000)
    action: str | None = None


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/admin")
def admin():
    return FileResponse(STATIC / "admin.html")


@app.get("/widget.js")
def widget():
    return FileResponse(STATIC / "widget.js", media_type="application/javascript")


@app.get("/api/health")
def health():
    return {"ok": True, "chunks": kb.n, "vectors": STATUS["vectors"], "model": rag.LLM_MODEL,
            "reranker": api.rerank_ok, "thinking": STATUS.get("thinking", "on"),
            "uptime": round(time.time() - STATUS["started"])}


@app.post("/api/sessions")
def create_session():
    return {"id": storage.create_session()}


@app.get("/api/sessions")
def list_sessions():
    return storage.list_sessions()


@app.get("/api/sessions/{sid}")
def get_session(sid: str):
    session = storage.session(sid)
    if not session:
        raise HTTPException(404, "Сессия не найдена")
    return {"session": session, "messages": storage.messages(sid), "leads": storage.leads(sid)}


@app.post("/api/sessions/{sid}/messages")
def post_message(sid: str, body: MessageIn):
    if not storage.session(sid):
        raise HTTPException(404, "Сессия не найдена")
    if not body.text.strip() and body.action != "lead_start":
        raise HTTPException(400, "Пустое сообщение")

    def events():
        try:
            for event in consultant.handle(sid, body.text, body.action):
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except Exception as exc:  # не роняем поток — сообщаем клиенту
            rag.log(f"Ошибка хода: {type(exc).__name__}: {exc}")
            err = {"type": "done", "text": rag.FALLBACK, "meta": {"error": type(exc).__name__}, "actions": []}
            yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/leads")
def list_leads():
    return storage.leads()
