"""Локальный мок OpenAI-совместимого прокси для проверки пайплайна без доступа к API.

/embeddings — хэшированный мешок слов, /rerank — пересечение слов,
/chat/completions — возвращает список полученных фрагментов.
MOCK_REJECT_KWARGS=1 — отвечать 400 на chat_template_kwargs (проверка фолбэка).
"""

import hashlib
import json
import random
import math
import os
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

WORD = re.compile(r"[a-zа-я0-9]{3,}")
DIM = 512


def toks(text):
    return [w[:6] for w in WORD.findall(text.lower().replace("ё", "е"))]


def vec(text):
    v = [0.0] * DIM
    for t in toks(text):
        v[int(hashlib.md5(t.encode()).hexdigest(), 16) % DIM] += 1.0
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, obj):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/embeddings"):
            inp = body["input"] if isinstance(body["input"], list) else [body["input"]]
            return self.send(200, {"data": [{"index": i, "embedding": vec(t)} for i, t in enumerate(inp)]})
        if self.path.endswith("/rerank"):
            q = set(toks(body["query"]))
            scores = [len(q & set(toks(d))) / (1 + len(q)) for d in body["documents"]]
            order = sorted(range(len(scores)), key=lambda i: -scores[i])[: body.get("top_n", len(scores))]
            return self.send(200, {"results": [{"index": i, "relevance_score": scores[i]} for i in order]})
        if self.path.endswith("/chat/completions"):
            if os.getenv("MOCK_REJECT_KWARGS") and "chat_template_kwargs" in body:
                return self.send(400, {"error": "unknown field"})
            # MOCK_MAX_CHARS=N — промпт длиннее N символов отклоняется (окно модели); MOCK_SLOW=сек — задержка
            size = sum(len(str(m.get("content", ""))) for m in body["messages"])
            if size > int(os.getenv("MOCK_MAX_CHARS", "10000000")):
                return self.send(400, {"error": "maximum context length exceeded"})
            if size > 50000 and os.getenv("MOCK_SLOW"):
                time.sleep(float(os.getenv("MOCK_SLOW")))
            # MOCK_FAIL=empty:0.5 | http:0.8 — имитация сбоев: пустой ответ или HTTP 503 с данной вероятностью
            kind, _, rate = os.getenv("MOCK_FAIL", "").partition(":")
            if kind and random.random() < float(rate or 0):
                if kind == "http":
                    return self.send(503, {"error": "overloaded"})
                return self.send(200, {"choices": [{"message": {"role": "assistant", "content": None},
                                                    "finish_reason": "length"}]})
            last = body["messages"][-1]["content"]
            # MOCK_THINK_OFF=kwargs|suffix|top — модель «размышляет», пока её не отключат этим способом;
            # при размышлениях MOCK_THINK_EMPTY (доля) ответов обрывается пустыми
            off = os.getenv("MOCK_THINK_OFF", "")
            if off and not last.startswith(("Извлеки из сообщения", "Составь резюме")):
                disabled = {"kwargs": (body.get("chat_template_kwargs") or {}).get("enable_thinking") is False,
                            "suffix": last.rstrip().endswith("/no_think"),
                            "top": body.get("enable_thinking") is False,
                            "effort": body.get("reasoning_effort") == "none"}.get(off, False)
                empty_rate = float(os.getenv("MOCK_THINK_EMPTY", "0"))
                if body.get("reasoning_effort") == "low":  # короткие размышления обрываются реже
                    empty_rate = float(os.getenv("MOCK_LOW_EMPTY", "0"))
                paths = re.findall(r"<фрагмент \d+>\n\[(.*?)\]", last)
                text = "Тестовый ответ мок-сервера. Разделы: " + "; ".join(paths[:3])
                if disabled and body.get("stream"):
                    return self.stream(text)
                if disabled:
                    return self.send(200, {"choices": [{"message": {"role": "assistant", "content": text},
                                                        "finish_reason": "stop"}],
                                           "usage": {"completion_tokens": 20}})
                if random.random() < empty_rate:
                    return self.send(200, {"choices": [{"message": {"role": "assistant", "content": None,
                                                                    "reasoning_content": "думаю..."},
                                                        "finish_reason": "length"}],
                                           "usage": {"completion_tokens": body.get("max_tokens", 0)}})
                return self.send(200, {"choices": [{"message": {"role": "assistant", "content": text,
                                                                "reasoning_content": "думаю..."},
                                                    "finish_reason": "stop"}],
                                       "usage": {"completion_tokens": 600}})
            if last.startswith("Извлеки из сообщения"):
                text = json.dumps(extract(last.rsplit("Сообщение:", 1)[-1]), ensure_ascii=False)
            elif last.startswith("Составь резюме"):
                text = json.dumps({"task": "Тестовое резюме (мок): клиент интересуется продуктами EnergyTool",
                                   "facts": ["данные из диалога"], "products": ["Облачная платформа учёта"],
                                   "open_questions": ["Уточнить объект"], "next_step": "Позвонить клиенту"},
                                  ensure_ascii=False)
            else:
                paths = re.findall(r"<фрагмент \d+>\n\[(.*?)\]", last)
                text = ("<think>скрытые рассуждения</think>Тестовый ответ мок-сервера (настоящая модель не "
                        "подключена). Самые релевантные разделы: " + "; ".join(paths[:3]) + ". Какой у вас объект?")
            if body.get("stream"):
                return self.stream(text)
            return self.send(200, {"choices": [{"message": {"role": "assistant", "content": text},
                                                "finish_reason": "stop"}]})
        self.send(404, {"error": "not found"})

    def stream(self, text):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for i in range(0, len(text), 12):
            chunk = {"choices": [{"delta": {"content": text[i:i + 12]}}]}
            self.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.02)
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def extract(msg):
    """Грубое извлечение контактов для мока: «Имя Фамилия, телефон, компания»."""
    out = {"name": None, "phone": None, "company": None}
    m = re.search(r"(?:\+7|8)[\d\s\-()]{9,}", msg)
    if m:
        out["phone"] = m.group(0).strip()
    for part in [p.strip() for p in re.split(r"[,;\n]", msg) if p.strip()]:
        if re.search(r"\b(ООО|АО|ПАО|ИП|ЗАО|СНТ|завод)\b", part):
            out["company"] = part
        elif not re.search(r"\d", part) and re.fullmatch(r"[А-ЯЁ][а-яё]+(\s+[А-ЯЁ][а-яё]+){0,2}", part):
            out["name"] = part
    return out


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    host = sys.argv[2] if len(sys.argv) > 2 else "127.0.0.1"
    ThreadingHTTPServer((host, port), H).serve_forever()
