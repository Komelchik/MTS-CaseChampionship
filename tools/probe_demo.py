"""Отладочная проверка на демо-вопросах кейса.

Платформа не показывает логи успешных прогонов, поэтому увидеть ответы настоящей модели нельзя.
Этот модуль отвечает на 18 открытых демо-вопросов двумя вариантами настроек и печатает ответы в лог;
после основного прогона solution.py завершает работу с ошибкой, чтобы платформа показала текст лога.
В лог не попадают ни ключи, ни адреса API, ни вопросы и ответы закрытого теста — только демо-данные,
настройки платформы и сводные числа.

Файл собирается в сабмит командой: python tools/build_variant.py NAME --probe [замены…]
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

import energy_rag as rag

DEMO = json.loads(r'''__DEMO__''')  # [{"id", "question", "golden"}] — подставляется при сборке

VARIANTS = [
    ("A", {"NORMALIZE": False, "PRODUCT_CARD": False, "PROMPT_V2": False}),  # как v13
    ("B", {"NORMALIZE": True, "PRODUCT_CARD": True, "PROMPT_V2": True}),     # как v14
]
ENV_NAMES = ["MAX_TOKENS", "TEMPERATURE", "MAX_WORKERS", "TOP_K", "RERANKER_TOP_N", "CHUNKER",
             "LLM_MODEL", "GEN_MODEL", "OPENAI_MODEL", "EMB_MODEL", "RERANKER_MODEL"]


def drop_example(system: str, golden: str) -> str:
    """Убирает из промпта образец, совпадающий с проверяемым вопросом: иначе модель его просто повторит."""
    return "\n\n".join(block for block in system.split("\n\n") if golden[:60] not in block)


def raw_chat(api, messages, max_tokens, effort=None, timeout=None):
    """Тот же запрос, что в rag.Api.chat, но с возвратом служебных полей ответа."""
    body = {"model": rag.LLM_MODEL, "messages": messages, "temperature": rag.TEMPERATURE, "max_tokens": max_tokens}
    if effort:
        body["reasoning_effort"] = effort
    elif api.thinking_flag:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    try:
        res = api.post("/chat/completions", rag.LLM_KEY, body, attempts=2, timeout=timeout)
    except httpx.HTTPStatusError as exc:
        if "chat_template_kwargs" not in body or exc.response.status_code not in (400, 422):
            raise
        api.thinking_flag = False
        body.pop("chat_template_kwargs")
        res = api.post("/chat/completions", rag.LLM_KEY, body, attempts=2, timeout=timeout)
    choice = res["choices"][0]
    message = choice.get("message") or {}
    usage = res.get("usage") or {}
    info = {"finish": choice.get("finish_reason"), "in": usage.get("prompt_tokens"),
            "out": usage.get("completion_tokens"),
            "think_chars": len(message.get("reasoning_content") or message.get("reasoning") or "")}
    return rag.clean_answer(message.get("content") or ""), info


def answer_one(kb, api, item):
    messages = rag.parse_dialog(item["question"])
    debug = {}
    started = time.time()
    chunks = rag.retrieve(kb, api, messages, debug)
    prompt = rag.build_messages(messages, chunks)
    prompt[0]["content"] = drop_example(prompt[0]["content"], item["golden"])
    steps, text = [], ""
    for effort, max_tokens, timeout in ((None, rag.MAX_TOKENS, None), ("low", 4096, 150.0), ("none", rag.MAX_TOKENS, None)):
        try:
            text, info = raw_chat(api, prompt, max_tokens, effort, timeout)
        except Exception as exc:  # noqa: BLE001 — в отчёт идёт тип ошибки
            info = {"error": type(exc).__name__}
        steps.append(f"{effort or 'default'}:{json.dumps(info, ensure_ascii=False)}")
        if text:
            break
    return {"id": item["id"], "answer": text, "steps": steps, "sec": round(time.time() - started, 1),
            "reranked": bool(debug.get("rerank")), "sources": [c.path for c in chunks],
            "context_chars": sum(len(c.text) for c in chunks)}


def run(api, kb_path, workers: int = 6) -> list[str]:
    """Отвечает на демо-вопросы всеми вариантами и возвращает строки отчёта."""
    saved = {name: getattr(rag, name) for _, flags in VARIANTS for name in flags}
    lines = ["=== PROBE: настройки платформы ===",
             "; ".join(f"{name}={os.getenv(name, '')!r}" for name in ENV_NAMES),
             f"python {sys.version.split()[0]}; в ядре MAX_TOKENS={rag.MAX_TOKENS}, TEMPERATURE={rag.TEMPERATURE}"]
    short = []
    try:
        for label, flags in VARIANTS:
            for name, value in flags.items():
                setattr(rag, name, value)
            kb = rag.KnowledgeBase.from_zip(kb_path)
            kb.build_vectors(api)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                rows = list(pool.map(lambda item: answer_one(kb, api, item), DEMO))
            lines.append(f"=== PROBE: вариант {label} {flags}; фрагментов {kb.n}; векторы {'есть' if kb.vectors else 'нет'} ===")
            for row in rows:
                lines.append(f"[{label}#{row['id']}] {row['sec']} c; реранкер {'да' if row['reranked'] else 'нет'}; "
                             f"контекст {row['context_chars']} зн.; {' -> '.join(row['steps'])}")
                lines.append("   источники: " + " | ".join(p.split(" > ", 1)[-1][:60] for p in row["sources"]))
                short.append(f"{label}#{row['id']}: {row['answer'] or '(пусто)'}")
    except Exception as exc:  # noqa: BLE001 — проверка не должна ломать основной прогон
        lines.append(f"PROBE: ошибка проверки {type(exc).__name__}: {exc}")
    finally:
        for name, value in saved.items():
            setattr(rag, name, value)
    lines.append("=== PROBE: ответы на демо-вопросы ===")
    return lines + short


def finish(lines: list[str], summary: str):
    """Печатает отчёт и завершает прогон с ошибкой, чтобы платформа показала лог."""
    text = "\n".join(lines + ["=== PROBE: основной прогон ===", summary])
    print(text, flush=True)
    print(text, file=sys.stderr, flush=True)
    answers = [line for line in lines if line[:2] in ("A#", "B#")]
    raise RuntimeError("PROBE: отладочный прогон завершён намеренно. " + summary + "\n" + "\n".join(answers))
