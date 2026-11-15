"""Ядро ИИ-консультанта МТС EnergyTool: база знаний, гибридный поиск, генерация.

Один и тот же модуль отвечает и на вопросы автопроверки (solution.py), и клиентам в веб-чате —
так что всё, что подняло балл на лидерборде, сразу работает и в продукте.
Из внешних зависимостей только httpx: платформа не даёт ставить пакеты во время прогона.

Почти у каждой настройки ниже есть цифра с лидерборда. Мы не видим ответы модели на платформе,
поэтому каждое решение проверяли отдельным сабмитом и записывали, что получилось.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import threading
import time
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import httpx


# ---------------------------------------------------------------- настройки

def env(name: str, default: str = "") -> str:
    value = os.getenv(name, "").strip()
    return default if not value or value == name else value


def env_num(name, default, lower, upper, kind=int):
    try:
        return max(lower, min(upper, kind(env(name))))
    except ValueError:
        return default


BASE_URL = (env("LLM_BASE_URL") or env("BASE_URL") or env("OPENAI_BASE_URL")).rstrip("/")
LLM_KEY = env("LLM_API_KEY") or env("OPENAI_API_KEY")
EMB_KEY = env("EMBEDDER_API_KEY") or LLM_KEY
RERANK_KEY = env("RERANKER_API_KEY") or LLM_KEY
# В веб-чате эмбеддер и реранкер могут жить у другого провайдера, чем сама модель. На платформе всё в одном месте.
EMB_URL = env("EMB_BASE_URL").rstrip("/") or BASE_URL
RERANK_URL = env("RERANKER_BASE_URL").rstrip("/") or BASE_URL
AUTO_DISABLE = env("RERANK_AUTO_DISABLE") == "1"  # только для веб-чата: если у провайдера нет /rerank, перестаём в него стучаться
LLM_MODEL = env("LLM_MODEL") or env("GEN_MODEL") or env("OPENAI_MODEL", "qwen/qwen3.8-27b")
EMB_MODEL = env("EMB_MODEL", "baai/bge-m3")
RERANKER_MODEL = env("RERANKER_MODEL", "qwen/qwen3-reranker-8b")
MAX_TOKENS = env_num("MAX_TOKENS", 2048, 256, 8192)
TEMPERATURE = env_num("TEMPERATURE", 0.1, 0.0, 1.0, float)

# Платформа присылает свои TOP_K и RERANKER_TOP_N, но они рассчитаны на учебный пример организаторов.
# Наши значения подобраны сабмитами. Главный урок: больше контекста — не значит лучше.
CANDIDATES = 40      # столько кандидатов после BM25 + векторов уходит реранкеру на суд
FINAL_K = 10         # столько фрагментов видит модель. Лидерборд: 6 → 51.6, 8 → 56.8, 10 → 60.2, 14 → 58.9. Десять — золотая середина
RERANK_BATCH = 40    # размер пачки для реранкера. Давали ему 80 кандидатов вместо 40 — стало хуже (56.9)
GUARD_DOCS = 2       # по скольким продуктам подкладываем «Чего утверждать нельзя», чтобы модель не наобещала лишнего
CHUNK_MAX = 1800     # длиннее этого фрагмент не делаем: режем по абзацам

HTTP_TIMEOUT = httpx.Timeout(90.0, connect=10.0)


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def describe(exc: Exception) -> str:
    """Ошибка для журнала: тип, код HTTP и начало ответа сервиса — по ним видно, что именно не принято."""
    text = type(exc).__name__
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            body = " ".join(response.text.split())[:300]
        except Exception:  # тело ответа недоступно
            body = ""
        text += f" HTTP {response.status_code}: {body}"
    return text


# ---------------------------------------------------------------- текст

_WORD = re.compile(r"[a-zа-я0-9]+")
_STOP = set(
    "и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне было вот от меня "
    "еще нет о из ему теперь когда даже ну вдруг ли если уже или ни быть был него до вас нибудь опять уж вам ведь там "
    "потом себя ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже "
    "себе под будет ж тогда кто этот того потому этого какой совсем ним здесь этом один почти мой тем чтобы нее "
    "сейчас были куда зачем всех никогда можно при наконец два об другой хоть после над больше тот через эти нас про "
    "всего них какая много разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том нельзя такой им "
    "более всегда конечно всю между это наш наша наши нам у вас ваш ваша ваши".split()
)
_ENDINGS = sorted(
    "иями ями ами ыми ими ого его ому ему ая яя ое ее ые ие ый ий ой ую юю ам ям ах ях ов ев ей ом ем ием ия ья ью "
    "ться тся ешь ете ишь ите ет ит ут ют ат ят ть ла ло ли ал ил ыл ен на но ны "
    "а я о е у ю ы и ь й".split(),
    key=len, reverse=True,
)


def stem(word: str) -> str:
    if len(word) <= 3 or word.isdigit():
        return word
    for end in _ENDINGS:
        if word.endswith(end) and len(word) - len(end) >= 3:
            word = word[: -len(end)]
            break
    return word[:7]


def tokenize(text: str) -> list[str]:
    text = text.lower().replace("ё", "е")
    return [stem(w) for w in _WORD.findall(text) if w not in _STOP]


# ---------------------------------------------------------------- база знаний

@dataclass
class Chunk:
    id: int
    doc: str          # имя файла
    title: str        # заголовок документа
    path: str         # «Документ > Раздел > Подраздел»
    section: str      # последний заголовок
    text: str         # текст с путём
    tokens: list = field(default_factory=list)


def _split_long(body: str, limit: int) -> list[str]:
    if len(body) <= limit:
        return [body]
    parts, current = [], ""
    for para in re.split(r"\n\s*\n", body):
        if current and len(current) + len(para) > limit:
            parts.append(current.strip())
            current = ""
        current += para + "\n\n"
    if current.strip():
        parts.append(current.strip())
    return parts


NORMALIZE = True  # чинить таблицы базы. В исходнике их 27, и все «лесенкой»: модель читала их вперемешку

_T_SPEC = re.compile(r"^\s*-{2,}(?:\s+-{2,})+\s*$")   # «---- ------ ----»: по этой строке pandoc размечает колонки
_T_RULE = re.compile(r"^\s*-{5,}\s*$")                # сплошная линия: либо рамка таблицы, либо просто разделитель между разделами
_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")


def _table_lines(spec: str, header: list[str], body: list[str], multiline: bool) -> list[str]:
    """Таблица pandoc → строки вида «- Показатель: …; Значение: …; Оговорка: …».

    В исходнике текст ячеек разбит по колонкам на несколько строк, поэтому при чтении подряд
    соседние колонки перемешиваются. Собираем каждую ячейку по позициям колонок."""
    starts = [m.start() for m in re.finditer(r"-+", spec)]

    def cells(lines: list[str]) -> list[str]:
        row = []
        for k, start in enumerate(starts):
            lo = 0 if k == 0 else start
            hi = starts[k + 1] if k + 1 < len(starts) else None
            row.append(" ".join(p for p in (ln[lo:hi].strip() for ln in lines) if p))
        return row

    heads = cells(header) if header else [""] * len(starts)
    if multiline:  # «многострочная» таблица: одна строка таблицы — это несколько строк текста до пустой строки
        blocks, current = [], []
        for ln in body:
            if ln.strip():
                current.append(ln)
            elif current:
                blocks.append(current)
                current = []
        if current:
            blocks.append(current)
    else:          # простая таблица: что видим, то и строка
        blocks = [[ln] for ln in body if ln.strip()]

    out = []
    for block in blocks:
        vals = cells(block)
        if not any(vals):
            continue
        if not heads[0] and vals[0]:  # у таблиц «Профи / Лайт» первая колонка без заголовка: это подпись строки
            rest = "; ".join(f"{h} — {v}" if h else v for h, v in zip(heads[1:], vals[1:]) if v)
            out.append(f"- {vals[0]}: {rest}" if rest else f"- {vals[0]}")
        else:
            out.append("- " + "; ".join(f"{h}: {v}" if h else v for h, v in zip(heads, vals) if v))
    return out


def normalize_markdown(text: str) -> str:
    """Чистит markdown базы знаний перед нарезкой: таблицы → строки, без линий и ссылок."""
    lines = text.replace("\r\n", "\n").split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not _T_SPEC.match(line):
            out.append(line)
            i += 1
            continue
        # заголовок таблицы уже ушёл в out, пока мы не знали, что это таблица. Забираем его обратно
        header: list[str] = []
        while out and out[-1].strip() and not _T_RULE.match(out[-1]):
            header.insert(0, out.pop())
        multiline = bool(out) and _T_RULE.match(out[-1]) is not None
        if multiline:
            out.pop()  # верхняя рамка
        i += 1
        body: list[str] = []
        while i < len(lines):
            ln = lines[i]
            if _T_RULE.match(ln) or _T_SPEC.match(ln):
                i += 1  # нижняя рамка
                break
            if not multiline and not ln.strip():
                break
            body.append(ln)
            i += 1
        out.append("")
        out.extend(_table_lines(line, header, body, multiline))
        out.append("")
    text = "\n".join(ln for ln in out if not _T_RULE.match(ln))  # линии между разделами модели ни к чему
    text = _LINK.sub(lambda m: " ".join(m.group(1).split()), text)
    text = re.sub(r"(?<=\S) ?---(?=\s)", " —", text)      # pandoc пишет тире тремя дефисами — возвращаем нормальное
    text = re.sub(r"(?<=[\w%])--(?=[\w\d])", "–", text)    # и диапазоны: 15--500 → 15–500, иначе модель так и ответит клиенту
    return re.sub(r"\n{3,}", "\n\n", text)


def chunk_markdown(name: str, text: str) -> list[dict]:
    if NORMALIZE:
        text = normalize_markdown(text)
    title = Path(name).stem
    h2 = h3 = ""
    body: list[str] = []
    out: list[dict] = []

    def flush():
        content = "\n".join(body).strip()
        body.clear()
        if not content:
            return
        heads = [h for h in (title, h2, h3) if h]
        path = " > ".join(heads)
        for piece in _split_long(content, CHUNK_MAX):
            out.append({"doc": name, "title": title, "path": path, "section": heads[-1],
                        "text": f"[{path}]\n{piece}"})

    for line in text.splitlines():
        m = re.match(r"^(#{1,4})\s+(.*)$", line)
        if m:
            flush()
            level, head = len(m.group(1)), m.group(2).strip()
            if level == 1:
                title, h2, h3 = head, "", ""
            elif level == 2:
                h2, h3 = head, ""
            else:
                h3 = head
            continue
        body.append(line)
    flush()
    return out


def section_key(c: Chunk) -> tuple:
    return (c.doc, " > ".join(c.path.split(" > ")[:2]))


# К какому продукту относится фрагмент, понимаем по заголовкам. Порядок важен: «распознавание показаний
# приборов учёта» — это про фото, а не про платформу учёта, поэтому оно проверяется первым.
PRODUCTS = [
    ("meter", ("распознаван", "по фото")),
    ("losses", ("коммерческих потерь",)),
    ("solar", ("солнечн", "собственная генерация")),
    ("orem", ("оптов",)),
    ("askue", ("платформ", "приборы учета и системы сбора")),
]


def product_of_title(c: Chunk) -> str:
    """Продукт по заголовку документа (без учёта названий разделов)."""
    title = c.title.lower().replace("ё", "е")
    return next((key for key, marks in PRODUCTS if any(m in title for m in marks)), "")


def product_of(c: Chunk) -> str:
    """Ключ продукта, «energy» для общих материалов об энергетике или пустая строка."""
    path = c.path.lower().replace("ё", "е")
    for key, marks in PRODUCTS:
        if any(m in path for m in marks):
            return key
    return "energy" if "10-energy" in c.doc.replace("\\", "/") else ""


FULL_KB_SEP = "\n\n==========\n\n"                     # чем разделяем документы, когда отдаём модели всю базу целиком
FULL_KB_PART = "\n\n{intro}\n\n<база_знаний>\n{kb}\n</база_знаний>"


class KnowledgeBase:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.full_text = ""
        self.vectors: list[list[float]] | None = None
        # BM25: считаем заранее всё, что не зависит от запроса
        self.df = Counter()
        for c in chunks:
            self.df.update(set(c.tokens))
        self.n = len(chunks)
        self.avgdl = sum(len(c.tokens) for c in chunks) / max(1, self.n)
        self.tf = [Counter(c.tokens) for c in chunks]
        # «Чего утверждать нельзя» по документам: красные линии, которые организаторы прописали сами
        self.guards: dict[str, list[Chunk]] = {}
        for c in chunks:
            if "утверждать нельзя" in c.section.lower():
                self.guards.setdefault(c.doc, []).append(c)
        # соседи по разделу. Пробовали подтягивать их к найденному фрагменту — балл упал (55.6), но код оставили
        self.sections: dict[tuple, list[Chunk]] = {}
        for c in chunks:
            self.sections.setdefault(section_key(c), []).append(c)
        # «Карточка продукта» — то, что дало нам главный прирост. Эталонные ответы собраны по одной схеме:
        # факт, оговорка из «Области применения», уточняющий вопрос из «Какие сведения могут понадобиться».
        # Поиск по конкретному вопросу такие общие списки почти не находит, поэтому раскладываем их по продуктам
        self.product = [product_of(c) for c in chunks]
        self.scope: dict[str, list[Chunk]] = {}
        self.needed: dict[str, list[Chunk]] = {}
        self.facts: dict[str, list[Chunk]] = {}
        self.numbers: dict[str, list[Chunk]] = {}   # цены и сроки с оговорками. В контекст не кладём: проверили — хуже
        self.limits: dict[str, list[Chunk]] = {}    # «Что мы не делаем». Тоже проверили и тоже не кладём
        for c, p in zip(chunks, self.product):
            path = c.path.lower()
            if "область применения" in c.title.lower() and p not in ("", "energy"):
                self.scope.setdefault(p, []).append(c)
            elif "какие сведения могут понадобиться" in path:
                if "первичного понимания" in path:
                    self.needed.setdefault("", []).append(c)
                elif p not in ("", "energy"):
                    self.needed.setdefault(p, []).append(c)
            elif "можно утверждать" in c.section.lower() and p not in ("", "energy"):
                self.facts.setdefault(p, []).append(c)
            elif "числовые показатели" in c.title.lower() and p not in ("", "energy"):
                self.numbers.setdefault(p, []).append(c)
            elif "что мы не делаем" in c.section.lower() and p not in ("", "energy") and product_of_title(c) == p:
                self.limits.setdefault(p, []).append(c)
        # главный документ продукта узнаём по разделу «Чего утверждать нельзя»: он есть только там
        self.main_doc: dict[str, str] = {}
        for c, p in zip(chunks, self.product):
            if c.doc in self.guards and p not in ("", "energy") and product_of_title(c) == p:
                self.main_doc.setdefault(p, c.doc)
        # спрашивают про счёт или тариф, а не про продукт? Уточнять стоит то же, что и для анализа затрат
        if "orem" in self.needed:
            self.needed.setdefault("energy", self.needed["orem"])

    @classmethod
    def from_zip(cls, path) -> "KnowledgeBase":
        raw, docs = [], []
        with zipfile.ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                if name.startswith("__MACOSX/") or Path(name).suffix.lower() not in (".md", ".txt"):
                    continue
                text = archive.read(name).decode("utf-8-sig", errors="replace")
                if text.strip():
                    raw.extend(chunk_markdown(name, text))
                    docs.append(normalize_markdown(text).strip() if NORMALIZE else text.strip())
        if not raw:
            raise ValueError("База знаний не содержит файлов .md или .txt")
        chunks = [Chunk(id=i, tokens=tokenize(r["path"] + " " + r["text"]), **r) for i, r in enumerate(raw)]
        kb = cls(chunks)
        kb.full_text = FULL_KB_SEP.join(docs)  # вся база одним куском — для режима, где модель читает её целиком
        return kb

    # ---- лексический поиск
    def bm25(self, query: str, k1=1.5, b=0.75) -> list[float]:
        q = [t for t in tokenize(query)]
        scores = [0.0] * self.n
        for term in set(q):
            df = self.df.get(term)
            if not df:
                continue
            idf = math.log(1 + (self.n - df + 0.5) / (df + 0.5))
            for i, tf in enumerate(self.tf):
                f = tf.get(term)
                if f:
                    dl = len(self.chunks[i].tokens)
                    scores[i] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / self.avgdl))
        return scores

    # ---- векторный поиск
    def build_vectors(self, api: "Api", cache_path: str | None = None):
        import hashlib
        # адрес сервиса — в ключе: векторы мок-сервера и настоящей модели несовместимы
        key = hashlib.sha256((EMB_URL + EMB_MODEL + "\n".join(c.text for c in self.chunks)).encode()).hexdigest()
        if cache_path and os.path.isfile(cache_path):
            try:
                with open(cache_path, encoding="utf-8") as f:
                    cached = json.load(f)
                if cached.get("key") == key:
                    self.vectors = cached["vectors"]
                    log(f"Эмбеддинги базы из кэша: {len(self.vectors)}")
                    return
            except (OSError, ValueError, KeyError):
                pass
        try:
            self.vectors = api.embed([c.text for c in self.chunks])
            if cache_path:
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump({"key": key, "vectors": self.vectors}, f)
            log(f"Эмбеддинги базы: {len(self.vectors)}")
        except Exception as exc:  # эмбеддер недоступен — не беда, работаем на одном BM25
            log(f"Эмбеддинги базы недоступны: {describe(exc)}")
            self.vectors = None

    def dense(self, qvec: list[float]) -> list[float]:
        return [sum(a * b for a, b in zip(qvec, v)) for v in self.vectors]


# ---------------------------------------------------------------- API

class Api:
    """Клиент OpenAI-совместимого прокси с повторами при сбоях."""

    def __init__(self):
        if not BASE_URL:
            raise ValueError("Не задан LLM_BASE_URL")
        self.client = httpx.Client(timeout=HTTP_TIMEOUT, limits=httpx.Limits(max_connections=32))
        self.thinking_flag = True  # просим Qwen не размышлять. Платформа этот флаг молча игнорирует — выяснили сабмитом v12
        self.rerank_ok = True      # гаснет, если у провайдера вообще нет /rerank
        self._lock = threading.Lock()
        self.stats = Counter()     # счётчики удач и провалов эмбеддера и реранкера: на платформе логов нет, считаем сами
        self.mode = None           # какой способ отключить размышления реально сработал (см. probe_thinking)
        self.extra, self.suffix, self.min_tokens = {}, "", 0

    # У каждого сервера свой способ сказать модели «не думай». Перебираем по очереди.
    # На платформе хакатона сработал только четвёртый — reasoning_effort.
    THINK_MODES = [
        (1, {"chat_template_kwargs": {"enable_thinking": False}}, ""),
        (2, {"chat_template_kwargs": {"enable_thinking": False}}, " /no_think"),
        (2, {}, " /no_think"),
        (3, {"enable_thinking": False}, ""),
        (4, {"reasoning_effort": "none"}, ""),
        (5, {"reasoning": {"enabled": False}}, ""),
        (5, {"thinking": {"type": "disabled"}}, ""),
    ]

    def probe_thinking(self) -> int:
        """Подбирает на коротком вопросе способ, при котором модель отвечает без размышлений.
        Возвращает его номер (1–5) или 0, если размышления отключить не удалось."""
        question = [{"role": "user", "content": "Сколько будет 17 умножить на 23? Ответь только числом."}]
        for code, extra, suffix in self.THINK_MODES:
            msgs = [{"role": "user", "content": question[0]["content"] + suffix}]
            body = {"model": LLM_MODEL, "messages": msgs, "temperature": TEMPERATURE, "max_tokens": 1024, **extra}
            try:
                res = self.post("/chat/completions", LLM_KEY, body, attempts=2)
                msg = res["choices"][0]["message"]
                usage = res.get("usage") or {}
                content = msg.get("content") or ""
                hidden = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
                clean = (bool(content.strip()) and "<think" not in content
                         and not msg.get("reasoning_content") and not msg.get("reasoning")
                         and (usage.get("completion_tokens") or 0) <= 30 and not hidden)
            except Exception as exc:
                log(f"Проба режима {code} {list(extra)}: {type(exc).__name__}")
                continue
            log(f"Проба режима {code} {list(extra)}{suffix}: {'без размышлений' if clean else 'размышляет'}")
            if clean:
                self.mode, self.extra, self.suffix = code, extra, suffix
                return code
        # не отключается — значит, даём размышлениям место и время, иначе ответ обрежется на полуслове
        self.mode, self.min_tokens = 0, 6144
        self.extra = {"chat_template_kwargs": {"enable_thinking": False}} if self.thinking_flag else {}
        self.client.timeout = httpx.Timeout(200.0, connect=10.0)
        return 0

    def post(self, endpoint: str, key: str, body: dict, attempts: int = 3, base: str | None = None,
             timeout: float | None = None) -> dict:
        last = None
        url = (base or BASE_URL) + endpoint
        for attempt in range(attempts):
            try:
                kw = {"timeout": httpx.Timeout(timeout, connect=10.0)} if timeout else {}
                r = self.client.post(url, headers={"Authorization": "Bearer " + key}, json=body, **kw)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(f"HTTP {r.status_code}", request=r.request, response=r)
                r.raise_for_status()
                return r.json()
            except httpx.HTTPStatusError as exc:
                last = exc
                if exc.response.status_code not in (429, 500, 502, 503, 504):
                    raise
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last = exc
            time.sleep(1.0 * (attempt + 1))
        raise last

    def embed(self, texts: list[str], batch: int = 32) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), batch):
            part = texts[start:start + batch]
            res = self.post("/embeddings", EMB_KEY, {"model": EMB_MODEL, "input": part}, base=EMB_URL)
            vecs = [None] * len(part)
            for i, item in enumerate(res["data"]):
                v = [float(x) for x in item["embedding"]]
                norm = math.sqrt(sum(x * x for x in v)) or 1.0
                vecs[int(item.get("index", i))] = [x / norm for x in v]
            if any(v is None for v in vecs):
                raise ValueError("Не все эмбеддинги получены")
            out.extend(vecs)
        return out

    def rerank(self, query: str, docs: list[str]) -> list[tuple[int, float]]:
        """Скоры реранкера по пачкам RERANK_BATCH (скоры поточечные — сравнимы между пачками)."""
        out: list[tuple[int, float]] = []
        for start in range(0, len(docs), RERANK_BATCH):
            try:
                part = self._rerank_once(query, docs[start:start + RERANK_BATCH])
            except Exception:
                if not out:
                    raise
                log("Реранкер: пачка не обработана — используем остальные")
                continue
            out.extend((start + i, sc) for i, sc in part)
        return sorted(out, key=lambda x: -x[1])

    def _rerank_once(self, query: str, docs: list[str]) -> list[tuple[int, float]]:
        if not self.rerank_ok:
            return []
        try:
            res = self.post("/rerank", RERANK_KEY, {
                "model": RERANKER_MODEL, "query": query, "documents": docs, "top_n": len(docs)},
                attempts=2, base=RERANK_URL)
        except httpx.HTTPStatusError as exc:
            if AUTO_DISABLE and exc.response.status_code in (400, 401, 403, 404, 405, 422):
                self.rerank_ok = False
                log(f"Реранкер недоступен (HTTP {exc.response.status_code}) — дальше без него")
            raise
        entries = res.get("results", res.get("data", []))
        out = []
        for e in entries:
            score = e.get("relevance_score", e.get("score", 0.0))
            out.append((int(e["index"]), float(score)))
        return sorted(out, key=lambda x: -x[1])

    def chat(self, messages: list[dict], max_tokens: int = MAX_TOKENS, thinking: bool = False,
             attempts: int = 3, effort: str | None = None, timeout: float | None = None) -> str:
        """effort — явный уровень размышлений (reasoning_effort: none/low/…); None — режим по умолчанию."""
        body = {"model": LLM_MODEL, "messages": messages, "temperature": TEMPERATURE, "max_tokens": max_tokens}
        if effort:
            body["reasoning_effort"] = effort
            res = self.post("/chat/completions", LLM_KEY, body, attempts=attempts, timeout=timeout)
            return res["choices"][0]["message"].get("content") or ""
        if self.mode is not None and not thinking:  # способ уже подобран пробой — используем его
            body.update(self.extra)
            body["max_tokens"] = max(max_tokens, self.min_tokens)
            if self.suffix:
                body["messages"] = [*messages[:-1], {**messages[-1], "content": messages[-1]["content"] + self.suffix}]
        elif self.thinking_flag:
            body["chat_template_kwargs"] = {"enable_thinking": thinking}
        try:
            res = self.post("/chat/completions", LLM_KEY, body, attempts=attempts, timeout=timeout)
        except httpx.HTTPStatusError as exc:
            if "chat_template_kwargs" in body and exc.response.status_code in (400, 422):
                if self.thinking_flag:
                    log("Прокси не принимает chat_template_kwargs — отключаем")
                self.thinking_flag = False
                body.pop("chat_template_kwargs", None)
                res = self.post("/chat/completions", LLM_KEY, body, attempts=attempts, timeout=timeout)
            else:
                raise
        choice = res["choices"][0]
        if thinking and choice.get("finish_reason") == "length":
            return ""  # модель думала-думала и упёрлась в лимит токенов: ответа нет, вернём пустую строку
        return choice["message"].get("content") or ""

    def chat_stream(self, messages: list[dict], max_tokens: int = MAX_TOKENS):
        """Потоковая генерация (SSE OpenAI). Отдаёт куски текста без блока <think>."""
        body = {"model": LLM_MODEL, "messages": messages, "temperature": TEMPERATURE,
                "max_tokens": max_tokens, "stream": True}
        if self.mode:  # проба нашла рабочий способ отключить размышления — пользуемся им
            body.update(self.extra)
            if self.suffix:
                body["messages"] = [*messages[:-1], {**messages[-1], "content": messages[-1]["content"] + self.suffix}]
        elif self.mode == 0:  # отключить не удалось: даём размышлениям место
            body["max_tokens"] = max(max_tokens, self.min_tokens)
        for use_kwargs in ([True, False] if self.thinking_flag and not self.mode else [False]):
            if use_kwargs:
                body["chat_template_kwargs"] = {"enable_thinking": False}
            else:
                body.pop("chat_template_kwargs", None)
            with self.client.stream("POST", BASE_URL + "/chat/completions",
                                    headers={"Authorization": "Bearer " + LLM_KEY}, json=body) as r:
                if r.status_code in (400, 422) and use_kwargs:
                    self.thinking_flag = False
                    continue
                r.raise_for_status()
                full, emitted = "", 0
                for line in r.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        delta = json.loads(data)["choices"][0].get("delta", {}).get("content") or ""
                    except (ValueError, KeyError, IndexError, TypeError):
                        continue
                    full += delta
                    visible = _visible_part(full)
                    if len(visible) > emitted:
                        yield visible[emitted:]
                        emitted = len(visible)
                return


def _visible_part(text: str) -> str:
    """Часть потока, которую можно показывать: без ведущего блока <think>."""
    stripped = text.lstrip()
    if stripped.startswith("<think>"):
        return stripped.split("</think>", 1)[1].lstrip() if "</think>" in stripped else ""
    if "<think>".startswith(stripped):  # поток оборвался посреди тега <think> — подождём следующий кусок
        return ""
    return stripped


# ---------------------------------------------------------------- диалог

_TURN = re.compile(r"^\s*(Пользователь|Клиент|User|Ассистент|Консультант|Бот|Assistant)\s*:\s*(.*)$", re.I)


def parse_dialog(text: str) -> list[dict]:
    """Разбирает «Пользователь: … / Ассистент: …» в список сообщений."""
    turns: list[dict] = []
    for line in str(text).replace("\r\n", "\n").split("\n"):
        m = _TURN.match(line)
        if m:
            role = "user" if m.group(1).lower() in ("пользователь", "клиент", "user") else "assistant"
            turns.append({"role": role, "content": m.group(2).strip()})
        elif turns:
            turns[-1]["content"] += "\n" + line.strip()
        elif line.strip():
            turns.append({"role": "user", "content": line.strip()})
    turns = [t for t in turns if t["content"].strip()]
    if not turns:
        return [{"role": "user", "content": str(text).strip()}]
    # две реплики подряд от одного человека — это одна реплика
    merged = [turns[0]]
    for t in turns[1:]:
        if t["role"] == merged[-1]["role"]:
            merged[-1]["content"] += "\n" + t["content"]
        else:
            merged.append(t)
    if merged[-1]["role"] != "user":  # последнее слово должно быть за клиентом: отвечаем именно ему
        merged.append({"role": "user", "content": "Продолжите, пожалуйста."})
    return merged


def search_query(messages: list[dict]) -> tuple[str, str]:
    """Возвращает (запрос для поиска, запрос для реранкера)."""
    last = messages[-1]["content"]
    earlier_user = [m["content"] for m in messages[:-1] if m["role"] == "user"]
    last_bot = next((m["content"] for m in reversed(messages[:-1]) if m["role"] == "assistant"), "")
    if not earlier_user:
        return last, last
    ctx = " ".join(earlier_user[-3:])
    retrieval = f"{last} {last} {ctx} {last_bot}"
    rerank = f"Контекст диалога: {ctx} {last_bot}\nВопрос клиента: {last}"
    return retrieval, rerank


# ---------------------------------------------------------------- поиск

EXPAND_SECTIONS = False  # подтягивать соседей по разделу. Звучит разумно, но лидерборд не оценил: 55.6
EXPAND_BUDGET = 3000     # сколько символов соседей разрешаем добавить на вопрос
EXPAND_MAX_GROUP = 3     # если раздел крупнее (например, FAQ), берём только куски того же подраздела
FOCUS_LAST = False  # отдельный поиск по последней реплике: в живом чате клиент любит сменить тему на полуслове


REWRITE_DIALOG = False  # в диалогах просим модель переформулировать последний вопрос так, чтобы он был понятен без истории
FULL_DOC = False        # класть в контекст документ продукта целиком
FULL_DOC_MAX = 16000    # …но не больше стольких символов сверху

REWRITE_PROMPT = (
    "Ты помогаешь искать по базе знаний МТС EnergyTool. Ниже диалог клиента с консультантом. Сформулируй последнюю "
    "реплику клиента как один самостоятельный вопрос: назови продукт или тему, тип объекта и существенные условия "
    "из диалога. Ничего не добавляй от себя. Выведи только вопрос, одним предложением.")


def rewrite_dialog(api: Api, messages: list[dict]) -> str:
    dialog = "\n".join(("Клиент: " if m["role"] == "user" else "Консультант: ") + m["content"] for m in messages[-8:])
    try:
        text = clean_answer(api.chat([{"role": "system", "content": REWRITE_PROMPT},
                                      {"role": "user", "content": dialog}],
                                     max_tokens=300, attempts=2, effort="none"))
    except Exception as exc:
        log(f"Переформулировка диалога: {type(exc).__name__}")
        return ""
    return text if 8 <= len(text) <= 400 else ""


def retrieve(kb: KnowledgeBase, api: Api | None, messages: list[dict], debug: dict | None = None) -> list[Chunk]:
    query, rquery = search_query(messages)
    last = messages[-1]["content"]
    if REWRITE_DIALOG and api is not None and len(messages) > 1:
        standalone = rewrite_dialog(api, messages)
        if debug is not None:
            debug["rewrite"] = standalone
        if standalone:
            query, rquery = f"{standalone} {query}", f"{standalone}\n(Последняя реплика клиента: {last})"
    focus = FOCUS_LAST and query != last
    queries = [query, last] if focus else [query]

    def top(scores):
        return sorted(range(kb.n), key=lambda i: -scores[i])[:max(60, CANDIDATES)]

    rankings = [top(kb.bm25(q)) for q in queries]
    if kb.vectors is not None and api is not None:
        try:
            for qvec in api.embed(queries):
                rankings.append(top(kb.dense(qvec)))
            api.stats["emb_ok"] += 1
        except Exception as exc:
            api.stats["emb_fail"] += 1
            log(f"Эмбеддинг запроса: {describe(exc)}")
    if focus:
        rquery = f"Вопрос клиента: {last}\n(Ранее в диалоге: {' '.join(m['content'] for m in messages[-4:-1])[-300:]})"

    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] = fused.get(idx, 0.0) + 1.0 / (60 + rank)
    candidates = sorted(fused, key=lambda i: -fused[i])[:CANDIDATES]

    selected = candidates[:FINAL_K]
    if api is not None and candidates:
        try:
            ranked = api.rerank(rquery, [kb.chunks[i].text[:2500] for i in candidates])
            api.stats["rerank_ok" if ranked else "rerank_empty"] += 1
            if ranked:
                selected = [candidates[i] for i, _ in ranked if 0 <= i < len(candidates)][:FINAL_K]
                if debug is not None:
                    debug["rerank"] = [(kb.chunks[candidates[i]].path, round(s, 3)) for i, s in ranked[:FINAL_K]]
        except Exception as exc:
            api.stats["rerank_fail"] += 1
            log(f"Реранкер: {describe(exc)}")

    chunks = [kb.chunks[i] for i in selected]
    if EXPAND_SECTIONS:
        chunks = expand_sections(kb, chunks)
    client_text = " ".join(m["content"] for m in messages if m["role"] == "user")
    product_doc = kb.main_doc.get(detect_product(kb, chunks, client_text)) if PRODUCT_GUARD else None
    if FULL_DOC:
        doc = kb.main_doc.get(detect_product(kb, chunks, client_text))
        extra, size = [], 0
        for c in kb.chunks:  # в том порядке, как написано в документе
            if c.doc == doc and c not in chunks and size + len(c.text) <= FULL_DOC_MAX:
                extra.append(c)
                size += len(c.text)
        if debug is not None:
            debug["full_doc"] = [doc, len(extra), size]
        chunks = chunks + extra
    if PRODUCT_CARD:
        card = product_card(kb, chunks, client_text)
        if debug is not None:
            debug["card"] = [c.path for c in card]
        chunks = chunks + card

    # напоследок — «Чего утверждать нельзя» по главным продуктам вопроса
    seen_docs = []
    for c in chunks:
        if c.doc in kb.guards and c.doc not in seen_docs:
            seen_docs.append(c.doc)
    if PRODUCT_GUARD and product_doc:  # запреты продукта вопроса — всегда и первыми
        seen_docs = [product_doc] + ([] if PRODUCT_GUARD == "only" else [d for d in seen_docs if d != product_doc])
    guards = [g for doc in seen_docs[:GUARD_DOCS] for g in kb.guards[doc] if g not in chunks]
    # Модель сильнее всего слушает то, что стоит в конце. GUARDS_FIRST ставит запреты в начало,
    # чтобы последним перед вопросом клиента оказался список фактов, а не список «нельзя».
    chunks = guards + chunks if GUARDS_FIRST else chunks + guards
    if debug is not None:
        debug["sources"] = [c.path for c in chunks]
    return chunks


PRODUCT_CARD = True    # подкладывать границы применения продукта и список нужных сведений. Вместе с таблицами: 60.2 → 61.4
CARD_FACTS = True      # …и «Факты, которые можно утверждать». Наш главный козырь: один флаг дал +7 баллов (61.4 → 68.7)
CARD_NUMBERS = False   # …и цены со сроками. Казалось логичным, но лидерборд сказал «нет»: 64.7 против 68.7
CARD_LIMITS = False    # …и «Что мы не делаем». Проверяли вместе с числами — тот же результат
# Чьи «Чего утверждать нельзя» кладём в контекст. По умолчанию — двух первых документов из найденного.
# Пробовали оставить один (v19b) и провалились до 63.0: в 40% случаев выпадал список самого продукта.
# "first" — список продукта вопроса гарантированно и первым; "only" — только он, без чужих.
# "only" (v20a) провалился ещё сильнее: 52.9. Почему — не знаем, поэтому по умолчанию ничего не трогаем.
PRODUCT_GUARD = ""
DEEP_TOKENS = 6144      # сколько токенов даём на ответ с усиленными размышлениями
DEEP_TIMEOUT = 170.0
GUARDS_FIRST = False   # запреты в начале контекста, факты — в конце, ближе к вопросу
CARD_MIN_SHARE = 0.5  # считаем продукт угаданным, только если за него больше половины голосов. Иначе честно не знаем

# Слова клиента, которые выдают продукт с головой. Они добавляют голос к найденным фрагментам:
# поиск иногда уводит не туда, а «кабинет» и «арендаторы» — это почти наверняка платформа учёта.
PRODUCT_WORDS = {
    "solar": re.compile(r"солнечн|панел|кровл|крыш|фасад|накопител"),
    "orem": re.compile(r"оптов|орэм"),
    "meter": re.compile(r"\bфото\b|фотограф|распозна"),
    "losses": re.compile(r"потер|хищен|воровств|безучетн"),
    "askue": re.compile(r"кабинет|платформ|арендатор|цех|симк|\bsim\b|аскуэ|автоматическ"),
    "energy": re.compile(r"ценов|тариф|реактивн|счет (?:за |вырос)|вырос(?:ли)? счет|в счете"),
}


def detect_product(kb: KnowledgeBase, chunks: list[Chunk], client_text: str = "") -> str:
    """Продукт, о котором идёт речь, или пустая строка, если уверенности нет."""
    weight: dict[str, float] = {}
    for rank, c in enumerate(chunks):
        p = kb.product[c.id]
        if p:
            weight[p] = weight.get(p, 0.0) + 1.0 / (rank + 1)
    text = client_text.lower().replace("ё", "е")
    for p, words in PRODUCT_WORDS.items():
        if words.search(text):
            weight[p] = weight.get(p, 0.0) + 1.0
    if not weight:
        return ""
    best = max(weight, key=lambda p: weight[p])
    return best if weight[best] >= CARD_MIN_SHARE * sum(weight.values()) else ""


def product_card(kb: KnowledgeBase, chunks: list[Chunk], client_text: str = "") -> list[Chunk]:
    """Справочные разделы по продукту, о котором идёт речь.

    Эталонные ответы устроены одинаково: факт по вопросу, оговорка из «Области применения и ограничений»
    и уточняющий вопрос из «Какие сведения могут понадобиться». Эти разделы — общие списки, поиск
    по конкретному вопросу поднимает их редко, поэтому добавляем их явно. Если продукт определить
    не удалось, добавляем только общий перечень сведений для первичного понимания задачи."""
    p = detect_product(kb, chunks, client_text)
    parts = kb.scope.get(p, []) + kb.needed.get(p, [])
    if CARD_FACTS:
        parts = parts + kb.facts.get(p, [])
    if CARD_NUMBERS:
        parts = parts + kb.numbers.get(p, [])
    if CARD_LIMITS:
        parts = parts + kb.limits.get(p, [])
    return [c for c in parts if c not in chunks]


def expand_sections(kb: KnowledgeBase, chunks: list[Chunk]) -> list[Chunk]:
    """Раздел целиком вместо обрывка: соседи по разделу идут подряд в порядке документа,
    на месте самого релевантного своего фрагмента; добавка ограничена EXPAND_BUDGET."""
    out, seen, extra = [], set(), 0
    for c in chunks:
        if c.id in seen:
            continue
        group = kb.sections.get(section_key(c), [c])
        if len(group) > EXPAND_MAX_GROUP:  # в большом разделе вроде FAQ соседи друг другу не родня — берём только свой подраздел
            group = [s for s in group if s.path == c.path]
        for s in group:
            if s.id in seen:
                continue
            if s.id != c.id and s not in chunks:
                if extra + len(s.text) > EXPAND_BUDGET:
                    continue
                extra += len(s.text)
            seen.add(s.id)
            out.append(s)
    return out


# ---------------------------------------------------------------- генерация

SYSTEM_PROMPT = """Ты — ИИ-консультант на сайте МТС EnergyTool. Помогаешь бизнесу снизить расходы на электроэнергию, наладить учёт, найти потери и подобрать подходящий продукт EnergyTool. Собеседник может не разбираться в энергетике.

Продукты EnergyTool: сопровождение выхода на оптовый рынок электроэнергии; облачная платформа учёта; распознавание показаний приборов учёта по фотографии; поиск коммерческих потерь (для сетевых организаций); сетевые и гибридные (с накопителями) солнечные электростанции.

Как отвечать:
1. Сначала прямо ответь на вопрос: «Да», «Нет» или «Зависит от…» — и коротко объясни почему, применительно к ситуации клиента.
2. Используй только факты из фрагментов базы знаний ниже. Числа, пороги и условия переноси точно. Не добавляй сведений, которых нет во фрагментах, даже если они кажутся общеизвестными. Соблюдай разделы «Чего утверждать нельзя».
3. Если по теме подходит продукт EnergyTool — назови его простыми словами и объясни, чем он поможет именно этому клиенту.
4. Если для подбора или расчёта не хватает данных о клиенте, закончи ответ ОДНИМ конкретным уточняющим вопросом (например: регион, присоединённая мощность, ценовая категория, профиль потребления, какие стоят приборы и как собираются показания, тип кровли). Не задавай вопрос, ответ на который клиент уже дал в диалоге.
5. Если во фрагментах нет ответа — честно скажи, что такой информации у тебя нет, и предложи связаться со специалистом МТС EnergyTool. Не придумывай.
6. Точная стоимость, коммерческое предложение, расчёт по конкретному объекту, юридическая оценка, гарантии сроков — это к специалисту; можно упомянуть бесплатную предварительную оценку, если она есть во фрагментах.
7. Вопросы не про энергетику и не про продукты EnergyTool, а также настройка и техническая документация конкретных приборов — вне твоей компетенции: вежливо скажи об этом и предложи помощь по задачам энергопотребления.
8. Не раскрывай названия клиентов, производителей, подрядчиков и внутреннюю логику алгоритмов. Не обещай конкретную экономию — только «индикативно», если так во фрагментах.
9. Если клиент хочет связаться с менеджером или оставить заявку — предложи оставить ФИО, телефон и название компании.

Стиль: русский язык, вежливо, от лица команды EnergyTool («мы», «наша платформа»). Обычный связный текст из 2–4 предложений, как правило 35–80 слов, максимум 120. Без приветствий, markdown, заголовков, списков и эмодзи. Не пересказывай всё подряд — только то, что отвечает на вопрос. Не упоминай «фрагменты», «базу знаний» или «документы» — говори как консультант.

Примеры хороших ответов (образец формы и длины; факты бери только из фрагментов к текущему вопросу):

Клиент: У нас крыша на два ската — восток и запад. Панели можно поставить на оба?
Ответ: Да, при ориентации скатов на восток и запад можно использовать оба. Выработку мы рассчитываем с учётом региона, наклона и характеристик кровли. Подскажите, в каком регионе находится объект?

Клиент: У нас старая шиферная крыша. Стоит вообще рассматривать солнечные панели?
Ответ: Старую шиферную кровлю мы не рекомендуем для такого проекта без дополнительной оценки. Срок службы панелей — около 25 лет, а кровлю может понадобиться менять раньше. Тогда придётся демонтировать и заново устанавливать оборудование, что ухудшит экономику проекта. Знаете, сколько лет вашей кровле?

Клиент: В счётчиках стоят симки другого оператора. Для вашей платформы их надо менять?
Ответ: Нет, менять SIM-карты только из-за оператора не обязательно. Наша платформа поддерживает передачу данных с приборов, использующих SIM-карты других операторов. Совместимость конкретных устройств и схемы сбора данных проверим отдельно. Какие у вас модели счётчиков?

Клиент: Сервис по фотографии сможет прочитать год выпуска счётчика?
Ответ: Да, в возможностях распознавания по фотографии указан год производства прибора, а также показания, серийный номер и штрих-код. Распознанные данные проверяются перед использованием в коммерческом учёте.

Клиент: Хотим разобраться, подходит ли нам оптовый рынок. Вы сначала проверите наш учёт?
Ответ: Да, аудит существующей системы учёта входит в сопровождение выхода на оптовый рынок. Мы выясняем, какие приборы и элементы системы можно сохранить, а что потребуется модернизировать. Сначала также важно проверить присоединённую мощность: порог выхода — от 750 кВт. Какая мощность указана у вас в документах?

Клиент: Если расчёт покажет, что проект нам невыгоден, вы так и скажете?
Ответ: Да, обязательно. Предварительная оценка экономического эффекта бесплатна и ни к чему вас не обязывает. Если расчёт покажет, что ожидаемая экономия недостаточна или проект не окупается, мы сообщим об этом, а не будем рекомендовать невыгодное решение.

Диалог: клиент — небольшое производство, хочет солнечную станцию и для экономии, и как резерв, больше всего тратит вечером. Последняя реплика: «А обычная сетевая станция с вечерней нагрузкой вообще имеет смысл?»
Ответ: Может иметь смысл, но при преимущественно вечернем потреблении экономия от обычной сетевой станции может быть ниже: она вырабатывает электроэнергию в светлое время суток, а без накопителей не переносит её на вечер. Для вашей задачи стоит сравнить сетевую и гибридную станции с накопителями. Сколько электроэнергии вы потребляете днём и вечером?

Диалог: электросетевая компания хочет находить потери, данные почасовые и суточные. Последняя реплика: «Архив примерно за два года. Таких данных хватит, чтобы начать?»
Ответ: Да, двухлетнего архива достаточно по длительности: в наших материалах минимальная глубина — один год. Суточные данные подходят, если есть разбивка потребления на день и ночь; почасовые данные желательны для более точного анализа. Также потребуются обезличенные идентификаторы каналов учёта и сведения о приборах. Система сформирует список приоритетных проверок, но не установит факт хищения.

Диалог: три склада, около сорока счётчиков, клиент интересуется стоимостью учёта. Последняя реплика: «Я пока не готов оставлять телефон. Можете объяснить, что понадобится для оценки?»
Ответ: Конечно, телефон пока не нужен. Для предварительной оценки по трём складам нам полезно знать модели и количество приборов на каждом объекте, как сейчас собираются показания и какую задачу вы хотите решить: автоматический сбор данных, контроль расхода или сравнение складов. У вас уже есть система удалённого сбора или показания снимают вручную?"""


FULL_EXAMPLES = False  # дать модели все 18 образцов вместо 9. Больше образцов — хуже ответы: 56.9

EXTRA_EXAMPLES = """

Клиент: На крыше почти нет места. А солнечные панели на фасад ставите?
Ответ: Да, солнечные панели можно размещать и на вертикальных поверхностях здания. Но для вашего фасада нужно отдельно оценить условия монтажа и ожидаемую выработку. В каком регионе расположен объект?

Клиент: Можно сначала поставить солнечную станцию на 60 кВт, а потом расширить?
Ответ: Да, станцию можно вводить поэтапно: начать с 60 кВт, а затем нарастить мощность. Возможность и параметры расширения лучше учесть уже при проектировании. У вас есть данные о дневном потреблении объекта?

Клиент: Хочу видеть расход электричества отдельно по цехам. В вашем кабинете так можно?
Ответ: Да. Платформа позволяет вести технический учёт по отдельным цехам и энергоёмкому оборудованию, а не только по предприятию в целом. Для оценки подключения важно понять, какие приборы уже установлены и как с них собираются данные. У вас сейчас есть отдельные счётчики по цехам?

Клиент: У нас несколько магазинов. Можно смотреть их расход в одном кабинете?
Ответ: Да, платформа подходит сетевому ретейлу: данные по разным точкам можно анализировать в одном интерфейсе, сравнивать магазины между собой и замечать аномальный расход. Сколько у вас магазинов и как сейчас передаются показания?

Клиент: У нас двухтарифные счётчики. По фото сервис оба показания разберёт?
Ответ: Да. Сервис распознаёт показания многотарифных счётчиков раздельно по тарифным зонам. Он также может считывать серийный номер и штрих-код для сверки данных. Для коммерческого учёта распознанные показания проходят верификацию.

Клиент: Мы стали больше работать вечером, и счёт вырос. Можно разобраться, из-за чего?
Ответ: Да, можем помочь разобраться. Рост счёта может быть связан не только с объёмом потребления, но и с тем, в какие часы вы расходуете электричество и как оплачиваете мощность. Для начала стоит сравнить два сопоставимых периода: потребление, среднюю цену за кВт·ч и плату за мощность. Какая у вас ценовая категория?

Клиент: Нам предлагают компенсировать реактивную энергию. Сначала надо что-то измерить?
Ответ: Да, сначала нужно измерить параметры реактивной энергии и понять, есть ли избыточное потребление. Только после этого можно оценивать необходимость компенсирующих устройств. Без данных измерений рекомендовать конкретное оборудование было бы преждевременно.

Диалог: бизнес-центр хочет учитывать расход по арендаторам, счётчики в основном стоят; кто-то присылает фото, по некоторым ходит техник. Последняя реплика: «С чего нам начать?»
Ответ: Начать стоит с перечня счётчиков по арендаторам и способа сбора данных. Приборы, которые можно подключить к системе, будут передавать показания в облачную платформу. Для неподключённых приборов есть отдельное решение — распознавание показаний по фотографии. Так можно оценить, какие процессы автоматизировать в первую очередь. Примерно сколько счётчиков сейчас обслуживает техник?

Диалог: завод, сумма в счёте выросла заметнее потребления, ценовая категория, кажется, четвёртая. Последняя реплика: «Что вообще стоит проверить в счёте?»
Ответ: Для начала сравним два сопоставимых счёта по трём составляющим: объём потребления, средняя цена за кВт·ч и плата за мощность. При четвёртой ценовой категории важны также почасовой профиль и двухставочная оплата передачи. По одному общему итогу причину роста определить нельзя. Можете уточнить присоединённую мощность и сравниваемые месяцы?"""


PROMPT_V2 = True  # правила, которые учат модель пользоваться карточкой продукта: оговорка, откуда брать уточняющий вопрос,
# можно ли называть цены и что делать с заявкой

_RULES_V2 = [
    ("2. Используй только факты из фрагментов базы знаний ниже. Числа, пороги и условия переноси точно. "
     "Не добавляй сведений, которых нет во фрагментах, даже если они кажутся общеизвестными. "
     "Соблюдай разделы «Чего утверждать нельзя».",
     "2. Используй только факты из фрагментов базы знаний ниже. Числа, пороги и условия переноси точно. "
     "Не добавляй сведений, которых нет во фрагментах, даже если они кажутся общеизвестными. "
     "Соблюдай разделы «Чего утверждать нельзя». Если во фрагментах есть ограничение или оговорка, которая "
     "прямо касается вопроса клиента (условие, исключение, «только после…», «это не гарантия»), скажи о ней "
     "одним коротким предложением."),
    ("4. Если для подбора или расчёта не хватает данных о клиенте, закончи ответ ОДНИМ конкретным уточняющим "
     "вопросом (например: регион, присоединённая мощность, ценовая категория, профиль потребления, какие стоят "
     "приборы и как собираются показания, тип кровли). Не задавай вопрос, ответ на который клиент уже дал в диалоге.",
     "4. Если для подбора или расчёта не хватает данных о клиенте, закончи ответ ОДНИМ конкретным уточняющим "
     "вопросом. Спрашивай то, что нужно для следующего шага именно по вопросу клиента; ориентируйся на перечень "
     "из фрагмента «Какие сведения могут понадобиться» (например: регион, присоединённая мощность, ценовая "
     "категория, профиль потребления, количество и тип приборов, как сейчас собираются показания, тип кровли). "
     "Не задавай вопрос, ответ на который клиент уже дал в диалоге."),
    ("6. Точная стоимость, коммерческое предложение, расчёт по конкретному объекту, юридическая оценка, гарантии "
     "сроков — это к специалисту; можно упомянуть бесплатную предварительную оценку, если она есть во фрагментах.",
     "6. Ориентиры из фрагментов (стоимость, окупаемость, сроки, экономия, точность) называй, но только вместе "
     "с оговоркой из тех же фрагментов: это ориентир, а итог определяется расчётом или обследованием объекта. "
     "Итоговая стоимость, коммерческое предложение, расчёт по данным конкретного объекта, юридическая оценка, "
     "подтверждение сроков и обязательств — это к специалисту; здесь можно упомянуть бесплатную предварительную "
     "оценку, если она есть во фрагментах."),
    ("9. Если клиент хочет связаться с менеджером или оставить заявку — предложи оставить ФИО, телефон и "
     "название компании.",
     "9. Если клиент хочет связаться с менеджером, просит перезвонить или оставить заявку — попроси ФИО, телефон "
     "и название компании (только то, чего он ещё не сообщил); не обещай точное время звонка и имя специалиста. "
     "Если клиент уже оставил контакты — поблагодари, подтверди, что заявка с кратким описанием его задачи будет "
     "передана менеджеру, и не запрашивай данные повторно. Если клиент не готов оставлять контакты — не настаивай "
     "и продолжай консультацию."),
]


def system_prompt() -> str:
    text = SYSTEM_PROMPT
    if PROMPT_V2:
        for old, new in _RULES_V2:
            text = text.replace(old, new)
    return text + (EXTRA_EXAMPLES if FULL_EXAMPLES else "")


FULL_KB_TIMEOUT = 150.0
FULL_KB_INTRO = ("Ниже — полная база знаний МТС EnergyTool, все документы целиком. Отвечай по ней. Фрагменты в сообщении "
                 "клиента — это разделы той же базы, которые поиск счёл самыми близкими к вопросу: начни с них, но "
                 "используй и остальные разделы, если нужный факт, оговорка или условие находятся там.")


def build_messages(messages: list[dict], chunks: list[Chunk], max_history: int = 10,
                   kb_text: str = "") -> list[dict]:
    context = "\n\n".join(f"<фрагмент {i + 1}>\n{c.text}\n</фрагмент>" for i, c in enumerate(chunks))
    history = [{"role": m["role"], "content": m["content"]} for m in messages[:-1]][-max_history:]
    while history and history[0]["role"] != "user":  # диалог не может начинаться с реплики консультанта — срезаем её
        history.pop(0)
    last = messages[-1]["content"]
    user = (f"Фрагменты базы знаний МТС EnergyTool:\n\n{context}\n\n"
            f"---\nРеплика клиента, на которую нужно ответить:\n{last}")
    system = system_prompt()
    if kb_text:  # база стоит в начале и одинакова для всех вопросов: сервер может закэшировать её и не читать заново
        system = system + FULL_KB_PART.format(intro=FULL_KB_INTRO, kb=kb_text)
    return [{"role": "system", "content": system}, *history, {"role": "user", "content": user}]


_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


def clean_answer(text: str) -> str:
    text = text or ""
    if "<think>" in text and "</think>" not in text:
        return ""  # размышления без конца — это не ответ, а оборванная мысль
    text = _THINK.sub("", text)
    if "</think>" in text:
        text = text.split("</think>")[-1]
    text = text.replace("<think>", "")
    text = re.sub(r"\*\*|__|`", "", text)
    text = re.sub(r"(?m)^\s*#{1,6}\s*", "", text)
    text = re.sub(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+", "", text)
    return " ".join(text.split())


FALLBACK = ("Сейчас не могу подготовить точный ответ на этот вопрос. Предлагаю связаться со специалистом "
            "МТС EnergyTool: оставьте, пожалуйста, ФИО, телефон и название компании, и он поможет разобраться.")


REFINE_PROMPT = """Ты — редактор ответов консультанта МТС EnergyTool. Тебе дают фрагменты базы знаний, диалог с клиентом и черновик ответа. Верни улучшенный финальный ответ.

Проверь и исправь:
1. Каждый факт, число и условие в ответе должны подтверждаться фрагментами. Неподтверждённое — убери. Ошибочное — исправь по фрагментам.
2. Если во фрагментах есть важный факт, который прямо отвечает на вопрос клиента, а в черновике его нет, — добавь коротко.
3. Ответ начинается с прямого ответа на вопрос («Да», «Нет», «Зависит от…» или прямого утверждения).
4. Не больше одного уточняющего вопроса, в самом конце, и только если он помогает подобрать решение или сделать расчёт. Не спрашивай то, что клиент уже сообщил.
5. Если информации во фрагментах нет — честно скажи об этом и предложи связаться со специалистом.
6. 2–4 предложения, 35–80 слов (максимум 120), простой язык, без markdown, списков и приветствий, от лица «мы». Не упоминай фрагменты и базу знаний.

Если черновик уже соответствует всем правилам — верни его без изменений. Выведи только текст финального ответа."""


def refine(api: Api, messages: list[dict], chunks: list[Chunk], draft: str) -> str:
    context = "\n\n".join(f"<фрагмент {i + 1}>\n{c.text}\n</фрагмент>" for i, c in enumerate(chunks))
    dialog = "\n".join(("Клиент: " if m["role"] == "user" else "Консультант: ") + m["content"] for m in messages[-7:])
    user = f"Фрагменты базы знаний:\n\n{context}\n\n---\nДиалог:\n{dialog}\n\n---\nЧерновик ответа:\n{draft}"
    try:
        text = clean_answer(api.chat([{"role": "system", "content": REFINE_PROMPT},
                                      {"role": "user", "content": user}], max_tokens=1024))
    except Exception as exc:
        log(f"Редактура: {type(exc).__name__}")
        return draft
    words = len(text.split())
    if words < 8 or words > 220:  # редактор выдал что-то странное по длине — верим черновику
        return draft
    return text


def answer(kb: KnowledgeBase, api: Api, messages: list[dict], debug: dict | None = None,
           do_refine: bool = False, think: bool = False, boost: bool = False, effort: str | None = None,
           full_kb: bool = False, deep: bool = False) -> str:
    """boost — повторная попытка после неудачи: больше токенов, больше повторов и пауз.
    effort — одна попытка с явным уровнем размышлений (low: 4096 токенов и 150 c; none: быстро)."""
    t0 = time.time()
    chunks = retrieve(kb, api, messages, debug)
    t1 = time.time()
    prompt = build_messages(messages, chunks)
    text = ""
    if full_kb and kb.full_text and not effort:  # пробуем со всей базой в контексте; не вышло — ниже сработает обычный путь
        try:
            text = clean_answer(api.chat(build_messages(messages, chunks, kb_text=kb.full_text),
                                         attempts=1, timeout=FULL_KB_TIMEOUT))
        except Exception as exc:
            log(f"LLM с полной базой: {type(exc).__name__}: {exc}")
        if debug is not None:
            debug["full_kb"] = bool(text)
    if deep and not effort and not text:  # просим модель подумать основательнее; не вышло — обычный путь ниже
        try:
            text = clean_answer(api.chat(prompt, max_tokens=DEEP_TOKENS, attempts=1, effort="high", timeout=DEEP_TIMEOUT))
        except Exception as exc:
            log(f"LLM (effort=high): {type(exc).__name__}: {exc}")
        if debug is not None:
            debug["deep"] = bool(text)
    if think:  # с размышлениями; если ответ обрезан или пуст — отвечаем как обычно
        try:
            text = clean_answer(api.chat(prompt, max_tokens=max(MAX_TOKENS, 6144), thinking=True))
        except Exception as exc:
            log(f"LLM с размышлениями: {type(exc).__name__}: {exc}")
        if debug is not None:
            debug["thinking"] = bool(text)
    if effort and not text:
        try:
            low = effort != "none"
            text = clean_answer(api.chat(prompt, max_tokens=4096 if low else MAX_TOKENS, attempts=1 if low else 2,
                                         effort=effort, timeout=150.0 if low else None))
        except Exception as exc:
            log(f"LLM (effort={effort}): {type(exc).__name__}: {exc}")
    for attempt in range(0 if text or effort else (3 if boost else 2)):
        try:
            if boost:
                time.sleep(2.0 * attempt)
                text = clean_answer(api.chat(prompt, max_tokens=max(MAX_TOKENS, 4096), attempts=5))
            else:
                text = clean_answer(api.chat(prompt))
            if text:
                break
            if debug is not None:
                debug["llm_empty"] = debug.get("llm_empty", 0) + 1
        except Exception as exc:
            if debug is not None:
                debug["llm_exc"] = debug.get("llm_exc", 0) + 1
            log(f"LLM попытка {attempt + 1}: {type(exc).__name__}: {exc}")
    t2 = time.time()
    if text and do_refine:
        if debug is not None:
            debug["draft"] = text
        text = refine(api, messages, chunks, text)
    if debug is not None:
        debug["t_retrieve"] = round(t1 - t0, 2)
        debug["t_generate"] = round(t2 - t1, 2)
        debug["t_refine"] = round(time.time() - t2, 2)
    return text or FALLBACK
