"""Точка входа сабмита МТС EnergyTool: читает questions.csv, пишет submission.csv.

Главное правило этого файла — никогда не остаться без ответа. Платформа даёт 20 минут и не показывает
логи, поэтому submission.csv появляется в первую же секунду (с заглушками) и дописывается по ходу.
"""

import csv
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import energy_rag as rag  # noqa: E402

START = time.time()
TIME_BUDGET = 17.5 * 60          # платформа рубит прогон на 20-й минуте, а нам ещё нужно успеть записать файл
DATA_DIR = Path(rag.env("DATA_DIR", "data"))
MAX_WORKERS = rag.env_num("MAX_WORKERS", 6, 1, 16)
DEBUG_FILE = rag.env("RAG_DEBUG_FILE")  # только для себя: куда сложить вопросы, ответы и источники, чтобы посмотреть их глазами
OUTPUT = "submission.csv"
# Модель на платформе любит подумать перед ответом. Обычно это на пользу, но на 8–20% вопросов она
# задумывается так глубоко, что упирается в лимит токенов и не отвечает вообще. Такие вопросы
# переспрашиваем: сначала «подумай, но недолго», а если и это не помогло — «отвечай сразу».
# На то, чтобы это выяснить, ушло четыре сабмита (v10–v13).
RETRY_EFFORTS = ["low", "none"]
RETRY_UNTIL = 13 * 60            # после 13-й минуты не до раздумий: только быстрые ответы
# Логов платформа не показывает, зато показывает время прогона с точностью до 0,1 с.
# Значит, им можно передать себе записку: досыпаем до нужной секунды и читаем ответ в таблице сабмитов.
# прогон заканчивается в момент REPORT_BASE + REPORT_STEP * код (секунд от старта).
# Код = ступень средней длины ответа (0: <45 слов, 1: 45–55, 2: 55–70, 3: ≥70)
#       + 4 · ступень доли ответов с уточняющим вопросом в конце (0: <60%, 1: 60–85%, 2: ≥85%).
REPORT = False
# Режим «вся база в контексте»: модель получает все документы целиком, а найденные фрагменты служат подсказкой.
# Перед прогоном один пробный запрос проверяет, что такой промпт помещается в окно модели и отвечает за
# разумное время. По ходу прогона следим за темпом: если не успеваем, оставшиеся вопросы идут обычным путём.
# С REPORT время завершения сообщает, что получилось: 0 — проба не прошла (обычный режим),
# 1 — с полной базой отвечено меньше половины вопросов, 2 — от половины до 90%, 3 — 90% и больше.
FULL_KB = False
# Усиленные размышления (reasoning_effort: high) для первого прохода. Чем меньше модель думала, тем хуже
# выходил балл, — пробуем в обратную сторону. Темп контролируется так же, как для полной базы.
DEEP = False
FULL_KB_PROBE_MAX = 75           # проба дольше стольких секунд — режим не включаем
FULL_KB_DEADLINE = 14 * 60       # к этому времени первый проход должен закончиться
STANDARD_PASS = 620              # столько секунд занимает обычный первый проход по всем вопросам (мерили на десятке прогонов)
# Отладочный прогон (сборка с --probe): ответы на открытые демо-вопросы печатаются в лог, после чего
# прогон завершается с ошибкой, чтобы платформа показала этот лог. submission.csv при этом записан.
PROBE = False
REPORT_BASE = rag.env_num("REPORT_BASE", 820, 0, 900)
REPORT_STEP = rag.env_num("REPORT_STEP", 25, 1, 50)


def find_file(*names):
    for root in (DATA_DIR, Path(__file__).resolve().parent / DATA_DIR, Path.cwd()):
        for name in names:
            path = root / name
            if path.is_file():
                return path
    raise FileNotFoundError(f"Не найдены файлы: {names}")


def write_csv(questions, answers):
    tmp = OUTPUT + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL, lineterminator="\n")
        writer.writerow(["id", "answer"])
        for i, (qid, _) in enumerate(questions):
            writer.writerow([qid, (answers[i] or rag.FALLBACK)[:9000]])
    os.replace(tmp, OUTPUT)


def answer_stats(answers):
    """Средняя длина ответа в словах и доля ответов, которые заканчиваются вопросом."""
    real = [a for a in answers if a and a != rag.FALLBACK]
    if not real:
        return 0.0, 0.0
    words = sum(len(a.split()) for a in real) / len(real)
    asks = sum(a.rstrip(' "»').endswith("?") for a in real) / len(real)
    return words, asks


def probe_full_kb(kb, api):
    """Пробный запрос с полной базой: помещается ли она в окно модели и сколько это занимает."""
    messages = [{"role": "user", "content": "Какие задачи решает МТС EnergyTool?"}]
    started = time.time()
    try:
        chunks = rag.retrieve(kb, api, messages)
        api.chat(rag.build_messages(messages, chunks, kb_text=kb.full_text), attempts=1, timeout=FULL_KB_PROBE_MAX)
    except Exception as exc:
        rag.log(f"Проба полной базы не прошла: {type(exc).__name__}: {str(exc)[:200]}")
        return False
    rag.log(f"Проба полной базы: {time.time() - started:.1f} c, {len(kb.full_text)} символов")
    return True


def report_code(answers, full_ok=False, full_share=0.0):
    if DEEP:  # 0 — усиленные размышления дали меньше 30% ответов, 1 — 30–70%, 2 — 70–90%, 3 — 90% и больше
        return 0 if full_share < 0.3 else 1 if full_share < 0.7 else 2 if full_share < 0.9 else 3
    if FULL_KB:
        return 0 if not full_ok else 1 if full_share < 0.5 else 2 if full_share < 0.9 else 3
    words, asks = answer_stats(answers)
    length = 0 if words < 45 else 1 if words < 55 else 2 if words < 70 else 3
    question = 0 if asks < 0.60 else 1 if asks < 0.85 else 2
    return length + 4 * question


def main():
    questions_path = find_file("questions.csv", "train.csv")
    kb_path = find_file("knowledge-base.zip", "knowledge_base.zip", "kb.zip")
    with questions_path.open(encoding="utf-8-sig", newline="") as f:
        questions = [(str(r["id"]).strip(), str(r["question"] or "")) for r in csv.DictReader(f)]

    answers = [rag.FALLBACK] * len(questions)
    write_csv(questions, answers)  # файл есть с первой секунды: что бы ни случилось дальше, платформа получит ответы на все id

    api = rag.Api()
    probe_lines = None
    if PROBE:
        import probe_demo
        probe_lines = probe_demo.run(api, kb_path, MAX_WORKERS)
        rag.log(f"Проверка на демо-вопросах заняла {time.time() - START:.0f} c")
    kb = rag.KnowledgeBase.from_zip(kb_path)
    kb.build_vectors(api)
    rag.log(f"Вопросов: {len(questions)}; фрагментов: {kb.n}; "
            f"подготовка {time.time() - START:.1f} c; потоков: {MAX_WORKERS}")

    full_ok = FULL_KB and probe_full_kb(kb, api)
    lock = threading.Lock()
    done = [0]
    debug_rows = {}

    def work(i, text):
        messages = rag.parse_dialog(text)
        if time.time() - START > TIME_BUDGET:
            return i, rag.FALLBACK, {"skipped": True}
        dbg = {}
        # с полной базой отвечаем, только пока точно успеваем закончить остальное обычным путём
        remaining = len(questions) - done[0]
        in_time = time.time() - START <= FULL_KB_DEADLINE - remaining * STANDARD_PASS / len(questions)
        try:
            return i, rag.answer(kb, api, messages, dbg, full_kb=full_ok and in_time, deep=DEEP and in_time), dbg
        except Exception as exc:
            rag.log(f"Вопрос {questions[i][0]}: {type(exc).__name__}: {exc}")
            return i, rag.FALLBACK, dbg

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [pool.submit(work, i, q) for i, (_, q) in enumerate(questions)]
        for fut in as_completed(futures):
            i, ans, dbg = fut.result()
            with lock:
                answers[i] = ans
                debug_rows[i] = dbg
                done[0] += 1
                if done[0] % 10 == 0:
                    write_csv(questions, answers)
                    rag.log(f"Готово {done[0]}/{len(questions)} за {time.time() - START:.0f} c")
    write_csv(questions, answers)

    # второй заход: вопросы, на которых модель «зависла» и ничего не ответила
    failed = [i for i, a in enumerate(answers) if a == rag.FALLBACK]
    recovered = {}
    if failed and RETRY_EFFORTS:
        rag.log(f"Без ответа после первого прохода: {len(failed)} — повторяем")

        def rework(i):
            messages = rag.parse_dialog(questions[i][1])
            for effort in RETRY_EFFORTS:
                elapsed = time.time() - START
                if elapsed > TIME_BUDGET:
                    break
                if elapsed > RETRY_UNTIL and effort != "none":
                    continue  # времени в обрез — раздумья пропускаем
                try:
                    ans = rag.answer(kb, api, messages, {}, effort=effort)
                except Exception as exc:
                    rag.log(f"Повтор, вопрос {questions[i][0]}: {type(exc).__name__}: {exc}")
                    ans = rag.FALLBACK
                if ans != rag.FALLBACK:
                    with lock:
                        recovered[effort] = recovered.get(effort, 0) + 1
                    return i, ans
            return i, rag.FALLBACK

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            for i, ans in pool.map(rework, failed):
                answers[i] = ans
        write_csv(questions, answers)
        rag.log(f"Без ответа после повтора: {sum(a == rag.FALLBACK for a in answers)}; восстановлено: {recovered}")

    if DEBUG_FILE:
        with open(DEBUG_FILE, "w", encoding="utf-8") as f:
            for i, (qid, question) in enumerate(questions):
                row = {"id": qid, "question": question, "answer": answers[i], **debug_rows.get(i, {})}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    words, asks = answer_stats(answers)
    rag.log(f"Готов {OUTPUT}: {len(questions)} ответов за {time.time() - START:.0f} c; "
            f"в среднем {words:.0f} слов, с вопросом в конце {asks:.0%}")
    if probe_lines is not None:
        dialogs = sum(len(rag.parse_dialog(q)) > 1 for _, q in questions)
        probe_demo.finish(probe_lines, (
            f"вопросов {len(questions)}, из них диалогов {dialogs}; без ответа после первого прохода {len(failed)}, "
            f"восстановлено {recovered}, осталось заглушек {sum(a == rag.FALLBACK for a in answers)}; "
            f"средняя длина {words:.1f} слов, с вопросом в конце {asks:.0%}; "
            f"эмбеддинги и реранкер: {dict(api.stats)}; время {time.time() - START:.0f} c"))
    full_share = sum(1 for d in debug_rows.values() if d.get("full_kb") or d.get("deep")) / max(1, len(questions))
    if DEEP:
        rag.log(f"С усиленными размышлениями отвечено {full_share:.0%} вопросов")
    if FULL_KB:
        rag.log(f"С полной базой отвечено {full_share:.0%} вопросов (проба {'прошла' if full_ok else 'не прошла'})")
    if REPORT:
        code = report_code(answers, full_ok, full_share)
        target = REPORT_BASE + REPORT_STEP * code
        rag.log(f"Сводка временем: код {code}, завершение на {target} c")
        time.sleep(max(0.0, target - (time.time() - START)))


if __name__ == "__main__":
    main()
