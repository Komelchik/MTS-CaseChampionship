"""Собирает ZIP-сабмит из submission/ с заменой флагов.

python tools/build_variant.py NAME ["energy_rag.py:FINAL_K = 10=>FINAL_K = 8" ...] [--probe]
Каждая замена обязана сработать ровно один раз.
--probe добавляет отладочный модуль tools/probe_demo.py с демо-вопросами из data/ и включает PROBE.
"""

import csv
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["solution.py", "energy_rag.py", "requirements.txt"]


def probe_module() -> str:
    def rows(name):
        with (ROOT / "data" / name).open(encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    golden = {r["id"]: r["answer"] for r in rows("demo_output.csv")}
    demo = [{"id": r["id"], "question": r["question"], "golden": golden[r["id"]]} for r in rows("demo_questions.csv")]
    template = (ROOT / "tools" / "probe_demo.py").read_text(encoding="utf-8")
    if template.count("__DEMO__") != 1 or "'''" in json.dumps(demo, ensure_ascii=False):
        raise SystemExit("Не удалось подставить демо-данные в probe_demo.py")
    return template.replace("__DEMO__", json.dumps(demo, ensure_ascii=False))


def main():
    args = sys.argv[1:]
    probe = "--probe" in args
    name, rules = args[0], [a for a in args[1:] if a != "--probe"]
    if probe:
        rules.append("solution.py:PROBE = False=>PROBE = True")
    texts = {f: (ROOT / "submission" / f).read_text(encoding="utf-8") for f in FILES}
    for rule in rules:
        target, change = rule.split(":", 1)
        old, new = change.split("=>", 1)
        if texts[target].count(old) != 1:
            raise SystemExit(f"Замена не найдена или неоднозначна: {rule}")
        texts[target] = texts[target].replace(old, new)
    if probe:
        texts["probe_demo.py"] = probe_module()
    out = ROOT / f"energytool_submission_{name}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f, text in texts.items():
            z.writestr(f, text)
    print(out.name, out.stat().st_size)


if __name__ == "__main__":
    main()
