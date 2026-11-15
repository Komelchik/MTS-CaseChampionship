"""Собирает архив финальной сдачи: исходники, документация и презентация в PDF.

python tools/pack_final.py
Кладёт ../energytool_final.zip. Данные кейса, ключи, .env и рабочие архивы сабмитов не попадают внутрь.
Презентацию ищет в ../presentation.pdf — без неё архив не собирается.
"""

import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PDF = ROOT.parent / "presentation.pdf"
OUT = ROOT.parent / "energytool_final.zip"
KEEP = {"app", "submission", "tools", "README.md", "Dockerfile", "compose.yaml", ".dockerignore",
        ".env.example", ".gitignore", "requirements.txt"}
SKIP_DIRS = {".venv", "data", "storage", "__pycache__", ".git"}
SECRET = re.compile(r"(sk-[A-Za-z0-9]{16,}|api[_-]?key\s*=\s*['\"][A-Za-z0-9]{16,})", re.I)


def main():
    if not PDF.is_file():
        sys.exit(f"Нет презентации: положите PDF сюда — {PDF}")
    files = [p for p in sorted(ROOT.rglob("*")) if p.is_file()
             and p.relative_to(ROOT).parts[0] in KEEP
             and not SKIP_DIRS & set(p.relative_to(ROOT).parts)
             and p.suffix not in (".zip", ".pyc", ".sqlite3") and p.name != ".env"]
    leaks = [str(p) for p in files if SECRET.search(p.read_text(encoding="utf-8", errors="ignore"))]
    if leaks:
        sys.exit(f"Похоже на ключ API в файлах: {leaks}")
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(PDF, "presentation.pdf")
        for p in files:
            z.write(p, "energytool/" + p.relative_to(ROOT).as_posix())
    print(f"{OUT.name}: {len(files)} файлов + presentation.pdf, {OUT.stat().st_size // 1024} КБ")


if __name__ == "__main__":
    main()
