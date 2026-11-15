"""Сквозная проверка сценария веб-чата через API: смена темы, предложение заявки, сбор контактов.

python tools/scenario_test.py [http://127.0.0.1:8000]
"""

import json
import sys

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
STEPS = [
    {"text": "Вырос счёт за электроэнергию"},
    {"text": "У нас склад, четвёртая ценовая категория"},
    {"text": "А солнечные панели на крышу склада имеют смысл?"},
    {"text": "да"},
    {"text": "Иван Петров, ООО Ромашка"},
    {"text": "А сколько стоит расчёт?"},
    {"text": "+7 900 123-45-67"},
    {"text": "Перезвоните мне"},
]


def turn(client, sid, body):
    done = None
    with client.stream("POST", f"{BASE}/api/sessions/{sid}/messages", json=body) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if line.startswith("data:"):
                ev = json.loads(line[5:])
                if ev["type"] == "done":
                    done = ev
    return done


def main():
    with httpx.Client(timeout=120) as client:
        sid = client.post(f"{BASE}/api/sessions").json()["id"]
        for step in STEPS:
            d = turn(client, sid, step)
            print(f"> {step['text']}")
            print(f"  BOT: {d['text'][:200]}")
            src = [s["path"][:60] for s in d["meta"].get("sources", [])[:2]]
            print(f"  lead={d.get('lead', {}).get('status')} actions={d.get('actions')} src={src}")
        leads = client.get(f"{BASE}/api/leads").json()
        mine = [l for l in leads if l["session_id"] == sid]
        print("LEAD:", json.dumps(mine[0] if mine else None, ensure_ascii=False)[:500])


if __name__ == "__main__":
    main()
