"""Раскладывает балл лидерборда на победы, поражения и ничьи.

python tools/decode_score.py 60.201 [N]

По техрегламенту: судья сравнивает ответ команды с ответом baseline в двух раундах по шкале
0 / 0,25 / 0,5 / 0,75 / 1; балл вопроса — среднее двух раундов (кратно 0,125).
MatchRate = средний балл вопроса, WinRate = W / (W + L) без ничьих,
Score = 0,7 · MatchRate + 0,3 · WinRate. В публичной части 45 вопросов (подобрано по баллам).
"""

import sys

TOL = 0.0000056  # балл показан с точностью до 0,001 процента


def decode(score: float, n: int = 45):
    """Все (MatchRate, W, L, T), согласованные с баллом score (в процентах)."""
    s = score / 100.0
    found = []
    for wins in range(n + 1):
        for losses in range(n - wins + 1):
            win_rate = 0.5 if wins + losses == 0 else wins / (wins + losses)
            eighths = (s - 0.3 * win_rate) / 0.7 * 8 * n   # сумма баллов вопросов в восьмых
            k = round(eighths)
            if abs(eighths - k) > TOL * 8 * n / 0.7:
                continue
            ties = n - wins - losses
            # победа — от 5 до 8 восьмых, ничья — 4, поражение — от 0 до 3
            if 5 * wins + 4 * ties <= k <= 8 * wins + 4 * ties + 3 * losses:
                found.append((k / (8 * n), wins, losses, ties))
    return found


def main():
    score = float(sys.argv[1].replace(",", "."))
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 45
    rows = decode(score, n)
    if not rows:
        print(f"Балл {score} не раскладывается при N = {n}")
        return
    for match, wins, losses, ties in rows:
        print(f"MatchRate {match:.4f}  WinRate {wins}/{wins + losses}  W{wins} L{losses} T{ties}")


if __name__ == "__main__":
    main()
