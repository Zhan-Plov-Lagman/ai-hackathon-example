"""Калькулятор ошибок: численная связь ответа ученика с верным ответом.

Модель 0.8B плохо считает сама, поэтому арифметику делает код: он находит,
как ответ ученика получается из верного (в 100 раз больше, другой знак,
обратная величина, округление, число из условия...), и пишет это одной
строкой в промпт. Строка НИКОГДА не содержит сам верный ответ — только
отношение, поэтому утечку она не создаёт.

Используется и при обучении (train/build_dataset.py через app.tutor), и в
сервисе — формат промпта совпадает.
"""

from __future__ import annotations

from fractions import Fraction

from app.leak import _as_number, _numbers_in, is_same_answer, leaks_answer


def _pow10(r: Fraction) -> int | None:
    """k, если r == 10**k (k != 0), иначе None."""
    for k in range(1, 7):
        if r == 10 ** k:
            return k
        if r == Fraction(1, 10 ** k):
            return -k
    return None


def _is_bitstring(t: str) -> bool:
    t = str(t).strip()
    return len(t) >= 4 and set(t) <= {"0", "1"}


def _times(n: int) -> str:
    """«в 2 раза», «в 5 раз»."""
    return f"в {n} раза" if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else f"в {n} раз"


def _fmt(x: Fraction) -> str:
    if x.denominator == 1:
        return str(x.numerator)
    return f"{float(x):.4g}".replace(".", ",")


def analyze(task: str, correct: str, student: str) -> str:
    """Короткая подсказка-анализ на русском; пустая строка, если сказать нечего."""
    if is_same_answer(student, correct):
        return "ответ ученика совпадает с верным"
    if _is_bitstring(correct) or _is_bitstring(student):
        return ""  # двоичные коды — не числа, отношение бессмысленно
    c, s = _as_number(correct), _as_number(student)
    if c is None or s is None:
        return ""
    if c == 0 or s == 0:
        return "ответ ученика равен нулю" if s == 0 else ""

    notes = []
    r = s / c
    big = abs(s) > abs(c)
    k = _pow10(abs(r))
    if r == -1:
        notes.append("ответ ученика отличается от верного только знаком")
    elif k is not None:
        notes.append(f"ответ ученика {_times(10 ** abs(k))} {'больше' if k > 0 else 'меньше'} верного"
                     + (" и с другим знаком" if r < 0 else "")
                     + " (ошибка в единицах, процентах или порядке)")
    elif s == 1 / c:
        notes.append("ответ ученика — обратная величина к верному (перевёрнута дробь или формула)")
    elif (abs(r).denominator == 1 and 2 <= abs(r) <= 12) or (abs(r).numerator == 1 and 2 <= abs(r).denominator <= 12):
        n = abs(r).numerator if big else abs(r).denominator
        notes.append(f"ответ ученика ровно {_times(n)} {'больше' if big else 'меньше'} верного"
                     + (" и с другим знаком" if r < 0 else ""))
    elif abs(r - 1) < Fraction(1, 50):
        notes.append("ответ ученика очень близок к верному (ошибка округления или точности)")
    else:
        if r < 0:
            notes.append("у ответа ученика другой знак")
        f = float(abs(r)) if big else 1 / float(abs(r))
        if f < 1.2:
            notes.append(f"ответ ученика немного {'больше' if big else 'меньше'} верного")
        else:
            f1 = round(f, 1)
            times = _times(round(f)) if f >= 10 or f1 == int(f1) else f"в {f1:.1f} раза".replace(".", ",")
            notes.append(f"ответ ученика примерно {times} {'больше' if big else 'меньше'} верного")

    task_nums = set(_numbers_in(task))
    if s in task_nums:
        notes.append("ученик взял число прямо из условия")
    else:
        d = abs(s - c)
        if d in task_nums and d != 0:
            notes.append(f"разница с верным равна числу {_fmt(d)} из условия")
    # ни одна заметка не должна содержать верный ответ (например «в 2 раза» при ответе 2)
    notes = [n for n in notes if not leaks_answer(n, correct, task)]
    return "; ".join(notes)
