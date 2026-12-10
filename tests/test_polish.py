"""Чистка формы ответа (app.tutor.polish). Модель не нужна."""

from app.tutor import TutorAnswer, polish


def test_duplicate_hints_removed():
    ans = polish(TutorAnswer("Ты забыл разделить на 100.",
                             ["Процент — сотая часть", "Процент — сотая часть!", "Умножь на долю"], "q?"))
    assert ans.hint_steps == ["Процент — сотая часть", "Умножь на долю"]


def test_hint_repeating_diagnosis_removed():
    ans = polish(TutorAnswer("Ты забыл разделить на 100.",
                             ["Ты забыл разделить на 100", "Процент — сотая часть", "Умножь на долю"], "q?"))
    assert ans.hint_steps == ["Процент — сотая часть", "Умножь на долю"]


def test_at_most_four_hints():
    ans = polish(TutorAnswer("d", [f"шаг номер {i}" for i in "абвгде"], "q?"))
    assert len(ans.hint_steps) == 4


def test_never_below_two_hints():
    hints = ["Ты забыл разделить на 100", "Процент — сотая часть"]
    ans = polish(TutorAnswer("Ты забыл разделить на 100.", hints, "q?"))
    assert ans.hint_steps == hints  # иначе осталась бы одна подсказка — оставляем как было


def test_normal_answer_unchanged():
    a = TutorAnswer("Ты сложил числители и знаменатели.",
                    ["Складывают с общим знаменателем", "Найди общий знаменатель", "Сложи числители"],
                    "Сколько будет 1/2 + 1/2 твоим способом?")
    assert polish(a) == a
