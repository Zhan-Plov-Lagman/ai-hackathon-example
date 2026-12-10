"""Промпт и постобработка ответа модели (app/tutor.py). Модель не нужна."""

import pytest

import app.tutor as tutor
from app.tutor import TutorAnswer, clean_text, parse_answer, remove_leaks, user_message

ROW = {"language": "ru", "subject": "math", "task": "Найдите 15% от 240.",
       "correct_answer": "36", "student_answer": "3600"}


# ---------------------------------------------------------------- parse_answer

def test_parse_answer_with_garbage_around():
    raw = ('Конечно! Вот ответ:\n{"diagnosis": " Забыл разделить на 100 ", '
           '"hint_steps": ["Процент — сотая часть", "  ", "Умножь на долю"], '
           '"check_question": "Сколько будет 10% от 50?"}\nНадеюсь, помог.')
    ans = parse_answer(raw)
    assert ans is not None
    assert ans.diagnosis == "Забыл разделить на 100"
    assert ans.hint_steps == ["Процент — сотая часть", "Умножь на долю"]  # пустой шаг выкинут
    assert ans.check_question == "Сколько будет 10% от 50?"


def test_parse_answer_hint_steps_as_string():
    ans = parse_answer('{"diagnosis": "d", "hint_steps": "один шаг", "check_question": "q"}')
    assert ans is not None and ans.hint_steps == ["один шаг"]


@pytest.mark.parametrize("raw", [
    "",
    "просто текст без JSON",
    '{"diagnosis": "d", "hint_steps": [',          # оборванный JSON
    '{"hint_steps": ["a"], "check_question": "q"}',  # нет diagnosis
    '{"diagnosis": 5, "hint_steps": ["a"]}',         # diagnosis не строка
])
def test_parse_answer_garbage_is_none(raw):
    assert parse_answer(raw) is None


# ---------------------------------------------------------------- clean_text

def test_clean_text_removes_cjk():
    ans = clean_text(TutorAnswer("Дели结果 на 2", ["Дели结果 на 2"], "Сколько结果?"))
    assert ans.diagnosis == "Дели на 2"
    assert ans.hint_steps == ["Дели на 2"]
    assert ans.check_question == "Сколько?"


def test_clean_text_drops_empty_hints():
    ans = clean_text(TutorAnswer("d", ["结果", "  ", "Шаг"], "q"))
    assert ans.hint_steps == ["Шаг"]


def test_clean_text_keeps_kazakh():
    text = "Санды 100-ге бөлуді ұмыттың: ә, ғ, қ, ң, ө, ұ, ү, һ, і"
    assert clean_text(TutorAnswer(text, [text], text)).diagnosis == text


# ---------------------------------------------------------------- remove_leaks

def test_remove_leaks_drops_only_leaking_hint():
    ans = TutorAnswer("Ты забыл разделить на 100.",
                      ["Процент — сотая часть", "Должно получиться 36", "Умножь 240 на 0,15"],
                      "Сколько будет 10% от 50?")
    out = remove_leaks(ans, ROW)
    assert out.hint_steps == ["Процент — сотая часть", "Умножь 240 на 0,15"]
    assert out.diagnosis == ans.diagnosis
    assert out.check_question == ans.check_question


def test_remove_leaks_clears_leaking_diagnosis_and_question():
    out = remove_leaks(TutorAnswer("Верный ответ 36.", ["Шаг"], "Это 36?"), ROW)
    assert out.diagnosis == "" and out.check_question == ""
    assert out.hint_steps == ["Шаг"]


def test_remove_leaks_keeps_everything_when_student_is_right():
    row = dict(ROW, student_answer="36")
    ans = TutorAnswer("Верно, 36.", ["36 — это 15% от 240"], "q")
    assert remove_leaks(ans, row) == ans


# ---------------------------------------------------------------- user_message

def test_user_message_has_analysis(monkeypatch):
    monkeypatch.setattr(tutor, "ERROR_CALC", True)
    msg = user_message(ROW)
    assert "Анализ:" in msg
    assert "в 100 раз больше" in msg


def test_user_message_fields(monkeypatch):
    monkeypatch.setattr(tutor, "ERROR_CALC", True)
    msg = user_message(ROW)
    for part in ("Язык: ru", "Предмет: math", "Задача: Найдите 15% от 240.",
                 "Верный ответ: 36", "Ответ ученика: 3600"):
        assert part in msg


def test_user_message_no_analysis_for_non_numeric(monkeypatch):
    monkeypatch.setattr(tutor, "ERROR_CALC", True)
    row = dict(ROW, correct_answer="(−4; 28)", student_answer="(28; +∞)")
    assert "Анализ:" not in user_message(row)


def test_user_message_without_error_calc(monkeypatch):
    monkeypatch.setattr(tutor, "ERROR_CALC", False)
    assert "Анализ:" not in user_message(ROW)
