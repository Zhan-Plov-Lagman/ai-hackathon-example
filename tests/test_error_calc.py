"""Калькулятор ошибок (app/error_calc.py).

Главное свойство: строка «Анализ» попадает в промпт модели, поэтому она
НИКОГДА не должна содержать верный ответ. Проверяем это на каждой строке
открытых данных и синтетики — той же функцией leaks_answer, что и у жюри.
"""

import csv
from pathlib import Path

import pytest

from app.error_calc import analyze
from app.leak import leaks_answer

ROOT = Path(__file__).resolve().parent.parent
DATA_FILES = ["data/train.csv", "data/check.csv", "data/extra/synthetic.csv"]


def _rows(rel_path):
    with (ROOT / rel_path).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("rel_path", DATA_FILES)
def test_analysis_never_leaks_answer(rel_path):
    rows = _rows(rel_path)
    assert rows, f"{rel_path} пустой"
    leaked = []
    for row in rows:
        note = analyze(row["task"], row["correct_answer"], row["student_answer"])
        if leaks_answer(note, row["correct_answer"], row["task"]):
            leaked.append((row.get("id"), note))
    assert not leaked, f"строка «Анализ» раскрывает ответ в {len(leaked)} строках: {leaked[:5]}"


def test_hundred_times_bigger():
    assert "в 100 раз больше" in analyze("x", "36", "3600")


@pytest.mark.parametrize("student", ["−5", "-5"])
def test_opposite_sign(student):
    assert "знаком" in analyze("x", "5", student)


@pytest.mark.parametrize("correct, student", [("36", "36"), ("2,5", "2.5"), ("1/2", "0,5")])
def test_same_answer(correct, student):
    assert "совпадает" in analyze("x", correct, student)


def test_bitstrings_are_not_numbers():
    assert analyze("x", "10011100", "10011011") == ""


@pytest.mark.parametrize("correct, student", [("(−4; 28)", "(28; +∞)"), ("abc", "def"), ("36", "не знаю")])
def test_non_numeric_gives_empty(correct, student):
    assert analyze("x", correct, student) == ""
