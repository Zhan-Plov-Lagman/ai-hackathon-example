"""Генератор синтетических задач (train/gen_synthetic.py)."""

import pytest

from app.leak import leaks_answer
from train.build_dataset import is_clean
from train.gen_synthetic import COLUMNS, TOPICS, make_rows


@pytest.fixture(scope="module")
def rows():
    return make_rows(5, seed=1)


def test_rows_generated(rows):
    # 5 на тему; редкие строки отбрасываются из-за утечки, но не все
    assert 0 < len(rows) <= 5 * len(TOPICS)


def test_all_columns(rows):
    for row in rows:
        assert set(COLUMNS) <= set(row), f"нет колонок: {set(COLUMNS) - set(row)}"


def test_languages(rows):
    langs = {row["language"] for row in rows}
    assert langs <= {"ru", "kk"}
    assert langs == {"ru", "kk"}, "должны быть оба языка"


def test_rows_pass_dataset_filter(rows):
    bad = [row["id"] for row in rows if not is_clean(row)]
    assert not bad, f"не проходят is_clean: {bad}"


def test_reference_does_not_leak(rows):
    for row in rows:
        if row["is_correct"] != "false":
            continue
        ref = " ".join([row["ref_diagnosis"], row["ref_hints"], row["ref_check"]])
        assert not leaks_answer(ref, row["correct_answer"], row["task"]), row["id"]


def test_deterministic():
    assert make_rows(2, seed=3) == make_rows(2, seed=3)
