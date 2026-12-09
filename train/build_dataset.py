"""Собирает пары (prompt, completion) для SFT в том же формате, что и инференс.

Промпт строится функцией app.tutor.build_messages — той же, что вызывает сервис,
поэтому модель учится ровно на том входе, который увидит в Docker-образе.
Few-shot при обучении не подставляется (FEWSHOT_K=0 в образе): дообученной
модели примеры не нужны, а короткий промпт ускоряет ответ.

Источники: data/train.csv и все CSV из data/extra/ (свои/синтетические данные
с теми же колонками, включая ref_diagnosis, ref_hints, ref_check).

Запуск для проверки: python -m train.build_dataset
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from app.leak import is_same_answer, leaks_answer
from app.tutor import build_messages, reference_json

ROOT = Path(__file__).resolve().parent.parent
REQUIRED = ("subject", "language", "task", "correct_answer", "student_answer",
            "ref_diagnosis", "ref_hints", "ref_check")


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_rows(include_extra: bool = True) -> list[dict]:
    rows = read_csv(ROOT / "data" / "train.csv")
    extra_dir = ROOT / "data" / "extra"
    if include_extra and extra_dir.is_dir():
        for path in sorted(extra_dir.glob("*.csv")):
            rows += read_csv(path)
    return rows


def is_clean(row: dict) -> bool:
    """Отбрасываем строки без эталона и эталоны, которые сами выдают ответ."""
    if any(not str(row.get(k, "")).strip() for k in REQUIRED):
        return False
    if row["language"] not in ("ru", "kk"):
        return False
    hints = [h for h in row["ref_hints"].split("|") if h.strip()]
    if not 1 <= len(hints) <= 4:
        return False
    if is_same_answer(row["student_answer"], row["correct_answer"]):
        return True
    text = " ".join([row["ref_diagnosis"], row["ref_hints"], row["ref_check"]])
    return not leaks_answer(text, row["correct_answer"], row["task"])


def to_example(row: dict) -> dict:
    return {
        "messages": build_messages(row, fewshot=[]),
        "completion": reference_json(row),
        "language": row["language"],
    }


def build(include_extra: bool = True) -> list[dict]:
    return [to_example(r) for r in load_rows(include_extra) if is_clean(r)]


def build_eval() -> list[dict]:
    return [to_example(r) for r in read_csv(ROOT / "data" / "check.csv") if is_clean(r)]


if __name__ == "__main__":
    train = build()
    total = len(load_rows())
    print(f"train: {len(train)} из {total} строк прошли фильтр; eval: {len(build_eval())}")
    print(json.dumps(train[0], ensure_ascii=False, indent=1))
