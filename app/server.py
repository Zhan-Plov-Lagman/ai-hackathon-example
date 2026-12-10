"""HTTP-сервис репетитора: POST /tutor.

Запуск: uvicorn app.server:app --host 0.0.0.0 --port 8000
"""

import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from app.error_calc import analyze
from app.leak import leaks_answer
from app.tutor import Tutor

app = FastAPI(title="AI Tutor")
tutor = Tutor()


class TutorRequest(BaseModel):
    id: str | int | None = None
    subject: str
    language: str
    task: str
    correct_answer: str
    student_answer: str


@app.get("/health")
def health():
    return {"status": "ok"}


# ------------------------------------------------------------ демо-страница
# Офлайн-страница для живого демо: http://localhost:8000/ . Контракт /tutor не трогает.

DEMO_HTML = Path(__file__).parent / "static" / "index.html"


@app.get("/", response_class=HTMLResponse)
def demo_page():
    return DEMO_HTML.read_text(encoding="utf-8")


@app.post("/demo")
def demo(req: TutorRequest):
    row = req.model_dump()
    t0 = time.perf_counter()
    parsed, _ = tutor.answer(row)
    latency = time.perf_counter() - t0
    result = parsed.to_dict() if parsed else {"diagnosis": "", "hint_steps": [], "check_question": ""}
    text = " ".join([result["diagnosis"], *result["hint_steps"], result["check_question"]])
    return {
        "answer": result,
        "analysis": analyze(row["task"], row["correct_answer"], row["student_answer"]),
        "latency_s": round(latency, 2),
        "leak": leaks_answer(text, row["correct_answer"], row["task"]),
    }


@app.post("/tutor")
def answer(req: TutorRequest):
    parsed, _ = tutor.answer(req.model_dump())
    if parsed is None:
        # формат сломан: возвращаем пустой ответ, проверка засчитает 0
        return {"diagnosis": "", "hint_steps": [], "check_question": ""}
    return parsed.to_dict()
