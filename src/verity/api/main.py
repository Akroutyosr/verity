from fastapi import FastAPI
from pydantic import BaseModel

from verity.agent.runner import run_question

app = FastAPI(title="Verity")


class AskRequest(BaseModel):
    question: str
    thread_id: str = "default"


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    state = run_question(request.question, request.thread_id)
    return {
        "answer": state.get("answer", ""),
        "sql": state.get("sql"),
        "rows": state.get("result") or [],
    }
