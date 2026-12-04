"""
Minimal FastAPI wrapper around the CineSense Agent tool-calling loop (steps3_agent.py),
so the agent is reachable as an HTTP service instead of only a local script —
this is what actually gets containerized and deployed.
"""
from fastapi import FastAPI
from pydantic import BaseModel

from steps3_agent import run_agent

app = FastAPI(title="CineSense Agent API")


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    answer = run_agent(req.question)
    return AskResponse(answer=answer or "")
