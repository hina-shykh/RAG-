#!/usr/bin/env python3
"""
FastAPI backend for the Employee Progress RAG
=============================================
Wraps `RAGApp` from rag_app_langchain.py (nothing in that file needs to change).

Endpoints
---------
    GET  /health      -> is the API up, how many employees are indexed, which models are used
    GET  /employees   -> every employee with exact ticket numbers (used by the dashboard, no LLM call)
                         optional: ?department=ENG  (or Engineering / Marketing / HR ...)
    POST /ask         -> {"question": "...", "session_id": "abc"}  ->  {"answer": "..."}

Run
---
    uvicorn api:app --port 8000          (do not use --reload: it would reload the AI model every time)
    or: python api.py

Interactive docs: http://localhost:8000/docs

Notes
-----
- The RAG app is created ONCE at startup (loads the Hugging Face model, opens Chroma).
- The retriever remembers the last employee for follow-ups ("how many are overdue for her?").
  To keep different users apart, we store that memory per `session_id` and ask one question at a time (lock).
- Same .env as before: OPENAI_API_KEY, HF_TOKEN.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Callable, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag_app_langchain import EMBED_MODEL, LLM_MODEL, RAGApp

log = logging.getLogger("rag_api")
MAX_SESSIONS = 1000


# --------------------------------------------------------------------------- #
# Request / response models
# --------------------------------------------------------------------------- #
class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, examples=["How is Haris Rizvi doing?"])
    session_id: str = Field("default", max_length=64, description="Any string that identifies one chat")


class AskResponse(BaseModel):
    answer: str
    session_id: str
    elapsed_ms: int


class Employee(BaseModel):
    employee_id: str
    employee_name: str
    department_id: str
    department: str
    role: str
    manager: str
    total: int
    done: int
    in_progress: int
    in_review: int
    to_do: int
    remaining: int
    overdue: int
    completion_percent: float
    sp_total: int
    sp_done: int


class Health(BaseModel):
    status: str
    employees: int
    llm_model: str
    embedding_model: str


# --------------------------------------------------------------------------- #
# App factory (the factory makes it easy to test with fake models)
# --------------------------------------------------------------------------- #
def create_app(rag_factory: Optional[Callable[[], RAGApp]] = None) -> FastAPI:
    factory = rag_factory or RAGApp

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        log.info("Starting RAG app (loading model, opening index) ...")
        app.state.rag = factory()
        app.state.lock = threading.Lock()
        app.state.sessions = {}          # session_id -> last employees (for follow-up questions)
        log.info("RAG app ready.")
        yield

    app = FastAPI(
        title="Employee Progress RAG API",
        description="Ask questions about employee ticket progress (Chroma + Hugging Face + OpenAI).",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=Health, tags=["system"])
    def health(request: Request):
        rag = request.app.state.rag
        return Health(status="ok", employees=len(rag.retriever.people),
                      llm_model=LLM_MODEL, embedding_model=EMBED_MODEL)

    @app.get("/employees", response_model=list[Employee], tags=["data"])
    def employees(request: Request, department: Optional[str] = None):
        people = request.app.state.rag.retriever.people
        if department:
            d = department.strip().lower()
            people = [p for p in people if d in (p["department_id"].lower(), p["department"].lower())]
        return sorted(people, key=lambda p: (p["department"], p["employee_name"]))

    @app.post("/ask", response_model=AskResponse, tags=["rag"])
    def ask(body: AskRequest, request: Request):
        st = request.app.state
        t0 = time.perf_counter()
        with st.lock:  # the retriever keeps follow-up memory, so we handle one question at a time
            st.rag.retriever.last_employees = st.sessions.get(body.session_id, [])
            try:
                answer = st.rag.ask(body.question)
            except Exception:  # noqa: BLE001
                log.exception("ask() failed")
                raise HTTPException(status_code=500, detail="Something went wrong while answering. Check the API logs.")
            st.sessions[body.session_id] = st.rag.retriever.last_employees
            if len(st.sessions) > MAX_SESSIONS:          # keep memory small
                st.sessions.pop(next(iter(st.sessions)))
        return AskResponse(answer=answer, session_id=body.session_id,
                           elapsed_ms=int((time.perf_counter() - t0) * 1000))

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host=os.getenv("API_HOST", "127.0.0.1"), port=int(os.getenv("API_PORT", "8000")))
