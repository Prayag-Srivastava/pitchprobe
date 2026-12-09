"""
PitchProbe AI service: FastAPI wrapper around the LangGraph analysis graph.

Run:  uvicorn api.main:app --host 0.0.0.0 --port 8000   (from ai-service/)

Endpoints (all JSON; streaming ones are Server-Sent Events, one JSON event per `data:` line):
  GET  /health
  POST /threads/{thread_id}/runs            start analysis       -> SSE
  POST /threads/{thread_id}/resume          approval decision    -> SSE
  GET  /threads/{thread_id}                 status / interrupt / report
  POST /threads/{thread_id}/chat            Q&A over the report  -> SSE
  GET  /threads/{thread_id}/chat            chat history
  POST /documents                           upload pitch-deck PDF into Chroma
  GET  /documents                           list deck names
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import Any, Iterator, Literal, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel, Field
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from . import graph_factory
from .chat import chat_history, get_chat_graph, stream_chat
from .settings import settings
from .streaming import ThreadBusy, describe_state, stream_run

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("pitchprobe.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Open the checkpointer at boot so DB problems fail fast; the graph itself stays lazy.
    await run_in_threadpool(graph_factory.get_checkpointer)
    yield
    graph_factory.close()


app = FastAPI(title="PitchProbe AI Service", version="0.1.0", lifespan=lifespan)


def require_internal_key(x_internal_key: Optional[str] = Header(default=None)) -> None:
    if settings.internal_api_key and x_internal_key != settings.internal_api_key:
        raise HTTPException(status_code=401, detail="invalid internal key")


auth = [Depends(require_internal_key)]


# ---------- schemas ----------

class StartRun(BaseModel):
    startup_name: str = Field(min_length=1, max_length=100)
    user_id: Optional[str] = None  # forwarded for long-term memory / tracing metadata


class ResumeRun(BaseModel):
    action: Literal["approve", "instructions", "edit", "reject"] = "approve"
    instructions: Optional[str] = Field(default=None, max_length=4000)
    edits: Optional[dict[str, dict[str, Any]]] = None


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)


# ---------- helpers ----------

def sse(events: Iterator[dict]) -> StreamingResponse:
    async def gen():
        async for event in iterate_in_threadpool(events):
            yield f"event: {event['type']}\ndata: {json.dumps(event, default=str)}\n\n"

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _guarded(events: Iterator[dict]) -> Iterator[dict]:
    try:
        yield from events
    except ThreadBusy as exc:
        yield {"type": "error", "message": f"thread {exc} is already running"}


# ---------- routes ----------

@app.get("/health")
def health() -> dict:
    return {"ok": True, "graph_loaded": graph_factory.layout() is not None, "layout": graph_factory.layout(),
            "checkpointer": "postgres" if settings.database_url else "sqlite"}


@app.post("/threads/{thread_id}/runs", dependencies=auth)
async def start_run(thread_id: str, body: StartRun):
    graph = await run_in_threadpool(graph_factory.get_graph)
    existing = await run_in_threadpool(describe_state, graph, thread_id)
    if existing["status"] != "not_found":
        raise HTTPException(409, f"thread already exists with status {existing['status']}")
    return sse(_guarded(stream_run(graph, thread_id, {"startup_name": body.startup_name.strip()})))


@app.post("/threads/{thread_id}/resume", dependencies=auth)
async def resume_run(thread_id: str, body: ResumeRun):
    graph = await run_in_threadpool(graph_factory.get_graph)
    state = await run_in_threadpool(describe_state, graph, thread_id)
    if state["status"] != "awaiting_approval":
        raise HTTPException(409, f"thread is not awaiting approval (status={state['status']})")
    try:
        value = graph_factory.to_resume_value(body.action, body.instructions, body.edits)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return sse(_guarded(stream_run(graph, thread_id, Command(resume=value))))


@app.get("/threads/{thread_id}", dependencies=auth)
async def get_thread(thread_id: str):
    graph = await run_in_threadpool(graph_factory.get_graph)
    state = await run_in_threadpool(describe_state, graph, thread_id)
    if state["status"] == "not_found":
        raise HTTPException(404, "thread not found")
    return state


@app.post("/threads/{thread_id}/chat", dependencies=auth)
async def chat(thread_id: str, body: ChatIn):
    graph = await run_in_threadpool(graph_factory.get_graph)
    state = await run_in_threadpool(describe_state, graph, thread_id)
    if state["status"] != "completed":
        raise HTTPException(409, f"chat is available once the analysis completes (status={state['status']})")
    report = state.get("final_summary") or json.dumps(state.get("final_report"), indent=2)
    chat_graph = get_chat_graph(graph_factory.get_checkpointer())
    return sse(stream_chat(chat_graph, thread_id, body.message, report))


@app.get("/threads/{thread_id}/chat", dependencies=auth)
async def get_chat(thread_id: str):
    chat_graph = get_chat_graph(graph_factory.get_checkpointer())
    return {"messages": await run_in_threadpool(chat_history, chat_graph, thread_id)}


@app.post("/documents", dependencies=auth)
async def upload_document(file: UploadFile = File(...), document_name: str = Form(..., min_length=1, max_length=200)):
    if file.content_type not in ("application/pdf", "application/octet-stream"):
        raise HTTPException(415, "only PDF uploads are supported")
    data = await file.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"file larger than {settings.max_upload_mb} MB")
    if not data.startswith(b"%PDF"):
        raise HTTPException(415, "file is not a PDF")
    from .ingest import ingest_pdf

    try:
        return await run_in_threadpool(ingest_pdf, data, document_name.strip())
    except ValueError as exc:
        raise HTTPException(422, str(exc))


@app.get("/documents", dependencies=auth)
async def documents():
    from .ingest import list_documents

    return {"documents": await run_in_threadpool(list_documents)}
