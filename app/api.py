"""HTTP API and demo page. Run: uvicorn app.api:app"""
import ipaddress
import logging
import threading
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from . import config
from .limits import Limiter
from .schema import ServiceResponse
from .service import GroundedQA
from .text import clean

logging.basicConfig(level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
app = FastAPI(title="Grounded clinical document QA (synthetic data only)")
limiter = Limiter()
_slots = threading.BoundedSemaphore(config.MAX_CONCURRENT_QUESTIONS)

EXAMPLES = [
    "Which ICD-10 codes are supported for the diabetes and kidney disease of PT-1001?",
    "Is congestive heart failure supported for submission for PT-1001?",
    "Can pneumonia be coded for PT-1002 from the pulmonary visit?",
    "Was PT-1002 covered on 2026-10-05?",
    "What is the recommended starting dose of apixaban for atrial fibrillation?",
]
_saved: dict[str, ServiceResponse] = {}   # answers to the examples only, to save model quota


class AskRequest(BaseModel):
    query: str = Field(min_length=3, max_length=1000)

    @field_validator("query", mode="before")
    @classmethod
    def _clean(cls, value):
        return clean(value).strip() if isinstance(value, str) else value


@lru_cache
def get_service() -> GroundedQA:
    return GroundedQA()


@app.get("/", include_in_schema=False)
async def page() -> FileResponse:
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
async def health() -> dict:
    return {"status": "ok" if config.LLM_API_KEY else "needs_key", "chunks": len(get_service().store.chunks)}


@app.get("/examples")
async def examples() -> list[str]:
    return EXAMPLES


@app.get("/documents")
async def documents() -> list[dict]:
    """The whole synthetic corpus, so that a visitor can check any citation."""
    return [{"chunk_id": c.chunk_id, "title": c.title, "section": c.section, "text": c.text}
            for c in get_service().documents]


@app.post("/ask", response_model=ServiceResponse)
def ask(body: AskRequest, request: Request) -> ServiceResponse:
    if body.query in _saved:
        return _saved[body.query]
    visitor = request.client.host if request.client else "unknown"
    if config.TRUST_PROXY:   # the last address is the one our own proxy saw
        visitor = ",".join(request.headers.getlist("x-forwarded-for")).split(",")[-1].strip() or visitor
    if ":" in visitor:       # one IPv6 user owns a whole /64, so count that as one visitor
        try:
            visitor = str(ipaddress.ip_network(f"{visitor}/64", strict=False))
        except ValueError:
            pass
    if not _slots.acquire(blocking=False):
        raise HTTPException(503, "The demo is busy. Please try again in a moment.")
    try:
        if refusal := limiter.check(visitor):
            raise HTTPException(429, refusal)
        response = get_service().ask(body.query)
    finally:
        _slots.release()
    if not response.usage.llm_calls:
        limiter.refund(visitor)
    # Never save an answer that was weakened by a temporary failure.
    temporary = {"tool_failure", "coverage_could_not_be_checked", "second_check_unavailable"} & set(response.review_reasons)
    if body.query in EXAMPLES and response.status != "error" and not temporary:
        _saved[body.query] = response
    return response
