"""A second model call that reads each claim next to its evidence.

validation.py checks what code can settle: exact quotes, looked-up codes, numbers, the right patient.
This step asks another model the question that needs reading: does this evidence say what the claim
says? It never sees the first model's reasoning. If it cannot run, the answer is withheld.
"""
import json

from . import config
from .chunking import Chunk
from .llm import BadGeneration
from .schema import Claim, ToolCall

VERDICTS = {"type": "function", "function": {
    "name": "submit_verdicts", "description": "Give one verdict for every claim.",
    "parameters": {"type": "object", "additionalProperties": False, "required": ["verdicts", "question_answered", "left_unanswered"], "properties": {
        "question_answered": {"type": "boolean", "description": "False only if a part of the question is not covered."},
        "left_unanswered": {"type": "string", "description": "What the question asked that no claim or missing item covers. Empty if nothing."},
        "verdicts": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["claim", "reason", "supported"],
            "properties": {"claim": {"type": "integer"},
                           "reason": {"type": "string", "description": "At most 15 words"},
                           "supported": {"type": "boolean"}}}}}}}}

PROMPT = (config.ROOT / "app" / "prompts" / "second_check.txt").read_text(encoding="utf-8")


def evidence_for(claim: Claim, chunks: dict[str, Chunk], tools: list[ToolCall]) -> dict:
    cited = [chunks[c.chunk_id] for c in claim.citations if c.chunk_id in chunks]
    return {"quotes": [c.quote for c in claim.citations],
            "passages": [{"document": c.title, "section": c.section, "text": c.text} for c in cited],
            "lookups": [t.output for t in tools if t.ref in claim.tool_refs]}


def review(client, items: list[dict], background: list[dict], question: str = "", also_stated: tuple[str, ...] = (),
           deadline: float | None = None, answered_by: str | None = None) -> tuple[dict[int, str], dict]:
    """items: [{"claim": text, "meat": [...], "evidence": {...}}]. Returns {claim number: reason} for
    the unsupported ones, and the usage. Key 0 means that part of the question was left unanswered.
    Raises BadGeneration if there is no usable verdict for every claim."""
    numbered = [{"number": n, **item} for n, item in enumerate(items, 1)]
    message, usage = client.chat(
        [{"role": "system", "content": PROMPT},
         {"role": "user", "content": json.dumps({
             "question": question, "claims": numbered, "also_stated": also_stated, "other_notes": background})}],
        tools=[VERDICTS], force_tool="submit_verdicts", deadline=deadline, model=config.SECOND_CHECK_MODEL,
        avoid=answered_by)
    try:
        reply = json.loads(message["tool_calls"][0]["function"]["arguments"])
        rows = reply["verdicts"] if items else []   # no claims: only the question is judged
        complete = reply["question_answered"] if question else True
        gap = str(reply.get("left_unanswered") or "a part of the question")[:200]
        verdicts = {r["claim"]: (r["supported"], str(r["reason"])[:200]) for r in rows}
        if len(rows) != len(items) or set(verdicts) != set(range(1, len(items) + 1)):
            raise ValueError("there must be exactly one verdict per claim")
        if any(type(n) is not int for n in verdicts):
            raise ValueError("claim numbers must be whole numbers")
        if any(type(ok) is not bool for ok in [complete, *(ok for ok, _ in verdicts.values())]):
            raise ValueError("verdicts must be true or false")
    except (KeyError, IndexError, TypeError, ValueError, AttributeError, RecursionError) as exc:
        raise BadGeneration(f"unusable verdicts: {type(exc).__name__}") from exc
    wrong = {n: reason for n, (ok, reason) in verdicts.items() if not ok}
    if not complete:
        wrong[0] = gap
    return wrong, usage
