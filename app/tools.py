"""Mock external tools, executed with a real timeout and one retry."""
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from datetime import date

from . import config
from .retrieval import tokenize
from .text import clean

ICD = json.loads((config.ROOT / "data" / "icd10.json").read_text(encoding="utf-8"))["codes"]
ELIG = json.loads((config.ROOT / "data" / "eligibility.json").read_text(encoding="utf-8"))


def icd10_lookup(query: str) -> dict:
    """Look up by code ("E11.22"), code family ("N18") or words in the description."""
    key = query.strip().upper()
    if key in ICD:
        return {"matches": [{"code": key, **ICD[key]}]}
    family = [c for c in ICD if re.match(r"[A-Z]\d", key) and c.startswith(key)]
    if family:
        return {"matches": [{"code": c, **ICD[c]} for c in family]}
    words = set(tokenize(query))   # the same tokenizer as search, so "COPD" and "CKD" work
    scored = [(len(words & set(tokenize(row["description"]))), code) for code, row in ICD.items()]
    best = sorted((s for s in scored if words and s[0] >= max(1, len(words) / 2)), reverse=True)[:4]
    return {"matches": [{"code": c, **ICD[c]} for _, c in best]}


def check_eligibility(patient_id: str, date_of_service: str) -> dict:
    row = ELIG.get(patient_id.strip().upper())
    if row is None:
        return {"found": False}
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date_of_service):   # Python also accepts 20260905, which later checks would miss
        raise ValueError("date_of_service must be YYYY-MM-DD")
    day = date.fromisoformat(date_of_service)
    active = date.fromisoformat(row["start"]) <= day <= date.fromisoformat(row["end"])
    return {"found": True, "active": active, "date_of_service": day.isoformat(), **row}


REGISTRY = {"icd10_lookup": icd10_lookup, "check_eligibility": check_eligibility}
# A Python thread cannot be stopped after a timeout. One pool per tool keeps a hung tool from
# blocking the healthy one.
_pools = {name: ThreadPoolExecutor(max_workers=8) for name in REGISTRY}


def _spec(name: str, description: str, **props: str) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "additionalProperties": False, "required": list(props),
                       "properties": {k: {"type": "string", "description": v} for k, v in props.items()}}}}


SPECS = [
    _spec("icd10_lookup", "Look up ICD-10-CM codes and their HCC category. Required before stating any code or HCC.",
          query="The diagnosis in words, e.g. chronic kidney disease stage 3b (preferred), or a code or "
                "code family such as E11.22 or N18"),
    _spec("check_eligibility", "Check whether a patient had active coverage on a date.",
          patient_id="Patient ID such as PT-1001", date_of_service="Date as YYYY-MM-DD"),
]


def execute(name: str, raw_args: str, patient: str | None = None) -> dict:
    """Run a tool. Failures come back as data, so the model and the service can react."""
    if name not in REGISTRY:
        return {"ok": False, "error": f"unknown tool {name}"}
    try:
        args = json.loads(raw_args or "{}")
        if not isinstance(args, dict):
            raise ValueError("arguments must be an object")
    except (ValueError, RecursionError) as exc:
        return {"ok": False, "error": f"invalid arguments: {exc}"}
    args = {k: clean(v) if isinstance(v, str) else v for k, v in args.items()}
    if "patient_id" in args and args["patient_id"] != patient:
        # The model must not reach records of anyone but the patient in the question.
        return {"ok": False, "error": "access denied: only the patient named in the question may be checked"}

    tool = REGISTRY[name]   # picked now, so a late call cannot land in another function

    def call() -> dict:
        if os.getenv("SIMULATE_TOOL_TIMEOUT") == name:  # fault injection for demos and tests
            time.sleep(config.TOOL_TIMEOUT_S + 0.5)
        return tool(**args)

    for _ in range(2):
        try:
            return {"ok": True, "result": _pools[name].submit(call).result(timeout=config.TOOL_TIMEOUT_S)}
        except FutureTimeout:
            error = "timeout"
        except (TypeError, ValueError, AttributeError) as exc:
            return {"ok": False, "error": f"invalid arguments: {exc}"}
    return {"ok": False, "error": error}
