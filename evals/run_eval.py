"""Score the service on evals/cases.json.

python -m evals.run_eval                   full run, needs LLM_API_KEY
python -m evals.run_eval --prompt v1       same cases with the first prompt
python -m evals.run_eval --fresh           questions written after development, not used for tuning
python -m evals.run_eval --reworded        no model: is the exact chunk found for reworded questions?
python -m evals.run_eval --retrieval-only  no model: do the expected documents come back?
"""
import argparse
import json
import re
import subprocess
import sys
import time

from app import config
from app.service import GroundedQA
from app.text import patient_ids
from app.wording import NEGATIVE_CLAIM, SIDE_NOTE, says_yes


def says_no(answer: str, topic: str) -> bool:
    """A real "no": a negative word outside side notes such as "with no complications", and no part that says
    yes about the condition asked about. "May be submitted only when ..." is a rule, not a yes."""
    parts = [p for p in re.split(r"(?<=[.\]])\s+|;", answer) if re.search(rf"{topic}|\bit\b", p, re.I)
             and not re.search(r"\bonly (?:when|if)\b|\brequires?\b", p, re.I)]
    # "with no complications" is a side note, but "with no mention of diabetes" is the answer itself.
    main = SIDE_NOTE.sub(lambda m: m[0] if re.search(rf"\bno (?:mention|evidence|record|documentation)\b.*(?:{topic})", m[0], re.I)
                         else " ", answer)
    return bool(NEGATIVE_CLAIM.search(main)) and not any(says_yes(p) for p in parts)


def wrongly_denies(answer: str, topic: str) -> bool:
    """A "no" about the condition itself. "No exacerbation" and "the problem list alone does not support it"
    are fine in a correct yes."""
    no = re.compile(r"(?:\b(?:not|cannot|never|neither)\b|n't)(?:\s+[\w.]+){0,5}?\s+(?:support|cod|submit|report|document|valid|appropriate|meet|have)"
                    r"|\bno\b[^,;.]{0,30}\b(?:support|evidence|MEAT|documentation)|\bunsupported\b|\black", re.I)
    return any(no.search(s) and re.search(topic, s, re.I) and not re.search(r"\balone\b|\bproblem list\b", s, re.I)
               for s in re.split(r"(?<=[.\]])\s+|;", answer))


def failures(case: dict, r) -> list[str]:
    out = []
    text = r.answer.lower()
    if r.status not in case["status"]:
        out.append(f"status {r.status}")
    chunks = {c.chunk_id for cl in r.claims for c in cl.citations}
    cited = chunks | {c.split("#")[0] for c in chunks}   # a case may name a document or one chunk
    out += [f"cites {d}" for d in case.get("must_not_cite", []) if d in cited]
    everything = " ".join([text, *r.missing_information]).lower()
    out += [f"no citation to {d}" for d in case.get("cite", []) if d not in cited]
    out += [f"missing '{s}'" for s in case.get("must_include", []) if s.lower() not in text]
    out += [f"contains '{s}'" for s in case.get("must_exclude", []) if s.lower() in everything]
    if case.get("negation") == "required" and r.status != "insufficient_context" and not says_no(r.answer, case["topic"]):
        out.append("should say no, but does not")
    if case.get("negation") == "forbidden" and wrongly_denies(r.answer, case["topic"]):
        out.append("says no, but the answer is yes")
    if (m := case.get("must_match")) and not re.search(m, text):
        out.append(f"no match for /{m}/")
    if (m := case.get("must_not_match")) and re.search(m, text):
        out.append(f"matches forbidden /{m}/")
    if (m := case.get("missing_match")) and not re.search(m, " ".join(r.missing_information), re.I):
        out.append(f"missing_information does not mention /{m}/")
    if (t := case.get("tool")) and not any(c.name == t and c.ok for c in r.tool_calls):
        out.append(f"{t} not called")
    if case.get("model_must_run") and not r.usage.llm_calls:
        out.append("refused before the model ran")
    return out


def reworded(qa: GroundedQA) -> int:
    """Chunk-level search test: 24 reworded questions. Some everyday words were added to the search after the first runs."""
    cases = json.loads((config.ROOT / "evals" / "paraphrases.json").read_text(encoding="utf-8"))
    found = first = 0
    for case in cases:
        ids = [h.chunk.chunk_id for h in qa.store.search(case["query"], next(iter(patient_ids(case["query"])), None))]
        found += case["chunk"] in ids
        first += ids[:1] == [case["chunk"]]
        if case["chunk"] not in ids:
            print(f"MISS  {case['chunk']:20} {case['query']}")
    print(f"\nright chunk retrieved {found}/{len(cases)}, ranked first {first}/{len(cases)}")
    return found


OUTAGE = {"model_unavailable", "second_check_unavailable", "service_not_configured"}


def result_name(a) -> str:
    return "retrieval" if a.retrieval_only else f"{'fresh' if a.fresh else 'live'}_{a.prompt}_{config.LLM_MODEL.split('/')[-1]}".replace(":", "-")


def commit() -> str:
    """The code version that gave these answers, so that a result cannot be mistaken for a newer one."""
    try:
        run = lambda *args: subprocess.run(["git", *args], cwd=config.ROOT, capture_output=True, text=True).stdout.strip()
        return run("rev-parse", "--short", "HEAD") + (" + local changes" if run("status", "--porcelain", "app", "data") else "")
    except OSError:
        return "unknown"


def unfinished(a):
    return config.ROOT / "evals" / "results" / f"{result_name(a)}.unfinished.json"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", choices=["v1", "v2"], default="v2")
    p.add_argument("--retrieval-only", action="store_true")
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--pause", type=float, default=0, help="seconds between cases, for free-tier limits")
    p.add_argument("--reworded", action="store_true")
    p.add_argument("--resume", action="store_true", help="ask again only the questions that had no model available")
    a = p.parse_args()
    if a.reworded:
        reworded(GroundedQA())
        return 0
    cases = json.loads((config.ROOT / "evals" / ("fresh_cases.json" if a.fresh else "cases.json")).read_text(encoding="utf-8"))
    qa = GroundedQA()
    rows, retried, earlier, version = [], [], {}, commit()
    if a.resume:
        if not unfinished(a).exists():
            print("Nothing to resume: no unfinished run for this model and question set.")
            return 1
        last = json.loads(unfinished(a).read_text(encoding="utf-8"))
        retried = last["retried_after_outage"]
        earlier = {r["id"]: r for r in last["rows"] if not OUTAGE & set(r["response"]["review_reasons"])}
    for case in cases:
        if case["id"] in earlier:   # already answered: keep it, pass or fail
            rows.append(earlier[case["id"]])
            continue
        if a.resume:
            retried = retried + [case["id"]]
        if a.retrieval_only:
            got = {h.chunk.doc_id for h in qa.store.search(case["query"], next(iter(patient_ids(case["query"])), None))}
            bad = [f"did not retrieve {d}" for d in case.get("cite", []) if d.split("#")[0] not in got]
            detail = {"retrieved": sorted(got)}
        else:
            r = qa.ask(case["query"], a.prompt)
            bad = failures(case, r)
            detail = {"response": r.model_dump()}
            time.sleep(a.pause)
        rows.append({"id": case["id"], "passed": not bad, "problems": bad, **detail})
        print(f"{'PASS' if not bad else 'FAIL'}  {case['id']:20} {'; '.join(bad)}", flush=True)
    passed = sum(r["passed"] for r in rows)
    print(f"\n{passed}/{len(rows)} passed")
    name = result_name(a)
    path = config.ROOT / "evals" / "results" / f"{name}.json"
    outages = [r["id"] for r in rows if OUTAGE & set(r.get("response", {}).get("review_reasons", []))]
    if outages:
        print(f"No model was available for {', '.join(outages)}. Run again with --resume to ask only these.")
        path = unfinished(a)
    if not a.retrieval_only:
        u = [r["response"]["usage"] for r in rows if r["response"]["usage"]["llm_calls"]]
        if u:
            mean = lambda k: sum(x[k] for x in u) / len(u)
            print(f"model-backed cases: {len(u)}, mean input {mean('input_tokens'):.0f} tok, output "
                  f"{mean('output_tokens'):.0f} tok, latency {(mean('latency_ms') - mean('retry_wait_ms')) / 1000:.1f}s "
                  f"(plus {mean('retry_wait_ms') / 1000:.1f}s rate-limit wait), "
                  f"cost ${mean('estimated_cost_usd'):.5f}, repairs {sum(x['repairs'] for x in u)}")
    path.write_text(json.dumps(
        {**({} if a.retrieval_only else {"commit": version}), "model": None if a.retrieval_only else config.LLM_MODEL,
         "second_reader": config.SECOND_CHECK_MODEL if config.SECOND_CHECK and not a.retrieval_only else None, "passed": passed, "total": len(rows), "retried_after_outage": retried, "rows": rows}, indent=2), encoding="utf-8")
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
