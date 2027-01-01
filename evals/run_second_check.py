"""Measure how well wrong claims are caught: 12 wrong and 10 correct claims per file, each with a real quote.

python -m evals.run_second_check               live, needs LLM_API_KEY, three model calls
python -m evals.run_second_check --set fresh   live, claims written after the prompt was finished
python -m evals.run_second_check --set meaning live, mostly yes/no reversals that word rules used to guess at
python -m evals.run_second_check --set codes   live, claims about ICD-10 codes and HCCs
python -m evals.run_second_check --rules-only  offline: what the word rules catch without a second reader
"""
import argparse
import json

from app import config, second_check, tools
from app.chunking import load_corpus
from app.llm import ChatClient
from app.schema import Citation, Claim, ModelAnswer, ToolCall
from app.validation import check_grounding, normalize


def prepare(case: dict) -> tuple[Claim, list[ToolCall]]:
    """A claim as the model would send it. The codes set also has a real lookup and MEAT labels."""
    calls = []
    if "lookup" in case:
        arguments = json.dumps({"query": case["lookup"]})
        calls = [ToolCall(ref="T1", name="icd10_lookup", arguments=arguments, ok=True, output=tools.execute("icd10_lookup", arguments))]
    return Claim(text=case["claim"], citations=[Citation(chunk_id=case["chunk"], quote=case["quote"])],
                 tool_refs=["T1"] if calls else [], meat=case.get("meat", ["treated"])), calls


def by_rules(case: dict, chunk, chunks: dict) -> str:
    own = {k: c for k, c in chunks.items() if c.patient_id in (chunk.patient_id, None)}
    claim, calls = prepare(case)
    reply = ModelAnswer(status="answered", claims=[claim], confidence="high", missing_information=[])
    return "; ".join(check_grounding(reply, own, calls, chunk.patient_id, case["claim"]))


def by_model(client, batch: list[dict], chunks: dict) -> list[str]:
    """Like the service's call, but with claims about several patients in one batch to save quota, so
    there is no single question to send. This measures the claim verdicts, not question_answered."""
    items = []
    for case in batch:
        claim, calls = prepare(case)
        items.append({"claim": claim.text, "meat": case.get("meat", []), "evidence": second_check.evidence_for(claim, chunks, calls)})
    patients = {chunks[c["chunk"]].patient_id for c in batch} - {None}
    background = [{"document": c.title, "patient": c.patient_id, "text": c.text} for c in chunks.values()
                  if c.patient_id in patients]
    wrong, _ = second_check.review(client, items, background)
    return [wrong.get(n, "") for n in range(1, len(batch) + 1)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--set", choices=["cases", "fresh", "meaning", "codes"], default="cases")
    p.add_argument("--rules-only", action="store_true")
    p.add_argument("--batch", type=int, default=8, help="claims per call; use 3 for models with a small token limit")
    a = p.parse_args()
    name = f"second_check_{a.set}"
    cases = json.loads((config.ROOT / "evals" / f"{name}.json").read_text(encoding="utf-8"))
    chunks = {c.chunk_id: c for c in load_corpus()}
    for case in cases:
        assert normalize(case["quote"]) in normalize(chunks[case["chunk"]].text), case["quote"]
    if a.rules_only:
        reasons, reader = [by_rules(c, chunks[c["chunk"]], chunks) for c in cases], "rules"
    else:
        client, reasons = ChatClient(), []
        for start in range(0, len(cases), a.batch):
            reasons += by_model(client, cases[start:start + a.batch], chunks)
        reader = config.SECOND_CHECK_MODEL.split("/")[-1].replace(":", "-")   # ":" is not allowed in Windows file names
    rows = [{**c, "rejected_because": r} for c, r in zip(cases, reasons)]
    for r in rows:
        if bool(r["rejected_because"]) == r["supported"]:
            print("wrongly rejected:" if r["supported"] else "let through:", r["claim"], "|", r["rejected_because"])
    wrong = [r for r in rows if not r["supported"]]
    right = [r for r in rows if r["supported"]]
    result = {"reader": reader, "wrong_claims_caught": f"{sum(bool(r['rejected_because']) for r in wrong)}/{len(wrong)}",
              "correct_claims_kept": f"{sum(not r['rejected_because'] for r in right)}/{len(right)}"}
    print(result)
    (config.ROOT / "evals" / "results" / f"{name}_{reader}.json").write_text(json.dumps({**result, "rows": rows}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
