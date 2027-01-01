"""Measure the second check alone: 12 wrong and 10 correct claims, each with a real quote.

python -m evals.run_second_check      live, needs LLM_API_KEY, uses only three model calls
"""
import json

from app import config, second_check
from app.chunking import load_corpus
from app.llm import ChatClient
from app.schema import Citation, Claim
from app.text import patient_ids
from app.validation import normalize


def main() -> None:
    cases = json.loads((config.ROOT / "evals" / "second_check_cases.json").read_text())
    chunks = {c.chunk_id: c for c in load_corpus()}
    client, rows = ChatClient(), []
    for start in range(0, len(cases), 8):
        batch = cases[start:start + 8]
        items = []
        for case in batch:
            assert normalize(case["quote"]) in normalize(chunks[case["chunk"]].text), case["quote"]
            claim = Claim(text=case["claim"], citations=[Citation(chunk_id=case["chunk"], quote=case["quote"])], tool_refs=[])
            items.append({"claim": case["claim"], "meat": [], "evidence": second_check.evidence_for(claim, chunks, [])})
        wrong, _ = second_check.review(client, items, [])
        rows += [{**case, "said_supported": n not in wrong, "reason": wrong.get(n, "")} for n, case in enumerate(batch, 1)]
    for r in rows:
        if r["said_supported"] != r["supported"]:
            print("MISTAKE", "let through:" if r["said_supported"] else "wrongly rejected:", r["claim"], "|", r["reason"])
    caught = sum(not r["said_supported"] for r in rows if not r["supported"])
    kept = sum(r["said_supported"] for r in rows if r["supported"])
    result = {"model": client.model, "wrong_claims_caught": f"{caught}/{sum(not r['supported'] for r in rows)}",
              "correct_claims_kept": f"{kept}/{sum(r['supported'] for r in rows)}", "rows": rows}
    print({k: v for k, v in result.items() if k != "rows"})
    (config.ROOT / "evals" / "results" / f"second_check_{client.model.split('/')[-1]}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
