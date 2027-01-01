"""Run: python -m app.cli "your question" """
import argparse

from .service import GroundedQA


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("query")
    p.add_argument("--prompt", choices=["v1", "v2"], default="v2")
    p.add_argument("--retrieve-only", action="store_true", help="show retrieval without calling the model")
    p.add_argument("--pretty", action="store_true", help="readable summary instead of JSON")
    a = p.parse_args()
    qa = GroundedQA()
    if a.retrieve_only:
        from .text import clean, patient_ids
        a.query = clean(a.query)
        for h in qa.store.search(a.query, next(iter(patient_ids(a.query)), None)):
            print(f"{h.score:.3f}  {h.chunk.chunk_id:22} {h.chunk.section}: {h.chunk.text[:80]}")
        return
    r = qa.ask(a.query, a.prompt)
    if not a.pretty:
        print(r.model_dump_json(indent=2))
        return
    print(f"\n{r.answer}\n\nStatus: {r.status}   Confidence: {r.confidence}")
    for c in r.claims:
        for x in c.citations:
            print(f'  [{x.chunk_id}] "{x.quote}"')
        if c.meat:
            print(f"  MEAT: {', '.join(c.meat)}")
    for label, items in [("Lookups", [f"{t.ref} {t.name} {'ok' if t.ok else 'FAILED'}" for t in r.tool_calls]),
                         ("Still missing", r.missing_information),
                         ("Failed checks", r.rejected_checks), ("Please check", r.review_reasons)]:
        if items:
            print(f"{label}: " + "; ".join(i.replace("_", " ") if label == "Please check" else i for i in items))


if __name__ == "__main__":
    main()
