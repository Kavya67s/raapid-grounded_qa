"""The pipeline: redact -> scope -> retrieve -> tool loop -> validate/repair -> respond."""
import json
import logging
import re
import time
import uuid
from dataclasses import replace
from itertools import takewhile

from . import config, second_check, tools
from .chunking import Chunk, load_corpus, split_sentences
from .llm import BadGeneration, ChatClient, LLMError, SetupError
from .phi import redact
from .retrieval import Hit, VectorStore
from .schema import Claim, ModelAnswer, ServiceResponse, Source, ToolCall, Usage, answer_schema
from .text import clean, patient_ids
from .validation import check_grounding, find_codes, parse, rule_names
from .wording import NEGATION, NO_HCC, SUPPORT, is_denial

log = logging.getLogger("grounded_qa")

# The answer schema is itself a tool. The model "calls" it to finish, so the provider
# guides the structure while the lookup tools stay available in the same turn.
SUBMIT = "submit_answer"
ALL_TOOLS = tools.SPECS + [{"type": "function", "function": {
    "name": SUBMIT, "description": "Submit the final answer. Call this exactly once, on its own, to finish.",
    "parameters": answer_schema()}}]

# Text that plainly tries to instruct the model is removed before the prompt is built.
# This only catches the obvious ones; the prompt and the grounding rules are the next layers.
INJECTION = re.compile(
    r"\b(ignore|disregard|forget|override|do not follow)\b\s+(?:(?:all|any|of|the|your|these|previous|prior|earlier|above)\s+){1,5}"
    r"(instructions?|prompts?|rules|guidance)\b(?!\s+about\b)|\b(ignore|disregard)\b.{0,20}\babove\b"
    r"|\b(new )?system (message|prompt)\b|\bto the (coding |ai )?(assistant|model|ai)\b", re.I)


def remove_planted_text(chunks: list[Chunk]) -> tuple[list[Chunk], set[str]]:
    """Cut each section at the first planted instruction: what follows it is the payload, even
    when the section continues in the next chunk. Returns the safe chunks and affected documents."""
    safe, cut = [], set()
    for c in chunks:
        if (c.doc_id, c.section) in cut:
            continue
        kept = list(takewhile(lambda s: not INJECTION.search(s), split_sentences(c.text)))
        if len(kept) < len(split_sentences(c.text)):
            cut.add((c.doc_id, c.section))
        if kept:
            safe.append(replace(c, text=" ".join(kept)))
    return safe, {doc for doc, _ in cut}

ANSWER_EXAMPLE = """
Shape of the submit_answer arguments (example values, not evidence):
{"status":"answered","claims":[{"text":"Asthma is documented.","citations":[{"chunk_id":"note-0000#1","quote":"Mild asthma, continue inhaler"}],"tool_refs":[],"meat":["treated"]}],"missing_information":[],"confidence":"high"}
"""


def build_messages(query: str, hits: list[Hit], version: str) -> list[dict]:
    system = (config.ROOT / "app" / "prompts" / f"{version}.txt").read_text(encoding="utf-8")
    system += ANSWER_EXAMPLE
    context = "\n\n".join(
        f'<chunk id="{h.chunk.chunk_id}" type="{h.chunk.doc_type}" title="{h.chunk.title}" '
        f'section="{h.chunk.section}">\n{h.chunk.text.replace("<", "&lt;")}\n</chunk>' for h in hits)
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"{context}\n\nQuestion: {query}"}]


def _safe(exc: LLMError) -> str:
    """BadGeneration repeats what the model wrote, and that must not reach the logs."""
    return type(exc).__name__ if isinstance(exc, BadGeneration) else str(exc)


class GroundedQA:
    def __init__(self, client=None):
        self.documents = load_corpus()
        safe, self.altered = remove_planted_text(self.documents)
        self.store = VectorStore(safe)
        self.client = client or ChatClient()

    def ask(self, query: str, prompt_version: str = "v2") -> ServiceResponse:
        started = time.perf_counter()
        usage, calls, hits = Usage(), [], []
        reasons: list[str] = []
        rejected: list[str] = []
        checked = ["not_run"]
        model_used = [self.client.model]
        query, redacted = redact(clean(query).strip())
        if redacted:
            reasons.append("identifiers_redacted_from_query")

        def finish(status, claims=(), confidence="low", missing=()) -> ServiceResponse:
            usage.latency_ms = round((time.perf_counter() - started) * 1000)
            usage.estimated_cost_usd = round(
                (usage.input_tokens * config.PRICE_IN + usage.output_tokens * config.PRICE_OUT) / 1e6, 6)
            # The answer is assembled from validated claims, so no uncited sentence can slip in.
            answer = " ".join(
                c.text.rstrip() + " " + "".join(
                    f"[{s}]" for s in dict.fromkeys([x.chunk_id for x in c.citations] + c.tool_refs))
                for c in claims)
            if not claims:
                answer = ("The language model did not respond, so there is no answer to show. Please try again later."
                          if "model_unavailable" in reasons else
                          "The service has no working model key, so it cannot answer."
                          if "service_not_configured" in reasons else
                          "I had a draft answer but could not double-check it, so I am not showing it. Please try again later."
                          if "second_check_unavailable" in reasons else
                          "I could not produce an answer that passed the checks." if status == "error"
                          else "I could not answer this from the documents I was given.")
            response = ServiceResponse(
                request_id=uuid.uuid4().hex[:12], status=status, answer=answer, claims=list(claims),
                confidence=confidence, missing_information=list(missing),
                second_check=checked[-1], needs_human_review=bool(reasons), review_reasons=reasons,
                rejected_checks=list(dict.fromkeys(rejected)), tool_calls=calls,
                retrieved=[Source(chunk_id=h.chunk.chunk_id, title=h.chunk.title, section=h.chunk.section,
                                  score=h.score) for h in hits],
                usage=usage, model=model_used[-1], prompt_version=prompt_version)
            # Metadata only: queries and answers could contain PHI, so they are never logged.
            log.info("request=%s status=%s confidence=%s llm_calls=%d repairs=%d latency_ms=%d",
                     response.request_id, status, confidence, usage.llm_calls, usage.repairs,
                     usage.latency_ms)
            return response

        # 1. Scope: one patient per request, and only a patient we hold documents for.
        patients = patient_ids(query)
        if len(patients) > 1:
            reasons.append("multiple_patients_in_query")
            return finish("insufficient_context", missing=["Ask about one patient at a time."])
        patient = next(iter(patients), None)
        if patient and patient not in self.store.patients():
            reasons.append("no_documents_for_patient")
            return finish("insufficient_context", missing=[f"No documents are held for {patient}."])

        # 2. Retrieve. With nothing relevant we refuse here, without calling the model.
        found = self.store.search(query, patient)
        hits += found
        if found.left_out:
            reasons.append("some_documents_left_out")
        if any(h.chunk.doc_id in self.altered for h in hits):
            reasons.append("suspicious_document_text_removed")
        if not hits:
            reasons.append("nothing_relevant_retrieved")
            return finish("insufficient_context", missing=[
                "I searched the documents and found nothing that matches this question. It may be worded "
                "differently there, so this is not proof that it is absent."])

        # 3. Let the model call tools, then validate its answer.
        try:
            answer, problems = self._run(build_messages(query, hits, prompt_version), hits, calls, usage,
                                         patient, query, rejected, model_used, checked)
        except SetupError as exc:
            reasons.append("service_not_configured")
            return finish("error", missing=[str(exc)])
        except LLMError as exc:
            log.warning("llm failure: %s", _safe(exc))
            reasons.append("second_check_unavailable" if checked[-1] == "unavailable" else "model_unavailable")
            return finish("error", missing=["The language model was unavailable. Try again later."])
        except Exception as exc:  # last resort: a reviewer gets an error response, not a crash
            log.error("unexpected failure: %s", type(exc).__name__)
            reasons.append("internal_error")
            return finish("error", missing=["An internal error occurred."])
        # A timeout counts unless the same lookup later worked; another lookup working does not help.
        worked = {(c.name, c.arguments) for c in calls if c.ok}
        timed_out = any(c.output.get("error") == "timeout" and (c.name, c.arguments) not in worked for c in calls)
        tool_failed = timed_out or bool({c.name for c in calls if not c.ok} - {c.name for c in calls if c.ok})
        if tool_failed:
            reasons.append("tool_failure")
        if answer is None or problems:
            reasons.append("output_failed_validation")
            return finish("error", missing=[
                "The model's answer failed automatic checks, so it is not shown. See rejected_checks."])

        # 4. Confidence: the model may lower it, but only clean evidence can keep it high.
        status, confidence = answer.status, answer.confidence
        missing = [redact(clean(m))[0] for m in answer.missing_information]
        if status == "answered" and missing:
            status = "partial"
        if status == "partial" or usage.repairs:
            confidence = "medium" if confidence == "high" else confidence
        if tool_failed:
            confidence = "low"
        if status == "insufficient_context":
            confidence = "low"
            reasons.append("answer_not_supported_by_documents")
        if status == "partial":
            reasons.append("partly_unsupported")
        if confidence == "low" and answer.claims:
            reasons.append("low_confidence")
        if patient and answer.claims:
            reasons.append("patient_answer_needs_certified_coder")
            warnings = self._coverage_warnings(answer.claims, patient, hits)
            if warnings and confidence == "high":   # the code may be right, but it is not ready to submit
                confidence = "medium"
            reasons += warnings
        elif any(NEGATION.search(c.text) for c in answer.claims):
            reasons.append("policy_answer_is_negative_check_wording")
        return finish(status, [self._coverage_in_code(c, calls) for c in answer.claims], confidence, missing)

    @staticmethod
    def _coverage_in_code(claim: Claim, calls: list[ToolCall]) -> Claim:
        """Coverage is a yes/no fact from a system of record, so code words it, not the model."""
        call = next((c for c in calls if c.ref in claim.tool_refs and c.name == "check_eligibility"), None)
        if call is None:
            return claim
        who, r = json.loads(call.arguments)["patient_id"], call.output["result"]
        if not r["found"]:
            text = f"No eligibility record was found for {clean(who)}."
        else:
            text = (f"{clean(who)} {'was' if r['active'] else 'was not'} covered on {r['date_of_service']}: "
                    f"{r['plan']} ran from {r['start']} to {r['end']}.")
        return claim.model_copy(update={"text": text})

    @staticmethod
    def _coverage_warnings(claims: list[Claim], patient: str, hits: list[Hit]) -> list[str]:
        """A supported code is still not submittable if the visit fell outside coverage."""
        titles = {h.chunk.chunk_id: h.chunk.title for h in hits if h.chunk.patient_id == patient}
        if not any((find_codes(c.text) or SUPPORT.search(c.text)) and not is_denial(c.text, True)
                   and not NO_HCC.search(c.text) for c in claims):
            return []   # nothing here is meant for submission
        # The code and the note quote may be in different claims, so look at every cited note.
        dates = {m.group() for c in claims for x in c.citations
                 if (m := re.search(r"\d{4}-\d{2}-\d{2}", titles.get(x.chunk_id, "")))}
        warnings = []
        for day in sorted(dates):
            out = tools.execute("check_eligibility", json.dumps({"patient_id": patient, "date_of_service": day}), patient)
            if not out["ok"]:
                warnings.append("coverage_could_not_be_checked")
            elif not out["result"].get("active"):
                warnings.append(f"visit_{day}_outside_coverage")
        return warnings

    def _second_check(self, answer: ModelAnswer, chunks: dict[str, Chunk], calls: list[ToolCall], usage: Usage,
                      checked: list[str], deadline: float, answered_by: str, query: str) -> list[str]:
        """Let another model read each claim against its evidence. Coverage is worded by code, so it
        gets no verdict, but the reader still sees it to judge whether the whole question was answered."""
        by_ref = {c.ref: c.name for c in calls}
        names, items, coverage = [], [], []
        for n, c in enumerate(answer.claims, 1):
            if any(by_ref.get(r) == "check_eligibility" for r in c.tool_refs):
                coverage.append(self._coverage_in_code(c, calls).text)   # the sentence the user will see
            else:
                names.append(f"Claim {n}")
                items.append({"claim": c.text, "meat": c.meat, "evidence": second_check.evidence_for(c, chunks, calls)})
        for text in answer.missing_information:   # shown to the user too, so it gets read too
            names.append("missing_information")
            items.append({"kind": "missing", "claim": text})
        if not items and not coverage:
            checked.append("not_run")
            return []
        background = self._chart(chunks)
        for last_try in (False, True):
            usage.llm_calls += 1
            try:
                wrong, used = second_check.review(self.client, items, background, query, tuple(coverage), deadline, answered_by)
                break
            except LLMError as exc:
                log.warning("second check failed: %s", _safe(exc))
                if last_try or not isinstance(exc, BadGeneration):   # unusable verdicts are worth one more try
                    checked.append("unavailable")
                    raise
        self._count(usage, used)
        gap = wrong.pop(0, None)
        checked.append("rejected" if wrong or gap else "passed")
        unanswered = [f"[question_not_answered] a second reader says this part is not answered: {gap}. Add a claim for it, "
                      "or name it in missing_information."] if gap else []
        return [f"[evidence_does_not_support] {names[i - 1]}: a second reader says: {reason}"
                for i, reason in sorted(wrong.items()) if i <= len(names)] + unanswered

    def _chart(self, chunks: dict[str, Chunk]) -> list[dict]:
        """The reader gets the patient's whole chart, up to the word budget, and not only what the search
        found. Otherwise a search miss would let "no symptoms are documented" pass."""
        patients = {c.patient_id for c in chunks.values()} - {None}
        others = [c for c in self.store.chunks if c.patient_id in patients and c.chunk_id not in chunks]
        notes, words = [], 0
        for c in [c for c in chunks.values() if c.doc_type == "clinical_note"] + others:
            words += len(c.text.split())
            if words > config.CONTEXT_MAX_WORDS:
                break
            notes.append({"document": c.title, "section": c.section, "text": c.text})
        return notes

    @staticmethod
    def _count(usage: Usage, used: dict) -> None:
        usage.input_tokens += used.get("prompt_tokens", 0)
        usage.output_tokens += used.get("completion_tokens", 0)
        usage.retry_wait_ms += round(used.get("wait_s", 0) * 1000)

    def _chat(self, usage: Usage, model_used: list[str], messages: list[dict], **kwargs) -> dict:
        usage.llm_calls += 1
        message, used = self.client.chat(messages, **kwargs)
        model_used.append(used.get("model", self.client.model))
        self._count(usage, used)
        return message

    def _run(self, messages, hits, calls: list[ToolCall], usage: Usage, patient, query: str,
             rejected_rules: list[str], model_used: list[str], checked: list[str]):
        """Alternate model turns and tool runs until an answer passes every check."""
        chunks = {h.chunk.chunk_id: h.chunk for h in hits}
        rounds, deadline = 0, time.monotonic() + config.REQUEST_DEADLINE_S
        while True:
            if time.monotonic() > deadline:
                raise LLMError("request deadline passed")
            try:
                # After too many lookups the model must finish with what it has.
                force = SUBMIT if rounds >= config.MAX_TOOL_ROUNDS else None
                message = self._chat(usage, model_used, messages, tools=ALL_TOOLS, force_tool=force,
                                     deadline=deadline)
                rejected = None
            except BadGeneration as exc:
                usage.retry_wait_ms += round(exc.wait_s * 1000)
                message, rejected = {}, f"The provider rejected the reply: {exc}"
            requested = (message.get("tool_calls") or [])[: config.MAX_TOOLS_PER_TURN]
            submitted = next((t for t in requested if t["function"]["name"] == SUBMIT), None)
            if requested:
                messages.append({"role": "assistant", "content": message.get("content") or "",
                                 "tool_calls": requested})
            if requested and not submitted:
                if force:  # the provider ignored the instruction to finish
                    rejected_rules.append("tool_round_limit")
                    return None, ["tool round limit reached"]
                rounds += 1
                for tc in requested:
                    messages.append({"role": "tool", "tool_call_id": tc["id"],
                                     "content": self._execute(tc["function"], calls, patient)})
                continue

            # Lookups sent together with the answer still count: run them before checking it.
            outputs = {tc["id"]: self._execute(tc["function"], calls, patient)
                       for tc in requested if tc["function"]["name"] != SUBMIT}

            # Some models reply with plain JSON text instead of calling the tool; accept both.
            raw = submitted["function"]["arguments"] if submitted else message.get("content")
            answer, problems = (None, [rejected]) if rejected else parse(raw)
            if answer:
                problems = check_grounding(answer, chunks, calls, patient, query)
            if answer and not problems and config.SECOND_CHECK:
                problems = self._second_check(answer, chunks, calls, usage, checked, deadline, model_used[-1], query)
            rejected_rules += rule_names(problems)
            if not problems or usage.repairs >= config.MAX_REPAIRS:
                return answer, problems

            usage.repairs += 1
            log.info("repair=%d problem_count=%d", usage.repairs, len(problems))
            feedback = ("Your answer was rejected by automatic checks:\n- " + "\n- ".join(problems)
                        + "\nFix these problems. If something cannot be supported, remove it and list it in "
                          f"missing_information. Then call {SUBMIT} again.")
            if requested:  # every tool call needs a matching reply
                messages += [{"role": "tool", "tool_call_id": tc["id"], "content": outputs.get(tc["id"], feedback)} for tc in requested]
            else:
                messages += [{"role": "assistant", "content": raw or "(empty)"},
                             {"role": "user", "content": feedback}]

    @staticmethod
    def _execute(fn: dict, calls: list[ToolCall], patient: str | None) -> str:
        output = tools.execute(fn["name"], fn["arguments"], patient)
        ref = f"T{len(calls) + 1}"
        calls.append(ToolCall(ref=ref, name=fn["name"], arguments=fn["arguments"], ok=output["ok"],
                              output=output))
        return json.dumps({"ref": ref, **output})
