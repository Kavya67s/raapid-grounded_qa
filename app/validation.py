"""Checks on the model's output. Schema first, then grounding.

These rules check that evidence exists, belongs to the right patient, and does not point the
other way in the obvious cases (negated, uncertain, out of date, or only on a problem list).
They are word rules, not clinical understanding, so every patient-level answer still goes to a
person. The word patterns are in wording.py.

Each problem starts with a [rule_name]. The names are returned to the caller, so a reviewer
can see why an answer was rejected without any document text being logged.
"""
import json
import re
from dataclasses import dataclass, field

from pydantic import ValidationError

from .chunking import Chunk, split_sentences
from .retrieval import CHART_TERMS, ISO_DATE, TASK_TERMS, tokenize
from .schema import Claim, ModelAnswer, ToolCall
from .text import PATIENT_RE, clean, patient_ids
from .tools import ICD
from .wording import (COVERAGE, MEAT_CUES, MUST, NEED_NOT, NEGATION, NOT_CURRENT, PAST_TENSE, SPECIFIER, SUPPORT, UNCERTAIN,
                      WEAK_SECTION, denies_condition, is_denial)

DOTTED_CODE = re.compile(r"\b[A-TV-Z]\d[0-9A-Z]\.[0-9A-Z]{1,4}\b", re.I)
SHORT_CODE = re.compile(r"\b(?!V2[48]\b)[A-TV-Z]\d\d\b(?!\.\w)")  # I10, N18; not the V24/V28 model names
UNDOTTED = re.compile(r"\b([A-TV-Z]\d\d)(\d{1,4})\b")                 # E1122 means E11.22
# Rules that only guess from shared words. The second reader may overrule these, not the others.
GUESSES = {"off_subject", "false_absence", "denial_contradicted", "detail_not_in_quote", "number_only_in_denial"}
FILLER = set("not no only appear cannot must so since".split())   # in a "no", these are not its subject
NUMBER = re.compile(r"(?<![A-Za-z\d.])\d+(?:\.\d+)?(?:[a-z]\b)?")
WORD_NUMBERS = {w: str(n) for n, w in enumerate(
    "two three four five six seven eight nine ten eleven twelve".split(), 2)} | {"twenty": "20", "thirty": "30"}


def find_codes(text: str) -> set[str]:
    text = UNDOTTED.sub(r"\1.\2", text)
    return {c.upper() for c in DOTTED_CODE.findall(text)} | set(SHORT_CODE.findall(text))


def normalize(text: str) -> str:
    return " ".join(clean(text).lower().split()).strip(" .\"'")


def find_numbers(text: str) -> set[str]:
    """Numbers as written, including stages such as 3b. 'Five' equals '5' and '05' equals '5'."""
    text = re.sub(r"\bICD-?10(-CM)?\b", " ", PATIENT_RE.sub(" ", clean(text)), flags=re.I)
    text = re.sub(r"[A-Za-z]+", lambda m: WORD_NUMBERS.get(m.group().lower(), m.group()), text)
    for code in find_codes(text):
        text = re.sub(re.escape(code), " ", text, flags=re.I)
    return {n.lstrip("0") or "0" for n in NUMBER.findall(text.replace("-", " "))}


def parse(raw: str | None) -> tuple[ModelAnswer | None, list[str]]:
    """Parse strictly, tolerating only a wrapper (such as a code fence) around one object."""
    text = raw or ""
    start = text.find("{")
    if start < 0:
        return None, ["No JSON object found in the reply."]
    try:
        data, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as exc:
        return None, [f"Invalid JSON: {exc.msg} at character {exc.pos}."]
    except (ValueError, RecursionError):
        return None, ["Invalid JSON: the reply could not be decoded."]
    try:
        return ModelAnswer.model_validate(data), []
    except ValidationError as exc:
        return None, [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()[:6]]


def is_definition(text: str, codes: set[str]) -> bool:
    """"The ICD-10 code for COPD is J44.9" is a dictionary fact, not a claim about a patient."""
    if not codes or not codes <= set(ICD) or not re.search(r"\bcode\b", text, re.I):
        return False
    if re.search(r"\b(patient|PT-\d+|has|have|had|support\w*|submit\w*)\b", text, re.I):
        return False
    described = {t for c in codes for t in tokenize(ICD[c]["description"])}
    words = {t for t in tokenize(text) if not t[0].isdigit() and "." not in t} - TASK_TERMS - CHART_TERMS
    return bool(words) and words <= described


def quoted_sentences(chunk: Chunk, quote: str) -> list[str]:
    """Whole sentences touched by a quote, so that trimming a quote cannot hide a 'not'."""
    wanted, touched, position = normalize(quote), [], 0
    sentences = split_sentences(chunk.text)
    flat = [" ".join(clean(x).lower().split()) for x in sentences]
    start = " ".join(flat).find(wanted)
    for sentence, low in zip(sentences, flat):
        if start < position + len(low) and position < start + len(wanted):
            touched.append(sentence)
        position += len(low) + 1
    return touched if start >= 0 and touched else [chunk.text]


def findings(chunk: Chunk, sentence: str) -> list[str]:
    """Notes list findings ("COPD, stable, no exacerbation"), so each one is read on its own.
    Policies, and sentences that open with a negation, are read whole."""
    if chunk.doc_type == "policy" or re.match(r"\W*(denies|no|negative)\b", sentence, re.I):
        return [sentence]
    return re.split(r"[,;]\s+", sentence)


@dataclass
class Evidence:
    """The part of one quote that is closest to what the claim is about."""
    chunk: Chunk
    sentence: str
    part: str
    overlap: int    # how many subject words they share


@dataclass
class Facts:
    """Everything the rules need to know about one claim."""
    claim: Claim
    patient: str | None
    chunks: dict[str, Chunk]
    looked_up: set[str]
    tool_text: str
    cited: list[tuple[Chunk, str]]
    codes: set[str]
    asserts: bool                 # says a diagnosis, code or HCC holds (or does not)
    denial: bool
    subject: set[str] = field(default_factory=set)
    evidence: list[Evidence] = field(default_factory=list)

    @property
    def text(self) -> str:
        return self.claim.text

    @property
    def quotes(self) -> str:
        return " ".join(q for _, q in self.cited)

    @property
    def notes(self) -> list[Evidence]:
        return [e for e in self.evidence if e.chunk.doc_type == "clinical_note"]

    @property
    def closest_notes(self) -> list[Evidence]:
        best = max((e.overlap for e in self.notes), default=0)
        return [e for e in self.notes if e.overlap == best and best]


def gather(claim: Claim, chunks: dict[str, Chunk], good_tools: dict[str, ToolCall], looked_up: set[str],
           patient: str | None, problems: list[str]) -> Facts:
    """Check that the cited things exist, then work out what the claim is about."""
    cited = []
    for c in claim.citations:
        c.quote = c.quote.replace("&lt;", "<")   # the prompt escapes "<", so an exact copy has "&lt;"
        chunk, quote = chunks.get(c.chunk_id), normalize(c.quote)
        if chunk is None:
            problems.append(f"[unknown_chunk] {c.chunk_id} was not supplied.")
        elif len(re.findall(r"\w+", quote)) < 3:
            problems.append("[quote_too_short] quotes must contain at least three words.")
        elif quote not in normalize(chunk.text):
            problems.append(f"[quote_not_exact] the quote is not an exact copy of text in {c.chunk_id}.")
        else:
            cited.append((chunk, c.quote))
    for ref in sorted(set(claim.tool_refs) - set(good_tools)):
        problems.append(f"[unknown_tool_ref] {ref} is not a successful tool result.")
    refs = [good_tools[r] for r in claim.tool_refs if r in good_tools]
    if any(t.name == "check_eligibility" for t in refs) and (claim.citations or len(refs) > 1):
        problems.append("[coverage_separate] state coverage in its own claim, with only the eligibility ref.")

    if patient and COVERAGE.search(claim.text) and not any(t.name == "check_eligibility" for t in refs):
        problems.append("[coverage_not_checked] call check_eligibility before saying anything about coverage.")

    codes = find_codes(claim.text)
    asserts = bool(codes or SUPPORT.search(claim.text)) and not is_definition(claim.text, codes)
    f = Facts(claim, patient, chunks, looked_up, " ".join(json.dumps(t.output) for t in refs), cited, codes,
              asserts, is_denial(claim.text, asserts))
    # What is the claim about? A code stands for its description.
    meaning = " ".join([claim.text] + [ICD[c]["description"] for c in codes if c in ICD])
    f.subject = {t for t in tokenize(PATIENT_RE.sub(" ", meaning)) if not t[0].isdigit()} - TASK_TERMS - CHART_TERMS
    if not f.subject:  # "HCC 280 applies": the subject is whatever the lookup described
        f.subject = set(tokenize(f.tool_text))
    for chunk, quote in cited:
        options = [Evidence(chunk, s, p, len(f.subject & set(tokenize(p))))
                   for s in quoted_sentences(chunk, quote) for p in findings(chunk, s)]
        f.evidence.append(max(options, key=lambda e: e.overlap))
    return f


def check_form(f: Facts) -> list[str]:
    """Rules that hold for every claim: one fact, some evidence, right patient, real codes and numbers."""
    problems = []
    if len(split_sentences(f.text)) > 1:
        problems.append("[one_fact_per_claim] use one sentence per claim, each with its own evidence.")
    if not f.claim.citations and not f.claim.tool_refs:
        problems.append("[no_evidence] there is no citation and no tool ref.")
    if patient_ids(f.text) - {f.patient}:
        problems.append("[wrong_patient] the claim is about a patient other than the one asked about.")
    for code in sorted(f.codes - f.looked_up):
        # A category such as N18 may be repeated from a source; a full code must be looked up.
        if "." in code or code in ICD or code not in find_codes(f.quotes + f.tool_text):
            problems.append(f"[code_not_looked_up] icd10_lookup has not confirmed {code}.")
    titles = " ".join(c.title for c, _ in f.cited)
    for number in sorted(find_numbers(f.text) - find_numbers(f"{f.quotes} {titles} {f.tool_text}")):
        rule = "number_only_in_denial" if f.denial else "number_not_in_evidence"
        problems.append(f"[{rule}] the number {number} is not in the quotes or tool results.")
    if f.patient and f.asserts and not f.notes and not restates_policy(f):
        problems.append("[note_required] keep the code, but add to this same claim a citation quoting the "
                        "diagnosis in the patient note.")
    return problems


def restates_policy(f: Facts) -> bool:
    """A general rule quoted from a policy. It names no patient or code, so it needs no note."""
    policy = " ".join(s for c, q in f.cited if c.doc_type == "policy" for s in quoted_sentences(c, q))
    shared = len(f.subject & set(tokenize(policy)))
    return not f.codes and not patient_ids(f.text) and "HCC" not in f.text and shared * 2 >= len(f.subject) > 0


def check_subject(f: Facts) -> list[str]:
    """The quotes must be about the same thing as the claim."""
    if not f.evidence or max(e.overlap for e in f.evidence):
        return []
    # "The note does not mention diabetes" cannot share words with its quote. Accept it only if
    # the subject really is absent from every retrieved note.
    if not (f.denial and f.notes):
        return ["[off_subject] the quotes are not about the same subject as the claim."]
    in_notes = {t for c in f.chunks.values() if c.doc_type == "clinical_note" for t in tokenize(c.text)}
    if re.search(r"\b(evaluated|assessed|treated|monitored)\b", f.text, re.I):
        return []   # "was not evaluated at that visit" may be true of a condition the notes mention
    return ["[false_absence] the patient's notes do mention this."] if f.subject & in_notes else []


def check_denial(f: Facts) -> list[str]:
    """A wrong "no" loses a real diagnosis, so it may not quote evidence that says "yes"."""
    best = max((e.overlap for e in f.evidence), default=0)
    allowed = re.search(r"\b(?:cannot|not|never)\b.*\bwithout\b", f.text, re.I)   # "cannot be sent without review"
    if best and NEED_NOT.search(f.text) and not allowed and all(MUST.search(e.sentence) for e in f.evidence if e.overlap == best):
        return ["[opposite_meaning] the quoted rule says this is required."]
    if not (f.patient and denies_condition(f.text)) or re.search(r"\bcover(ed|age)\b", f.text, re.I):
        return []
    denied = next((c for c in re.split(r"[;,]|\b(?:but|because|since|so)\b", f.text) if denies_condition(c)), f.text)
    topic = set(tokenize(PATIENT_RE.sub(" ", denied))) - TASK_TERMS - CHART_TERMS - FILLER
    evidence = f.closest_notes
    if not re.search(r"\b(visit|encounter|note|urgent care|\d{4}-\d{2}-\d{2})\b", f.text, re.I):
        # A "no" about the patient, not about one visit, must also hold for the other visits.
        evidence = evidence + [Evidence(c, s, p, len(f.subject & set(tokenize(p)))) for c in f.chunks.values()
                               if c.doc_type == "clinical_note" and c.section.lower().startswith("assessment")
                               for s in split_sentences(c.text) for p in findings(c, s)]
    for e in evidence:
        words = set(tokenize(e.part))
        if len(f.codes) == 1:
            same = {t for c in f.codes if c in ICD for t in tokenize(ICD[c]["description"])} <= words
        else:
            same = not f.codes and len(topic & words) * 2 > len(topic)
        doubtful = (NEGATION.search(e.part) or UNCERTAIN.search(e.part) or NOT_CURRENT.search(e.sentence)
                    or WEAK_SECTION.search(e.chunk.section))
        if same and not doubtful and not find_numbers(f.text) - find_numbers(e.part):
            return ["[denial_contradicted] a note documents this condition as current."]
    return []


def check_positive(f: Facts) -> list[str]:
    """A "yes" needs evidence that is positive, certain, current and specific."""
    problems = []
    best = max(e.overlap for e in f.evidence)
    if all(NEGATION.search(e.part) for e in f.evidence if e.overlap == best):
        problems.append("[opposite_meaning] the quoted sentence says the opposite or is negated.")
    about = f.closest_notes
    if not about:
        return problems
    parts = [p for c, q in f.cited if c.doc_type == "clinical_note" for s in quoted_sentences(c, q) for p in findings(c, s)]
    sure = {t for p in parts if not UNCERTAIN.search(p) for t in tokenize(p)}
    only_maybe = any(f.subject & set(tokenize(p)) - sure for p in parts if UNCERTAIN.search(p))
    if (only_maybe or all(UNCERTAIN.search(e.part) for e in about)) and (f.asserts or not UNCERTAIN.search(f.text)):
        problems.append("[uncertain_diagnosis] the note only calls this possible or suspected.")
    elif f.asserts and uncertain_elsewhere(f.subject, about[0].overlap, f.chunks):
        problems.append("[conflicting_notes] another passage only calls this possible or suspected.")
    if all("problem list" in e.chunk.section.lower() for e in about) and (
            f.asserts or "problem list" not in f.text.lower()):
        problems.append("[problem_list_only] this appears only on a problem list, which is not support. Say so.")
    elif f.patient and not PAST_TENSE.search(f.text) and all(
            NOT_CURRENT.search(e.sentence) or WEAK_SECTION.search(e.chunk.section) for e in about) and (
            f.asserts or "problem list" not in f.text.lower()):
        problems.append("[not_current] the quote describes past or family history, not a current condition.")
    if f.patient and f.asserts and not shown_meat(f):
        problems.append("[meat_missing] list a MEAT element in meat, and quote the words in the note that show it.")

    problems += codes_without_evidence(f)
    certain = " ".join(p for c, q in f.cited for s in quoted_sentences(c, q) for p in findings(c, s)
                       if not NEGATION.search(p))
    plain = re.sub(r"\b(?:no|not|without)\b[^,;.]*", " ", f.text, flags=re.I)
    for word in sorted({m.lower() for m in SPECIFIER.findall(plain)} - {m.lower() for m in SPECIFIER.findall(certain)}):
        problems.append(f"[detail_not_in_quote] the quotes do not say '{word}'.")
    implied = {c for c, row in ICD.items() if row["mock_hcc"] and re.search(rf"\b{row['mock_hcc']}\b", f.text)}
    for code in sorted(f.codes | implied):  # N18.32 means stage 3b, so the quotes must say stage 3b
        stage = re.search(r"stage \w+", ICD.get(code, {}).get("description", ""))
        if stage and stage.group() not in normalize(f.quotes):
            problems.append(f"[stage_mismatch] {code} means {stage.group()}, which the quotes do not say.")
    return problems


def codes_without_evidence(f: Facts) -> list[str]:
    """Each code or HCC needs a quoted sentence about its own disease. A shared word such as
    "chronic" is not enough: most words of the code's description must be there."""
    if not (f.patient and f.asserts):
        return []
    sentences = [set(tokenize(s)) for c, q in f.cited
                 if c.doc_type == "clinical_note" and not WEAK_SECTION.search(c.section) for s in quoted_sentences(c, q)]

    def shown(code: str) -> bool:
        words = set(tokenize(ICD[code]["description"])) - {"unspecifi", "unspecified", "without", "complication"}
        return any(len(words & s) * 2 > len(words) for s in sentences)

    missing = [c for c in sorted(f.codes) if c in ICD and not shown(c)]
    for hcc in {row["mock_hcc"] for row in ICD.values() if row["mock_hcc"]}:
        if re.search(rf"\b{hcc}\b", f.text) and not any(shown(c) for c, row in ICD.items() if row["mock_hcc"] == hcc):
            missing.append(hcc)
    return [f"[code_without_evidence] no quoted assessment in the note is about the disease of {c}." for c in missing]


def uncertain_elsewhere(subject: set[str], need: int, chunks: dict[str, Chunk]) -> bool:
    """Is any supplied note passage about the same subject still unsure?"""
    return any(UNCERTAIN.search(part) and len(subject & set(tokenize(part))) >= need
               for c in chunks.values() if c.doc_type == "clinical_note"
               for s in split_sentences(c.text) for part in re.split(r"[,;]\s+", s))


def shown_meat(f: Facts) -> list[str]:
    """The MEAT elements the model named that the quoted note sentences also show."""
    quoted = " ".join(s for c, q in f.cited if c.doc_type == "clinical_note" for s in quoted_sentences(c, q))
    return [m for m in f.claim.meat if MEAT_CUES[m].search(quoted)]


def check_claim(f: Facts) -> list[str]:
    problems = check_form(f)
    if f.evidence:
        problems += check_subject(f) + (check_denial(f) if f.denial else check_positive(f))
    return problems


MONTHS = {m: n for n, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}


def dates_in(text: str) -> set[str]:
    """Dates as YYYY-MM-DD. For 10/05/2026 both readings count, because we cannot know which is meant."""
    found = set(ISO_DATE.findall(text))
    for a, b, year in re.findall(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{4})\b", text):
        found |= {f"{year}-{int(m):02}-{int(d):02}" for m, d in ((a, b), (b, a)) if int(m) <= 12 and int(d) <= 31}
    names = "|".join(MONTHS)
    for month, day, year in re.findall(rf"\b({names})[a-z]*\.? (\d{{1,2}})(?:st|nd|rd|th)?,? (\d{{4}})\b", text, re.I):
        found.add(f"{year}-{MONTHS[month.lower()]:02}-{int(day):02}")
    for day, month, year in re.findall(rf"\b(\d{{1,2}})(?:st|nd|rd|th)? ({names})[a-z]*\.?,? (\d{{4}})\b", text, re.I):
        found.add(f"{year}-{MONTHS[month.lower()]:02}-{int(day):02}")
    return found


def states_a_fact(item: str, chunks: dict[str, Chunk]) -> bool:
    """missing_information has no citations, so it may not diagnose, advise, or deny what a note documents."""
    if re.search(r"\b(?:patient|PT-\d+) (?:has|have|had|is|was|should|needs|takes)\b(?! (?:no|not)\b)", item, re.I):
        return not re.match(r"\W*(?:whether|if)\b", item, re.I) and not NEGATION.search(item)
    topic = set(tokenize(PATIENT_RE.sub(" ", item))) - TASK_TERMS - CHART_TERMS - FILLER
    return bool(NEGATION.search(item) and topic) and any(
        topic <= set(tokenize(part)) and not any(p.search(part) for p in (NEGATION, UNCERTAIN, NOT_CURRENT))
        for c in chunks.values() if c.doc_type == "clinical_note" and not WEAK_SECTION.search(c.section)
        for s in split_sentences(c.text) for part in findings(c, s))


def check_grounding(ans: ModelAnswer, chunks: dict[str, Chunk], tools: list[ToolCall],
                    patient: str | None, query: str = "") -> list[str]:
    """Return readable problems; an empty list means every rule passed."""
    problems: list[str] = []
    good_tools = {t.ref: t for t in tools if t.ok}
    looked_up = {c for t in good_tools.values() if t.name == "icd10_lookup"
                 for c in find_codes(json.dumps(t.output))}
    if ans.status == "insufficient_context" and ans.claims:
        problems.append("[status_mismatch] status is insufficient_context, so claims must be empty.")
    if ans.status != "insufficient_context" and not ans.claims:
        problems.append(f"[status_mismatch] status is {ans.status}, so at least one claim is required.")
    if ans.status != "answered" and not ans.missing_information:
        problems.append("[status_mismatch] say in missing_information what is needed.")

    # missing_information may name what is absent, but must not smuggle in outside facts.
    sources = " ".join([query] + [f"{c.title} {c.text}" for c in chunks.values()]
                       + [t.arguments + json.dumps(t.output) for t in tools])
    for item in ans.missing_information:
        if (patient_ids(item) - {patient} or find_codes(item) - find_codes(sources)
                or find_numbers(item) - find_numbers(sources)):
            problems.append("[missing_info_unsourced] missing_information contains a patient, code or number "
                            "that appears in no source.")
        elif patient and states_a_fact(item, chunks):
            problems.append("[missing_info_states_fact] missing_information must only name what is missing. "
                            "Put facts in claims, with evidence.")
    asked_dates = dates_in(query)
    facts = []
    for n, claim in enumerate(ans.claims, 1):
        found: list[str] = []
        f = gather(claim, chunks, good_tools, looked_up, patient, found)
        facts.append(f)
        found += check_claim(f)
        for ref in claim.tool_refs:
            used = ISO_DATE.findall(good_tools[ref].arguments) if ref in good_tools else []
            if asked_dates and set(used) - asked_dates:
                found.append("[wrong_date] coverage was checked for a date other than the one asked about.")
        claim.meat = shown_meat(f)   # drop labels that the quote does not show
        problems += [p.replace("] ", f"] Claim {n}: ", 1) for p in found]
    # "The code for pneumonia is J18.9" is true, but alone it hides what this patient's note says.
    if patient and facts and not any(f.notes for f in facts) and any(is_definition(f.text, f.codes) for f in facts):
        problems.append("[note_required] also say what the patient's note shows about this diagnosis, with a quote.")
    return list(dict.fromkeys(problems))


def rule_names(problems: list[str]) -> list[str]:
    return [m.group(1) if (m := re.match(r"\[(\w+)\]", p)) else "bad_format" for p in problems]
