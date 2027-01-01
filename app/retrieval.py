"""In-memory vector store: TF-IDF vectors, cosine similarity and query coverage.

Coverage is the share of the query's IDF weight found in a chunk. Words the corpus
has never seen count against it, so off-topic questions score low in absolute terms.
That is what makes a fixed refusal threshold workable.
"""
import math
import re
from collections import Counter
from dataclasses import dataclass

from . import config
from .chunking import Chunk
from .text import PATIENT_RE

STOPWORDS = set("""a an and are as at be been before by can could did do does for from had has have how i if in
is it its me my of on or our please should show tell that the their them then there these they this to was we were
what when which who why will with would you your patient patients""".split())

# Clinical shorthand that exact word matching would miss.
ABBREVIATIONS = {
    "ckd": "chronic kidney disease", "copd": "chronic obstructive pulmonary disease",
    "t2dm": "type 2 diabetes mellitus", "chf": "congestive heart failure",
    "htn": "hypertension", "renal": "kidney", "a1c": "hba1c", "gfr": "egfr", "hfref": "systolic heart failure", "lvef": "left ventricular ejection fraction",
    "codes": "code", "coded": "code", "coding": "code",
    "smoker": "smoking", "salt": "sodium",
    "submission": "submit", "submitted": "submit", "submitting": "submit",
}

def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for word in re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)?", text.lower()):
        for part in ABBREVIATIONS.get(word, word).split():
            if part in STOPWORDS:
                continue
            for suffix in ("ing", "ed", "es", "s"):   # light stemming
                if part.endswith(suffix) and len(part) - len(suffix) >= 4:
                    part = part[: -len(suffix)]
                    break
            tokens.append(part)
    return tokens


# Words about the coding task, not the patient. Notes never contain them, so they would
# only lower the score of the right note. They are ignored when searching notes.
TASK_TERMS = set(tokenize("icd 10 icd10 cm code hcc fit support submit document risk adjustment"))
# Words that ask about the chart as a whole. They match nothing useful by themselves.
CHART_TERMS = set(tokenize("""covered coverage cover eligible eligibility active plan member condition conditions
diagnosis diagnoses medication medications medicine drug taking summarize summarise summary overview chart note
notes visit date applies apply problem problems list every each anything everything evaluate evaluated reviewed"""))
# A policy question with one of these is on topic even when its other words match badly.
DOMAIN_TERMS = set(tokenize("code codes coding visit visits submit submitted claim insurer hcc icd icd10 coder coders diagnosis diagnoses payer audit encounter telehealth meat radv bill billing probable suspected"))
# Everyday words for what the policies call something else.
OTHER_WORDS = {"telehealth audio": r"\b(?:tele)?phone\b(?! number)|\bcalls?\b", "telehealth video": r"\bzoom\b|\bonline\b|\bvirtual\b",
               "deletion discovery unsupported": r"\b(?:delete|remove|withdraw|undo|mistake|wrong)\b"}
ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class Hits(list):
    """Search results. left_out is true if the word budget forced us to drop some."""
    left_out = False


class VectorStore:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        docs = [tokenize(f"{c.title} {c.section} {c.text}") for c in chunks]
        self.n = len(docs)
        self.df = Counter(t for d in docs for t in set(d))
        self.vectors = [self._vector(d) for d in docs]

    def _idf(self, term: str) -> float:
        return math.log((self.n + 1) / (self.df.get(term, 0) + 1)) + 1

    def _vector(self, tokens: list[str]) -> dict[str, float]:
        vec = {t: (1 + math.log(n)) * self._idf(t) for t, n in Counter(tokens).items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def _score(self, query: list[str], i: int) -> float:
        if not query:
            return 0.0
        qv, dv = self._vector(query), self.vectors[i]
        cosine = sum(w * dv.get(t, 0.0) for t, w in qv.items())
        terms = set(query)
        coverage = sum(self._idf(t) for t in terms if t in dv) / sum(self._idf(t) for t in terms)
        return 0.5 * cosine + 0.5 * coverage

    def patients(self) -> set[str]:
        return {c.patient_id for c in self.chunks if c.patient_id}

    def _rank(self, tokens: list[str], keep, min_score: float) -> list[Hit]:
        if not tokens:
            return []
        hits = [Hit(c, round(self._score(tokens, i), 3)) for i, c in enumerate(self.chunks) if keep(c)]
        return sorted((h for h in hits if h.score >= min_score), key=lambda h: -h.score)

    def search(self, query: str, patient_id: str | None) -> list[Hit]:
        """Return relevant chunks. Clinical notes are searched only for the named patient."""
        tokens = tokenize(ISO_DATE.sub(" ", PATIENT_RE.sub(" ", query)))
        if re.search(r"\b(?:kidney|renal) function\b", query, re.I):
            tokens.append("egfr")   # the lab result that measures it
        if not patient_id and DOMAIN_TERMS & set(tokens):
            tokens += [t for words, said in OTHER_WORDS.items() if re.search(said, query, re.I) for t in tokenize(words)]
        is_policy = lambda c: c.doc_type == "policy"
        notes: list[Hit] = []
        skipped = False
        policies = self._rank(tokens, is_policy, config.MIN_SCORE)[: config.TOP_K_POLICY]
        if not policies and not patient_id and DOMAIN_TERMS & set(tokens):
            # Word matching alone would refuse "What happens if a coder is inaccurate?". The scores
            # are nearly tied here, so send every policy section that shares a word (the word budget
            # still applies) and let the model decide whether one answers it.
            policies = self._rank(tokens, is_policy, 0.01)
        if patient_id:
            is_note = lambda c: c.doc_type == "clinical_note" and c.patient_id == patient_id
            topic = [t for t in tokens if t not in TASK_TERMS | CHART_TERMS]
            about_chart = len(topic) < len(tokens)   # asks about codes, support or the chart as a whole
            notes = self._rank(topic, is_note, config.MIN_SCORE_NOTE)[: config.TOP_K_NOTES]
            if not notes:
                # A miss may only mean different wording (carvedilol vs "beta blocker"). The chart
                # is small, so let the model read it instead of claiming the fact is absent.
                chart = sorted((c for c in self.chunks if is_note(c)),
                               key=lambda c: not c.section.lower().startswith("assessment"))
                notes = [Hit(c, 0.0) for c in chart][: config.TOP_K_CHART]   # 0: sent without a match
                skipped = len(chart) > len(notes)
            if notes:
                # A matched note brings its own assessment and results, which show whether the condition
                # was actually evaluated. A question about codes or support gets the assessment of every
                # visit, because one visit may only list what another visit assessed. Every patient
                # question also carries the core standard.
                docs = {h.chunk.doc_id for h in notes}
                seen = {h.chunk.chunk_id for h in notes + policies}
                # Symptoms are written in the history, and "what to code instead" is about symptoms too.
                symptoms = re.search(r"\b(?:symptoms?|signs|complain\w*|instead)\b", query, re.I)
                extra = [Hit(c, round(self._score(topic or tokens, i), 3)) for i, c in enumerate(self.chunks)
                         if c.chunk_id not in seen and (c.core or (
                             c.doc_id in docs and c.section.lower().startswith(("assessment", "results"))) or (
                             about_chart and is_note(c) and c.section.lower().startswith("assessment")) or (
                             symptoms and is_note(c) and c.section.lower().startswith(("history", "reason for visit"))))]
                notes += extra
        kept, words = Hits(), 0
        kept.left_out = skipped
        # The core standard goes in first, so that a tight budget cannot drop it.
        for hit in sorted(notes + policies, key=lambda h: (not (patient_id and h.chunk.core), -h.score)):
            size = len(hit.chunk.text.split())
            if words + size > config.CONTEXT_MAX_WORDS:
                kept.left_out = True
                continue
            words += size
            kept.append(hit)
        kept.sort(key=lambda h: -h.score)
        return kept
