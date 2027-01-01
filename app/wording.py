"""Word patterns used by the grounding rules: does a sentence say yes, no, maybe or "used to"?

This is pattern matching, not language understanding. It is kept in one file so the limits are
easy to see and so it can be replaced by an entailment model later.
"""
import re

NEGATION = re.compile(r"\b(not|no|nor|neither|cannot|never|without|denies|denied|negative|absent)\b|n't", re.I)
NEGATIVE_CLAIM = re.compile(NEGATION.pattern + r"|\bunsupported\b|\blacks?\b", re.I)
UNCERTAIN = re.compile(
    r"\b(possible|possibly|probable|probably|suspected|suspicion|suspicious|likely|questionable|rule[ -]?out|"
    r"concern(?:s|ing)? for|consistent with|compatible with|evaluate for|screening for|at risk (?:for|of)|risk of|presumed|presumptive|versus|vs|r/o|"
    r"working diagnosis|differential)\b", re.I)
NOT_CURRENT = re.compile(
    r"\b(history of|h/o|family history|mother|father|brother|sister|sibling|grandmother|grandfather|aunt|uncle|"
    r"maternal|paternal|in (?:19|20)\d\d|resolved|in remission|status post|"
    r"ruled out)\b", re.I)
PAST_TENSE = re.compile(r"\b(history|past|previous|previously|former|formerly|resolved|mother|father|family|had|quit|was|were|"
                        r"in (?:19|20)\d\d)\b", re.I)   # the claim itself says it is not current
WEAK_SECTION = re.compile(r"problem list|\bpmh\b|past (?:medical )?history|medical history|family history", re.I)

# A claim that a diagnosis holds or may be billed, as opposed to a plain fact from the chart.
SUPPORT = re.compile(r"\b(supported|HCC|submittable|confirmed|(?:can|may|should|must) be (?:coded|submitted|reported))\b", re.I)
_YES = re.compile(
    r"\b(?:is|are|was|were|be|been)\s+(?:\w+ly\s+|also\s+|both\s+)?"
    r"(?:supported|submitted|submittable|coded|reported|confirmed|valid|correct|appropriate)\b"
    r"|\b(?:supports?|applies|apply|fits?)\b", re.I)
_NO = re.compile(
    r"(?:\b(?:not|never|cannot|neither|nor)\b|n't)(?:\s+\w+){0,3}?\s+(?:support|submit|cod|report|document|confirm|"
    r"evaluat|assess|treat|diagnos|mention|meet|have|appear|show|appl|list|appropriate|valid|fit)"
    r"|\bunsupported\b|\black(?:s|ing)?\b"
    r"|\b(?:no|neither|none)\b[^,;.]{0,40}\b(?:support|evidence|meat|evaluat|assess|treat|document|mention|diagnos)"
    r"|\bonly\b[^,;.]{0,40}\bproblem list", re.I)
_SIDE_NOTE = re.compile(r"\b(?:without|with no)\b(?:(?!\b(?:is|are|was|were|must|can|cannot|should|so|and|but)\b)[^,;.])*", re.I)   # "diabetes without complications"

MUST = re.compile(r"\b(must|required|requires|need(?:s|ed)?)\b", re.I)
NEED_NOT = re.compile(
    r"(?:\b(?:not|no|never)\b|n't)\s+(?:\w+\s+)?(?:need|required|require|necessary|mandatory)\b|\bneed not\b|\boptional\b"
    r"|\bwithout\b[^,;.]{0,25}\b(?:review|approval|check)", re.I)

# Words that change how serious or complicated a condition is. They must be in the quote.
SPECIFIER = re.compile(
    r"\b(acute|decompensated|severe|exacerbation|uncontrolled|unstable|worsening|metastatic|recurrent|end[ -]stage|"
    r"neuropathy|retinopathy|hyperglycemia|insulin|sepsis|respiratory failure|increased)\b", re.I)

COVERAGE = re.compile(r"\b(?:was|is|were|not|has|had|have|active|lost|no)\s+(?:\w+\s+)?(?:covered|coverage|eligible|enrolled)\b", re.I)

# What each MEAT element usually looks like in a note.
MEAT_CUES = {
    "monitored": re.compile(r"\b(stable|controlled|monitor\w*|repeat|recheck|follow-up|previously|daily weights|"
                            r"worsen\w*|improv\w*|persistent|symptoms?)\b", re.I),
    "evaluated": re.compile(r"\b(shows?|showed|percent|results?|echocardiogram|spirometry|x-ray|exam\w*|eGFR|HbA1c|"
                            r"blood pressure|NYHA|reviewed|\d+/\d+)\b", re.I),
    "assessed": re.compile(r"\b(stable|controlled|compensated|decompensated|stage|class|chronic|severity)\b", re.I),
    "treated": re.compile(r"\b(continue\w*|start\w*|renew\w*|reduce\w*|increase\w*|prescrib\w*|refill\w*|treat\w*|"
                          r"therapy|inhaler|medication|metformin|\d+ ?mg|controlled on|given|counselled)\b", re.I),
}


_SUPPORT_NO = re.compile(r"(?:\b(?:not|cannot|never)\b|n't)\s+(?:be\s+)?(?:\w+ly\s+)?(?:support|submit|cod|report|confirm|valid|appl)", re.I)


def says_yes(text: str) -> bool:
    """Does the first verdict in the sentence say yes?
    Yes: "X is supported and there is no doubt". No: "must not be coded; the symptom should be coded"."""
    no = _SUPPORT_NO.search(text)
    for m in _YES.finditer(text[: no.start()] if no else text):
        clause = re.split(r"[,;]|\b(?:and|but|while|so)\b", text[: m.start()])[-1]
        if not re.search(r"\b(no|not|neither|nor|none|never|nothing|cannot)\b|n't", clause, re.I):
            return True
    return False


def is_denial(text: str, asserts: bool) -> bool:
    """Is the claim itself a "no"? A stray "no" or "without" elsewhere in it does not count."""
    if asserts:
        return not says_yes(text) and bool(_NO.search(_SIDE_NOTE.sub(" ", text)))
    return bool(NEGATIVE_CLAIM.search(_SIDE_NOTE.sub(" ", text)))


def denies_condition(text: str) -> bool:
    """A "no" about the diagnosis itself, not about a missing detail such as a dose."""
    return bool(re.search(r"(?:\b(?:not|cannot|never)\b|n't)(?:\s+\w+){0,2}?\s+(?:support|submit|cod|have|document|confirm|diagnos|qualif)"
                          r"|\bunsupported\b|\bno meat\b|\bno\b(?:\s+\w+){0,2}\s+(?:support|diagnosis)", text, re.I))
