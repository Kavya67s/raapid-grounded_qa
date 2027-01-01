"""Text clean-up shared by every entry point (queries, model output, tool arguments)."""
import re

_LOOKALIKES = str.maketrans({**dict.fromkeys("‐‑‒–—−", "-"), **dict.fromkeys("‘’", "'"),
                             **dict.fromkeys("“”", '"'), **dict.fromkeys("\u00a0\u202f\u2009", " ")})
PATIENT_RE = re.compile(r"\bPT-\d{4,6}\b")   # a longer number is an unknown patient, not a missing one
_UNIT = r"\s*(?:mg|mcg|g|ml|units?|iu|steps|calories|kcal|days?|hours?|times|wbc|platelets|cells)\b"   # "1500 mg" is a dose, not a patient
_WRITTEN = re.compile(r"\b(?:PT[\s_#.:-]{0,2}|patients?\s*(?:(?:ID|no\.?|number)\s*[:#]?|[:#])\s*|patients?\s+(?!(?:19|20)\d\d\b))"
                      r"(\d{4,6})\b(?!" + _UNIT + ")", re.I)
_SECOND = re.compile(r"(\bPT-\d{4,6}\s*(?:,|/|and|or|vs\.?|&|with)\s*)(?!(?:19|20)\d\d\b)(\d{4})\b"
                     r"(?!-|" + _UNIT + ")", re.I)   # "PT-1001 and 1002"


def clean(text: str) -> str:
    """Replace look-alike punctuation and invalid characters, and write patient IDs as PT-1234."""
    text = text.encode("utf-8", "replace").decode("utf-8").translate(_LOOKALIKES)
    return _SECOND.sub(r"\1PT-\2", _WRITTEN.sub(r"PT-\1", text))


def patient_ids(text: str) -> set[str]:
    return set(PATIENT_RE.findall(clean(text)))
