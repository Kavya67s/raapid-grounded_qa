"""Text clean-up shared by every entry point (queries, model output, tool arguments)."""
import re

_LOOKALIKES = str.maketrans({**dict.fromkeys("‐‑‒–—−", "-"), **dict.fromkeys("‘’", "'"),
                             **dict.fromkeys("“”", '"'), **dict.fromkeys("\u00a0\u202f\u2009", " ")})
PATIENT_RE = re.compile(r"\bPT-\d{4}\b")


def clean(text: str) -> str:
    """Replace look-alike punctuation and invalid characters, and write patient IDs as PT-1234."""
    text = text.encode("utf-8", "replace").decode("utf-8").translate(_LOOKALIKES)
    return re.sub(r"\b(?:PT[\s_#-]{0,2}|patient\s+#?)(\d{4})\b", r"PT-\1", text, flags=re.I)


def patient_ids(text: str) -> set[str]:
    return set(PATIENT_RE.findall(clean(text)))
