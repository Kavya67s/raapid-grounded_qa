"""Redact obvious direct identifiers before text leaves the service.

Regexes catch formatted identifiers only, not names or addresses. Real data needs a
proper de-identification service as well (see the architecture note).
"""
import re

_DATE = (r"(?:[\d/.-]{6,10}|[A-Za-z]{3,9}\.? \d{1,2}(?:st|nd|rd|th)?,? \d{4}|"
         r"\d{1,2}(?:st|nd|rd|th)?(?: of)? [A-Za-z]{3,9}\.?,? \d{4})")
PATTERNS = {
    "EMAIL": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "MRN": re.compile(r"\bMRN\b[\s:#=-]*(?:is |number |no\.? )?[A-Z]{0,3}-?\d{4,}\b", re.I),
    "DOB": re.compile(r"\b(?:dob|date of birth|born(?: on)?)\b(?: is| was)?[:=\s-]*" + _DATE, re.I),
    "MEDICARE ID": re.compile(r"\b[1-9][AC-HJKMNP-RT-Y][AC-HJKMNP-RT-Y0-9]\d-?[AC-HJKMNP-RT-Y][AC-HJKMNP-RT-Y0-9]\d-?"
                              r"[AC-HJKMNP-RT-Y]{2}\d{2}\b", re.I),
    "PHONE": re.compile(r"(?<![\w-])(?:\+?\d{1,3}[ .-]?)?\(?\d{3}\)?[ .-]?\d{3}[ .-]?\d{4}(?![\w-])"),
    "SHORT PHONE": re.compile(r"(?<![\w-])\d{3}-\d{4}(?![\w-])"),
    "SSN": re.compile(r"(?<![\w-])\d{3}[ -]?\d{2}[ -]?\d{4}(?![\w-])"),
}


def redact(text: str) -> tuple[str, list[str]]:
    found = []
    for label, pattern in PATTERNS.items():
        text, count = pattern.subn(f"[{label} REDACTED]", text)
        if count:
            found.append(label)
    return text, found
