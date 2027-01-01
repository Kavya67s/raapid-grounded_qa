"""Load documents and split them into citable chunks.

Strategy: split on section headings first, because in clinical notes the section
changes the meaning ("Problem list" is weaker evidence than "Assessment and plan").
Then pack whole sentences up to CHUNK_MAX_WORDS, repeating the last sentence of the
previous chunk so that a fact and its qualifier are less likely to be separated.
Only retrieved chunks reach the prompt, within a word budget. A very short note can fit in full.
"""
import re
from dataclasses import dataclass
from pathlib import Path

from . import config


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    doc_type: str          # "clinical_note" or "policy"
    patient_id: str | None
    title: str
    section: str
    text: str
    core: bool = False     # a standard that applies to every patient question


BULLET = re.compile(r"(?m)^\s*(?:[-*•]|\d{1,2}[.)])\s+")


def split_sentences(text: str) -> list[str]:
    """Each bullet is its own sentence, so a "no" in one bullet cannot change the meaning of the next."""
    flat = " ".join(BULLET.sub("\n• ", text).split())
    return [s for s in re.split(r"(?<=[.!?])(?<!\bDr\.)(?<!\bMr\.)(?<!\bMs\.)(?<!\bMrs\.)\s+(?=[A-Z0-9]|eGFR\b|pH\b)|\s+(?=• )", flat) if s]


def pack_sentences(sentences: list[str], max_words: int, overlap: int) -> list[str]:
    pieces: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        words = sentence.split()
        if len(words) > max_words:  # a single huge "sentence", e.g. a pasted table
            if current:
                pieces.append(" ".join(current))
                current = []
            pieces += [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]
            continue
        if current and sum(len(s.split()) for s in current) + len(words) > max_words:
            pieces.append(" ".join(current))
            current = current[-overlap:] if overlap else []
            if sum(len(s.split()) for s in current) + len(words) > max_words:
                current = []
        current.append(sentence)
    if current:
        pieces.append(" ".join(current))
    return pieces


def chunk_document(raw: str) -> list[Chunk]:
    header, _, body = raw.partition("\n\n")
    meta = dict(line.split(": ", 1) for line in header.splitlines() if ": " in line)
    chunks: list[Chunk] = []
    intro, *blocks = re.split(r"(?m)^## ", body)
    for block in ([f"Note\n{intro}"] if intro.strip() else []) + blocks:   # text before any heading is kept
        section, _, text = block.partition("\n")
        for piece in pack_sentences(split_sentences(text), config.CHUNK_MAX_WORDS,
                                    config.CHUNK_OVERLAP_SENTENCES):
            chunks.append(Chunk(f"{meta['doc_id']}#{len(chunks) + 1}", meta["doc_id"], meta["type"],
                                meta.get("patient_id"), meta["title"], section.strip(), piece, meta.get("core") == "true"))
    if not chunks:
        raise ValueError(f"{meta.get('doc_id', 'document')} has no text")
    return chunks


def load_corpus(folder: Path = config.ROOT / "data" / "corpus") -> list[Chunk]:
    return [c for path in sorted(folder.glob("*.md")) for c in chunk_document(path.read_text(encoding="utf-8"))]
