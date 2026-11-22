"""Documents and the passages they are split into.

A circular is split into passages of a few paragraphs each, keeping RBI's own paragraph
numbers where it has them, so every search result can be cited as
"circular RBI/2024-25/12, para 4" and checked by a person.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Doc:
    doc_id: str          # stable id, e.g. the RBI reference number
    title: str
    date: str            # YYYY-MM-DD
    url: str
    text: str


@dataclass(frozen=True)
class Passage:
    pid: str             # "<doc_id>#<n>"
    doc_id: str
    para: str            # RBI's paragraph label(s) if found, else "block n"
    text: str


PARA_LABEL = re.compile(r"^\s*\(?((?:\d{1,2})(?:\.\d{1,2}){0,3}|[ivx]{1,5}|[a-z])\)?[.)]\s+", re.I)


def split(doc: Doc, max_words: int = 180) -> list[Passage]:
    """Split on blank lines, then merge neighbouring blocks until a passage would pass
    ``max_words``. A single block longer than that is cut at sentence ends."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", doc.text) if b.strip()]
    pieces: list[str] = []
    for b in blocks:
        if len(b.split()) <= max_words:
            pieces.append(b)
            continue
        cur: list[str] = []
        for sent in re.split(r"(?<=[.;:])\s+", b):
            if cur and len(" ".join(cur + [sent]).split()) > max_words:
                pieces.append(" ".join(cur))
                cur = []
            cur.append(sent)
        if cur:
            pieces.append(" ".join(cur))

    out: list[Passage] = []
    cur, labels = [], []
    for i, p in enumerate(pieces):
        if cur and len(" ".join(cur + [p]).split()) > max_words:
            out.append(_passage(doc, len(out), cur, labels))
            cur, labels = [], []
        cur.append(p)
        m = PARA_LABEL.match(p)
        labels.append(m.group(1) if m else "")  # unlabelled text gets no invented number
    if cur:
        out.append(_passage(doc, len(out), cur, labels))
    return out


def _passage(doc: Doc, n: int, parts: list[str], labels: list[str]) -> Passage:
    real = [x for x in labels if x]
    para = "" if not real else (real[0] if len(real) == 1 else f"{real[0]} to {real[-1]}")
    return Passage(f"{doc.doc_id}#{n}", doc.doc_id, para, "\n\n".join(parts))


def load_docs(path: Path) -> list[Doc]:
    with open(path, encoding="utf-8") as f:
        return [Doc(**json.loads(line)) for line in f if line.strip()]


def save_docs(docs: list[Doc], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(asdict(d), ensure_ascii=False) + "\n")
