"""Draw the passages the evaluation questions were written from.

This is the exact procedure used on 2026-11-17 (it was first run inline and saved as a
script after the outside review). It reproduces eval/sample_us.jsonl byte for byte
**from corpus version 1** (the corpus as built before 2026-11-22, where each appendix and
supplement was one document). Later corpus versions split those into comment-level
documents, so re-running this on a newer corpus draws different passages; the frozen
question file does not change.

    python scripts/sample_passages.py --check     # verify against eval/sample_us.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from regsearch.corpus import load_docs, split  # noqa: E402

INTERP = ("Supplement", "Commentary", "Interpretation")
SEED = 2026


def draw(corpus: Path) -> list[dict]:
    docs = load_docs(corpus)
    passages = [p for d in docs for p in split(d, 180)]
    title = {d.doc_id: d.title for d in docs}

    def ok(p):  # long enough to ask about, and not an empty "[Reserved]" stub
        return len(p.text.split()) >= 60 and "Reserved" not in p.text[:80]

    interp = [p for p in passages if ok(p) and any(w in title[p.doc_id] for w in INTERP)]
    rules = [p for p in passages if ok(p) and not any(w in title[p.doc_id] for w in INTERP)]
    rng = random.Random(SEED)
    pick = rng.sample(rules, 60) + rng.sample(interp, 40)  # stratified: 60 rule, 40 interpretation
    rng.shuffle(pick)
    return [{"qid": f"us{i + 1:03d}", "style": "keyword" if i % 2 == 0 else "paraphrase",
             "doc_id": p.doc_id, "pid": p.pid, "text": p.text} for i, p in enumerate(pick)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, default=ROOT / "data" / "corpus_us.jsonl")
    ap.add_argument("--check", action="store_true", help="compare with eval/sample_us.jsonl")
    a = ap.parse_args()
    rows = draw(a.corpus)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if a.check:
        same = text == (ROOT / "eval" / "sample_us.jsonl").read_text(encoding="utf-8")
        print("identical to eval/sample_us.jsonl" if same else "DIFFERENT from eval/sample_us.jsonl")
        return 0 if same else 1
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
