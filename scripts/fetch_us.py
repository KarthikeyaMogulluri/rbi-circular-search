"""Download five US consumer-banking regulations from the official eCFR API and build the
document file the search reads.

  Reg B   12 CFR 1002  equal credit opportunity
  Reg CC  12 CFR 229   funds availability, cheque collection
  Reg DD  12 CFR 1030  truth in savings
  Reg E   12 CFR 1005  electronic fund transfers
  Reg Z   12 CFR 1026  truth in lending

    python scripts/fetch_us.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from regsearch.corpus import save_docs  # noqa: E402
from regsearch.sources import ecfr_latest_date, fetch_ecfr_part, parse_ecfr_part  # noqa: E402

PARTS = {1002: "Regulation B", 229: "Regulation CC", 1030: "Regulation DD", 1005: "Regulation E",
         1026: "Regulation Z"}


def main() -> int:
    date = ecfr_latest_date(12)
    raw = ROOT / "data" / "raw" / "ecfr"
    docs = []
    for part, name in PARTS.items():
        path = fetch_ecfr_part(12, part, date, raw)
        got = parse_ecfr_part(path, 12, part, date)
        print(f"{name} (part {part}): {path.stat().st_size / 2**20:.1f} MB, {len(got)} sections", flush=True)
        docs += got
    out = ROOT / "data" / "corpus_us.jsonl"
    save_docs(docs, out)
    words = sum(len(d.text.split()) for d in docs)
    print(f"{len(docs)} documents, {words:,} words, as of {date} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
