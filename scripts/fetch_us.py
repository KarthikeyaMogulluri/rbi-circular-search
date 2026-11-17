"""Download Title 12 (Banks and Banking) from GovInfo's official bulk-data site, keep five
consumer-banking regulations, and build the document file the search reads.
(ecfr.gov sends automated clients to an unblock page, so it is not used.)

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
from regsearch.sources import fetch_govinfo_title, parse_title_parts  # noqa: E402

PARTS = {1002: "Regulation B", 229: "Regulation CC", 1030: "Regulation DD", 1005: "Regulation E",
         1026: "Regulation Z"}


def main() -> int:
    raw = ROOT / "data" / "raw"
    path = fetch_govinfo_title(12, raw)
    import time
    date = time.strftime("%Y-%m-%d", time.gmtime(path.stat().st_mtime))  # download date
    docs = parse_title_parts(path, 12, set(PARTS), date)
    by_part: dict[str, int] = {}
    for d in docs:
        part = d.url.split("/part-")[1].split("/")[0]
        by_part[part] = by_part.get(part, 0) + 1
    for part, name in PARTS.items():
        print(f"{name} (part {part}): {by_part.get(str(part), 0)} sections", flush=True)
    out = ROOT / "data" / "corpus_us.jsonl"
    save_docs(docs, out)
    words = sum(len(d.text.split()) for d in docs)
    print(f"{path.stat().st_size / 2**20:.1f} MB title file -> {len(docs)} documents, {words:,} words -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
