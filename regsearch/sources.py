"""Where documents come from, one adapter per country.

US     The official eCFR API (ecfr.gov), which publishes the US Code of Federal Regulations
       for programs to read. Public domain. Each regulation section becomes one document.
India  RBI circulars and Master Directions saved by a person into a local folder as PDF or
       HTML. rbi.org.in refuses automated downloads, so this project never fetches from it;
       it only reads files someone saved by hand.
"""
from __future__ import annotations

import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from .corpus import Doc

ECFR = "https://www.ecfr.gov/api/versioner/v1"
USER_AGENT = "regsearch-research/0.1 (offline search evaluation)"


def _get(url: str, timeout: int = 120, accept: str = "application/json") -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": accept})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def ecfr_latest_date(title: int) -> str:
    import json
    titles = json.loads(_get(f"{ECFR}/titles.json"))["titles"]
    return next(t["up_to_date_as_of"] for t in titles if t["number"] == title)


def fetch_ecfr_part(title: int, part: int, date: str, raw_dir: Path, pause: float = 2.0) -> Path:
    """Download one part's full XML once; later runs reuse the saved copy."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = raw_dir / f"title{title}_part{part}_{date}.xml"
    if not out.exists():
        data = _get(f"{ECFR}/full/{date}/title-{title}.xml?part={part}", accept="application/xml")
        tmp = out.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(out)
        time.sleep(pause)  # be gentle with a public service
    return out


GOVINFO = "https://www.govinfo.gov/bulkdata/ECFR"


def fetch_govinfo_title(title: int, raw_dir: Path) -> Path:
    """Download one whole CFR title from GovInfo's bulk-data site (the official place
    for programs to download it). Saved once; later runs reuse the file."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = raw_dir / f"ECFR-title{title}.xml"
    if not out.exists():
        req = urllib.request.Request(f"{GOVINFO}/title-{title}/ECFR-title{title}.xml",
                                     headers={"User-Agent": USER_AGENT, "Accept": "application/xml"})
        tmp = out.with_suffix(".tmp")
        with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.replace(out)
    return out


def parse_title_parts(xml_path: Path, title: int, parts: set[int], date: str) -> list[Doc]:
    """Stream the whole-title file and keep only the wanted parts, so memory stays small."""
    docs: list[Doc] = []
    for _, el in ET.iterparse(xml_path, events=("end",)):
        if el.get("TYPE") != "PART":
            continue
        try:
            n = int(el.get("N", ""))
        except ValueError:
            el.clear()
            continue
        if n in parts:
            docs += _sections(el, title, n, date)
        el.clear()
    return docs


def _text(el: ET.Element) -> str:
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def parse_ecfr_part(xml_path: Path, title: int, part: int, date: str) -> list[Doc]:
    return _sections(ET.parse(xml_path).getroot(), title, part, date)


def _sections(root: ET.Element, title: int, part: int, date: str) -> list[Doc]:
    """One document per section (and per appendix / supplement section), paragraphs kept
    apart by blank lines so the splitter can see the (a), (b)(1) structure."""
    docs: list[Doc] = []
    for el in root.iter():
        typ = el.get("TYPE")
        if typ not in ("SECTION", "APPENDIX"):
            continue
        head = el.find("HEAD")
        heading = _text(head) if head is not None else el.get("N", "")
        paras = [_text(p) for p in el if p.tag in ("P", "FP", "HD1", "HD2", "HD3", "NOTE", "EXTRACT") and _text(p)]
        if not paras:
            continue
        # the XML writes section numbers as "§ 1005.7"; ids and links use "1005.7"
        n = re.sub(r"[^0-9A-Za-z.\- ]", "", el.get("N", "")).strip()
        if typ == "SECTION":
            doc_id = f"{title} CFR {n}"
            url = f"https://www.ecfr.gov/current/title-{title}/part-{part}/section-{n}"
        else:
            # appendices and supplements often carry no number; name them by their heading,
            # e.g. "12 CFR Supplement I to Part 1026" (the part before the dash)
            label = re.split(r"\s*[—–-]\s*", heading, maxsplit=1)[0].strip() or n or "Appendix"
            doc_id = f"{title} CFR {label}"
            url = f"https://www.ecfr.gov/current/title-{title}/part-{part}"
        docs.append(Doc(doc_id, heading, date, url, "\n\n".join(paras)))
    return docs


def load_local_folder(folder: Path, country_label: str = "RBI") -> list[Doc]:
    """Read PDFs and HTML files a person saved. The file name (without extension) is the
    document id; put the circular number in it, e.g. 'RBI_2024-25_12.pdf'."""
    docs = []
    for f in sorted(folder.iterdir()):
        suffix = f.suffix.lower()
        if suffix == ".pdf":
            import fitz  # PyMuPDF, only needed for this adapter
            with fitz.open(f) as pdf:
                text = "\n\n".join(page.get_text("text") for page in pdf)
        elif suffix in (".html", ".htm"):
            from html.parser import HTMLParser

            class _T(HTMLParser):
                def __init__(self):
                    super().__init__()
                    self.parts: list[str] = []

                def handle_data(self, d):
                    self.parts.append(d)

            t = _T()
            t.feed(f.read_text(encoding="utf-8", errors="replace"))
            text = "\n".join(t.parts)
        else:
            continue
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        title = next((ln.strip() for ln in text.splitlines() if len(ln.strip()) > 20), f.stem)
        docs.append(Doc(f"{country_label} {f.stem}", title[:200], "", f.as_uri(), text))
    return docs
