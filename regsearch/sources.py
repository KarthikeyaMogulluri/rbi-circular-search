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


TEXT_TAGS = {"P", "FP", "FP-1", "FP-2", "FP-DASH", "NOTE", "EXTRACT", "FTNT"}
HEAD_TAGS = {"HD1", "HD2", "HD3"}


def _block(el: ET.Element) -> str:
    """Text of one body element. Tables keep their rows apart (cells joined by ' | ')."""
    if el.tag == "GPOTABLE" or el.find(".//GPOTABLE") is not None:
        rows = []
        for row in el.iter("ROW"):
            cells = [_text(c) for c in row if _text(c)]
            if cells:
                rows.append(" | ".join(cells))
        return "\n".join(rows)
    return _text(el)


def _body(el: ET.Element) -> list[ET.Element]:
    """Direct body elements of a section, looking one level into DIV wrappers (tables)."""
    out = []
    for c in el:
        if c.tag in TEXT_TAGS or c.tag in HEAD_TAGS or c.tag == "GPOTABLE":
            out.append(c)
        elif c.tag == "DIV" and c.find(".//GPOTABLE") is not None:
            out.append(c)
    return out


def _sections(root: ET.Element, title: int, part: int, date: str) -> list[Doc]:
    """One document per section; appendices and supplements are split into one document per
    comment heading, so a result cites e.g. "Supplement I to Part 1026, comment 6(b)(2)(v)"
    instead of a 400,000-word supplement. Paragraphs are kept apart by blank lines so the
    splitter can see the (a), (b)(1), 1., i. structure."""
    docs: list[Doc] = []
    seen: dict[str, int] = {}

    def add(doc_id: str, heading: str, url: str, paras: list[str]) -> None:
        paras = [p for p in paras if p]
        if not paras:
            return
        k = seen.get(doc_id, 0) + 1
        seen[doc_id] = k
        docs.append(Doc(doc_id if k == 1 else f"{doc_id} ({k})", heading, date, url, "\n\n".join(paras)))

    for el in root.iter():
        typ = el.get("TYPE")
        if typ not in ("SECTION", "APPENDIX"):
            continue
        head = el.find("HEAD")
        heading = _text(head) if head is not None else el.get("N", "")
        # the XML writes section numbers as "§ 1005.7"; ids and links use "1005.7"
        n = re.sub(r"[^0-9A-Za-z.\- ]", "", el.get("N", "")).strip()
        if typ == "SECTION":
            add(f"{title} CFR {n}", heading, f"https://www.ecfr.gov/current/title-{title}/part-{part}/section-{n}",
                [_block(p) for p in _body(el)])
            continue
        # appendices and supplements often carry no number; name them by their heading,
        # e.g. "12 CFR Supplement I to Part 1026" (the part before the dash)
        label = re.split(r"\s*[—–-]\s*", heading, maxsplit=1)[0].strip() or n or "Appendix"
        url = f"https://www.ecfr.gov/current/title-{title}/part-{part}"  # ecfr.gov links to the part
        section, sec_no, sub, paras = "", "", "", []

        def name() -> str:
            # "comment 19(e)(1)" when there is a comment heading, else the section it sits in
            # ("Section 1030.8"), else the heading itself ("B-1 Model Clauses ...")
            if sub:
                return f", comment {sub}" if COMMENT_REF.match(sub) else f", {sub}"
            return f", Section {sec_no}" if sec_no else ""

        def flush():
            add(f"{title} CFR {label}{name()}",
                " / ".join(x for x in (heading, section, sub) if x), url, paras)

        for p in _body(el):
            t = _text(p)
            if p.tag in HEAD_TAGS or (p.tag == "P" and len(t.split()) <= 15 and COMMENT_REF.match(t)):
                flush()
                if t.startswith("Section"):  # e.g. "Section 1026.20 Disclosure Requirements ..."
                    m = re.match(r"Section\s+(\d+\.\d+)", t)
                    section, sec_no, sub = t, (m.group(1) if m else ""), ""
                else:  # "19(e)(1) Provision of disclosures." or "Paragraph 20(a)(1)" -> 19(e)(1)
                    m = COMMENT_REF.match(t)
                    sub = m.group(2) if m else t[:60].rstrip(" .")
                paras = [t]  # the heading's words stay searchable
            else:
                paras.append(_block(p))
        flush()
    return docs


COMMENT_REF = re.compile(r"^(Paragraph\s+)?(\d+[A-Za-z]?(?:\([A-Za-z0-9]+\))+)")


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
