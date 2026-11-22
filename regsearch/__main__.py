"""Command line: python -m regsearch <command> ...

  ingest-india  read RBI PDFs/HTML saved by hand in data/inbox_india/ into data/corpus_india.jsonl
  build         split a corpus into passages and build the keyword (and, if a model is given, meaning) index
  query         search and print cited passages
  evaluate      score every searcher on a question file and write docs/RESULTS.md
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _index_dir(country: str) -> Path:
    return ROOT / "data" / f"index_{country}"


def build(country: str, model_dir: Path | None, max_words: int) -> None:
    from .corpus import load_docs, split
    from .dense import DenseIndex
    from .keyword import BM25
    corpus = ROOT / "data" / f"corpus_{country}.jsonl"
    docs = load_docs(corpus)
    passages = [p for d in docs for p in split(d, max_words)]
    out = _index_dir(country)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "keyword.pkl", "wb") as f:
        pickle.dump({"docs": docs, "passages": passages, "bm25": BM25([p.text for p in passages]),
                     "corpus_sha256": _sha(corpus)}, f)
    print(f"{len(docs)} documents, {len(passages)} passages")
    if model_dir:
        import time
        model = _model(str(model_dir))
        t0 = time.time()
        vecs = model.encode([p.text for p in passages])
        DenseIndex(vecs).save(out / "dense.npy")
        (out / "dense_model.txt").write_text(str(model_dir))
        print(f"embedded {len(passages)} passages with {model.name} in {time.time() - t0:.0f}s")


def _sha(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _model(spec: str):
    """'fastembed:<model name>' (ONNX, downloaded once into models/) or a folder path."""
    if spec.startswith("fastembed:"):
        from .dense import FastEmbedModel
        return FastEmbedModel(spec.split(":", 1)[1], ROOT / "models")
    from .dense import LocalSentenceModel
    return LocalSentenceModel(Path(spec))


def load(country: str):
    from .dense import DenseIndex
    d = _index_dir(country)
    with open(d / "keyword.pkl", "rb") as f:
        k = pickle.load(f)
    corpus = ROOT / "data" / f"corpus_{country}.jsonl"
    if k.get("corpus_sha256") != _sha(corpus):
        raise SystemExit(f"the index in {d} was built from a different corpus; run build again")
    dense = model = None
    if (d / "dense.npy").exists():
        dense = DenseIndex.load(d / "dense.npy")
        if len(dense.vectors) != len(k["passages"]):
            raise SystemExit("the meaning index does not match the passages; run build again with --model")
        model = _model((d / "dense_model.txt").read_text())
    return k, dense, model


def searchers(k, dense, model, depth: int = 50):
    from .dense import rrf
    bm = k["bm25"]
    out = {"keyword": lambda q: [i for i, _ in bm.search(q, depth)]}
    if dense is not None:
        def meaning(q):
            return [i for i, _ in dense.search(model.encode([q], is_query=True)[0], depth)]
        out["meaning"] = meaning
        out["hybrid"] = lambda q: [i for i, _ in rrf([out["keyword"](q), meaning(q)])]
    return out


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles default to cp1252
    ap = argparse.ArgumentParser(prog="python -m regsearch", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest-india")
    b = sub.add_parser("build")
    b.add_argument("--country", choices=["us", "india"], required=True)
    b.add_argument("--model", help="'fastembed:BAAI/bge-small-en-v1.5' or a folder of a sentence-embedding model")
    b.add_argument("--max-words", type=int, default=180)
    q = sub.add_parser("query")
    q.add_argument("--country", choices=["us", "india"], required=True)
    q.add_argument("--mode", default="hybrid")
    q.add_argument("-k", type=int, default=5)
    q.add_argument("text")
    e = sub.add_parser("evaluate")
    e.add_argument("--country", choices=["us", "india"], required=True)
    e.add_argument("--questions", type=Path, required=True)
    a = ap.parse_args(argv)

    if a.cmd == "ingest-india":
        from .corpus import save_docs
        from .sources import load_local_folder
        inbox = ROOT / "data" / "inbox_india"
        docs = load_local_folder(inbox)
        save_docs(docs, ROOT / "data" / "corpus_india.jsonl")
        print(f"{len(docs)} documents read from {inbox}")
        return 0
    if a.cmd == "build":
        build(a.country, a.model, a.max_words)
        return 0

    k, dense, model = load(a.country)
    s = searchers(k, dense, model)
    if a.cmd == "query":
        if a.mode not in s:
            raise SystemExit(f"unknown mode {a.mode!r}; available: {', '.join(s)}")
        mode = a.mode
        docs = {d.doc_id: d for d in k["docs"]}
        for rank, i in enumerate(s[mode](a.text)[:a.k], 1):
            p = k["passages"][i]
            d = docs[p.doc_id]
            cite = p.doc_id + (f", para {p.para}" if p.para else "")
            print(f"{rank}. {cite} — {d.title}\n   {d.url}\n   {p.text[:300]}...\n")
        return 0

    from .evaluate import check_labels, load_questions, run
    qs = load_questions(a.questions)
    broken = check_labels(qs, k["passages"])
    if broken:
        print(f"these questions' quotes match no passage, fix them first: {broken}")
        return 1
    res = run(s, qs, k["passages"])
    out = ROOT / "docs" / f"results_{a.country}.json"
    out.write_text(json.dumps(res, indent=2))
    for name, by_style in res["summary"].items():
        for style, m in by_style.items():
            print(f"{name:8s} {style:10s} n={m['questions']:3d} hit@1={m['hit@1']:.2f} hit@5={m['hit@5']:.2f} "
                  f"mrr={m['mrr']:.2f} (hit@5 95% CI {m['hit@5_ci'][0]:.2f}-{m['hit@5_ci'][1]:.2f})")
    for pair, r in res["paired"].items():
        print(f"{pair}: diff {r['mean_diff']:+.3f} CI {r['ci'][0]:+.3f}..{r['ci'][1]:+.3f}, "
              f"better on {r['better_on']}, worse on {r['worse_on']}, p {r['sign_test_p']:.3g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
