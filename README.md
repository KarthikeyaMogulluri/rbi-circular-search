# Regulation search with measured quality

Search over banking regulations where every answer is cited to a section and paragraph, and where search quality is **measured on questions with known answers** instead of assumed. Three searchers are compared on the same 100 questions: keyword (BM25, written out by hand), meaning-based (a small embedding model run on the CPU), and a hybrid of the two.

> **About the name.** The project was planned for RBI circulars, and the India side is built (`data/inbox_india/`, `python -m regsearch ingest-india`). But rbi.org.in refuses automated downloads, so no RBI document has been fetched by a script, and every number below is for **US banking rules**: Regulations B, CC, DD, E and Z (12 CFR parts 1002, 229, 1030, 1005, 1026), from GovInfo's official bulk-data site. The RBI side has not been evaluated yet.

## The result

100 questions, each answered by one randomly drawn passage. Half are worded like the rule ("What is the definition of a substitute check?"), and half are paraphrased the way a customer asks ("If I refinance with the same lender, how many days do I get to back out of the deal?").

**Right passage in the top 5** (95% bootstrap interval):

| Searcher | Worded like the rule | Paraphrased | All 100 |
|---|---|---|---|
| Keyword (BM25) | 92% (84-98) | **14%** (6-24) | 53% (43-63) |
| Meaning (bge-small-en-v1.5, ONNX) | 94% (86-100) | **46%** (32-60) | 70% (61-79) |
| Hybrid (reciprocal rank fusion) | 96% (90-100) | 42% (28-56) | 69% (60-78) |

All the measures (each 0-1, higher is better):

| Searcher | Questions | Right passage ranked 1st | In top 5 | In top 10 | Mean reciprocal rank | nDCG@10 |
|---|---|---|---|---|---|---|
| Keyword | worded like the rule | 0.74 | 0.92 | 0.96 | 0.82 | 0.84 |
| Keyword | paraphrased | 0.04 | 0.14 | 0.28 | 0.09 | 0.13 |
| Meaning | worded like the rule | 0.70 | 0.94 | 0.98 | 0.79 | 0.82 |
| Meaning | paraphrased | 0.20 | 0.46 | 0.56 | 0.31 | 0.35 |
| Hybrid | worded like the rule | 0.74 | 0.96 | 0.98 | 0.83 | 0.86 |
| Hybrid | paraphrased | 0.12 | 0.42 | 0.52 | 0.23 | 0.29 |

**Head to head, same questions** (paired; sign test on the questions where they differ):

| Comparison | Change in top-5 hit rate | Better on | Worse on | p |
|---|---|---|---|---|
| Meaning vs keyword | +17 points (+7 to +27) | 22 | 5 | 0.0015 |
| Hybrid vs keyword | +16 points (+9 to +24) | 17 | **1** | 0.00015 |
| Hybrid vs meaning | -1 point (-8 to +6) | 6 | 7 | 1.0 |

**What it means:**
- Keyword search is excellent when you already know the regulation's words, and close to useless when you don't.
- Meaning-based search triples the paraphrased hit rate and costs nothing on rule-worded questions.
- Hybrid is the safest default. Its top-5 hit rate is about the same as meaning-based search, and it does worse than keyword on only 1 question of 100.
- More than half of paraphrased questions still miss with every method. That is the headroom, not something to hide.

## How the test was kept honest

- **Passages drawn at random before any question was written.** Fixed seed, 60 from the rule text and 40 from the official interpretations. Each passage was assigned a style in advance (alternating) and got one question.
- **Answers recorded as exact quotes, not passage numbers.** A label is (section id, exact quote), so re-splitting the documents cannot silently break it. `evaluate` refuses to run if any quote matches no passage. That check caught a real mistake during the build: a stale index after the section ids changed.
- **Questions frozen in a git commit before any searcher was scored** (`eval/questions_us.jsonl`, SHA-256 `9d167469…c867`). No searcher has been tuned on them. Trying a bigger model or a reranker needs a new, separate question set; otherwise the score measures the tuning.
- **Paired comparisons.** The questions differ from each other far more than the searchers do, so searchers are compared question by question, not as two separate averages.
- **Stale-index guard.** The index records which corpus it was built from and refuses to load against a different one.

## Run it

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python scripts/fetch_us.py                       # downloads ECFR-title12.xml (37.7 MB) from GovInfo once
.venv/Scripts/python -m regsearch build --country us --model "fastembed:BAAI/bge-small-en-v1.5"
.venv/Scripts/python -m regsearch query --country us "how many days do I have to cancel a refinance"
.venv/Scripts/python -m regsearch evaluate --country us --questions eval/questions_us.jsonl
.venv/Scripts/python -m pytest -q                              # 10 tests
```

The model (about 65 MB) downloads once into `models/`; set `HF_HOME` to keep any other cache off the system drive. Embedding the 6,520 passages took about 13 minutes on this laptop's CPU. Each result prints its section, paragraph and an ecfr.gov link, so a person can check it.

**India:** save RBI circulars or Master Directions by hand into `data/inbox_india/` (instructions in that folder), then run `ingest-india` and `build --country india`. Reading PDFs needs `pymupdf`.

## How it works

| Piece | File | Notes |
|---|---|---|
| Sources | `regsearch/sources.py` | US: GovInfo bulk XML, streamed so only the five wanted parts are kept in memory. India: files a person saved. |
| Passages | `regsearch/corpus.py` | Splits on paragraphs, about 180 words, keeping the regulation's own labels ((a), (b)(1), 2.) for citations. |
| Keyword | `regsearch/keyword.py` | BM25 as one sparse matrix product. The tokenizer keeps references like `RBI/2024-25/12` whole and also indexes their parts. A test found that a search for "2024-25" missed it before. |
| Meaning | `regsearch/dense.py` | bge-small-en-v1.5 through fastembed/ONNX (no PyTorch). Questions get the model's query instruction; passages do not. |
| Hybrid | `regsearch/dense.py` | Reciprocal rank fusion, so the two searchers' different score scales do not matter. |
| Evaluation | `regsearch/evaluate.py` | Hit@1/5/10, MRR, nDCG@10, bootstrap intervals, paired bootstrap and sign test. |

## Data sources and access

- rbi.org.in answered an automated request with HTTP 418 and is not fetched by any script here.
- ecfr.gov redirects automated clients to an unblock page. That page was not used, and no request was disguised.
- US data comes from www.govinfo.gov/bulkdata, the government's site for bulk downloads. The regulations are public domain. The raw file and the corpus stay in `data/`, which is not committed.

## Limits

- **One author wrote the questions**, from randomly drawn passages. Real users phrase things in ways one person will not think of.
- **One labelled answer per question.** A correct answer elsewhere (the same rule restated in the commentary) counts as a miss, so all scores lean low.
- **A few quotes are short** (for example, "an account is an") and match several passages of the same section, which makes those questions slightly easier.
- **Only five US regulations**, about 900,000 words. India is not evaluated.
- **No answer generation.** This finds and cites passages; it does not write answers, so there is nothing to hallucinate and nothing about answer quality is claimed.
