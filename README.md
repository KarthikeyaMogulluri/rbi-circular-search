# Regulation search with measured quality

Search over banking regulations where every result is cited to a section or official comment, and where search quality is **measured on questions with known answers** instead of assumed. Three searchers are compared on the same 100 questions: keyword (BM25, written out by hand), meaning-based (a small embedding model run on the CPU), and a hybrid of the two.

> **About the name.** The project was planned for RBI circulars, and the India side is built (`data/inbox_india/`, `python -m regsearch ingest-india`). But rbi.org.in refuses automated downloads, so no RBI document has been fetched by a script, and every number below is for **US banking rules**: Regulations B, CC, DD, E and Z (12 CFR parts 1002, 229, 1030, 1005, 1026), from GovInfo's official bulk-data site. The RBI side has not been evaluated.

## The result

100 questions, each written from one randomly drawn passage. Half are **worded like the rule** (they reuse its terms: "What is the definition of a substitute check?") and half are **paraphrased** the way a customer might ask ("If I refinance with the same lender, how many days do I get to back out of the deal?").

The style split is, in effect, a split by **how many words the question shares with its answer**: the rule-worded questions reuse 74% of their content words from the passage (24 of 50 copy a run of 5+ words), the paraphrased ones 28% (none copies more than 4 words). So read the two styles as two separate tests, not as a measure of how real users phrase things.

**Right passage in the top 5** (corpus v2, 95% bootstrap interval):

| Searcher | Worded like the rule | Paraphrased |
|---|---|---|
| Keyword (BM25) | 94% (86-100) | **16%** (6-26) |
| Meaning (bge-small-en-v1.5, ONNX) | 90% (80-98) | **48%** (34-62) |
| Hybrid (reciprocal rank fusion) | 94% (86-100) | 36% (24-50) |

| Searcher | Rule-worded: ranked 1st / MRR | Paraphrased: ranked 1st / MRR |
|---|---|---|
| Keyword | 0.74 / 0.81 | 0.04 / 0.10 |
| Meaning | 0.72 / 0.79 | 0.20 / 0.30 |
| Hybrid | 0.72 / 0.81 | 0.14 / 0.22 |

**Head to head, same questions, within each style** (sign test on the questions where they differ):

| Style | Comparison | Change in top-5 hit rate | Better on | Worse on | p |
|---|---|---|---|---|---|
| Paraphrased | Meaning vs keyword | **+32 points** | 19 | 3 | 0.0009 |
| Paraphrased | Hybrid vs keyword | +20 points | 11 | 1 | 0.006 |
| Paraphrased | Hybrid vs meaning | -12 points | 4 | 10 | 0.18 |
| Rule-worded | Meaning vs keyword | -4 points | 3 | 5 | 0.73 |
| Rule-worded | Hybrid vs keyword | 0 | 2 | 2 | 1.0 |

**What it means:**
- When a question shares few words with the answer, the embedding model finds the right passage about three times as often as keyword search (48% vs 16%). That difference is clear (19 better, 3 worse).
- When the question reuses the rule's words, all three are about equally good; nothing here shows one beating another.
- Hybrid was not better than meaning-based search on paraphrased questions in this test (4 better, 10 worse, not significant either way). An earlier version of this README called hybrid "the safest default"; on these numbers that is not shown.
- More than half of paraphrased questions still miss with every method.
- The "all 100" averages are left out on purpose: they depend entirely on the 50/50 mix chosen when the questions were written.

**Version 1 vs version 2.** After the outside review the corpus was rebuilt (supplements split into comments, tables and footnotes kept) and the tokenizer was fixed (hyphenated words). The questions did not change. Paraphrased top-5 moved from 14% / 46% / 42% (keyword / meaning / hybrid) in v1 to 16% / 48% / 36% in v2; v1 results are kept in `docs/results_us_v1.json`.

## How the test was made, and its weak spots

- **Who wrote the questions:** **Claude, the AI assistant that built this project, wrote all 100**, quickly, from the drawn passages. They are not from a domain expert and not from real users. Because the writer could see each passage, the rule-worded questions copy its words and the paraphrased ones deliberately avoid them, which is what produces the size of the gap above.
- **Passages drawn at random, before any question was written:** a fixed seed, 60 from the rule text and 40 from the official interpretations (stratified; interpretations are about 70% of passages). `scripts/sample_passages.py --check` reproduces `eval/sample_us.jsonl` exactly from corpus v1 (`data/corpus_us_v1.jsonl`).
- **Answers recorded as exact quotes, not passage numbers.** A label is (section, exact quote), so re-splitting the documents does not break it, and `evaluate` refuses to run if any quote matches nothing. That check caught two real mistakes during the build (a stale index, and comment documents named in a way the labels did not expect).
- **Questions frozen before any searcher was scored** (`eval/questions_us.jsonl`, frozen in commit a11da2a). No searcher setting was tuned on them. The v2 changes are bug fixes found by the review; they were scored once, and both versions are reported.
- **One labelled answer per question.** A correct answer elsewhere (the same rule restated in the commentary) counts as a miss, so all scores lean low. Scoring only the exact drawn passage moves top-5 by at most 4 points.

## Run it

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python scripts/fetch_us.py                       # downloads ECFR-title12.xml (37.7 MB) from GovInfo once
.venv/Scripts/python -m regsearch build --country us --model "fastembed:BAAI/bge-small-en-v1.5"
.venv/Scripts/python -m regsearch query --country us "how many days do I have to cancel a refinance"
.venv/Scripts/python -m regsearch evaluate --country us --questions eval/questions_us.jsonl
.venv/Scripts/python -m pytest -q                              # 15 tests
```

The model files (about 65 MB) download once into `models/`; set `HF_HOME` to keep any other cache off the system drive. Embedding 6,520 passages took 13 minutes on this laptop's CPU with nothing else running (v1); the 7,700 passages of v2 took 31 minutes while sharing the CPU with another job.

**India:** save RBI circulars or Master Directions by hand into `data/inbox_india/` (instructions in that folder), then run `ingest-india` and `build --country india`. Reading PDFs needs `pymupdf`.

## How it works

| Piece | File | Notes |
|---|---|---|
| Sources | `regsearch/sources.py` | US: GovInfo bulk XML, streamed so only the five parts are kept in memory. Each section is a document; each supplement and appendix is split into one document per comment heading, so a result cites "Supplement I to Part 1026, comment 19(e)(1)" rather than a 400,000-word supplement. Tables (cells joined by " \| "), footnotes and model-form lines are kept. India: files a person saved. |
| Passages | `regsearch/corpus.py` | Splits on paragraphs, about 180 words, keeping the regulation's own labels ((a), 1., i.) for citations; unlabelled text gets no invented number. |
| Keyword | `regsearch/keyword.py` | BM25 as one sparse matrix product. References and hyphenated words are indexed whole and in parts ("2024" finds `RBI/2024-25/12`, "step rate" finds "step-rate"). Equal scores keep passage order. |
| Meaning | `regsearch/dense.py` | bge-small-en-v1.5 through fastembed (Qdrant's quantised ONNX export, no PyTorch). Questions and passages are embedded the same way, with no query instruction; adding BGE's instruction was checked once after the review and did not help, so the evaluated behaviour was kept. |
| Hybrid | `regsearch/dense.py` | Reciprocal rank fusion, so the two searchers' different score scales do not matter. |
| Evaluation | `regsearch/evaluate.py` | Hit@1/5/10, MRR, nDCG@10, bootstrap intervals, paired bootstrap and sign test, overall and within each style. |

Corpus v2: 2,756 documents, 7,700 passages, 907,408 words.

## Data sources and access

- rbi.org.in answered an automated request with HTTP 418 and is not fetched by any script here.
- ecfr.gov redirects automated clients to an unblock page. That page was not used, and no request was disguised.
- US data comes from www.govinfo.gov/bulkdata, the government's site for bulk downloads. The regulations are public domain. The raw file and the corpus stay in `data/`, which is not committed.

## Limits

- **AI-written questions**, one per passage, with the style split building in word overlap (see above).
- **Links go to the part page**, not to the exact comment: the citation text names the comment, but ecfr.gov's deep-link format for official interpretations was not verified, so no link is guessed. About 360 of 7,700 passages still print the same citation as another passage (repeated paragraph numbers inside long sections).
- **The text is the eCFR as published**, not legal advice. A rule can be vacated by a court before the published text changes (for example, the $8 credit-card late-fee rule behind question us098).
- **Only five US regulations**; India is built but not evaluated.
- **Retrieval only.** It finds and cites passages; it does not write answers.

## How it was checked

An outside review (a separate AI reviewer with no access to the build reasoning) reproduced every number in the first version exactly, then found what they meant was overstated: the style split builds in the result, citations were unusable for most of the corpus, the query instruction described in the README was not used, the random sample could not be reproduced, and the README credited the questions to "one author" without saying the author was an AI. All of that is fixed or stated above; the code fixes have tests.
