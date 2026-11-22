from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from regsearch.corpus import Doc, split  # noqa: E402
from regsearch.dense import DenseIndex, rrf  # noqa: E402
from regsearch.evaluate import Question, check_labels, per_question, relevant_passages, run  # noqa: E402
from regsearch.keyword import BM25, tokens  # noqa: E402

# A tiny made-up corpus in the style of a circular. Not real RBI text.
DOC = Doc("TEST/2026-27/01", "Example circular on account statements", "2026-04-01", "https://example.invalid",
          "1. Banks shall send account statements to customers every month.\n\n"
          "2. A customer may opt out of paper statements and receive them by e-mail.\n\n"
          "3. Charges for a duplicate statement shall not exceed Rs 100 per statement.\n\n"
          "4. These instructions come into force from 1 July 2026.")
DOC2 = Doc("TEST/2026-27/02", "Example circular on locker rent", "2026-05-01", "https://example.invalid",
           "1. Locker rent may be collected in advance for one year.\n\n"
           "2. Where rent is unpaid for three years, the bank may break open the locker after notice.")


def test_tokens_keep_reference_numbers_whole():
    toks = tokens("RBI/2024-25/12 dated 2 April")
    assert "rbi/2024-25/12" in toks and {"2024", "25", "12"} <= set(toks)
    assert "dor.crd.rec.no.12" in tokens("DOR.CRD.REC.No.12 dated")
    assert "the" not in tokens("the bank")


def test_split_keeps_rbi_paragraph_numbers():
    ps = split(DOC, max_words=20)
    assert [p.para for p in ps][0] == "1"
    assert all(p.pid.startswith("TEST/2026-27/01#") for p in ps)
    assert " ".join(p.text for p in ps).count("statement") == DOC.text.count("statement")


def test_a_long_block_is_cut_at_sentence_ends():
    long = Doc("L", "t", "2026-01-01", "u", " ".join(f"Sentence number {i} ends here." for i in range(100)))
    ps = split(long, max_words=50)
    assert len(ps) > 1 and all(len(p.text.split()) <= 55 for p in ps)
    assert all(p.text.rstrip().endswith(".") for p in ps)


def test_bm25_ranks_the_matching_paragraph_first():
    ps = split(DOC, 20) + split(DOC2, 20)
    bm = BM25([p.text for p in ps])
    top = bm.search("duplicate statement charges", k=3)
    assert "Rs 100" in ps[top[0][0]].text
    assert bm.search("cryptocurrency", k=3) == []


def test_bm25_matches_a_hand_computed_score():
    texts = ["apple banana", "apple apple cherry", "banana"]
    bm = BM25(texts, k1=1.2, b=0.75)
    n, df, avgdl = 3, 2, (2 + 3 + 1) / 3
    idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
    tf, dl = 2, 3
    want = idf * tf * 2.2 / (tf + 1.2 * (1 - 0.75 + 0.75 * dl / avgdl))
    assert bm.scores("apple")[1] == pytest.approx(want)


def test_dense_index_returns_the_nearest_vector():
    idx = DenseIndex(np.array([[1, 0, 0], [0, 1, 0], [0.7, 0.7, 0]], float))
    assert [i for i, _ in idx.search(np.array([0.9, 0.1, 0]), k=2)] == [0, 2]


def test_rrf_rewards_agreement():
    fused = [i for i, _ in rrf([[1, 2, 3], [2, 1, 4]])]
    assert fused[:2] in ([1, 2], [2, 1]) and fused.index(4) > fused.index(3) - 1


def test_metrics_on_a_known_ranking():
    m = per_question([9, 4, 7], {4})
    assert m == {"hit@1": 0.0, "hit@5": 1.0, "hit@10": 1.0, "mrr": 0.5,
                 "ndcg": pytest.approx(1 / np.log2(3))}
    assert per_question([1, 2], {5})["mrr"] == 0.0


def test_labels_are_quotes_and_a_broken_label_is_reported():
    ps = split(DOC, 20) + split(DOC2, 20)
    good = Question("q1", "How much for a duplicate statement?",
                    (("TEST/2026-27/01", "shall not   exceed Rs 100"),), "paraphrase")
    bad = Question("q2", "x", (("TEST/2026-27/01", "this text is not there"),), "keyword")
    assert relevant_passages(good, ps)
    assert check_labels([good, bad], ps) == ["q2"]


def test_paired_comparison_counts_wins_and_losses():
    ps = split(DOC, 20) + split(DOC2, 20)
    bm = BM25([p.text for p in ps])
    qs = [Question("q1", "duplicate statement charges", (("TEST/2026-27/01", "Rs 100"),), "keyword"),
          Question("q2", "when can the bank force open a safe deposit box",
                   (("TEST/2026-27/02", "break open the locker"),), "paraphrase")]
    always_wrong = lambda q: [0]  # noqa: E731
    res = run({"wrong": always_wrong, "bm25": lambda q: [i for i, _ in bm.search(q, 10)]}, qs, ps)
    pair = res["paired"]["bm25 vs wrong (hit@5)"]
    assert pair["better_on"] >= 1 and pair["worse_on"] == 0
    assert res["summary"]["bm25"]["keyword"]["hit@1"] == 1.0


# ------------------------------------------------ outside review, 2026-11-22
def test_hyphenated_words_also_match_their_parts():
    assert {"step-rate", "step", "rate"} <= set(tokens("a step-rate mortgage"))
    assert "s" not in tokens("the consumer's account")


def test_ties_are_broken_by_passage_order():
    from regsearch.keyword import top_k
    scores = np.zeros(100)
    scores[50:] = 1.0
    assert [i for i, _ in top_k(scores, 3)] == [50, 51, 52]


def test_a_supplement_label_matches_its_comment_documents():
    from regsearch.corpus import Passage
    ps = [Passage("12 CFR Supplement I to Part 1005, comment 2(a)#0", "12 CFR Supplement I to Part 1005, comment 2(a)",
                  "1", "1. Examples. The term access device includes debit cards."),
          Passage("12 CFR Supplement I to Part 10050#0", "12 CFR Supplement I to Part 10050", "1", "access device")]
    q = Question("q", "x", (("12 CFR Supplement I to Part 1005", "access device includes debit cards"),), "keyword")
    assert relevant_passages(q, ps) == {0}   # matches the comment, not a different part with a longer number


def test_supplements_split_into_comment_documents(tmp_path):
    from regsearch.sources import parse_ecfr_part
    xml = ('<DIV5 N="1005" TYPE="PART"><DIV9 N="Supplement I" TYPE="APPENDIX">'
           "<HEAD>Supplement I to Part 1005 - Official Interpretations</HEAD>"
           "<HD1>Section 1005.2 Definitions</HD1>"
           "<HD2>2(a) Access Device</HD2><P>1. Examples. Debit cards are access devices.</P>"
           "<HD3>Paragraph 2(b)(2)</HD3><P>1. Trust agreements. Not defined.</P>"
           "<P>2(b)(3) Prepaid accounts.</P><P>1. Debit card includes prepaid card.</P>"
           "<DIV><GPOTABLE><ROW><ENT>Fee</ENT><ENT>$5</ENT></ROW></GPOTABLE></DIV>"
           "<FTNT><P>A footnote.</P></FTNT>"
           "</DIV9></DIV5>")
    f = tmp_path / "p.xml"
    f.write_text(xml, encoding="utf-8")
    docs = {d.doc_id: d for d in parse_ecfr_part(f, 12, 1005, "2026-11-22")}
    base = "12 CFR Supplement I to Part 1005, comment "
    assert {base + "2(a)", base + "2(b)(2)", base + "2(b)(3)"} <= set(docs)
    assert docs[base + "2(a)"].text.startswith("2(a) Access Device")     # heading words kept
    assert "Fee | $5" in docs[base + "2(b)(3)"].text                     # tables kept, cells apart
    assert "A footnote." in docs[base + "2(b)(3)"].text                  # footnotes kept


def test_passages_without_a_paragraph_label_do_not_get_an_invented_one():
    d = Doc("X", "t", "2026-01-01", "u", "Some heading text\n\n1. First rule here.\n\nPlain text with no label.")
    ps = split(d, max_words=4)
    assert all("block" not in p.para for p in ps)
