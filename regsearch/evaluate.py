"""Measure search quality on questions whose correct answers are known.

A question's answer is recorded as (circular id, short exact quote), not as a passage
number, so the labels stay correct when the splitting into passages changes. A passage
counts as relevant if it is from that circular and contains the quote.

Metrics, per question, averaged over questions:
  hit@k   did a relevant passage appear in the top k?
  mrr     1 / rank of the first relevant passage (0 if not in the top 10)
  ndcg    rewards relevant passages near the top (binary relevance, top 10)
Every average comes with a 95% bootstrap interval, and two searchers are compared on the
SAME questions (paired), because the questions differ far more than the searchers do.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from scipy import stats as sps

from .corpus import Passage


@dataclass(frozen=True)
class Question:
    qid: str
    question: str
    answers: tuple[tuple[str, str], ...]   # (doc_id, exact quote)
    style: str                             # "keyword" (uses the circular's words) or "paraphrase"


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def load_questions(path: Path) -> list[Question]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                out.append(Question(d["qid"], d["question"],
                                    tuple((a["doc_id"], a["quote"]) for a in d["answers"]), d["style"]))
    return out


def relevant_passages(q: Question, passages: list[Passage]) -> set[int]:
    rel = set()
    for doc_id, quote in q.answers:
        nq = _norm(quote)
        for i, p in enumerate(passages):
            # a label names a section or a whole supplement; since corpus v2 a supplement is split
            # into comment documents ("..., comment 2(a)"), which still belong to that label
            same_doc = p.doc_id == doc_id or p.doc_id.startswith((doc_id + ", ", doc_id + " ("))
            if same_doc and nq in _norm(p.text):
                rel.add(i)
    return rel


def check_labels(questions: list[Question], passages: list[Passage]) -> list[str]:
    """Every quote must be found. A label that matches nothing is a broken label, and
    would silently count as a miss for every searcher."""
    return [q.qid for q in questions if not relevant_passages(q, passages)]


def per_question(ranked: list[int], relevant: set[int], k_max: int = 10) -> dict[str, float]:
    ranked = ranked[:k_max]
    first = next((r for r, idx in enumerate(ranked, 1) if idx in relevant), None)
    dcg = sum(1 / np.log2(r + 1) for r, idx in enumerate(ranked, 1) if idx in relevant)
    ideal = sum(1 / np.log2(r + 1) for r in range(1, min(len(relevant), k_max) + 1))
    return {"hit@1": float(first == 1), "hit@5": float(first is not None and first <= 5),
            "hit@10": float(first is not None), "mrr": 1 / first if first else 0.0,
            "ndcg": dcg / ideal if ideal else 0.0}


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, n: int = 4000) -> tuple[float, float]:
    if len(values) == 0:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, len(values), size=(n, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def run(searchers: dict[str, Callable[[str], list[int]]], questions: list[Question],
        passages: list[Passage], seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    rel = {q.qid: relevant_passages(q, passages) for q in questions}
    per: dict[str, list[dict]] = {}
    for name, search in searchers.items():
        per[name] = [{"qid": q.qid, "style": q.style, **per_question(search(q.question), rel[q.qid])}
                     for q in questions]

    summary = {}
    for name, rows in per.items():
        summary[name] = {}
        for style in ("all", "keyword", "paraphrase"):
            sub = [r for r in rows if style == "all" or r["style"] == style]
            summary[name][style] = {"questions": len(sub)}
            for m in ("hit@1", "hit@5", "hit@10", "mrr", "ndcg"):
                v = np.array([r[m] for r in sub], float)
                summary[name][style][m] = float(v.mean()) if len(v) else float("nan")
                summary[name][style][m + "_ci"] = bootstrap_ci(v, rng)

    names = list(searchers)
    paired = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            for m in ("hit@5", "mrr"):
                x = np.array([r[m] for r in per[b]]) - np.array([r[m] for r in per[a]])
                wins, losses = int((x > 0).sum()), int((x < 0).sum())
                p = float(sps.binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0
                paired[f"{b} vs {a} ({m})"] = {"mean_diff": float(x.mean()), "ci": bootstrap_ci(x, rng),
                                               "better_on": wins, "worse_on": losses, "sign_test_p": p}
    return {"summary": summary, "paired": paired, "per_question": per}
