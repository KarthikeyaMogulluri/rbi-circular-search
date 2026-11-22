"""Okapi BM25 keyword search, written out in full (no search library).

Scores are computed as one sparse matrix product: every (passage, word) weight is
precomputed once, so a query costs one column slice and one sum.
"""
from __future__ import annotations

import re
import unicodedata

import numpy as np
from scipy import sparse

STOP = set("""a an and are as at be by for from has have in is it its of on or that the this
to was were will with which shall may such any all under other not no these those their be been
being into than then there also per s""".split())  # "s" is left over from "consumer's"

TOKEN = re.compile(r"[a-z0-9]+(?:[-/.][a-z0-9]+)*")


def tokens(text: str) -> list[str]:
    """Lower-case words and numbers. Keeps forms like '2024-25', 'dor.crd' and '10/2023'
    whole, because circular references are searched for exactly as written."""
    t = unicodedata.normalize("NFKC", text).lower()
    out = []
    for w in TOKEN.findall(t):
        if w not in STOP:
            out.append(w)
        if any(c in w for c in "-/."):  # also the parts: '2024' finds 'RBI/2024-25/12', 'step rate' finds 'step-rate'
            out += [p for p in re.split(r"[-/.]", w) if p and p != w and p not in STOP]
    return out


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75):
        vocab: dict[str, int] = {}
        rows, cols, vals = [], [], []
        lengths = np.zeros(len(texts))
        for i, text in enumerate(texts):
            counts: dict[int, int] = {}
            toks = tokens(text)
            lengths[i] = len(toks)
            for w in toks:
                j = vocab.setdefault(w, len(vocab))
                counts[j] = counts.get(j, 0) + 1
            rows += [i] * len(counts)
            cols += list(counts)
            vals += list(counts.values())
        tf = sparse.csr_matrix((np.array(vals, float), (rows, cols)), shape=(len(texts), len(vocab)))
        n = len(texts)
        df = np.bincount(tf.indices, minlength=len(vocab))
        idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        avgdl = lengths.mean() if n else 0.0
        norm = k1 * (1 - b + b * lengths / max(avgdl, 1e-9))
        w = tf.tocoo()
        weight = w.data * (k1 + 1) / (w.data + norm[w.row]) * idf[w.col]
        self.weights = sparse.csc_matrix((weight, (w.row, w.col)), shape=tf.shape)
        self.vocab = vocab
        self.n = n

    def scores(self, query: str) -> np.ndarray:
        ids = [self.vocab[w] for w in tokens(query) if w in self.vocab]
        if not ids:
            return np.zeros(self.n)
        return np.asarray(self.weights[:, ids].sum(axis=1)).ravel()

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        s = self.scores(query)
        return top_k(s, k)


def top_k(scores: np.ndarray, k: int) -> list[tuple[int, float]]:
    k = min(k, len(scores))
    if k == 0:
        return []
    idx = np.argsort(-scores, kind="stable")[:k]  # by score; equal scores keep passage order
    return [(int(i), float(scores[i])) for i in idx if scores[i] > 0]
