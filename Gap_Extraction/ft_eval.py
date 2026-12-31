"""
ft_eval.py — Evaluasi pencarian (BM25, dense, hybrid RRF, reranker) untuk notebook fine-tuning.

Semua fungsi menerima/mengembalikan matriks skor numpy sehingga mudah diuji tanpa model.
Hanya dense_scores() dan rerank_scores() yang memanggil model (diberikan dari luar).
"""

from typing import Optional, Dict, List, Sequence, Set

import numpy as np

import ft_utils as F


def bm25_scores(corpus_texts: Sequence[str], queries: Sequence[str]) -> np.ndarray:
    """Matriks skor BM25 berukuran [jumlah_query, jumlah_chunk]. Tokenisasi sama dengan sistem."""
    from rank_bm25 import BM25Okapi
    bm25 = BM25Okapi([F.tokenize(t) for t in corpus_texts])
    return np.vstack([np.asarray(bm25.get_scores(F.tokenize(q)), dtype="float64") for q in queries])


def dense_scores(model, corpus_texts: Sequence[str], queries: Sequence[str],
                 batch_size: int = 16) -> np.ndarray:
    """Cosine similarity (vektor dinormalisasi) memakai model SentenceTransformer."""
    c = model.encode(list(corpus_texts), batch_size=batch_size, normalize_embeddings=True,
                     show_progress_bar=False)
    q = model.encode(list(queries), batch_size=batch_size, normalize_embeddings=True,
                     show_progress_bar=False)
    return np.asarray(q) @ np.asarray(c).T


def rankings(scores: np.ndarray) -> List[List[int]]:
    return [F.rank_from_scores(row) for row in scores]


def hybrid_rankings(score_matrices: Sequence[np.ndarray], eta: int = 60,
                    weights: Optional[Sequence[float]] = None) -> List[List[int]]:
    """RRF (berbobot bila weights diisi) atas peringkat dari beberapa matriks skor (BM25 + dense)."""
    per_matrix = [rankings(m) for m in score_matrices]
    return [F.rrf_fuse([pm[q] for pm in per_matrix], eta, weights) for q in range(len(per_matrix[0]))]


def evaluate(ranked_lists: Sequence[Sequence[int]], relevant: Sequence[Set[int]],
             ks=(1, 3, 5, 10)) -> Dict:
    return F.evaluate_rankings(list(zip(ranked_lists, relevant)), ks)


def rerank(ranked_lists: Sequence[Sequence[int]], queries: Sequence[str], corpus_texts: Sequence[str],
           predict, top_n: int = 20) -> List[List[int]]:
    """
    predict(pairs) -> skor (cross-encoder). Hanya top_n kandidat pertama yang dinilai ulang;
    sisanya tetap pada urutan semula di belakang.
    """
    out = []
    for q, ranked in zip(queries, ranked_lists):
        head, tail = list(ranked[:top_n]), list(ranked[top_n:])
        scores = predict([(q, corpus_texts[i]) for i in head])
        order = F.rank_from_scores(scores)
        out.append([head[i] for i in order] + tail)
    return out
