import numpy as np
import pytest

import ft_eval as E


CORPUS = [
    "klasifikasi sentimen tweet menggunakan indobert",
    "deteksi penyakit paru pada citra rontgen dengan cnn",
    "chatbot layanan hukum berbasis retrieval augmented generation",
    "prediksi harga saham dengan lstm",
]
QUERIES = ["analisis sentimen tweet indobert", "chatbot hukum rag"]
REL = [{0}, {2}]


def test_bm25_menemukan_dokumen_yang_benar():
    s = E.bm25_scores(CORPUS, QUERIES)
    assert s.shape == (2, 4)
    r = E.rankings(s)
    assert r[0][0] == 0 and r[1][0] == 2
    out = E.evaluate(r, REL, ks=(1, 3))
    assert out["mean"]["Recall@1"] == 1.0 and out["mean"]["MRR@3"] == 1.0


def test_hybrid_dengan_dense_buatan():
    bm = E.bm25_scores(CORPUS, QUERIES)
    dense = np.array([[0.9, 0.1, 0.2, 0.1], [0.1, 0.1, 0.8, 0.3]])
    h = E.hybrid_rankings([bm, dense])
    assert h[0][0] == 0 and h[1][0] == 2
    # dense saja salah urut -> hybrid memperbaiki lewat BM25
    dense_salah = np.array([[0.5, 0.6, 0.1, 0.1], [0.1, 0.1, 0.3, 0.4]])
    h2 = E.hybrid_rankings([bm, dense_salah])
    assert E.evaluate(h2, REL, ks=(1,))["mean"]["Recall@1"] >= E.evaluate(E.rankings(dense_salah), REL, ks=(1,))["mean"]["Recall@1"]


def test_dense_scores_dengan_model_tiruan():
    class M:
        def encode(self, texts, **kw):
            v = np.array([[len(t) % 3 + 1.0, len(t) % 5 + 1.0] for t in texts])
            return v / np.linalg.norm(v, axis=1, keepdims=True)
    s = E.dense_scores(M(), CORPUS, QUERIES)
    assert s.shape == (2, 4) and np.all(s <= 1.0001)


def test_rerank_memperbaiki_urutan():
    first = [[1, 0, 3, 2], [0, 2, 1, 3]]
    # reranker "sempurna": skor tinggi bila chunk memuat kata dari query
    def predict(pairs):
        return [len(set(q.split()) & set(p.split())) for q, p in pairs]
    out = E.rerank(first, QUERIES, CORPUS, predict, top_n=3)
    assert out[0][0] == 0
    assert out[1][-1] == 3 and len(out[1]) == 4      # ekor di luar top_n tidak berubah
    assert sorted(out[0]) == [0, 1, 2, 3]
