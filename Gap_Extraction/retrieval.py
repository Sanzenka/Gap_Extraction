"""
Hybrid search: BM25 (sparse) + embedding/FAISS (dense) digabung dengan
Reciprocal Rank Fusion (RRF), sesuai Bab II (2.1.3) dan Bab III (3.2).

Perbedaan dari versi sebelumnya:
- Index bisa DIPERBARUI secara inkremental: hanya dokumen baru yang di-embedding,
  dokumen yang dihapus langsung dibuang dari index.
- Pencarian bisa dibatasi ke dokumen tertentu.
- Opsi "seimbangkan antar jurnal" (batas chunk per dokumen) agar satu jurnal
  tidak mendominasi hasil.
- Setiap hasil membawa peringkat BM25 dan dense untuk transparansi.
"""

import json
import os
import pickle
import re
import threading
import zlib
from typing import Callable, Dict, List, Optional, Set

import numpy as np
import faiss
from rank_bm25 import BM25Okapi

import config
from chunking import build_chunk_records

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


# --------------------------------------------------------------------------- embedder
class _FakeEmbedder:
    """Embedding bag-of-words berbasis hash (hanya untuk mode uji RAG_FAKE=1)."""
    dim = 256

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                out[i, zlib.crc32(tok.encode()) % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class _RealEmbedder:
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(config.EMBEDDING_MODEL, device=config.EMBED_DEVICE)
        self.model.max_seq_length = config.EMBED_MAX_SEQ

    def encode(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        vecs = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                                 show_progress_bar=False)
        return np.asarray(vecs, dtype="float32")


class _FakeReranker:
    """Reranker palsu (tumpang tindih kata) untuk mode uji RAG_FAKE=1."""
    def predict(self, pairs):
        out = []
        for q, p in pairs:
            qs, ps = set(tokenize(q)), set(tokenize(p))
            out.append(len(qs & ps) / (len(qs) or 1))
        return np.asarray(out, dtype="float32")


class _RealReranker:
    """Cross-encoder (sentence-transformers). Membaca pasangan (query, chunk) sekaligus."""
    def __init__(self):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(config.RERANKER_MODEL, max_length=512, device=config.EMBED_DEVICE)

    def predict(self, pairs):
        return np.asarray(self.model.predict(pairs, batch_size=8, show_progress_bar=False),
                          dtype="float32")


# --------------------------------------------------------------------------- index
class HybridIndex:
    def __init__(self):
        self.embedder = None
        self.reranker = None
        self.records: List[Dict] = []
        self.embeddings: Optional[np.ndarray] = None
        self.bm25: Optional[BM25Okapi] = None
        self.faiss_index = None
        self.meta: Dict = {}
        self._lock = threading.RLock()

    # ------------------------------------------------------------ model
    def load_embedder(self):
        if self.embedder is None:
            self.embedder = _FakeEmbedder() if config.FAKE_MODELS else _RealEmbedder()

    def load_reranker(self):
        """Reranker bersifat opsional: aktif hanya bila RAG_RERANKER diisi."""
        if self.reranker is None and config.RERANKER_MODEL:
            self.reranker = _FakeReranker() if config.FAKE_MODELS else _RealReranker()
        return self.reranker

    # ------------------------------------------------------------ info
    def doc_ids(self) -> Set[str]:
        return {r["doc_id"] for r in self.records}

    def __len__(self) -> int:
        return len(self.records)

    # ------------------------------------------------------------ bangun / perbarui
    def sync(self, docs: List[Dict], progress: Optional[Callable[[float, str], None]] = None):
        """
        Menyamakan index dengan daftar dokumen saat ini.
        docs: [{"id", "filename", "text_path"}]
        Hanya dokumen baru yang dihitung embedding-nya.
        """
        progress = progress or (lambda p, m: None)
        self.load_embedder()

        if self.meta.get("embedding_model", config.EMBEDDING_MODEL) != config.EMBEDDING_MODEL:
            # model embedding berubah: vektor lama tidak sebanding, hitung ulang semuanya
            self.records, self.embeddings = [], None

        wanted = {d["id"]: d for d in docs}
        keep_idx = [i for i, r in enumerate(self.records) if r["doc_id"] in wanted]
        kept_records = [self.records[i] for i in keep_idx]
        kept_emb = self.embeddings[keep_idx] if (self.embeddings is not None and keep_idx) else None
        existing = {r["doc_id"] for r in kept_records}

        new_docs = [d for d in docs if d["id"] not in existing]
        new_records: List[Dict] = []
        for n, d in enumerate(new_docs):
            progress(0.05 * (n / max(len(new_docs), 1)), f"Memecah teks: {d['filename']}")
            with open(d["text_path"], "r", encoding="utf-8") as f:
                new_records.extend(build_chunk_records(d["id"], d["filename"], f.read()))

        new_emb = None
        if new_records:
            texts = [r["text"] for r in new_records]
            batch = 32
            parts = []
            for s in range(0, len(texts), batch):
                parts.append(self.embedder.encode(texts[s:s + batch]))
                done = min(s + batch, len(texts))
                progress(0.05 + 0.85 * done / len(texts), f"Embedding {done}/{len(texts)} chunk")
            new_emb = np.vstack(parts)

        records = kept_records + new_records
        if not records:
            raise ValueError("Tidak ada teks yang bisa diindeks.")
        if kept_emb is not None and new_emb is not None:
            emb = np.vstack([kept_emb, new_emb])
        else:
            emb = kept_emb if kept_emb is not None else new_emb

        progress(0.92, "Membangun index BM25 dan FAISS")
        bm25 = BM25Okapi([tokenize(r["text"]) for r in records])
        index = faiss.IndexFlatIP(emb.shape[1])  # inner product = cosine (vektor dinormalisasi)
        index.add(np.ascontiguousarray(emb, dtype="float32"))

        with self._lock:
            self.records, self.embeddings, self.bm25, self.faiss_index = records, emb, bm25, index
            self.meta = {"built_at": _now(), "embedding_model": config.EMBEDDING_MODEL,
                         "added_chunks": len(new_records),
                         "added_docs": len(new_docs)}

        progress(0.97, "Menyimpan index")
        self.save(config.INDEX_DIR)
        progress(1.0, "Selesai")

    # ------------------------------------------------------------ simpan / muat
    def save(self, folder: str):
        os.makedirs(folder, exist_ok=True)
        with self._lock:
            with open(os.path.join(folder, "records.pkl"), "wb") as f:
                pickle.dump(self.records, f)
            np.save(os.path.join(folder, "embeddings.npy"), self.embeddings)
            faiss.write_index(self.faiss_index, os.path.join(folder, "faiss.index"))
            with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as f:
                json.dump(self.meta, f)

    def load(self, folder: str) -> bool:
        paths = [os.path.join(folder, n) for n in ("records.pkl", "embeddings.npy", "faiss.index")]
        if not all(os.path.exists(p) for p in paths):
            return False
        with open(paths[0], "rb") as f:
            records = pickle.load(f)
        emb = np.load(paths[1])
        index = faiss.read_index(paths[2])
        meta_path = os.path.join(folder, "meta.json")
        meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
        if meta.get("embedding_model", config.EMBEDDING_MODEL) != config.EMBEDDING_MODEL:
            return False  # index dibuat dengan model embedding lain; bangun ulang
        with self._lock:
            self.records, self.embeddings, self.faiss_index, self.meta = records, emb, index, meta
            self.bm25 = BM25Okapi([tokenize(r["text"]) for r in records])  # murah, tidak perlu disimpan
        return True

    # ------------------------------------------------------------ pencarian
    def paper_evidence(self, doc_id: str, limit: int) -> List[Dict]:
        """Ambil pembuka dan bukti metode/hasil dari jurnal yang sama."""
        query = "abstract proposed method approach evaluation results conclusion limitations metode hasil kesimpulan"
        with self._lock:
            count = sum(r["doc_id"] == doc_id for r in self.records)
        if not count:
            return []
        ranked = self.hybrid_search(query, count, {doc_id})
        opening = [r for r in ranked if r["chunk_index"] == 0]
        conclusion = [r for r in ranked if re.search(
            r"\b(?:conclusions?|kesimpulan|simpulan)\b", r["text"], re.I)]
        chosen = {}
        for item in opening + conclusion[:1] + ranked:
            chosen.setdefault(item["chunk_index"], item)
            if len(chosen) == limit:
                break
        return list(chosen.values())

    def hybrid_search(self, query: str, top_k: int = config.TOP_K,
                      allowed_doc_ids: Optional[Set[str]] = None,
                      max_per_doc: int = 0, rerank: Optional[bool] = None) -> List[Dict]:
        """
        1. Peringkat BM25 dan peringkat dense dibuat terpisah.
        2. Digabung dengan RRF berbobot (peringkat mulai 1, sama dengan modul evaluasi):
           skor = w_bm25/(eta + rank_bm25) + w_dense/(eta + rank_dense); bawaan w = 1 (RRF biasa)
        3. (opsional) reranker cross-encoder menilai ulang RERANK_CANDIDATES teratas.
        4. (opsional) batasi jumlah chunk per dokumen supaya hasil seimbang antar jurnal.
        """
        self.load_embedder()
        with self._lock:
            records, bm25, findex = self.records, self.bm25, self.faiss_index
        if not records or bm25 is None or findex is None:
            raise RuntimeError("Index belum dibangun.")

        n = len(records)
        allowed = np.ones(n, dtype=bool)
        if allowed_doc_ids is not None:
            allowed = np.array([r["doc_id"] in allowed_doc_ids for r in records])
        if not allowed.any():
            return []

        pool = min(max(top_k * 5, 50), int(allowed.sum()))
        eta, w_lex, w_sem = config.RRF_ETA, config.RRF_W_BM25, config.RRF_W_DENSE

        # --- sparse (BM25)
        bm = np.asarray(bm25.get_scores(tokenize(query)), dtype="float64")
        bm[~allowed] = -np.inf
        order = np.argsort(-bm)[:pool]
        lex_rank = {int(i): r for r, i in enumerate(order) if np.isfinite(bm[i]) and bm[i] > 0}

        # --- dense (embedding + FAISS)
        qv = self.embedder.encode([query]).astype("float32")
        _, ids = findex.search(qv, n)
        dense_order = [int(i) for i in ids[0] if i >= 0 and allowed[i]][:pool]
        sem_rank = {i: r for r, i in enumerate(dense_order)}

        # --- RRF
        fused = []
        for i in set(lex_rank) | set(sem_rank):
            # lex_rank/sem_rank disimpan mulai 0, sehingga +1; yang tidak masuk pool diberi peringkat pool + 1
            score = (w_lex / (eta + lex_rank.get(i, pool) + 1)
                     + w_sem / (eta + sem_rank.get(i, pool) + 1))
            fused.append((i, score))
        fused.sort(key=lambda x: x[1], reverse=True)

        # --- reranker (opsional): urutan akhir ditentukan skor cross-encoder
        rerank_scores: Dict[int, float] = {}
        use_rerank = bool(config.RERANKER_MODEL) if rerank is None else rerank
        reranker = self.load_reranker() if use_rerank else None
        if reranker is not None and fused:
            head = fused[:max(config.RERANK_CANDIDATES, top_k)]
            scores = reranker.predict([(query, records[i]["text"]) for i, _ in head])
            rerank_scores = {i: float(s) for (i, _), s in zip(head, scores)}
            head = sorted(head, key=lambda x: rerank_scores[x[0]], reverse=True)
            fused = head + fused[len(head):]

        results, per_doc = [], {}
        for i, score in fused:
            doc = records[i]["doc_id"]
            if max_per_doc > 0 and per_doc.get(doc, 0) >= max_per_doc:
                continue
            per_doc[doc] = per_doc.get(doc, 0) + 1
            rec = dict(records[i])
            rec["rrf_score"] = float(score)
            rec["lex_rank"] = lex_rank[i] + 1 if i in lex_rank else None
            rec["sem_rank"] = sem_rank[i] + 1 if i in sem_rank else None
            if i in rerank_scores:
                rec["rerank_score"] = rerank_scores[i]
            results.append(rec)
            if len(results) >= top_k:
                break
        return results


def _now() -> str:
    from datetime import datetime
    return datetime.now().isoformat(timespec="seconds")
