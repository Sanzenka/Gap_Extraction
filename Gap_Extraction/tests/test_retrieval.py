"""
White-box: retrieval.py
hybrid_search: keputusan utama
  K1  index kosong                      -> RuntimeError
  K2  filter dokumen tidak ada yang cocok -> []
  K3  max_per_doc aktif dan batas tercapai -> chunk dilewati
  K4  jumlah hasil mencapai top_k        -> berhenti
sync: dokumen baru / dokumen dihapus / tidak ada dokumen sama sekali
"""

import os

import numpy as np
import pytest

import config
from retrieval import HybridIndex, tokenize


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return str(p)


def _docs(tmp_path, spec):
    """spec: {doc_id: (filename, teks)}"""
    return [{"id": k, "filename": v[0], "text_path": _write(tmp_path, f"{k}.txt", v[1])} for k, v in spec.items()]


def _kata(n, topik):
    return " ".join(f"{topik}{i % 7}" for i in range(n))


@pytest.fixture()
def index(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INDEX_DIR", str(tmp_path / "idx"))
    return HybridIndex()


@pytest.fixture()
def tiga_dokumen(tmp_path):
    return _docs(tmp_path, {
        "a1": ("transformer.pdf", _kata(1500, "attention transformer ")),
        "b2": ("citra.pdf", _kata(1500, "konvolusi citra segmentasi ")),
        "c3": ("hybrid.pdf", _kata(1500, "bm25 dense fusion hybrid ")),
    })


def test_tokenize_huruf_kecil_dan_pemisah_kata():
    assert tokenize("Retrieval-Augmented, Generation 2024!") == ["retrieval", "augmented", "generation", "2024"]
    assert tokenize("") == []


def test_K1_index_kosong_melempar_error(index):
    with pytest.raises(RuntimeError):
        index.hybrid_search("apa saja")


def test_sync_tanpa_dokumen_melempar_valueerror(index):
    with pytest.raises(ValueError):
        index.sync([])


def test_sync_membangun_index(index, tiga_dokumen):
    index.sync(tiga_dokumen)
    assert len(index) > 0
    assert index.doc_ids() == {"a1", "b2", "c3"}
    assert index.embeddings.shape[0] == len(index.records)
    assert index.faiss_index.ntotal == len(index.records)


def test_sync_progress_dipanggil_hingga_selesai(index, tiga_dokumen):
    log = []
    index.sync(tiga_dokumen, progress=lambda p, m: log.append(p))
    assert log[-1] == 1.0 and log == sorted(log)


def test_sync_inkremental_hanya_dokumen_baru(index, tmp_path, tiga_dokumen):
    index.sync(tiga_dokumen[:2])
    chunk_awal = len(index)
    index.sync(tiga_dokumen)                      # tambah c3
    assert index.meta["added_docs"] == 1
    assert index.meta["added_chunks"] == len(index) - chunk_awal
    assert index.doc_ids() == {"a1", "b2", "c3"}


def test_sync_dokumen_dihapus_dibuang_dari_index(index, tiga_dokumen):
    index.sync(tiga_dokumen)
    index.sync(tiga_dokumen[:1])
    assert index.doc_ids() == {"a1"}
    assert index.meta["added_docs"] == 0


def test_simpan_dan_muat_kembali(index, tiga_dokumen, tmp_path):
    index.sync(tiga_dokumen)
    baru = HybridIndex()
    assert baru.load(config.INDEX_DIR) is True
    assert len(baru) == len(index) and baru.doc_ids() == index.doc_ids()
    hasil = baru.hybrid_search("bm25 dense fusion", top_k=3)
    assert len(hasil) == 3


def test_muat_dari_folder_kosong_mengembalikan_false(tmp_path):
    assert HybridIndex().load(str(tmp_path / "kosong")) is False


def test_hybrid_search_hasil_dan_peringkat(index, tiga_dokumen):
    index.sync(tiga_dokumen)
    hasil = index.hybrid_search("attention transformer", top_k=5)
    assert 1 <= len(hasil) <= 5
    assert hasil[0]["filename"] == "transformer.pdf"
    skor = [h["rrf_score"] for h in hasil]
    assert skor == sorted(skor, reverse=True)
    for h in hasil:
        assert {"lex_rank", "sem_rank", "rrf_score", "text", "chunk_index"} <= h.keys()


def test_rrf_rumus_skor(index, tiga_dokumen):
    """skor = w_bm25/(eta + peringkat_bm25) + w_dense/(eta + peringkat_dense), peringkat mulai dari 1."""
    index.sync(tiga_dokumen)
    hasil = index.hybrid_search("bm25 dense fusion hybrid", top_k=3)
    eta = config.RRF_ETA
    top = hasil[0]
    pool = min(max(3 * 5, 50), len(index))
    lex = top["lex_rank"] or pool + 1
    sem = top["sem_rank"] or pool + 1
    assert top["rrf_score"] == pytest.approx(config.RRF_W_BM25 / (eta + lex) + config.RRF_W_DENSE / (eta + sem))


def test_rrf_berbobot_dari_validasi(index, tiga_dokumen, monkeypatch):
    """Bobot dan eta hasil pemilihan pada data validasi (mis. eta 10, BM25 0.7, dense 0.3) dipakai pada rumus."""
    monkeypatch.setattr(config, "RRF_ETA", 10)
    monkeypatch.setattr(config, "RRF_W_BM25", 0.7)
    monkeypatch.setattr(config, "RRF_W_DENSE", 0.3)
    index.sync(tiga_dokumen)
    hasil = index.hybrid_search("bm25 dense fusion hybrid", top_k=3)
    pool = min(max(3 * 5, 50), len(index))
    for h in hasil:
        lex = h["lex_rank"] or pool + 1
        sem = h["sem_rank"] or pool + 1
        assert h["rrf_score"] == pytest.approx(0.7 / (10 + lex) + 0.3 / (10 + sem))
    skor = [h["rrf_score"] for h in hasil]
    assert skor == sorted(skor, reverse=True)


def test_K2_filter_dokumen_tidak_cocok(index, tiga_dokumen):
    index.sync(tiga_dokumen)
    assert index.hybrid_search("apa saja", allowed_doc_ids={"tidak-ada"}) == []


def test_filter_dokumen_membatasi_hasil(index, tiga_dokumen):
    index.sync(tiga_dokumen)
    hasil = index.hybrid_search("attention konvolusi bm25", top_k=10, allowed_doc_ids={"b2"})
    assert hasil and {h["doc_id"] for h in hasil} == {"b2"}


def test_K3_max_per_doc_menyeimbangkan(index, tiga_dokumen):
    index.sync(tiga_dokumen)
    hasil = index.hybrid_search("attention konvolusi bm25 hybrid", top_k=9, max_per_doc=2)
    hitung = {}
    for h in hasil:
        hitung[h["doc_id"]] = hitung.get(h["doc_id"], 0) + 1
    assert max(hitung.values()) <= 2


def test_K4_top_k_membatasi_jumlah(index, tiga_dokumen):
    index.sync(tiga_dokumen)
    assert len(index.hybrid_search("attention", top_k=2)) == 2


def test_kata_tak_dikenal_tetap_dijawab_oleh_dense(index, tiga_dokumen):
    index.sync(tiga_dokumen)
    hasil = index.hybrid_search("zzzzqqq", top_k=3)
    assert len(hasil) == 3
    assert all(h["lex_rank"] is None for h in hasil)       # BM25 tidak menemukan apa pun


# ---------------------------------------------------------------- reranker & model embedding
def _mini_index(tmp_path):
    from retrieval import HybridIndex
    docs = []
    for i, topic in enumerate(["klasifikasi sentimen", "deteksi citra medis", "chatbot hukum"]):
        p = tmp_path / f"d{i}.txt"
        p.write_text((f"{topic} " * 120).strip(), encoding="utf-8")
        docs.append({"id": f"d{i}", "filename": f"d{i}.pdf", "text_path": str(p)})
    idx = HybridIndex()
    idx.sync(docs)
    return idx


def test_rerank_menambah_skor_dan_tanpa_rerank_tidak(tmp_path, monkeypatch):
    import config
    idx = _mini_index(tmp_path)
    monkeypatch.setattr(config, "RERANKER_MODEL", "fake-reranker")
    hasil = idx.hybrid_search("deteksi citra medis", top_k=3, rerank=True)
    assert all("rerank_score" in r for r in hasil)
    assert hasil[0]["doc_id"] == "d1"
    tanpa = idx.hybrid_search("deteksi citra medis", top_k=3, rerank=False)
    assert all("rerank_score" not in r for r in tanpa)


def test_rerank_nonaktif_bila_model_kosong(tmp_path, monkeypatch):
    import config
    idx = _mini_index(tmp_path)
    monkeypatch.setattr(config, "RERANKER_MODEL", "")
    assert all("rerank_score" not in r for r in idx.hybrid_search("chatbot hukum", top_k=2))


def test_index_ditolak_bila_model_embedding_berubah(tmp_path, monkeypatch):
    import config
    from retrieval import HybridIndex
    idx = _mini_index(tmp_path)
    folder = str(tmp_path / "idx")
    idx.save(folder)
    assert HybridIndex().load(folder) is True
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "model-lain")
    assert HybridIndex().load(folder) is False


def test_sync_menghitung_ulang_semua_bila_model_berubah(tmp_path, monkeypatch):
    import config
    idx = _mini_index(tmp_path)
    awal = idx.meta["added_chunks"]
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "model-lain")
    docs = [{"id": f"d{i}", "filename": f"d{i}.pdf", "text_path": str(tmp_path / f"d{i}.txt")} for i in range(3)]
    idx.sync(docs)
    assert idx.meta["added_chunks"] == awal and idx.meta["embedding_model"] == "model-lain"
