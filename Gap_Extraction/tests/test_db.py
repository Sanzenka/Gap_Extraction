"""White-box: db.py (SQLite untuk dokumen dan riwayat)"""

import pytest

import config
import db


@pytest.fixture(autouse=True)
def _db_bersih():
    db.init()
    for d in db.list_documents():
        db.delete_document(d["id"])
    for a in db.list_analyses():
        db.delete_analysis(a["id"])
    yield


def _doc(i="d0000001", sha="s1", name="a.pdf"):
    return {"id": i, "filename": name, "sha1": sha, "title": "", "num_chars": 1000,
            "num_pages": 2, "uploaded_at": db.now()}


def _analysis(i="20260101_000000_aaaa", q="apa gap?", status="done", waktu="2026-01-01T00:00:00"):
    return {"id": i, "query": q, "answer": "jawaban tentang BM25", "sources": [{"filename": "a.pdf"}],
            "doc_ids": ["d0000001"], "settings": {"top_k": 10}, "elapsed": 1.2,
            "status": status, "created_at": waktu}


def test_tambah_dan_daftar_dokumen():
    db.add_document(_doc())
    docs = db.list_documents()
    assert len(docs) == 1 and docs[0]["filename"] == "a.pdf"


def test_cari_dokumen_berdasarkan_id_dan_sha1():
    db.add_document(_doc())
    assert db.get_document("d0000001")["sha1"] == "s1"
    assert db.get_document("tidak-ada") is None
    assert db.find_by_sha1("s1")["id"] == "d0000001"
    assert db.find_by_sha1("zzz") is None


def test_hapus_dokumen():
    db.add_document(_doc())
    db.delete_document("d0000001")
    assert db.list_documents() == []


def test_sha1_unik_menolak_duplikat_di_level_db():
    db.add_document(_doc("d0000001", "s1"))
    # id sama -> PRIMARY KEY melanggar
    with pytest.raises(Exception):
        db.add_document(_doc("d0000001", "s2"))


def test_simpan_dan_baca_analisis():
    db.save_analysis(_analysis())
    a = db.get_analysis("20260101_000000_aaaa")
    assert a["sources"][0]["filename"] == "a.pdf"
    assert a["settings"]["top_k"] == 10
    assert a["doc_ids"] == ["d0000001"]


def test_daftar_analisis_dan_pencarian():
    db.save_analysis(_analysis("20260101_000000_aaaa", "keterbatasan metode", waktu="2026-01-01T00:00:00"))
    db.save_analysis(_analysis("20260102_000000_bbbb", "saran lanjutan", waktu="2026-01-02T00:00:00"))
    assert len(db.list_analyses()) == 2
    hasil = db.list_analyses("keterbatasan")
    assert len(hasil) == 1 and hasil[0]["id"] == "20260101_000000_aaaa"
    assert db.list_analyses("tidak-ada-kata-ini") == []
    assert db.list_analyses()[0]["id"] == "20260102_000000_bbbb"      # terbaru dulu


def test_hapus_analisis():
    db.save_analysis(_analysis())
    assert db.delete_analysis("20260101_000000_aaaa") is True
    assert db.delete_analysis("20260101_000000_aaaa") is False
    assert db.get_analysis("20260101_000000_aaaa") is None
