"""
White-box: main.py (jalur keputusan pada endpoint)
_ingest (unggah):  K1 bukan .pdf | K2 ukuran > batas | K3 duplikat | K4 PDF tidak terbaca | K5 teks < MIN_CHARS | sukses
analyze:           K1 query kosong | K2 model belum siap | K3 index kosong | K4 tak ada dokumen terpilih terindeks |
                   K5 server sibuk (429) | sukses | berhenti | galat saat generasi
index:             K1 model belum siap | K2 tak ada dokumen | K3 sedang berjalan (409) | sukses
"""

import asyncio
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

import config
import db
import main
import testkit


@pytest.fixture()
def client():
    with TestClient(main.app) as c:
        # tunggu model palsu siap
        for _ in range(100):
            if c.get("/api/status").json()["models"]["ready"]:
                break
            time.sleep(0.05)
        _reset(c)
        yield c
        _reset(c)


def _reset(c):
    for d in c.get("/api/documents").json():
        c.delete(f"/api/documents/{d['id']}")
    for a in c.get("/api/analyses").json():
        c.delete(f"/api/analyses/{a['id']}")
    main.index.records, main.index.embeddings = [], None
    main.index.bm25 = main.index.faiss_index = None
    main.stop_event.clear()


def _upload(c, path, nama=None, tipe="application/pdf"):
    with open(path, "rb") as f:
        r = c.post("/api/documents", files=[("files", (nama or path.split("/")[-1], f, tipe))])
    assert r.status_code == 200
    return r.json()["results"][0]


def _bangun_index(c):
    assert c.post("/api/index").status_code == 200
    for _ in range(300):
        st = c.get("/api/status").json()["index"]
        if not st["running"]:
            return st
        time.sleep(0.05)
    raise AssertionError("index tidak selesai")


def _sse(c, body):
    ev, cur = [], None
    with c.stream("POST", "/api/analyze", json=body) as r:
        assert r.status_code == 200
        for line in r.iter_lines():
            if line.startswith("event:"):
                cur = line[6:].strip()
            elif line.startswith("data:"):
                ev.append((cur, json.loads(line[5:])))
    return ev


# ------------------------------------------------------------------ unggah
def test_unggah_sukses(client, pdf_factory):
    r = _upload(client, pdf_factory(600, 1))
    assert r["ok"] is True and r["document"]["num_chars"] > 0
    assert len(client.get("/api/documents").json()) == 1


def test_unggah_K1_bukan_pdf(client, tmp_path):
    p = tmp_path / "catatan.txt"
    p.write_text("halo")
    r = _upload(client, str(p), tipe="text/plain")
    assert r["ok"] is False and "PDF" in r["error"]


def test_unggah_K2_ukuran_melebihi_batas(client, pdf_factory, monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 0)
    r = _upload(client, pdf_factory(600, 2))
    assert r["ok"] is False and "Ukuran" in r["error"]


def test_unggah_K3_duplikat(client, pdf_factory):
    p = pdf_factory(600, 3)
    assert _upload(client, p)["ok"] is True
    r = _upload(client, p, nama="salinan.pdf")
    assert r["ok"] is False and "Sudah diunggah" in r["error"]


def test_unggah_K4_pdf_rusak(client, tmp_path):
    p = tmp_path / "rusak.pdf"
    p.write_bytes(b"bukan pdf sungguhan")
    r = _upload(client, str(p))
    assert r["ok"] is False and "tidak dapat dibaca" in r["error"]


def test_unggah_K5_pdf_scan_tanpa_teks(client, pdf_factory):
    r = _upload(client, pdf_factory(text="", name="scan.pdf"))
    assert r["ok"] is False and "scan" in r["error"]
    assert client.get("/api/documents").json() == []         # tidak ada sisa berkas/data


def test_unggah_banyak_berkas_sekaligus(client, pdf_factory):
    paths = [pdf_factory(600, s) for s in (11, 12, 13)]
    files = [("files", (p.split("/")[-1], open(p, "rb"), "application/pdf")) for p in paths]
    res = client.post("/api/documents", files=files).json()["results"]
    assert [x["ok"] for x in res] == [True, True, True]


def test_hapus_dokumen(client, pdf_factory):
    d = _upload(client, pdf_factory(600, 4))["document"]
    assert client.delete(f"/api/documents/{d['id']}").status_code == 200
    assert client.get("/api/documents").json() == []
    assert client.delete(f"/api/documents/{d['id']}").status_code == 404


def test_hapus_dokumen_id_tidak_valid(client):
    assert client.delete("/api/documents/../../etc").status_code in (404, 405)
    assert client.delete("/api/documents/ZZZ").status_code == 404


# ------------------------------------------------------------------ index
def test_index_K2_tanpa_dokumen(client):
    assert client.post("/api/index").status_code == 400


def test_index_sukses_dan_status(client, pdf_factory):
    _upload(client, pdf_factory(1200, 21))
    _upload(client, pdf_factory(1200, 22))
    assert client.get("/api/status").json()["index"]["pending"] == 2
    st = _bangun_index(client)
    assert st["chunks"] > 0 and st["docs_indexed"] == 2 and st["pending"] == 0 and st["stale"] is False


def test_index_stale_setelah_hapus(client, pdf_factory):
    d = _upload(client, pdf_factory(1200, 23))["document"]
    _upload(client, pdf_factory(1200, 24))
    _bangun_index(client)
    client.delete(f"/api/documents/{d['id']}")
    st = client.get("/api/status").json()["index"]
    assert st["removed"] == 1 and st["stale"] is True


def test_index_K3_sedang_berjalan_409(client, pdf_factory):
    _upload(client, pdf_factory(600, 25))
    main.job["running"] = True
    try:
        assert client.post("/api/index").status_code == 409
    finally:
        main.job["running"] = False


def test_index_gagal_dicatat_di_status(client, pdf_factory, monkeypatch):
    _upload(client, pdf_factory(600, 26))
    def rusak(*a, **k): raise RuntimeError("meledak")
    monkeypatch.setattr(main.index, "sync", rusak)
    st = _bangun_index(client)
    assert st["error"] == "meledak"


# ------------------------------------------------------------------ analisis
def test_analisis_K1_query_kosong(client):
    assert client.post("/api/analyze", json={"query": "   "}).status_code == 400


def test_analisis_K3_index_kosong(client):
    assert client.post("/api/analyze", json={"query": "apa gap?"}).status_code == 400


def test_analisis_K2_model_belum_siap(client, monkeypatch):
    monkeypatch.setitem(main.models, "ready", False)
    r = client.post("/api/analyze", json={"query": "apa gap?"})
    assert r.status_code == 503


def test_analisis_K4_tanpa_dokumen_terpilih_terindeks(client, pdf_factory):
    _upload(client, pdf_factory(1200, 31))
    _bangun_index(client)
    r = client.post("/api/analyze", json={"query": "apa gap?", "doc_ids": ["tidakada"]})
    assert r.status_code == 400


def test_analisis_K5_server_sibuk_429(client, pdf_factory):
    _upload(client, pdf_factory(1200, 32))
    _bangun_index(client)
    main.gen_lock.acquire()
    try:
        assert client.post("/api/analyze", json={"query": "apa gap?"}).status_code == 429
    finally:
        main.gen_lock.release()


def test_analisis_sukses_dan_tersimpan_di_riwayat(client, pdf_factory):
    _upload(client, pdf_factory(1500, 33))
    _upload(client, pdf_factory(1500, 34))
    _bangun_index(client)
    ev = _sse(client, {"query": "Identifikasi research gap", "top_k": 6})
    nama = [e for e, _ in ev]
    assert nama[0] == "status" and "sources" in nama and "token" in nama and nama[-1] == "done"
    done = dict(ev)["done"]
    assert done["status"] == "done"
    a = client.get(f"/api/analyses/{done['id']}").json()
    assert a["status"] == "done" and a["answer"].startswith("## Ringkasan")
    assert 1 <= len(a["sources"]) <= 6
    assert {"lex_rank", "sem_rank", "rrf_score", "snippet"} <= a["sources"][0].keys()
    assert not main.gen_lock.locked()


def test_analisis_dengan_filter_dokumen(client, pdf_factory):
    d1 = _upload(client, pdf_factory(1500, 35, name="satu.pdf"))["document"]
    _upload(client, pdf_factory(1500, 36, name="dua.pdf"))
    _bangun_index(client)
    ev = _sse(client, {"query": "metode", "doc_ids": [d1["id"]], "top_k": 8})
    sumber = dict(ev)["sources"]
    assert {s["doc_id"] for s in sumber} == {d1["id"]}


def test_review_mencakup_setiap_jurnal_dan_menyimpan_status_batas(client, pdf_factory, monkeypatch):
    for seed in (71, 72):
        _upload(client, pdf_factory(1500, seed, name=f"paper{seed}.pdf"))
    _bangun_index(client)
    calls = []

    class ReviewLLM:
        def stream(self, instruction, evidence, stop, limit):
            calls.append([c["filename"] for c in evidence])
            yield "catatan"
            if len(calls) == 1:
                raise main.TokenLimitReached()

    monkeypatch.setattr(main, "llm", ReviewLLM())
    ev = dict(_sse(client, {"query": "Analisis per jurnal", "paper_review": True, "top_k": 1}))
    assert {tuple(c) for c in calls[:2]} == {("paper71.pdf",), ("paper72.pdf",)}
    assert set(calls[2]) == {"paper71.pdf", "paper72.pdf"}
    assert ev["done"]["status"] == "length"
    saved = client.get("/api/analyses/" + ev["done"]["id"]).json()
    assert saved["status"] == "length" and "Usulan penelitian selanjutnya" in saved["answer"]


def test_analisis_berhenti_menyimpan_jawaban_parsial(client, pdf_factory, monkeypatch):
    """TestClient tidak mengalirkan SSE secara real-time, jadi tombol Berhenti disimulasikan:
    LLM palsu mengaktifkan stop_event setelah 4 token (sama seperti yang dilakukan /api/analyze/stop).
    Pengujian aliran nyata (HTTP sungguhan) ada di run_blackbox_tests.py skenario A-06."""
    _upload(client, pdf_factory(1500, 37))
    _bangun_index(client)

    class BerhentiSetelah4:
        def stream(self, query, chunks, stop, max_new_tokens=900):
            for i in range(50):
                if stop.is_set():
                    return
                yield f"kata{i} "
                if i == 3:
                    main.stop_event.set()      # = POST /api/analyze/stop

    monkeypatch.setattr(main, "llm", BerhentiSetelah4())
    ev = _sse(client, {"query": "uji henti"})
    done = dict(ev)["done"]
    assert done["status"] == "stopped"
    a = client.get(f"/api/analyses/{done['id']}").json()
    assert a["status"] == "stopped" and a["answer"].strip() == "kata0 kata1 kata2 kata3"
    assert not main.gen_lock.locked()


def test_endpoint_stop_mengaktifkan_stop_event(client):
    main.stop_event.clear()
    assert client.post("/api/analyze/stop").json() == {"status": "stopping"}
    assert main.stop_event.is_set()
    main.stop_event.clear()


def test_putus_stream_tetap_menyelesaikan_riwayat(client, pdf_factory, monkeypatch):
    _upload(client, pdf_factory(600, 86))
    _bangun_index(client)
    resume = threading.Event()

    class SlowLLM:
        def stream(self, query, chunks, stop, limit):
            assert resume.wait(10)
            if not stop.is_set():
                yield "Kesimpulan lengkap."

    monkeypatch.setattr(main, "llm", SlowLLM())
    async def disconnect():
        response = main.analyze(main.AnalyzeRequest(query="kesimpulan"), None)
        assert "event: status" in await anext(response.body_iterator)
        await response.body_iterator.aclose()

    try:
        asyncio.run(disconnect())
    finally:
        resume.set()
    assert main.gen_lock.acquire(timeout=10)
    main.gen_lock.release()
    entry = main.db.get_analysis(main.db.list_analyses()[0]["id"])
    assert (entry["status"], entry["answer"]) == ("done", "Kesimpulan lengkap.")


def test_analisis_galat_saat_generasi_dilaporkan(client, pdf_factory, monkeypatch):
    _upload(client, pdf_factory(1500, 38))
    _bangun_index(client)
    class Rusak:
        def stream(self, *a, **k):
            raise RuntimeError("GPU habis memori")
            yield ""
    monkeypatch.setattr(main, "llm", Rusak())
    ev = _sse(client, {"query": "uji galat"})
    nama = [e for e, _ in ev]
    assert "error" in nama and dict(ev)["done"]["status"] == "error"
    assert not main.gen_lock.locked()


# ------------------------------------------------------------------ riwayat
def test_riwayat_buka_cari_hapus(client, pdf_factory):
    _upload(client, pdf_factory(1500, 41))
    _bangun_index(client)
    id1 = dict(_sse(client, {"query": "keterbatasan penelitian"}))["done"]["id"]
    assert [h["id"] for h in client.get("/api/analyses").json()] == [id1]
    assert len(client.get("/api/analyses", params={"q": "keterbatasan"}).json()) == 1
    assert client.get("/api/analyses", params={"q": "zzz-tidak-ada"}).json() == []
    assert client.delete(f"/api/analyses/{id1}").status_code == 200
    assert client.get(f"/api/analyses/{id1}").status_code == 404
    assert client.delete(f"/api/analyses/{id1}").status_code == 404


def test_riwayat_id_tidak_valid(client):
    assert client.get("/api/analyses/ID-TIDAK-VALID!").status_code == 404


def test_halaman_utama_dan_statis(client):
    assert client.get("/").status_code == 200
    assert client.get("/static/script.js").status_code == 200
