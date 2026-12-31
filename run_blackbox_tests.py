"""
run_blackbox_tests.py — Pengujian black-box otomatis lewat API (seperti browser memanggil server).

Skrip menjalankan server SENDIRI dengan folder data sementara, jadi data asli Anda tidak tersentuh.

Cara pakai (server utama boleh dimatikan, supaya GPU tidak berebut):
    python run_blackbox_tests.py              # model ASLI (Qwen + embedding), beberapa menit
    python run_blackbox_tests.py --fake       # model palsu, cepat, hanya untuk mencoba skrip
    python run_blackbox_tests.py --tokens 300 # batasi panjang jawaban saat uji analisis (default 250)

Hasil: hasil_pengujian_blackbox.csv dan hasil_pengujian_blackbox.md
Skenario yang menyangkut tampilan (tombol nonaktif, label, dsb.) ditandai "Manual (UI)" dan
perlu Anda uji sendiri dengan screenshot.
"""

import argparse
import csv
import os
import sys
import tempfile
import time
import traceback

import httpx

from testkit import ServerProcess, make_pdf, make_text, stream_analyze

OUT_CSV = "hasil_pengujian_blackbox.csv"
OUT_MD = "hasil_pengujian_blackbox.md"
HASIL = []          # daftar baris hasil


def catat(id_, fitur, skenario, masukan, harapan, aktual, ok, metode="Otomatis (API)"):
    status = {True: "Sesuai", False: "Tidak sesuai", None: "Belum diuji"}[ok]
    HASIL.append({"ID": id_, "Fitur": fitur, "Skenario": skenario, "Masukan": masukan,
                  "Hasil yang Diharapkan": harapan, "Hasil Aktual": aktual, "Status": status, "Metode": metode})
    print(f"  [{status:12}] {id_}  {skenario}")


def jalankan(id_, fitur, skenario, masukan, harapan, fn):
    """fn() -> (ok: bool, aktual: str). Galat tak terduga dicatat sebagai Tidak sesuai."""
    try:
        ok, aktual = fn()
    except Exception as e:
        ok, aktual = False, f"Galat tak terduga: {e!r}"
        traceback.print_exc()
    catat(id_, fitur, skenario, masukan, harapan, aktual, ok)


def manual(id_, fitur, skenario, masukan, harapan, petunjuk):
    catat(id_, fitur, skenario, masukan, harapan, f"(isi manual) {petunjuk}", None, metode="Manual (UI)")


def tunggu_index(c, base, batas=1800):
    t0 = time.time()
    while time.time() - t0 < batas:
        st = c.get(base + "/api/status").json()["index"]
        if not st["running"]:
            return st
        time.sleep(0.3)
    raise TimeoutError("Index tidak selesai")


def unggah(c, base, path, nama=None, tipe="application/pdf"):
    with open(path, "rb") as f:
        r = c.post(base + "/api/documents", files=[("files", (nama or os.path.basename(path), f, tipe))], timeout=120)
    return r.json()["results"][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true", help="pakai model palsu (cepat)")
    ap.add_argument("--tokens", type=int, default=250, help="maks token jawaban saat uji analisis")
    ap.add_argument("--embed-device", default="cpu", help="cpu atau cuda")
    args = ap.parse_args()

    work = tempfile.mkdtemp(prefix="rag_bb_")
    pdfs = {}
    for k, (n, seed, topik) in {"a": (3000, 1, "transformer"), "b": (3000, 2, "konvolusi"), "c": (3000, 3, "bm25"),
                                "d": (3000, 4, "ontologi")}.items():
        pdfs[k] = make_pdf(make_text(n, seed, topik), os.path.join(work, f"jurnal_{k}.pdf"))
    scan = make_pdf("", os.path.join(work, "scan.pdf"))
    docx = os.path.join(work, "catatan.docx"); open(docx, "wb").write(b"PK bukan pdf")

    srv = ServerProcess(fake=args.fake, embed_device=args.embed_device)
    print(f"Menjalankan server uji ({'model palsu' if args.fake else 'model ASLI'}) ... ")
    srv.start()
    base = srv.url
    c = httpx.Client(timeout=60)
    ids = {}
    print("Server siap. Menjalankan skenario:\n")

    try:
        # ---------------------------------------------------------------- UNGGAH
        def u01():
            r = unggah(c, base, pdfs["a"])
            docs = c.get(base + "/api/documents").json()
            ids["a"] = r.get("document", {}).get("id")
            ok = r["ok"] and len(docs) == 1 and docs[0]["filename"] == "jurnal_a.pdf" and docs[0]["num_chars"] > 0
            return ok, f"Diterima={r['ok']}; daftar dokumen berisi {len(docs)} berkas; {docs[0]['num_chars']} karakter terbaca"
        jalankan("U-01", "Unggah", "Satu PDF valid", "1 berkas PDF berteks", "Diterima dan muncul di daftar dokumen", u01)

        def u02():
            files = [("files", (os.path.basename(pdfs[k]), open(pdfs[k], "rb"), "application/pdf")) for k in "bcd"]
            res = c.post(base + "/api/documents", files=files, timeout=180).json()["results"]
            for k, r in zip("bcd", res):
                ids[k] = r.get("document", {}).get("id")
            n = len(c.get(base + "/api/documents").json())
            return all(r["ok"] for r in res) and n == 4, f"{sum(r['ok'] for r in res)} dari 3 berkas diterima; total dokumen {n}"
        jalankan("U-02", "Unggah", "Beberapa PDF sekaligus", "3 berkas PDF", "Seluruh berkas diterima dan diproses", u02)

        def u03():
            r = unggah(c, base, docx, tipe="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
            return (not r["ok"]) and "PDF" in r["error"], f"Diterima={r['ok']}; pesan: {r.get('error')}"
        jalankan("U-03", "Unggah", "Berkas bukan PDF (.docx)", "catatan.docx", "Ditolak dengan pesan hanya PDF yang diterima", u03)

        def u04():
            r = unggah(c, base, scan)
            n = len(c.get(base + "/api/documents").json())
            return (not r["ok"]) and "teks" in r["error"] and n == 4, f"Diterima={r['ok']}; pesan: {r.get('error')}; total dokumen tetap {n}"
        jalankan("U-04", "Unggah", "PDF hasil scan tanpa teks", "PDF halaman tanpa teks", "Ditolak dengan pesan PDF tidak berisi teks", u04)

        def u05():
            r = unggah(c, base, pdfs["a"], nama="salinan_jurnal_a.pdf")
            n = len(c.get(base + "/api/documents").json())
            return (not r["ok"]) and "Sudah diunggah" in r["error"] and n == 4, f"Diterima={r['ok']}; pesan: {r.get('error')}"
        jalankan("U-05", "Unggah", "PDF yang sama diunggah dua kali", "Isi PDF identik, nama berbeda", "Ditolak sebagai duplikat", u05)

        # ---------------------------------------------------------------- VALIDASI SEBELUM INDEX
        def a01():
            r = c.post(base + "/api/analyze", json={"query": "apa research gap-nya?"})
            return r.status_code == 400 and "Index" in r.json()["detail"], f"HTTP {r.status_code}; pesan: {r.json().get('detail')}"
        jalankan("A-01", "Analisis", "Analisis sebelum index dibangun (sisi server)", "Instruksi valid, index belum ada",
                 "Ditolak (HTTP 400) dengan pesan index belum dibangun", a01)
        manual("A-01-UI", "Analisis", "Tombol Kirim sebelum index dibangun", "Buka halaman baru tanpa index",
               "Tombol Kirim nonaktif", "screenshot tombol Kirim berwarna abu-abu")

        def a02():
            r = c.post(base + "/api/analyze", json={"query": "   "})
            return r.status_code == 400, f"HTTP {r.status_code}; pesan: {r.json().get('detail')}"
        jalankan("A-02", "Analisis", "Instruksi kosong (sisi server)", "Instruksi berisi spasi saja", "Ditolak (HTTP 400)", a02)
        manual("A-02-UI", "Analisis", "Tombol Kirim saat instruksi kosong", "Kolom instruksi dikosongkan", "Tombol Kirim nonaktif",
               "screenshot kolom kosong dan tombol nonaktif")

        # ---------------------------------------------------------------- INDEX
        def i01():
            r = c.post(base + "/api/index")
            st = tunggu_index(c, base)
            ok = r.status_code == 200 and st["error"] is None and st["chunks"] > 0 and st["docs_indexed"] == 4 and not st["stale"]
            ids["chunks_awal"] = st["chunks"]
            return ok, f"HTTP {r.status_code}; {st['chunks']} chunk dari {st['docs_indexed']} dokumen; stale={st['stale']}; galat={st['error']}"
        jalankan("I-01", "Index", "Membangun index pertama", "4 dokumen terunggah", "Index selesai, status terbaru, semua dokumen terindeks", i01)

        def u06():
            r = c.delete(base + f"/api/documents/{ids['d']}")
            daftar = c.get(base + "/api/documents").json()
            st = c.get(base + "/api/status").json()["index"]
            again = c.delete(base + f"/api/documents/{ids['d']}").status_code
            ok = r.status_code == 200 and len(daftar) == 3 and st["removed"] == 1 and st["stale"] and again == 404
            return ok, f"HTTP {r.status_code}; sisa dokumen {len(daftar)}; index removed={st['removed']}, stale={st['stale']}; hapus ulang -> HTTP {again}"
        jalankan("U-06", "Dokumen", "Menghapus dokumen yang sudah terindeks", "Hapus jurnal_d.pdf", "Dokumen hilang dari daftar dan index ditandai perlu diperbarui", u06)

        def i02():
            baru = make_pdf(make_text(3000, 9, "ontologi"), os.path.join(work, "jurnal_baru.pdf"))
            r = unggah(c, base, baru)
            st0 = c.get(base + "/api/status").json()["index"]
            c.post(base + "/api/index")
            st = tunggu_index(c, base)
            ok = r["ok"] and st0["pending"] == 1 and st["pending"] == 0 and st["removed"] == 0 and not st["stale"] and st["docs_indexed"] == 4
            return ok, f"Sebelum: pending={st0['pending']}, removed={st0['removed']}; sesudah: {st['chunks']} chunk, {st['docs_indexed']} dokumen, stale={st['stale']}"
        jalankan("I-02", "Index", "Menambah dokumen lalu memperbarui index", "1 dokumen baru setelah 1 dihapus", "Index sinkron (pending=0, removed=0)", i02)

        # ---------------------------------------------------------------- ANALISIS
        def a03():
            r = stream_analyze(base, {"query": "Identifikasi dan rangkum research gap dari jurnal-jurnal ini.", "max_new_tokens": args.tokens})
            ada_judul = "## Ringkasan" in r["answer"]
            ada_nama = any(f"jurnal_{k}" in r["answer"] for k in "abcdbaru")
            ok = r["http"] == 200 and r["done"] and r["done"]["status"] == "done" and r["n_tokens"] > 0 and len(r["sources"]) > 0 and ada_judul
            ids["analisis"] = r["done"]["id"] if r["done"] else None
            return ok, (f"HTTP {r['http']}; {r['n_tokens']} token; jawaban bertahap={r['events'].count('token') > 1}; "
                        f"judul Ringkasan={ada_judul}; menyebut nama berkas={ada_nama}; {len(r['sources'])} sumber; {r['t_total']:.1f} dtk")
        jalankan("A-03", "Analisis", "Instruksi research gap pada semua dokumen", "Instruksi bawaan, top-k 10", "Jawaban tampil bertahap, berformat, disertai sumber", a03)

        def a04():
            docs = c.get(base + "/api/documents").json()
            pilih = [d for d in docs if d["filename"] == "jurnal_b.pdf"][0]["id"]
            r = stream_analyze(base, {"query": "keterbatasan penelitian", "doc_ids": [pilih], "top_k": 8, "max_new_tokens": 100})
            semua = {s["doc_id"] for s in r["sources"]}
            return r["http"] == 200 and semua == {pilih} and len(r["sources"]) > 0, f"{len(r['sources'])} sumber; doc_id sumber = {sorted(semua)} (dipilih {pilih})"
        jalankan("A-04", "Analisis", "Memilih sebagian dokumen", "Hanya jurnal_b.pdf dicentang", "Seluruh sumber berasal dari dokumen terpilih", a04)

        def a05():
            r = stream_analyze(base, {"query": "transformer konvolusi bm25 ontologi", "top_k": 10, "max_per_doc": 3, "max_new_tokens": 100})
            hit = {}
            for s in r["sources"]:
                hit[s["filename"]] = hit.get(s["filename"], 0) + 1
            return r["http"] == 200 and max(hit.values()) <= 3 and len(hit) >= 2, f"Chunk per jurnal: {hit}"
        jalankan("A-05", "Analisis", "Opsi seimbangkan antar jurnal", "max_per_doc = 3, top-k 10", "Maksimal 3 chunk per jurnal", a05)

        def a06():
            def hentikan(n):
                if n == 3:
                    httpx.post(base + "/api/analyze/stop", timeout=10)
            r = stream_analyze(base, {"query": "uji tombol berhenti", "max_new_tokens": 400}, on_token=hentikan)
            time.sleep(1.0)
            tersimpan = c.get(base + f"/api/analyses/{r['done']['id']}").json() if r["done"] else {}
            ok = r["done"] and r["done"]["status"] == "stopped" and tersimpan.get("status") == "stopped" and r["n_tokens"] < 400
            return bool(ok), f"Status akhir={r['done'] and r['done']['status']}; token diterima={r['n_tokens']}; tersimpan di riwayat dengan status={tersimpan.get('status')}"
        jalankan("A-06", "Analisis", "Menekan Berhenti di tengah jawaban", "Stop setelah 3 token", "Generasi berhenti, jawaban parsial tersimpan berstatus dihentikan", a06)

        def a07():
            a = c.get(base + f"/api/analyses/{ids['analisis']}").json()
            s = a["sources"][0]
            kunci = {"filename", "chunk_index", "rrf_score", "lex_rank", "sem_rank", "snippet"}
            ok = kunci <= s.keys() and s["rrf_score"] > 0 and len(s["snippet"]) > 0
            return ok, f"Kunci sumber: {sorted(s.keys())}; contoh: {s['filename']} bagian {s['chunk_index']}, BM25 #{s['lex_rank']}, Dense #{s['sem_rank']}, RRF {s['rrf_score']:.4f}"
        jalankan("A-07", "Hasil", "Isi daftar sumber", "Hasil analisis A-03", "Sumber memuat nama berkas, bagian, peringkat BM25, Dense, dan skor RRF", a07)

        # ---------------------------------------------------------------- RIWAYAT
        def r01():
            daftar = c.get(base + "/api/analyses").json()
            cari = c.get(base + "/api/analyses", params={"q": "keterbatasan"}).json()
            kosong = c.get(base + "/api/analyses", params={"q": "kata-yang-tidak-ada-zzz"}).json()
            detail = c.get(base + f"/api/analyses/{ids['analisis']}").json()
            ok = len(daftar) >= 3 and len(cari) >= 1 and kosong == [] and detail["answer"] != ""
            return ok, f"{len(daftar)} riwayat; pencarian 'keterbatasan' -> {len(cari)}; pencarian kata asing -> {len(kosong)}; detail terbuka"
        jalankan("R-01", "Riwayat", "Daftar, cari, dan buka riwayat", "Kata kunci 'keterbatasan'", "Riwayat tampil, pencarian memfilter, detail terbuka", r01)

        def r02():
            r = c.delete(base + f"/api/analyses/{ids['analisis']}")
            g = c.get(base + f"/api/analyses/{ids['analisis']}").status_code
            lagi = c.delete(base + f"/api/analyses/{ids['analisis']}").status_code
            return r.status_code == 200 and g == 404 and lagi == 404, f"Hapus -> HTTP {r.status_code}; buka lagi -> HTTP {g}; hapus ulang -> HTTP {lagi}"
        jalankan("R-02", "Riwayat", "Menghapus riwayat", "Hapus satu riwayat", "Riwayat hilang dan tidak bisa dibuka lagi", r02)

        # ---------------------------------------------------------------- RESTART
        def i03():
            sebelum = c.get(base + "/api/status").json()["index"]["chunks"]
            n_riwayat = len(c.get(base + "/api/analyses").json())
            n_dok = len(c.get(base + "/api/documents").json())
            srv.stop()
            srv.port = srv.port           # port sama
            srv.start()
            sesudah = c.get(base + "/api/status").json()["index"]
            r2 = len(c.get(base + "/api/analyses").json())
            d2 = len(c.get(base + "/api/documents").json())
            ok = sesudah["chunks"] == sebelum and r2 == n_riwayat and d2 == n_dok and not sesudah["stale"]
            return ok, f"Chunk {sebelum} -> {sesudah['chunks']}; dokumen {n_dok} -> {d2}; riwayat {n_riwayat} -> {r2}; stale={sesudah['stale']}"
        jalankan("I-03", "Index", "Server dimatikan lalu dinyalakan ulang", "Restart proses server", "Index, dokumen, dan riwayat termuat kembali", i03)

        manual("U-UI", "Dokumen", "Label status dokumen di daftar", "Unggah dokumen baru lalu bangun index", "Label 'baru' berubah menjadi 'terindeks'", "screenshot sebelum dan sesudah")
        manual("A-UI", "Hasil", "Jawaban tampil bertahap di layar", "Jalankan analisis", "Teks muncul sedikit demi sedikit, bukan sekaligus", "screenshot atau rekam layar singkat")
    finally:
        srv.cleanup()

    # ---------------------------------------------------------------- LAPORAN
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(HASIL[0].keys()))
        w.writeheader(); w.writerows(HASIL)

    otomatis = [h for h in HASIL if h["Metode"].startswith("Otomatis")]
    sesuai = sum(h["Status"] == "Sesuai" for h in otomatis)
    pct = 100 * sesuai / len(otomatis)
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(f"# Hasil Pengujian Black-Box\n\nMode model: {'palsu (uji skrip)' if args.fake else 'asli (Qwen2.5-3B + embedding)'}  \n"
                f"Waktu: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("| ID | Fitur | Skenario | Masukan | Hasil yang Diharapkan | Hasil Aktual | Status | Metode |\n|---|---|---|---|---|---|---|---|\n")
        for h in HASIL:
            f.write("| " + " | ".join(str(h[k]).replace("|", "/") for k in h) + " |\n")
        f.write(f"\n**Persentase keberhasilan (skenario otomatis)** = {sesuai} / {len(otomatis)} x 100% = **{pct:.1f}%**\n\n")
        f.write("Skenario bermetode \"Manual (UI)\" belum dihitung; isi hasilnya setelah diuji lewat tampilan.\n")
    print(f"\nSelesai: {sesuai} dari {len(otomatis)} skenario otomatis sesuai ({pct:.1f}%).")
    print(f"Hasil tersimpan di {OUT_CSV} dan {OUT_MD}")
    return 0 if sesuai == len(otomatis) else 1


if __name__ == "__main__":
    sys.exit(main())
