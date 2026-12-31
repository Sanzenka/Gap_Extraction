"""
ukur_kinerja.py — Mengukur waktu proses sistem untuk 1, 3, dan 5 dokumen.

Skrip menjalankan server SENDIRI (folder data sementara). Matikan server utama dulu agar GPU tidak berebut.

    python ukur_kinerja.py                 # model ASLI, 5 kali ulang per ukuran
    python ukur_kinerja.py --repeat 3      # 3 kali ulang
    python ukur_kinerja.py --fake          # model palsu, hanya untuk mencoba skrip
    python ukur_kinerja.py --tokens 200 --words 3000

Yang diukur (detik): waktu unggah, waktu bangun index, waktu retrieval (sampai sumber diterima),
waktu ke token pertama, waktu total jawaban, dan kecepatan token/detik.
Satu putaran pertama dibuang sebagai pemanasan (pemuatan kernel GPU, cache).

Statistik:  rata-rata x̄ = Σxᵢ / n     simpang baku sampel s = √( Σ(xᵢ − x̄)² / (n − 1) )

Hasil: hasil_kinerja_mentah.csv (tiap percobaan) dan hasil_kinerja.md (tabel ringkas siap tempel).
"""

import argparse
import csv
import os
import statistics as st
import tempfile
import time

import httpx

from testkit import ServerProcess, make_pdf, make_text, stream_analyze

UKURAN = (1, 3, 5)


def tunggu_index(c, base):
    while True:
        s = c.get(base + "/api/status").json()["index"]
        if not s["running"]:
            if s["error"]:
                raise RuntimeError(s["error"])
            return s
        time.sleep(0.05)


def satu_putaran(c, base, pdfs, n, tokens):
    # bersihkan semua dokumen
    for d in c.get(base + "/api/documents").json():
        c.delete(base + f"/api/documents/{d['id']}")

    files = [("files", (os.path.basename(p), open(p, "rb"), "application/pdf")) for p in pdfs[:n]]
    t = time.perf_counter()
    res = c.post(base + "/api/documents", files=files, timeout=600).json()["results"]
    t_unggah = time.perf_counter() - t
    if not all(r["ok"] for r in res):
        raise RuntimeError(f"Unggah gagal: {res}")

    t = time.perf_counter()
    c.post(base + "/api/index")
    s = tunggu_index(c, base)
    t_index = time.perf_counter() - t

    r = stream_analyze(base, {"query": "Identifikasi dan rangkum research gap dari jurnal-jurnal ini.",
                              "top_k": 10, "max_new_tokens": tokens})
    if r["http"] != 200 or not r["done"]:
        raise RuntimeError(f"Analisis gagal: {r['http']} {r.get('detail')} {r.get('error')}")
    gen = max(r["t_total"] - r["t_sources"], 1e-9)
    return {
        "unggah": t_unggah, "index": t_index, "retrieval": r["t_sources"],
        "token_pertama": r["t_first_token"] or float("nan"), "total_jawaban": r["t_total"],
        "token": r["n_tokens"], "token_per_detik": r["n_tokens"] / gen, "chunk": s["chunks"],
    }


def ringkas(xs):
    xs = [x for x in xs if x == x]
    m = st.mean(xs)
    s = st.stdev(xs) if len(xs) > 1 else 0.0
    return m, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--tokens", type=int, default=200, help="maks token jawaban (tetap sama di semua percobaan)")
    ap.add_argument("--words", type=int, default=3000, help="jumlah kata per PDF uji")
    ap.add_argument("--embed-device", default="cpu")
    args = ap.parse_args()

    work = tempfile.mkdtemp(prefix="rag_perf_")
    pdfs = [make_pdf(make_text(args.words, seed=i + 1, topic="retrieval"), os.path.join(work, f"jurnal_{i + 1}.pdf"))
            for i in range(max(UKURAN))]

    srv = ServerProcess(fake=args.fake, embed_device=args.embed_device)
    print(f"Menjalankan server uji ({'model palsu' if args.fake else 'model ASLI'}) ...")
    srv.start()
    c = httpx.Client(timeout=60)
    mentah = []
    try:
        print("Pemanasan (tidak dihitung) ...")
        satu_putaran(c, srv.url, pdfs, 1, args.tokens)
        for n in UKURAN:
            for k in range(1, args.repeat + 1):
                r = satu_putaran(c, srv.url, pdfs, n, args.tokens)
                r.update(dokumen=n, percobaan=k)
                mentah.append(r)
                print(f"  {n} dokumen, percobaan {k}/{args.repeat}: index {r['index']:.1f} dtk, "
                      f"token pertama {r['token_pertama']:.1f} dtk, total {r['total_jawaban']:.1f} dtk, {r['token_per_detik']:.1f} tok/dtk")
    finally:
        srv.cleanup()

    kolom = ["dokumen", "percobaan", "chunk", "unggah", "index", "retrieval", "token_pertama", "total_jawaban", "token", "token_per_detik"]
    with open("hasil_kinerja_mentah.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=kolom)
        w.writeheader()
        w.writerows({k: (round(r[k], 3) if isinstance(r[k], float) else r[k]) for k in kolom} for r in mentah)

    metrik = [("unggah", "Unggah (dtk)"), ("index", "Bangun index (dtk)"), ("retrieval", "Retrieval (dtk)"),
              ("token_pertama", "Token pertama (dtk)"), ("total_jawaban", "Total jawaban (dtk)"), ("token_per_detik", "Kecepatan (token/dtk)")]
    with open("hasil_kinerja.md", "w", encoding="utf-8") as f:
        f.write("# Hasil Pengujian Kinerja\n\n")
        f.write(f"Mode model: {'palsu (uji skrip)' if args.fake else 'asli (Qwen2.5-3B 4-bit + embedding ' + args.embed_device.upper() + ')'}  \n")
        f.write(f"Pengulangan: {args.repeat} per ukuran (satu putaran pemanasan dibuang). Maks token jawaban: {args.tokens}. "
                f"Tiap PDF uji: {args.words} kata.\n\n")
        f.write("Nilai = rata-rata ± simpang baku sampel.\n\n")
        f.write("| Jumlah dokumen | Chunk | " + " | ".join(m[1] for m in metrik) + " |\n")
        f.write("|---|---|" + "---|" * len(metrik) + "\n")
        for n in UKURAN:
            rs = [r for r in mentah if r["dokumen"] == n]
            sel = [f"{ringkas([r[k] for r in rs])[0]:.2f} ± {ringkas([r[k] for r in rs])[1]:.2f}" for k, _ in metrik]
            f.write(f"| {n} | {rs[0]['chunk']} | " + " | ".join(sel) + " |\n")
        f.write("\nRumus: x̄ = Σxᵢ / n ; s = √( Σ(xᵢ − x̄)² / (n − 1) )\n")
    print("\nHasil tersimpan di hasil_kinerja.md dan hasil_kinerja_mentah.csv")
    print(open("hasil_kinerja.md", encoding="utf-8").read())


if __name__ == "__main__":
    main()
