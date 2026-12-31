"""
White-box: chunking.py
Fungsi chunk_text memiliki 3 titik keputusan -> V(G) = 3 + 1 = 4
  K1: if not words
  K2: while start < len(words)
  K3: if start + chunk_size >= len(words)
Jalur independen (basis path):
  J1: K1=T                      -> teks kosong
  J2: K1=F, K2=T, K3=T          -> teks pendek, satu chunk
  J3: K1=F, K2=T, K3=F, ... K3=T -> teks panjang, beberapa chunk
  J4: K1=F, K2=F                -> TIDAK MUNGKIN (infeasible): K2 selalu benar setelah K1=F,
                                   dan loop selalu keluar lewat break.
"""

import pytest

from chunking import build_chunk_records, chunk_text


def _words(n):
    return " ".join(f"w{i}" for i in range(n))


def test_J1_teks_kosong():
    assert chunk_text("") == []
    assert chunk_text("   \n\t ") == []


def test_J2_teks_pendek_satu_chunk():
    chunks = chunk_text(_words(300), chunk_size=512, overlap=50)
    assert len(chunks) == 1
    assert len(chunks[0].split()) == 300


def test_J2_batas_tepat_satu_chunk():
    assert len(chunk_text(_words(512), 512, 50)) == 1


def test_J3_teks_panjang_banyak_chunk_dan_overlap():
    chunks = chunk_text(_words(1200), chunk_size=512, overlap=50)
    assert len(chunks) == 3                          # mulai di kata 0, 462, 924
    assert len(chunks[0].split()) == 512
    assert chunks[1].split()[0] == "w462"            # step = 512 - 50
    assert chunks[0].split()[-50:] == chunks[1].split()[:50]    # overlap tepat 50 kata
    assert chunks[2].split()[-1] == "w1199"          # kata terakhir tidak hilang


def test_semua_kata_tercakup():
    n = 2345
    chunks = chunk_text(_words(n), 512, 50)
    covered = set()
    for c in chunks:
        covered.update(c.split())
    assert covered == {f"w{i}" for i in range(n)}


def test_overlap_lebih_besar_dari_chunk_tidak_loop_tanpa_akhir():
    # step dijaga minimal 1 oleh max(); fungsi harus tetap selesai
    chunks = chunk_text(_words(30), chunk_size=10, overlap=50)
    assert len(chunks) >= 1


def test_build_chunk_records_metadata():
    recs = build_chunk_records("abc12345", "jurnal.pdf", _words(1200))
    assert len(recs) == 3
    assert recs[0]["chunk_id"] == "abc12345_0"
    assert recs[2]["chunk_index"] == 2
    assert all(r["doc_id"] == "abc12345" and r["filename"] == "jurnal.pdf" for r in recs)


def test_build_chunk_records_teks_kosong():
    assert build_chunk_records("x", "y.pdf", "") == []
