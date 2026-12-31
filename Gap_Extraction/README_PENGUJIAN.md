# Panduan Pengujian (Bab 3.5 / Bab 4)

Instal alat uji (sekali saja):
    pip install -r requirements-dev.txt

## 1. White-box (mode palsu, tanpa GPU, ~1 menit)
    pytest --cov=. --cov-branch --cov-report=term-missing --cov-report=html
    radon cc chunking.py retrieval.py main.py extraction.py db.py -s
- Persentase: statement & branch coverage (laporan di htmlcov/index.html).
- V(G) = E - N + 2 (atau jumlah keputusan + 1); bandingkan dengan jumlah jalur yang diuji.
- Catatan: LocalLLM (llm.py) butuh GPU sehingga tidak ter-cover; laporkan sebagai batasan.

## 2. Black-box (jalankan di laptop dengan model asli)
    python run_blackbox_tests.py --tokens 250
Hasil: hasil_pengujian_blackbox.csv dan hasil_pengujian_blackbox.md.
Persentase keberhasilan = lulus / total x 100%. Baris "Manual (UI)" diisi sendiri lewat browser.
Tanpa GPU (cek skrip saja): tambahkan --fake.

## 3. Kinerja (opsional)
    python ukur_kinerja.py --repeat 5 --tokens 200
Hasil: hasil_kinerja.md (rata-rata x dan simpangan baku s; putaran pemanasan dibuang).

## 4. SUS (pengguna)
Skor ganjil = skor - 1; skor genap = 5 - skor; jumlah x 2,5. Rata-rata >= 68 di atas rata-rata, >= 80 sangat baik.

## 5. Fine-tuning dan pengujian model
Lihat PANDUAN_FINE_TUNING.md dan notebook di folder training/ (00-04). Uji unit modul metrik:
    pytest tests/test_ft_utils.py tests/test_ft_eval.py
