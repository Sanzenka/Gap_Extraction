# Panduan Fine-tuning dan Pengujian Model

Dokumen ini menjelaskan apa yang dilatih, bagaimana melatihnya, dan bagaimana mengujinya.

## 1. Pendekatan

Model pretrained diadaptasi dengan fine-tuning (transfer learning), lalu diukur sebelum dan sesudah pada data uji yang sama.

## 2. Apa yang dilatih

| # | Komponen | Model dasar (pretrained) | Cara adaptasi | Data | Notebook |
|---|---|---|---|---|---|
| 1 | Embedding (pencarian makna) | paraphrase-multilingual-mpnet-base-v2 | contrastive learning (MNRL + hard negative) | pasangan (pertanyaan, potongan jurnal) | 01 |
| 2 | Reranker (penilai ulang kandidat) | cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 | supervised, label 1/0 | positif + hard negative | 02 |
| 3 | LLM penyusun jawaban | Qwen2.5-3B-Instruct (4-bit) | QLoRA (LoRA di atas model 4-bit) | instruksi + konteks + jawaban rujukan | 03 |

BM25 dan RRF tidak dilatih (algoritma statistik/rumus). Keluarga BERT dipakai pada komponen 1 dan 2 (encoder); Qwen (decoder) pada komponen 3.

Jawaban rujukan = kolom `jawaban_final` pada `draf_generasi.csv`: jawaban yang ditulis atau dikoreksi penulis dan menjadi contoh yang diajarkan ke LLM.

## 3. Langkah kerja

1. `pip install -r requirements-train.txt`, lalu `jupyter lab` dari folder proyek.
2. Taruh 20-30+ PDF jurnal berbahasa Indonesia (teks bisa diseleksi) di `training/data/pdf/`.
3. Jalankan **00_siapkan_data.ipynb**: membagi per dokumen, membuat draf dengan LLM, menulis dua CSV draf.
4. **Koreksi di Excel** (kolom `status`: ok / ubah / hapus). Target: >= 100 pasangan pencarian dan >= 60 pasangan instruksi-jawaban pada split train. Ini bagian terpenting dan tidak bisa diotomatisasi.
5. Jalankan sel terakhir notebook 00 untuk membangun berkas `.jsonl`.
6. Jalankan **01**, **02**, **03** berurutan (tiap notebook menyimpan model ke `training/models/`).
7. Isi `training/hasil/penilaian_manual.csv` (skor 1-5 buta), lalu jalankan **04_rekap_hasil.ipynb** untuk tabel dan grafik Bab 4.
8. Jalankan aplikasi dengan model hasil latih (variabel lingkungan di bawah), bangun ulang index, ulangi `run_blackbox_tests.py` dan `ukur_kinerja.py`.

```powershell
$env:RAG_EMBED_MODEL = "training/models/embedding-ft"
$env:RAG_RERANKER    = "training/models/reranker-ft"
$env:RAG_LLM_ADAPTER = "training/models/qwen-lora"
uvicorn main:app
```

## 4. Cara pengujian

**Prinsip:** model diuji pada **jurnal yang tidak dipakai melatih** (pembagian per dokumen 70/15/15, dicek otomatis tanpa kebocoran);
validasi dipakai memilih epoch; data uji dipakai **sekali**; semua perbandingan **sebelum vs sesudah pada data yang sama**.

**Pencarian (embedding, reranker)** — untuk tiap pertanyaan uji, korpus = semua potongan jurnal split uji; relevan = potongan sumber pertanyaan.
- Recall@k = |relevan di k teratas| / |relevan|
- MRR@k = rata-rata 1/(peringkat relevan pertama), 0 bila di luar k
- nDCG@k = DCG/IDCG, DCG = sum 1/log2(peringkat + 1) untuk hasil relevan

Konfigurasi yang dibandingkan (ablasi): BM25; Dense base-128; Hybrid base-128 (sistem awal); Hybrid base-512; Dense FT; Hybrid FT; Hybrid FT + reranker pretrained; Hybrid FT + reranker fine-tuned.

**Jawaban LLM (QLoRA)** — model dasar (adapter dimatikan) vs model fine-tuned, decoding greedy:
ROUGE-L F1 terhadap jawaban rujukan, kepatuhan format 4 bagian, validitas dan cakupan sitasi, groundedness (proksi halusinasi),
ditambah penilaian manual buta A/B (kelengkapan, ketepatan, kegunaan; skala 1-5).

**Statistik:** rata-rata ± simpangan baku sampel (n-1); selisih berpasangan dengan *paired bootstrap* 2000 resampel, interval kepercayaan 95%.
Bila interval selisih tidak memuat 0, peningkatan konsisten pada data uji. Tulis juga jumlah jurnal dan query uji.

## 5. Batasan

- Draf data dibuat model; kualitas rujukan ditentukan koreksi penulis. Jangan memakai baris berstatus `draf`.
- Data uji kecil (puluhan query) membuat angka berayun; andalkan interval kepercayaan, bukan hanya rata-rata.
- Groundedness dan ROUGE-L adalah proksi; penilaian manual dan sitasi lebih meyakinkan.
- QLoRA dilatih di atas Qwen2.5-3B-Instruct, sama dengan LLM aplikasi. Pelatihannya butuh GPU lebih besar dari 4 GB (di sini RTX 4090).
- Hasil boleh tidak membaik. Hasil negatif yang dilaporkan dengan data yang benar tetap temuan yang sah.

## 6. Kendala umum

| Gejala | Tindakan |
|---|---|
| CUDA out of memory (01) | `MINI_BATCH = 2`, tutup aplikasi lain, `BATCH = 8` |
| CUDA out of memory (03) | `MAX_SEQ_LEN = 1280`, `LORA_R = 8`, atau Qwen2.5-0.5B-Instruct |
| ID model tidak ditemukan | periksa nama di huggingface.co; pembanding opsional boleh dikosongkan |
| Hasil fine-tuning lebih buruk | tambah dan perbaiki data, kurangi epoch/LR, periksa kebocoran data |

## RRF berbobot (Prototipe 2)

Tahap 1 notebook B memilih konstanta RRF (η) dan bobot BM25 pada data validasi, lalu menyimpannya ke
`training/hasil/rrf_terbaik.json` (hasil run terakhir: η = 10, bobot BM25 = 0,7, dense = 0,3).
Aplikasi memakai nilai ini lewat variabel lingkungan (tanpa mengubah kode):

```powershell
$env:RAG_RRF_ETA     = "10"
$env:RAG_RRF_W_BM25  = "0.7"
$env:RAG_RRF_W_DENSE = "0.3"
```

Tanpa variabel tersebut aplikasi memakai RRF biasa (η = 60, bobot sama) seperti Prototipe 1.
Rumus di aplikasi dan di notebook sama: skor = w_bm25/(η + peringkat_bm25) + w_dense/(η + peringkat_dense), peringkat mulai 1.
