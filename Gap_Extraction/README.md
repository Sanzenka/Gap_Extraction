# Chatbot Perangkum Research Gap Jurnal — Ekstraksi Research Gap (RAG + Hybrid Search)

## Menjalankan
```
python -m venv venv
venv\Scripts\activate            # Windows
pip install -r requirements.txt
uvicorn main:app --reload
```
Buka http://localhost:8000

Server langsung terbuka; model dimuat di latar belakang (lencana "Model siap" di pojok kanan atas).

## Mencoba tampilan tanpa memuat model
```
$env:RAG_FAKE = "1"              # PowerShell
uvicorn main:app --reload
```
Jawaban yang muncul adalah jawaban uji, bukan dari Qwen.

## Pengaturan (environment variable)
| Variabel | Fungsi | Bawaan |
|---|---|---|
| RAG_DATA_DIR | Folder data (PDF, index, database) | ./data |
| RAG_EMBED_DEVICE | cpu atau cuda untuk model embedding | cpu |
| RAG_FAKE | 1 = model palsu untuk uji tampilan | 0 |

Parameter RAG (ukuran chunk, top-k, RRF, dll.) ada di `config.py`.

## Struktur
- main.py        API + SSE streaming
- config.py      semua pengaturan
- db.py          SQLite: dokumen dan riwayat
- extraction.py  PDF -> teks (pdfplumber)
- chunking.py    chunk 512 kata, overlap 50
- retrieval.py   BM25 + embedding/FAISS + RRF, index inkremental
- llm.py         Qwen2.5-3B 4-bit, streaming
- static/        index.html, style.css, script.js
- ft_utils.py, ft_eval.py   fungsi data dan metrik untuk pelatihan
- tests/         uji unit; cara menjalankan ada di README_PENGUJIAN.md
- training/      notebook 00-04, data, dan hasil pelatihan; lihat PANDUAN_FINE_TUNING.md
- latih_runpod/  notebook A (unduh data) dan B (pelatihan lengkap di GPU)

Bobot model hasil fine-tuning dan PDF jurnal tidak disertakan karena ukurannya.
Tanpa bobot itu, aplikasi memakai model pretrained dari Hugging Face.

## Data dan lisensinya
- `training/data/unduh_jurnal/daftar_jurnal.csv`: daftar 150 artikel sumber (judul, penulis, DOI, URL, lisensi)
- `training/data/splits.json`: pembagian artikel latih/validasi/uji (106/22/22)
- `training/data/chunks.jsonl`: potongan teks artikel
- `training/data/retrieval_*.jsonl`: pasangan pertanyaan dan potongan teks
- `training/data/sft_*.jsonl`: pasangan instruksi dan jawaban
- `training/data/contexts.jsonl`: konteks untuk menyusun pasangan instruksi

Teks artikel tetap milik penulisnya dan mengikuti lisensi Creative Commons artikel asalnya, yang tercatat di kolom
`lisensi` pada `daftar_jurnal.csv`. Sebanyak 44 dari 150 artikel berlisensi nonkomersial (CC BY-NC atau CC BY-NC-SA),
sehingga data ini hanya untuk penggunaan nonkomersial. Cantumkan artikel asalnya bila memakai teksnya.
