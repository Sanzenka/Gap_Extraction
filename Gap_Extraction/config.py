"""
config.py — Semua pengaturan di satu tempat.
Nilai bisa diubah lewat environment variable tanpa menyentuh kode.

Contoh (Windows PowerShell):
    $env:RAG_DATA_DIR = "G:/My Drive/skripsi-rag/data"
    uvicorn main:app --reload
"""

import os

# ---------------------------------------------------------------- penyimpanan
DATA_DIR = os.environ.get("RAG_DATA_DIR", "./data")
PDF_DIR = os.path.join(DATA_DIR, "jurnal")      # berkas PDF asli
TEXT_DIR = os.path.join(DATA_DIR, "teks")       # teks hasil ekstraksi
INDEX_DIR = os.path.join(DATA_DIR, "index")     # BM25 + FAISS + metadata
DB_PATH = os.path.join(DATA_DIR, "app.db")      # SQLite: dokumen & riwayat

# ---------------------------------------------------------------- model
# Nilai bawaan = model pretrained apa adanya. Setelah fine-tuning (folder training/), arahkan
# ke hasilnya lewat environment variable, tanpa mengubah kode:
#   $env:RAG_EMBED_MODEL  = "training/models/embedding-ft"
#   $env:RAG_RERANKER     = "training/models/reranker-ft"      (kosong = tanpa reranker)
#   $env:RAG_LLM_ADAPTER  = "training/models/qwen-lora"         (kosong = tanpa adapter LoRA)
# Index HARUS dibangun ulang bila model embedding berubah (sistem menolak index lama otomatis).
EMBEDDING_MODEL = os.environ.get("RAG_EMBED_MODEL", "paraphrase-multilingual-mpnet-base-v2")
EMBED_MAX_SEQ = int(os.environ.get("RAG_EMBED_MAX_SEQ", "512"))  # bawaan model hanya 128 token
RERANKER_MODEL = os.environ.get("RAG_RERANKER", "")       # cross-encoder; kosong = nonaktif
RERANK_CANDIDATES = int(os.environ.get("RAG_RERANK_CANDIDATES", "20"))
LLM_MODEL = os.environ.get("RAG_LLM_MODEL", "Qwen/Qwen2.5-3B-Instruct")
LLM_ADAPTER = os.environ.get("RAG_LLM_ADAPTER", "")       # folder adapter LoRA hasil QLoRA

# Embedding dijalankan di CPU supaya VRAM 4 GB cukup untuk LLM 4-bit.
# Ubah ke "cuda" bila VRAM longgar:  $env:RAG_EMBED_DEVICE = "cuda"
EMBED_DEVICE = os.environ.get("RAG_EMBED_DEVICE", "cpu")

# Mode uji tanpa model asli (cepat, tidak butuh GPU/download) untuk mencoba tampilan.
FAKE_MODELS = os.environ.get("RAG_FAKE", "0") == "1"

# ---------------------------------------------------------------- parameter RAG (sesuai Bab III)
CHUNK_SIZE = 512        # kata per chunk
CHUNK_OVERLAP = 50      # kata tumpang tindih
TOP_K = 10              # jumlah chunk hasil hybrid search
# Reciprocal Rank Fusion: skor = W_BM25/(ETA + peringkat_bm25) + W_DENSE/(ETA + peringkat_dense), peringkat mulai 1.
# Bawaan (Prototipe 1) = RRF biasa: eta 60, bobot sama. Untuk Prototipe 2 pakai nilai hasil pemilihan pada data
# validasi (training/hasil/rrf_terbaik.json), mis.:
#   $env:RAG_RRF_ETA = "10";  $env:RAG_RRF_W_BM25 = "0.7";  $env:RAG_RRF_W_DENSE = "0.3"
RRF_ETA = int(os.environ.get("RAG_RRF_ETA", "60"))
RRF_W_BM25 = float(os.environ.get("RAG_RRF_W_BM25", "1.0"))
RRF_W_DENSE = float(os.environ.get("RAG_RRF_W_DENSE", "1.0"))

# ---------------------------------------------------------------- generation
MAX_NEW_TOKENS = 900
TEMPERATURE = 0.3
MAX_INPUT_TOKENS = 8000  # batas konteks yang dikirim ke LLM (chunk terendah dibuang bila lebih)

# ---------------------------------------------------------------- unggah
MIN_CHARS = 200          # PDF dengan teks lebih sedikit dianggap tidak terbaca (mis. hasil scan)
MAX_UPLOAD_MB = 50
