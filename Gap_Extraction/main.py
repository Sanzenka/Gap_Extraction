"""
main.py — Aplikasi FastAPI: melayani halaman web (static/) sekaligus API.

Jalankan:
    uvicorn main:app --reload
Buka:
    http://localhost:8000

Ringkasan alur:
  POST /api/documents    unggah PDF (boleh banyak) -> ekstraksi teks -> simpan
  POST /api/index        bangun / perbarui index di latar belakang (progress lewat /api/status)
  POST /api/analyze      hybrid search + generation, jawaban dialirkan (SSE)
  GET  /api/analyses     riwayat analisis
"""

import asyncio
import hashlib
import json
import os
import queue
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import config
import db
from extraction import conclusion_excerpt, extract_pdf
from llm import COMPARISON_TASK, PAPER_TASK, FakeLLM, LocalLLM, TokenLimitReached
from retrieval import HybridIndex

for _d in (config.PDF_DIR, config.TEXT_DIR, config.INDEX_DIR):
    os.makedirs(_d, exist_ok=True)

index = HybridIndex()
llm = None

models = {"ready": False, "message": "Memuat model...", "error": None,
          "embedding": config.EMBEDDING_MODEL, "reranker": config.RERANKER_MODEL or None,
          "llm": config.LLM_MODEL, "adapter": config.LLM_ADAPTER or None}
job = {"running": False, "progress": 0.0, "message": "", "error": None, "finished_at": None}
job_lock = threading.Lock()

gen_lock = threading.Lock()          # hanya satu analisis berjalan pada satu waktu (satu GPU)
stop_event = threading.Event()


# ---------------------------------------------------------------------------
# Startup: muat model di latar belakang agar halaman web langsung bisa dibuka
# ---------------------------------------------------------------------------
def _load_models():
    global llm
    try:
        models["message"] = "Memuat model embedding..."
        index.load_embedder()
        if config.RERANKER_MODEL:
            models["message"] = "Memuat reranker..."
            index.load_reranker()
        models["message"] = "Memuat LLM Qwen2.5-3B (pertama kali bisa beberapa menit)..."
        llm = FakeLLM() if config.FAKE_MODELS else LocalLLM()
        models.update(ready=True, message="Model siap")
        print("Model siap.")
    except Exception as e:  # tampilkan di UI, jangan matikan server
        models.update(ready=False, error=str(e), message="Gagal memuat model")
        print("GAGAL memuat model:", e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init()
    if index.load(config.INDEX_DIR):
        print(f"Index dimuat: {len(index)} chunk dari {len(index.doc_ids())} dokumen.")
    threading.Thread(target=_load_models, daemon=True).start()
    yield


app = FastAPI(title="Chatbot Perangkum Research Gap Jurnal", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def home():
    return FileResponse("static/index.html")


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------
def _index_status() -> dict:
    db_ids = {d["id"] for d in db.list_documents()}
    idx_ids = index.doc_ids()
    pending = len(db_ids - idx_ids)
    removed = len(idx_ids - db_ids)
    return {
        "chunks": len(index),
        "docs_indexed": len(idx_ids & db_ids),
        "doc_ids": sorted(idx_ids & db_ids),
        "pending": pending,
        "removed": removed,
        "stale": pending > 0 or removed > 0,
        "built_at": index.meta.get("built_at"),
        "running": job["running"],
        "progress": job["progress"],
        "message": job["message"],
        "error": job["error"],
    }


@app.get("/api/status")
def status():
    return {"models": models, "index": _index_status(), "busy": gen_lock.locked()}


# ---------------------------------------------------------------------------
# Dokumen
# ---------------------------------------------------------------------------
def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._\- ]", "_", name)


def _ingest(file: UploadFile) -> dict:
    name = file.filename or "dokumen.pdf"
    if not name.lower().endswith(".pdf"):
        return {"filename": name, "ok": False, "error": "Hanya berkas PDF yang diterima."}

    data = file.file.read()
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        return {"filename": name, "ok": False, "error": f"Ukuran melebihi {config.MAX_UPLOAD_MB} MB."}

    sha1 = hashlib.sha1(data).hexdigest()
    dup = db.find_by_sha1(sha1)
    if dup:
        return {"filename": name, "ok": False, "error": f"Sudah diunggah sebagai \"{dup['filename']}\"."}

    doc_id = uuid.uuid4().hex[:8]
    pdf_path = os.path.join(config.PDF_DIR, f"{doc_id}_{_safe_name(name)}")
    with open(pdf_path, "wb") as f:
        f.write(data)

    try:
        info = extract_pdf(pdf_path)
    except Exception as e:
        os.remove(pdf_path)
        return {"filename": name, "ok": False, "error": f"PDF tidak dapat dibaca: {e}"}

    if len(info["text"]) < config.MIN_CHARS:
        os.remove(pdf_path)
        return {"filename": name, "ok": False,
                "error": "PDF hampir tidak berisi teks (kemungkinan hasil scan). Gunakan PDF yang teksnya bisa diseleksi."}

    with open(os.path.join(config.TEXT_DIR, f"{doc_id}.txt"), "w", encoding="utf-8") as f:
        f.write(info["text"])

    doc = {
        "id": doc_id, "filename": name, "sha1": sha1, "title": info["title"],
        "num_chars": len(info["text"]), "num_pages": info["num_pages"], "uploaded_at": db.now(),
    }
    db.add_document(doc)
    return {"filename": name, "ok": True, "document": doc}


@app.get("/api/documents")
def list_documents():
    return db.list_documents()


@app.post("/api/documents")
def upload_documents(files: List[UploadFile] = File(...)):
    return {"results": [_ingest(f) for f in files]}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    if not re.fullmatch(r"[a-f0-9]{8}", doc_id) or not db.get_document(doc_id):
        raise HTTPException(404, "Dokumen tidak ditemukan.")
    db.delete_document(doc_id)
    txt = os.path.join(config.TEXT_DIR, f"{doc_id}.txt")
    if os.path.exists(txt):
        os.remove(txt)
    for name in os.listdir(config.PDF_DIR):
        if name.startswith(f"{doc_id}_"):
            os.remove(os.path.join(config.PDF_DIR, name))
    return {"status": "deleted"}


# ---------------------------------------------------------------------------
# Index (latar belakang)
# ---------------------------------------------------------------------------
def _run_index_job():
    def progress(p: float, msg: str):
        job.update(progress=p, message=msg)

    try:
        docs = [
            {"id": d["id"], "filename": d["filename"],
             "text_path": os.path.join(config.TEXT_DIR, f"{d['id']}.txt")}
            for d in db.list_documents()
        ]
        index.sync(docs, progress)
        job.update(error=None, message="Index siap", finished_at=db.now())
    except Exception as e:
        job.update(error=str(e), message="Gagal membangun index")
    finally:
        job["running"] = False


@app.post("/api/index")
def build_index():
    if not models["ready"] and not index.embedder:
        raise HTTPException(503, "Model embedding belum siap. Tunggu sebentar.")
    if not db.list_documents():
        raise HTTPException(400, "Belum ada dokumen. Unggah PDF terlebih dahulu.")
    with job_lock:
        if job["running"]:
            raise HTTPException(409, "Index sedang dibangun.")
        job.update(running=True, progress=0.0, message="Memulai...", error=None)
    threading.Thread(target=_run_index_job, daemon=True).start()
    return {"status": "started"}


# ---------------------------------------------------------------------------
# Analisis (SSE)
# ---------------------------------------------------------------------------
class AnalyzeRequest(BaseModel):
    query: str = Field(..., max_length=1500)
    doc_ids: Optional[List[str]] = None
    top_k: int = Field(config.TOP_K, ge=1, le=30)
    max_per_doc: int = Field(0, ge=0, le=10)
    max_new_tokens: int = Field(config.MAX_NEW_TOKENS, ge=100, le=2000)
    paper_review: bool = False


def sse(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.post("/api/analyze")
def analyze(req: AnalyzeRequest, request: Request):
    query = req.query.strip()
    if not query:
        raise HTTPException(400, "Instruksi analisis tidak boleh kosong.")
    if not models["ready"] or llm is None:
        raise HTTPException(503, models["error"] or "Model belum siap, tunggu hingga status 'Model siap'.")
    if len(index) == 0:
        raise HTTPException(400, "Index belum dibangun.")

    db_ids = {d["id"] for d in db.list_documents()}
    wanted = set(req.doc_ids) if req.doc_ids is not None else db_ids
    allowed = wanted & db_ids & index.doc_ids()
    if not allowed:
        raise HTTPException(400, "Tidak ada dokumen terpilih yang sudah diindeks. Perbarui index atau pilih dokumen lain.")

    if not gen_lock.acquire(blocking=False):
        raise HTTPException(429, "Masih ada analisis yang berjalan. Tunggu hingga selesai.")

    settings = {"top_k": req.top_k, "max_per_doc": req.max_per_doc, "max_new_tokens": req.max_new_tokens,
                "paper_review": req.paper_review}
    analysis_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:4]}"
    stop_event.clear()

    out: "queue.Queue[Optional[str]]" = queue.Queue()

    def worker():
        """Berjalan di thread sendiri: tetap menyimpan hasil & melepas kunci walau browser terputus."""
        started = time.time()
        parts: List[str] = []
        sources: list = []
        status = "done"
        try:
            out.put(sse("status", {"stage": "retrieval"}))
            groups = []
            if req.paper_review:
                for doc_id in sorted(allowed):
                    if stop_event.is_set():
                        break
                    items = index.paper_evidence(doc_id, min(req.top_k, req.max_per_doc or 3))
                    if not items:
                        raise ValueError("Sumber jurnal berubah. Periksa index dan ulangi analisis.")
                    pdf_path = os.path.join(config.PDF_DIR, f"{doc_id}_{_safe_name(items[0]['filename'])}")
                    if os.path.isfile(pdf_path):
                        try:
                            excerpt = conclusion_excerpt(pdf_path)
                        except Exception as exc:
                            print(f"Pembacaan ulang kesimpulan {doc_id} gagal: {exc}")
                        else:
                            if excerpt:
                                items[0]["conclusion_page"], items[0]["conclusion_text"] = excerpt
                    groups.append(items)
                chunks = [c for group in groups for c in group]
            else:
                chunks = index.hybrid_search(query, req.top_k, allowed, req.max_per_doc)
            sources = [
                {"doc_id": c["doc_id"], "filename": c["filename"], "chunk_index": c["chunk_index"],
                 "rrf_score": c["rrf_score"], "lex_rank": c["lex_rank"], "sem_rank": c["sem_rank"],
                 "rerank_score": c.get("rerank_score"),  # None bila reranker tidak aktif
                 "snippet": c["text"] if req.paper_review else c["text"][:420],
                 "conclusion_page": c.get("conclusion_page"), "conclusion_text": c.get("conclusion_text")}
                for c in chunks
            ]
            out.put(sse("sources", sources))
            out.put(sse("status", {"stage": "generation"}))

            def emit(piece):
                parts.append(piece)
                out.put(sse("token", {"t": piece}))

            def write_section(instruction, evidence):
                nonlocal status
                try:
                    for piece in llm.stream(instruction, evidence, stop_event, req.max_new_tokens):
                        emit(piece)
                except TokenLimitReached:
                    status = "length"

            if req.paper_review:
                notes = []
                for number, group in enumerate(groups, 1):
                    if stop_event.is_set():
                        break
                    filename = group[0]["filename"]
                    out.put(sse("status", {"stage": "generation",
                                            "message": f"Menganalisis jurnal {number}/{len(groups)}: {filename}"}))
                    emit(f"## [J{number}] {filename}\n\n")
                    start = len(parts)
                    write_section(PAPER_TASK, group)
                    notes.append({"filename": filename, "text": "".join(parts[start:])})
                    emit("\n\n")
                if notes and not stop_event.is_set():
                    out.put(sse("status", {"stage": "generation", "message": "Menyusun usulan penelitian lanjutan..."}))
                    emit("## Usulan penelitian selanjutnya\n\n")
                    if len(notes) == 1:
                        write_section(COMPARISON_TASK, notes)
                    else:
                        # Verifikasi rujukan sebelum menampilkan usulan lintas jurnal.
                        proposal_parts = []
                        try:
                            for piece in llm.stream(COMPARISON_TASK, notes, stop_event, req.max_new_tokens):
                                proposal_parts.append(piece)
                        except TokenLimitReached:
                            status = "length"
                        proposal = "".join(proposal_parts)
                        cited = {i for i in range(1, len(notes) + 1) if f"[J{i}]" in proposal}
                        if not stop_event.is_set() and len(cited) < 2:
                            proposal = (
                                f"Usulan uji banding antara metode pada [J1] ({notes[0]['filename']}) "
                                f"dan [J2] ({notes[1]['filename']}). Gunakan uraian metode di atas untuk "
                                "memilih tahap yang menerima masukan dan menghasilkan keluaran sejenis. "
                                "Uji kedua varian pada sampel dan acuan jawaban yang sama, dengan komponen "
                                "lain tetap. Ukur kualitas keluaran dan waktu proses per sampel. Jika tidak "
                                "ada tahap yang sebanding, evaluasi kedua tugas secara terpisah."
                            )
                        emit(proposal)
            else:
                write_section(query, chunks)
            if stop_event.is_set():
                status = "stopped"
        except Exception as e:
            status = "error"
            out.put(sse("error", {"message": str(e)}))
        finally:
            elapsed = round(time.time() - started, 1)
            answer = "".join(parts)
            try:
                if answer.strip() or sources:
                    db.save_analysis({
                        "id": analysis_id, "query": query, "answer": answer, "sources": sources,
                        "doc_ids": sorted(allowed), "settings": settings, "elapsed": elapsed,
                        "status": status, "created_at": db.now(),
                    })
            except Exception as exc:
                status = "error"
                out.put(sse("error", {"message": f"Gagal menyimpan riwayat: {exc}"}))
            finally:
                gen_lock.release()
            out.put(sse("done", {"id": analysis_id, "status": status, "elapsed": elapsed}))
            out.put(None)

    threading.Thread(target=worker, daemon=True).start()

    async def stream():
        while True:
            try:
                item = await asyncio.to_thread(out.get, True, 5)
            except queue.Empty:
                if await request.is_disconnected():
                    break
                yield ": menunggu\n\n"
                continue
            if item is None:
                break
            yield item

    return StreamingResponse(
        stream(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/analyze/stop")
def analyze_stop():
    stop_event.set()
    return {"status": "stopping"}


# ---------------------------------------------------------------------------
# Riwayat
# ---------------------------------------------------------------------------
@app.get("/api/analyses")
def list_analyses(q: str = ""):
    return db.list_analyses(q.strip())


@app.get("/api/analyses/{analysis_id}")
def get_analysis(analysis_id: str):
    a = db.get_analysis(analysis_id) if re.fullmatch(r"[0-9_a-f]+", analysis_id) else None
    if not a:
        raise HTTPException(404, "Riwayat tidak ditemukan.")
    return a


@app.delete("/api/analyses/{analysis_id}")
def delete_analysis(analysis_id: str):
    if not re.fullmatch(r"[0-9_a-f]+", analysis_id) or not db.delete_analysis(analysis_id):
        raise HTTPException(404, "Riwayat tidak ditemukan.")
    return {"status": "deleted"}
