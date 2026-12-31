"""
testkit.py — Alat bantu bersama untuk pytest, run_blackbox_tests.py, dan ukur_kinerja.py.

Isi:
- make_pdf()       membuat berkas PDF berteks tanpa pustaka tambahan (untuk data uji)
- make_text()      membuat teks uji dengan jumlah kata tertentu
- ServerProcess    menjalankan server uvicorn sendiri dengan folder data sementara
- stream_analyze() memanggil /api/analyze dan membaca aliran SSE
"""

import os
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from typing import Callable, Dict, List, Optional

import httpx

ROOT = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------------- data uji
_VOCAB = (
    "penelitian sistem metode data model analisis retrieval pencarian dokumen jurnal ilmiah "
    "embedding hybrid generation kesenjangan keterbatasan evaluasi dataset bahasa indonesia "
    "pengguna antarmuka server index hasil sumber kata kunci semantik peringkat fusi"
).split()


def make_text(n_words: int, seed: int = 0, topic: str = "") -> str:
    """Teks acak berisi n_words kata. Seed berbeda menghasilkan isi (dan hash PDF) yang berbeda."""
    rnd = random.Random(seed)
    words = [rnd.choice(_VOCAB) for _ in range(n_words)]
    if topic:
        for i in range(0, n_words, 40):
            words[i] = topic
    return " ".join(words)


def make_pdf(text: str, path: str, chars_per_line: int = 90, lines_per_page: int = 48) -> str:
    """Tulis PDF sederhana (Helvetica) berisi text. text kosong = halaman tanpa teks (meniru PDF scan)."""
    import textwrap

    lines = textwrap.wrap(text, chars_per_line) if text.strip() else []
    pages = [lines[i:i + lines_per_page] for i in range(0, max(len(lines), 1), lines_per_page)] or [[]]

    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    objs: List[bytes] = []                       # objek 1..n (berurutan)
    n_pages = len(pages)
    font_id = 3 + 2 * n_pages
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n_pages))
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode())
    for i, pl in enumerate(pages):
        page_id, content_id = 3 + 2 * i, 4 + 2 * i
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents {content_id} 0 R "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode()
        )
        stream = "BT /F1 10 Tf 14 TL 40 800 Td\n" + "\n".join(f"({esc(l)}) Tj T*" for l in pl) + "\nET"
        data = stream.encode("latin-1", "replace")
        objs.append(b"<< /Length " + str(len(data)).encode() + b" >>\nstream\n" + data + b"\nendstream")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    with open(path, "wb") as f:
        f.write(out)
    return path


# ----------------------------------------------------------------------------- server uji
def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ServerProcess:
    """Menjalankan `uvicorn main:app` di proses terpisah dengan folder data sendiri."""

    def __init__(self, data_dir: Optional[str] = None, fake: bool = False, embed_device: str = "cpu"):
        self.data_dir = data_dir or tempfile.mkdtemp(prefix="rag_uji_")
        self.own_dir = data_dir is None
        self.fake = fake
        self.embed_device = embed_device
        self.port = free_port()
        self.proc: Optional[subprocess.Popen] = None
        self.log_path = os.path.join(tempfile.gettempdir(), f"rag_uji_server_{self.port}.log")

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self, timeout: float = 1800, progress: Callable[[str], None] = print):
        env = dict(os.environ, RAG_DATA_DIR=self.data_dir, RAG_FAKE="1" if self.fake else "0",
                   RAG_EMBED_DEVICE=self.embed_device, PYTHONUNBUFFERED="1")
        log = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", str(self.port)],
            cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
        )
        t0, last = time.time(), ""
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"Server berhenti. Lihat log: {self.log_path}")
            try:
                st = httpx.get(self.url + "/api/status", timeout=3).json()
                m = st["models"]
                if m.get("error"):
                    raise RuntimeError("Model gagal dimuat: " + m["error"])
                if m["ready"]:
                    return
                if m["message"] != last:
                    last = m["message"]
                    progress("  ... " + last)
            except httpx.HTTPError:
                pass
            time.sleep(1.0)
        raise TimeoutError("Server/model tidak siap dalam batas waktu.")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def cleanup(self):
        self.stop()
        if self.own_dir:
            shutil.rmtree(self.data_dir, ignore_errors=True)


# ----------------------------------------------------------------------------- SSE
def stream_analyze(base_url: str, body: dict, on_token: Optional[Callable[[int], None]] = None,
                   timeout: float = 1800) -> Dict:
    """
    Memanggil /api/analyze. Mengembalikan:
    {"http": int, "events": [...], "answer": str, "sources": list, "done": dict|None,
     "t_sources": detik sampai event sources, "t_first_token": detik, "t_total": detik, "n_tokens": int,
     "error": str|None}
    on_token(n) dipanggil setiap token; bisa dipakai memicu /api/analyze/stop.
    """
    import json

    res = {"http": None, "events": [], "answer": "", "sources": [], "done": None, "t_sources": None,
           "t_first_token": None, "t_total": None, "n_tokens": 0, "error": None, "detail": None}
    t0 = time.time()
    with httpx.stream("POST", base_url + "/api/analyze", json=body, timeout=timeout) as r:
        res["http"] = r.status_code
        if r.status_code != 200:
            r.read()
            try:
                res["detail"] = r.json().get("detail")
            except Exception:
                res["detail"] = r.text
            return res
        cur = None
        for line in r.iter_lines():
            if line.startswith("event:"):
                cur = line[6:].strip()
            elif line.startswith("data:"):
                d = json.loads(line[5:].strip())
                res["events"].append(cur)
                if cur == "sources":
                    res["sources"] = d
                    res["t_sources"] = time.time() - t0
                elif cur == "token":
                    res["n_tokens"] += 1
                    res["answer"] += d["t"]
                    if res["t_first_token"] is None:
                        res["t_first_token"] = time.time() - t0
                    if on_token:
                        on_token(res["n_tokens"])
                elif cur == "error":
                    res["error"] = d.get("message")
                elif cur == "done":
                    res["done"] = d
    res["t_total"] = time.time() - t0
    return res
