"""
Chunking berbasis kata dengan overlap (fixed-size chunking, Bab II 2.1.3).
"""

from typing import List
import config


def chunk_text(text: str, chunk_size: int = config.CHUNK_SIZE,
               overlap: int = config.CHUNK_OVERLAP) -> List[str]:
    words = text.split()
    if not words:
        return []
    step = max(chunk_size - overlap, 1)
    chunks, start = [], 0
    while start < len(words):
        chunks.append(" ".join(words[start:start + chunk_size]))
        if start + chunk_size >= len(words):
            break
        start += step
    return chunks


def build_chunk_records(doc_id: str, filename: str, text: str) -> List[dict]:
    """Bungkus tiap chunk dengan metadata agar bisa ditelusuri ke jurnal asalnya."""
    return [
        {
            "chunk_id": f"{doc_id}_{i}",
            "doc_id": doc_id,
            "filename": filename,
            "chunk_index": i,
            "text": chunk,
        }
        for i, chunk in enumerate(chunk_text(text))
    ]
