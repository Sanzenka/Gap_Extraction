"""
conftest.py — Menyiapkan lingkungan pengujian:
- RAG_FAKE=1  : memakai embedding dan LLM palsu (cepat, tanpa GPU/unduhan model)
- RAG_DATA_DIR: folder sementara, sehingga data asli Anda tidak tersentuh
Variabel ini HARUS diatur sebelum modul proyek (config, main) diimpor.
"""

import os
import tempfile

_TMP = tempfile.mkdtemp(prefix="rag_pytest_")
os.environ["RAG_FAKE"] = "1"
os.environ["RAG_DATA_DIR"] = _TMP

import pytest  # noqa: E402

import testkit  # noqa: E402


@pytest.fixture(scope="session")
def tmp_root():
    return _TMP


@pytest.fixture()
def pdf_factory(tmp_path):
    """Membuat PDF uji: pdf_factory(n_kata, seed) -> path."""
    def _make(n_words=600, seed=1, text=None, name=None):
        path = str(tmp_path / (name or f"uji_{seed}_{n_words}.pdf"))
        testkit.make_pdf(testkit.make_text(n_words, seed) if text is None else text, path)
        return path
    return _make
