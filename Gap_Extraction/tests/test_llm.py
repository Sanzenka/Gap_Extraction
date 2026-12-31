"""
White-box: llm.py
Catatan: kelas LocalLLM memuat Qwen2.5-3B asli (butuh GPU CUDA) sehingga tidak diuji di sini.
Bagian yang diuji: build_messages (penyusunan prompt) dan FakeLLM (kontrak stream/stop).
"""

import threading
from types import SimpleNamespace
import pytest

from llm import FakeLLM, LocalLLM, SYSTEM_PROMPT, TokenLimitReached, build_messages


def _chunk(fn, idx, teks):
    return {"filename": fn, "chunk_index": idx, "text": teks}


def test_build_messages_struktur():
    msgs = build_messages("apa gap-nya?", [_chunk("a.pdf", 0, "isi a")])
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == SYSTEM_PROMPT
    assert "Instruksi: apa gap-nya?" in msgs[1]["content"]


def test_build_messages_mengelompokkan_per_dokumen():
    chunks = [_chunk("a.pdf", 0, "A0"), _chunk("b.pdf", 1, "B1"), _chunk("a.pdf", 2, "A2")]
    user = build_messages("q", chunks)[1]["content"]
    assert user.count("### Dokumen: a.pdf") == 1
    assert user.count("### Dokumen: b.pdf") == 1
    assert user.index("A0") < user.index("A2") < user.index("B1")      # a.pdf dikelompokkan lebih dulu


def test_build_messages_tanpa_chunk():
    user = build_messages("q", [])[1]["content"]
    assert "Instruksi: q" in user


def test_fakellm_menghasilkan_teks_berformat():
    teks = "".join(FakeLLM().stream("uji", [_chunk("a.pdf", 0, "x")], threading.Event()))
    assert "## Ringkasan" in teks and "[a.pdf]" in teks


def test_fakellm_berhenti_saat_stop_diset():
    stop = threading.Event()
    n = 0
    for _ in FakeLLM().stream("uji", [_chunk("a.pdf", 0, "x")], stop):
        n += 1
        if n == 3:
            stop.set()
    assert n == 3


@pytest.mark.parametrize("outcome", ["eos", "limit", "error"])
def test_local_stream_finish(outcome, monkeypatch):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    local = LocalLLM.__new__(LocalLLM)
    local.tokenizer = SimpleNamespace(decode=lambda *a, **k: "hasil ")
    ids = torch.tensor([[1]])
    inputs = transformers.BatchEncoding({"input_ids": ids, "attention_mask": ids})
    monkeypatch.setattr(local, "_prepare", lambda *a: (inputs, []))

    def generate(streamer, **kwargs):
        streamer.put(ids)
        if outcome == "error":
            raise RuntimeError("uji galat di thread")
        last = 2 if outcome == "eos" else 3
        streamer.put(torch.tensor([last]))
        streamer.end()
        return torch.tensor([[1, last]])

    local.model = SimpleNamespace(device="cpu", generate=generate,
                                  generation_config=SimpleNamespace(eos_token_id=[2]))
    stop = threading.Event()
    stream = local.stream("q", [], stop, max_new_tokens=1)
    if outcome == "eos":
        assert "hasil" in "".join(stream)
    else:
        with pytest.raises(TokenLimitReached if outcome == "limit" else RuntimeError):
            list(stream)
    assert not stop.is_set()
