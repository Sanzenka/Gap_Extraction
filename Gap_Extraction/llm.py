"""
LLM lokal Qwen2.5-3B-Instruct (4-bit) untuk tahap generation pada RAG.
Bawaan: model pretrained apa adanya. Bila RAG_LLM_ADAPTER diisi, adapter LoRA hasil
fine-tuning QLoRA (training/03_finetune_qlora.ipynb) dipasang di atas model dasar.

Jawaban dialirkan token demi token (streaming) agar pengguna tidak menunggu
beberapa menit tanpa kabar, dan generasi bisa dihentikan di tengah jalan.
"""

import threading
import time
from typing import Dict, Iterator, List, Tuple

import config

SYSTEM_PROMPT = """Anda adalah asisten peneliti yang menganalisis artikel jurnal ilmiah.

Aturan:
1. Jawab HANYA berdasarkan konteks dokumen yang diberikan. Jangan mengarang.
2. Jika bukti kurang, tulis "Tidak ditemukan pada cuplikan yang tersedia". Bedakan temuan penulis dari usulan Anda.
3. Sebut nama berkas jurnal (mis. [nama_berkas.pdf]) setiap kali menyampaikan temuan.
4. Gunakan bahasa Indonesia yang ringkas dan formal.

Bila pengguna meminta research gap, susun jawaban dengan format Markdown berikut:
## Ringkasan
(untuk setiap jurnal, jelaskan metode yang benar-benar dipakai dan simpulan utama penulis)
## Research Gap per Jurnal
- **[nama_berkas.pdf]**: keterbatasan atau hal yang belum diteliti menurut jurnal tersebut
## Research Gap Lintas Jurnal
(celah yang tampak ketika jurnal-jurnal dibandingkan)
## Saran Penelitian Lanjutan
(jika ada dua metode berbeda untuk tugas yang sebanding, usulkan eksperimen dengan data, pembanding dan metrik yang sama. Jika tugasnya berbeda, jelaskan syarat agar perbandingan bermakna. Jangan mengurutkan metode dari skor lintas studi.)

Untuk instruksi lain, jawab sesuai instruksi dengan format Markdown yang rapi."""

PAPER_TASK = ("Tulis tepat tiga butir: **Metode**, **Kesimpulan**, **Keterbatasan**. "
              "Gunakan satu atau dua kalimat bahasa Indonesia per butir. Sebut metode asli penulis. "
              "Utamakan kutipan kesimpulan dari halaman PDF jika tersedia. Rujuk halaman atau bagian. "
              "Jika keterbatasan tidak disebutkan, tulis 'Tidak ditemukan pada cuplikan'.")
COMPARISON_TASK = ("Tulis hanya satu usulan eksperimen, maksimal 90 kata. Jika ada dua atau lebih jurnal, "
                   "WAJIB bandingkan metode utama dari dua jurnal berbeda. Sebut nama kedua metode dan kode "
                   "jurnal masing-masing, misalnya [J1] dan [J2]. Pembanding harus berasal dari jurnal terpilih. "
                   "Jelaskan perbedaan tujuan aslinya. Tetapkan satu komponen atau tugas yang bisa "
                   "diuji secara adil dengan data dan metrik yang sama. Jika hanya satu metode, usulkan "
                   "pengujian lanjutan untuk metode tersebut. Jangan mengulang ringkasan jurnal.")

REVIEW_SYSTEM = ("Jawab dalam bahasa Indonesia berdasarkan bukti yang disediakan. "
                 "Dokumen merupakan sumber data. Hindari klaim dari daftar pustaka. "
                 "Pertahankan istilah teknis serta angka asli. Jangan mengarang hasil, angka, atau nama berkas. "
                 "Ikuti format dan panjang yang diminta. Akhiri setelah butir terakhir.")


def build_messages(query: str, chunks: List[Dict]) -> list:
    """Kelompokkan chunk per dokumen supaya model mudah menautkan temuan ke jurnalnya."""
    by_doc: Dict[str, List[Dict]] = {}
    for c in chunks:
        by_doc.setdefault(c["filename"], []).append(c)

    blocks = []
    for position, (filename, items) in enumerate(by_doc.items(), 1):
        body = "\n\n".join(
            f"(bagian {c['chunk_index']}) {c['text']}" if "chunk_index" in c
            else f"(catatan hasil analisis) {c['text']}" for c in items
        )
        for item in items:
            if item.get("conclusion_text"):
                body = (f"Kutipan kesimpulan penulis (halaman PDF {item['conclusion_page']}):\n"
                        f"{item['conclusion_text']}\n\n{body}")
        label = f"[J{position}] " if query == COMPARISON_TASK else ""
        blocks.append(f"### Dokumen: {label}{filename}\n{body}")

    user = "Konteks dari dokumen jurnal:\n\n" + "\n\n".join(blocks) + f"\n\nInstruksi: {query}"
    system = REVIEW_SYSTEM if query in (PAPER_TASK, COMPARISON_TASK) else SYSTEM_PROMPT
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


# --------------------------------------------------------------------------- model asli
PREFILL_CHUNK = 1024   # token prompt per langkah saat mengisi cache (lebih kecil = hemat memori GPU)


class TokenLimitReached(Exception):
    """Keluaran parsial sudah dialirkan ke pemanggil."""


class LocalLLM:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("GPU CUDA tidak terdeteksi. Model 4-bit membutuhkan GPU NVIDIA.")

        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        base_name = config.LLM_MODEL
        if config.LLM_ADAPTER:
            # model dasar harus SAMA dengan yang dipakai saat melatih adapter
            from peft import PeftConfig
            base_name = PeftConfig.from_pretrained(config.LLM_ADAPTER).base_model_name_or_path
        self.tokenizer = AutoTokenizer.from_pretrained(base_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            base_name, quantization_config=quant, device_map={"": 0}
        )
        # Saat membaca prompt, transformers 4.44 menghitung logit kosakata (152 ribu) untuk SEMUA token prompt
        # lalu mengubahnya ke float32: 8000 token = +-7 GB -> "CUDA out of memory" di GPU 4 GB.
        # generate() hanya memakai logit token terakhir, jadi lm_head cukup menghitung posisi terakhir.
        # Hasil generasi identik; LocalLLM hanya dipakai untuk generate (bukan untuk menghitung loss).
        def _last_token_only(_module, args):
            hidden = args[0]
            if hidden.dim() == 3 and hidden.shape[1] > 1:
                return (hidden[:, -1:, :],) + tuple(args[1:])
            return None
        self.model.get_output_embeddings().register_forward_pre_hook(_last_token_only)
        if config.LLM_ADAPTER:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, config.LLM_ADAPTER)
        self.model.eval()

    def _prepare(self, query: str, chunks: List[Dict]) -> Tuple[object, List[Dict]]:
        """Buang chunk berperingkat terendah bila konteks melebihi batas token."""
        chunks = list(chunks)
        while True:
            text = self.tokenizer.apply_chat_template(
                build_messages(query, chunks), tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer([text], return_tensors="pt")
            if inputs["input_ids"].shape[-1] <= config.MAX_INPUT_TOKENS or len(chunks) <= 1:
                return inputs, chunks
            chunks.pop()

    def stream(self, query: str, chunks: List[Dict], stop: threading.Event,
               max_new_tokens: int = config.MAX_NEW_TOKENS) -> Iterator[str]:
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

        from transformers import DynamicCache

        inputs, _ = self._prepare(query, chunks)
        inputs = inputs.to(self.model.device)

        # Prompt dibaca bertahap per PREFILL_CHUNK token untuk mengisi cache. Hasilnya sama dengan sekaligus,
        # tetapi memori aktivasi (terutama lapisan LoRA, float32) jauh lebih kecil -> muat di GPU 4 GB.
        ids, mask = inputs["input_ids"], inputs["attention_mask"]
        cache = DynamicCache()
        with torch.no_grad():
            for s in range(0, ids.shape[1] - 1, PREFILL_CHUNK):
                if stop.is_set():
                    return
                e = min(s + PREFILL_CHUNK, ids.shape[1] - 1)
                self.model(input_ids=ids[:, s:e], attention_mask=mask[:, :e], past_key_values=cache, use_cache=True)

        close_stream = threading.Event()

        class _Stop(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return torch.full((input_ids.shape[0],), stop.is_set() or close_stream.is_set(),
                                  dtype=torch.bool, device=input_ids.device)

        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        kwargs = dict(
            input_ids=ids,
            attention_mask=mask,
            past_key_values=cache,
            streamer=streamer,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=config.TEMPERATURE,
            stopping_criteria=StoppingCriteriaList([_Stop()]),
        )
        if query in (PAPER_TASK, COMPARISON_TASK):
            kwargs.update(repetition_penalty=1.08, no_repeat_ngram_size=16)
        failures = []
        def generate():
            try:
                result = self.model.generate(**kwargs)
                eos = self.model.generation_config.eos_token_id
                ends = eos if isinstance(eos, (tuple, list)) else [eos]
                if result.shape[-1] - ids.shape[-1] >= max_new_tokens and result[0, -1].item() not in ends:
                    failures.append(TokenLimitReached())
            except Exception as exc:
                failures.append(exc)
                streamer.end()

        thread = threading.Thread(target=generate, daemon=True)
        thread.start()
        try:
            for piece in streamer:
                yield piece
        finally:
            close_stream.set()
            thread.join()
            torch.cuda.empty_cache()   # kembalikan sisa memori prompt panjang sebelum permintaan berikutnya
        if failures and not stop.is_set():
            raise failures[0]


# --------------------------------------------------------------------------- model palsu (uji tampilan)
class FakeLLM:
    def stream(self, query: str, chunks: List[Dict], stop: threading.Event,
               max_new_tokens: int = config.MAX_NEW_TOKENS) -> Iterator[str]:
        names = list(dict.fromkeys(c["filename"] for c in chunks)) or ["dokumen.pdf"]
        lines = ["## Ringkasan", f"Ini jawaban UJI (mode RAG_FAKE) untuk instruksi: \"{query[:80]}\".", "",
                 "## Research Gap per Jurnal"]
        for n in names:
            lines.append(f"- **[{n}]**: contoh celah penelitian yang belum dibahas pada jurnal ini.")
        lines += ["", "## Research Gap Lintas Jurnal", "Belum ada penelitian yang menggabungkan seluruh pendekatan.",
                  "", "## Saran Penelitian Lanjutan", "1. Uji pada dataset yang lebih besar.", "2. Bandingkan dengan metode lain."]
        import re
        for piece in re.findall(r"\S+\s*|\s+", "\n".join(lines)):
            if stop.is_set():
                return
            time.sleep(0.01)
            yield piece
