"""
ft_utils.py — Fungsi pendukung fine-tuning dan evaluasi (tanpa dependensi GPU).

Dipakai oleh notebook di folder training/ dan diuji otomatis di tests/test_ft_utils.py.
Isinya:
  1. baca/tulis JSONL
  2. pembagian data PER DOKUMEN (mencegah kebocoran data antara latih/validasi/uji)
  3. metrik pencarian: Recall@k, MRR@k, nDCG@k
  4. penggabungan peringkat RRF untuk evaluasi
  5. metrik jawaban LLM: ROUGE-L, kepatuhan format, validitas sitasi, groundedness
  6. statistik: rata-rata, simpangan baku, bootstrap interval kepercayaan
"""

import json
import math
import random
import re
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


# ============================================================================ 1. JSONL
def read_jsonl(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows: Iterable[dict]) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


# ============================================================================ 2. split per dokumen
def split_by_document(doc_ids: Sequence[str], ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15),
                      seed: int = 42) -> Dict[str, List[str]]:
    """
    Membagi DAFTAR DOKUMEN (bukan baris data) menjadi train/val/test.
    Semua data dari satu jurnal selalu berada di satu bagian yang sama, sehingga model
    diuji pada jurnal yang belum pernah dilihat saat melatih.
    """
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("Jumlah rasio harus 1.")
    docs = sorted(set(doc_ids))
    if len(docs) < 3:
        raise ValueError("Minimal 3 dokumen agar bisa dibagi menjadi train/val/test.")
    rng = random.Random(seed)
    rng.shuffle(docs)
    n = len(docs)
    n_val = max(1, round(n * ratios[1]))
    n_test = max(1, round(n * ratios[2]))
    n_train = n - n_val - n_test
    if n_train < 1:
        raise ValueError("Dokumen terlalu sedikit untuk rasio ini.")
    return {"train": docs[:n_train], "val": docs[n_train:n_train + n_val], "test": docs[n_train + n_val:]}


def assert_no_leakage(splits: Dict[str, Iterable[str]]) -> None:
    names = list(splits)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            both = set(splits[names[i]]) & set(splits[names[j]])
            if both:
                raise AssertionError(f"Dokumen bocor antara {names[i]} dan {names[j]}: {sorted(both)[:3]}")


def make_windows(text: str, window_words: int, max_windows: int, seed: int = 0) -> List[str]:
    """Ambil sampai max_windows potongan kata (tanpa tumpang tindih) yang tersebar merata."""
    words = text.split()
    if not words:
        return []
    starts = list(range(0, len(words), window_words))
    chunks = [" ".join(words[s:s + window_words]) for s in starts]
    chunks = [c for c in chunks if len(c.split()) >= window_words // 3]
    if len(chunks) <= max_windows:
        return chunks
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(chunks)), max_windows))
    return [chunks[i] for i in idx]


# ============================================================================ 3. metrik pencarian
def recall_at_k(ranked: Sequence, relevant: Set, k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & set(relevant)) / len(relevant)


def mrr_at_k(ranked: Sequence, relevant: Set, k: int) -> float:
    for r, item in enumerate(ranked[:k], start=1):
        if item in relevant:
            return 1.0 / r
    return 0.0


def ndcg_at_k(ranked: Sequence, relevant: Set, k: int) -> float:
    """nDCG biner: gain 1 bila relevan. DCG = sum 1/log2(rank+1), dibagi DCG ideal."""
    dcg = sum(1.0 / math.log2(r + 1) for r, item in enumerate(ranked[:k], start=1) if item in relevant)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_rankings(results: Sequence[Tuple[Sequence, Set]], ks: Sequence[int] = (1, 3, 5, 10)) -> Dict:
    """
    results: [(urutan_id_hasil, himpunan_id_relevan), ...] satu per query.
    Mengembalikan {"mean": {metrik: nilai}, "per_query": {metrik: [nilai...]}}.
    """
    per: Dict[str, List[float]] = {}
    for k in ks:
        per[f"Recall@{k}"] = [recall_at_k(r, rel, k) for r, rel in results]
    kmax = max(ks)
    per[f"MRR@{kmax}"] = [mrr_at_k(r, rel, kmax) for r, rel in results]
    per[f"nDCG@{kmax}"] = [ndcg_at_k(r, rel, kmax) for r, rel in results]
    return {"mean": {m: float(np.mean(v)) if v else 0.0 for m, v in per.items()}, "per_query": per}


def rank_from_scores(scores: Sequence[float]) -> List[int]:
    """Indeks dari skor tertinggi ke terendah (stabil bila skor sama)."""
    return [int(i) for i in np.argsort(-np.asarray(scores, dtype="float64"), kind="stable")]


# ============================================================================ 4. RRF
def rrf_fuse(rankings: Sequence[Sequence[int]], eta: int = 60,
             weights: Optional[Sequence[float]] = None) -> List[int]:
    """Reciprocal Rank Fusion: skor(d) = sum w_i/(eta + peringkat_d), peringkat dimulai dari 1. Bawaan w_i = 1."""
    w = list(weights) if weights else [1.0] * len(rankings)
    score: Dict[int, float] = {}
    for ranking, wi in zip(rankings, w):
        for r, item in enumerate(ranking, start=1):
            score[item] = score.get(item, 0.0) + wi / (eta + r)
    return [i for i, _ in sorted(score.items(), key=lambda x: (-x[1], x[0]))]


# ============================================================================ 5. metrik jawaban
REQUIRED_HEADINGS = ["## Ringkasan", "## Research Gap per Jurnal",
                     "## Research Gap Lintas Jurnal", "## Saran Penelitian Lanjutan"]

_STOP = set("""yang dan di ke dari untuk pada dengan dalam ini itu atau juga adalah sebagai oleh akan dapat
karena serta tidak telah sudah lebih para saat tersebut hanya masih belum bahwa agar sehingga
antara terhadap secara oleh yaitu yakni maka namun tetapi the and of to in is are for with""".split())


def rouge_l_f1(pred: str, ref: str) -> float:
    """ROUGE-L (F1) berbasis kata: panjang LCS antara prediksi dan rujukan."""
    a, b = tokenize(pred), tokenize(ref)
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, start=1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    p, r = lcs / len(a), lcs / len(b)
    return 2 * p * r / (p + r)


def format_compliance(answer: str) -> Dict[str, float]:
    """Berapa banyak dari 4 judul bagian wajib yang muncul (urut atau tidak)."""
    found = sum(1 for h in REQUIRED_HEADINGS if h.lower() in answer.lower())
    return {"headings_found": found, "score": found / len(REQUIRED_HEADINGS), "full": float(found == len(REQUIRED_HEADINGS))}


_CITE_RE = re.compile(r"\[([^\[\]\n]{1,200}?\.pdf)\]", re.IGNORECASE)


def citation_stats(answer: str, allowed_filenames: Iterable[str]) -> Dict[str, float]:
    """
    Sitasi [nama.pdf] pada jawaban dicocokkan dengan nama berkas yang benar-benar ada di konteks.
    validity = sitasi valid / semua sitasi (sitasi karangan menurunkan nilai).
    coverage = dokumen konteks yang disitasi / semua dokumen konteks.
    """
    allowed = {a.lower() for a in allowed_filenames}
    cited = [c.strip().lower() for c in _CITE_RE.findall(answer)]
    valid = [c for c in cited if c in allowed]
    return {
        "n_cited": len(cited),
        "n_valid": len(valid),
        "validity": (len(valid) / len(cited)) if cited else float("nan"),
        "coverage": (len(set(valid)) / len(allowed)) if allowed else float("nan"),
    }


def groundedness(answer: str, context: str, threshold: float = 0.5) -> float:
    """
    Proksi sederhana: porsi kalimat jawaban yang sebagian besar kata isinya (bukan stopword)
    muncul pada konteks. BUKAN pengganti penilaian manusia; dipakai untuk membandingkan
    sebelum vs sesudah fine-tuning pada data yang sama.
    """
    ctx = set(tokenize(context))
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|\n+", answer) if len(tokenize(s)) >= 4]
    sentences = [s for s in sentences if not s.strip().startswith("#")]
    if not sentences:
        return float("nan")
    grounded = 0
    for s in sentences:
        words = [w for w in tokenize(s) if w not in _STOP and len(w) > 3 and not w.isdigit()]
        if not words:
            grounded += 1
            continue
        if sum(1 for w in words if w in ctx) / len(words) >= threshold:
            grounded += 1
    return grounded / len(sentences)


# ============================================================================ 6. statistik
def mean_std(values: Sequence[float]) -> Tuple[float, float]:
    """Rata-rata dan simpangan baku sampel (n-1). NaN diabaikan."""
    v = np.asarray([x for x in values if x == x], dtype="float64")
    if v.size == 0:
        return float("nan"), float("nan")
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 42, groups: Optional[Sequence] = None) -> Tuple[float, float, float]:
    """
    Rata-rata dan interval kepercayaan (1-alpha) dengan resampling bootstrap.
    Dengan groups (mis. doc_id per query), yang diambil ulang adalah kelompok (cluster bootstrap),
    karena query dari dokumen yang sama tidak saling bebas.
    """
    g = list(groups) if groups is not None else list(range(len(values)))
    keep = [(x, k) for x, k in zip(values, g) if x == x]
    if not keep:
        return float("nan"), float("nan"), float("nan")
    v = np.asarray([x for x, _ in keep], dtype="float64")
    idx: Dict = {}
    for i, (_, k) in enumerate(keep):
        idx.setdefault(k, []).append(i)
    total = np.asarray([v[i].sum() for i in idx.values()])
    n = np.asarray([len(i) for i in idx.values()], dtype="float64")
    pick = np.random.default_rng(seed).integers(len(total), size=(n_boot, len(total)))
    means = total[pick].sum(1) / n[pick].sum(1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap(before: Sequence[float], after: Sequence[float], n_boot: int = 2000,
                     alpha: float = 0.05, seed: int = 42, groups: Optional[Sequence] = None) -> Dict[str, float]:
    """
    Selisih berpasangan (after - before) per query/contoh + interval kepercayaan bootstrap.
    Bila interval tidak memuat 0, peningkatan dianggap konsisten pada data uji tersebut.
    groups: kelompok tiap pasangan (mis. dokumen asal); tanpa groups tiap pasangan berdiri sendiri.
    """
    g = list(groups) if groups is not None else list(range(len(before)))
    pairs = [(b, a, k) for b, a, k in zip(before, after, g) if b == b and a == a]
    if not pairs:
        return {"delta": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0, "significant": False}
    diff = np.asarray([a - b for b, a, _ in pairs], dtype="float64")
    mean, lo, hi = bootstrap_ci(diff, n_boot, alpha, seed, [k for *_, k in pairs])
    return {"delta": mean, "lo": lo, "hi": hi, "n": int(diff.size), "significant": bool(lo > 0 or hi < 0)}


def pct_change(before: float, after: float) -> float:
    return float("nan") if not before else (after - before) / before * 100.0


# ============================================================================ 7. pasangan data
def mine_hard_negatives(ranked: Sequence, positives: Set, n: int = 3) -> List:
    """Ambil n item berperingkat tertinggi yang BUKAN positif (negatif sulit)."""
    return [x for x in ranked if x not in positives][:n]


def cutoff_by_words(chunks: List[dict], max_words: int) -> List[dict]:
    """Pertahankan chunk berurutan selama total kata <= max_words (minimal satu)."""
    out, total = [], 0
    for c in chunks:
        w = len(c["text"].split())
        if out and total + w > max_words:
            break
        out.append(c)
        total += w
    return out
