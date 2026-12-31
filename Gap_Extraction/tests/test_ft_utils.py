"""Uji unit untuk ft_utils: pembagian data, metrik pencarian, metrik jawaban, statistik."""
import math

import pytest

import ft_utils as F


# ------------------------------------------------------------------ split
def test_split_per_dokumen_tanpa_bocor_dan_lengkap():
    docs = [f"d{i}" for i in range(20)]
    s = F.split_by_document(docs, seed=1)
    F.assert_no_leakage(s)
    assert sorted(s["train"] + s["val"] + s["test"]) == sorted(docs)
    assert len(s["test"]) == 3 and len(s["val"]) == 3 and len(s["train"]) == 14


def test_split_deterministik_dan_seed_berbeda():
    docs = [f"d{i}" for i in range(12)]
    assert F.split_by_document(docs, seed=7) == F.split_by_document(docs, seed=7)
    assert F.split_by_document(docs, seed=7) != F.split_by_document(docs, seed=8)


def test_split_validasi_input():
    with pytest.raises(ValueError):
        F.split_by_document(["a", "b"], seed=1)
    with pytest.raises(ValueError):
        F.split_by_document(list("abcdef"), ratios=(0.5, 0.5, 0.5))


def test_assert_no_leakage_mendeteksi_bocor():
    with pytest.raises(AssertionError):
        F.assert_no_leakage({"train": ["a", "b"], "test": ["b"]})


def test_make_windows():
    text = " ".join(f"w{i}" for i in range(1000))
    w = F.make_windows(text, 100, 3, seed=1)
    assert len(w) == 3 and all(len(x.split()) == 100 for x in w)
    assert F.make_windows("", 100, 3) == []
    assert len(F.make_windows(text, 400, 10)) == 3  # 400+400+200 (>= 400//3)


# ------------------------------------------------------------------ metrik pencarian
def test_recall_mrr_ndcg_nilai_pasti():
    ranked = ["a", "b", "c", "d"]
    assert F.recall_at_k(ranked, {"c"}, 2) == 0.0
    assert F.recall_at_k(ranked, {"c"}, 3) == 1.0
    assert F.recall_at_k(ranked, {"a", "c", "z"}, 3) == pytest.approx(2 / 3)
    assert F.mrr_at_k(ranked, {"c"}, 10) == pytest.approx(1 / 3)
    assert F.mrr_at_k(ranked, {"c"}, 2) == 0.0
    # satu relevan di peringkat 2: DCG = 1/log2(3), IDCG = 1
    assert F.ndcg_at_k(ranked, {"b"}, 10) == pytest.approx(1 / math.log2(3))
    assert F.ndcg_at_k(ranked, {"a"}, 10) == 1.0
    assert F.ndcg_at_k(ranked, set(), 10) == 0.0


def test_ndcg_dua_relevan():
    # relevan di peringkat 1 dan 3: DCG = 1 + 1/2 ; IDCG = 1 + 1/log2(3)
    expected = (1 + 0.5) / (1 + 1 / math.log2(3))
    assert F.ndcg_at_k(["a", "x", "b"], {"a", "b"}, 3) == pytest.approx(expected)


def test_evaluate_rankings_rata_rata():
    res = [(["a", "b"], {"a"}), (["x", "b"], {"b"})]
    out = F.evaluate_rankings(res, ks=(1, 2))
    assert out["mean"]["Recall@1"] == 0.5 and out["mean"]["Recall@2"] == 1.0
    assert out["mean"]["MRR@2"] == pytest.approx(0.75)
    assert out["per_query"]["Recall@1"] == [1.0, 0.0]


def test_rank_from_scores_dan_rrf():
    assert F.rank_from_scores([0.1, 0.9, 0.5]) == [1, 2, 0]
    # item 1 peringkat 1 di keduanya -> pasti juara
    assert F.rrf_fuse([[1, 0, 2], [1, 2, 0]])[0] == 1
    # rumus: item 0 -> 1/61 + 1/62
    fused = F.rrf_fuse([[0, 1], [1, 0]], eta=60)
    assert set(fused) == {0, 1}


def test_rrf_rumus_skor():
    # ranking A: [x, y], ranking B: [y]; skor y = 1/62 + 1/61 > skor x = 1/61
    assert F.rrf_fuse([["x", "y"], ["y"]], eta=60) == ["y", "x"]


# ------------------------------------------------------------------ metrik jawaban
def test_rouge_l():
    assert F.rouge_l_f1("a b c d", "a b c d") == 1.0
    assert F.rouge_l_f1("a b c", "x y z") == 0.0
    assert F.rouge_l_f1("", "x") == 0.0
    # LCS("a b c d","a c d e") = 3 -> P=3/4, R=3/4, F1=0.75
    assert F.rouge_l_f1("a b c d", "a c d e") == pytest.approx(0.75)


def test_format_compliance():
    full = "\n".join(F.REQUIRED_HEADINGS)
    assert F.format_compliance(full)["full"] == 1.0
    half = "## Ringkasan\nx\n## Saran Penelitian Lanjutan\ny"
    r = F.format_compliance(half)
    assert r["headings_found"] == 2 and r["score"] == 0.5 and r["full"] == 0.0


def test_citation_stats():
    ans = "Temuan [a.pdf] dan [b.pdf] serta [karangan.pdf]."
    r = F.citation_stats(ans, ["a.pdf", "b.pdf", "c.pdf"])
    assert r["n_cited"] == 3 and r["n_valid"] == 2
    assert r["validity"] == pytest.approx(2 / 3) and r["coverage"] == pytest.approx(2 / 3)
    kosong = F.citation_stats("tanpa sitasi", ["a.pdf"])
    assert kosong["n_cited"] == 0 and math.isnan(kosong["validity"]) and kosong["coverage"] == 0.0


def test_groundedness():
    ctx = "penelitian ini menggunakan dataset tweet sentimen berbahasa indonesia dengan model indobert"
    didukung = "Penelitian menggunakan dataset tweet sentimen berbahasa indonesia."
    karangan = "Eksperimen memakai kamera inframerah untuk memotret satelit orbit."
    assert F.groundedness(didukung, ctx) == 1.0
    assert F.groundedness(karangan, ctx) == 0.0
    assert math.isnan(F.groundedness("## Ringkasan", ctx))


# ------------------------------------------------------------------ statistik
def test_mean_std_sampel():
    m, s = F.mean_std([2, 4, 4, 4, 5, 5, 7, 9])
    assert m == 5 and s == pytest.approx(2.13809, abs=1e-4)  # n-1
    assert F.mean_std([3]) == (3.0, 0.0)
    assert math.isnan(F.mean_std([])[0])
    assert F.mean_std([1, float("nan"), 3])[0] == 2


def test_bootstrap_dan_paired():
    lo_hi = F.bootstrap_ci([1.0] * 30)
    assert lo_hi == (1.0, 1.0, 1.0)
    before = [0.2, 0.3, 0.1, 0.4, 0.2, 0.3, 0.25, 0.35, 0.15, 0.3]
    after = [b + 0.2 for b in before]
    r = F.paired_bootstrap(before, after)
    assert r["delta"] == pytest.approx(0.2) and r["significant"] is True and r["n"] == 10
    sama = F.paired_bootstrap(before, before)
    assert sama["delta"] == 0 and sama["significant"] is False
    assert F.paired_bootstrap([], [])["n"] == 0


def test_pct_change():
    assert F.pct_change(0.5, 0.75) == pytest.approx(50.0)
    assert math.isnan(F.pct_change(0, 1))


# ------------------------------------------------------------------ data
def test_hard_negatives_dan_cutoff():
    assert F.mine_hard_negatives(["p", "n1", "n2", "n3", "n4"], {"p"}, n=3) == ["n1", "n2", "n3"]
    chunks = [{"text": "a " * 300}, {"text": "b " * 300}, {"text": "c " * 300}]
    assert len(F.cutoff_by_words(chunks, 700)) == 2
    assert len(F.cutoff_by_words(chunks, 10)) == 1


def test_jsonl_roundtrip(tmp_path):
    p = str(tmp_path / "x.jsonl")
    rows = [{"a": 1, "b": "é"}, {"a": 2, "b": "ü"}]
    assert F.write_jsonl(p, rows) == 2
    assert F.read_jsonl(p) == rows


def test_rrf_berbobot():
    # bobot sama = RRF biasa
    assert F.rrf_fuse([[0, 1], [1, 0]], eta=60, weights=[1, 1]) == F.rrf_fuse([[0, 1], [1, 0]], eta=60)
    # BM25 (daftar pertama) lebih berat -> item teratas BM25 menang
    assert F.rrf_fuse([[0, 1], [1, 0]], eta=10, weights=[0.7, 0.3])[0] == 0
    assert F.rrf_fuse([[0, 1], [1, 0]], eta=10, weights=[0.3, 0.7])[0] == 1


def test_bootstrap_per_dokumen():
    before = [0.0, 0.0, 0.0, 0.0]
    after = [1.0, 1.0, 0.0, 0.0]
    tanpa = F.paired_bootstrap(before, after)
    per_dok = F.paired_bootstrap(before, after, groups=["a", "a", "b", "b"])
    assert tanpa["delta"] == per_dok["delta"] == 0.5
    # hanya 2 dokumen: interval per dokumen lebih lebar (lebih jujur) daripada per query
    assert (per_dok["hi"] - per_dok["lo"]) >= (tanpa["hi"] - tanpa["lo"])
