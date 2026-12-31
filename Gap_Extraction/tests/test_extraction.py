"""White-box: extraction.py (clean_text dan extract_pdf)"""

import extraction


def test_clean_text_menyambung_kata_terpotong():
    assert extraction.clean_text("peneli-\ntian ilmiah") == "penelitian ilmiah"


def test_clean_text_merapikan_spasi_dan_baris_kosong():
    out = extraction.clean_text("a   b\t\tc\n\n\n\n\nd")
    assert out == "a b c\n\nd"


def test_clean_text_menghapus_karakter_null():
    assert "\x00" not in extraction.clean_text("a\x00b")


def test_extract_pdf_berteks(pdf_factory):
    path = pdf_factory(n_words=800, seed=3)
    info = extraction.extract_pdf(path)
    assert len(info["text"].split()) == 800
    assert info["num_pages"] >= 1
    assert isinstance(info["title"], str)


def test_extract_pdf_tanpa_teks_hasil_scan(pdf_factory):
    path = pdf_factory(text="", name="scan.pdf")
    info = extraction.extract_pdf(path)
    assert info["text"] == ""
    assert info["num_pages"] == 1


def test_extract_pdf_rusak_melempar_error(tmp_path):
    bad = tmp_path / "rusak.pdf"
    bad.write_bytes(b"ini bukan pdf")
    try:
        extraction.extract_pdf(str(bad))
    except Exception:
        return
    raise AssertionError("PDF rusak seharusnya melempar exception")
