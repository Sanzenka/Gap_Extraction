"""
Ekstraksi teks dari PDF jurnal menggunakan pdfplumber.
"""

import re
import pdfplumber


def conclusion_excerpt(pdf_path: str):
    """Ambil teks di bawah judul kesimpulan, beserta halaman PDF dan urutan kolomnya."""
    heading = re.compile(r"(?im)^\s*(?:(?:\d+(?:\.\d+)*|[IVX]+)[.)]?\s+)?"
                         r"(?:conclusions?|kesimpulan|simpulan)(?: and future work| dan saran)?\s*$")
    with pdfplumber.open(pdf_path) as pdf:
        for number, page in enumerate(pdf.pages, 1):
            words = page.extract_words(x_tolerance=1)
            if not any(w["text"].lower() in {"conclusion", "conclusions", "kesimpulan", "simpulan"} for w in words):
                continue
            middle = page.width / 2
            body = [w for w in words if .12 * page.height < w["top"] < .88 * page.height]
            crossing = sum(w["x0"] < middle < w["x1"] for w in body)
            two_columns = (len(body) > 60 and crossing <= len(body) * .01
                           and sum(w["x0"] > middle for w in body) > len(body) * .25)
            regions = [page]
            if two_columns:
                regions = [page.crop((left, 0, right, page.height)) for left, right in
                           ((0, middle), (middle, page.width))]
            for region in regions:
                text = region.extract_text(x_tolerance=1) or ""
                match = heading.search(text)
                if match:
                    paragraph = re.split(r"(?im)^\s*(?:references|daftar pustaka|acknowledg\w*|limitations)\s*$",
                                         text[match.end():], maxsplit=1)[0]
                    paragraph = re.sub(r"(?m)^\s*\d+\s*$", "", paragraph)
                    excerpt = clean_text(paragraph)
                    if len(excerpt) >= 80:
                        return number, excerpt[:1800]
    return None


def clean_text(text: str) -> str:
    """Rapikan teks hasil ekstraksi agar lebih baik untuk BM25 dan embedding."""
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n(?=[a-z])", "", text)          # sambung kata yang terpotong di akhir baris
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf(pdf_path: str) -> dict:
    """
    Membaca seluruh halaman PDF.

    Returns:
        {"text": str, "num_pages": int, "title": str}
    """
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        num_pages = len(pdf.pages)
        meta = pdf.metadata or {}
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                pages.append(page_text)
    return {
        "text": clean_text("\n".join(pages)),
        "num_pages": num_pages,
        "title": (meta.get("Title") or "").strip(),
    }
