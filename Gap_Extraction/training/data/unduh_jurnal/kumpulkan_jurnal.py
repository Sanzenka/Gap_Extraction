"""
Kumpulkan 30-50 artikel jurnal open-access berbahasa Indonesia (bidang NLP / text mining)
sebagai data latih notebook 00.

Sumber metadata: OpenAlex (api.openalex.org), filter:
  bahasa Indonesia, open access, bidang Computer Science, tahun 2020-2025,
  lisensi CC BY / CC BY-SA / CC BY-NC / CC BY-NC-SA, ada tautan PDF.
Setiap PDF diunduh dari situs jurnal (OJS) aslinya, lalu diperiksa:
  - benar-benar PDF, 4-40 halaman
  - teks bisa diekstrak dengan pdfplumber (bukan hasil scan), >= 12.000 karakter
  - berbahasa Indonesia (rasio kata fungsi)
  - punya bagian metode dan kesimpulan/simpulan
Hanya pakai pustaka standar + pdfplumber (sudah ada di requirements.txt).

Jalankan dari folder proyek:  python training/data/unduh_jurnal/kumpulkan_jurnal.py [jumlah_baru]
(PDF yang sudah tercatat di daftar_jurnal.csv dilewati; hasil baru ditambahkan ke daftar dan ZIP.)
Hasil:
  training/data/pdf/*.pdf                      (dipakai notebook 00)
  training/data/unduh_jurnal/daftar_jurnal.csv  (judul, penulis, tahun, jurnal, DOI, URL, lisensi)
  training/data/unduh_jurnal/ditolak.csv        (kandidat yang gagal dan alasannya)
  training/data/unduh_jurnal/jurnal_pdf.zip     (semua PDF + daftar_jurnal.csv)
"""

import csv, hashlib, io, json, re, sys, time, urllib.parse, urllib.request, zipfile
from pathlib import Path

import pdfplumber

TAMBAH = int(sys.argv[1]) if len(sys.argv) > 1 else 50   # jumlah PDF BARU yang dicari pada run ini
MAX_PER_JOURNAL = 4  # variasi sumber (total, termasuk yang sudah ada)
MAX_SENTIMEN = 60    # batasi total topik analisis sentimen agar korpus tidak seragam
PAGES = 3            # halaman hasil OpenAlex per kueri (50 per halaman)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                     # folder proyek (berisi config.py)
PDF_DIR = ROOT / "training" / "data" / "pdf"
PDF_DIR.mkdir(parents=True, exist_ok=True)

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")

QUERIES = ["analisis sentimen", "klasifikasi teks", "text mining", "pemrosesan bahasa alami",
           "natural language processing", "chatbot", "word embedding", "BERT", "IndoBERT", "LSTM",
           "peringkasan teks", "named entity recognition", "topic modeling", "pemodelan topik",
           "latent dirichlet allocation", "question answering", "temu kembali informasi",
           "ujaran kebencian", "cosine similarity", "large language model", "deteksi hoaks",
           "information retrieval", "stemming", "TF-IDF", "klasifikasi dokumen", "berita palsu",
           "kemiripan dokumen", "ekstraksi kata kunci", "plagiarisme", "klasifikasi emosi", "klasifikasi berita",
           "lexicon", "naive bayes", "support vector machine", "transformer", "GPT", "retrieval augmented",
           "pencarian semantik", "semantic similarity", "speech to text", "penerjemah", "part of speech",
           "korpus", "sistem tanya jawab", "klasifikasi ulasan", "opini publik", "twitter", "clustering dokumen",
           "doc2vec", "fasttext", "RoBERTa", "aspect based", "berbasis aspek", "ekstraksi informasi",
           "stopword", "normalisasi teks", "slang", "cyberbullying", "komentar youtube", "ulasan aplikasi",
           "pengaduan", "kata kunci", "sistem rekomendasi berbasis konten", "content based filtering"]

INCLUDE = re.compile(r"sentimen|sentiment|teks|text|bahasa alami|natural lang|nlp|chatbot|bert|word2vec|"
                     r"embedding|fasttext|peringkasan|summar|named.entity|topic model|topik|temu kembali|"
                     r"retrieval|question answer|tanya jawab|ujaran kebencian|hate speech|spam|lda|tf-idf|"
                     r"stance|sarkasme|kemiripan kalimat|esai|hoaks|hoax|llm|language model|stemming|"
                     r"opini|ulasan|dokumen|berita|plagiari|similarity|kemiripan|kata kunci|ekstraksi informasi|"
                     r"emosi|semanti|terjemah|translat|korpus|corpus|lexicon|leksikon|stopword|slang|"
                     r"cyberbully|komentar|pengaduan|content.based|twitter|tweet|youtube", re.I)
EXCLUDE = re.compile(r"citra|wajah|image|gambar|isyarat|aksara|yolo|masker|media pembelajaran|"
                     r"pelatihan|pengabdian|sekolah dasar|\bsd\b|siswa|video|audio|sinyal|signal|android malware|"
                     r"jaringan komputer|intrusi|tanda tangan|plat nomor", re.I)
SENTIMEN = re.compile(r"sentimen|sentiment", re.I)
ID_WORDS = {"yang", "dan", "dengan", "pada", "untuk", "dari", "ini", "dalam", "adalah", "tidak",
            "dapat", "atau", "oleh", "sebagai", "akan", "juga", "data", "hasil", "penelitian"}


def get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(), r.geturl(), r.headers.get("Content-Type", "")


def openalex(query, page=1):
    flt = ("language:id,is_oa:true,primary_topic.field.id:17,publication_year:2018-2025,"
           "best_oa_location.license:cc-by|cc-by-sa|cc-by-nc|cc-by-nc-sa")
    params = {"filter": flt + ",title.search:" + query, "per-page": "50", "page": str(page), "sort": "cited_by_count:desc",
              "select": "id,doi,title,publication_year,best_oa_location,authorships,primary_location,cited_by_count"}
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params, safe=":,|")
    body, _, _ = get(url)
    return json.loads(body).get("results", [])


def fetch_pdf(url):
    """Unduh PDF; bila yang datang halaman HTML OJS, cari tautan download/PDF di dalamnya."""
    for _ in range(3):
        body, final, ctype = get(url)
        if body[:5] == b"%PDF-":
            return body, final
        html = body.decode("utf-8", "ignore")
        m = (re.search(r'href="([^"]+/article/download/[^"]+)"', html)
             or re.search(r'href="([^"]+/article/view/\d+/\d+)"', html)
             or re.search(r'<meta name="citation_pdf_url" content="([^"]+)"', html))
        if not m:
            raise ValueError(f"bukan PDF ({ctype[:40]})")
        url = urllib.parse.urljoin(final, m.group(1).replace("&amp;", "&"))
    raise ValueError("bukan PDF setelah 3 kali mengikuti tautan")


def check_pdf(data):
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        n = len(pdf.pages)
        if not 4 <= n <= 40:
            raise ValueError(f"{n} halaman")
        text = "\n".join((p.extract_text() or "") for p in pdf.pages)
    if len(text.strip()) < 12000:
        raise ValueError(f"teks terlalu sedikit ({len(text.strip())} karakter; kemungkinan scan)")
    words = re.findall(r"[a-zA-Z]+", text.lower())
    ratio = sum(w in ID_WORDS for w in words) / max(1, len(words))
    if ratio < 0.06:
        raise ValueError(f"bukan bahasa Indonesia (rasio {ratio:.3f})")
    low = text.lower()
    if not re.search(r"metod|methodolog", low):
        raise ValueError("tidak ada bagian metode")
    if not re.search(r"kesimpulan|simpulan|penutup|conclusion", low):
        raise ValueError("tidak ada bagian kesimpulan")
    saran = bool(re.search(r"saran|penelitian selanjutnya|penelitian (lanjutan|mendatang)|keterbatasan", low))
    return n, len(text), saran


def slug(s, k):
    s = re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
    return s[:k].rstrip("_")


COLS = ["no", "file", "judul", "penulis", "tahun", "jurnal", "doi", "url_halaman", "url_pdf",
        "lisensi", "halaman", "karakter", "ada_saran_keterbatasan", "sitasi", "openalex_id", "sha1"]
REJ_COLS = ["judul", "jurnal", "url_pdf", "alasan", "openalex_id"]


def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    # --- data yang sudah ada (run sebelumnya): jangan diunduh ulang, jangan duplikat ---
    old = [r for r in read_csv(HERE / "daftar_jurnal.csv") if (PDF_DIR / r["file"]).exists()]
    old_rej = read_csv(HERE / "ditolak.csv")
    known_ids = {r.get("openalex_id") for r in old + old_rej if r.get("openalex_id")}
    bad_urls = {r.get("url_pdf") for r in old_rej}
    hashes = {r["sha1"] for r in old}
    titles = {slug(r["judul"], 80) for r in old}
    per_j = {}
    for r in old:
        per_j[r["jurnal"].lower()] = per_j.get(r["jurnal"].lower(), 0) + 1
    n_sent = sum(bool(SENTIMEN.search(r["judul"])) for r in old)
    start_no = max([int(r["no"]) for r in old] + [0])
    print(f"{len(old)} PDF sudah ada; mencari {TAMBAH} PDF baru.")

    cands, seen = [], set(known_ids)
    for q in QUERIES:
        for page in range(1, PAGES + 1):
            try:
                res = openalex(q, page)
            except Exception as e:
                print("OpenAlex gagal untuk", q, page, "-", e)
                break
            for w in res:
                loc = w.get("best_oa_location") or {}
                title = (w.get("title") or "").strip()
                if not loc.get("pdf_url") or not title or w["id"] in seen or loc["pdf_url"] in bad_urls:
                    continue
                if not INCLUDE.search(title) or EXCLUDE.search(title):
                    continue
                seen.add(w["id"])
                src = (loc.get("source") or (w.get("primary_location") or {}).get("source") or {})
                cands.append({
                    "judul": title, "tahun": w.get("publication_year"),
                    "penulis": "; ".join(a["author"]["display_name"] for a in w.get("authorships", [])),
                    "jurnal": src.get("display_name") or "", "doi": w.get("doi") or "",
                    "url_halaman": loc.get("landing_page_url") or "", "url_pdf": loc["pdf_url"],
                    "lisensi": loc.get("license") or "", "sitasi": w.get("cited_by_count", 0),
                    "openalex_id": w["id"]})
            time.sleep(0.3)
            if len(res) < 50:
                break
    cands.sort(key=lambda c: -c["sitasi"])
    print(len(cands), "kandidat baru dari OpenAlex")

    new, rejected = [], []
    for c in cands:
        if len(new) >= TAMBAH:
            break
        j = c["jurnal"].lower()
        tkey = slug(c["judul"], 80)
        if per_j.get(j, 0) >= MAX_PER_JOURNAL or tkey in titles:
            continue
        is_sent = bool(SENTIMEN.search(c["judul"]))
        if is_sent and n_sent >= MAX_SENTIMEN:
            continue
        try:
            data, final = fetch_pdf(c["url_pdf"])
            h = hashlib.sha1(data).hexdigest()
            if h in hashes:
                raise ValueError("duplikat")
            pages, chars, saran = check_pdf(data)
        except Exception as e:
            rejected.append({**c, "alasan": str(e)[:150]})
            print("  ditolak:", c["judul"][:70], "-", str(e)[:80])
            continue
        no = start_no + len(new) + 1
        first = slug((c["penulis"].split(";")[0].split() or ["anon"])[-1], 12)
        fname = f"{no:03d}_{first}_{c['tahun']}_{slug(c['judul'], 30)}.pdf"
        (PDF_DIR / fname).write_bytes(data)
        hashes.add(h); titles.add(tkey); per_j[j] = per_j.get(j, 0) + 1; n_sent += is_sent
        new.append({"no": no, "file": fname, **c, "url_pdf": final, "halaman": pages,
                    "karakter": chars, "ada_saran_keterbatasan": "ya" if saran else "tidak", "sha1": h})
        print(f"[{no:03d}] OK {pages} hlm  {c['judul'][:70]}")
        time.sleep(0.5)

    allrows = old + new
    with open(HERE / "daftar_jurnal.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore"); wr.writeheader(); wr.writerows(allrows)
    with open(HERE / "ditolak.csv", "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=REJ_COLS, extrasaction="ignore")
        wr.writeheader(); wr.writerows(old_rej + rejected)
    with zipfile.ZipFile(HERE / "jurnal_pdf.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for r in allrows:
            z.write(PDF_DIR / r["file"], "pdf/" + r["file"])
        z.write(HERE / "daftar_jurnal.csv", "daftar_jurnal.csv")
    print(f"\nSelesai: {len(new)} PDF baru lolos, {len(rejected)} ditolak. Total sekarang {len(allrows)} PDF.")
    print("Zip:", HERE / "jurnal_pdf.zip")
    if len(new) < TAMBAH:
        print(f"PERINGATAN: baru {len(new)} dari {TAMBAH} PDF baru yang lolos.")
        sys.exit(2)


if __name__ == "__main__":
    main()
