#!/usr/bin/env python
# coding: utf-8

# *****Imports and Configurations*****
# 
# Arabic version of `CurriculumRAG.ipynb`: same pipeline, same chunking, BM25, hybrid search, chunk size sweep and LLM step.
# The only differences are the ones Arabic needs:
# * the books are OCR'd with **AIN** (`MBZUAI/AIN`) on Kaggle, and every number is then taken from EasyOCR's English model ("AIN + digits", see the OCR section),
# * an Arabic tokenizer for BM25 (normalisation, stop words, light prefix/suffix stripping),
# * a multilingual embedding model (`BAAI/bge-m3`) instead of the English-only `all-MiniLM-L6-v2`,
# * the 29 test questions are the English ones translated to Arabic (Egyptian dialect, the way students ask), with the page numbers of the Arabic books,
# * the vector store goes to `chroma_db_ar/` (ignored by git) so the English `chroma_db/` is not touched.
#
# One addition the English notebook does not have: a **reranker** (`BAAI/bge-reranker-v2-m3`) that reorders hybrid search's top 10 chunks
# (`method="rerank"`). It is the setup the tutor uses: on the 29 questions it lifted the first-place hits clearly over hybrid search alone,
# and reordering the top 10 scored the same as the top 30 in about a third of the time.


import json
import os
import re
import unicodedata
from pathlib import Path
import numpy as np
import pypdfium2 as pdfium
import torch
import chromadb
from chromadb.utils import embedding_functions

PDF_DIR = Path(__file__).resolve().parents[1] / "Math Curriculum"
OCR_CACHE = PDF_DIR.parent / "ocr_cache_ar"
AIN_DIR = OCR_CACHE / "ain"                     # AIN output from Kaggle
EASY_DIR = OCR_CACHE / "easyocr_stock_digits"   # EasyOCR (Arabic words, English-model digits)
CACHE_DIR = OCR_CACHE / "ain_digits"            # what this notebook reads: AIN's words + EasyOCR's numbers
DB_PATH = str(PDF_DIR.parent / "chroma_db_ar")

PDF_PATHS = sorted(PDF_DIR.glob("Math_Ar_*.pdf"))

for p in PDF_PATHS:
    print(p.name)
print(len(PDF_PATHS), "PDFs found")


# *****OCR*****
# 
# AIN is a 7B vision-language model, too big for a 6 GB laptop GPU, so the OCR runs on Kaggle (2× T4) and this notebook only reads its output.
# 
# **To OCR the books again from the beginning** (new books, or a new model), use [`ai/arabic/kaggle_ain_ocr.ipynb`](arabic/kaggle_ain_ocr.ipynb):
# 1. Kaggle → Create → New Notebook → File → Import Notebook → `ai/arabic/kaggle_ain_ocr.ipynb`.
# 2. Add Input → a Kaggle dataset holding the Arabic PDFs (`Math_Ar_prim4_t1.pdf`, `Math_Ar_prim5_t1.pdf`, `Math_Ar_Primary6_T1.pdf`).
# 3. Settings → Accelerator **GPU T4 x2**, Internet **on**.
# 4. **Save Version → Save & Run All** (not the interactive session: Kaggle stops it after 40 minutes without edits). About 45–55 s per page, roughly 5.5 hours for the three books.
# 5. From the version's Output tab download `ain_<book>.json` and save it as `ocr_cache_ar/ain/<book>.json`.
# 
# The cache format is the same as the English `ocr_cache/`: a list of `[page_number, text]`.
#
# **Why "+ digits".** The books print Western digits (1,786; 6,124,030,420). AIN reads the Arabic text well but often gets these numbers
# wrong, and EasyOCR's English model reads them well. So the numbers are re-read:
# 1. `easyocr_digits_book()` runs EasyOCR (small, fine on a laptop GPU or the CPU): its Arabic model reads every text box, and every box that
#    holds only a number is read again by its English model, whose reading replaces the Arabic one when it is more confident.
#    Output: `ocr_cache_ar/easyocr_stock_digits/<book>.json`.
# 2. `merge_digits()` lines up the numbers of AIN's page with the numbers of EasyOCR's page and swaps AIN's numbers for EasyOCR's.
#    The words stay AIN's. Output: `ocr_cache_ar/ain_digits/<book>.json`.
#
# `load_book()` runs whichever of the two steps is missing, so with only the Kaggle output in `ocr_cache_ar/ain/` everything else is built here.


_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u06D6-\u06ED]")
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "0123456789" * 2)
_PUNCT = str.maketrans({"٫": ".", "٬": ",", "،": ",", "؟": "?", "؛": ";", "٪": "%"})

def clean_ar(text):
    # unicode form, Western digits, no diacritics or tatweel, single spaces
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_DIGITS).translate(_PUNCT)
    text = _DIACRITICS.sub("", text).replace("ـ", "")
    return re.sub(r"\s+", " ", text).strip()

NUMLIKE = re.compile(r"^[\d\s.,:;+\-−×xX÷=/()%<>\[\]{}*|'\"]+$")
INDIC = re.compile(r"[٠-٩۰-۹]")

def easyocr_digits_book(pdf_path, dpi=200):
    # EasyOCR with numbers re-read by the English model -> ocr_cache_ar/easyocr_stock_digits/<book>.json
    import cv2
    import easyocr
    from easyocr.utils import get_paragraph
    gpu = torch.cuda.is_available()
    rd_ar = easyocr.Reader(["ar", "en"], gpu=gpu, verbose=False)
    rd_en = easyocr.Reader(["en"], gpu=gpu, detector=False, verbose=False)
    pdf = pdfium.PdfDocument(str(pdf_path))
    rows = []
    for p in range(1, len(pdf) + 1):
        native = pdf[p - 1].get_textpage().get_text_range().strip()
        if len(native) > 100:  # page with a real text layer: no OCR needed
            rows.append([p, clean_ar(native)])
            continue
        img = np.array(pdf[p - 1].render(scale=dpi / 72).to_pil().convert("RGB"))
        grey = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hl, fl = rd_ar.detect(img)
        hl, fl = hl[0], fl[0]
        key = lambda b: tuple(int(round(float(c))) for pt in b for c in pt)
        en = {key(b): (t, c) for b, t, c in rd_en.recognize(grey, hl, fl, detail=1, paragraph=False)}
        items = []
        for b, t, c in rd_ar.recognize(grey, hl, fl, detail=1, paragraph=False):
            et, ec = en.get(key(b), ("", 0.0))
            # only a pure Western-digit box, only when the English model is more confident and finds the same digit groups
            if t and NUMLIKE.match(t) and re.search(r"\d", t) and not INDIC.search(t):
                a, e = re.findall(r"\d+", t), re.findall(r"\d+", et)
                if e and len(a) == len(e) and ec > c:
                    nums = iter(e)
                    t = re.sub(r"\d+", lambda m: next(nums), t)
            items.append([b, t, c])
        text = " ".join(t for _, t in get_paragraph(items, mode="rtl")) if items else ""
        rows.append([p, clean_ar(text)])
        print(f"\r{pdf_path.stem}: EasyOCR page {p}/{len(pdf)}", end="")
    print()
    EASY_DIR.mkdir(parents=True, exist_ok=True)
    (EASY_DIR / f"{pdf_path.stem}.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")

_NUM = re.compile(r"[0-9٠-٩]+(?:[.,٫٬][0-9٠-٩]+)*")
_NUM_TR = str.maketrans("٠١٢٣٤٥٦٧٨٩٫٬", "0123456789.,")

def merge_digits(ain, easy):
    # AIN's words, EasyOCR's numbers: align the two pages' number sequences, swap AIN's numbers for EasyOCR's,
    # insert numbers only EasyOCR saw after the previous aligned number, drop numbers only AIN saw
    from difflib import SequenceMatcher
    a_nums = list(_NUM.finditer(ain))
    e_nums = [m.group() for m in _NUM.finditer(easy)]
    value = lambda x: x.translate(_NUM_TR).replace(",", "")
    repl, inserts = {}, {}
    for op, i1, i2, j1, j2 in SequenceMatcher(None, [value(m.group()) for m in a_nums],
                                              [value(x) for x in e_nums], autojunk=False).get_opcodes():
        for k in range(i1, i2):
            repl[k] = e_nums[j1 + k - i1] if j1 + k - i1 < j2 else ""
        if j2 - j1 > i2 - i1:
            inserts.setdefault(i2 - 1, []).extend(e_nums[j1 + i2 - i1:j2])
    if not a_nums:
        return ain.rstrip() + "\n" + " ".join(inserts[-1]) if -1 in inserts else ain
    out, pos = [], 0
    for i, m in enumerate(a_nums):
        out.append(ain[pos:m.start()])
        if i == 0 and -1 in inserts:
            out.append(" ".join(inserts[-1]) + " ")
        out.append(repl.get(i, m.group()))
        if i in inserts:
            out.append(" " + " ".join(inserts[i]))
        pos = m.end()
    out.append(ain[pos:])
    return "".join(out)

def build_ain_digits(pdf_path):
    ain_file, easy_file = AIN_DIR / f"{pdf_path.stem}.json", EASY_DIR / f"{pdf_path.stem}.json"
    if not ain_file.exists():
        raise FileNotFoundError(
            f"{ain_file} is missing: run ai/arabic/kaggle_ain_ocr.ipynb on Kaggle (see above) "
            f"and save its ain_{pdf_path.stem}.json here as {ain_file.name}")
    if not easy_file.exists():
        easyocr_digits_book(pdf_path)
    easy = {p: t for p, t in json.loads(easy_file.read_text(encoding="utf-8"))}
    rows = [[p, merge_digits(t, easy.get(p, ""))] for p, t in json.loads(ain_file.read_text(encoding="utf-8"))]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / f"{pdf_path.stem}.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")

def load_book(pdf_path):
    cache = CACHE_DIR / f"{pdf_path.stem}.json"
    if not cache.exists():
        build_ain_digits(pdf_path)
    pages = json.loads(cache.read_text(encoding="utf-8"))
    total = len(pdfium.PdfDocument(str(pdf_path)))
    if len(pages) != total:
        print(f"warning: {cache.name} has {len(pages)} pages, the PDF has {total}")
    return [(page_no, clean_ar(text)) for page_no, text in pages]

books = {p.stem: load_book(p) for p in PDF_PATHS}

for name, pages in books.items():
    print(name, len(pages), sum(len(t) for _, t in pages))


# *****Chunking*****


def grade_of(name):
    m = re.search(r"prim(?:ary)?(\d)|P(\d)", name, re.IGNORECASE)
    return int(next(g for g in m.groups() if g)) if m else None

def chunk_book(name, pages, size=150, overlap=30):
    out = []
    step = size - overlap
    for page_no, text in pages:
        words = text.split()
        for i in range(0, max(len(words), 1), step):
            piece = " ".join(words[i:i + size])
            if piece.strip():
                out.append({"source": name, "grade": grade_of(name), "page": page_no, "text": piece})
    return out

def chunk_all(books, size=150, overlap=30):
    chunks = []
    for name, pages in books.items():
        chunks.extend(chunk_book(name, pages, size, overlap))
    return chunks

chunks = chunk_all(books)
print(len(chunks))
for name in books:
    print(name, grade_of(name), sum(c["source"] == name for c in chunks))


# *****BM25 (keyword retrieval)*****
# 
# Same BM25 as the English notebook. The tokenizer is the Arabic part: letters that OCR and people write in several ways are unified (أ/إ/آ → ا, ى → ي, ة → ه), common question words and dialect words are dropped, and a light stemmer strips prefixes like ال / وال / بال and suffixes like ات / ين / ها so "الكسور" and "كسور" match.


import math
from collections import Counter

def normalize_ar(text):
    text = clean_ar(text).lower()
    text = re.sub("[إأآٱ]", "ا", text)
    return text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")

STOPWORDS = set(normalize_ar(
    "في من على الى عن ما ماذا كيف هل هو هي هذا هذه ذلك تلك الذي التي الذين او ثم كان كانت ان "
    "مع كل بعد قبل بين عند اذا لكن حتى ايه ازاي يعني لو انا انت احنا انتم هم نحن ده دي دا اللي "
    "فيه فيها له لها لهم به بها منه منها عنه كم اي لماذا متى اين يمكن يمكنني يجب"
).split()) | set(
    "a an the and or of to in on for is are was be by with how do i what which does "
    "this that it as at from between my me can you your".split()
)

PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")
SUFFIXES = ("ات", "ان", "ون", "ين", "ها", "هم", "ه", "ي")

def stem(w):
    # very light prefix/suffix stripping so "الكسور"/"كسور" and "العوامل"/"عوامل" match
    if w[0].isdigit():
        return w
    if "a" <= w[0] <= "z":  # English words in the books: same stemmer as the English notebook
        for suf in ("ization", "ations", "ation", "ing", "ies", "es", "s"):
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                return w[: -len(suf)] + ("y" if suf == "ies" else "")
        return w
    for p in PREFIXES:
        if w.startswith(p) and len(w) - len(p) >= 3:
            w = w[len(p):]
            break
    else:
        if w.startswith("و") and len(w) >= 5:
            w = w[1:]
    for s in SUFFIXES:
        if w.endswith(s) and len(w) - len(s) >= 3:
            return w[: -len(s)]
    return w

def tokenize(text):
    # Arabic words, English words and numbers (numbers matter on maths pages)
    return [stem(w) for w in re.findall(r"[a-z]+|[0-9]+(?:\.[0-9]+)?|[ء-ي]+", normalize_ar(text)) if w not in STOPWORDS]

class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        toks = [tokenize(d) for d in docs]
        self.tf = [Counter(t) for t in toks]
        self.len = np.array([len(t) for t in toks], dtype=float)
        self.avg = self.len.mean()
        df = Counter(w for t in toks for w in set(t))
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def scores(self, query):
        s = np.zeros(len(self.tf))
        norm = self.k1 * (1 - self.b + self.b * self.len / self.avg)
        for w in tokenize(query):
            if w in self.idf:
                f = np.array([tf.get(w, 0) for tf in self.tf], dtype=float)
                s += self.idf[w] * f * (self.k1 + 1) / (f + norm)
        return s

print(tokenize("إزاي أحسب محيط المستطيل والكسور العشرية؟ ٣٫٥"))


# *****Embeddings and Chroma*****
# 
# `all-MiniLM-L6-v2` only knows English, so the Arabic notebook uses `BAAI/bge-m3`, a multilingual model that handles Arabic well (about 2.3 GB, downloaded once from Hugging Face). It runs on the GPU if PyTorch sees one, otherwise on the CPU (slower, a few minutes per collection).


client = chromadb.PersistentClient(path=DB_PATH)
embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="BAAI/bge-m3", device="cuda" if torch.cuda.is_available() else "cpu")

# chunks and BM25 index per collection name, kept in memory next to the Chroma collection
SPARSE = {}

def build_collection(name, size=150, overlap=30):
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(
        name=name,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )
    items = chunk_all(books, size, overlap)
    for start in range(0, len(items), 500):
        batch = items[start:start + 500]
        col.add(
            ids=[f"{c['source']}_p{c['page']}_{start + j}" for j, c in enumerate(batch)],
            documents=[c["text"] for c in batch],
            metadatas=[{"source": c["source"], "grade": c["grade"] or 0, "page": c["page"]} for c in batch],
        )
    SPARSE[name] = (items, BM25([c["text"] for c in items]))
    return col

collection = build_collection("math_curriculum_ar")
print(collection.count())


# *****Search with a grade filter*****


def dense_ranking(q, col, n, grade=None):
    r = col.query(query_texts=[q], n_results=n, where={"grade": grade} if grade else None)
    return [int(i.rsplit("_", 1)[1]) for i in r["ids"][0]], [1 - d for d in r["distances"][0]]

def bm25_ranking(q, col, n, grade=None):
    items, bm = SPARSE[col.name]
    s = bm.scores(q)
    order = [i for i in np.argsort(-s) if grade is None or items[i]["grade"] == grade][:n]
    return order, [float(s[i]) for i in order]

def rrf(*rankings, k=60):
    fused = Counter()
    for ranking in rankings:
        for pos, i in enumerate(ranking):
            fused[i] += 1 / (k + pos + 1)
    return fused.most_common()

RERANK_TOP = 10  # the reranker reorders hybrid search's top 10 chunks
_reranker = None

def rerank_scores(q, texts):
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=512,
                                 device="cuda" if torch.cuda.is_available() else "cpu")
    return _reranker.predict([(q, t) for t in texts], batch_size=8, show_progress_bar=False)

def search(q, col=None, k=4, grade=None, show=True, method="hybrid", candidates=50):
    """method: "dense" (embeddings only), "bm25" (keywords only), "hybrid" (RRF of both)
    or "rerank" (hybrid, then the reranker reorders the top RERANK_TOP chunks)."""
    col = col or collection
    items, _ = SPARSE[col.name]
    if method == "dense":
        ids, scores = dense_ranking(q, col, k, grade)
    elif method == "bm25":
        ids, scores = bm25_ranking(q, col, k, grade)
    elif method == "hybrid":
        d, _ = dense_ranking(q, col, candidates, grade)
        b, _ = bm25_ranking(q, col, candidates, grade)
        fused = rrf(d, b)[:k]
        ids, scores = [i for i, _ in fused], [s for _, s in fused]
    elif method == "rerank":
        d, _ = dense_ranking(q, col, candidates, grade)
        b, _ = bm25_ranking(q, col, candidates, grade)
        fused = [i for i, _ in rrf(d, b)]
        top = fused[:RERANK_TOP]
        sc = rerank_scores(q, [items[i]["text"] for i in top])
        order = np.argsort(-np.asarray(sc))
        ids = ([top[j] for j in order] + fused[RERANK_TOP:])[:k]
        scores = ([float(sc[j]) for j in order] + [0.0] * len(fused))[:len(ids)]
    else:
        raise ValueError(method)
    hits = [(items[i]["source"], items[i]["page"], s, items[i]["text"]) for i, s in zip(ids, scores)]
    if show:
        for source, page, score, doc in hits:
            print(f"{source}  page {page}  {method} score {score:.3f}")
            print(doc[:300], "\n")
    return hits

search("يعني إيه النموذج الشريطي؟", method="dense")  # What is a bar model?
search("يعني إيه النموذج الشريطي؟", grade=4)
search("يعني إيه النموذج الشريطي؟", grade=4, method="rerank")


# *****Test set*****
# 
# The 29 questions of the English notebook, translated to Arabic in the Egyptian dialect students use (the English original is in the comment).
# The Arabic books are page-by-page translations of the English ones: grade 4 and grade 6 have the same page numbers, grade 5 is one page later (the Arabic book has one extra page at the front).


test_set = [
    ("إزاي أحل مسألة مستعمرة النمل باستخدام النموذج الشريطي؟", "Math_Ar_prim4_t1", [40]),  # How do I solve the ants colony problem with a bar model?
    ("إزاي أقرب عدد لأقرب عشرة آلاف؟", "Math_Ar_prim4_t1", [28, 29, 30]),  # How do I round a number to the nearest ten thousand?
    ("يعني إيه خاصية الإبدال في الضرب؟", "Math_Ar_prim4_t1", [85, 86]),  # What is the commutative property of multiplication?
    ("إزاي أحسب محيط المستطيل؟", "Math_Ar_prim4_t1", [67, 68, 69]),  # How do I find the perimeter of a rectangle?
    ("إيه الفرق بين العدد الأولي والعدد متعدد العوامل؟", "Math_Ar_prim4_t1", [96, 97, 98]),  # What is the difference between prime and composite numbers?
    ("إزاي ألاقي العامل المشترك الأكبر لعددين؟", "Math_Ar_prim4_t1", [99, 100]),  # How do I find the greatest common factor of two numbers?
    ("إزاي أحسب الوقت المنقضي؟", "Math_Ar_prim4_t1", [58, 59]),  # How do I calculate elapsed time?
    ("إزاي أستخدم خوارزمية القسمة المعيارية؟", "Math_Ar_prim4_t1", [127, 128, 129]),  # How do I use the standard division algorithm?
    ("أنهي درس بيشرح خوارزمية الضرب بالتجزئة؟", "Math_Ar_prim4_t1", [112, 113, 114]),  # Which lesson covers the partial products algorithm?
    ("إزاي أحول بين وحدات قياس السعة؟", "Math_Ar_prim4_t1", [53, 54, 55]),  # How do I convert between units of capacity?
    ("كام وقت عدى من 3:15 لحد 5:40؟", "Math_Ar_prim4_t1", [58, 59]),  # How much time passed between 3:15 and 5:40?

    ("إزاي أحلل عدد لعوامله الأولية؟", "Math_Ar_prim5_t1", [60, 61]),  # How do I find the prime factorization of a number?
    ("إزاي ألاقي المضاعف المشترك الأصغر؟", "Math_Ar_prim5_t1", [68, 70]),  # How do I find the least common multiple?
    ("إزاي أضرب كسر عشري في قوى العدد 10؟", "Math_Ar_prim5_t1", [101, 102, 103]),  # How do I multiply a decimal by a power of ten?
    ("إزاي أستخدم نموذج المساحة في الضرب؟", "Math_Ar_prim5_t1", [74, 75, 76]),  # How do I use the area model to multiply?
    ("إزاي أمثل جمع الكسور العشرية بالنماذج؟", "Math_Ar_prim5_t1", [31, 32, 33]),  # How do I model decimal addition?
    ("إزاي أقسم كسر عشري على كسر عشري؟", "Math_Ar_prim5_t1", [127, 128]),  # How do I divide decimals by decimals?
    ("الأقواس بتغير قيمة التعبير العددي إزاي؟", "Math_Ar_prim5_t1", [132, 133, 134]),  # How do parentheses change the value of a numerical expression?

    ("إزاي أكتب تعبير جبري؟", "Math_Ar_Primary6_T1", [52, 53, 54]),  # How do I write algebraic expressions?
    ("إيه هي قواعد قابلية القسمة؟", "Math_Ar_Primary6_T1", [10, 11]),  # What are the divisibility rules?
    ("يعني إيه القيمة المطلقة؟", "Math_Ar_Primary6_T1", [37, 38, 39]),  # What does absolute value mean?
    ("إزاي أجيب الوسيط والمنوال والقيم المتطرفة؟", "Math_Ar_Primary6_T1", [114, 115, 116]),  # How do I find the median, mode, and outliers?
    ("إزاي ألاقي القيمة اللي في النص في مجموعة بيانات؟", "Math_Ar_Primary6_T1", [114, 115, 116]),  # How do I find the middle value of a data set?
    ("إزاي أرسم مدرج تكراري؟", "Math_Ar_Primary6_T1", [94, 95, 96, 97, 98]),  # How do I draw a histogram?
    ("إزاي أحل المتباينات؟", "Math_Ar_Primary6_T1", [70, 73, 74, 75]),  # How do I solve inequalities?
    ("إيه الفرق بين المتغير التابع والمتغير المستقل؟", "Math_Ar_Primary6_T1", [78, 80]),  # What is the difference between dependent and independent variables?
    ("إزاي أقرا مخطط الصندوق؟", "Math_Ar_Primary6_T1", [101, 102]),  # How do I read a box plot?
    ("إزاي أوجد قيمة تعبير جبري؟", "Math_Ar_Primary6_T1", [59, 60]),  # How do I evaluate an algebraic expression?
    ("يعني إيه الأس؟", "Math_Ar_Primary6_T1", [56, 57, 58]),  # What is an exponent?
]

print(len(test_set))


# *****Evaluation function (hit rate and MRR)*****


METHODS = ("dense", "bm25", "hybrid", "rerank")

def evaluate(col, k=4, filtered=False, verbose=False, method="hybrid"):
    hits, rr = 0, 0.0
    for q, source, pages_ok in test_set:
        grade = grade_of(source) if filtered else None
        got = [(s, p) for s, p, _, _ in search(q, col, k, grade, show=False, method=method)]
        rank = next((i + 1 for i, (s, p) in enumerate(got) if s == source and p in pages_ok), None)
        hits += rank is not None
        rr += 1 / rank if rank else 0
        if verbose:
            print(rank or "MISS", "|", q)
            if rank is None or rank > 2:
                print("   expected", source, pages_ok)
                print("   got     ", got)
    return hits / len(test_set), rr / len(test_set)


# *****Chunk size sweep*****


results = []
for size, overlap in [(100, 20), (150, 30), (250, 50), (400, 80)]:
    col = build_collection(f"sweep_{size}", size, overlap)
    for method in METHODS:
        for filtered in (False, True):
            hr, mrr = evaluate(col, filtered=filtered, method=method)
            results.append((size, method, filtered, hr, mrr))
            print(f"size {size:>3}  chunks {col.count():>4}  {method:<6}  filter {'on ' if filtered else 'off'}  hit@4 {hr:.2f}  MRR {mrr:.2f}")
    print()


# *****Final collection and Weak spots*****


collection = build_collection("final", 100, 20)
print(collection.count(), "chunks\n")

print(f"{'method':<8}{'filter':<8}{'hit@4':>7}{'MRR':>7}")
for method in METHODS:
    for filtered in (False, True):
        hr, mrr = evaluate(collection, filtered=filtered, method=method)
        print(f"{method:<8}{'on' if filtered else 'off':<8}{hr:>7.2f}{mrr:>7.2f}")

print("\nHybrid + reranker weak spots (grade filter on):")
evaluate(collection, filtered=True, verbose=True, method="rerank")


# *****Page-level retrieval for the LLM*****


page_lookup = {(name, p): t for name, pages in books.items() for p, t in pages}

def retrieve_pages(q, grade=None, n_pages=3, k=12, method="rerank"):
    seen, out = set(), []
    for source, page, score, _ in search(q, collection, k, grade, show=False, method=method):
        if (source, page) not in seen:
            seen.add((source, page))
            out.append({"source": source, "page": page, "score": score, "text": page_lookup[(source, page)]})
        if len(out) == n_pages:
            break
    return out

for r in retrieve_pages("إزاي أحسب الوقت المنقضي؟", grade=4):  # How do I calculate elapsed time?
    print(r["source"], r["page"], round(r["score"], 4), len(r["text"].split()), "words")


# *****Install SDK*****


import sys
import subprocess
subprocess.check_call([sys.executable, "-m", "pip", "install", "openai", "python-dotenv"])


# *****LLM setup (Gemini 3.5 Flash)*****


import os
from dotenv import load_dotenv, find_dotenv
from openai import OpenAI

load_dotenv(find_dotenv(usecwd=True))

gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
openrouter_key = os.environ.get("OPENROUTER_API_KEY", "").strip()

# Gemini 3.x models "think" before answering, and those hidden thinking tokens count
# against max_tokens. With a small budget (e.g. 800) the thinking used it all up and the
# visible answer came back truncated or empty. So: give a generous budget, keep
# reasoning low, and treat a cut-off / empty answer as a failure instead of returning it.
MAX_TOKENS = 4096

PROVIDERS = []
if gemini_key:
    PROVIDERS.append((
        "Gemini",
        OpenAI(base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
               api_key=gemini_key, timeout=60, max_retries=1),
        ["gemini-3.5-flash", "gemini-3.8-flash", "gemini-flash-latest"],
        {"reasoning_effort": "low"},
    ))
if openrouter_key:
    PROVIDERS.append((
        "OpenRouter",
        OpenAI(base_url="https://openrouter.ai/api/v1",
               api_key=openrouter_key, timeout=60, max_retries=1),
        ["meta-llama/llama-3.3-70b-instruct", "deepseek/deepseek-chat"],
        {},
    ))

def generate(system, user):
    if not PROVIDERS:
        raise RuntimeError("No API key found. Put GEMINI_API_KEY and/or OPENROUTER_API_KEY in Educagent/.env")
    errors = []
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for provider, client, models, extra in PROVIDERS:
        for m in models:
            try:
                r = client.chat.completions.create(model=m, max_tokens=MAX_TOKENS, messages=messages, **extra)
                choice = r.choices[0]
                text = (choice.message.content or "").strip()
                if not text:
                    raise ValueError(f"empty answer (finish_reason={choice.finish_reason})")
                if choice.finish_reason == "length":
                    raise ValueError("answer was cut off (finish_reason=length)")
                return text
            except Exception as e:
                errors.append(f"{provider} {m}: {e}")
    raise RuntimeError("Generation failed:\n" + "\n".join(errors))


# *****Test*****


SYSTEM = (
    "أنت معلم رياضيات لتلاميذ المرحلة الابتدائية في مصر. "
    "أجب فقط من صفحات الكتاب المدرسي المرفقة، بلغة عربية بسيطة تناسب صف التلميذ. "
    "اذكر الصفحات التي استخدمتها هكذا (ص 40). "
    "الصفحات مستخرجة بالتعرف الضوئي على الحروف وقد تحتوي على أخطاء صغيرة، فصحح الأخطاء الواضحة دون الإشارة إليها. "
    "إذا لم تحتوِ الصفحات على الإجابة فقل ذلك بدلًا من التخمين."
)

def ask(question, grade=None, n_pages=3, show_sources=True):
    try:
        pages = retrieve_pages(question, grade, n_pages)
        context = "\n\n".join(f"[{p['source']} ص{p['page']}]\n{p['text']}" for p in pages)
    except Exception as e:
        context = f"(Note: Retrieval skipped: {e})"
        pages = []
    user = f"صف التلميذ: {grade or 'غير معروف'}\n\nصفحات الكتاب:\n{context}\n\nالسؤال: {question}"
    if show_sources and pages:
        print("Retrieved:", [(p["source"], p["page"], round(p["score"], 4)) for p in pages], "\n")
    answer = generate(SYSTEM, user)
    print(answer)
    return answer


question = "إزاي أحل مسألة مستعمرة النمل باستخدام النموذج الشريطي؟"  # How do I solve the ants colony problem with a bar model?
grade = 4

ask(question, grade)

