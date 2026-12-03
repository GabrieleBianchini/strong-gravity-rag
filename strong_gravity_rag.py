# Master in Data Analytics - University of Roma Tre (Italy)
# Course: Semantic Search and RAG architectures - final project
# StrongGravityBot, by Gabriele Bianchini
#
# Usage:
#   python strong_gravity_rag.py ingest              # build the Chroma index (once)
#   python strong_gravity_rag.py prune               # drop noise chunks from an existing index
#   python strong_gravity_rag.py chat                # interactive chat
#   python strong_gravity_rag.py ask "question"      # single question
#   add --verbose to print the retrieved chunks, the prompt and the final check

import os
import re
import json
import time
import logging
import argparse
from collections import Counter

import pandas as pd
from pypdf import PdfReader
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb
import ollama

# pypdf warns about figures it cannot decode; the text is extracted anyway
logging.getLogger("pypdf").setLevel(logging.ERROR)

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
PAPERS_DIR = os.path.join(ROOT, "papers")
DATA_DIR = os.path.join(ROOT, "data")
RESULTS_DIR = os.path.join(ROOT, "results")
CHROMA_DIR = os.path.join(ROOT, "chroma_db")
METADATA_CSV = os.path.join(DATA_DIR, "metadata.csv")
CALIBRATION_JSON = os.path.join(RESULTS_DIR, "calibration.json")

load_dotenv(os.path.join(ROOT, ".env"))
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "qwen3-embedding:0.6b")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")

COLLECTION = "strong_gravity"
CHUNK_SIZE = 1000          # characters per chunk
CHUNK_OVERLAP = 200        # characters shared by consecutive chunks
TOP_K = 5                  # chunks passed to the LLM
MAX_PER_PDF = 2            # max chunks from the same PDF (calibrated by evaluate.py: 2, 3 or 5)
N_CANDIDATES = 30          # chunks fetched from Chroma before applying the cap
EMBED_BATCH = 32
NUM_CTX = 8192             # LLM context window in tokens (Ollama's default is smaller and truncates silently)

# Default values; evaluate.py calibrates them on the tuning split and writes
# results/calibration.json, which is read at start-up if it exists.
SIM_THRESHOLD = 0.30       # initial check: below this, no LLM call
TEMPERATURE = 0.0
MAX_CHECK_ROUNDS = 2       # final check: one retry with a larger context

# Qwen3-Embedding is asymmetric: queries get a task instruction, documents do not.
QUERY_INSTRUCTION = ("Instruct: Given a question about black holes, compact objects "
                     "or gravitation, retrieve passages of scientific papers that answer it\nQuery: ")

REFUSAL = "I don't know based on the provided documents."

client = ollama.Client(host=OLLAMA_URL)


def load_calibration():
    global SIM_THRESHOLD, TEMPERATURE, MAX_PER_PDF
    if os.path.exists(CALIBRATION_JSON):
        with open(CALIBRATION_JSON, encoding="utf-8") as f:
            cal = json.load(f)
        SIM_THRESHOLD = cal.get("sim_threshold", SIM_THRESHOLD)
        TEMPERATURE = cal.get("temperature", TEMPERATURE)
        MAX_PER_PDF = cal.get("max_per_pdf", MAX_PER_PDF)


# ----------------------------------------------------------------------------
# 1. Ingestion: PDF -> clean text -> chunks
# ----------------------------------------------------------------------------
LIGATURES = {"\ufb01": "fi", "\ufb00": "ff", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl"}

# Lines of the author/affiliation block. They are removed from the searchable text;
# title and authors come from data/metadata.csv instead.
AFFILIATION = re.compile(
    r"@|e-?mail|Universit|Department|Dipartimento|Departamento|Institut|Istituto|INFN|INAF|"
    r"Observator|Osservatorio|Laborator|Faculty|School of|Center for|Centre for|"
    r"Received \d|PACS|Keywords|https?://",
    re.IGNORECASE)
# Author line on page 1: two to four capitalised words followed by affiliation marks
NAME_WITH_MARK = re.compile(r"^([A-Z][\w\.\-'´`¨]+\s?){2,4}\s*,?\s*(\d[\d,\s]*|[∗\*†‡§])")
# Reference-list entries: journal + volume + page, or arXiv ids. In-text author-year
# citations such as "(Doeleman et al. 2012)" are normal text and are NOT counted.
CITATION = re.compile(
    r"(?:Phys\.|ApJ|MNRAS|A&A|Nature|Science|JHEP|JCAP|Class\.|Grav\.|Astrophys|Rev\.|Lett\.|Nucl\.|Mon\. Not)"
    r"[^\n]{0,40}?\d{1,4}\)?[,:]\s?[A-Z]?\d{1,6}|arXiv:\s?\d{4}\.\d{4,5}|(?:gr-qc|astro-ph|hep-th)/\d{7}")
AUTHOR_LIST = re.compile(r"[A-Z][a-z]+ [A-Z][a-z\-]+\d")
REF_ENTRY = re.compile(r"\[\d{1,3}\]\s+[A-Z][a-z]?\.\s?[A-Z]")   # "[54] K. Boshkayev"
YEAR_COMMA = re.compile(r"\((19|20)\d\d\),")                    # "(2024), 2307.15003"
NUM_TOKEN = re.compile(r"^[\d\.\-−,+()×eE^]+$")                # numbers of figure axes and tables


def read_pdf(path):
    pages = []
    for page in PdfReader(path).pages:
        text = page.extract_text() or ""
        for k, v in LIGATURES.items():
            text = text.replace(k, v)
        pages.append(text)
    return pages


COUNTRY_END = re.compile(
    r"(Italy|Japan|Portugal|USA|U\.S\.A\.|France|Germany|Spain|United Kingdom|UK|China|India|Brazil|"
    r"Poland|Kazakhstan|Switzerland|Turkey|Netherlands|Canada|Greece|Israel|Korea|Australia)\.?\s*$")
AFFIL_INDEX = re.compile(r"^\d{1,2}[A-Z]")          # '7ICRANet, ...' (affiliation number + name)
PAGE_HEADER = re.compile(r"^([^\d\n]{5,80}?\d+)(\s|$)")    # 'Particle Creation by Black Holes 201 ...'


def clean_pages(pages, surnames=()):
    """Remove running headers/footers, the author/affiliation block and the reference list.
    surnames: author surnames from data/metadata.csv, removed from short lines of page 1."""
    def key(line):
        return re.sub(r"\d+", "#", line.strip().lower())

    lines_per_page = [[l for l in p.split("\n") if l.strip()] for p in pages]
    # running headers/footers: lines repeated on at least 30% of the pages, digits ignored
    # (30%, not 50%, because journals alternate headers on odd and even pages)
    counts = Counter(k for ls in lines_per_page for k in {key(l) for l in ls})
    repeated = {k for k, c in counts.items()
                if len(pages) >= 4 and c >= max(3, 0.3 * len(pages)) and len(k) > 8}

    # running header glued to the first line of the page: same prefix + page number
    first = [PAGE_HEADER.match(ls[0]) if ls else None for ls in lines_per_page]
    pref_counts = Counter(key(m.group(1)) for m in first if m)
    headers = {k for k, c in pref_counts.items() if c >= max(3, 0.3 * len(pages))}

    surname_re = (re.compile(r"\b(" + "|".join(map(re.escape, surnames)) + r")\b")
                  if surnames else None)
    cleaned = []
    for i, lines in enumerate(lines_per_page):
        # affiliation keywords are used only on page 1 and on author-list pages
        # (>= 30% affiliation lines); elsewhere 'Observatory' or 'Institute' is normal text
        n_aff = sum(bool(AFFILIATION.search(l)) for l in lines)
        affil_page = i == 0 or (lines and n_aff / len(lines) >= 0.3)
        keep = []
        for j, l in enumerate(lines):
            l = l.strip()
            if j == 0 and first[i] and key(first[i].group(1)) in headers:
                l = l[first[i].end():].strip()
            if not l or key(l) in repeated or "@" in l:
                continue
            if affil_page and AFFILIATION.search(l):
                continue
            if i == 0 and (NAME_WITH_MARK.match(l) or AFFIL_INDEX.match(l) or COUNTRY_END.search(l)
                           or (surname_re and len(l) < 80 and surname_re.search(l))):
                continue
            keep.append(l)
        cleaned.append("\n".join(keep))

    # reference list: cut from the last 'References' heading if it is in the final 40%
    full = "\n".join(cleaned)
    heads = [m.start() for m in re.finditer(r"\n\s*(References|REFERENCES|Bibliography)\s*\n", full)]
    cut_at = heads[-1] if heads and heads[-1] > 0.6 * len(full) else None
    out, pos = [], 0
    for text in cleaned:
        start, end = pos, pos + len(text)
        if cut_at is not None and start >= cut_at:
            text = ""
        elif cut_at is not None and end > cut_at:
            text = text[:cut_at - start]
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)   # words split at line end
        text = re.sub(r"[ \t]+", " ", text)
        out.append(text)
        pos = end + 1
    return out


def noise_reason(chunk):
    """Chunks that are reference lists, author lists or fragments."""
    n_cit = len(CITATION.findall(chunk))
    if n_cit >= 5 or (n_cit >= 2 and (len(REF_ENTRY.findall(chunk)) >= 2
                                      or len(YEAR_COMMA.findall(chunk)) >= 3)):
        return "bibliography"
    if len(AUTHOR_LIST.findall(chunk)) >= 8:
        return "author list"
    if chunk.count(". .") >= 10:
        return "table of contents"
    tokens = chunk.split()
    if tokens and sum(bool(NUM_TOKEN.match(t)) for t in tokens) / len(tokens) >= 0.35:
        return "figure/table numbers"
    if len(chunk) < 200:
        return "too short"
    return None


def build_chunks(verbose=False):
    meta = pd.read_csv(METADATA_CSV).fillna("")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""])
    chunks, dropped = [], Counter()
    for _, m in meta.iterrows():
        path = os.path.join(PAPERS_DIR, m["file"])
        if not os.path.exists(path):
            print(f"  missing PDF, skipped: {m['file']}")
            continue
        n_doc = 0
        surnames = [a.strip().split()[-1] for a in str(m["autori"]).split(",")
                    if a.strip() and "Collaboration" not in a]
        for p, text in enumerate(clean_pages(read_pdf(path), surnames), start=1):
            for c in splitter.split_text(text):
                reason = noise_reason(c)
                if reason:
                    dropped[reason] += 1
                    continue
                header = f"{m['titolo']} ({m['autori']}, {m['anno']})"
                chunks.append({
                    "id": f"{m['id']}_p{p}_{n_doc}",
                    "text": f"{header}\n{c.replace(chr(10), ' ')}",
                    "meta": {"pdf_id": m["id"], "page": p, "block": m["blocco"],
                             "title": m["titolo"], "authors": m["autori"], "year": str(m["anno"])}})
                n_doc += 1
        if verbose:
            print(f"  {m['id']}: {n_doc} chunks")
    return chunks, dropped


# ----------------------------------------------------------------------------
# 2. Embeddings and vector store (Chroma)
# ----------------------------------------------------------------------------
def embed(texts, query=False):
    if query:
        texts = [QUERY_INSTRUCTION + t for t in texts]
    out = []
    for i in range(0, len(texts), EMBED_BATCH):
        out += client.embed(model=EMBEDDING_MODEL, input=texts[i:i + EMBED_BATCH])["embeddings"]
    return out


def get_collection():
    db = chromadb.PersistentClient(path=CHROMA_DIR)
    return db.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def ingest(verbose=False):
    t0 = time.time()
    chunks, dropped = build_chunks(verbose)
    db = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        db.delete_collection(COLLECTION)      # rebuild from scratch
    except Exception:
        pass
    col = db.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    for i in range(0, len(chunks), 64):
        batch = chunks[i:i + 64]
        col.add(ids=[c["id"] for c in batch],
                documents=[c["text"] for c in batch],
                metadatas=[c["meta"] for c in batch],
                embeddings=embed([c["text"] for c in batch]))
        print(f"\r  indexed {min(i + 64, len(chunks))}/{len(chunks)} chunks", end="")
    print(f"\nIngestion done: {len(chunks)} chunks, dropped {dict(dropped)}, "
          f"{time.time() - t0:.0f} s")


def prune():
    """Apply the current noise rules to an existing index, without re-embedding."""
    col = get_collection()
    data = col.get(include=["documents"])
    drop = [i for i, d in zip(data["ids"], data["documents"])
            if noise_reason(d.split("\n", 1)[-1])]
    for i in range(0, len(drop), 500):
        col.delete(ids=drop[i:i + 500])
    print(f"Pruned {len(drop)} noise chunks; {col.count()} chunks left")


# ----------------------------------------------------------------------------
# 3. Retrieval with a per-PDF cap
# ----------------------------------------------------------------------------
def retrieve(question, k=TOP_K, max_per_pdf=None, col=None):
    max_per_pdf = max_per_pdf or MAX_PER_PDF
    col = col or get_collection()
    res = col.query(query_embeddings=embed([question], query=True),
                    n_results=max(N_CANDIDATES, 3 * k),
                    include=["documents", "metadatas", "distances"])
    picked, per_pdf = [], Counter()
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        if per_pdf[meta["pdf_id"]] >= max_per_pdf:
            continue
        per_pdf[meta["pdf_id"]] += 1
        picked.append({"text": doc, "meta": meta, "sim": 1 - dist})
        if len(picked) == k:
            break
    return picked


# ----------------------------------------------------------------------------
# 4. Generation and final check (Reason -> Act -> Observe)
# ----------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are StrongGravityBot, an assistant on black holes, compact objects and gravitation. "
    "You work only with the numbered context passages given by the user.")

ANSWER_TASK = (
    "Task: answer the question ONLY with information contained in the context passages. "
    "Answer in 2-3 sentences and cite the passages you use as [1], [2], ... "
    f"If the context does not contain the answer, reply exactly: \"{REFUSAL}\"")

CHECK_TASK = (
    "Task: you are checking an answer written by another system. Decide whether every factual "
    "statement in the ANSWER is supported by the context passages. Reply only with JSON: "
    "{\"supported\": true or false, \"unsupported\": \"the unsupported statement, or empty\"}")


def format_context(chunks):
    return "\n\n".join(f"[{i}] (source: {c['meta']['pdf_id']}, page {c['meta']['page']})\n{c['text']}"
                       for i, c in enumerate(chunks, start=1))


def llm(user_content, temperature, json_mode=False):
    # Same system prompt and the context first in both calls: the answer and the check
    # share the same prompt prefix, which Ollama can reuse instead of re-reading it.
    r = client.chat(model=LLM_MODEL,
                    messages=[{"role": "system", "content": SYSTEM_PROMPT},
                              {"role": "user", "content": user_content}],
                    format="json" if json_mode else None,
                    options={"temperature": temperature, "num_ctx": NUM_CTX})
    return r["message"]["content"].strip()


def generate(question, chunks, temperature):
    prompt = f"Context:\n{format_context(chunks)}\n\n{ANSWER_TASK}\n\nQuestion: {question}"
    return llm(prompt, temperature), prompt


def grounded(answer, chunks):
    """LLM as judge: is every statement of the answer supported by the context?"""
    raw = llm(f"Context:\n{format_context(chunks)}\n\n{CHECK_TASK}\n\nANSWER:\n{answer}",
              temperature=0, json_mode=True)
    try:
        out = json.loads(raw)
        return out.get("supported") in (True, "true", "True"), str(out.get("unsupported", ""))
    except (json.JSONDecodeError, AttributeError, TypeError):
        return False, "judge output not readable"


def is_refusal(answer):
    return "i don't know" in answer.lower() or "i do not know" in answer.lower()


def answer_question(question, verbose=False, temperature=None, col=None, final_check=True):
    """Full pipeline. Returns the answer, the chunks used and a trace of the steps.
    final_check=False skips the grounding check (used by evaluate.py for the ablation)."""
    temperature = TEMPERATURE if temperature is None else temperature
    log = print if verbose else (lambda *a, **kw: None)
    trace = []

    k, cap = TOP_K, MAX_PER_PDF
    chunks = retrieve(question, k, cap, col)
    best = chunks[0]["sim"] if chunks else 0.0
    log(f"\n[RETRIEVE] top-{k} chunks (max {cap} per PDF), best similarity {best:.3f}")
    for i, c in enumerate(chunks, 1):
        log(f"  [{i}] {c['sim']:.3f}  {c['meta']['pdf_id']} p.{c['meta']['page']}  "
            f"{c['text'].splitlines()[-1][:90]}...")

    # initial check: nothing similar enough -> do not call the LLM
    if best < SIM_THRESHOLD:
        log(f"[INITIAL CHECK] best similarity {best:.3f} < threshold {SIM_THRESHOLD:.3f}: refuse")
        trace.append("initial_check_failed")
        return {"answer": REFUSAL, "chunks": chunks, "best_sim": best, "trace": trace,
                "checked": None, "rounds": 0}

    for rnd in range(1, MAX_CHECK_ROUNDS + 1):
        answer, prompt = generate(question, chunks, temperature)
        log(f"\n[GENERATE] round {rnd}, temperature {temperature}")
        if verbose and rnd == 1:
            log("----- prompt -----\n" + prompt[:3000] + ("\n...[truncated]" if len(prompt) > 3000 else ""))
        log(f"[ANSWER] {answer}")
        if is_refusal(answer):
            trace.append(f"round{rnd}_llm_refused")
            return {"answer": REFUSAL, "chunks": chunks, "best_sim": best, "trace": trace,
                    "checked": None, "rounds": rnd}
        if not final_check:
            trace.append("no_final_check")
            return {"answer": answer, "chunks": chunks, "best_sim": best, "trace": trace,
                    "checked": None, "rounds": rnd}
        # Reason / Observe: is the answer grounded in the context?
        ok, why = grounded(answer, chunks)
        log(f"[FINAL CHECK] supported={ok}" + ("" if ok else f"  unsupported: {why}"))
        trace.append(f"round{rnd}_{'supported' if ok else 'unsupported'}")
        if ok:
            return {"answer": answer, "chunks": chunks, "best_sim": best, "trace": trace,
                    "checked": True, "rounds": rnd}
        # Act: retrieve a larger context and try again
        k, cap = k * 2, cap + 1
        chunks = retrieve(question, k, cap, col)
        log(f"[ACT] retrying with top-{k} chunks (max {cap} per PDF)")

    trace.append("gave_up")
    return {"answer": REFUSAL, "chunks": chunks, "best_sim": best, "trace": trace,
            "checked": False, "rounds": MAX_CHECK_ROUNDS}


def print_answer(out):
    print(f"\nStrongGravityBot: {out['answer']}")
    if not is_refusal(out["answer"]):
        print("Sources:")
        for i, c in enumerate(out["chunks"], 1):
            m = c["meta"]
            print(f"  [{i}] {m['title']} ({m['authors']}, {m['year']}), p. {m['page']}")


def main():
    ap = argparse.ArgumentParser(description="StrongGravityBot: RAG over strong-gravity papers")
    ap.add_argument("mode", choices=["ingest", "prune", "chat", "ask"])
    ap.add_argument("question", nargs="?", default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    load_calibration()

    if args.mode == "ingest":
        ingest(verbose=True)
    elif args.mode == "prune":
        prune()
    elif args.mode == "ask":
        print_answer(answer_question(args.question, verbose=args.verbose))
    else:
        col = get_collection()
        print(f"StrongGravityBot ready ({col.count()} chunks, threshold {SIM_THRESHOLD:.2f}, "
              f"temperature {TEMPERATURE}, max {MAX_PER_PDF} chunks per PDF). Type 'exit' to quit.")
        while True:
            q = input("\nYou: ").strip()
            if q.lower() in {"exit", "quit"}:
                break
            if q:
                print_answer(answer_question(q, verbose=args.verbose, col=col))


if __name__ == "__main__":
    main()
