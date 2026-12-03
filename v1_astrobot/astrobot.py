# -*- coding: utf-8 -*-
"""
AstroBot - chatbot RAG sui modi quasi-normali (QNM)
====================================================
Progetto d'esame, Master in Data Analytics II livello (Roma Tre) - G. Bianchini

Knowledge base: la cartella 'papers/' con 3 PDF:
  - Konoplya & Zhidenko (2011), review "Quasinormal modes of black holes"
  - Bianchini & Luongo, QNM della metrica quasi-de Sitter
  - Bianchini, Gambino & Luongo, QNM gravitazionali di Plebanski-Demianski

Come si usa: in Spyder premi F5. Prima stampa la valutazione, poi apre la chat
(domande in INGLESE, perche' i paper sono in inglese; 'exit' per uscire).

Pipeline RAG (modulo 02):
  FASE A, INGESTION (una volta):  PDF -> testo -> pulizia -> chunk -> embedding -> vector store
  FASE B, QUERY (ogni domanda):   domanda -> embedding (STESSO modello) -> top-k chunk
                                  -> risposta con fonte (o "non lo so")
  FASE C, VALUTAZIONE (modulo 04): golden set -> metriche
"""

import json
import os
import re
import time
import numpy as np

# =============================================================================
# CONFIGURAZIONE (tutte le scelte in un posto solo)
# =============================================================================
# cartella dello script: cosi' funziona da qualunque posizione lo lanci
CARTELLA_BASE = os.path.dirname(os.path.abspath(__file__))
CARTELLA_PDF = os.path.join(CARTELLA_BASE, "papers")
CACHE_CHUNK = os.path.join(CARTELLA_BASE, "chunks_cache.json")  # copia di riserva dei chunk
CHUNK_SIZE = 1000          # caratteri per chunk (come nell'esercizio del corso)
CHUNK_OVERLAP = 200        # sovrapposizione: non taglio a meta' i concetti
EMBEDDING = "tfidf"        # "tfidf" (nessuna installazione) oppure "minilm"
TOP_K = 3                  # quanti chunk recupero per ogni domanda
SOGLIA = {"tfidf": 0.10,   # sotto questa similarita' -> "non lo so" (guardrail)
          "minilm": 0.30}  # (minilm: valore indicativo, da ricalibrare)


# =============================================================================
# FASE A.1 - INGEST: dai PDF al testo grezzo
# =============================================================================
def leggi_pdf(cartella):
    """Ritorna una lista di pagine: (nome_file, numero_pagina, testo)."""
    try:
        from pypdf import PdfReader
    except ImportError:                      # vecchie installazioni di Anaconda
        from PyPDF2 import PdfReader
    pagine = []
    for nome in sorted(os.listdir(cartella)):
        if nome.lower().endswith(".pdf"):
            for i, p in enumerate(PdfReader(os.path.join(cartella, nome)).pages):
                pagine.append((nome[:-4], i + 1, p.extract_text() or ""))
    return pagine


# =============================================================================
# FASE A.2 - PULIZIA (garbage in, garbage out)
# =============================================================================
def pulisci_testo(t):
    """Sistema i difetti tipici dei PDF."""
    t = (t.replace("\ufb01", "fi").replace("\ufb00", "ff")   # legature tipografiche
          .replace("\ufb02", "fl").replace("\ufb03", "ffi"))
    t = re.sub(r"(\w)-\s*\n\s*(\w)", r"\1\2", t)            # parole spezzate a fine riga
    return re.sub(r"\s+", " ", t).strip()                     # spazi e a capo multipli


def e_bibliografia(chunk):
    """Un chunk pieno di riferimenti (Phys. Rev., arXiv, anni) e' rumore: lo scarto."""
    return len(re.findall(r"Phys\.|arXiv|JHEP|Rev\. |\b(19|20)\d\d\)", chunk)) >= 5


# =============================================================================
# FASE A.3 - CHUNKING: testo diviso in pezzi sovrapposti
# =============================================================================
def dividi_in_chunk(testo, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunk, i = [], 0
    while i < len(testo):
        j = min(i + size, len(testo))
        if j < len(testo):                       # taglio su uno spazio, non a meta' parola
            k = testo.rfind(" ", i + size - 150, j)
            j = k if k > i else j
        chunk.append(testo[i:j].strip())
        if j >= len(testo):
            break
        i = j - overlap
    return chunk


def costruisci_chunk(cartella):
    """Ingest + pulizia + chunking. Se manca la libreria per leggere i PDF,
    uso la copia di riserva dei chunk (stesso risultato, gia' calcolato)."""
    try:
        pagine = leggi_pdf(cartella)
    except ImportError:
        import json
        print("pypdf non installato: uso chunks_cache.json")
        with open(CACHE_CHUNK, encoding="utf-8") as f:
            dati = json.load(f)
        return dati["chunks"], dati["scartati"]
    chunks, scartati = [], 0
    for fonte, pagina, testo in pagine:
        for c in dividi_in_chunk(pulisci_testo(testo)):
            if len(c) < 200 or e_bibliografia(c):
                scartati += 1
                continue
            chunks.append({"fonte": fonte, "pagina": pagina, "testo": c})
    return chunks, scartati


# =============================================================================
# FASE A.4 - EMBEDDING: dal testo al vettore
# =============================================================================
STOPWORD = set("""a an the of in on at to for from by with and or but is are was were be been
being this that these those it its as which what who whom how why when where do does did can could
would should will shall may might than then there here we our you your they their he she his her
not no so such into over under about between also all any each more most other some only same very
just one two using used use called first""".split())


def radice(w):
    """Stemming minimo: tolgo i suffissi comuni ('modes' -> 'mode', 'QNMs' -> 'qnm')."""
    for suf in ("ations", "ation", "ings", "ing", "ies", "es", "s", "ed", "ly"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[:-len(suf)]
    return w


def pezzi_di_parola(testo):
    """Token = parole (senza stopword, ridotte alla radice) + coppie di parole vicine.
    Le coppie (bigrammi) catturano termini composti: 'shooting method', 'surface gravity'."""
    ws = [radice(w) for w in re.findall(r"[a-z0-9]+", testo.lower())
          if w not in STOPWORD and len(w) > 1]
    return ws + [a + "_" + b for a, b in zip(ws, ws[1:])]


class EmbeddingTFIDF:
    """Embedding 'classico': un numero per ogni token (parola o coppia di parole).
    peso = TF (quante volte compare nel chunk) x IDF (quanto e' raro nella collezione)."""

    def __init__(self, max_pezzi=200000):
        self.max_pezzi = max_pezzi

    def fit(self, testi):
        """Impara il vocabolario e gli IDF SOLO dai documenti."""
        conteggi = [self._conta(t) for t in testi]
        df = {}
        for c in conteggi:
            for g in c:
                df[g] = df.get(g, 0) + 1
        tenuti = sorted(df, key=df.get, reverse=True)[:self.max_pezzi]
        self.vocab = {g: i for i, g in enumerate(tenuti)}
        N = len(testi)
        self.idf = np.array([np.log((1 + N) / (1 + df[g])) + 1 for g in tenuti],
                            dtype=np.float32)
        return self

    @staticmethod
    def _conta(t):
        c = {}
        for g in pezzi_di_parola(t):
            c[g] = c.get(g, 0) + 1
        return c

    def encode(self, testi):
        M = np.zeros((len(testi), len(self.vocab)), dtype=np.float32)
        for r, t in enumerate(testi):
            for g, k in self._conta(t).items():
                if g in self.vocab:
                    M[r, self.vocab[g]] = 1 + np.log(k)
        M *= self.idf
        norme = np.linalg.norm(M, axis=1, keepdims=True)
        return M / np.maximum(norme, 1e-12)      # vettori di lunghezza 1


class EmbeddingMiniLM:
    """Embedding 'neurale': stesso modello dell'esercizio ex_vec_db.py.
    Richiede: pip install sentence-transformers (scarica il modello al primo uso)."""

    def fit(self, testi):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        return self

    def encode(self, testi):
        return self.model.encode(testi, normalize_embeddings=True)


# =============================================================================
# FASE A.5 - VECTOR STORE + FASE B - QUERY
# =============================================================================
class AstroBot:
    def __init__(self, chunks, tipo_embedding=EMBEDDING):
        self.chunks = chunks
        self.soglia = SOGLIA[tipo_embedding]
        testi = [c["testo"] for c in chunks]
        modello = EmbeddingTFIDF() if tipo_embedding == "tfidf" else EmbeddingMiniLM()
        self.embedder = modello.fit(testi)
        self.vettori = self.embedder.encode(testi)     # il "vector store": una matrice

    def recupera(self, domanda, k=TOP_K):
        """RETRIEVAL: la domanda passa per lo STESSO embedder dei chunk,
        poi similarita' coseno (prodotto scalare tra vettori di lunghezza 1)."""
        q = self.embedder.encode([domanda])[0]
        sim = self.vettori @ q
        top = np.argsort(-sim)[:k]
        return [(self.chunks[i], float(sim[i])) for i in top]

    def rispondi(self, domanda, n_frasi=2):
        """Risposta ESTRATTIVA: copio le frasi del chunk migliore piu' simili alla
        domanda. Niente LLM: il bot non puo' inventare (faithfulness = 1)."""
        recuperati = self.recupera(domanda)
        migliore, score = recuperati[0]
        if score < self.soglia:
            return {"risposta": "I don't know: this is outside my documents (QNM papers).",
                    "fonte": None, "punteggio": score, "contesti": []}
        frasi = [f for f in re.split(r"(?<=[.!?])\s+(?=[A-Z])", migliore["testo"])
                 if len(f) > 30]
        sim = self.embedder.encode(frasi) @ self.embedder.encode([domanda])[0]
        scelte = sorted(np.argsort(-sim)[:n_frasi])     # mantengo l'ordine del testo
        return {"risposta": " ".join(frasi[i] for i in scelte),
                "fonte": f"{migliore['fonte']}, p. {migliore['pagina']}",
                "punteggio": score,
                "contesti": [c["testo"] for c, _ in recuperati]}


# =============================================================================
# FASE C - VALUTAZIONE (modulo 04)
# =============================================================================
# 13 domande scritte dai paper; 'chiave' = frase che DEVE stare nel chunk giusto;
# 'rif' = risposta di riferimento.
GOLDEN_SET = [
    # paper quasi-de Sitter
    {"q": "What boundary condition is imposed at the curvature singularity of the quasi-de Sitter metric?",
     "chiave": "Friedrichs extension",
     "rif": "The boundary condition at the singularity is fixed through the Friedrichs extension of the wave operator."},
    {"q": "Which numerical method solves the master equation for quasi-de Sitter?",
     "chiave": "double-integration shooting",
     "rif": "A double-integration shooting method, validated against the Poschl-Teller potential."},
    {"q": "Are the quasi-de Sitter QNM frequencies oscillating or purely imaginary?",
     "chiave": "almost always purely imaginary",
     "rif": "As in pure de Sitter, the QNMs are almost always purely imaginary."},
    {"q": "What does the spacing between overtones approach in quasi-de Sitter?",
     "chiave": "surface gravity of the cosmological horizon",
     "rif": "The distance between overtones approaches the surface gravity of the cosmological horizon."},
    # paper Plebanski-Demianski
    {"q": "Which perturbation equations are the starting point for Plebanski-Demianski gravitational modes?",
     "chiave": "Dudley-Finley",
     "rif": "The spin-2 Dudley-Finley equations, reduced to general Heun form."},
    {"q": "How is the highly damped regime of Plebanski-Demianski studied?",
     "chiave": "monodromy",
     "rif": "With a monodromy analysis in the highly damped regime."},
    {"q": "Which families of modes were identified for Plebanski-Demianski black holes?",
     "chiave": "photon-sphere, acceleration",
     "rif": "Photon-sphere, acceleration and possible near extremal modes."},
    # review Konoplya & Zhidenko
    {"q": "Who first applied the WKB approximation to black hole scattering?",
     "chiave": "Schutz and Will",
     "rif": "The WKB method was first applied by Schutz and Will to scattering around black holes."},
    {"q": "How are quasinormal frequencies extracted from a time-domain profile?",
     "chiave": "Prony method",
     "rif": "With the Prony method, fitting the profile data by a superposition of damped exponents."},
    {"q": "Why is a real black hole never completely unperturbed?",
     "chiave": "evaporating due to Hawking radiation",
     "rif": "It interacts with the vacuum, creating pairs of particles and evaporating due to Hawking radiation."},
    {"q": "What do quasinormal modes describe in the gauge/gravity duality?",
     "chiave": "hydrodynamic regime",
     "rif": "They describe the hydrodynamic regime of the dual finite temperature field theory at strong coupling."},
    {"q": "What is the easiest method to estimate quasinormal modes?",
     "chiave": "Mashhoon",
     "rif": "The Mashhoon method, which approximates the potential with the Poschl-Teller potential."},
    {"q": "Why are these modes called quasi normal?",
     "chiave": "loses energy through gravitational radiation",
     "rif": "Quasi means that the system is open and loses energy through gravitational radiation."},
]
FUORI_DOMINIO = ["How do I cook pasta carbonara?",
                 "Who won the football world cup?",
                 "What is the capital of France?"]


def normalizza(t):
    return re.sub(r"[^a-z0-9]", "", t.lower())


def parole(t):
    return re.findall(r"[a-z0-9]+", t.lower())


def rouge_l(rif, ipo):
    """ROUGE-L F1: sottosequenza comune piu' lunga (LCS) tra riferimento e risposta."""
    a, b = parole(rif), parole(ipo)
    if not a or not b:
        return 0.0
    L = np.zeros((len(a) + 1, len(b) + 1))
    for i in range(len(a)):
        for j in range(len(b)):
            L[i + 1, j + 1] = L[i, j] + 1 if a[i] == b[j] else max(L[i, j + 1], L[i + 1, j])
    lcs = L[-1, -1]
    if lcs == 0:
        return 0.0
    R, P = lcs / len(a), lcs / len(b)
    return 2 * P * R / (P + R)


def rouge_1_recall(rif, ipo):
    """ROUGE-1 recall: quota delle parole del riferimento presenti nella risposta."""
    a, b = parole(rif), set(parole(ipo))
    return sum(w in b for w in a) / len(a) if a else 0.0


def valuta(bot):
    righe, tempi = [], []
    for g in GOLDEN_SET:
        t0 = time.perf_counter()
        out = bot.rispondi(g["q"])
        tempi.append(time.perf_counter() - t0)
        chiave = normalizza(g["chiave"])
        pos = [chiave in normalizza(c["testo"]) for c, _ in bot.recupera(g["q"])]
        righe.append({"q": g["q"], "hit1": pos[0], "hitk": any(pos),
                      "rr": 1 / (pos.index(True) + 1) if any(pos) else 0.0,
                      "rougeL": rouge_l(g["rif"], out["risposta"]),
                      "rouge1": rouge_1_recall(g["rif"], out["risposta"]),
                      "risposta": out["risposta"], "fonte": out["fonte"]})
    rifiuti = [bot.rispondi(q)["fonte"] is None for q in FUORI_DOMINIO]
    ms = np.array(tempi) * 1000
    metriche = {
        "Hit@1 (chunk giusto al 1o posto)": np.mean([r["hit1"] for r in righe]),
        f"Hit@{TOP_K} (chunk giusto nei primi {TOP_K})": np.mean([r["hitk"] for r in righe]),
        "MRR (media di 1/posizione)": np.mean([r["rr"] for r in righe]),
        "ROUGE-1 recall medio": np.mean([r["rouge1"] for r in righe]),
        "ROUGE-L F1 medio": np.mean([r["rougeL"] for r in righe]),
        "Rifiuti corretti fuori dominio": np.mean(rifiuti),
        "Latenza p50 (ms)": np.percentile(ms, 50),
        "Latenza p95 (ms)": np.percentile(ms, 95),
        "Costo per domanda (euro)": 0.0,
    }
    return metriche, righe


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    t0 = time.perf_counter()
    chunks, scartati = costruisci_chunk(CARTELLA_PDF)
    bot = AstroBot(chunks)
    print(f"Ingestion: {len(chunks)} chunk indicizzati, {scartati} scartati "
          f"(bibliografia o troppo corti), {time.perf_counter() - t0:.1f} s")

    print("\n=== VALUTAZIONE ===")
    metriche, righe = valuta(bot)
    for r in righe:
        print(f"[{'OK' if r['hit1'] else 'NO'}] ROUGE-1={r['rouge1']:.2f}  {r['q']}")
    print()
    for k, v in metriche.items():
        print(f"{k:40s} {v:.2f}")

    print("\n=== CHAT (domande in inglese, 'exit' per uscire) ===")
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "esci", "quit"}:
            break
        if q:
            out = bot.rispondi(q)
            print("AstroBot:", out["risposta"])
            if out["fonte"]:
                print(f"Source: {out['fonte']}  (similarity {out['punteggio']:.2f})")
