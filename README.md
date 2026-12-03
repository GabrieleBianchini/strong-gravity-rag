# strong-gravity-rag

### StrongGravityBot: a RAG chatbot on black holes, compact objects and gravitation

**This project implements a retrieval-augmented generation (RAG) chatbot that answers questions on strong-field gravity using only a curated corpus of 23 scientific papers**, running fully locally with Ollama and Chroma.

The project is part of:

- Master in Data Analytics (II level), University of Roma Tre, course *Semantic Search & RAG architectures* (Prof. E. Zimuel), final project. It extends the course architecture [`rag/rag.py`](https://github.com/ezimuel/mda-semantic-rag/blob/main/rag/rag.py).

```
INGEST (once)   PDF -> clean text -> chunks (1000 chars, overlap 200) -> embeddings -> Chroma
QUERY           question -> embedding (same model) -> top-5 chunks
                -> initial check: best similarity below threshold -> "I don't know" (no LLM call)
                -> LLM answer with citations [n]
                -> final check: LLM judge, is every statement in the context?
                   no -> retry with 10 chunks -> still no -> "I don't know"
EVALUATE        golden set (50 questions + 10 negatives), tuning split -> choices, test split -> results
```

## Differences from the course architecture

| | Course `rag.py` | This project |
|---|---|---|
| Documents | 1 PDF | 23 PDFs in 5 topic blocks, with a hand-written metadata table |
| Cleaning | newline removal | ligatures, hyphenation, running headers, authors and affiliations, reference lists, tables of contents, number-only fragments of figures and tables |
| Chunking | sentence-based, no overlap | LangChain `RecursiveCharacterTextSplitter`, 1000 chars, overlap 200, each chunk prefixed with "title (authors, year)" |
| Vector store | Elasticsearch | Chroma (persistent, cosine distance) |
| Retrieval | kNN top-5 | top-5; a per-PDF cap (2, 3 or none) is chosen on the tuning split |
| Checks | none | initial similarity check, final grounding check with one retry (Reason, Act, Observe) |
| LLM context | Ollama default | 8192 tokens, so the 5 to 10 chunks are never silently truncated |
| Transparency | none | `--verbose` prints chunks, scores, prompt and the outcome of both checks |
| Evaluation | none | golden set, Hit@k, MRR, BLEU, ROUGE, semantic similarity, refusals, latency, ablations |

## Evolution

The bot started as **AstroBot** (folder [`v1_astrobot/`](v1_astrobot/)), my exam project for the course *Chatbot* (Prof. Celio) of the same Master: an extractive RAG over 3 PDFs with a hand-written TF-IDF and no LLM. It worked on well-phrased questions, but its filter was lexical: most trick questions that contained words of the papers, like "how do I clean the black hole in my kitchen sink?", got an answer. The exam feedback (too few sources, more checks on the final answer, a verbose view of the reasoning) shaped this second version.

| | v1 AstroBot | v2 StrongGravityBot |
|---|---|---|
| Corpus | 3 PDFs | 23 PDFs in 5 blocks |
| Embedding | TF-IDF, hand-written | `qwen3-embedding:0.6b` (Ollama) |
| Vector store | numpy matrix | Chroma |
| Answer | sentences copied from the PDF | written by `llama3.2:3b`, with citations |
| Checks | similarity threshold | threshold, final grounding check, verbose |
| Golden set | 13 questions | 50 questions and 10 negatives, tuning/test split |

## Corpus

23 PDFs in 5 blocks: quasinormal modes and black-hole spectroscopy, compact objects, quasi-periodic oscillations, GR and beyond, gravitational waves and EHT. Titles, authors and arXiv/DOI links are in [`data/metadata.csv`](data/metadata.csv). Only my own papers are included in [`papers/`](papers/); the others can be downloaded from the links and saved as `papers/<id>.pdf`.

## Code Description

- `strong_gravity_rag.py`: ingestion (cleaning, chunking, embeddings, Chroma), retrieval, generation, initial and final checks, chat interface.
- `evaluate.py`: runs the golden set. The **tuning** split chooses the similarity threshold, the temperature (0 or 0.5) and the per-PDF cap; the **test** split gives the final numbers, plus two ablations (retrieval with different caps, answers without the final check). Everything is saved in `results/`.
- `data/golden_set.json` (and `.xlsx`): each question has the source PDF, the page, a verbatim evidence quote and 1 to 3 reference answers checked by me.

## Usage

```bash
pip install -r requirements.txt
ollama pull qwen3-embedding:0.6b
ollama pull llama3.2:3b
cp .env.example .env

python strong_gravity_rag.py ingest          # build the index once (about 77 min on my CPU-only laptop)
python strong_gravity_rag.py prune           # apply new cleaning rules without re-embedding
python strong_gravity_rag.py chat --verbose  # chat, showing every step
python evaluate.py --retrieval-only          # quick check of the retrieval (no LLM)
python evaluate.py                           # full evaluation (roughly an hour on my laptop)
```

## Example

A run of `ask "What is the ringdown?" --verbose`, made before calibration (cap of 2 chunks per PDF, temperature 0). The judge rejects the first answer, the bot retrieves a larger context and the second answer passes:

```
[RETRIEVE] top-5 chunks (max 2 per PDF), best similarity 0.736
  [1] 0.736  co1_CardosoPani p.35  a BH. The pulse crosses the photon sphere, and excites its modes...
  [2] 0.723  qnm6_Iida p.1  I. INTRODUCTION Since the first detection of gravitational waves in 2015...
  ...
[FINAL CHECK] supported=False  unsupported: The ringdown is the stage of the merger phase of a compact
              binary coalescence, during which the remnant object relaxes to equilibrium ...
[ACT] retrying with top-10 chunks (max 3 per PDF)
[GENERATE] round 2, temperature 0.0
[FINAL CHECK] supported=True

StrongGravityBot: The ringdown is the stage of a black hole merger where the remnant object relaxes to
equilibrium while emitting gravitational radiation, governed by its quasinormal modes (QNMs) ...
Sources:
  [1] Testing the nature of dark compact objects: a status report (V. Cardoso, P. Pani, 2019), p. 35
  ...
```

## Evaluation

All numbers are on the 36 test questions, never used for any choice; the detailed files are in `results/`.

On the tuning split the evaluation chose a similarity threshold of about 0.67 and no per-PDF cap. Temperature 0 and 0.5 came out practically tied (0.5 won by a thousandth in semantic similarity), so on this golden set the temperature does not matter. The cap was my initial idea, to stop the long reviews from filling the context, but the data said otherwise: without it the long PDFs appear less often, and the passage that contains the answer is in the top 5 for 22 of the 30 answerable test questions instead of 19.

Retrieval puts the right passage first in half of the questions and in the top 5 in about three cases out of four. The initial check separates the trick questions very cleanly: all 10 negatives of the golden set stay well below the threshold, and on the test split the bot refuses all 6 of them, while it answers 26 of the 30 answerable questions (2 were stopped by the threshold, just below it, and 2 by the judge). The answers mostly carry the same content as the references: their semantic similarity with them is about 0.72 on a 0-1 scale, while BLEU and ROUGE are lower (about 0.2 and 0.35) because the LLM rephrases instead of copying.

Two honest results. The quasinormal-mode block is the weak one: for none of its 6 test questions is the right passage in the top 5, probably because its 6 papers all speak the same language and the embedding cannot tell which one the question is about (my hypothesis, not verified). And the final check, tested by switching it off, does not improve the measured quality on this golden set (one answer of difference, within the noise of 30 questions) while making each answer about three and a half times slower, roughly 40 seconds instead of 11. I keep it as a safety net against invented statements, which the reference-based metrics do not measure directly.

More details and the reasons behind every choice are in [`MOTIVAZIONI.md`](MOTIVAZIONI.md) (in Italian).

---

## In italiano

**StrongGravityBot** è un chatbot RAG che risponde a domande su buchi neri, oggetti compatti e gravitazione usando solo 23 articoli scientifici, tutto in locale (Ollama e Chroma). È il progetto finale del corso *Semantic Search & RAG architectures* (Prof. Zimuel) del Master in Data Analytics di Roma Tre ed è l'evoluzione di AstroBot, il mio progetto per il corso *Chatbot* (Prof.ssa Celio).

Rispetto all'architettura del corso aggiunge più fonti con metadati, una pulizia dei testi controllata sul golden set, chunking con sovrapposizione, Chroma, un controllo iniziale e un controllo finale delle risposte, la modalità verbose e una valutazione completa. Le scelte (soglia, temperatura, limite di pezzi per PDF) non le ho fissate a mano: le decide la valutazione sulle domande di tuning, e i risultati li misuro solo sulle domande di test.

In breve, il bot trova la fonte giusta in circa tre casi su quattro, rifiuta tutte le domande trappola e risponde con frasi che dicono le stesse cose dei riferimenti. I punti deboli sono il blocco sui modi quasi-normali, dove i paper si somigliano troppo, e il controllo finale, che sul golden set non migliora i risultati e rallenta le risposte. Le motivazioni di ogni scelta sono in [`MOTIVAZIONI.md`](MOTIVAZIONI.md).

## License

The code is released under the MIT License. The papers in `papers/` and the quoted passages in `data/` remain the property of their authors and are not covered by this license.
