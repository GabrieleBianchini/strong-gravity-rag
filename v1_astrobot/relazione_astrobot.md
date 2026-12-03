# AstroBot: chatbot RAG sui modi quasi-normali dei buchi neri
Gabriele Bianchini, Master in Data Analytics II livello, Roma Tre

## Obiettivo
Un assistente che risponde a domande sui modi quasi-normali (QNM) usando solo 3 documenti: la review di Konoplya & Zhidenko (2011) e i miei 2 paper (metrica quasi-de Sitter; metrica di Plebański-Demiański). Ogni risposta cita file e pagina. Se la domanda è fuori tema, il bot risponde "I don't know".

## Pipeline (modulo 02)
**A. Ingestion** (eseguita una volta)
1. **Ingest**: leggo i PDF pagina per pagina.
2. **Pulizia**: sistemo legature e parole spezzate a fine riga, poi scarto i pezzi di bibliografia. Risultato: 434 chunk tenuti, 68 scartati.
3. **Chunking**: pezzi di 1000 caratteri con 200 di sovrapposizione.
4. **Embedding**: TF-IDF su parole e coppie di parole.
5. **Vector store**: tengo tutti i vettori in una matrice.

**B. Query** (a ogni domanda)
1. La domanda passa per **lo stesso** modello di embedding dei chunk.
2. Calcolo la similarità coseno e tengo i 3 chunk più vicini.
3. Rispondo con le 2 frasi più pertinenti del chunk migliore, più la fonte.

**C. Valutazione** (modulo 04): golden set di 13 domande e metriche oggettive.

## Scelte e motivazioni
| Scelta | Perché |
|---|---|
| RAG, non fine-tuning | Principio del corso: più economico e trasparente, e ogni risposta si verifica sulla fonte. |
| Risposta estrattiva, senza LLM | Il bot non può inventare, quindi la faithfulness è 1 per costruzione. Costo 0 €, nessuna chiave API, dati solo in locale. |
| Pulizia e rimozione della bibliografia | Garbage in, garbage out: i riferimenti sono pieni di parole tecniche e "rubano" le domande. |
| Chunk 1000 / overlap 200 | Un chunk contiene un'idea completa. La sovrapposizione evita di tagliare un concetto a metà. |
| TF-IDF parole + bigrammi | Ho confrontato 3 varianti sul golden set (Hit@1): solo parole 0.54, parole + bigrammi 0.77, con anche pezzi di 4 lettere 0.38. I bigrammi catturano termini composti come "shooting method" o "surface gravity". Nella versione finale ho aggiunto una regola che riduce le parole alla radice anche per sigle come "QNMs" → "qnm", e Hit@1 è passato a 0.69. |
| Stopword e radici delle parole | "the" e "of" non distinguono i documenti; "modes" e "mode" devono contare come la stessa parola. |
| Stesso embedder per chunk e domanda | Altrimenti i vettori vivono in spazi diversi e la similarità non ha senso. |
| Top-k = 3 | Il chunk giusto è nei primi 3 nel 92% dei casi, contro il 69% al primo posto. |
| Soglia 0.10 | Le domande in tema hanno similarità ≥ 0.104. Le domande fuori tema testate sono a 0.00, 0.00 e 0.119. |
| Opzione MiniLM | Con `EMBEDDING = "minilm"` uso l'embedding neurale dell'esercizio `ex_vec_db.py`. Non l'ho testato: richiede di installare `sentence-transformers`. |

## Risultati (embedding TF-IDF)
| Metrica | Valore | Cosa misura |
|---|---|---|
| Hit@1 | 0.69 (9/13) | Il chunk giusto è il primo recuperato |
| Hit@3 | 0.92 (12/13) | Il chunk giusto è tra i primi 3 (context recall) |
| MRR | 0.79 | Media di 1/posizione del chunk giusto |
| ROUGE-1 recall | 0.62 | Quota delle parole del riferimento presenti nella risposta |
| ROUGE-L F1 | 0.20 | Sovrapposizione in ordine con il riferimento |
| Rifiuti fuori tema | 0.67 (2/3) | Il guardrail funziona |
| Latenza p50 / p95 | circa 3 / 4 ms | Velocità per domanda, misurata sul mio pc |
| Costo | 0 € | Nessuna API |

## Errori e limiti
- **ROUGE-L basso**: le risposte sono frasi copiate dal paper, più lunghe del riferimento. Il contenuto c'è (ROUGE-1 recall 0.62), la forma no. È il limite di BLEU e ROUGE: misurano la forma, non il significato.
- **Guardrail lessicale**: in un test con 11 domande fuori tema "trabocchetto", 8 superano la soglia e ricevono una risposta senza senso. Esempi: "black hole in my kitchen sink", "mode of my washing machine", "capital of Italy" (perché "Italy" compare nelle affiliazioni degli autori). Solo 3 su 11 ricevono "I don't know". TF-IDF confronta parole, non significati.
- **"What is a QNM?" → "I don't know"**: "qnm" compare in quasi tutti i chunk, quindi la sua IDF è minima e da sola non distingue nulla. È il comportamento corretto di TF-IDF, ma qui è un limite.
- **Scelte tarate sul test**: variante e soglia sono state scelte sullo stesso golden set. Con più domande andrebbe usato un set di validazione separato.

## Sviluppi
- **Embedding semantico** (MiniLM) e **ChromaDB**: dovrebbero ridurre i problemi su parafrasi e guardrail.
- **Pulizia delle affiliazioni**.
- **LLM generativo** (API o Ollama) per risposte più naturali, da valutare con RAGAS (faithfulness, answer relevancy) e con il costo per domanda.
