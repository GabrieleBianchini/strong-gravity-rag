# StrongGravityBot: motivazioni delle scelte

L'intento di questo progetto è modificare il codice proposto implementando tutti gli elementi di novità suggeriti e cercando di pensarne di nuovi. Di seguito spiego cosa ho fatto e perché, cercando di motivare scelte e risultati.

L'idea è creare un chat bot ausiliario che possa essere interrogato per questioni di astrofisica relativistica in regime di gravità forte. Per i non esperti tutto questo si può riassumere in maniera non troppo precisa come: "fisica dei buchi neri".
Lo scopo è estrarre informazioni da un set di PDF che coprono vari temi del campo e riformulare la risposta in natural language più leggibile e coerente con la query tramite un LLM.
Una feature nuova rispetto al codice presentato a lezione è che il bot dovrebbe rispondere che non è in grado di aiutarci se gli viene posta una domanda fuori dalle sue informazioni. Questo serve a sottolineare l'importanza che le architetture RAG ripongono nel contesto di lavoro.

## Dati
- **23 PDF in 5 blocchi** (Quasinormal modes (perturbazioni di buchi neri e simili), oggetti compatti (buchi neri, stelle di neutroni, ecc...), quasi-periodic oscillations (oscillazioni luminose anomale provenienti dalla materia orbitante intorno agli oggetti compatti), relatività generale (teoria di Einstein del 1915 sulla gravità) e oltre (estensioni della teoria di Einstein molto discusse), onde gravitazionali ed EHT (esperimento che ha fornito le famose "foto dei buchi neri" al centro di 2 galassie)). Sono argomenti che conosco e su cui ho fatto ricerca, quindi posso giudicare le risposte (chiaramente il mio giudizio soggettivo non sarà l'unica metrica considerata). 3 dei PDF sono infatti miei lavori. I blocchi si sovrappongono apposta (ringdown, ISCO), così vedo se il bot sceglie la fonte giusta tra tutte quelle che trattano un determinato tema con tagli diversi.
- **Tabella dei metadati scritta a mano** (`data/metadata.csv`): titolo, autori, anno e arXiv li prendo da lì e non dal testo del PDF, dove sono mescolati alle affiliazioni. Questo mi aiuta anche con la pipeline di pulizia dei documenti (vedi di seguito).

## Pulizia
- Tolgo **bibliografia, indici, intestazioni ripetute, autori e affiliazioni**. Sono testo che non risponde a nessuna domanda; senza pulizia, "What is the capital of Italy?" trovava le affiliazioni. Dunque una domanda che non dovrebbe avere risposta, la riceveva.
- Le regole le ho controllate sul golden set (50 domande sui vari temi con risposte di riferimento controllate da me): dopo la pulizia ogni frase-prova delle 50 domande è ancora presente in almeno un pezzo. Versioni precedenti erano scritte in modo che dopo la pulizia venissero eliminati pezzi di testo utili e che contenevano alcune delle risposte alle 50 domande. Questo problema è risolto nella versione corrente.
- Facendo le prime domande al bot con `--verbose` ho visto che tra i pezzi recuperati ce n'era uno fatto solo dei numeri sugli assi di una figura. Ho aggiunto una regola che scarta i pezzi composti per almeno un terzo da numeri (assi di grafici, tabelle che il PDF restituisce illeggibili). Per non dover ricalcolare tutti gli embedding, che sul mio pc richiede più di un'ora, ho aggiunto il comando `prune`, che applica la regola al database già costruito.

## Chunking
- **RecursiveCharacterTextSplitter, 1000 caratteri, sovrapposizione 200.** Taglia prima ai paragrafi, poi alle righe, poi alle frasi. La sovrapposizione evita di spezzare un concetto tra due pezzi.
- A ogni pezzo aggiungo la riga **"titolo (autori, anno)"**, così una domanda che nomina un autore trova il suo paper. La trasparenza è fondamentale in una architettura RAG, e così riesco ad averla.

## Embedding e database
- **qwen3-embedding:0.6b**, come nel corso. Alle domande aggiungo un'istruzione di ricerca e ai documenti no, perché questo modello distingue domanda e documento.
- **Chroma al posto di Elasticsearch:** è una libreria Python che salva su disco e non richiede un server da installare. Uso il suggerimento per uno degli elementi di novità nel progetto.

## Ricerca
- **5 pezzi, e il limite per PDF lo decidono i dati.** Quando faccio una query il bot seleziona i 5 chunk più vicini alla domanda. All'inizio avevo imposto che tra questi 5 al massimo 2 venissero dallo stesso PDF, perché pensavo che le review molto lunghe, con centinaia di pezzi, finissero per occupare quasi tutto il contesto e togliessero spazio agli articoli tecnici più specifici.
- Misurandolo, questa idea si è rivelata sbagliata. Senza limite le review lunghe compaiono meno, non di più: con il limite circa un pezzo su quattro viene da uno dei quattro PDF più lunghi (tre review e una tesi), senza limite circa uno su sei. In compenso il limite fa perdere il pezzo giusto: sulle 30 domande di test il passaggio che contiene la risposta è tra i primi 5 in 22 casi senza limite e in 19 con il limite a 2. Il motivo è che ogni domanda del golden set riguarda un paper preciso, e spesso il pezzo giusto è il terzo o il quarto di quel paper, che il limite butta via.
- Per questo il limite non lo fisso io: `evaluate.py` prova 2, 3 e 5 pezzi per PDF sulle domande di tuning e tiene il migliore. Ha scelto 5, cioè nessun limite. Va detto che il golden set, avendo una sola fonte per domanda, favorisce proprio questa scelta; con domande generali, che chiedono di mettere insieme più fonti, un po' di varietà potrebbe tornare utile.

## Controlli
- **Controllo iniziale:** se il pezzo più simile è sotto una soglia (limite imposto sul valore della similarità coseno, cioè quanto il pezzo somiglia alla domanda, da 0 a 1), rispondo "I don't know" senza chiamare l'LLM. La soglia non la scelgo io: la calcola `evaluate.py` sulle domande di tuning, e viene circa 0.67. Questo controllo funziona molto bene: tutte le 10 domande trappola del golden set, comprese quelle piene di parole del corpus come "black hole in my kitchen sink", hanno similarità al massimo 0.51 e vengono rifiutate. Le domande vere invece stanno in maggioranza intorno a 0.78; 3 su 50 però scendono appena sotto la soglia, e vengono rifiutate anche se una risposta c'era.
- **Controllo finale (ragiona → agisci → osserva):** l'LLM giudica se ogni frase della risposta è nel contesto. Se no, riprovo con un contesto più grande (10 pezzi); se fallisce ancora, rispondo "I don't know". Limite: il giudice è lo stesso modello piccolo (3B), quindi non è infallibile. Ho voluto in questo modo implementare un abbozzo di ciclo ReAct.
- **Verbose:** con `--verbose` stampo pezzi, punteggi, prompt ed esito dei controlli. Non migliora le risposte, ma fa vedere perché il bot ha risposto così.

Questi step di controllo non erano presenti nelle versioni iniziali. Il vantaggio più chiaro è la maggiore facilità di individuare errori o malfunzionamenti: è grazie al verbose che ho trovato i pezzi fatti di numeri (vedi Pulizia).
Per capire se il controllo finale migliora davvero le risposte, ho rifatto il test spegnendolo. Il risultato è onesto ma deludente: senza controllo finale il bot risponde a una domanda in più (27 su 30 invece di 26) e le risposte sono un po' più vicine ai riferimenti, ma la differenza è di una domanda e con temperatura 0.5 le risposte cambiano un po' a ogni esecuzione, quindi sta dentro il rumore. Il costo invece è chiaro: con il controllo una risposta richiede circa 40 secondi, senza circa 11. Le domande trappola vengono rifiutate in entrambi i casi, perché il lavoro lo fa già il controllo iniziale. Lo tengo come rete di sicurezza contro le invenzioni del modello, che le mie metriche non misurano direttamente, ma sul golden set non ho prove che migliori il risultato.

## Generazione
- **Prompt severo:** rispondi solo dal contesto, in 2-3 frasi, citando [n]; altrimenti "I don't know".
- **Contesto del modello:** Ollama di default dà all'LLM una memoria di contesto piccola e taglia in silenzio il prompt se è più lungo. Con 5 pezzi da 1000 caratteri, e soprattutto con i 10 del secondo tentativo, si rischiava proprio questo, quindi l'ho portata a 8192 token. Inoltre la risposta e il controllo finale cominciano con le stesse istruzioni e lo stesso contesto, così Ollama può riusare la parte già letta invece di rileggere tutto da capo. Nelle prime prove una risposta arrivava a richiedere circa tre minuti, nella versione finale circa 40 secondi in media; non ho misurato separatamente quanto conti ciascuna modifica.
- **Temperatura:** non la fisso io. Confronto 0 e 0.5 sulle domande di tuning e tengo quella con la risposta più vicina ai riferimenti. Questa scelta è venuta dal fatto che inizialmente credevo di dover avere un bot ligio alle fonti e "deterministico", portandomi a propendere per T=0; successivamente ho pensato che lasciare un po' di creatività all'LLM potesse portare vantaggi in termini di leggibilità e coerenza semantica. Nel dubbio ho valutato entrambe le versioni con i diversi valori del parametro. Il risultato è un pareggio: la vicinanza di significato ai riferimenti è praticamente identica (0.5 vince per un millesimo), quindi su questo golden set la temperatura non conta e il bot usa 0.5 solo per una differenza trascurabile.

## Valutazione
- **Golden set:** 50 domande (10 per blocco) e 10 negative (fuori tema e trabocchetto con parole del corpus, come "pasta" o "black hole in my kitchen sink"). Ogni domanda ha PDF, pagina, frase-prova e da 1 a 3 risposte di riferimento, controllate da me.
- **Due insiemi separati:** con il tuning (24 domande) scelgo soglia, temperatura e limite per PDF, il test (36 domande) serve solo per i numeri finali. Così non scelgo guardando le risposte del test.
- **Metriche:**
  - Hit@1, Hit@5 e MRR per la ricerca;
  - BLEU e ROUGE con più riferimenti, che misurano la forma;
  - similarità semantica con l'embedding, che misura il significato;
  - quante risposte passano il controllo finale e quante negative vengono rifiutate;
  - latenza p50 e p95.

  I numeri li ho calcolati anche blocco per blocco. Se una metrica restituisce un comportamento non ottimale, posso capire se il problema è localizzato su un argomento. Se la metrica mi dice che va tutto bene, posso accertarmi che sia tutto omogeneo.

## Risultati
Tutti i numeri che seguono sono sulle 36 domande di test, che non ho usato per nessuna scelta.

La ricerca trova il passaggio giusto al primo posto in metà dei casi e tra i primi 5 in circa tre casi su quattro (22 domande su 30). Considerando che i PDF sono 23 e i pezzi quasi 2700, per un modello di embedding piccolo mi sembra un buon risultato.

Il bot risponde a 26 delle 30 domande che hanno una risposta nei documenti, e rifiuta tutte e 6 le domande negative del test. Delle 4 risposte mancate, 2 sono state fermate dalla soglia iniziale (domande con similarità 0.64, appena sotto 0.67) e 2 dal giudice, che ha bocciato la risposta anche al secondo tentativo. È il prezzo di una soglia prudente e di un giudice severo: preferisco un "non lo so" in più a una risposta inventata.

Per la qualità delle risposte la metrica più utile è la similarità semantica, che vale circa 0.72 su una scala da 0 a 1: le risposte del bot dicono in media le stesse cose dei riferimenti, anche se con parole diverse. BLEU e ROUGE sono più bassi (circa 0.2 e 0.35) proprio per questo, perché l'LLM riformula invece di copiare e queste metriche contano solo le parole in comune. È lo stesso limite delle metriche lessicali visto a lezione, ed è il motivo per cui ho aggiunto quella semantica.

Il blocco che va peggio è quello sui QNM: per nessuna delle sue 6 domande di test il passaggio giusto finisce tra i primi 5, mentre gli altri blocchi vanno da cinque domande su sei a sei su sei. Le risposte non sono sbagliate del tutto, perché il bot trova comunque pezzi che parlano di QNM, ma sono le meno vicine ai riferimenti. La mia ipotesi, che non ho verificato, è che i 6 PDF di questo blocco parlino tutti dello stesso argomento con un linguaggio molto simile, e l'embedding non riesca a capire da quale paper preciso viene la domanda. Paradossalmente è il blocco che conosco meglio.

Infine i tempi: costruire il database richiede circa 77 minuti sul mio pc senza scheda grafica, ma si fa una volta sola; una risposta richiede in media circa 40 secondi con il controllo finale, e nei casi più lenti circa un minuto e mezzo.

## Limiti e possibili sviluppi
- Il blocco QNM andrebbe studiato meglio, per esempio con un embedding più grande o aggiungendo al pezzo anche il titolo della sezione da cui viene.
- Il giudice del controllo finale è lo stesso modello piccolo che scrive la risposta; con un modello più grande, o misurando direttamente le invenzioni (per esempio con la faithfulness di RAGAS), si potrebbe capire se il controllo serve davvero.
- 30 domande di test sono poche: differenze di una o due domande non sono significative.
- Le tabelle dei paper (per esempio le frequenze dei QNM) oggi vengono scartate perché il PDF le restituisce illeggibili; estrarle in un formato pulito permetterebbe al bot di rispondere anche a domande numeriche.
