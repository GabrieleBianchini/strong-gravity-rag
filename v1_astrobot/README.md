# v1: AstroBot

First version of the bot, exam project for the course *Chatbot* (Prof. Celio), Master in Data Analytics, University of Roma Tre.

Extractive RAG over 3 PDFs: hand-written TF-IDF (word unigrams + bigrams), numpy matrix as vector store, top-3 cosine retrieval, answer = the 2 most relevant sentences of the best chunk, similarity threshold as guardrail. No LLM and no API key. Run `python astrobot.py` (needs only numpy; `papers/` and `chunks_cache.json` are not tracked on GitHub because they contain third-party text).

Report (in Italian): [`relazione_astrobot.md`](relazione_astrobot.md).
