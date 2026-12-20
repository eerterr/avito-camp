# Related coursework included for reference

These two reports are included as supporting background, not as components of the Avito implementation.

- `lab1_bm25_tfidf_beir.pdf`: a BM25 vs TF-IDF retrieval exercise on BEIR NFCorpus. It supports the idea of trying lexical retrieval scores as optional contextual features, but it does not implement ranking of price mentions within a dialogue.
- `lab4_enterprise_rag_retrieval.pdf`: dense retrieval / Sentence Transformers / MultiQuery evaluation on EnterpriseRAG-Bench. It supports a later embeddings experiment, but it is not a ready-made Avito solution and its reported metrics are not comparable to the Avito task metric.

The current Avito pipeline uses an occurrence-aware price extractor and CatBoost ranking with engineered context features. BM25 and dense retrieval from the coursework have not yet been integrated into the Avito model.
