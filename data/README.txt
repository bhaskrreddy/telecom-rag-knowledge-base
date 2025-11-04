# Telecom KB RAG Mini-Dataset (BM25 • Semantic • Hybrid)

Contents:
- telecom_kb.jsonl — 30 short knowledge-base documents with metadata.
- telecom_eval_questions.jsonl — 25 evaluation questions with concise ground_truths.

Fields:
- KB: id, title, text, category, tags, source, published_date
- Eval: id, question, ground_truths[], metadata

Suggested tasks:
1) Index BM25 (rank_bm25 or Whoosh) and semantic (Sentence-Transformers) into FAISS.
2) Build query pipelines: BM25-only, Vector-only, and Hybrid (RRF or score-normalized fusion).
3) Implement MMR on vector candidate set to diversify contexts.
4) RAG generation using Groq LLM; return answer + cited chunks.
5) Evaluate with RAGAS (answer_relevancy, faithfulness, context_precision/recall).
6) Track experiments in a results.csv (pipeline, top_k, fusion, mmr_lambda, metrics).
