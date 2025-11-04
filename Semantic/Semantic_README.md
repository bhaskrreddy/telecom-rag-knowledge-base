# Semantic RAG - Vector-Based Retrieval

Dense vector embeddings for semantic similarity matching with progressive enhancement stages.

## 🎯 What is Semantic Search?

Semantic search uses neural embeddings to understand **meaning** rather than just keywords:
- Converts text to dense vectors (embeddings)
- Finds documents with similar semantic meaning
- Works with paraphrasing and conceptual queries

**Best for:** Natural language questions, paraphrased queries, conceptual similarity.

## 🚀 3 Progressive Stages

### Stage 1: Basic Semantic Search
Pure vector similarity using FAISS for fast retrieval.

```python
docs = rag.retrieve_basic(question)
```

### Stage 2: + Cross-Encoder Reranking
Reranks Stage 1 results using a more powerful cross-encoder model.

```python
docs = rag.retrieve_with_cross_encoder(question)
```

### Stage 3: + MMR (Maximal Marginal Relevance)
Adds diversity by reducing redundancy in retrieved documents.

```python
docs = rag.retrieve_with_mmr(question)  # DEFAULT
```

## 📋 Prerequisites

1. **Environment Setup** (from main README)
   ```bash
   pip install -r requirements.txt
   ```

2. **API Key** - Create `.env` file in project root:
   ```bash
   GROQ_API_KEY=your_groq_api_key_here
   ```

3. **Data Files** - Ensure these exist (paths in `config.json`):
   - `data/telecom_kb.jsonl`
   - `data/telecom_eval_questions.jsonl`

## 🚀 How to Run

### Interactive Chatbot
```bash
python semantic_RAG.py
```

**Usage:**
1. System loads/creates FAISS index
2. Chat interface starts
3. Type questions naturally
4. Type `bye` to exit and run evaluation

### Switching Stages

Edit `semantic_RAG.py` and modify this line (appears twice - in chatbot and evaluation):

```python
# CHANGE THIS LINE TO SWITCH STAGES:

# Stage 1: Basic Semantic
docs = rag.retrieve_basic(question)

# Stage 2: + Cross-Encoder
docs = rag.retrieve_with_cross_encoder(question)

# Stage 3: + MMR (DEFAULT)
docs = rag.retrieve_with_mmr(question)
```

**Current default:** Stage 3 (Full pipeline with MMR)

## 📊 Output Files

Saved in folder specified in `config.json` (default: `results/`):

| File | Description |
|------|-------------|
| `semantic_conversation.csv` | Your chatbot Q&A history |
| `semantic_ragas_metrics.csv` | Evaluation metrics on test questions |

## 📈 Evaluation Metrics

**Console Output:**
```
AVERAGE METRICS:
Context Precision: 0.783
Context Recall: 0.812
Faithfulness: 0.856
Answer Relevancy: 0.791

✓ Saved to results/semantic_ragas_metrics.csv
```

- **Context Precision:** Relevance of retrieved documents
- **Context Recall:** Coverage of ground truth information
- **Faithfulness:** Answer adherence to retrieved context
- **Answer Relevancy:** Answer similarity to question

## ⚙️ Customization

Edit `config.json`:

```json
{
  "models": {
    "embedding_model": "all-MiniLM-L6-v2",
    "cross_encoder_model": "cross-encoder/ms-marco-MiniLM-L-6-v2"
  },
  "retrieval": {
    "semantic_top_k": 5,
    "mmr_lambda": 0.7    // MMR diversity (0=max diversity, 1=max relevance)
  },
  "generation": {
    "temperature_chatbot": 0.7,
    "max_tokens_chatbot": 300
  }
}
```

## 🔍 How Each Stage Works

### Stage 1: Basic Semantic
```
Query → Embedding → FAISS Search → Top-K Docs → LLM → Answer
```
- Fast vector similarity
- May retrieve redundant documents

### Stage 2: + Cross-Encoder
```
Stage 1 Results → Cross-Encoder Reranking → Top-K → LLM → Answer
```
- More accurate relevance scoring
- Slower but better precision

### Stage 3: + MMR
```
Stage 2 Results → MMR Diversity Selection → Top-K → LLM → Answer
```
- Balances relevance vs. diversity
- Reduces redundant information

## 💡 Stage Comparison

| Stage | Speed | Accuracy | Diversity | Use When |
|-------|-------|----------|-----------|----------|
| 1. Basic | ⚡ Fast | ✓ Good | ❌ Low | Need speed |
| 2. Cross-Encoder | ⚡ Medium | ✓✓ Better | ❌ Low | Need accuracy |
| 3. MMR | ⚡ Slower | ✓✓ Better | ✓✓ High | Need variety |

## 🔄 Workflow

1. **First Run:** Creates FAISS index (takes time)
2. **Subsequent Runs:** Loads cached index instantly
3. **Chat:** Ask questions naturally
4. **Exit:** Type `bye` to save conversation and evaluate

## 🐛 Troubleshooting

**Error: `FileNotFoundError`**
- Check paths in `config.json`

**Error: `GROQ_API_KEY not found`**
- Ensure `.env` file exists in project root

**Index creation slow:**
- Normal on first run - encodes all documents
- Future runs load from `indexes/semantic_faiss.index`

**Want to rebuild index:**
- Delete files in `indexes/` folder

## 📝 Code Structure

```python
SemanticRAG                    # Main class
├── load_docs()               # Build/load FAISS index
├── retrieve_basic()          # Stage 1
├── retrieve_with_cross_encoder()  # Stage 2
├── retrieve_with_mmr()       # Stage 3
├── generate()                # LLM answer generation
└── evaluate_ragas()          # RAGAS evaluation
```

## 🔗 Compare with Other Approaches

- **BM25 RAG** (`../BM25_RAG/`) - Better for exact keywords
- **Hybrid RAG** (`../Hybrid_RAG/`) - Combines both approaches

## 💡 Tips

- Start with Stage 3 (MMR) for best results
- Use Stage 1 if you need maximum speed
- Adjust `mmr_lambda` in config:
  - `0.7` (default) - Balanced
  - `0.9` - More relevance, less diversity
  - `0.5` - More diversity, less relevance

---

**Questions?** Refer to main `README.md` for environment setup.
