# Hybrid RAG - Best of Both Worlds

Combines BM25 (keyword) + Semantic (vector) search for superior retrieval performance with progressive enhancement stages.

## 🎯 What is Hybrid Search?

Hybrid search leverages strengths of both approaches:
- **BM25:** Excellent for exact keywords and technical terms
- **Semantic:** Great for natural language and paraphrasing
- **Combined:** Captures both precise matches and semantic similarity

**Best for:** Production systems requiring robust retrieval across diverse query types.

## 🚀 4 Progressive Stages

### Stage 1: Basic Hybrid
Simple combination of BM25 + Semantic scores.

```python
docs = rag.retrieve_basic_hybrid(question)
```

### Stage 2: + RRF (Reciprocal Rank Fusion)
Intelligent fusion using rank-based scoring instead of raw scores.

```python
docs = rag.retrieve_with_rrf(question, k=5)[:5]
```

### Stage 3: + Cross-Encoder
Reranks Stage 2 results with a powerful cross-encoder model.

```python
docs = rag.retrieve_with_cross_encoder(question, k=5)[:5]
```

### Stage 4: + MMR (Maximal Marginal Relevance)
Adds diversity by reducing redundancy in final results.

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
python Hybrid_RAG.py
```

**Usage:**
1. System loads/creates both BM25 and FAISS indexes
2. Chat interface starts
3. Ask questions naturally
4. Type `bye` to exit and save conversation

### Switching Stages

Edit `Hybrid_RAG.py` and uncomment the desired stage:

```python
# CHANGE THIS LINE TO SWITCH STAGES:

# Stage 1: Basic Hybrid
docs = rag.retrieve_basic_hybrid(question)

# Stage 2: + RRF
# docs = rag.retrieve_with_rrf(question, k=5)[:5]

# Stage 3: + Cross-Encoder
# docs = rag.retrieve_with_cross_encoder(question, k=5)[:5]

# Stage 4: + MMR (DEFAULT)
# docs = rag.retrieve_with_mmr(question)
```

**Current default:** Stage 4 (Full hybrid pipeline with MMR)

## 📊 Output Files

Saved in folder specified in `config.json` (default: `results/`):

| File | Description |
|------|-------------|
| `hybrid_conversation.csv` | Your chatbot Q&A history with top-3 retrieved docs |

## ⚙️ Customization

Edit `config.json`:

```json
{
  "retrieval": {
    "top_k": 5,
    "bm25_top_k": 5,
    "semantic_top_k": 5,
    "rrf_k_param": 60,     // RRF fusion parameter
    "mmr_lambda": 0.7      // MMR diversity balance
  },
  "models": {
    "embedding_model": "all-MiniLM-L6-v2",
    "cross_encoder_model": "cross-encoder/ms-marco-MiniLM-L-6-v2"
  }
}
```

## 🔍 How Each Stage Works

### Stage 1: Basic Hybrid
```
Query → BM25 Search ⎤
                    ⎬→ Score Fusion → Top-K → LLM → Answer
Query → Semantic   ⎦
```
- Simple score addition
- Fast but suboptimal fusion

### Stage 2: + RRF (Reciprocal Rank Fusion)
```
BM25 Rankings ⎤
              ⎬→ RRF Score → Top-K → LLM → Answer
Semantic Rankings ⎦
```
- Rank-based fusion (better than score fusion)
- More robust to score scale differences

### Stage 3: + Cross-Encoder
```
Stage 2 Results → Cross-Encoder Reranking → Top-K → LLM → Answer
```
- Precise relevance scoring
- Significantly improves precision

### Stage 4: + MMR
```
Stage 3 Results → MMR Diversity Selection → Top-K → LLM → Answer
```
- Balances relevance vs. diversity
- Prevents redundant information

## 💡 Stage Comparison

| Stage | BM25 | Semantic | Fusion | Reranking | Diversity | Best For |
|-------|------|----------|--------|-----------|-----------|----------|
| 1. Basic | ✓ | ✓ | Simple | ❌ | ❌ | Quick testing |
| 2. RRF | ✓ | ✓ | Smart | ❌ | ❌ | Better fusion |
| 3. Cross-Encoder | ✓ | ✓ | Smart | ✓ | ❌ | High precision |
| 4. MMR | ✓ | ✓ | Smart | ✓ | ✓ | Production use |

## 🎯 When to Use Hybrid

**✅ Use Hybrid when:**
- Need robustness across query types
- Users ask both specific AND broad questions
- Production deployment with diverse users
- Want best overall performance

**Hybrid handles:**
- Exact keywords: "plan pricing for 5GB"
- Semantic queries: "how much does mid-tier data cost?"
- Mixed queries: "bill due date and payment methods"

## 🔄 Workflow

1. **First Run:**
   - Creates BM25 index
   - Creates FAISS index
   - Saves to `indexes/` folder

2. **Subsequent Runs:**
   - Loads cached indexes instantly
   - Ready for immediate querying

3. **Chat:**
   - Ask any telecom-related question
   - System retrieves using current stage
   - LLM generates contextual answer

4. **Exit:**
   - Type `bye`
   - Conversation saved to `results/`

## 🐛 Troubleshooting

**Error: `FileNotFoundError`**
- Check paths in `config.json`
- Ensure data files exist

**Error: `GROQ_API_KEY not found`**
- Create `.env` file in project root with API key

**Slow first run:**
- Normal - building both indexes
- Future runs load instantly from cache

**Want fresh indexes:**
- Delete `indexes/hybrid_*` files

## 📝 Code Structure

```python
HybridRAG                           # Main class
├── load_docs()                    # Build/load indexes
├── bm25_search()                  # BM25 retrieval
├── semantic_search()              # FAISS retrieval
├── retrieve_basic_hybrid()        # Stage 1
├── retrieve_with_rrf()            # Stage 2
├── retrieve_with_cross_encoder()  # Stage 3
├── retrieve_with_mmr()            # Stage 4
└── generate()                     # LLM answer generation
```

## 🔗 Compare with Other Approaches

- **BM25 RAG** (`../BM25_RAG/`) - Faster, keyword-only
- **Semantic RAG** (`../Semantic_RAG/`) - Better for natural language
- **Hybrid RAG** - Best of both ⭐

## 💡 Tips for Best Results

**Stage Selection:**
- **Stage 4** (MMR) - Recommended for most use cases
- **Stage 3** (Cross-Encoder) - If diversity isn't needed
- **Stage 2** (RRF) - Good balance of speed/accuracy
- **Stage 1** (Basic) - Only for initial testing

**Parameter Tuning in `config.json`:**
- `rrf_k_param`: Higher (60-100) = more conservative fusion
- `mmr_lambda`: 
  - `0.7` (default) = Balanced
  - `0.9` = More relevance
  - `0.5` = More diversity

**Performance:**
- Stage 1 fastest
- Stage 4 slower but best quality
- All stages use cached indexes (fast after first run)

## 🏆 Expected Performance

**Compared to single-method approaches:**
- Better than BM25 alone on semantic queries
- Better than Semantic alone on keyword queries
- More robust across diverse query types
- Higher overall accuracy

---

**Questions?** Refer to main `README.md` for environment setup.
