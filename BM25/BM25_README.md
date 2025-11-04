# BM25 RAG - Keyword-Based Retrieval

Traditional keyword matching using BM25 (Best Matching 25) algorithm for document retrieval.

## 🎯 What is BM25?

BM25 is a probabilistic ranking function that scores documents based on:
- **Term Frequency (TF):** How often query terms appear in documents
- **Inverse Document Frequency (IDF):** Rarity of terms across all documents
- **Document Length Normalization:** Prevents bias towards longer documents

**Best for:** Exact keyword matches, technical terms, specific product names.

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

### Basic Execution
```bash
python BM25_RAG.py
```

### What Happens:
1. **Loads documents** from `data/telecom_kb.jsonl`
2. **Builds BM25 index** (saved to `indexes/bm25.pkl`)
3. **Runs test query:** "When is my bill due?"
4. **Evaluates** on questions from `data/telecom_eval_questions.jsonl`
5. **Saves results** to `results/` folder

## 📊 Output Files

All outputs are saved in the folder specified in `config.json` (default: `results/`):

| File | Description |
|------|-------------|
| `bm25_basic_results.csv` | Questions, answers, and retrieved documents |
| `bm25_metrics.csv` | RAGAS evaluation metrics per question |

## 📈 Metrics Explained

**Console Output:**
```
METRICS SUMMARY (BM25)
=====================================
Answer Relevancy:    0.7234
Faithfulness:        0.8156
Context Precision:   0.6890
Context Recall:      0.7445
=====================================
```

- **Answer Relevancy:** How well the answer matches the question
- **Faithfulness:** How closely the answer follows retrieved context
- **Context Precision:** Quality of retrieved documents
- **Context Recall:** Coverage of expected information

## ⚙️ Customization

Edit `config.json` to modify:

```json
{
  "retrieval": {
    "top_k": 5           // Number of documents to retrieve
  },
  "generation": {
    "temperature": 0.1,  // LLM creativity (0=deterministic, 1=creative)
    "max_tokens": 512    // Maximum response length
  },
  "evaluation": {
    "num_questions": 5   // Questions to evaluate
  }
}
```

## 🔍 How It Works

```
User Query → Tokenization → BM25 Scoring → Top-K Docs → LLM Generation → Answer
```

1. **Query Processing:** Tokenize and lowercase query
2. **BM25 Scoring:** Score all documents against query
3. **Ranking:** Select top-K highest scoring documents
4. **Generation:** Pass context + query to LLM for answer

## 💡 When to Use BM25

**✅ Good for:**
- Exact keyword queries ("bill due date", "data plan 5GB")
- Technical documentation
- Known product names or codes

**❌ Not ideal for:**
- Semantic similarity ("How much do I owe?" vs "bill amount")
- Paraphrased queries
- Conceptual questions

## 🐛 Troubleshooting

**Error: `FileNotFoundError`**
- Check paths in `config.json` match your data folder

**Error: `GROQ_API_KEY not found`**
- Ensure `.env` file exists in project root with valid API key

**Slow performance:**
- First run builds index (takes time)
- Subsequent runs load cached index from `indexes/bm25.pkl`

## 📝 Code Structure

```python
Document          # Data class for KB documents
BM25Index        # BM25 indexing and search
Generator        # LLM answer generation
BM25RAG          # Main pipeline orchestrator
```

## 🔗 Next Steps

- For semantic understanding, try **Semantic RAG** (`../Semantic_RAG/`)
- For best performance, try **Hybrid RAG** (`../Hybrid_RAG/`)

---

**Questions?** Refer to main `README.md` for environment setup.
