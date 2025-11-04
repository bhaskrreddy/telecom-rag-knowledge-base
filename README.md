# Telecom RAG System - Complete Implementation

This repository contains three different RAG (Retrieval-Augmented Generation) implementations for a telecom knowledge base chatbot.

## 📁 Project Structure

```
telecom-rag/
├── config.json                 # Central configuration file
├── requirements.txt            # Python dependencies
├── .env                        # API keys (YOU MUST CREATE THIS)
├── data/                       # Input data folder
│   ├── telecom_kb.jsonl       # Knowledge base
│   └── telecom_eval_questions.jsonl  # Evaluation questions
├── BM25_RAG/
│   ├── BM25_RAG.py
│   └── README.md
├── Semantic_RAG/
│   ├── semantic_RAG.py
│   └── README.md
└── Hybrid_RAG/
    ├── Hybrid_RAG.py
    └── README.md
```

## 🚀 Quick Start

### 1. Environment Setup

**Prerequisites:**
- Python 3.8+
- pip package manager

**Install Dependencies:**
```bash
pip install -r requirements.txt
```

### 2. API Key Configuration

Create a `.env` file in the project root:
```bash
GROQ_API_KEY=your_groq_api_key_here
```

> **Note:** Get your free GROQ API key from [https://console.groq.com](https://console.groq.com)

### 3. Configuration

All paths and parameters are centralized in `config.json`:

```json
{
  "data": {
    "input_folder": "data",
    "output_folder": "results",
    "kb_file": "data/telecom_kb.jsonl",
    "eval_questions_file": "data/telecom_eval_questions.jsonl"
  },
  "models": {
    "llm_model": "llama-3.3-70b-versatile",
    "embedding_model": "all-MiniLM-L6-v2"
  },
  "retrieval": {
    "top_k": 5
  }
}
```

**Update paths in `config.json` if your data is in a different location.**

### 4. Data Setup

Place your data files in the `data/` folder:
- `telecom_kb.jsonl` - Your knowledge base documents
- `telecom_eval_questions.jsonl` - Evaluation questions

## 📚 RAG Implementations

This project includes three RAG approaches:

### 1. BM25 RAG (Keyword-Based)
- Traditional keyword matching using BM25 algorithm
- Fast and efficient for exact term matching
- Navigate to `BM25_RAG/` folder and read the README

### 2. Semantic RAG (Vector-Based)
- Dense vector embeddings for semantic understanding
- Supports 3 progressive stages:
  - Stage 1: Basic Semantic Search
  - Stage 2: + Cross-Encoder Reranking
  - Stage 3: + MMR (Diversity)
- Navigate to `Semantic_RAG/` folder and read the README

### 3. Hybrid RAG (Combined Approach)
- Combines BM25 + Semantic search
- Supports 4 progressive stages:
  - Stage 1: Basic Hybrid
  - Stage 2: + RRF (Reciprocal Rank Fusion)
  - Stage 3: + Cross-Encoder
  - Stage 4: + MMR
- Navigate to `Hybrid_RAG/` folder and read the README

## 📊 Evaluation

All implementations use RAGAS metrics:
- **Context Precision:** Relevance of retrieved documents
- **Context Recall:** Coverage of ground truth
- **Faithfulness:** Answer adherence to context
- **Answer Relevancy:** Answer relevance to question

Results are saved in `results/` folder (configured in `config.json`).

## 🔧 Customization

Edit `config.json` to customize:
- Input/output folder paths
- Model names
- Retrieval parameters (top_k, temperature, etc.)
- Evaluation settings

## 📖 Usage Instructions

**For detailed execution steps, refer to individual README files:**
1. `BM25_RAG/README.md` - BM25 implementation
2. `Semantic_RAG/README.md` - Semantic search with stages
3. `Hybrid_RAG/README.md` - Hybrid search with stages

## ⚠️ Important Notes

1. **Never commit `.env` file** to version control (contains API keys)
2. All configuration is in `config.json` - update paths as needed
3. First run will create indexes (takes time), subsequent runs are faster
4. Ensure GROQ API key is valid before running

## 📝 License

This project is for educational and demonstration purposes.

---

**Questions?** Check individual folder READMEs for specific implementation details.
