# import json, os, time, pickle
# from pathlib import Path
# from typing import Dict, List
# from dataclasses import dataclass
# from rank_bm25 import BM25Okapi
# from groq import Groq
# from dotenv import load_dotenv
# import pandas as pd

# # Load environment variables
# load_dotenv()

# # Load configuration
# with open('config.json', 'r') as f:
#     CONFIG = json.load(f)

# @dataclass
# class Document:
#     id:str
#     title:str
#     text:str
#     category:str

#     def get_full_text(self) -> str:
#         return f"{self.title}. {self.text}"

# @dataclass
# class Result:
#     document:Document
#     score: float
#     rank: int

# # Data Loader
# def load_documents(filepath=None) -> List[Document]:
#     if filepath is None:
#         filepath = CONFIG['data']['kb_file']
#     docs = []
#     with open(filepath) as f:
#         for line in f:
#             data = json.loads(line)
#             docs.append(Document(data["id"], data["title"], data["text"], data["category"]))
#     return docs

# def load_questions(filepath=None):
#     if filepath is None:
#         filepath = CONFIG['data']['eval_questions_file']
#     questions = []
#     with open(filepath) as f:
#         for line in f:
#             data = json.loads(line)
#             questions.append({"id":data["id"], "question":data["question"], "ground_truths": data["ground_truths"]})
#     return questions

# # BM25 Indexer
# class BM25Index:
#     def __init__(self):
#         self.index = None
#         self.documents = []
#         self.tokenized_corpus = []
    
#     def build(self, documents: List[Document]):
#         self.documents = documents
#         texts = [doc.get_full_text() for doc in documents]
#         self.tokenized_corpus = [text.lower().split() for text in texts]
#         self.index = BM25Okapi(self.tokenized_corpus)
#         print(f"✅ BM25 index built with {len(documents)} documents")
    
#     def search(self, query:str, top_k=None) -> List[Result]:
#         if top_k is None:
#             top_k = CONFIG['retrieval']['top_k']
#         tokens = query.lower().split()
#         scores = self.index.get_scores(tokens)
#         top_indices = scores.argsort()[::-1][:top_k]
#         results = []
#         for rank, idx in enumerate(top_indices, 1):
#             results.append(Result(self.documents[idx], float(scores[idx]), rank))
#         return results
    
#     def save(self, path=None):
#         if path is None:
#             path = os.path.join(CONFIG['data']['indexes_folder'], 'bm25.pkl')
#         Path(path).parent.mkdir(exist_ok=True)
#         with open(path, "wb") as f:
#             pickle.dump({"index": self.index, "documents": self.documents, "tokenized": self.tokenized_corpus}, f)
    
#     def load(self, path=None):
#         if path is None:
#             path = os.path.join(CONFIG['data']['indexes_folder'], 'bm25.pkl')
#         with open(path, "rb") as f:
#             data = pickle.load(f)
#             self.index = data["index"]
#             self.documents = data["documents"]
#             self.tokenized_corpus = data["tokenized"]

# # LLM Generator
# class Generator:
#     def __init__(self):
#         self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
#         self.last_call = 0
#         self.model = CONFIG['models']['llm_model']
#         self.temperature = CONFIG['generation']['temperature']
#         self.max_tokens = CONFIG['generation']['max_tokens']
    
#     def generate(self, query: str, contexts: List[Result]) -> str:
#         elapsed = time.time() - self.last_call
#         if elapsed < 7.5:
#             time.sleep(7.5 - elapsed)
        
#         context_text = "\n\n".join([f"[{c.document.id}]{c.document.title}\n{c.document.text}" for c in contexts])
#         prompt = f"Context:\n{context_text}\n\nQuestion: {query}\n\nAnswer based only on context:"

#         response = self.client.chat.completions.create(
#             model=self.model,
#             messages=[
#                 {"role": "system", "content": "Answer based only on provided context. Cite sources."},
#                 {"role": "user", "content": prompt}
#             ],
#             temperature=self.temperature,
#             max_tokens=self.max_tokens
#         )
#         self.last_call = time.time()
#         return response.choices[0].message.content
    
# # Main Pipeline
# class BM25RAG:
#     def __init__(self):
#         self.index = BM25Index()
#         self.generator = Generator()
#         self._create_folders()
    
#     def _create_folders(self):
#         """Create necessary folders from config"""
#         Path(CONFIG['data']['output_folder']).mkdir(exist_ok=True)
#         Path(CONFIG['data']['indexes_folder']).mkdir(exist_ok=True)
#         Path(CONFIG['data']['logs_folder']).mkdir(exist_ok=True)
    
#     def run_query(self, query: str, top_k=None):
#         if top_k is None:
#             top_k = CONFIG['retrieval']['top_k']
            
#         print(f"\n{'='*80}\nQuery: {query}\n{'='*80}")
        
#         # Retrieve
#         results = self.index.search(query, top_k)
#         print(f"\n📄 Retrieved {len(results)} documents:")
#         for r in results:
#             print(f"  {r.rank}. [{r.document.id}] {r.document.title} (score: {r.score:.3f})")
#             print(f"      Text: {r.document.text[:100]}...")
        
#         # Generate
#         print(f"\n🤖 Generating answer...")
#         answer = self.generator.generate(query, results)
#         print(f"\n💡 Answer:\n{answer}\n")
        
#         return {"query": query, "answer": answer, "contexts": results}
    
#     def evaluate_with_ragas(self, questions_file=None):
#         if questions_file is None:
#             questions_file = CONFIG['data']['eval_questions_file']
            
#         questions = load_questions(questions_file)
#         num_questions = min(CONFIG['evaluation']['num_questions'], len(questions))
        
#         print(f"\n🔬 Evaluating on {num_questions} questions...\n")
        
#         # Collect results
#         all_results = []
#         for i, q in enumerate(questions[:num_questions], 1):
#             print(f"\n[{i}/{num_questions}] {q['question']}")
#             result = self.run_query(q['question'])
            
#             all_results.append({
#                 "question_id": q['id'],
#                 "question": q['question'],
#                 "ground_truth": q['ground_truths'][0],
#                 "answer": result['answer'],
#                 "contexts": [c.document.text for c in result['contexts']],
#                 "retrieved_docs": [c.document.title for c in result['contexts']],
#                 "bm25_scores": [c.score for c in result['contexts']]
#             })
        
#         # Save basic results
#         if CONFIG['evaluation']['save_basic_results']:
#             df_basic = pd.DataFrame([{
#                 "Question_ID": r["question_id"],
#                 "Question": r["question"],
#                 "Ground_Truth": r["ground_truth"],
#                 "Generated_Answer": r["answer"],
#                 "Retrieved_Docs": " | ".join(r["retrieved_docs"]),
#                 "Top_BM25_Score": f"{r['bm25_scores'][0]:.3f}"
#             } for r in all_results])
#             output_path = os.path.join(CONFIG['data']['output_folder'], 'bm25_basic_results.csv')
#             df_basic.to_csv(output_path, index=False)
#             print(f"\n✅ Results saved to {output_path}")
        
#         # Calculate simple metrics
#         if CONFIG['evaluation']['save_metrics']:
#             metrics_data = []
#             for r in all_results:
#                 # Simple keyword overlap for relevancy
#                 answer_words = set(r["answer"].lower().split())
#                 question_words = set(r["question"].lower().split())
#                 ground_truth_words = set(r["ground_truth"].lower().split())
                
#                 answer_relevancy = len(answer_words & question_words) / len(question_words) if question_words else 0
#                 faithfulness = len(answer_words & set(" ".join(r["contexts"]).lower().split())) / len(answer_words) if answer_words else 0
#                 context_precision = r["bm25_scores"][0] / 10.0  # Normalize BM25 score
#                 context_recall = len(ground_truth_words & set(" ".join(r["contexts"]).lower().split())) / len(ground_truth_words) if ground_truth_words else 0
                
#                 metrics_data.append({
#                     "Question_ID": r["question_id"],
#                     "Question": r["question"][:60] + "...",
#                     "Answer_Relevancy": f"{answer_relevancy:.4f}",
#                     "Faithfulness": f"{faithfulness:.4f}",
#                     "Context_Precision": f"{context_precision:.4f}",
#                     "Context_Recall": f"{context_recall:.4f}",
#                     "BM25_Score": f"{r['bm25_scores'][0]:.3f}"
#                 })
            
#             df_metrics = pd.DataFrame(metrics_data)
#             metrics_path = os.path.join(CONFIG['data']['output_folder'], 'bm25_metrics.csv')
#             df_metrics.to_csv(metrics_path, index=False)
#             print(f"✅ Metrics saved to {metrics_path}")
            
#             # Summary
#             print(f"\n{'='*80}")
#             print(f"METRICS SUMMARY (BM25)")
#             print(f"{'='*80}")
#             print(f"Answer Relevancy:    {df_metrics['Answer_Relevancy'].astype(float).mean():.4f}")
#             print(f"Faithfulness:        {df_metrics['Faithfulness'].astype(float).mean():.4f}")
#             print(f"Context Precision:   {df_metrics['Context_Precision'].astype(float).mean():.4f}")
#             print(f"Context Recall:      {df_metrics['Context_Recall'].astype(float).mean():.4f}")
#             print(f"{'='*80}\n")
        
#         return all_results

# # RUN
# if __name__ == "__main__":
#     # Load data
#     documents = load_documents()
#     print(f"Loaded {len(documents)} documents")
    
#     # Build index
#     rag = BM25RAG()
#     rag.index.build(documents)
#     rag.index.save()
    
#     # Test single query
#     rag.run_query("When is my bill due?")
    
#     # Evaluate
#     rag.evaluate_with_ragas()

import json, os, time, pickle
from pathlib import Path
from typing import Dict, List
from dataclasses import dataclass
from rank_bm25 import BM25Okapi
from groq import Groq
from dotenv import load_dotenv
import pandas as pd

# Load environment variables
load_dotenv()

# Load configuration
with open('config.json', 'r') as f:
    CONFIG = json.load(f)

@dataclass
class Document:
    id:str
    title:str
    text:str
    category:str

    def get_full_text(self) -> str:
        return f"{self.title}. {self.text}"

@dataclass
class Result:
    document:Document
    score: float
    rank: int

# Data Loader
def load_documents(filepath=None) -> List[Document]:
    if filepath is None:
        filepath = CONFIG['data']['kb_file']
    docs = []
    with open(filepath) as f:
        for line in f:
            data = json.loads(line)
            docs.append(Document(data["id"], data["title"], data["text"], data["category"]))
    return docs

def load_questions(filepath=None):
    if filepath is None:
        filepath = CONFIG['data']['eval_questions_file']
    questions = []
    with open(filepath) as f:
        for line in f:
            data = json.loads(line)
            questions.append({"id":data["id"], "question":data["question"], "ground_truths": data["ground_truths"]})
    return questions

# BM25 Indexer
class BM25Index:
    def __init__(self):
        self.index = None
        self.documents = []
        self.tokenized_corpus = []
    
    def build(self, documents: List[Document]):
        self.documents = documents
        texts = [doc.get_full_text() for doc in documents]
        self.tokenized_corpus = [text.lower().split() for text in texts]
        self.index = BM25Okapi(self.tokenized_corpus)
        print(f"✅ BM25 index built with {len(documents)} documents")
    
    def search(self, query:str, top_k=None) -> List[Result]:
        if top_k is None:
            top_k = CONFIG['retrieval']['top_k']
        tokens = query.lower().split()
        scores = self.index.get_scores(tokens)
        top_indices = scores.argsort()[::-1][:top_k]
        results = []
        for rank, idx in enumerate(top_indices, 1):
            results.append(Result(self.documents[idx], float(scores[idx]), rank))
        return results
    
    def save(self, path=None):
        if path is None:
            path = os.path.join(CONFIG['data']['indexes_folder'], 'bm25.pkl')
        Path(path).parent.mkdir(exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"index": self.index, "documents": self.documents, "tokenized": self.tokenized_corpus}, f)
    
    def load(self, path=None):
        if path is None:
            path = os.path.join(CONFIG['data']['indexes_folder'], 'bm25.pkl')
        with open(path, "rb") as f:
            data = pickle.load(f)
            self.index = data["index"]
            self.documents = data["documents"]
            self.tokenized_corpus = data["tokenized"]

# LLM Generator
class Generator:
    def __init__(self):
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.last_call = 0
        self.model = CONFIG['models']['llm_model']
        self.temperature = CONFIG['generation']['temperature']
        self.max_tokens = CONFIG['generation']['max_tokens']
    
    def generate(self, query: str, contexts: List[Result]) -> str:
        elapsed = time.time() - self.last_call
        if elapsed < 7.5:
            time.sleep(7.5 - elapsed)
        
        context_text = "\n\n".join([f"[{c.document.id}]{c.document.title}\n{c.document.text}" for c in contexts])
        prompt = f"Context:\n{context_text}\n\nQuestion: {query}\n\nAnswer based only on context:"

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "Answer based only on provided context. Cite sources."},
                {"role": "user", "content": prompt}
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        self.last_call = time.time()
        return response.choices[0].message.content
    
# Main Pipeline
class BM25RAG:
    def __init__(self):
        self.index = BM25Index()
        self.generator = Generator()
        self._create_folders()
    
    def _create_folders(self):
        """Create necessary folders from config"""
        Path(CONFIG['data']['output_folder']).mkdir(exist_ok=True)
        Path(CONFIG['data']['indexes_folder']).mkdir(exist_ok=True)
        Path(CONFIG['data']['logs_folder']).mkdir(exist_ok=True)
    
    def run_query(self, query: str, top_k=None, verbose=True):
        if top_k is None:
            top_k = CONFIG['retrieval']['top_k']
            
        if verbose:
            print(f"\n{'='*80}\nQuery: {query}\n{'='*80}")
        
        # Retrieve
        results = self.index.search(query, top_k)
        if verbose:
            print(f"\n📄 Retrieved {len(results)} documents:")
            for r in results:
                print(f"  {r.rank}. [{r.document.id}] {r.document.title} (score: {r.score:.3f})")
                print(f"      Text: {r.document.text[:100]}...")
        
        # Generate
        if verbose:
            print(f"\n🤖 Generating answer...")
        answer = self.generator.generate(query, results)
        if verbose:
            print(f"\n💡 Answer:\n{answer}\n")
        
        return {"query": query, "answer": answer, "contexts": results}
    
    def evaluate_with_ragas(self, questions_file=None):
        if questions_file is None:
            questions_file = CONFIG['data']['eval_questions_file']
            
        questions = load_questions(questions_file)
        num_questions = min(CONFIG['evaluation']['num_questions'], len(questions))
        
        print(f"\n🔬 Evaluating on {num_questions} questions...\n")
        
        # Collect results
        all_results = []
        for i, q in enumerate(questions[:num_questions], 1):
            print(f"\n[{i}/{num_questions}] {q['question']}")
            result = self.run_query(q['question'], verbose=False)
            
            all_results.append({
                "question_id": q['id'],
                "question": q['question'],
                "ground_truth": q['ground_truths'][0],
                "answer": result['answer'],
                "contexts": [c.document.text for c in result['contexts']],
                "retrieved_docs": [c.document.title for c in result['contexts']],
                "bm25_scores": [c.score for c in result['contexts']]
            })
        
        # Save basic results
        if CONFIG['evaluation']['save_basic_results']:
            df_basic = pd.DataFrame([{
                "Question_ID": r["question_id"],
                "Question": r["question"],
                "Ground_Truth": r["ground_truth"],
                "Generated_Answer": r["answer"],
                "Retrieved_Docs": " | ".join(r["retrieved_docs"]),
                "Top_BM25_Score": f"{r['bm25_scores'][0]:.3f}"
            } for r in all_results])
            output_path = os.path.join(CONFIG['data']['output_folder'], 'bm25_basic_results.csv')
            df_basic.to_csv(output_path, index=False)
            print(f"\n✅ Results saved to {output_path}")
        
        # Calculate simple metrics
        if CONFIG['evaluation']['save_metrics']:
            metrics_data = []
            for r in all_results:
                # Simple keyword overlap for relevancy
                answer_words = set(r["answer"].lower().split())
                question_words = set(r["question"].lower().split())
                ground_truth_words = set(r["ground_truth"].lower().split())
                
                answer_relevancy = len(answer_words & question_words) / len(question_words) if question_words else 0
                faithfulness = len(answer_words & set(" ".join(r["contexts"]).lower().split())) / len(answer_words) if answer_words else 0
                context_precision = r["bm25_scores"][0] / 10.0  # Normalize BM25 score
                context_recall = len(ground_truth_words & set(" ".join(r["contexts"]).lower().split())) / len(ground_truth_words) if ground_truth_words else 0
                
                metrics_data.append({
                    "Question_ID": r["question_id"],
                    "Question": r["question"][:60] + "...",
                    "Answer_Relevancy": f"{answer_relevancy:.4f}",
                    "Faithfulness": f"{faithfulness:.4f}",
                    "Context_Precision": f"{context_precision:.4f}",
                    "Context_Recall": f"{context_recall:.4f}",
                    "BM25_Score": f"{r['bm25_scores'][0]:.3f}"
                })
            
            df_metrics = pd.DataFrame(metrics_data)
            metrics_path = os.path.join(CONFIG['data']['output_folder'], 'bm25_metrics.csv')
            df_metrics.to_csv(metrics_path, index=False)
            print(f"✅ Metrics saved to {metrics_path}")
            
            # Summary
            print(f"\n{'='*80}")
            print(f"METRICS SUMMARY (BM25)")
            print(f"{'='*80}")
            print(f"Answer Relevancy:    {df_metrics['Answer_Relevancy'].astype(float).mean():.4f}")
            print(f"Faithfulness:        {df_metrics['Faithfulness'].astype(float).mean():.4f}")
            print(f"Context Precision:   {df_metrics['Context_Precision'].astype(float).mean():.4f}")
            print(f"Context Recall:      {df_metrics['Context_Recall'].astype(float).mean():.4f}")
            print(f"{'='*80}\n")
        
        return all_results

# RUN
if __name__ == "__main__":
    # Load data
    documents = load_documents()
    print(f"Loaded {len(documents)} documents")
    
    # Build index
    rag = BM25RAG()
    rag.index.build(documents)
    rag.index.save()
    
    # Interactive chatbot
    print("\n" + "="*60)
    print("TELECOM BM25 RAG CHATBOT - Type 'bye' to exit and evaluate")
    print("="*60)
    
    qa_history = []
    
    while True:
        question = input("\nYou: ").strip()
        
        if question.lower() in ['bye', 'exit', 'quit']:
            print("\nExiting chatbot...")
            break
        
        if not question:
            continue
        
        result = rag.run_query(question, verbose=False)
        print(f"\nBot: {result['answer']}")
        
        qa_history.append({
            'question': question,
            'answer': result['answer'],
            'top_3_docs': [f"{c.document.title[:50]}..." for c in result['contexts'][:3]],
            'bm25_scores': [f"{c.score:.3f}" for c in result['contexts'][:3]]
        })
    
    # Save conversation
    if qa_history:
        df = pd.DataFrame(qa_history)
        conv_path = os.path.join(CONFIG['data']['output_folder'], 'bm25_conversation.csv')
        df.to_csv(conv_path, index=False)
        print(f"\n✓ Saved {len(qa_history)} Q&A pairs to {conv_path}")
    
    # Run evaluation
    print("\nRunning RAGAS evaluation...")
    rag.evaluate_with_ragas()