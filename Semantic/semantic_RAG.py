"""SEMANTIC SEARCH - STAGE-WISE
Stage 1: Basic Semantic (UNCOMMENTED)
Stage 2: + Cross-Encoder (COMMENT TO DISABLE)
Stage 3: + MMR (COMMENT TO DISABLE)
"""
import os
import json
import pickle
import random
from groq import Groq
from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics.pairwise import cosine_similarity

# Load environment variables
load_dotenv()

# Load configuration
with open('config.json', 'r') as f:
    CONFIG = json.load(f)

# Create folders
os.makedirs(CONFIG['data']['output_folder'], exist_ok=True)
os.makedirs(CONFIG['data']['indexes_folder'], exist_ok=True)

class SemanticRAG:
    def __init__(self, groq_key):
        self.groq = Groq(api_key=groq_key)
        self.encoder = SentenceTransformer(CONFIG['models']['embedding_model'])
        self.cross_encoder = CrossEncoder(CONFIG['models']['cross_encoder_model'])
        self.docs = []
        self.doc_ids = []
        self.index = None
    
    def load_docs(self, kb_path=None):
        """Load telecom KB and create/load FAISS index"""
        if kb_path is None:
            kb_path = CONFIG['data']['kb_file']
            
        index_file = os.path.join(CONFIG['data']['indexes_folder'], "semantic_faiss.index")
        meta_file = os.path.join(CONFIG['data']['indexes_folder'], "semantic_meta.pkl")
        
        # Load or create index
        if os.path.exists(index_file) and os.path.exists(meta_file):
            print("Loading existing index...")
            self.index = faiss.read_index(index_file)
            with open(meta_file, 'rb') as f:
                meta = pickle.load(f)
                self.docs = meta['docs']
                self.doc_ids = meta['doc_ids']
            print(f"✓ Loaded {len(self.docs)} documents from index")
        else:
            print("Creating new index...")
            with open(kb_path) as f:
                for line in f:
                    item = json.loads(line)
                    self.docs.append(item['text'])
                    self.doc_ids.append(item['id'])
            
            embeddings = self.encoder.encode(self.docs, show_progress_bar=True)
            self.index = faiss.IndexFlatL2(embeddings.shape[1])
            self.index.add(embeddings.astype('float32'))
            
            # Save index
            faiss.write_index(self.index, index_file)
            with open(meta_file, 'wb') as f:
                pickle.dump({'docs': self.docs, 'doc_ids': self.doc_ids}, f)
            
            print(f"✓ Created and saved index with {len(self.docs)} documents")
    
    # STAGE 1: BASIC SEMANTIC
    def retrieve_basic(self, query, k=None):
        if k is None:
            k = CONFIG['retrieval']['semantic_top_k']
        q_emb = self.encoder.encode([query]).astype('float32')
        distances, indices = self.index.search(q_emb, k)
        return [(self.docs[i], 1/(1+distances[0][j])) for j, i in enumerate(indices[0])]
    
    # STAGE 2: CROSS-ENCODER (COMMENT THIS FUNCTION TO DISABLE)
    def retrieve_with_cross_encoder(self, query, k=None):
        if k is None:
            k = CONFIG['retrieval']['semantic_top_k']
        candidates = self.retrieve_basic(query, k*2)
        pairs = [[query, doc[0]] for doc in candidates]
        scores = self.cross_encoder.predict(pairs)
        reranked = sorted(zip([d[0] for d in candidates], scores), key=lambda x: x[1], reverse=True)
        return reranked[:k]
    
    # STAGE 3: MMR (COMMENT THIS FUNCTION TO DISABLE)
    def retrieve_with_mmr(self, query, k=None, lambda_param=None):
        if k is None:
            k = CONFIG['retrieval']['semantic_top_k']
        if lambda_param is None:
            lambda_param = CONFIG['retrieval']['mmr_lambda']
            
        candidates = self.retrieve_with_cross_encoder(query, k*2)  # Change to retrieve_basic if not using cross-encoder
        doc_texts = [d[0] for d in candidates]
        
        q_emb = self.encoder.encode([query])[0]
        doc_embs = self.encoder.encode(doc_texts)
        
        selected_idx = []
        remaining = list(range(len(doc_texts)))
        
        # Select first
        sims = np.dot(doc_embs, q_emb)
        first = np.argmax(sims)
        selected_idx.append(first)
        remaining.remove(first)
        
        # Select rest
        while len(selected_idx) < k and remaining:
            mmr_scores = []
            for idx in remaining:
                rel = sims[idx]
                selected_embs = doc_embs[selected_idx]
                max_sim = np.max(np.dot(selected_embs, doc_embs[idx]))
                mmr = lambda_param * rel - (1 - lambda_param) * max_sim
                mmr_scores.append(mmr)
            
            best = remaining[np.argmax(mmr_scores)]
            selected_idx.append(best)
            remaining.remove(best)
        
        return [(doc_texts[i], candidates[i][1]) for i in selected_idx]
    
    def generate(self, query, context):
        ctx = "\n".join([d[0] for d in context])
        resp = self.groq.chat.completions.create(
            model=CONFIG['models']['llm_model_fast'],
            messages=[{"role": "user", "content": f"Context:\n{ctx}\n\nQ: {query}\nA:"}],
            temperature=CONFIG['generation']['temperature_chatbot'],
            max_tokens=CONFIG['generation']['max_tokens_chatbot']
        )
        return resp.choices[0].message.content
    
    # RAGAS METRICS (WITHOUT LLM)
    def calculate_context_precision(self, question, contexts, ground_truth):
        """How many retrieved contexts are relevant"""
        relevant_count = sum(1 for ctx in contexts if any(word in ctx.lower() for word in ground_truth.lower().split()))
        return relevant_count / len(contexts) if contexts else 0
    
    def calculate_context_recall(self, contexts, ground_truth):
        """How much of ground truth is covered by contexts"""
        gt_words = set(ground_truth.lower().split())
        ctx_text = " ".join(contexts).lower()
        covered = sum(1 for word in gt_words if word in ctx_text)
        return covered / len(gt_words) if gt_words else 0
    
    def calculate_faithfulness(self, answer, contexts):
        """Answer similarity to contexts (embedding-based)"""
        if not contexts or not answer:
            return 0
        ans_emb = self.encoder.encode([answer])
        ctx_emb = self.encoder.encode(contexts)
        similarities = cosine_similarity(ans_emb, ctx_emb)[0]
        return float(np.mean(similarities))
    
    def calculate_answer_relevancy(self, question, answer):
        """Answer similarity to question (embedding-based)"""
        if not question or not answer:
            return 0
        q_emb = self.encoder.encode([question])
        a_emb = self.encoder.encode([answer])
        similarity = cosine_similarity(q_emb, a_emb)[0][0]
        return float(similarity)
    
    def evaluate_ragas(self, eval_path=None):
        """Evaluate on random questions with RAGAS metrics"""
        if eval_path is None:
            eval_path = CONFIG['data']['eval_questions_file']
            
        print("\n" + "="*60)
        print("RAGAS EVALUATION")
        print("="*60)
        
        # Load all questions
        all_questions = []
        with open(eval_path) as f:
            for line in f:
                all_questions.append(json.loads(line))
        
        # Randomly select questions
        num_eval = min(CONFIG['evaluation']['num_questions'], len(all_questions))
        eval_questions = random.sample(all_questions, num_eval)
        
        results = []
        for item in eval_questions:
            q = item['question']
            ground_truth = item['ground_truths'][0]
            
            # CHANGE THIS LINE TO SWITCH STAGES:
            # Stage 1: docs = self.retrieve_basic(q)
            # Stage 2: docs = self.retrieve_with_cross_encoder(q)
            # Stage 3: docs = self.retrieve_with_mmr(q)
            docs = self.retrieve_with_mmr(q)  # CURRENTLY STAGE 3
            
            answer = self.generate(q, docs)
            contexts = [d[0] for d in docs]
            
            # Calculate metrics
            metrics = {
                'question_id': item['id'],
                'question': q,
                'ground_truth': ground_truth,
                'answer': answer,
                'context_precision': self.calculate_context_precision(q, contexts, ground_truth),
                'context_recall': self.calculate_context_recall(contexts, ground_truth),
                'faithfulness': self.calculate_faithfulness(answer, contexts),
                'answer_relevancy': self.calculate_answer_relevancy(q, answer)
            }
            results.append(metrics)
            
            print(f"\n✓ {item['id']}: Precision={metrics['context_precision']:.3f}, Recall={metrics['context_recall']:.3f}")
        
        # Save results
        df = pd.DataFrame(results)
        output_path = os.path.join(CONFIG['data']['output_folder'], 'semantic_ragas_metrics.csv')
        df.to_csv(output_path, index=False)
        
        # Summary
        print("\n" + "="*60)
        print("AVERAGE METRICS:")
        print(f"Context Precision: {df['context_precision'].mean():.3f}")
        print(f"Context Recall: {df['context_recall'].mean():.3f}")
        print(f"Faithfulness: {df['faithfulness'].mean():.3f}")
        print(f"Answer Relevancy: {df['answer_relevancy'].mean():.3f}")
        print(f"\n✓ Saved to {output_path}")
        print("="*60)
        
        return df

# MAIN
if __name__ == "__main__":
    rag = SemanticRAG(os.getenv("GROQ_API_KEY"))
    rag.load_docs()
    
    # Interactive chatbot
    print("\n" + "="*60)
    print("TELECOM RAG CHATBOT - Type 'bye' to exit and evaluate")
    print("="*60)
    
    qa_history = []
    
    while True:
        question = input("\nYou: ").strip()
        
        if question.lower() in ['bye', 'exit', 'quit']:
            print("\nExiting chatbot...")
            break
        
        if not question:
            continue
        
        # CHANGE THIS LINE TO SWITCH STAGES:
        # Stage 1: docs = rag.retrieve_basic(question)
        # Stage 2: docs = rag.retrieve_with_cross_encoder(question)
        # Stage 3: docs = rag.retrieve_with_mmr(question)
        
        docs = rag.retrieve_with_mmr(question)  # CURRENTLY STAGE 3
        
        answer = rag.generate(question, docs)
        print(f"\nBot: {answer}")
        
        qa_history.append({
            'question': question,
            'answer': answer,
            'top_3_docs': [d[0][:100] for d in docs[:3]]
        })
    
    # Save conversation
    if qa_history:
        df = pd.DataFrame(qa_history)
        conv_path = os.path.join(CONFIG['data']['output_folder'], 'semantic_conversation.csv')
        df.to_csv(conv_path, index=False)
        print(f"\n✓ Saved {len(qa_history)} Q&A pairs to {conv_path}")
    
    # Run RAGAS evaluation
    rag.evaluate_ragas()
