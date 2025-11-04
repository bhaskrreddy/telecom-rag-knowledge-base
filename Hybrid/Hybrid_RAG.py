"""HYBRID SEARCH - STAGE-WISE
Stage 1: Basic Hybrid (BM25 + Semantic combined) (UNCOMMENTED)
Stage 2: + RRF (COMMENT TO DISABLE)
Stage 3: + Cross-Encoder (COMMENT TO DISABLE)
Stage 4: + MMR (COMMENT TO DISABLE)
"""
import os
import json
import pickle
from groq import Groq
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
import faiss
import numpy as np
import pandas as pd
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Load configuration
with open('config.json', 'r') as f:
    CONFIG = json.load(f)

# Create folders
os.makedirs(CONFIG['data']['output_folder'], exist_ok=True)
os.makedirs(CONFIG['data']['indexes_folder'], exist_ok=True)

class HybridRAG:
    def __init__(self, groq_key):
        self.groq = Groq(api_key=groq_key)
        self.encoder = SentenceTransformer(CONFIG['models']['embedding_model'])
        self.cross_encoder = CrossEncoder(CONFIG['models']['cross_encoder_model'])
        self.docs = []
        self.doc_ids = []
        self.bm25 = None
        self.faiss_index = None
    
    def load_docs(self, kb_path=None):
        """Load telecom KB and create/load indexes"""
        if kb_path is None:
            kb_path = CONFIG['data']['kb_file']
            
        bm25_file = os.path.join(CONFIG['data']['indexes_folder'], "hybrid_bm25.pkl")
        faiss_file = os.path.join(CONFIG['data']['indexes_folder'], "hybrid_faiss.index")
        meta_file = os.path.join(CONFIG['data']['indexes_folder'], "hybrid_meta.pkl")
        
        # Load or create indexes
        if os.path.exists(bm25_file) and os.path.exists(faiss_file) and os.path.exists(meta_file):
            print("Loading existing indexes...")
            with open(bm25_file, 'rb') as f:
                self.bm25 = pickle.load(f)
            self.faiss_index = faiss.read_index(faiss_file)
            with open(meta_file, 'rb') as f:
                meta = pickle.load(f)
                self.docs = meta['docs']
                self.doc_ids = meta['doc_ids']
            print(f"✓ Loaded {len(self.docs)} documents from indexes")
        else:
            print("Creating new indexes...")
            with open(kb_path) as f:
                for line in f:
                    item = json.loads(line)
                    self.docs.append(item['text'])
                    self.doc_ids.append(item['id'])
            
            # BM25
            tokenized = [d.lower().split() for d in self.docs]
            self.bm25 = BM25Okapi(tokenized)
            
            # Semantic
            embeddings = self.encoder.encode(self.docs, show_progress_bar=True)
            self.faiss_index = faiss.IndexFlatL2(embeddings.shape[1])
            self.faiss_index.add(embeddings.astype('float32'))
            
            # Save indexes
            with open(bm25_file, 'wb') as f:
                pickle.dump(self.bm25, f)
            faiss.write_index(self.faiss_index, faiss_file)
            with open(meta_file, 'wb') as f:
                pickle.dump({'docs': self.docs, 'doc_ids': self.doc_ids}, f)
            
            print(f"✓ Created and saved indexes with {len(self.docs)} documents")
    
    def bm25_search(self, query, k=None):
        if k is None:
            k = CONFIG['retrieval']['bm25_top_k']
        scores = self.bm25.get_scores(query.lower().split())
        top_idx = np.argsort(scores)[::-1][:k]
        return [(self.docs[i], scores[i]) for i in top_idx]
    
    def semantic_search(self, query, k=None):
        if k is None:
            k = CONFIG['retrieval']['semantic_top_k']
        q_emb = self.encoder.encode([query]).astype('float32')
        distances, indices = self.faiss_index.search(q_emb, k)
        return [(self.docs[i], 1/(1+distances[0][j])) for j, i in enumerate(indices[0])]
    
    # STAGE 1: BASIC HYBRID (Simple averaging)
    def retrieve_basic_hybrid(self, query, k=None):
        if k is None:
            k = CONFIG['retrieval']['top_k']
        bm25_res = self.bm25_search(query, k)
        sem_res = self.semantic_search(query, k)
        
        # Combine by taking union
        all_docs = {}
        for doc, score in bm25_res + sem_res:
            all_docs[doc] = all_docs.get(doc, 0) + score
        
        sorted_docs = sorted(all_docs.items(), key=lambda x: x[1], reverse=True)
        return sorted_docs[:k]
    
    # STAGE 2: RRF (COMMENT THIS FUNCTION TO DISABLE)
    def retrieve_with_rrf(self, query, k=None, k_param=None):
        if k is None:
            k = CONFIG['retrieval']['top_k']
        if k_param is None:
            k_param = CONFIG['retrieval']['rrf_k_param']
            
        bm25_res = self.bm25_search(query, k*2)
        sem_res = self.semantic_search(query, k*2)
        
        rrf_scores = {}
        for rank, (doc, _) in enumerate(bm25_res, 1):
            rrf_scores[doc] = rrf_scores.get(doc, 0) + 1/(k_param + rank)
        
        for rank, (doc, _) in enumerate(sem_res, 1):
            rrf_scores[doc] = rrf_scores.get(doc, 0) + 1/(k_param + rank)
        
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_docs[:k*2]  # Return more for next stage
    
    # STAGE 3: CROSS-ENCODER (COMMENT THIS FUNCTION TO DISABLE)
    def retrieve_with_cross_encoder(self, query, k=None):
        if k is None:
            k = CONFIG['retrieval']['top_k']
            
        candidates = self.retrieve_with_rrf(query, k)  # Change to retrieve_basic_hybrid if not using RRF
        
        doc_texts = [d[0] for d in candidates]
        pairs = [[query, doc] for doc in doc_texts]
        scores = self.cross_encoder.predict(pairs)
        
        reranked = sorted(zip(doc_texts, scores), key=lambda x: x[1], reverse=True)
        return reranked[:k*2]  # Return more for MMR
    
    # STAGE 4: MMR (COMMENT THIS FUNCTION TO DISABLE)
    def retrieve_with_mmr(self, query, k=None, lambda_param=None):
        if k is None:
            k = CONFIG['retrieval']['top_k']
        if lambda_param is None:
            lambda_param = CONFIG['retrieval']['mmr_lambda']
            
        candidates = self.retrieve_with_cross_encoder(query, k)  # Change to previous stage function
        doc_texts = [d[0] for d in candidates]
        
        q_emb = self.encoder.encode([query])[0]
        doc_embs = self.encoder.encode(doc_texts)
        
        selected_idx = []
        remaining = list(range(len(doc_texts)))
        
        sims = np.dot(doc_embs, q_emb)
        first = np.argmax(sims)
        selected_idx.append(first)
        remaining.remove(first)
        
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

# MAIN
if __name__ == "__main__":
    rag = HybridRAG(os.getenv("GROQ_API_KEY"))
    rag.load_docs()
    
    # Interactive chatbot
    print("\n" + "="*60)
    print("TELECOM HYBRID RAG CHATBOT - Type 'bye' to exit")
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
        # Stage 1: docs = rag.retrieve_basic_hybrid(question)
        # Stage 2: docs = rag.retrieve_with_rrf(question, k=5)[:5]
        # Stage 3: docs = rag.retrieve_with_cross_encoder(question, k=5)[:5]
        # Stage 4: docs = rag.retrieve_with_mmr(question)
        
        docs = rag.retrieve_with_mmr(question)  # CURRENTLY STAGE 4
        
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
        conv_path = os.path.join(CONFIG['data']['output_folder'], 'hybrid_conversation.csv')
        df.to_csv(conv_path, index=False)
        print(f"\n✓ Saved {len(qa_history)} Q&A pairs to {conv_path}")
