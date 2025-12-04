import pickle
from pathlib import Path
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from nltk.tokenize import wordpunct_tokenize, sent_tokenize
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
from typing import List, Dict, Tuple
import os

os.environ.setdefault("USE_SAFETENSORS", "1")
MODEL_NAME = "microsoft/biogpt"
# MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

def load_data(data_path: str = "processed_data/processed_records.pkl") -> List[Dict]:
    path = Path(data_path)
    with open(path, 'rb') as f:
        return pickle.load(f)
    
def chunk_text(text: str, max_tokens: int = 100) -> List[str]:
    if not text.strip():
        return []
    
    sentences = sent_tokenize(text)
    chunks = []
    current = ""
    
    for sent in sentences:
        if len((current + " " + sent).split()) < max_tokens:
            current += " " + sent if current else sent
        else:
            if current:
                chunks.append(current.strip())
            current = sent
    
    if current:
        chunks.append(current.strip())
    
    return chunks if chunks else [text]

def build_indexes(
    data: List[Dict],
    index_dir: str = "indexes",
    embed_model_name: str = "all-mpnet-base-v2",
    chunk_size: int = 100
) -> Tuple[BM25Okapi, faiss.Index, np.ndarray, SentenceTransformer, List[Dict]]:
    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    
    # Chunk documents
    all_chunks = []
    chunk_metadata = []
    
    for doc_idx, record in enumerate(data):
        text = ' '.join(record.get('full_text', '').split()).strip()
        if not text:
            continue
        
        chunks = chunk_text(text, max_tokens=chunk_size)
        
        for chunk_idx, chunk_text in enumerate(chunks):
            all_chunks.append(chunk_text)
            chunk_metadata.append({
                "doc_id": doc_idx,
                "record_id": record.get('record_id', f'doc_{doc_idx}'),
                "text": chunk_text
            })
    
    # BM25 index
    tokenized = [wordpunct_tokenize(t.lower()) for t in all_chunks]
    bm25 = BM25Okapi(tokenized)
    with open(index_dir / "bm25.pkl", 'wb') as f:
        pickle.dump(bm25, f)
    
    # FAISS index
    model = SentenceTransformer(embed_model_name)
    embeddings = model.encode(all_chunks, show_progress_bar=True, convert_to_numpy=True)
    embeddings = embeddings.astype('float32')
    faiss.normalize_L2(embeddings)
    
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    
    faiss.write_index(index, str(index_dir / "faiss.bin"))
    np.save(index_dir / "embeddings.npy", embeddings)
    with open(index_dir / "chunk_metadata.pkl", 'wb') as f:
        pickle.dump(chunk_metadata, f)
    with open(index_dir / "original_records.pkl", 'wb') as f:
        pickle.dump(data, f)
    
    return bm25, index, embeddings, model, chunk_metadata


def load_indexes(
    index_dir: str = "indexes",
    embed_model_name: str = "all-mpnet-base-v2"
) -> Tuple[BM25Okapi, faiss.Index, np.ndarray, SentenceTransformer, List[Dict], List[Dict]]:
    index_dir = Path(index_dir)
    
    with open(index_dir / "bm25.pkl", 'rb') as f:
        bm25 = pickle.load(f)
    
    index = faiss.read_index(str(index_dir / "faiss.bin"))
    embeddings = np.load(index_dir / "embeddings.npy").astype('float32')
    model = SentenceTransformer(embed_model_name)
    
    with open(index_dir / "chunk_metadata.pkl", 'rb') as f:
        chunk_metadata = pickle.load(f)
    
    with open(index_dir / "original_records.pkl", 'rb') as f:
        original_records = pickle.load(f)
    
    return bm25, index, embeddings, model, chunk_metadata, original_records

def retrieve(
    query: str,
    bm25: BM25Okapi,
    index: faiss.Index,
    embeddings: np.ndarray,
    model: SentenceTransformer,
    chunk_metadata: List[Dict],
    original_records: List[Dict],
    top_k: int = 5,
    alpha: float = 0.5
) -> List[Dict]:
    # BM25
    q_tokens = wordpunct_tokenize(query.lower())
    bm25_scores = bm25.get_scores(q_tokens)
    bm25_top_idx = np.argsort(bm25_scores)[::-1][:top_k * 2]
    
    # FAISS
    q_emb = model.encode([query], convert_to_numpy=True).astype('float32')
    faiss.normalize_L2(q_emb)
    distances, indices = index.search(q_emb, top_k * 2)
    
    # Combine
    candidate_idx = list(dict.fromkeys(list(bm25_top_idx) + list(indices[0])))
    
    # Normalize and combine scores
    bm25_vals = np.array([bm25_scores[i] for i in candidate_idx], dtype='float32')
    bm25_norm = (bm25_vals - bm25_vals.min()) / (bm25_vals.max() - bm25_vals.min() + 1e-8)
    
    dense_map = {int(idx): float(dist) for idx, dist in zip(indices[0], distances[0])}
    dense_vals = np.array([dense_map.get(int(i), 0.0) for i in candidate_idx], dtype='float32')
    dense_norm = (dense_vals - dense_vals.min()) / (dense_vals.max() - dense_vals.min() + 1e-8)
    
    combined = alpha * dense_norm + (1.0 - alpha) * bm25_norm
    top_pos = np.argsort(combined)[::-1][:top_k]
    top_chunk_indices = [int(candidate_idx[p]) for p in top_pos]
    
    # Map to original records
    seen_doc_ids = set()
    results = []
    
    for chunk_idx in top_chunk_indices:
        if chunk_idx >= len(chunk_metadata):
            continue
        
        meta = chunk_metadata[chunk_idx]
        doc_id = meta.get('doc_id')
        
        if doc_id not in seen_doc_ids and doc_id < len(original_records):
            seen_doc_ids.add(doc_id)
            record = original_records[doc_id].copy()
            record['retrieved_chunk'] = meta.get('text', '')
            results.append(record)
    
    return results

_qa_pipeline = None
_generative_model = None
_generative_tokenizer = None

def get_qa_pipeline():
    global _qa_pipeline
    if _qa_pipeline is None:
        device = 0 if torch.cuda.is_available() else -1
        _qa_pipeline = pipeline(
            "question-answering",
            model="distilbert-base-cased-distilled-squad",
            device=device,
            model_kwargs={"use_safetensors": True}
        )
    return _qa_pipeline


def get_generative_model(model_name: str = "microsoft/biogpt"):
    global _generative_model, _generative_tokenizer
    if _generative_model is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_safetensors=True)
        model = AutoModelForCausalLM.from_pretrained(model_name, use_safetensors=True)
        model.to(device)
        model.eval()
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        _generative_tokenizer = tokenizer
        _generative_model = model
    return _generative_model, _generative_tokenizer


def generate_with_llm(prompt: str, max_new_tokens: int = 200) -> str:
    model, tokenizer = get_generative_model(model_name=MODEL_NAME)
    device = next(model.parameters()).device
    
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    input_length = inputs['input_ids'].shape[1]
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.3,  # Higher for more diverse output
            top_p=0.8,
            top_k=50,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3  # Prevent repeating phrases
        )
    
    generated_ids = outputs[0][input_length:]
    generated = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    
    return generated


def generate_answer(query: str, contexts: List[Dict]) -> Tuple[str, List[str]]:
    qa_pipe = get_qa_pipeline()
    candidates = []
    
    for ctx in contexts:
        text = ctx.get('retrieved_chunk', ctx.get('full_text', ''))        
        out = qa_pipe(question=query, context=text[:512])
        if out.get('score', 0.0) > 0.05:
            candidates.append({
                "snippet": out.get('answer', '').strip(),
                "score": out.get('score', 0.0)
            })
    
    if not candidates:
        return "No answer found.", []
    
    candidates = sorted(candidates, key=lambda x: x['score'], reverse=True)[:3]
    
    evidence = "\n".join([f"{c['snippet']}" for c in candidates])
    prompt = f"Context:\n{evidence}\n\nQuestion: {query}\n\nAnswer:"
    generated = generate_with_llm(prompt, max_new_tokens=250)
    return generated

def query(
    question: str,
    data_path: str = "processed_data/processed_records.pkl",
    index_dir: str = "indexes",
    top_k: int = 5,
    alpha: float = 0.5
) -> Tuple[str, List[Dict]]:
    data = load_data(data_path)
    idx_dir = Path(index_dir)
    if (idx_dir / "bm25.pkl").exists() and (idx_dir / "faiss.bin").exists():
        bm25, index, embeddings, model, chunk_metadata, original_records = load_indexes(index_dir)
    else:
        bm25, index, embeddings, model, chunk_metadata = build_indexes(data, index_dir=index_dir)
        original_records = data
    
    contexts = retrieve(
        question, bm25, index, embeddings, model,
        chunk_metadata, original_records, top_k=top_k, alpha=alpha
    )
    
    answer = generate_answer(question, contexts)
    return answer, contexts

if __name__ == "__main__":
    question = "What are the symptoms of heart failure?"
    answer, contexts = query(question)
    print(f"\nQuery: {question}\n")
    print(f"Answer: {answer}\n")
    print(f"Retrieved {len(contexts)} documents")
