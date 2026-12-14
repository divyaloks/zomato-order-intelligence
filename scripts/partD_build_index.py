"""Rebuild the Part D persisted policy retrieval index.

Preferred mode: sentence-transformers + ChromaDB with cosine distance.
Offline mode: sklearn TF-IDF with L2 normalisation, persisted as joblib + JSON.
"""
from pathlib import Path
import json
import numpy as np
import joblib
from app.support import DOCS, INDEXED, VECT, MATRIX, DOC_CATEGORIES

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / 'chroma_store'
STORE.mkdir(exist_ok=True)
texts = [d['text'] for d in DOCS]
max_text = max(map(len, texts))
max_indexed = max(map(len, INDEXED))
# Recursive-character chunking check: all policy strings fit in a single 300-char chunk.
chunks_text = [t[i:i+300] for t in texts for i in range(0, len(t), 300)]
chunks_indexed = [t[i:i+300] for t in INDEXED for i in range(0, len(t), 300)]
assert len(chunks_text) == len(DOCS) and len(chunks_indexed) == len(DOCS)

vectors = MATRIX.toarray().astype('float32')
norms = np.linalg.norm(vectors, axis=1)
assert vectors.shape[0] == len(DOCS)
assert np.max(np.abs(norms - 1.0)) < 1e-6

mode = 'tfidf_l2_cosine_fallback'
filtered_output = []
try:
    from sentence_transformers import SentenceTransformer
    import chromadb
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    embeddings = model.encode(INDEXED, normalize_embeddings=True, convert_to_numpy=True)
    assert embeddings.shape[0] == len(DOCS)
    assert np.max(np.abs(np.linalg.norm(embeddings, axis=1) - 1.0)) < 1e-6
    client = chromadb.PersistentClient(path=str(STORE / 'chroma_db'))
    try:
        client.delete_collection('zomato_help_center')
    except Exception:
        pass
    collection = client.create_collection(
        name='zomato_help_center', metadata={'hnsw:space': 'cosine'})
    collection.add(ids=[d['doc_id'] for d in DOCS], documents=INDEXED,
                   embeddings=embeddings.tolist(),
                   metadatas=[{'category': c} for c in DOC_CATEGORIES])
    filtered = collection.query(query_embeddings=[embeddings[0].tolist()], n_results=5,
                                where={'category': 'RF'})
    filtered_output = list(zip(filtered['ids'][0], filtered['distances'][0]))
    mode = 'sentence-transformers/all-MiniLM-L6-v2 + ChromaDB cosine'
except Exception as exc:
    # Do not silently pretend that a sentence model or Chroma ran.
    joblib.dump({'vectorizer': VECT, 'matrix': MATRIX, 'documents': INDEXED,
                 'categories': DOC_CATEGORIES}, STORE / 'tfidf_cosine_index.joblib', compress=3)
    filtered_output = [(d['doc_id'], round(float((MATRIX[0] @ MATRIX.T).toarray()[0][i]), 6))
                       for i, d in enumerate(DOCS) if DOC_CATEGORIES[i] == 'RF'][:5]
    mode = f'tfidf_l2_cosine_fallback (optional model/index unavailable: {type(exc).__name__})'

metadata = {
    'collection': 'zomato_help_center', 'count': len(DOCS), 'distance': 'cosine',
    'embedding_mode': mode, 'vector_dimension': int(vectors.shape[1]),
    'max_unit_norm_error': float(np.max(np.abs(norms - 1.0))),
    'max_policy_text_chars': max_text, 'max_indexed_text_chars': max_indexed,
    'chunk_size': 300, 'policy_chunks': len(chunks_text),
    'indexed_string_chunks': len(chunks_indexed),
    'documents': INDEXED, 'categories': DOC_CATEGORIES,
    'metadata_filtered_refund_query': filtered_output,
}
(STORE / 'index_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
print(f"Index mode: {mode}")
print(f"Collection count={len(DOCS)}; vector dimension={vectors.shape[1]}; max unit-norm error={np.max(np.abs(norms-1)):.8f}")
print(f"Longest policy text={max_text}; longest indexed string={max_indexed}; chunks={len(chunks_text)}/{len(chunks_indexed)}")
print(f"Metadata-filtered RF query: {filtered_output}")
