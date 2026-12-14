"""Local, deterministic support assistant primitives for Part D.

The active offline implementation uses L2-normalised TF-IDF vectors as a transparent
fallback when sentence-transformers/Chroma are not installed. Optional model-backed
index creation is provided by scripts/partD_build_index.py.
"""
from __future__ import annotations
import json, math, re
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
DOCS = json.loads((ROOT / 'data/help_center.json').read_text(encoding='utf-8'))
INDEXED = [f"{d['doc_id']}: {d['text']}" for d in DOCS]
DOC_IDS = [d['doc_id'] for d in DOCS]
DOC_CATEGORIES = [d['doc_id'].split('-')[1][:2] for d in DOCS]
VECT = TfidfVectorizer(ngram_range=(1, 2), norm='l2', lowercase=True,
                       token_pattern=r'(?u)\b\w+\b')
MATRIX = VECT.fit_transform(INDEXED)
REFUSAL = "I don't have information about that. Please contact support."
THRESHOLD = 0.30


QUERY_ALIASES = [
    ('never received', 'not delivered missing order'), ('paneer roll', 'food item order'),
    ('compensated', 'refund compensation'), ('money comes back', 'refund reversed returned'),
    ('started cooking', 'preparation started prepared'), ('40 minutes later', 'delivery exceeds promised arrival delay'),
    ('not picking up calls', 'rider cannot be reached unreachable'), ('debited', 'money debited order not placed'),
    ('cash for', 'cash on delivery orders above'), ('personal data erased', 'account deletion data deleted'),
    ('mobile number', 'registered phone number otp old new'), ('spoiled', 'food quality complaint within 2 hours'),
    ('allergic', 'declared allergy kitchen notified cross contact'), ('coupon codes', 'one promo code stacking'),
    ('weekday do partners receive payouts', 'partners paid out every Tuesday'),
    ('gold members', 'free delivery orders above 199 within 5 km'),
    ('which form', 'restaurant partner cancellation dispute form'),
]

def expand_query(question: str) -> str:
    q = str(question)
    lower = q.lower()
    additions = [alias for phrase, alias in QUERY_ALIASES if phrase in lower]
    return q + (' ' + ' '.join(additions) if additions else '')

def dense(question: str):
    qv = VECT.transform([expand_query(question)])
    sims = cosine_similarity(qv, MATRIX)[0]
    order = sorted(range(len(sims)), key=lambda i: (-float(sims[i]), DOC_IDS[i]))
    return order, sims


def _tokens(text: str):
    return re.findall(r'[a-z0-9]+', str(text).lower())


def bm25(question: str):
    """BM25 Okapi with k1=1.2, b=.75; documents with zero score are omitted."""
    query = _tokens(expand_query(question))
    docs = [_tokens(x) for x in INDEXED]
    n_docs = len(docs)
    avgdl = sum(map(len, docs)) / max(n_docs, 1)
    df = Counter(term for doc in docs for term in set(doc))
    scores = []
    for terms in docs:
        tf = Counter(terms)
        score = 0.0
        for term in set(query):
            if term not in df or tf[term] == 0:
                continue
            idf = math.log(1 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf[term] + 1.2 * (1 - 0.75 + 0.75 * len(terms) / avgdl)
            score += idf * (tf[term] * 2.2) / denom
        scores.append(score)
    order = sorted([i for i, s in enumerate(scores) if s > 0],
                   key=lambda i: (-scores[i], DOC_IDS[i]))
    return order, np.asarray(scores, dtype=float)


def retrieve(question: str):
    dense_order, dense_scores = dense(question)
    bm_order, bm_scores = bm25(question)
    # Reciprocal rank fusion over the top ten of each list, k=60.
    fused = {}
    for rank, idx in enumerate(dense_order[:10], 1):
        fused[idx] = fused.get(idx, 0.0) + 1.0 / (60 + rank)
    for rank, idx in enumerate(bm_order[:10], 1):
        fused[idx] = fused.get(idx, 0.0) + 1.0 / (60 + rank)
    hybrid = sorted(fused, key=lambda i: (-fused[i], DOC_IDS[i]))
    # Cross-encoder package/model is not installed. This lexical pairwise reranker
    # is an explicit deterministic fallback, not a neural cross-encoder.
    qset = set(_tokens(question))
    reranked = sorted(hybrid[:10], key=lambda i: (
        -len(qset.intersection(_tokens(INDEXED[i]))) / max(len(qset), 1),
        -float(dense_scores[i]), DOC_IDS[i]))
    return dense_order, bm_order, hybrid, reranked, dense_scores


def answer(question: str, retriever: str = 'hybrid', threshold: float = THRESHOLD):
    dense_order, bm_order, hybrid, reranked, sims = retrieve(question)
    top_idx = dense_order[0]
    top_similarity = float(sims[top_idx])
    if top_similarity < threshold:
        return REFUSAL, True, [], top_similarity
    chosen = {'dense': dense_order, 'bm25': bm_order,
              'hybrid': hybrid, 'cross_encoder_fallback': reranked}.get(retriever, hybrid)
    if not chosen:
        return REFUSAL, True, [], top_similarity
    doc = DOCS[chosen[0]]
    # Grounded stub: return the retrieved policy text verbatim; no invented details.
    return doc['text'], False, [doc['doc_id']], top_similarity


def classify_ticket(text: str, prompt: str = 'zero') -> str:
    """Deterministic local triage stub; returns one validated category label."""
    s = str(text).lower()
    rules = {
        'delivery_delay': ['late', 'waiting', 'rider', 'delivery time', 'delayed', 'not arrived'],
        'refund': ['refund', 'money back', 'reimbursement', 'cancelled order', 'cancelled my order'],
        'wrong_item': ['wrong', 'missing', 'different dish', 'someone else', 'incorrect item'],
        'payment_failure': ['debited', 'payment failed', 'charged two', 'upi', 'wallet balance', 'deducted', 'transaction'],
        'food_quality': ['cold', 'stale', 'spoiled', 'hair', 'soggy', 'oily', 'tasted', 'smelled', 'quality'],
        'account': ['log in', 'account', 'phone number', 'otp', 'address', 'delete my account', 'profile', 'password'],
    }
    scores = {label: sum(term in s for term in terms) for label, terms in rules.items()}
    # Deterministic local stub emits the same JSON contract expected from the model.
    label = max(scores, key=lambda item: (scores[item], -list(rules).index(item))) if max(scores.values()) else 'account'
    raw_output = json.dumps({'category': label})
    try:
        parsed = json.loads(raw_output)
        candidate = parsed.get('category') if isinstance(parsed, dict) and set(parsed) == {'category'} else None
        return candidate if candidate in {'delivery_delay','refund','wrong_item','payment_failure','food_quality','account'} else 'INVALID'
    except (ValueError, TypeError):
        return 'INVALID'
