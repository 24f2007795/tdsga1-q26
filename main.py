import time
import hashlib
import psutil
from typing import Dict, List
from collections import OrderedDict
from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# CONFIGURATION
# -----------------------------

MAX_CACHE_SIZE = 2000
TTL_SECONDS = 86400  # 24 hours
TOKEN_COST_PER_MILLION = 0.50
AVG_TOKENS_PER_REQUEST = 500

# -----------------------------
# INITIALIZATION
# -----------------------------

app = FastAPI()
model = SentenceTransformer("all-MiniLM-L6-v2")

class QueryRequest(BaseModel):
    query: str
    application: str

# -----------------------------
# CACHE STRUCTURE
# -----------------------------

class CacheEntry:
    def __init__(self, response, embedding):
        self.response = response
        self.embedding = embedding
        self.timestamp = time.time()
        self.last_access = time.time()

cache: Dict[str, CacheEntry] = OrderedDict()

# -----------------------------
# ANALYTICS TRACKING
# -----------------------------

analytics = {
    "totalRequests": 0,
    "cacheHits": 0,
    "cacheMisses": 0
}

# -----------------------------
# UTILITY FUNCTIONS
# -----------------------------

def get_md5_key(query: str) -> str:
    return hashlib.md5(query.encode()).hexdigest()

def evict_if_needed():
    while len(cache) > MAX_CACHE_SIZE:
        cache.popitem(last=False)  # LRU eviction

def remove_expired():
    current_time = time.time()
    keys_to_delete = [
        key for key, entry in cache.items()
        if current_time - entry.timestamp > TTL_SECONDS
    ]
    for key in keys_to_delete:
        del cache[key]

def simulate_llm_call(query: str):
    time.sleep(1.2)  # simulate latency
    return f"Answer to: {query}"

# -----------------------------
# MAIN ENDPOINT
# -----------------------------

@app.post("/")
def handle_query(request: QueryRequest):
    start_time = time.time()
    analytics["totalRequests"] += 1
    remove_expired()

    query = request.query
    key = get_md5_key(query)

    # 1️⃣ Exact Match Caching
    if key in cache:
        entry = cache[key]
        entry.last_access = time.time()
        cache.move_to_end(key)
        analytics["cacheHits"] += 1
        latency = int((time.time() - start_time) * 1000)
        return {
            "answer": entry.response,
            "cached": True,
            "latency": latency,
            "cacheKey": key
        }

    # 2️⃣ Semantic Caching
    query_embedding = model.encode([query])
    for cache_key, entry in cache.items():
        similarity = cosine_similarity(
            query_embedding,
            entry.embedding
        )[0][0]

        if similarity > 0.95:
            analytics["cacheHits"] += 1
            entry.last_access = time.time()
            cache.move_to_end(cache_key)
            latency = int((time.time() - start_time) * 1000)
            return {
                "answer": entry.response,
                "cached": True,
                "latency": latency,
                "cacheKey": cache_key
            }

    # 3️⃣ Cache Miss → LLM Call
    analytics["cacheMisses"] += 1
    response = simulate_llm_call(query)

    new_embedding = model.encode([query])
    cache[key] = CacheEntry(response, new_embedding)
    evict_if_needed()

    latency = int((time.time() - start_time) * 1000)

    return {
        "answer": response,
        "cached": False,
        "latency": latency,
        "cacheKey": key
    }

# -----------------------------
# ANALYTICS ENDPOINT
# -----------------------------

@app.get("/analytics")
def get_analytics():
    total = analytics["totalRequests"]
    hits = analytics["cacheHits"]
    misses = analytics["cacheMisses"]

    hit_rate = hits / total if total else 0
    savings_tokens = hits * AVG_TOKENS_PER_REQUEST
    savings = (savings_tokens / 1_000_000) * TOKEN_COST_PER_MILLION

    memory_usage = psutil.Process().memory_info().rss / (1024 * 1024)

    return {
        "hitRate": round(hit_rate, 2),
        "totalRequests": total,
        "cacheHits": hits,
        "cacheMisses": misses,
        "cacheSize": len(cache),
        "costSavings": round(savings, 2),
        "savingsPercent": round(hit_rate * 100, 2),
        "memoryUsageMB": round(memory_usage, 2),
        "strategies": [
            "exact match",
            "semantic similarity",
            "LRU eviction",
            "TTL expiration"
        ]
    }

