import time
import hashlib
import math
import psutil
from typing import Dict
from collections import OrderedDict
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# ---------------- CONFIG ----------------

MAX_CACHE_SIZE = 2000
TTL_SECONDS = 86400  # 24 hours
TOKEN_COST_PER_MILLION = 0.50
AVG_TOKENS_PER_REQUEST = 500

# ---------------- APP ----------------

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- LIGHTWEIGHT EMBEDDING ----------------

def generate_embedding(text: str):
    hash_bytes = hashlib.md5(text.encode()).digest()
    return [b / 255 for b in hash_bytes]

def cosine_similarity(vec1, vec2):
    dot = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = math.sqrt(sum(a * a for a in vec1))
    norm2 = math.sqrt(sum(b * b for b in vec2))
    return dot / (norm1 * norm2)

# ---------------- CACHE ----------------

class CacheEntry:
    def __init__(self, response, embedding):
        self.response = response
        self.embedding = embedding
        self.timestamp = time.time()
        self.last_access = time.time()

cache: Dict[str, CacheEntry] = OrderedDict()

analytics = {
    "totalRequests": 0,
    "cacheHits": 0,
    "cacheMisses": 0
}

# ---------------- UTILITIES ----------------

def get_md5_key(query: str):
    return hashlib.md5(query.encode()).hexdigest()

def remove_expired():
    now = time.time()
    expired_keys = [
        k for k, v in cache.items()
        if now - v.timestamp > TTL_SECONDS
    ]
    for k in expired_keys:
        del cache[k]

def evict_lru():
    while len(cache) > MAX_CACHE_SIZE:
        cache.popitem(last=False)

def simulate_llm(query: str):
    time.sleep(1.2)  # simulate latency for cache miss
    return f"Answer to: {query}"

# ---------------- ROUTES ----------------

@app.post("/")
def handle_query(data: dict):
    start = time.time()
    analytics["totalRequests"] += 1
    remove_expired()

    query = data["query"]
    key = get_md5_key(query)

    # 1️⃣ Exact Match
    if key in cache:
        entry = cache[key]
        entry.last_access = time.time()
        cache.move_to_end(key)
        analytics["cacheHits"] += 1
        latency = max(1, int((time.time() - start) * 1000))

        return {
            "answer": entry.response,
            "cached": True,
            "latency": latency,
            "cacheKey": key
        }

    # 2️⃣ Semantic Similarity
    query_embedding = generate_embedding(query)

    for cache_key, entry in cache.items():
        similarity = cosine_similarity(
            query_embedding,
            entry.embedding
        )

        if similarity > 0.95:
            analytics["cacheHits"] += 1
            entry.last_access = time.time()
            cache.move_to_end(cache_key)
            latency = max(1, int((time.time() - start) * 1000))

            return {
                "answer": entry.response,
                "cached": True,
                "latency": latency,
                "cacheKey": cache_key
            }

    # 3️⃣ Cache Miss
    analytics["cacheMisses"] += 1
    response = simulate_llm(query)

    new_embedding = generate_embedding(query)
    cache[key] = CacheEntry(response, new_embedding)
    evict_lru()

    latency = max(1, int((time.time() - start) * 1000))

    return {
        "answer": response,
        "cached": False,
        "latency": latency,
        "cacheKey": key
    }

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

