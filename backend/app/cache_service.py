"""
Cache Service for Embedding and Query Caching.

Implements:
1. LRU cache with TTL for embeddings
2. Query result caching for frequently asked questions
3. Semantic cache (find similar cached queries)

Target: Reduce embedding latency from ~200ms to <10ms for cached queries
"""
import logging
import time
import hashlib
import json
from typing import List, Dict, Any, Optional, Tuple
from collections import OrderedDict
from dataclasses import dataclass, field
from threading import Lock
import os

logger = logging.getLogger(__name__)

# Cache configuration
EMBEDDING_CACHE_MAX_SIZE = int(os.getenv("EMBEDDING_CACHE_MAX_SIZE", "10000"))
EMBEDDING_CACHE_TTL = int(os.getenv("EMBEDDING_CACHE_TTL", "3600"))  # 1 hour
QUERY_CACHE_MAX_SIZE = int(os.getenv("QUERY_CACHE_MAX_SIZE", "1000"))
QUERY_CACHE_TTL = int(os.getenv("QUERY_CACHE_TTL", "1800"))  # 30 minutes
SEMANTIC_CACHE_THRESHOLD = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.95"))  # Similarity threshold


@dataclass
class CacheEntry:
    """Cache entry with TTL tracking"""
    value: Any
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 0
    ttl: float = 3600.0
    
    def is_expired(self) -> bool:
        return time.time() - self.created_at > self.ttl
    
    def access(self) -> Any:
        self.last_accessed = time.time()
        self.access_count += 1
        return self.value


@dataclass
class CacheStats:
    """Cache statistics for monitoring"""
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    expirations: int = 0
    total_entries: int = 0
    memory_estimate_bytes: int = 0
    
    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "expirations": self.expirations,
            "total_entries": self.total_entries,
            "hit_rate": f"{self.hit_rate:.2%}",
            "memory_estimate_mb": f"{self.memory_estimate_bytes / 1024 / 1024:.2f}"
        }


class LRUCache:
    """Thread-safe LRU Cache with TTL support"""
    
    def __init__(self, max_size: int, default_ttl: float):
        self.max_size = max_size
        self.default_ttl = default_ttl
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = Lock()
        self.stats = CacheStats()
    
    def _hash_key(self, key: str) -> str:
        """Create consistent hash for cache key"""
        return hashlib.md5(key.encode()).hexdigest()
    
    def get(self, key: str) -> Optional[Any]:
        """Get value from cache, returns None if not found or expired"""
        hashed_key = self._hash_key(key)
        
        with self._lock:
            if hashed_key not in self._cache:
                self.stats.misses += 1
                return None
            
            entry = self._cache[hashed_key]
            
            if entry.is_expired():
                del self._cache[hashed_key]
                self.stats.expirations += 1
                self.stats.misses += 1
                return None
            
            # Move to end (most recently used)
            self._cache.move_to_end(hashed_key)
            self.stats.hits += 1
            return entry.access()
    
    def set(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
        """Set value in cache with optional custom TTL"""
        hashed_key = self._hash_key(key)
        ttl = ttl or self.default_ttl
        
        with self._lock:
            # Remove oldest entries if at capacity
            while len(self._cache) >= self.max_size:
                oldest_key = next(iter(self._cache))
                del self._cache[oldest_key]
                self.stats.evictions += 1
            
            self._cache[hashed_key] = CacheEntry(value=value, ttl=ttl)
            self._cache.move_to_end(hashed_key)
            self.stats.total_entries = len(self._cache)
    
    def delete(self, key: str) -> bool:
        """Delete entry from cache"""
        hashed_key = self._hash_key(key)
        
        with self._lock:
            if hashed_key in self._cache:
                del self._cache[hashed_key]
                self.stats.total_entries = len(self._cache)
                return True
            return False
    
    def clear(self) -> None:
        """Clear all entries from cache"""
        with self._lock:
            self._cache.clear()
            self.stats.total_entries = 0
    
    def cleanup_expired(self) -> int:
        """Remove all expired entries, returns count of removed entries"""
        removed = 0
        with self._lock:
            expired_keys = [
                key for key, entry in self._cache.items()
                if entry.is_expired()
            ]
            for key in expired_keys:
                del self._cache[key]
                removed += 1
                self.stats.expirations += 1
            self.stats.total_entries = len(self._cache)
        return removed
    
    def get_stats(self) -> CacheStats:
        """Get cache statistics"""
        return self.stats


class EmbeddingCache:
    """
    Specialized cache for text embeddings.
    
    Features:
    - LRU eviction with TTL
    - Batch get/set operations
    - Memory-efficient storage
    """
    
    def __init__(self):
        self._cache = LRUCache(
            max_size=EMBEDDING_CACHE_MAX_SIZE,
            default_ttl=EMBEDDING_CACHE_TTL
        )
        logger.info(f"Embedding cache initialized (max_size={EMBEDDING_CACHE_MAX_SIZE}, ttl={EMBEDDING_CACHE_TTL}s)")
    
    def _normalize_text(self, text: str) -> str:
        """Normalize text for consistent cache keys"""
        return " ".join(text.lower().split())
    
    def get(self, text: str) -> Optional[List[float]]:
        """Get cached embedding for text"""
        normalized = self._normalize_text(text)
        return self._cache.get(normalized)
    
    def set(self, text: str, embedding: List[float]) -> None:
        """Cache embedding for text"""
        normalized = self._normalize_text(text)
        self._cache.set(normalized, embedding)
    
    def get_batch(self, texts: List[str]) -> Tuple[Dict[str, List[float]], List[str]]:
        """
        Get cached embeddings for multiple texts.
        
        Returns:
            Tuple of (cached_results dict, uncached_texts list)
        """
        cached = {}
        uncached = []
        
        for text in texts:
            embedding = self.get(text)
            if embedding is not None:
                cached[text] = embedding
            else:
                uncached.append(text)
        
        return cached, uncached
    
    def set_batch(self, embeddings: Dict[str, List[float]]) -> None:
        """Cache multiple embeddings at once"""
        for text, embedding in embeddings.items():
            self.set(text, embedding)
    
    def clear(self) -> None:
        """Clear all cached embeddings"""
        self._cache.clear()
        logger.info("Embedding cache cleared")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        return self._cache.get_stats().to_dict()


class QueryCache:
    """
    Cache for query results (RAG responses).
    
    Features:
    - Exact match caching
    - Semantic similarity matching (optional)
    - Document-specific caching
    """
    
    def __init__(self):
        self._cache = LRUCache(
            max_size=QUERY_CACHE_MAX_SIZE,
            default_ttl=QUERY_CACHE_TTL
        )
        self._semantic_index: Dict[str, Tuple[str, List[float]]] = {}  # key -> (query, embedding)
        self._semantic_threshold = SEMANTIC_CACHE_THRESHOLD
        self._embedding_service = None  # Lazy loaded
        logger.info(f"Query cache initialized (max_size={QUERY_CACHE_MAX_SIZE}, ttl={QUERY_CACHE_TTL}s)")
    
    def _get_embedding_service(self):
        """Lazy load embedding client to avoid circular imports"""
        if self._embedding_service is None:
            from app.embedding_client import embedding_client
            self._embedding_service = embedding_client
        return self._embedding_service
    
    def _make_key(self, query: str, document_id: Optional[str] = None, collection_name: Optional[str] = None) -> str:
        """Create cache key from query parameters"""
        parts = [query.lower().strip()]
        if document_id:
            parts.append(f"doc:{document_id}")
        if collection_name:
            parts.append(f"col:{collection_name}")
        return "|".join(parts)
    
    def get(
        self, 
        query: str, 
        document_id: Optional[str] = None,
        collection_name: Optional[str] = None,
        use_semantic: bool = False
    ) -> Optional[Dict[str, Any]]:
        """
        Get cached query result.
        
        Args:
            query: Search query
            document_id: Optional document filter
            collection_name: Optional collection filter
            use_semantic: Whether to try semantic matching for cache hits
            
        Returns:
            Cached result or None
        """
        key = self._make_key(query, document_id, collection_name)
        
        # Try exact match first
        result = self._cache.get(key)
        if result is not None:
            logger.debug(f"Query cache hit (exact): {query[:50]}...")
            return result
        
        # Optionally try semantic match
        if use_semantic and self._semantic_index:
            try:
                query_embedding = self._get_embedding_service().generate_embedding(query)
                if query_embedding:
                    best_match = None
                    best_similarity = 0.0
                    
                    for cached_key, (cached_query, cached_embedding) in self._semantic_index.items():
                        # Quick similarity check using dot product
                        similarity = sum(a * b for a, b in zip(query_embedding, cached_embedding))
                        norm_q = sum(x * x for x in query_embedding) ** 0.5
                        norm_c = sum(x * x for x in cached_embedding) ** 0.5
                        if norm_q > 0 and norm_c > 0:
                            similarity = similarity / (norm_q * norm_c)
                        
                        if similarity > best_similarity and similarity >= self._semantic_threshold:
                            best_match = cached_key
                            best_similarity = similarity
                    
                    if best_match:
                        result = self._cache.get(best_match)
                        if result:
                            logger.debug(f"Query cache hit (semantic, sim={best_similarity:.3f}): {query[:50]}...")
                            return result
            except Exception as e:
                logger.debug(f"Semantic cache lookup failed: {e}")
        
        return None
    
    def set(
        self,
        query: str,
        result: Dict[str, Any],
        document_id: Optional[str] = None,
        collection_name: Optional[str] = None,
        enable_semantic: bool = True
    ) -> None:
        """
        Cache query result.
        
        Args:
            query: Search query
            result: Query result to cache
            document_id: Optional document filter
            collection_name: Optional collection filter
            enable_semantic: Whether to index for semantic matching
        """
        key = self._make_key(query, document_id, collection_name)
        self._cache.set(key, result)
        
        # Optionally add to semantic index
        if enable_semantic:
            try:
                query_embedding = self._get_embedding_service().generate_embedding(query)
                if query_embedding:
                    self._semantic_index[key] = (query, query_embedding)
            except Exception as e:
                logger.debug(f"Failed to add to semantic index: {e}")
    
    def invalidate_document(self, document_id: str) -> int:
        """Invalidate all cached queries for a document"""
        removed = 0
        keys_to_remove = []
        
        for key in list(self._cache._cache.keys()):
            if f"doc:{document_id}" in key:
                keys_to_remove.append(key)
        
        for key in keys_to_remove:
            if self._cache.delete(key):
                removed += 1
            if key in self._semantic_index:
                del self._semantic_index[key]
        
        return removed
    
    def clear(self) -> None:
        """Clear all cached query results"""
        self._cache.clear()
        self._semantic_index.clear()
        logger.info("Query cache cleared")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        stats = self._cache.get_stats().to_dict()
        stats["semantic_index_size"] = len(self._semantic_index)
        return stats


class LatencyTracker:
    """
    Track latency metrics for monitoring and optimization.
    
    Tracks:
    - P50, P95, P99 latencies
    - Cache hit rates
    - Component-level breakdowns
    """
    
    def __init__(self, window_size: int = 1000):
        self.window_size = window_size
        self._latencies: Dict[str, List[float]] = {}
        self._lock = Lock()
    
    def record(self, component: str, latency_ms: float) -> None:
        """Record a latency measurement"""
        with self._lock:
            if component not in self._latencies:
                self._latencies[component] = []
            
            self._latencies[component].append(latency_ms)
            
            # Keep only recent measurements
            if len(self._latencies[component]) > self.window_size:
                self._latencies[component] = self._latencies[component][-self.window_size:]
    
    def get_percentile(self, component: str, percentile: float) -> Optional[float]:
        """Get percentile latency for a component"""
        with self._lock:
            if component not in self._latencies or not self._latencies[component]:
                return None
            
            sorted_latencies = sorted(self._latencies[component])
            idx = int(len(sorted_latencies) * percentile / 100)
            return sorted_latencies[min(idx, len(sorted_latencies) - 1)]
    
    def get_stats(self, component: str) -> Dict[str, Any]:
        """Get latency statistics for a component"""
        with self._lock:
            if component not in self._latencies or not self._latencies[component]:
                return {}
            
            latencies = self._latencies[component]
            sorted_latencies = sorted(latencies)
            
            return {
                "count": len(latencies),
                "min_ms": min(latencies),
                "max_ms": max(latencies),
                "avg_ms": sum(latencies) / len(latencies),
                "p50_ms": sorted_latencies[len(sorted_latencies) // 2],
                "p95_ms": sorted_latencies[int(len(sorted_latencies) * 0.95)],
                "p99_ms": sorted_latencies[int(len(sorted_latencies) * 0.99)],
            }
    
    def get_all_stats(self) -> Dict[str, Dict[str, Any]]:
        """Get latency statistics for all components"""
        with self._lock:
            return {
                component: self.get_stats(component)
                for component in self._latencies
            }


# Singleton instances
embedding_cache = EmbeddingCache()
query_cache = QueryCache()
latency_tracker = LatencyTracker()


def get_cache_stats() -> Dict[str, Any]:
    """Get combined cache statistics"""
    return {
        "embedding_cache": embedding_cache.get_stats(),
        "query_cache": query_cache.get_stats(),
        "latency": latency_tracker.get_all_stats()
    }
