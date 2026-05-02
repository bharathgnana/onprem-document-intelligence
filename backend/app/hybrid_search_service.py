"""
Hybrid Search Service combining Elasticsearch (keyword) and pgvector (vector) search.
Provides comprehensive retrieval by combining semantic and keyword matching.

Enhanced with:
- Cross-Encoder Reranking for improved precision
- Query caching for latency optimization
- Latency tracking for P95 monitoring
"""
import logging
import os
import time
from typing import List, Dict, Any, Optional
from app.rag_service import rag_service
from app.elasticsearch_service import elasticsearch_service
from app.config import settings

logger = logging.getLogger(__name__)

# Reranking configuration
RERANKER_ENABLED = os.getenv("RERANKER_ENABLED", "true").lower() == "true"
RERANKER_CANDIDATES = int(os.getenv("RERANKER_CANDIDATES", "50"))  # Candidates to consider
USE_QUERY_CACHE = os.getenv("USE_QUERY_CACHE", "true").lower() == "true"


class HybridSearchService:
    """
    Hybrid search service that combines:
    - Vector search (pgvector/PostgreSQL) for semantic similarity
    - Keyword search (Elasticsearch) for exact matches and phrases
    - Cross-encoder reranking for improved precision
    
    Uses Reciprocal Rank Fusion (RRF) to combine results, then reranks with cross-encoder.
    """
    
    def __init__(self):
        """Initialize hybrid search service"""
        self.vector_weight = float(getattr(settings, 'VECTOR_SEARCH_WEIGHT', 0.6))
        self.keyword_weight = float(getattr(settings, 'KEYWORD_SEARCH_WEIGHT', 0.4))
        self.rrf_k = int(getattr(settings, 'RRF_K', 60))  # RRF constant
        self.reranker = None  # Lazy-loaded
        self.reranker_enabled = RERANKER_ENABLED
        self.reranker_candidates = RERANKER_CANDIDATES
        self.use_query_cache = USE_QUERY_CACHE
        self._query_cache = None  # Lazy-loaded
        self._latency_tracker = None  # Lazy-loaded
        
        logger.info(f"Hybrid search initialized: vector_weight={self.vector_weight}, keyword_weight={self.keyword_weight}, reranker={self.reranker_enabled}, cache={self.use_query_cache}")
    
    def _get_cache_services(self):
        """Lazy load cache services to avoid circular imports"""
        if self._query_cache is None and self.use_query_cache:
            try:
                from app.cache_service import query_cache, latency_tracker
                self._query_cache = query_cache
                self._latency_tracker = latency_tracker
            except ImportError:
                logger.debug("Cache service not available")
        return self._query_cache, self._latency_tracker
    
    def _record_latency(self, component: str, latency_ms: float):
        """Record latency measurement"""
        _, tracker = self._get_cache_services()
        if tracker:
            tracker.record(component, latency_ms)
    
    def _reciprocal_rank_fusion(
        self,
        vector_results: List[Dict[str, Any]],
        keyword_results: List[Dict[str, Any]],
        k: int
    ) -> List[Dict[str, Any]]:
        """
        Combine results using Reciprocal Rank Fusion (RRF).
        
        RRF Score = sum(1 / (k + rank)) for each result in both lists
        
        Args:
            vector_results: Results from vector search
            keyword_results: Results from keyword search
            k: RRF constant (typically 60)
            
        Returns:
            Combined and ranked results
        """
        # Create score dictionaries
        scores = {}
        
        # Add vector search results
        for rank, result in enumerate(vector_results, start=1):
            result_id = self._get_result_id(result)
            if result_id not in scores:
                scores[result_id] = {
                    'result': result,
                    'vector_score': 0.0,
                    'keyword_score': 0.0,
                    'combined_score': 0.0
                }
            scores[result_id]['vector_score'] = (1.0 / (self.rrf_k + rank)) * self.vector_weight
        
        # Add keyword search results
        for rank, result in enumerate(keyword_results, start=1):
            result_id = self._get_result_id(result)
            if result_id not in scores:
                scores[result_id] = {
                    'result': result,
                    'vector_score': 0.0,
                    'keyword_score': 0.0,
                    'combined_score': 0.0
                }
            scores[result_id]['keyword_score'] = (1.0 / (self.rrf_k + rank)) * self.keyword_weight
        
        # Calculate combined scores
        for result_id, data in scores.items():
            data['combined_score'] = data['vector_score'] + data['keyword_score']
        
        # Sort by combined score (descending)
        sorted_results = sorted(
            scores.values(),
            key=lambda x: x['combined_score'],
            reverse=True
        )
        
        # Return top k results with metadata
        return [
            {
                **result_data['result'],
                'vector_score': result_data['vector_score'],
                'keyword_score': result_data['keyword_score'],
                'combined_score': result_data['combined_score']
            }
            for result_data in sorted_results[:k]
        ]
    
    def _get_result_id(self, result: Dict[str, Any]) -> str:
        """Generate unique ID for a result"""
        doc_id = result.get('document_id', result.get('metadata', {}).get('document_id', ''))
        chunk_idx = result.get('chunk_index', result.get('metadata', {}).get('chunk_index', 0))
        return f"{doc_id}_chunk_{chunk_idx}"
    
    def _normalize_vector_results(self, vector_results: List[Any]) -> List[Dict[str, Any]]:
        """Normalize vector search results to common format"""
        normalized = []
        for result in vector_results:
            if hasattr(result, 'page_content'):
                # LangChain Document object
                normalized.append({
                    'text': result.page_content,
                    'document_id': result.metadata.get('document_id', ''),
                    'chunk_index': result.metadata.get('chunk_index', 0),
                    'page': result.metadata.get('page', 0),
                    'similarity_score': result.metadata.get('similarity_score', 0.0),
                    'metadata': result.metadata
                })
            elif isinstance(result, dict):
                # Already a dictionary
                normalized.append(result)
        return normalized
    
    async def hybrid_search(
        self,
        query: str,
        document_id: Optional[str] = None,
        collection_name: Optional[str] = None,
        k: int = 10,
        vector_k: Optional[int] = None,
        keyword_k: Optional[int] = None,
        use_cache: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Perform hybrid search combining vector and keyword search.
        
        Args:
            query: Search query
            document_id: Optional specific document ID
            collection_name: Collection/namespace name
            k: Total number of results to return
            vector_k: Number of vector results to retrieve (default: k * 2)
            keyword_k: Number of keyword results to retrieve (default: k * 2)
            use_cache: Whether to check/update query cache
            
        Returns:
            List of combined and ranked results
        """
        start_time = time.time()
        
        try:
            logger.info(f"Performing hybrid search for query: {query}")
            
            # Check query cache first
            query_cache, _ = self._get_cache_services()
            if use_cache and query_cache:
                cached = query_cache.get(query, document_id, collection_name, use_semantic=True)
                if cached is not None:
                    latency_ms = (time.time() - start_time) * 1000
                    self._record_latency("hybrid_search_cache_hit", latency_ms)
                    logger.debug(f"Query cache hit: {query[:50]}... ({latency_ms:.1f}ms)")
                    return cached
            
            # Determine how many results to get from each system
            vector_k = vector_k or (k * 2)
            keyword_k = keyword_k or (k * 2)
            
            # Perform vector search (semantic similarity)
            vector_results = []
            try:
                if collection_name:
                    vector_results = rag_service.search_document(
                        query=query,
                        document_id=document_id or '',
                        collection_name=collection_name,
                        k=vector_k
                    )
                else:
                    # Fallback to main collection search
                    vector_results = rag_service.search(query, limit=vector_k)
                
                vector_results = self._normalize_vector_results(vector_results)
                logger.info(f"Vector search returned {len(vector_results)} results")
            except Exception as e:
                logger.warning(f"Vector search failed: {e}")
            
            # Perform keyword search (exact matches, phrases)
            keyword_results = []
            try:
                keyword_results = elasticsearch_service.search_keywords(
                    query=query,
                    document_id=document_id,
                    k=keyword_k
                )
                logger.info(f"Keyword search returned {len(keyword_results)} results")
            except Exception as e:
                logger.warning(f"Keyword search failed: {e}")
            
            # Combine results using RRF
            if vector_results or keyword_results:
                # Get more candidates for reranking
                rrf_k = self.reranker_candidates if self.reranker_enabled else k
                
                combined_results = self._reciprocal_rank_fusion(
                    vector_results,
                    keyword_results,
                    k=rrf_k
                )
                logger.info(f"RRF fusion returned {len(combined_results)} candidates")
                
                # Apply cross-encoder reranking if enabled
                if self.reranker_enabled and len(combined_results) > k:
                    try:
                        if self.reranker is None:
                            from app.reranker_client import reranker_client
                            self.reranker = reranker_client
                            logger.info("Using reranker microservice client")
                        
                        # Use reranker client
                        import asyncio
                        combined_results = asyncio.get_event_loop().run_until_complete(
                            self.reranker.rerank_chunks(
                                query=query,
                                chunks=combined_results,
                                top_k=k
                            )
                        )
                        logger.info(f"Reranking complete: {len(combined_results)} final results")
                    except Exception as e:
                        logger.warning(f"Reranking failed, using RRF order: {e}")
                        combined_results = combined_results[:k]
                else:
                    combined_results = combined_results[:k]
                
                # Cache the results
                if use_cache and query_cache and combined_results:
                    query_cache.set(query, combined_results, document_id, collection_name)
                
                latency_ms = (time.time() - start_time) * 1000
                self._record_latency("hybrid_search", latency_ms)
                logger.info(f"Hybrid search returned {len(combined_results)} results ({latency_ms:.1f}ms)")
                return combined_results
            else:
                latency_ms = (time.time() - start_time) * 1000
                self._record_latency("hybrid_search_empty", latency_ms)
                logger.warning("No results from either search system")
                return []
                
        except Exception as e:
            logger.error(f"Error in hybrid search: {str(e)}", exc_info=True)
            # Fallback to vector search only
            try:
                if collection_name:
                    results = rag_service.search_document(
                        query=query,
                        document_id=document_id or '',
                        collection_name=collection_name,
                        k=k
                    )
                    return self._normalize_vector_results(results)
                else:
                    results = rag_service.search(query, limit=k)
                    return self._normalize_vector_results(results)
            except:
                return []
    
    async def index_document_hybrid(
        self,
        document_id: str,
        chunks: List[Dict[str, Any]],
        collection_name: str,
        original_filename: str = None,
        document_type: str = None,
        uploaded_at: str = None
    ) -> bool:
        """
        Index document in both pgvector (vector) and Elasticsearch (keyword).
        
        Args:
            document_id: Document identifier
            chunks: List of chunk dictionaries
            collection_name: Collection/namespace name
            original_filename: Original filename
            document_type: Document type
            uploaded_at: Upload timestamp
            
        Returns:
            bool: Success status (True if at least one system succeeds)
        """
        vector_success = False
        keyword_success = False
        
        # Index in pgvector (vector search)
        try:
            # This is already handled by rag_service.process_document
            # But we can also index chunks directly if needed
            vector_success = True
            logger.info(f"Vector indexing handled by RAG service (pgvector) for document {document_id}")
        except Exception as e:
            logger.error(f"Vector indexing failed: {e}")
        
        # Index in Elasticsearch (keyword search)
        try:
            keyword_success = elasticsearch_service.index_document_chunks(
                document_id=document_id,
                chunks=chunks,
                original_filename=original_filename,
                document_type=document_type,
                uploaded_at=uploaded_at
            )
            logger.info(f"Keyword indexing {'succeeded' if keyword_success else 'failed'} for document {document_id}")
        except Exception as e:
            logger.error(f"Keyword indexing failed: {e}")
        
        return vector_success or keyword_success  # Success if at least one works


# Create singleton instance
hybrid_search_service = HybridSearchService()

