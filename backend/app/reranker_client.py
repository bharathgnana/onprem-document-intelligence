"""
Reranker Service Client - HTTP client for the Reranker microservice.

Provides document reranking via the centralized Reranker Service.
"""
import logging
import os
from typing import List, Optional, Dict, Any
import httpx

logger = logging.getLogger(__name__)

# Configuration
RERANKER_SERVICE_URL = os.getenv("RERANKER_SERVICE_URL", "http://reranker-service:8300")
RERANKER_SERVICE_ENABLED = os.getenv("RERANKER_SERVICE_ENABLED", "true").lower() == "true"
RERANKER_SERVICE_TIMEOUT = int(os.getenv("RERANKER_SERVICE_TIMEOUT", "60"))


class RerankerServiceClient:
    """
    HTTP client for the Reranker Service microservice.
    
    Uses the centralized reranker service for document reranking.
    """
    
    def __init__(self):
        self.service_url = RERANKER_SERVICE_URL
        self.enabled = RERANKER_SERVICE_ENABLED
        self.timeout = RERANKER_SERVICE_TIMEOUT
        self._available: Optional[bool] = None
        self._model: Optional[str] = None
    
    async def check_health(self) -> bool:
        """Check if reranker service is available"""
        if not self.enabled:
            return False
        
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{self.service_url}/health")
                if response.status_code == 200:
                    data = response.json()
                    self._available = data.get("status") == "healthy"
                    self._model = data.get("model")
                    return self._available
        except Exception as e:
            logger.debug(f"Reranker service health check failed: {e}")
        
        self._available = False
        return False
    
    async def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Rerank documents for a query.
        
        Args:
            query: Search query
            documents: List of documents with 'id', 'content', and optional 'metadata'
            top_k: Number of top results to return
            
        Returns:
            List of reranked documents with added 'score' and 'rank' fields
        """
        if not documents:
            return []
        
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    f"{self.service_url}/rerank",
                    json={
                        "query": query,
                        "documents": documents,
                        "top_k": top_k
                    }
                )
                if response.status_code == 200:
                    data = response.json()
                    self._available = True
                    self._model = data.get("model")
                    return data.get("results", [])
                else:
                    logger.error(f"Reranker service returned {response.status_code}")
        except Exception as e:
            logger.error(f"Reranker service error: {e}")
            self._available = False
        
        # Return original order with basic scores if service fails
        return [
            {
                "id": doc.get("id", str(i)),
                "content": doc.get("content", ""),
                "score": 1.0 - (i / max(len(documents), 1)),
                "rank": i + 1,
                "metadata": doc.get("metadata")
            }
            for i, doc in enumerate(documents[:top_k])
        ]
    
    async def rerank_chunks(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        top_k: int = 10,
        content_key: str = "content"
    ) -> List[Dict[str, Any]]:
        """
        Convenience method to rerank chunk dictionaries.
        Preserves all original fields and adds score/rank.
        """
        if not chunks:
            return []
        
        # Convert to reranker format
        documents = [
            {
                "id": chunk.get("chunk_id", chunk.get("id", str(i))),
                "content": chunk.get(content_key, ""),
                "metadata": {k: v for k, v in chunk.items() if k not in ["id", "chunk_id", content_key]}
            }
            for i, chunk in enumerate(chunks)
        ]
        
        # Rerank
        results = await self.rerank(query, documents, top_k)
        
        # Merge back with original chunks
        chunk_map = {chunk.get("chunk_id", chunk.get("id", str(i))): chunk for i, chunk in enumerate(chunks)}
        
        final_results = []
        for result in results:
            chunk_id = result["id"]
            original = chunk_map.get(chunk_id, {})
            merged = {**original, "score": result["score"], "rank": result["rank"]}
            final_results.append(merged)
        
        return final_results
    
    @property
    def is_available(self) -> bool:
        """Check if microservice is available"""
        return self._available or False
    
    @property
    def current_model(self) -> str:
        """Get current model name"""
        return self._model or "cross-encoder/ms-marco-MiniLM-L-6-v2"


# Global singleton
reranker_client = RerankerServiceClient()
