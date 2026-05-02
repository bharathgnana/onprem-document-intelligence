"""
Embedding Service Client - HTTP client for the Embedding microservice.

Provides embedding generation via the centralized Embedding Service.
"""
import logging
import os
from typing import List, Optional, Dict, Any
import httpx

logger = logging.getLogger(__name__)

# Configuration
EMBEDDING_SERVICE_URL = os.getenv("EMBEDDING_SERVICE_URL", "http://embedding-service:8200")
EMBEDDING_SERVICE_ENABLED = os.getenv("EMBEDDING_SERVICE_ENABLED", "true").lower() == "true"
EMBEDDING_SERVICE_TIMEOUT = int(os.getenv("EMBEDDING_SERVICE_TIMEOUT", "60"))


class EmbeddingServiceClient:
    """
    HTTP client for the Embedding Service microservice.
    
    Uses the centralized embedding service for text embeddings.
    """
    
    def __init__(self):
        self.service_url = EMBEDDING_SERVICE_URL
        self.enabled = EMBEDDING_SERVICE_ENABLED
        self.timeout = EMBEDDING_SERVICE_TIMEOUT
        self._available: Optional[bool] = None
        self._dimension: Optional[int] = None
        self._model: Optional[str] = None
    
    async def check_health(self) -> bool:
        """Check if embedding service is available"""
        if not self.enabled:
            return False
        
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{self.service_url}/health")
                if response.status_code == 200:
                    data = response.json()
                    self._available = data.get("status") == "healthy"
                    self._dimension = data.get("dimension") or self._dimension
                    return self._available
        except Exception as e:
            logger.debug(f"Embedding service health check failed: {e}")
        
        self._available = False
        return False
    
    async def get_model_info(self) -> Dict[str, Any]:
        """Get model information from embedding service"""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{self.service_url}/model/info")
                if response.status_code == 200:
                    data = response.json()
                    self._model = data.get("model")
                    self._dimension = data.get("dimension")
                    return data
        except Exception as e:
            logger.warning(f"Failed to get embedding model info: {e}")
        return {}
    
    async def embed(self, text: str, use_cache: bool = True) -> List[float]:
        """
        Generate embedding for text using the Embedding Service.
        """
        if not text or not text.strip():
            return []
        
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(
                    f"{self.service_url}/embed",
                    json={"text": text, "use_cache": use_cache}
                )
                if response.status_code == 200:
                    data = response.json()
                    self._available = True
                    self._dimension = data.get("dimension")
                    return data.get("embedding", [])
                else:
                    logger.error(f"Embedding service returned {response.status_code}")
        except Exception as e:
            logger.error(f"Embedding service error: {e}")
            self._available = False
        
        return []
    
    async def embed_batch(self, texts: List[str], use_cache: bool = True) -> List[List[float]]:
        """
        Generate embeddings for multiple texts.
        Uses batch API for efficiency.
        """
        if not texts:
            return []
        
        try:
            async with httpx.AsyncClient(timeout=self.timeout * 2) as client:
                response = await client.post(
                    f"{self.service_url}/embed/batch",
                    json={"texts": texts, "use_cache": use_cache}
                )
                if response.status_code == 200:
                    data = response.json()
                    self._available = True
                    self._dimension = data.get("dimension")
                    return data.get("embeddings", [])
                else:
                    logger.error(f"Embedding batch service returned {response.status_code}")
        except Exception as e:
            logger.error(f"Embedding batch service error: {e}")
            self._available = False
        
        return [[] for _ in texts]
    
    # Sync wrapper for generate_embedding (compatibility)
    def generate_embedding(self, text: str, use_cache: bool = True) -> List[float]:
        """Sync wrapper for embed() - for backward compatibility"""
        import asyncio
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as pool:
                    future = pool.submit(asyncio.run, self.embed(text, use_cache))
                    return future.result()
            else:
                return loop.run_until_complete(self.embed(text, use_cache))
        except RuntimeError:
            return asyncio.run(self.embed(text, use_cache))
    
    def generate_embeddings_batch(self, texts: List[str], use_cache: bool = True) -> List[List[float]]:
        """Sync wrapper for embed_batch() - for backward compatibility"""
        import asyncio
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as pool:
                    future = pool.submit(asyncio.run, self.embed_batch(texts, use_cache))
                    return future.result()
            else:
                return loop.run_until_complete(self.embed_batch(texts, use_cache))
        except RuntimeError:
            return asyncio.run(self.embed_batch(texts, use_cache))
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings"""
        if self._dimension:
            return self._dimension
        return 1024  # Default for mxbai-embed-large
    
    @property
    def is_available(self) -> bool:
        """Check if microservice is available"""
        return self._available or False
    
    @property
    def current_model(self) -> str:
        """Get current model name"""
        return self._model or "mxbai-embed-large"


# Global singleton
embedding_client = EmbeddingServiceClient()
