"""
Embedding Service - High-Performance Text Embedding Microservice

Provides text embeddings using Ollama (mxbai-embed-large) with:
- Single and batch embedding endpoints
- LRU caching for frequently used embeddings
- Health checks and model info
- Automatic model pulling on startup

API Endpoints:
- POST /embed          - Single text embedding
- POST /embed/batch    - Batch text embeddings
- GET /health          - Service health check
- GET /model/info      - Model information
"""
import asyncio
import hashlib
import logging
import os
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Dict, List, Optional

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ============================================
# Configuration
# ============================================
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "ollama")
OLLAMA_PORT = int(os.getenv("OLLAMA_PORT", "11434"))
OLLAMA_URL = f"http://{OLLAMA_HOST}:{OLLAMA_PORT}"

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "mxbai-embed-large")
CACHE_SIZE = int(os.getenv("EMBEDDING_CACHE_SIZE", "10000"))
CACHE_TTL = int(os.getenv("EMBEDDING_CACHE_TTL", "3600"))  # 1 hour

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# ============================================
# Logging
# ============================================
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================
# Models
# ============================================
class EmbedRequest(BaseModel):
    """Single text embedding request"""
    text: str = Field(..., description="Text to embed")
    use_cache: bool = Field(True, description="Whether to use cache")

class EmbedBatchRequest(BaseModel):
    """Batch text embedding request"""
    texts: List[str] = Field(..., description="List of texts to embed")
    use_cache: bool = Field(True, description="Whether to use cache")

class EmbedResponse(BaseModel):
    """Single embedding response"""
    embedding: List[float]
    dimension: int
    model: str
    cached: bool = False
    latency_ms: float

class EmbedBatchResponse(BaseModel):
    """Batch embedding response"""
    embeddings: List[List[float]]
    dimension: int
    model: str
    count: int
    cached_count: int
    latency_ms: float

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    ollama_connected: bool
    model_loaded: bool
    model: str
    cache_size: int
    cache_hits: int
    cache_misses: int

class ModelInfoResponse(BaseModel):
    """Model information response"""
    model: str
    dimension: int
    ollama_url: str
    available_models: List[str]

# ============================================
# LRU Cache with TTL
# ============================================
@dataclass
class CacheEntry:
    embedding: List[float]
    created_at: float

class EmbeddingCache:
    """Thread-safe LRU cache for embeddings with TTL"""
    
    def __init__(self, max_size: int = 10000, ttl: int = 3600):
        self.max_size = max_size
        self.ttl = ttl
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._lock = asyncio.Lock()
    
    def _hash_text(self, text: str) -> str:
        """Create hash key for text"""
        normalized = text.strip().lower()
        return hashlib.sha256(normalized.encode()).hexdigest()[:32]
    
    async def get(self, text: str) -> Optional[List[float]]:
        """Get embedding from cache"""
        key = self._hash_text(text)
        async with self._lock:
            if key in self._cache:
                entry = self._cache[key]
                if time.time() - entry.created_at < self.ttl:
                    # Move to end (most recently used)
                    self._cache.move_to_end(key)
                    self._hits += 1
                    return entry.embedding
                else:
                    # Expired
                    del self._cache[key]
            self._misses += 1
            return None
    
    async def set(self, text: str, embedding: List[float]):
        """Set embedding in cache"""
        key = self._hash_text(text)
        async with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            self._cache[key] = CacheEntry(embedding=embedding, created_at=time.time())
            
            # Evict oldest if over capacity
            while len(self._cache) > self.max_size:
                self._cache.popitem(last=False)
    
    async def get_batch(self, texts: List[str]) -> tuple[Dict[int, List[float]], List[int]]:
        """Get cached embeddings for batch, return cached results and missing indices"""
        cached = {}
        missing_indices = []
        
        for i, text in enumerate(texts):
            embedding = await self.get(text)
            if embedding:
                cached[i] = embedding
            else:
                missing_indices.append(i)
        
        return cached, missing_indices
    
    @property
    def stats(self) -> Dict:
        return {
            "size": len(self._cache),
            "max_size": self.max_size,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": self._hits / max(1, self._hits + self._misses)
        }

# ============================================
# Embedding Service
# ============================================
class EmbeddingService:
    """Core embedding service using Ollama"""
    
    def __init__(self):
        self.model = EMBEDDING_MODEL
        self.ollama_url = OLLAMA_URL
        self.cache = EmbeddingCache(max_size=CACHE_SIZE, ttl=CACHE_TTL)
        self._dimension: Optional[int] = None
        self._model_loaded = False
        self._http_client: Optional[httpx.AsyncClient] = None
    
    async def initialize(self):
        """Initialize the service and ensure model is available"""
        self._http_client = httpx.AsyncClient(timeout=300.0)
        
        # Check if Ollama is available
        try:
            response = await self._http_client.get(f"{self.ollama_url}/api/tags")
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [m.get('name', '').split(':')[0] for m in models]
                
                if self.model.split(':')[0] not in model_names:
                    logger.info(f"Pulling embedding model: {self.model}")
                    await self._pull_model()
                else:
                    self._model_loaded = True
                    logger.info(f"Embedding model already available: {self.model}")
                
                # Get dimension by generating a test embedding
                await self._detect_dimension()
                
        except Exception as e:
            logger.error(f"Failed to initialize embedding service: {e}")
            raise
    
    async def _pull_model(self):
        """Pull the embedding model from Ollama"""
        try:
            response = await self._http_client.post(
                f"{self.ollama_url}/api/pull",
                json={"name": self.model}
            )
            if response.status_code == 200:
                self._model_loaded = True
                logger.info(f"Successfully pulled model: {self.model}")
            else:
                logger.error(f"Failed to pull model: {response.text}")
        except Exception as e:
            logger.error(f"Error pulling model: {e}")
    
    async def _detect_dimension(self):
        """Detect embedding dimension by generating a test embedding"""
        try:
            embedding = await self._generate_embedding("test")
            if embedding:
                self._dimension = len(embedding)
                logger.info(f"Detected embedding dimension: {self._dimension}")
        except Exception as e:
            logger.warning(f"Could not detect dimension: {e}")
            # Default dimensions for known models
            model_dims = {
                "mxbai-embed-large": 1024,
                "nomic-embed-text": 768,
                "all-minilm": 384
            }
            self._dimension = model_dims.get(self.model.split(':')[0], 1024)
    
    async def _generate_embedding(self, text: str) -> Optional[List[float]]:
        """Generate embedding using Ollama API"""
        try:
            response = await self._http_client.post(
                f"{self.ollama_url}/api/embed",
                json={"model": self.model, "input": text}
            )
            
            if response.status_code == 200:
                data = response.json()
                embeddings = data.get('embeddings', [])
                if embeddings and len(embeddings) > 0:
                    return embeddings[0]
        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
        return None
    
    async def _generate_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts using Ollama batch API"""
        try:
            response = await self._http_client.post(
                f"{self.ollama_url}/api/embed",
                json={"model": self.model, "input": texts}
            )
            
            if response.status_code == 200:
                data = response.json()
                return data.get('embeddings', [])
        except Exception as e:
            logger.error(f"Error generating batch embeddings: {e}")
        return []
    
    async def embed(self, text: str, use_cache: bool = True) -> tuple[List[float], bool]:
        """
        Generate embedding for text.
        Returns (embedding, was_cached)
        """
        if not text or not text.strip():
            return [], False
        
        # Check cache
        if use_cache:
            cached = await self.cache.get(text)
            if cached:
                return cached, True
        
        # Generate embedding
        embedding = await self._generate_embedding(text)
        
        if embedding and use_cache:
            await self.cache.set(text, embedding)
        
        return embedding or [], False
    
    async def embed_batch(self, texts: List[str], use_cache: bool = True) -> tuple[List[List[float]], int]:
        """
        Generate embeddings for multiple texts.
        Returns (embeddings, cached_count)
        """
        if not texts:
            return [], 0
        
        results = [None] * len(texts)
        cached_count = 0
        texts_to_generate = []
        indices_to_generate = []
        
        # Check cache for each text
        if use_cache:
            cached, missing = await self.cache.get_batch(texts)
            cached_count = len(cached)
            
            for idx, embedding in cached.items():
                results[idx] = embedding
            
            for idx in missing:
                if texts[idx] and texts[idx].strip():
                    texts_to_generate.append(texts[idx])
                    indices_to_generate.append(idx)
                else:
                    results[idx] = []
        else:
            for i, text in enumerate(texts):
                if text and text.strip():
                    texts_to_generate.append(text)
                    indices_to_generate.append(i)
                else:
                    results[i] = []
        
        # Generate missing embeddings
        if texts_to_generate:
            new_embeddings = await self._generate_embeddings_batch(texts_to_generate)
            
            for i, idx in enumerate(indices_to_generate):
                if i < len(new_embeddings):
                    results[idx] = new_embeddings[i]
                    if use_cache:
                        await self.cache.set(texts_to_generate[i], new_embeddings[i])
                else:
                    results[idx] = []
        
        # Fill any remaining None values
        return [r if r is not None else [] for r in results], cached_count
    
    async def check_health(self) -> Dict:
        """Check service health"""
        ollama_connected = False
        try:
            response = await self._http_client.get(f"{self.ollama_url}/api/tags")
            ollama_connected = response.status_code == 200
        except:
            pass
        
        return {
            "ollama_connected": ollama_connected,
            "model_loaded": self._model_loaded,
            "model": self.model,
            "dimension": self._dimension,
            "cache": self.cache.stats
        }
    
    async def get_available_models(self) -> List[str]:
        """Get list of available models in Ollama"""
        try:
            response = await self._http_client.get(f"{self.ollama_url}/api/tags")
            if response.status_code == 200:
                models = response.json().get('models', [])
                return [m.get('name', '') for m in models]
        except:
            pass
        return []
    
    async def shutdown(self):
        """Cleanup resources"""
        if self._http_client:
            await self._http_client.aclose()

# ============================================
# FastAPI Application
# ============================================
embedding_service = EmbeddingService()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle management"""
    logger.info("Starting Embedding Service...")
    await embedding_service.initialize()
    logger.info(f"Embedding Service ready (model: {embedding_service.model}, dim: {embedding_service._dimension})")
    yield
    logger.info("Shutting down Embedding Service...")
    await embedding_service.shutdown()

app = FastAPI(
    title="Embedding Service",
    description="High-performance text embedding microservice using Ollama",
    version="1.0.0",
    lifespan=lifespan
)

# ============================================
# API Endpoints
# ============================================
@app.post("/embed", response_model=EmbedResponse)
async def embed_text(request: EmbedRequest):
    """Generate embedding for a single text"""
    start = time.time()
    
    embedding, cached = await embedding_service.embed(request.text, request.use_cache)
    
    if not embedding:
        raise HTTPException(status_code=500, detail="Failed to generate embedding")
    
    latency = (time.time() - start) * 1000
    
    return EmbedResponse(
        embedding=embedding,
        dimension=len(embedding),
        model=embedding_service.model,
        cached=cached,
        latency_ms=round(latency, 2)
    )

@app.post("/embed/batch", response_model=EmbedBatchResponse)
async def embed_batch(request: EmbedBatchRequest):
    """Generate embeddings for multiple texts"""
    start = time.time()
    
    if not request.texts:
        raise HTTPException(status_code=400, detail="No texts provided")
    
    if len(request.texts) > 100:
        raise HTTPException(status_code=400, detail="Maximum 100 texts per batch")
    
    embeddings, cached_count = await embedding_service.embed_batch(request.texts, request.use_cache)
    
    latency = (time.time() - start) * 1000
    dimension = len(embeddings[0]) if embeddings and embeddings[0] else 0
    
    return EmbedBatchResponse(
        embeddings=embeddings,
        dimension=dimension,
        model=embedding_service.model,
        count=len(embeddings),
        cached_count=cached_count,
        latency_ms=round(latency, 2)
    )

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Service health check"""
    health = await embedding_service.check_health()
    
    return HealthResponse(
        status="healthy" if health["ollama_connected"] and health["model_loaded"] else "degraded",
        ollama_connected=health["ollama_connected"],
        model_loaded=health["model_loaded"],
        model=health["model"],
        cache_size=health["cache"]["size"],
        cache_hits=health["cache"]["hits"],
        cache_misses=health["cache"]["misses"]
    )

@app.get("/model/info", response_model=ModelInfoResponse)
async def model_info():
    """Get model information"""
    models = await embedding_service.get_available_models()
    
    return ModelInfoResponse(
        model=embedding_service.model,
        dimension=embedding_service._dimension or 0,
        ollama_url=embedding_service.ollama_url,
        available_models=models
    )

@app.get("/")
async def root():
    """Service info"""
    return {
        "service": "Embedding Service",
        "version": "1.0.0",
        "model": embedding_service.model,
        "endpoints": ["/embed", "/embed/batch", "/health", "/model/info"]
    }
