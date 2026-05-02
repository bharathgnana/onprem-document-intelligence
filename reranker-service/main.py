"""
Reranker Service - Cross-Encoder Document Reranking Microservice

Reranks candidate documents using cross-encoder models for improved
retrieval precision in RAG pipelines.

Supports:
- Sentence-Transformers Cross-Encoder (ms-marco-MiniLM)
- Ollama-based reranking (optional)
- Batch reranking for efficiency

API Endpoints:
- POST /rerank         - Rerank documents for a query
- GET /health          - Service health check
- GET /model/info      - Model information
"""
import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Dict, List, Optional, Tuple

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ============================================
# Configuration
# ============================================
CROSS_ENCODER_MODEL = os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "ollama")
OLLAMA_PORT = int(os.getenv("OLLAMA_PORT", "11434"))
OLLAMA_RERANK_MODEL = os.getenv("OLLAMA_RERANK_MODEL", "")  # Optional LLM-based reranking
USE_OLLAMA_RERANK = os.getenv("USE_OLLAMA_RERANK", "false").lower() == "true"
DEVICE = os.getenv("RERANKER_DEVICE", "cpu")  # cpu or cuda
MAX_CANDIDATES = int(os.getenv("MAX_CANDIDATES", "100"))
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
class Document(BaseModel):
    """Document to be reranked"""
    id: str = Field(..., description="Document/chunk ID")
    content: str = Field(..., description="Document text content")
    metadata: Optional[Dict] = Field(default=None, description="Optional metadata")

class RerankRequest(BaseModel):
    """Reranking request"""
    query: str = Field(..., description="Search query")
    documents: List[Document] = Field(..., description="Documents to rerank")
    top_k: int = Field(10, description="Number of top results to return")

class RankedDocument(BaseModel):
    """Reranked document with score"""
    id: str
    content: str
    score: float
    rank: int
    metadata: Optional[Dict] = None

class RerankResponse(BaseModel):
    """Reranking response"""
    query: str
    results: List[RankedDocument]
    model: str
    latency_ms: float
    total_candidates: int

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model: str
    model_loaded: bool
    device: str
    ollama_available: bool

class ModelInfoResponse(BaseModel):
    """Model information response"""
    model: str
    device: str
    max_candidates: int
    use_ollama: bool

# ============================================
# Cross-Encoder Service
# ============================================
class RerankerService:
    """Core reranking service using Cross-Encoder"""
    
    def __init__(self):
        self.model = None
        self.model_name = CROSS_ENCODER_MODEL
        self.device = DEVICE
        self._model_loaded = False
        self._ollama_available = None
        self._http_client: Optional[httpx.AsyncClient] = None
    
    async def initialize(self):
        """Initialize the service and load model"""
        self._http_client = httpx.AsyncClient(timeout=60.0)
        
        # Load Cross-Encoder model
        try:
            from sentence_transformers import CrossEncoder
            logger.info(f"Loading Cross-Encoder model: {self.model_name}")
            self.model = CrossEncoder(self.model_name, device=self.device)
            self._model_loaded = True
            logger.info(f"Cross-Encoder loaded on {self.device}")
        except Exception as e:
            logger.error(f"Failed to load Cross-Encoder: {e}")
        
        # Check Ollama availability (optional)
        if USE_OLLAMA_RERANK:
            await self._check_ollama()
    
    async def _check_ollama(self):
        """Check if Ollama is available for LLM-based reranking"""
        try:
            response = await self._http_client.get(f"http://{OLLAMA_HOST}:{OLLAMA_PORT}/api/tags")
            self._ollama_available = response.status_code == 200
            if self._ollama_available:
                logger.info("Ollama available for LLM-based reranking")
        except:
            self._ollama_available = False
    
    def _score_with_cross_encoder(self, query: str, documents: List[str]) -> List[float]:
        """Score documents using Cross-Encoder"""
        if not self.model:
            return [0.0] * len(documents)
        
        # Create query-document pairs
        pairs = [[query, doc] for doc in documents]
        
        # Get scores
        scores = self.model.predict(pairs)
        
        return scores.tolist()
    
    async def _score_with_ollama(self, query: str, documents: List[str]) -> List[float]:
        """Score documents using Ollama LLM (optional fallback)"""
        scores = []
        
        for doc in documents:
            try:
                prompt = f"""Rate the relevance of the following document to the query on a scale of 0 to 1.
Query: {query}
Document: {doc[:500]}
Respond with only a number between 0 and 1."""
                
                response = await self._http_client.post(
                    f"http://{OLLAMA_HOST}:{OLLAMA_PORT}/api/generate",
                    json={
                        "model": OLLAMA_RERANK_MODEL or "llama3.2:3b",
                        "prompt": prompt,
                        "stream": False
                    }
                )
                
                if response.status_code == 200:
                    result = response.json().get("response", "0.5")
                    try:
                        score = float(result.strip())
                        scores.append(min(max(score, 0), 1))
                    except:
                        scores.append(0.5)
                else:
                    scores.append(0.5)
            except Exception as e:
                logger.warning(f"Ollama scoring error: {e}")
                scores.append(0.5)
        
        return scores
    
    async def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 10
    ) -> Tuple[List[RankedDocument], str]:
        """
        Rerank documents for a query.
        Returns (ranked_documents, model_used)
        """
        if not documents:
            return [], self.model_name
        
        # Extract document contents
        contents = [doc.content for doc in documents]
        
        # Score documents
        if self._model_loaded:
            scores = self._score_with_cross_encoder(query, contents)
            model_used = self.model_name
        elif USE_OLLAMA_RERANK and self._ollama_available:
            scores = await self._score_with_ollama(query, contents)
            model_used = f"ollama/{OLLAMA_RERANK_MODEL}"
        else:
            # Fallback: return original order
            scores = list(range(len(documents), 0, -1))
            model_used = "none"
        
        # Create ranked documents
        ranked = []
        for i, (doc, score) in enumerate(zip(documents, scores)):
            ranked.append(RankedDocument(
                id=doc.id,
                content=doc.content,
                score=float(score),
                rank=0,  # Will be set after sorting
                metadata=doc.metadata
            ))
        
        # Sort by score descending
        ranked.sort(key=lambda x: x.score, reverse=True)
        
        # Assign ranks and limit to top_k
        for i, doc in enumerate(ranked[:top_k]):
            doc.rank = i + 1
        
        return ranked[:top_k], model_used
    
    async def shutdown(self):
        """Cleanup resources"""
        if self._http_client:
            await self._http_client.aclose()

# ============================================
# FastAPI Application
# ============================================
reranker_service = RerankerService()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle management"""
    logger.info("Starting Reranker Service...")
    await reranker_service.initialize()
    logger.info(f"Reranker Service ready (model: {reranker_service.model_name}, device: {reranker_service.device})")
    yield
    logger.info("Shutting down Reranker Service...")
    await reranker_service.shutdown()

app = FastAPI(
    title="Reranker Service",
    description="Cross-encoder document reranking microservice for RAG pipelines",
    version="1.0.0",
    lifespan=lifespan
)

# ============================================
# API Endpoints
# ============================================
@app.post("/rerank", response_model=RerankResponse)
async def rerank_documents(request: RerankRequest):
    """Rerank documents for a query"""
    start = time.time()
    
    if not request.documents:
        raise HTTPException(status_code=400, detail="No documents provided")
    
    if len(request.documents) > MAX_CANDIDATES:
        raise HTTPException(status_code=400, detail=f"Maximum {MAX_CANDIDATES} documents per request")
    
    try:
        results, model_used = await reranker_service.rerank(
            request.query,
            request.documents,
            request.top_k
        )
        
        latency = (time.time() - start) * 1000
        
        return RerankResponse(
            query=request.query,
            results=results,
            model=model_used,
            latency_ms=round(latency, 2),
            total_candidates=len(request.documents)
        )
    except Exception as e:
        logger.error(f"Reranking error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Service health check"""
    return HealthResponse(
        status="healthy" if reranker_service._model_loaded else "degraded",
        model=reranker_service.model_name,
        model_loaded=reranker_service._model_loaded,
        device=reranker_service.device,
        ollama_available=reranker_service._ollama_available or False
    )

@app.get("/model/info", response_model=ModelInfoResponse)
async def model_info():
    """Get model information"""
    return ModelInfoResponse(
        model=reranker_service.model_name,
        device=reranker_service.device,
        max_candidates=MAX_CANDIDATES,
        use_ollama=USE_OLLAMA_RERANK
    )

@app.get("/")
async def root():
    """Service info"""
    return {
        "service": "Reranker Service",
        "version": "1.0.0",
        "model": reranker_service.model_name,
        "device": reranker_service.device,
        "endpoints": ["/rerank", "/health", "/model/info"]
    }
