from pydantic_settings import BaseSettings
from typing import List, Optional
import os


class Settings(BaseSettings):
    # Authentication
    USERNAME: str = os.getenv("APP_USERNAME", "admin")
    PASSWORD: str = os.getenv("APP_PASSWORD", "changeme123")
    SECRET_KEY: str = os.getenv("SECRET_KEY", "please-change-this-secret-key-in-production")
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 1440

    # CORS Origins
    FRONTEND_URLS: List[str] = [
        "http://localhost:3001",
        "http://localhost:3002",
        "http://localhost:5173",
        "http://127.0.0.1:3001",
        "http://127.0.0.1:3002",
        "http://127.0.0.1:5173",
        "http://frontend:80",
        "http://frontend:3001",
    ]
    
    DEMO_MODE: bool = os.getenv("DEMO_MODE", "false").lower() == "true"
    
    # ============================================
    # Ollama Configuration (Primary LLM - On-Premise)
    # ============================================
    # Local GPU-accelerated inference with Qwen3-Coder 30B
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "ollama")
    OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "ollama")
    OLLAMA_PORT: int = int(os.getenv("OLLAMA_PORT", "11434"))
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen3-coder:30b")
    OLLAMA_VISION_MODEL: str = os.getenv("OLLAMA_VISION_MODEL", "llama3.2-vision:11b")
    OLLAMA_EMBEDDING_MODEL: str = os.getenv("OLLAMA_EMBEDDING_MODEL", "mxbai-embed-large")  # 1024-dim, state-of-the-art
    OLLAMA_TIMEOUT: int = int(os.getenv("OLLAMA_TIMEOUT", "300"))
    
    # ============================================
    # TensorRT-LLM Configuration (Vision OCR)
    # ============================================
    # High-performance vision OCR with FP4 quantization
    # Enable with: TRTLLM_ENABLED=true and --profile trtllm
    TRTLLM_ENABLED: bool = os.getenv("TRTLLM_ENABLED", "false").lower() == "true"
    TRTLLM_HOST: str = os.getenv("TRTLLM_HOST", "tensorrt-llm")
    TRTLLM_PORT: int = int(os.getenv("TRTLLM_PORT", "8000"))
    TRTLLM_VISION_MODEL: str = os.getenv("TRTLLM_VISION_MODEL", "/engines/llama-vision-11b")
    TRTLLM_QUANTIZATION: str = os.getenv("TRTLLM_QUANTIZATION", "fp4")
    TRTLLM_MAX_BATCH_SIZE: int = int(os.getenv("TRTLLM_MAX_BATCH_SIZE", "64"))
    TRTLLM_FLASH_ATTENTION: bool = os.getenv("TRTLLM_FLASH_ATTENTION", "true").lower() == "true"
    
    # ============================================
    # Groq API Configuration (Fallback)
    # ============================================
    GROQ_API_KEY: Optional[str] = os.getenv("GROQ_API_KEY", None)
    GROQ_OCR_MODEL: str = "meta-llama/llama-4-maverick-17b-128e-instruct"
    GROQ_ANALYSIS_MODEL: str = "llama-3.3-70b-versatile"
    
    # ============================================
    # Embedding Configuration (Sentence-Transformers)
    # ============================================
    EMBEDDING_PROVIDER: str = os.getenv("EMBEDDING_PROVIDER", "sentence-transformers")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    EMBEDDING_DEVICE: str = os.getenv("EMBEDDING_DEVICE", "cpu")
    EMBEDDING_DIMENSION: int = int(os.getenv("EMBEDDING_DIMENSION", "1024"))  # mxbai-embed-large: 1024, nomic-embed-text: 768
    
    # Embedding Cache
    EMBEDDING_CACHE_MAX_SIZE: int = int(os.getenv("EMBEDDING_CACHE_MAX_SIZE", "10000"))
    EMBEDDING_CACHE_TTL: int = int(os.getenv("EMBEDDING_CACHE_TTL", "3600"))
    
    # ============================================
    # Reranker Configuration (Cross-Encoder)
    # ============================================
    RERANKER_ENABLED: bool = os.getenv("RERANKER_ENABLED", "true").lower() == "true"
    RERANKER_PROVIDER: str = os.getenv("RERANKER_PROVIDER", "cross-encoder")
    CROSS_ENCODER_MODEL: str = os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    RERANKER_CANDIDATES: int = int(os.getenv("RERANKER_CANDIDATES", "50"))
    RERANKER_MAX_DOC_LENGTH: int = int(os.getenv("RERANKER_MAX_DOC_LENGTH", "512"))
    
    # ============================================
    # Smart OCR Configuration
    # ============================================
    # Tesseract-first, TRT-LLM vision fallback for low-confidence pages
    OCR_USE_SMART_SERVICE: bool = os.getenv("OCR_USE_SMART_SERVICE", "true").lower() == "true"
    OCR_CONFIDENCE_THRESHOLD: float = float(os.getenv("OCR_CONFIDENCE_THRESHOLD", "0.93"))
    
    # Tesseract Service
    TESSERACT_SERVICE_URL: str = os.getenv("TESSERACT_SERVICE_URL", "http://tesseract:8100")
    TESSERACT_USE_EXTERNAL: bool = os.getenv("TESSERACT_USE_EXTERNAL", "true").lower() == "true"
    TESSERACT_TIMEOUT: float = float(os.getenv("TESSERACT_TIMEOUT", "120"))
    TESSERACT_DEFAULT_LANG: str = os.getenv("TESSERACT_DEFAULT_LANG", "eng+hin")
    TESSERACT_PATH: str = os.getenv("TESSERACT_PATH", "/usr/bin/tesseract")
    
    # GPU Preprocessing
    USE_GPU_PREPROCESSING: bool = os.getenv("USE_GPU_PREPROCESSING", "true").lower() == "true"
    GPU_PREPROCESSING_BACKEND: str = os.getenv("GPU_PREPROCESSING_BACKEND", "auto")
    GPU_PREPROCESSING_DPI: int = int(os.getenv("GPU_PREPROCESSING_DPI", "300"))
    GPU_PREPROCESSING_DOWNSAMPLE: float = float(os.getenv("GPU_PREPROCESSING_DOWNSAMPLE", "1.0"))
    
    # ============================================
    # Microservices Configuration
    # ============================================
    # Embedding Service
    EMBEDDING_SERVICE_URL: str = os.getenv("EMBEDDING_SERVICE_URL", "http://embedding-service:8200")
    EMBEDDING_SERVICE_ENABLED: bool = os.getenv("EMBEDDING_SERVICE_ENABLED", "true").lower() == "true"
    EMBEDDING_SERVICE_TIMEOUT: int = int(os.getenv("EMBEDDING_SERVICE_TIMEOUT", "60"))
    
    # Reranker Service
    RERANKER_SERVICE_URL: str = os.getenv("RERANKER_SERVICE_URL", "http://reranker-service:8300")
    RERANKER_SERVICE_ENABLED: bool = os.getenv("RERANKER_SERVICE_ENABLED", "true").lower() == "true"
    RERANKER_SERVICE_TIMEOUT: int = int(os.getenv("RERANKER_SERVICE_TIMEOUT", "60"))
    
    # GPU Preprocessing Service
    GPU_PREPROCESS_SERVICE_URL: str = os.getenv("GPU_PREPROCESS_SERVICE_URL", "http://gpu-preprocess:8400")
    GPU_PREPROCESS_SERVICE_ENABLED: bool = os.getenv("GPU_PREPROCESS_SERVICE_ENABLED", "false").lower() == "true"
    GPU_PREPROCESS_SERVICE_TIMEOUT: int = int(os.getenv("GPU_PREPROCESS_SERVICE_TIMEOUT", "60"))
    
    # OCR Processing
    OCR_MAX_WORKERS: int = int(os.getenv("OCR_MAX_WORKERS", "64"))
    OCR_BATCH_SIZE: int = int(os.getenv("OCR_BATCH_SIZE", "16"))
    OCR_DPI: int = int(os.getenv("OCR_DPI", "300"))
    OCR_MIN_CHARS_THRESHOLD: int = 50
    OCR_MIN_CONFIDENCE: float = 0.3
    OCR_LARGE_DOC_THRESHOLD: int = 50
    OCR_FORCE_SEQUENTIAL: bool = os.getenv("OCR_FORCE_SEQUENTIAL", "false").lower() == "true"
    
    # Legacy OCR Decision Engine (disabled)
    OCR_DECISION_ENABLED: bool = False
    
    # ============================================
    # Database Configuration
    # ============================================
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./documents.db")
    
    # Elasticsearch
    ELASTICSEARCH_HOST: str = os.getenv("ELASTICSEARCH_HOST", "localhost")
    ELASTICSEARCH_PORT: int = int(os.getenv("ELASTICSEARCH_PORT", "9200"))
    
    # Hybrid Search
    VECTOR_SEARCH_WEIGHT: float = float(os.getenv("VECTOR_SEARCH_WEIGHT", "0.6"))
    KEYWORD_SEARCH_WEIGHT: float = float(os.getenv("KEYWORD_SEARCH_WEIGHT", "0.4"))
    RRF_K: int = int(os.getenv("RRF_K", "60"))
    
    # ============================================
    # Query Caching
    # ============================================
    QUERY_CACHE_MAX_SIZE: int = int(os.getenv("QUERY_CACHE_MAX_SIZE", "1000"))
    QUERY_CACHE_TTL: int = int(os.getenv("QUERY_CACHE_TTL", "1800"))
    SEMANTIC_CACHE_THRESHOLD: float = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.95"))
    
    # ============================================
    # File Upload
    # ============================================
    MAX_FILE_SIZE: int = 524288000  # 500MB
    UPLOAD_DIR: str = "./uploads"
    ALLOWED_EXTENSIONS: List[str] = [".pdf", ".png", ".jpg", ".jpeg", ".tiff"]
    
    # Processing
    MAX_CONCURRENT_PROCESSES: int = 5
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 100
    
    # Prompts
    PROMPTS_DIR: str = "./prompts"
    
    class Config:
        env_file = ".env"
        case_sensitive = False
        extra = "ignore"


settings = Settings()
