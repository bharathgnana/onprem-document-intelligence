"""
ED Document Processing API - Main Application
"""
import os
import logging
from typing import Optional
from datetime import timedelta
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import (
    FastAPI, Request, UploadFile, File, Depends, 
    HTTPException, status, Body, Query, BackgroundTasks
)
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session

from app.database import get_db, init_db
from app.models import Document, ProcessingStatus, Case
from app.document_service import document_service
from app.auth import get_current_user, create_access_token, authenticate_user
from app.config import settings
from app.schemas import (
    Token,
    DocumentUploadResponse,
    DocumentResponse,
    DocumentListResponse,
    SearchRequest,
    LLMQueryRequest,
    AnalysisRequest,
    ChatbotRequest,
    ChatbotResponse,
    # Case schemas
    CaseCreate,
    CaseUpdate,
    CaseResponse,
    CaseListResponse,
    CaseChatRequest,
    CaseChatResponse,
    CaseDocumentSummary,
    # Tesseract OCR schemas
    TesseractExtractRequest,
    TesseractExtractResponse,
    TesseractStatusResponse,
    TesseractLanguagesResponse,
    OCRDecisionEngineStatusResponse,
    PreprocessingModeEnum,
)
from app.analysis_service import analysis_service
from app.chat_service import chat_service
from typing import List

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# Initialize database on startup
init_db()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application lifecycle
    Startup: Initialize services
    Shutdown: Cleanup resources
    """
    logger.info("Starting ED Document Processing Backend...")
    
    # Initialize LLM service (local Ollama or Groq fallback)
    try:
        logger.info("Initializing LLM service...")
        from app.llm_service import llm_service
        initialized = await llm_service.initialize()
        if initialized:
            provider = "local (Ollama)" if llm_service.is_local else "remote (Groq)"
            logger.info(f"✓ LLM service initialized using {provider} provider")
        else:
            logger.warning("⚠ LLM service initialization failed - some features may be unavailable")
    except Exception as e:
        logger.warning(f"Warning during LLM initialization: {e}")
        logger.info("Application will continue with fallback options")
    
    # Initialize Tesseract OCR client (microservice)
    try:
        logger.info("Initializing Tesseract OCR client...")
        from app.tesseract_client import tesseract_client
        is_available = await tesseract_client.check_health()
        if is_available:
            logger.info("✓ Tesseract microservice connected")
        else:
            logger.warning("⚠ Tesseract microservice not available")
    except Exception as e:
        logger.warning(f"Warning during Tesseract client initialization: {e}")
    
    # Initialize latency optimization services
    try:
        logger.info("Initializing latency optimization services...")
        from app.batch_processor import initialize_batch_processors
        await initialize_batch_processors()
        logger.info("✓ Batch processors and caches initialized")
    except Exception as e:
        logger.warning(f"Warning during latency optimization init: {e}")
    
    yield
    
    # Cleanup
    logger.info("Shutting down ED Document Processing Backend...")
    
    # Shutdown batch processors
    try:
        from app.batch_processor import shutdown_batch_processors
        await shutdown_batch_processors()
        logger.info("✓ Batch processors shut down")
    except Exception as e:
        logger.debug(f"Batch processor cleanup note: {e}")
    
    try:
        from app.llm_service import llm_service
        await llm_service.close()
        logger.info("✓ LLM service cleaned up")
    except Exception as e:
        logger.debug(f"LLM cleanup note: {e}")


# Create FastAPI app with lifespan
app = FastAPI(
    title="ED Document Processing API",
    description="AI-powered document processing system with OCR and RAG capabilities",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
CORSMiddleware,
allow_origins=settings.FRONTEND_URLS,
allow_credentials=True,
allow_methods=["*"],
allow_headers=["*"],
)
logger.info(f"✓ CORS configured for: {settings.FRONTEND_URLS}")


# ============================================================================
# Authentication Endpoints
# ============================================================================
@app.get("/api/")
async def root():
    """Root endpoint - serves API documentation redirect"""
    return {
        "message": "ED Document Processing API",
        "version": "1.0.0",
        "docs": "/docs",
        "redoc": "/redoc"
    }

@app.post("/token", response_model=Token)
async def login(form_data: OAuth2PasswordRequestForm = Depends()): 
    """OAuth2 compatible login endpoint.""" 
    logger.info(f"Login attempt for user: {form_data.username}") 
    if not authenticate_user(form_data.username, form_data.password): 
        logger.warning(f"Authentication failed for user: {form_data.username}") 
        raise HTTPException( status_code=status.HTTP_401_UNAUTHORIZED, detail="Incorrect username or password", headers={"WWW-Authenticate": "Bearer"}, ) 
    access_token_expires = timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES) 
    access_token = create_access_token( data={"sub": form_data.username}, expires_delta=access_token_expires ) 
    logger.info(f"User {form_data.username} authenticated successfully") 
    return { "access_token": access_token,
            "token_type": "bearer" }


# ============================================================================
# Health Check Endpoints
# ============================================================================

@app.get("/")
async def root():
    """Root endpoint - redirects to API docs"""
    return {
        "message": "ED Document Processing API",
        "docs": "/docs",
        "health": "/api/health"
    }


@app.get("/api/health")
async def health_check():
    """
    Health check endpoint
    """
    return {
        "status": "healthy",
        "service": "ED Document Processing API",
        "version": "1.0.0"
    }


@app.get("/api/llm/status")
async def llm_status(
    current_user: str = Depends(get_current_user)
):
    """
    Get current LLM provider status and configuration.
    Useful for debugging and monitoring.
    """
    try:
        from app.llm_service import llm_service, LLMProvider
        
        status_info = {
            "initialized": llm_service._initialized,
            "provider": llm_service.provider.value if llm_service._initialized else "not_initialized",
            "is_local": llm_service.is_local if llm_service._initialized else None,
        }
        
        if llm_service._initialized:
            if llm_service.provider == LLMProvider.VLLM:
                status_info["vllm_host"] = settings.VLLM_HOST
                status_info["vllm_port"] = settings.VLLM_PORT
                status_info["model"] = settings.VLLM_MODEL
            elif llm_service.provider == LLMProvider.TRTLLM:
                status_info["trtllm_host"] = settings.TRTLLM_HOST
                status_info["trtllm_port"] = settings.TRTLLM_PORT
            else:
                status_info["model"] = settings.GROQ_ANALYSIS_MODEL
        
        # Get OCR provider info
        try:
            from app.tesseract_client import tesseract_client
            status_info["ocr"] = {
                "provider": "tesseract",
                "external_service": tesseract_client.use_external,
                "available": tesseract_client.is_available()
            }
        except:
            status_info["ocr"] = {"provider": "tesseract", "available": False}
        
        return status_info
        
    except Exception as e:
        logger.error(f"Error getting LLM status: {e}")
        return {
            "initialized": False,
            "error": str(e)
        }


# ============================================================================
# Tesseract OCR Service Endpoints
# ============================================================================

@app.get("/api/tesseract/status")
async def tesseract_status(
    current_user: str = Depends(get_current_user)
):
    """
    Get Tesseract OCR service status (via microservice).
    """
    try:
        from app.tesseract_client import tesseract_client
        is_available = await tesseract_client.check_health(force=True)
        return {
            "status": "available" if is_available else "unavailable",
            "service": "microservice",
            "url": tesseract_client.service_url,
            "available": is_available
        }
    except Exception as e:
        logger.error(f"Error getting Tesseract status: {e}")
        return {
            "status": "error",
            "error": str(e)
        }


@app.get("/api/tesseract/languages")
async def tesseract_languages(
    current_user: str = Depends(get_current_user)
):
    """
    Get list of available Tesseract OCR languages (via microservice).
    """
    try:
        from app.tesseract_client import tesseract_client
        languages = await tesseract_client.get_languages()
        return {
            "available": True,
            "languages": languages,
            "count": len(languages)
        }
    except Exception as e:
        logger.error(f"Error getting Tesseract languages: {e}")
        return {
            "available": False,
            "languages": [],
            "error": str(e)
        }


@app.post("/api/tesseract/reset-metrics")
async def tesseract_reset_metrics(
    current_user: str = Depends(get_current_user)
):
    """
    Reset Tesseract OCR performance metrics (handled by microservice).
    """
    return {
        "status": "success",
        "message": "Metrics are managed by the Tesseract microservice"
    }


@app.post("/api/tesseract/extract")
async def tesseract_extract_text(
    image_path: str = Body(..., embed=True),
    lang: Optional[str] = Body(None, embed=True),
    preprocessing: Optional[str] = Body("standard", embed=True),
    current_user: str = Depends(get_current_user)
):
    """
    Extract text from an image using Tesseract OCR (via microservice).
    
    Args:
        image_path: Path to the image file
        lang: Language codes (e.g., "eng+hin+tam")
        preprocessing: Preprocessing mode ("none", "basic", "standard", "aggressive")
    
    Returns:
        OCR result with extracted text and metadata
    """
    try:
        from app.tesseract_client import tesseract_client
        
        # Validate image path
        if not os.path.exists(image_path):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Image file not found: {image_path}"
            )
        
        # Extract text via microservice
        result = await tesseract_client.extract_from_file(
            image_path=image_path,
            lang=lang,
            preprocessing=preprocessing or "standard"
        )
        
        return {
            "status": "success",
            "result": {
                "text": result.text,
                "confidence": result.confidence,
                "language": result.language,
                "processing_time_ms": result.processing_time_ms
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Tesseract extraction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"OCR extraction failed: {str(e)}"
        )


# ============================================================================
# Smart OCR Service Endpoints (Confidence-Based LLM Fallback)
# ============================================================================

@app.get("/api/smart-ocr/status")
async def smart_ocr_status(
    current_user: str = Depends(get_current_user)
):
    """
    Get Smart OCR service status.
    Shows confidence threshold and configuration.
    """
    try:
        from app.smart_ocr_service import smart_ocr_service
        
        stats = smart_ocr_service.get_stats()
        return {
            "status": "available",
            "description": "Confidence-based LLM fallback: Tesseract first, LLM for low-confidence pages",
            **stats
        }
    except ImportError:
        return {
            "status": "unavailable",
            "error": "Smart OCR service not installed"
        }
    except Exception as e:
        logger.error(f"Error getting Smart OCR status: {e}")
        return {
            "status": "error",
            "error": str(e)
        }


@app.post("/api/smart-ocr/process-image")
async def smart_ocr_process_image(
    image_path: str = Body(..., embed=True),
    current_user: str = Depends(get_current_user)
):
    """
    Process a single image with Smart OCR.
    
    Uses Tesseract first, then LLM fallback if confidence < 90%.
    """
    try:
        from app.smart_ocr_service import smart_ocr_service
        
        if not os.path.exists(image_path):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Image not found: {image_path}"
            )
        
        result = await smart_ocr_service.process_single_image(image_path)
        
        return {
            "status": "success",
            "result": result.to_dict()
        }
        
    except HTTPException:
        raise
    except ImportError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Smart OCR service not available"
        )
    except Exception as e:
        logger.error(f"Smart OCR error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Smart OCR failed: {str(e)}"
        )


@app.post("/api/smart-ocr/process-pdf")
async def smart_ocr_process_pdf(
    pdf_path: str = Body(..., embed=True),
    confidence_threshold: Optional[float] = Body(None, embed=True),
    current_user: str = Depends(get_current_user)
):
    """
    Process a PDF document with Smart OCR.
    
    1. First Pass: Tesseract on ALL pages (fast)
    2. Store results with page numbers and confidence scores
    3. Second Pass: LLM only on pages with confidence < threshold
    4. Merge and return best results
    
    Args:
        pdf_path: Path to the PDF file
        confidence_threshold: Custom threshold (default 0.90)
    """
    try:
        from app.smart_ocr_service import SmartOCRService
        
        if not os.path.exists(pdf_path):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"PDF not found: {pdf_path}"
            )
        
        # Create service with custom threshold if provided
        if confidence_threshold:
            service = SmartOCRService(confidence_threshold=confidence_threshold)
        else:
            from app.smart_ocr_service import smart_ocr_service
            service = smart_ocr_service
        
        result = await service.process_document(pdf_path)
        
        return {
            "status": "success",
            "summary": {
                "total_pages": result.total_pages,
                "tesseract_pages": result.tesseract_pages,
                "llm_enhanced_pages": result.llm_pages,
                "avg_tesseract_confidence": round(result.avg_tesseract_confidence, 3),
                "avg_final_confidence": round(result.avg_final_confidence, 3),
                "tesseract_time_ms": round(result.tesseract_time_ms, 1),
                "llm_time_ms": round(result.llm_time_ms, 1),
                "total_time_ms": round(result.total_time_ms, 1),
            },
            "pages": [p.to_dict() for p in result.pages],
            "combined_text": result.get_combined_text()[:10000],  # First 10k chars
        }
        
    except HTTPException:
        raise
    except ImportError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Smart OCR service not available"
        )
    except Exception as e:
        logger.error(f"Smart OCR PDF error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Smart OCR failed: {str(e)}"
        )


# ============================================================================
# Document Processing Endpoints
# ============================================================================

@app.post("/api/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    current_user: str = Depends(get_current_user),
    db: Session = Depends(get_db),
    background_tasks: BackgroundTasks = None
):
    """
    Upload and process a document.
    Supported formats: PDF, PNG, JPG, JPEG, TIFF
    """
    try:
        logger.info(f"Uploading document: {file.filename}")
        
        # Validate file extension
        allowed_ext = ['.pdf', '.png', '.jpg', '.jpeg', '.tiff']
        file_ext = Path(file.filename).suffix.lower()
        if file_ext not in allowed_ext:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"File type {file_ext} not supported. Allowed: {allowed_ext}"
            )
        
        # Validate file size
        file_content = await file.read()
        if len(file_content) > settings.MAX_FILE_SIZE:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File size exceeds maximum of {settings.MAX_FILE_SIZE / (1024 * 1024)}MB"
            )
        
        # Save file
        file_path = document_service.save_uploaded_file(file_content, file.filename)
        
        # Create document record
        document = Document(
            filename=os.path.basename(file_path),
            original_filename=file.filename,
            file_path=file_path,
            file_size=len(file_content),
            mime_type=file.content_type,
            status=ProcessingStatus.PENDING,
            uploaded_by=current_user
        )
        
        db.add(document)
        db.commit()
        db.refresh(document)
        
        logger.info(f"Document uploaded successfully: {document.id}")
        
        # Process document in background (non-blocking)
        if background_tasks:
            background_tasks.add_task(document_service.process_document, db, document.id)
            logger.info(f"Document {document.id} queued for background processing")
        else:
            document_service.process_document(db, document.id)
        
        # ✅ Return complete response with uploaded_at field
        return DocumentUploadResponse(
            id=document.id,
            filename=document.original_filename,
            message="Document uploaded successfully and queued for processing",
            status=document.status.value,
            uploaded_at=document.uploaded_at  # ✅ Add this field
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error uploading document: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error uploading document: {str(e)}"
        )


@app.get("/api/documents/{document_id}", response_model=DocumentResponse)
async def get_document(
    document_id: int,
    current_user: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get document details by ID
    """
    try:
        document = db.query(Document).filter(Document.id == document_id).first()
        
        if not document:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found"
            )
        
        return DocumentResponse(
            id=document.id,
            filename=document.filename,
            status=document.status.value,
            uploaded_at=document.uploaded_at.isoformat(),
            ocr_text=document.ocr_text,
            ocr_confidence=document.ocr_confidence,
            page_count=document.page_count,
            language_detected=document.language_detected,
            processing_time=getattr(document, "processing_time", None),
            error_message=document.error_message
        )
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving document: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error retrieving document"
        )


@app.get("/api/documents", response_model=DocumentListResponse)
async def list_documents(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    status_filter: Optional[str] = Query(None),
    current_user: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    List all documents with pagination and optional status filter.
    """
    try:
        query = db.query(Document)
        
        # Apply status filter if provided
        if status_filter:
            try:
                status_enum = ProcessingStatus(status_filter)
                query = query.filter(Document.status == status_enum)
            except ValueError:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid status filter: {status_filter}"
                )
        
        # Get total count
        total = query.count()
        
        # Get paginated results ordered by upload time (newest first)
        documents = query.order_by(Document.uploaded_at.desc()).offset(skip).limit(limit).all()
        
        logger.info(f"Retrieved {len(documents)} documents (total: {total})")
        
        return DocumentListResponse(
            documents=[
                DocumentResponse(
                    id=doc.id,
                    filename=doc.filename,
                    original_filename=doc.original_filename,
                    file_size=doc.file_size,
                    mime_type=doc.mime_type,
                    status=doc.status.value,
                    page_count=doc.page_count,
                    language_detected=doc.language_detected,
                    ocr_confidence=doc.ocr_confidence,
                    uploaded_at=doc.uploaded_at,
                    processed_at=doc.processed_at,
                    uploaded_by=doc.uploaded_by,
                    case_id=doc.case_id,
                    case_name=doc.case.name if doc.case else None
                )
                for doc in documents
            ],
            total=total,
            skip=skip,
            limit=limit
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error listing documents: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error retrieving documents"
        )


@app.delete("/api/documents/{document_id}")
async def delete_document(
    document_id: int,
    current_user: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Delete a document and all related data (embeddings, indices, files)
    """
    try:
        document = db.query(Document).filter(Document.id == document_id).first()
        
        if not document:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found"
            )
        
        doc_id_str = str(document_id)
        cleanup_results = {"file": False, "pgvector": False, "elasticsearch": False, "database": False}
        
        # 1. Delete uploaded file
        if os.path.exists(document.file_path):
            os.remove(document.file_path)
            cleanup_results["file"] = True
            logger.info(f"Deleted file: {document.file_path}")
        
        # 2. Delete PGVector embeddings (from ALL collections for this document)
        try:
            from app.pgvector_service import pgvector_service
            pgvector_service.delete_document(doc_id_str)  # None = delete from all collections
            cleanup_results["pgvector"] = True
            logger.info(f"Deleted PGVector embeddings for document {document_id}")
        except Exception as e:
            logger.warning(f"Could not delete PGVector embeddings: {e}")
        
        # 3. Delete Elasticsearch index
        try:
            from app.elasticsearch_service import elasticsearch_service
            elasticsearch_service.delete_document_index(doc_id_str)
            cleanup_results["elasticsearch"] = True
            logger.info(f"Deleted Elasticsearch index for document {document_id}")
        except Exception as e:
            logger.warning(f"Could not delete Elasticsearch index: {e}")
        
        # 4. Clean up any temporary OCR files
        try:
            import glob
            temp_patterns = [
                f"/tmp/*{document_id}*",
                f"/tmp/smart_ocr_*_{document_id}_*"
            ]
            for pattern in temp_patterns:
                for temp_file in glob.glob(pattern):
                    try:
                        os.remove(temp_file)
                        logger.debug(f"Deleted temp file: {temp_file}")
                    except Exception:
                        pass
        except Exception as e:
            logger.debug(f"Temp file cleanup: {e}")
        
        # 5. Delete database record (this will cascade to document_chunks if configured)
        db.delete(document)
        db.commit()
        cleanup_results["database"] = True
        
        logger.info(f"Document {document_id} deleted successfully: {cleanup_results}")
        
        return {
            "message": "Document deleted successfully",
            "cleanup": cleanup_results
        }
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting document: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error deleting document"
        )


# ============================================================================
# Search and RAG Endpoints
# ============================================================================

@app.post("/api/search")
async def search_documents(
    request: SearchRequest = Body(...),
    current_user: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Search documents using semantic search (RAG)
    """
    try:
        logger.info(f"Searching documents for query: {request.query}")

        from app.rag_service import rag_service
        results = rag_service.search(request.query)

        return {
            "query": request.query,
            "results": results
        }
    
    except Exception as e:
        logger.error(f"Error searching documents: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error searching documents"
        )


@app.post("/api/query")
async def query_documents(
    request: LLMQueryRequest = Body(...),
    current_user: str = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Query LLM with optional RAG context. Returns answer and sources."""
    try:
        from app.rag_service import rag_service

        if request.use_rag:
            # Use per-document collection name for proper retrieval
            doc_id_str = str(request.document_id) if request.document_id else None
            collection_name = f"doc_{request.document_id}" if request.document_id else "documents"
            
            result = await rag_service.query_with_rag(
                request.query,
                document_id=doc_id_str,
                collection_name=collection_name,
            )
            # result is already a dict: {"answer": ..., "sources": ..., "query": ...}
            return result
        else:
            # Use unified LLM service (local Ollama or Groq fallback)
            from app.llm_service import llm_service
            
            if not llm_service._initialized:
                await llm_service.initialize()
            
            llm = await llm_service.get_chat_llm()
            response = await llm.ainvoke(request.query)
            
            provider = "local" if llm_service.is_local else "remote"
            logger.info(f"Query answered using {provider} LLM")
            
            return {"answer": response.content, "sources": [], "query": request.query}
    except Exception as e:
        logger.error(f"Error querying LLM {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error querying LLM",
        )


# ============================================================================
# Analysis Endpoints
# ============================================================================
@app.post("/api/analyze")
async def analyze_document(
    raw_request: Request,
    request: AnalysisRequest | None = Body(default=None),
    document_id: int | None = Query(default=None),
    current_user: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Analyze a document using the Enhanced ReAct Agent (Groq LLM + RAG)
    """
    try:
        # Log request details
        try:
            raw_body = await raw_request.body()
        except Exception:
            raw_body = b""
        logger.info(f"/analyze called. body={request} query_document_id={document_id}")

        # Extract document_id
        doc_id = request.document_id if request else document_id
        if doc_id is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Missing document_id in request body or query parameter"
            )

        # Fetch document from database
        document = db.query(Document).filter(Document.id == doc_id).first()
        if not document:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found"
            )

        # Get file path - check multiple possible attribute names
        document_path = None
        for attr in ['filepath', 'file_path', 'path', 'file_location']:
            if hasattr(document, attr):
                document_path = getattr(document, attr)
                if document_path:
                    break
        
        # If no filepath attribute, construct from upload directory + filename
        if not document_path:
            filename = None
            for attr in ['filename', 'file_name', 'original_filename']:
                if hasattr(document, attr):
                    filename = getattr(document, attr)
                    if filename:
                        break
            
            if filename:
                from app.config import settings
                upload_dir = getattr(settings, 'UPLOAD_DIR', './uploads')
                document_path = os.path.join(upload_dir, filename)
            else:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Document record is missing file path information"
                )
        
        # Verify file exists
        if not os.path.exists(document_path):
            logger.error(f"Document file not found at path: {document_path}")
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document file not found: {document_path}"
            )

        # Get original filename
        original_filename = None
        for attr in ['original_filename', 'filename', 'file_name']:
            if hasattr(document, attr):
                original_filename = getattr(document, attr)
                if original_filename:
                    break
        
        if not original_filename:
            original_filename = f"document_{doc_id}.pdf"

        logger.info(f"Analyzing document {doc_id} from path: {document_path}")
        
        # Call ReAct agent
        analysis_result = await analysis_service.analyze_document_react(
            document_path=document_path,
            original_filename=original_filename,
            document_id=str(doc_id)
        )
        print(analysis_result)
        if not analysis_result.get("success"):
            error_msg = analysis_result.get('error', 'Unknown error')
            logger.error(f"Analysis failed: {error_msg}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Analysis failed: {error_msg}"
            )

        return {
            "document_id": doc_id,
            "analysis": analysis_result["analysis"],
            "analysis_type": analysis_result.get("analysis_type", "react_rag"),
            "filename": original_filename,
            "success": True
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error analyzing document: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected error: {str(e)}"
        )


# ============================================================================
# Chatbot Endpoint
# ============================================================================

@app.post("/api/chat", response_model=ChatbotResponse)
async def chat_with_document(
    request: ChatbotRequest = Body(...),
    current_user: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Chat with a document using AI-powered conversation.
    Supports document analysis, Q&A, and follow-up questions.
    """
    try:
        logger.info(f"Chat request for document {request.document_id}: {request.message[:100]}...")
        
        # Fetch document from database
        document = db.query(Document).filter(Document.id == request.document_id).first()
        if not document:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found"
            )
        
        # Verify document is processed
        if document.status != ProcessingStatus.COMPLETED:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Document is not ready for chat. Current status: {document.status.value}"
            )
        
        # Ensure RAG collection is initialized
        if document.ocr_text:
            await chat_service.initialize_document_collection(
                document_id=str(request.document_id),
                ocr_text=document.ocr_text,
                page_count=document.page_count or 1
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Document has no OCR text available for chat"
            )
        
        # Convert conversation history to list of dicts
        history = None
        if request.conversation_history:
            history = [
                {"role": msg.role, "content": msg.content}
                for msg in request.conversation_history
            ]
        
        # Get original filename
        original_filename = document.original_filename or document.filename or f"Document {request.document_id}"
        
        # Process chat message
        result = await chat_service.chat(
            message=request.message,
            document_id=str(request.document_id),
            conversation_history=history,
            original_filename=original_filename
        )
        
        from datetime import datetime
        
        # Build acronym processing result if available
        acronym_processing = None
        if result.get("acronym_processing"):
            from app.schemas import AcronymProcessingResult
            acronym_processing = AcronymProcessingResult(
                enabled=result["acronym_processing"].get("enabled", False),
                query_enhanced=result["acronym_processing"].get("query_enhanced", False),
                acronyms_in_query=result["acronym_processing"].get("acronyms_in_query"),
                acronyms_in_response=result["acronym_processing"].get("acronyms_in_response"),
                glossary=result["acronym_processing"].get("glossary"),
                agent_steps=result["acronym_processing"].get("agent_steps")
            )
        
        return ChatbotResponse(
            response=result["response"],
            document_id=request.document_id,
            document_name=original_filename,
            intent=result.get("intent", "question"),
            sources_used=result.get("sources_used", False),
            timestamp=datetime.now(),
            acronym_processing=acronym_processing
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in chat endpoint: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Chat error: {str(e)}"
        )


@app.post("/api/chat/stream")
async def chat_stream_with_document(
    request: ChatbotRequest = Body(...),
    current_user: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Stream chat response with a document using Server-Sent Events.
    Provides real-time token-by-token responses for better UX.
    """
    # Validate document exists and is ready
    document = db.query(Document).filter(Document.id == request.document_id).first()
    if not document:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found"
        )
    
    if document.status != ProcessingStatus.COMPLETED:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Document is not ready for chat. Current status: {document.status.value}"
        )
    
    if not document.ocr_text:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Document has no OCR text available for chat"
        )
    
    # Initialize RAG collection
    await chat_service.initialize_document_collection(
        document_id=str(request.document_id),
        ocr_text=document.ocr_text,
        page_count=document.page_count or 1
    )
    
    # Convert conversation history
    history = None
    if request.conversation_history:
        history = [
            {"role": msg.role, "content": msg.content}
            for msg in request.conversation_history
        ]
    
    original_filename = document.original_filename or document.filename or f"Document {request.document_id}"
    
    async def generate():
        """Generator for streaming response"""
        import json
        try:
            async for chunk in chat_service.chat_stream(
                message=request.message,
                document_id=str(request.document_id),
                conversation_history=history,
                original_filename=original_filename
            ):
                # JSON encode to preserve newlines and special characters
                encoded_chunk = json.dumps({"text": chunk})
                yield f"data: {encoded_chunk}\n\n"
            # Signal end of stream
            yield "data: [DONE]\n\n"
        except Exception as e:
            logger.error(f"Streaming error: {e}")
            yield f"data: [ERROR: {str(e)}]\n\n"
    
    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"  # Disable nginx buffering
        }
    )


@app.get("/api/statistics")
async def system_statistics(
    current_user: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Basic system statistics for dashboard
    """
    try:
        total = db.query(Document).count()
        pending = db.query(Document).filter(Document.status == ProcessingStatus.PENDING).count()
        processing = db.query(Document).filter(Document.status == ProcessingStatus.PROCESSING).count()
        completed = db.query(Document).filter(Document.status == ProcessingStatus.COMPLETED).count()
        failed = db.query(Document).filter(Document.status == ProcessingStatus.FAILED).count()
        
        # Calculate total pages processed
        from sqlalchemy import func
        total_pages_result = db.query(func.sum(Document.page_count)).filter(
            Document.status == ProcessingStatus.COMPLETED
        ).scalar()
        total_pages_processed = total_pages_result if total_pages_result else 0
        
        return {
            "total_documents": total,  # ✅ Changed from total_documents
            "pending": pending,
            "processing": processing,
            "completed": completed,
            "failed": failed,
            "total_pages_processed": total_pages_processed,  # ✅ Added this field
        }
        
    except Exception as e:
        logger.error(f"Error fetching statistics: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error fetching statistics"
        )


@app.get("/api/performance")
async def performance_statistics(
    current_user: str = Depends(get_current_user)
):
    """
    Get latency and cache performance statistics.
    
    Returns:
    - Embedding cache hit rates
    - Query cache hit rates  
    - P50, P95, P99 latencies for various components
    - Batch processor statistics
    """
    try:
        stats = {
            "cache": {},
            "latency": {},
            "batch_processor": {}
        }
        
        # Get cache statistics
        try:
            from app.cache_service import get_cache_stats
            stats["cache"] = get_cache_stats()
        except ImportError:
            stats["cache"] = {"status": "not_available"}
        
        # Get batch processor stats
        try:
            from app.batch_processor import embedding_batch_processor, background_task_queue
            stats["batch_processor"] = {
                "embedding": embedding_batch_processor.get_stats(),
                "background": background_task_queue.get_stats()
            }
        except ImportError:
            stats["batch_processor"] = {"status": "not_available"}
        
        # Get embedding service stats
        try:
            from app.embedding_client import embedding_client
            stats["embedding"] = {
                "model": embedding_client.current_model,
                "service": "microservice",
                "dimension": embedding_client.get_embedding_dimension()
            }
        except ImportError:
            stats["embedding"] = {"status": "not_available"}
        
        return {
            "status": "ok",
            "performance": stats,
            "targets": {
                "p95_latency_target_ms": 800,
                "cache_hit_rate_target": "70%"
            }
        }
        
    except Exception as e:
        logger.error(f"Error fetching performance stats: {e}")
        return {
            "status": "error",
            "error": str(e)
        }


@app.post("/api/cache/clear")
async def clear_cache(
    cache_type: str = Query("all", description="Cache type: 'embedding', 'query', or 'all'"),
    current_user: str = Depends(get_current_user)
):
    """
    Clear caches to free memory or force refresh.
    
    Args:
        cache_type: Which cache to clear ('embedding', 'query', or 'all')
    """
    try:
        from app.cache_service import embedding_cache, query_cache
        
        cleared = []
        
        if cache_type in ("embedding", "all"):
            embedding_cache.clear()
            cleared.append("embedding")
        
        if cache_type in ("query", "all"):
            query_cache.clear()
            cleared.append("query")
        
        logger.info(f"Caches cleared: {cleared}")
        
        return {
            "status": "ok",
            "cleared": cleared
        }
        
    except Exception as e:
        logger.error(f"Error clearing cache: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error clearing cache: {str(e)}"
        )


# ============================================================================
# Case Management Endpoints (Multi-document support)
# ============================================================================

@app.post("/api/cases", response_model=CaseResponse)
async def create_case(
    case_data: CaseCreate,
    current_user: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Create a new case folder for grouping related documents."""
    try:
        new_case = Case(
            name=case_data.name,
            description=case_data.description,
            case_number=case_data.case_number,
            created_by=current_user
        )
        db.add(new_case)
        db.commit()
        db.refresh(new_case)
        
        return CaseResponse(
            id=new_case.id,
            name=new_case.name,
            description=new_case.description,
            case_number=new_case.case_number,
            created_by=new_case.created_by,
            created_at=new_case.created_at,
            updated_at=new_case.updated_at,
            document_count=0,
            completed_count=0,
            documents=[]
        )
    except Exception as e:
        logger.error(f"Error creating case: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error creating case: {str(e)}"
        )


@app.get("/api/cases", response_model=CaseListResponse)
async def list_cases(
    current_user: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """List all cases."""
    try:
        cases = db.query(Case).order_by(Case.created_at.desc()).all()
        
        case_responses = []
        for case in cases:
            docs = [
                CaseDocumentSummary(
                    id=d.id,
                    original_filename=d.original_filename,
                    status=d.status.value,
                    page_count=d.page_count,
                    uploaded_at=d.uploaded_at
                )
                for d in case.documents
            ]
            completed_count = len([d for d in case.documents if d.status == ProcessingStatus.COMPLETED])
            
            case_responses.append(CaseResponse(
                id=case.id,
                name=case.name,
                description=case.description,
                case_number=case.case_number,
                created_by=case.created_by,
                created_at=case.created_at,
                updated_at=case.updated_at,
                document_count=len(case.documents),
                completed_count=completed_count,
                documents=docs
            ))
        
        return CaseListResponse(total=len(case_responses), cases=case_responses)
    except Exception as e:
        logger.error(f"Error listing cases: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error listing cases"
        )


@app.get("/api/cases/{case_id}", response_model=CaseResponse)
async def get_case(
    case_id: int,
    current_user: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get case details with all documents."""
    case = db.query(Case).filter(Case.id == case_id).first()
    if not case:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Case not found"
        )
    
    docs = [
        CaseDocumentSummary(
            id=d.id,
            original_filename=d.original_filename,
            status=d.status.value,
            page_count=d.page_count,
            uploaded_at=d.uploaded_at
        )
        for d in case.documents
    ]
    completed_count = len([d for d in case.documents if d.status == ProcessingStatus.COMPLETED])
    
    return CaseResponse(
        id=case.id,
        name=case.name,
        description=case.description,
        case_number=case.case_number,
        created_by=case.created_by,
        created_at=case.created_at,
        updated_at=case.updated_at,
        document_count=len(case.documents),
        completed_count=completed_count,
        documents=docs
    )


@app.put("/api/cases/{case_id}", response_model=CaseResponse)
async def update_case(
    case_id: int,
    case_data: CaseUpdate,
    current_user: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Update case details."""
    case = db.query(Case).filter(Case.id == case_id).first()
    if not case:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Case not found"
        )
    
    if case_data.name is not None:
        case.name = case_data.name
    if case_data.description is not None:
        case.description = case_data.description
    if case_data.case_number is not None:
        case.case_number = case_data.case_number
    
    db.commit()
    db.refresh(case)
    
    docs = [
        CaseDocumentSummary(
            id=d.id,
            original_filename=d.original_filename,
            status=d.status.value,
            page_count=d.page_count,
            uploaded_at=d.uploaded_at
        )
        for d in case.documents
    ]
    completed_count = len([d for d in case.documents if d.status == ProcessingStatus.COMPLETED])
    
    return CaseResponse(
        id=case.id,
        name=case.name,
        description=case.description,
        case_number=case.case_number,
        created_by=case.created_by,
        created_at=case.created_at,
        updated_at=case.updated_at,
        document_count=len(case.documents),
        completed_count=completed_count,
        documents=docs
    )


@app.delete("/api/cases/{case_id}")
async def delete_case(
    case_id: int,
    current_user: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Delete a case and optionally its documents."""
    case = db.query(Case).filter(Case.id == case_id).first()
    if not case:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Case not found"
        )
    
    # Documents are cascade deleted due to relationship setup
    db.delete(case)
    db.commit()
    
    return {"message": f"Case '{case.name}' deleted successfully"}


@app.post("/api/cases/{case_id}/documents")
async def upload_documents_to_case(
    case_id: int,
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
    current_user: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Upload multiple documents to a case."""
    case = db.query(Case).filter(Case.id == case_id).first()
    if not case:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Case not found"
        )
    
    uploaded_docs = []
    errors = []
    
    allowed_ext = ['.pdf', '.png', '.jpg', '.jpeg', '.tiff']
    
    for file in files:
        try:
            # Read file content
            file_content = await file.read()
            
            # Validate file size
            if len(file_content) > settings.MAX_FILE_SIZE:
                errors.append({"filename": file.filename, "error": "File too large"})
                continue
            
            # Validate file extension
            ext = Path(file.filename).suffix.lower()
            if ext not in allowed_ext:
                errors.append({"filename": file.filename, "error": f"Invalid file type: {ext}"})
                continue
            
            # Save file using document_service
            file_path = document_service.save_uploaded_file(file_content, file.filename)
            
            # Create document record with case_id
            doc = Document(
                filename=os.path.basename(file_path),
                original_filename=file.filename,
                file_path=file_path,
                file_size=len(file_content),
                mime_type=file.content_type,
                status=ProcessingStatus.PENDING,
                uploaded_by=current_user,
                case_id=case_id  # Associate with case
            )
            
            db.add(doc)
            db.commit()
            db.refresh(doc)
            
            logger.info(f"Document {doc.id} uploaded to case {case_id}")
            
            # Queue processing in background
            background_tasks.add_task(
                document_service.process_document,
                db,
                doc.id
            )
            
            uploaded_docs.append({
                "id": doc.id,
                "filename": doc.original_filename,
                "status": doc.status.value
            })
            
        except Exception as e:
            logger.error(f"Error uploading {file.filename}: {e}")
            errors.append({"filename": file.filename, "error": str(e)})
    
    return {
        "case_id": case_id,
        "case_name": case.name,
        "uploaded": uploaded_docs,
        "errors": errors,
        "total_uploaded": len(uploaded_docs),
        "total_errors": len(errors)
    }


@app.post("/api/cases/{case_id}/chat", response_model=CaseChatResponse)
async def chat_with_case(
    case_id: int,
    request: CaseChatRequest = Body(...),
    current_user: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Chat with all documents in a case.
    Queries across all completed documents and provides synthesized answers.
    """
    case = db.query(Case).filter(Case.id == case_id).first()
    if not case:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Case not found"
        )
    
    # Get completed documents
    completed_docs = [d for d in case.documents if d.status == ProcessingStatus.COMPLETED]
    
    if not completed_docs:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No completed documents in this case. Please wait for processing to complete."
        )
    
    # Initialize RAG collections for all documents
    for doc in completed_docs:
        if doc.ocr_text:
            await chat_service.initialize_document_collection(
                document_id=str(doc.id),
                ocr_text=doc.ocr_text,
                page_count=doc.page_count or 1
            )
    
    # Get document IDs and filenames
    document_ids = [str(d.id) for d in completed_docs]
    document_filenames = {str(d.id): d.original_filename for d in completed_docs}
    
    # Convert conversation history
    history = None
    if request.conversation_history:
        history = [
            {"role": msg.role, "content": msg.content}
            for msg in request.conversation_history
        ]
    
    # Chat with case
    result = await chat_service.chat_case(
        message=request.message,
        case_name=case.name,
        document_ids=document_ids,
        document_filenames=document_filenames,
        conversation_history=history
    )
    
    from datetime import datetime
    
    return CaseChatResponse(
        response=result["response"],
        case_id=case_id,
        case_name=case.name,
        documents_searched=result.get("documents_searched", len(completed_docs)),
        intent=result.get("intent", "question"),
        sources_used=result.get("sources_used", False),
        timestamp=datetime.now()
    )


@app.post("/api/cases/{case_id}/chat/stream")
async def chat_stream_with_case(
    case_id: int,
    request: CaseChatRequest = Body(...),
    current_user: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Stream chat response for a case (multiple documents).
    """
    case = db.query(Case).filter(Case.id == case_id).first()
    if not case:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Case not found"
        )
    
    completed_docs = [d for d in case.documents if d.status == ProcessingStatus.COMPLETED]
    
    if not completed_docs:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No completed documents in this case."
        )
    
    # Initialize RAG collections
    for doc in completed_docs:
        if doc.ocr_text:
            await chat_service.initialize_document_collection(
                document_id=str(doc.id),
                ocr_text=doc.ocr_text,
                page_count=doc.page_count or 1
            )
    
    document_ids = [str(d.id) for d in completed_docs]
    document_filenames = {str(d.id): d.original_filename for d in completed_docs}
    
    history = None
    if request.conversation_history:
        history = [
            {"role": msg.role, "content": msg.content}
            for msg in request.conversation_history
        ]
    
    async def generate():
        import json
        try:
            async for chunk in chat_service.chat_case_stream(
                message=request.message,
                case_name=case.name,
                document_ids=document_ids,
                document_filenames=document_filenames,
                conversation_history=history
            ):
                encoded_chunk = json.dumps({"text": chunk})
                yield f"data: {encoded_chunk}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as e:
            logger.error(f"Case streaming error: {e}")
            yield f"data: [ERROR: {str(e)}]\n\n"
    
    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


# ============================================================================
# Acronym Intelligence System Endpoints
# ============================================================================

@app.get("/api/acronyms/status")
async def get_acronym_status(
    current_user: str = Depends(get_current_user)
):
    """
    Get acronym database status and statistics.
    """
    try:
        from app.acronym_service import get_acronym_stats
        stats = await get_acronym_stats()
        return {
            "status": "available",
            "database": stats
        }
    except Exception as e:
        logger.error(f"Error getting acronym status: {e}")
        return {
            "status": "error",
            "error": str(e)
        }


@app.post("/api/acronyms/build-database")
async def build_acronym_database(
    document_text: str = Body(..., embed=True),
    current_user: str = Depends(get_current_user)
):
    """
    Build acronym database from a glossary document text.
    Agent 1: Database Builder workflow.
    """
    try:
        from app.acronym_service import acronym_orchestrator
        result = await acronym_orchestrator.build_acronym_database(document_text)
        return result
    except Exception as e:
        logger.error(f"Error building acronym database: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.post("/api/acronyms/enhance-query")
async def enhance_query(
    query: str = Body(..., embed=True),
    current_user: str = Depends(get_current_user)
):
    """
    Enhance user query with acronym expansions.
    Agent 2: Query Enhancement workflow.
    """
    try:
        from app.acronym_service import acronym_orchestrator
        result = await acronym_orchestrator.enhance_query(query)
        return result
    except Exception as e:
        logger.error(f"Error enhancing query: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.post("/api/acronyms/normalize-response")
async def normalize_response(
    llm_response: str = Body(..., embed=True),
    current_user: str = Depends(get_current_user)
):
    """
    Normalize LLM response to domain acronym format.
    Agent 3: Response Normalization workflow.
    """
    try:
        from app.acronym_service import acronym_orchestrator
        result = await acronym_orchestrator.normalize_response(llm_response)
        return result
    except Exception as e:
        logger.error(f"Error normalizing response: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.post("/api/acronyms/process-pipeline")
async def process_acronym_pipeline(
    query: str = Body(...),
    llm_response: str = Body(...),
    current_user: str = Depends(get_current_user)
):
    """
    Full pipeline: Query Enhancement → Response Normalization.
    Returns all processing steps for UI display.
    """
    try:
        from app.acronym_service import acronym_orchestrator
        result = await acronym_orchestrator.process_full_pipeline(query, llm_response)
        return result
    except Exception as e:
        logger.error(f"Error in acronym pipeline: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


@app.get("/api/acronyms/lookup/{abvn}")
async def lookup_acronym(
    abvn: str,
    current_user: str = Depends(get_current_user)
):
    """
    Look up a specific acronym.
    """
    try:
        from sqlalchemy import select, func
        from app.database import async_session
        from app.models import Acronym
        
        if async_session is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Async database session not available. Install asyncpg package."
            )
        
        async with async_session() as session:
            result = await session.execute(
                select(Acronym).where(
                    func.lower(Acronym.abvn) == abvn.lower()
                ).order_by(Acronym.frequency.desc())
            )
            acronyms = result.scalars().all()
            
            if not acronyms:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Acronym '{abvn}' not found"
                )
            
            return {
                "acronym": abvn,
                "meanings": [
                    {
                        "fullword": a.fullword,
                        "category": a.category,
                        "description": a.description,
                        "context_hint": a.context_hint,
                        "frequency": a.frequency
                    }
                    for a in acronyms
                ]
            }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error looking up acronym: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e)
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001, workers=4)
