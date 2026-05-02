"""
Pydantic schemas for request/response validation.
"""
from pydantic import BaseModel, Field, StringConstraints
from datetime import datetime
from typing import Optional, List, Annotated, Dict, Any
from enum import Enum


# ============================================================================
# Enums
# ============================================================================

class ProcessingStatus(str, Enum):
    """Document processing status enum"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


# ============================================================================
# Authentication Schemas
# ============================================================================

class Token(BaseModel):
    """JWT token response"""
    access_token: str
    token_type: str


class TokenData(BaseModel):
    """Token payload data"""
    username: Optional[str] = None


# ============================================================================
# Document Schemas
# ============================================================================

class DocumentResponse(BaseModel):
    """Response for document details"""
    id: int
    filename: str
    original_filename: str = ""
    file_size: int = 0
    mime_type: Optional[str] = None
    status: str
    page_count: Optional[int] = None
    language_detected: Optional[str] = None
    ocr_confidence: Optional[float] = None
    ocr_text: Optional[str] = None
    uploaded_at: Optional[datetime] = None
    processed_at: Optional[datetime] = None
    uploaded_by: str = ""
    processing_time: Optional[float] = None
    error_message: Optional[str] = None
    # Case information
    case_id: Optional[int] = None
    case_name: Optional[str] = None
    
    class Config:
        from_attributes = True


class DocumentListResponse(BaseModel):
    """Response for list of documents"""
    total: int
    skip: int
    limit: int
    documents: List[DocumentResponse]


class DocumentUploadResponse(BaseModel):
    """Response after uploading a document"""
    id: int
    filename: str
    message: str = ""
    status: str
    uploaded_at: datetime
    
    class Config:
        from_attributes = True


# ============================================================================
# Search and Query Schemas
# ============================================================================

class SearchRequest(BaseModel):
    """Request for document search"""
    query: Annotated[str, StringConstraints(min_length=1, max_length=500)]
    limit: int = Field(default=10, ge=1, le=100)


class LLMQueryRequest(BaseModel):
    """Request for LLM query with RAG"""
    query: Annotated[str, StringConstraints(min_length=1, max_length=1000)]
    document_id: Optional[int] = None
    use_rag: bool = True
    limit: int = Field(default=5, ge=1, le=100)


# ============================================================================
# Analysis Schemas
# ============================================================================

class AnalysisRequest(BaseModel):
    """Request for document analysis"""
    document_id: int
    custom_prompt: Optional[str] = None


# ============================================================================
# Document Chat Schemas (RAG-based)
# ============================================================================

class ChatMessage(BaseModel):
    """Single chat message"""
    role: str  # 'user' or 'assistant'
    content: str


class DocumentChatRequest(BaseModel):
    """Request for document-specific chat"""
    message: Annotated[str, StringConstraints(min_length=1, max_length=2000)]
    conversation_history: Optional[List[ChatMessage]] = None


class ChatSource(BaseModel):
    """Source reference from the document"""
    text: str
    page_number: int
    similarity_score: float


class DocumentChatResponse(BaseModel):
    """Response for document chat"""
    answer: str
    sources: List[ChatSource]
    document_id: int
    document_name: str


# ============================================================================
# Chatbot Schemas
# ============================================================================

class ChatbotMessage(BaseModel):
    """Single message in chatbot conversation"""
    role: str  # 'user' or 'assistant'
    content: str
    timestamp: Optional[datetime] = None


class ChatbotRequest(BaseModel):
    """Request for chatbot interaction"""
    message: Annotated[str, StringConstraints(min_length=1, max_length=5000)]
    document_id: int
    conversation_history: Optional[List[ChatbotMessage]] = None


class AcronymProcessingStep(BaseModel):
    """Single step in acronym agent processing"""
    agent: str
    step: str
    status: str  # 'processing', 'completed', 'error'
    details: Optional[Dict[str, Any]] = None
    duration_ms: Optional[float] = None


class AcronymInfo(BaseModel):
    """Information about an identified acronym"""
    acronym: str
    expansion: Optional[str] = None
    fullword: Optional[str] = None
    category: Optional[str] = None
    mentions: Optional[int] = None


class AcronymProcessingResult(BaseModel):
    """Result of acronym intelligence processing"""
    enabled: bool = False
    query_enhanced: bool = False
    acronyms_in_query: Optional[List[Dict[str, Any]]] = None
    acronyms_in_response: Optional[List[Dict[str, Any]]] = None
    glossary: Optional[str] = None
    agent_steps: Optional[List[Dict[str, Any]]] = None


class ChatbotResponse(BaseModel):
    """Response from chatbot"""
    response: str
    document_id: int
    document_name: str
    intent: str  # 'analysis', 'question', 'error'
    sources_used: bool = False
    timestamp: datetime
    acronym_processing: Optional[AcronymProcessingResult] = None


# ============================================================================
# Case Schemas (Multi-document support)
# ============================================================================

class CaseCreate(BaseModel):
    """Request to create a new case"""
    name: Annotated[str, StringConstraints(min_length=1, max_length=200)]
    description: Optional[str] = None
    case_number: Optional[str] = None  # Official case number (e.g., ECIR number)


class CaseUpdate(BaseModel):
    """Request to update a case"""
    name: Optional[str] = None
    description: Optional[str] = None
    case_number: Optional[str] = None


class CaseDocumentSummary(BaseModel):
    """Summary of a document within a case"""
    id: int
    original_filename: str
    status: str
    page_count: Optional[int] = None
    uploaded_at: Optional[datetime] = None
    
    class Config:
        from_attributes = True


class CaseResponse(BaseModel):
    """Response for case details"""
    id: int
    name: str
    description: Optional[str] = None
    case_number: Optional[str] = None
    created_by: str
    created_at: datetime
    updated_at: Optional[datetime] = None
    document_count: int = 0
    completed_count: int = 0
    documents: List[CaseDocumentSummary] = []
    
    class Config:
        from_attributes = True


class CaseListResponse(BaseModel):
    """Response for list of cases"""
    total: int
    cases: List[CaseResponse]


class CaseChatRequest(BaseModel):
    """Request for case-level chat (queries across all documents)"""
    message: Annotated[str, StringConstraints(min_length=1, max_length=5000)]
    conversation_history: Optional[List[ChatbotMessage]] = None


class CaseChatResponse(BaseModel):
    """Response from case-level chat"""
    response: str
    case_id: int
    case_name: str
    documents_searched: int
    intent: str
    sources_used: bool = False
    timestamp: datetime


# ============================================================================
# Tesseract OCR Schemas
# ============================================================================

class PreprocessingModeEnum(str, Enum):
    """Image preprocessing modes for Tesseract OCR"""
    NONE = "none"
    BASIC = "basic"
    STANDARD = "standard"
    AGGRESSIVE = "aggressive"


class TesseractExtractRequest(BaseModel):
    """Request to extract text using Tesseract OCR"""
    image_path: str = Field(..., description="Path to the image file")
    lang: Optional[str] = Field(None, description="Language codes (e.g., 'eng+hin+tam')")
    preprocessing: PreprocessingModeEnum = Field(
        PreprocessingModeEnum.STANDARD, 
        description="Image preprocessing mode"
    )


class OCRResultResponse(BaseModel):
    """OCR extraction result"""
    text: str
    confidence: float
    language: str
    char_count: int
    word_count: int
    processing_time_ms: float
    method: str = "Tesseract"
    page_number: Optional[int] = None


class TesseractExtractResponse(BaseModel):
    """Response from Tesseract text extraction"""
    status: str
    result: OCRResultResponse


class TesseractStatusResponse(BaseModel):
    """Tesseract service status response"""
    status: str
    available: bool
    version: Optional[str] = None
    config: Optional[dict] = None
    metrics: Optional[dict] = None
    error: Optional[str] = None


class TesseractLanguagesResponse(BaseModel):
    """Available Tesseract languages response"""
    available: bool
    languages: List[str]
    count: int = 0
    error: Optional[str] = None


class OCRDecisionEngineStatusResponse(BaseModel):
    """OCR Decision Engine status response"""
    status: str
    engine_type: Optional[str] = None
    total_decisions: Optional[int] = None
    tesseract_selected: Optional[int] = None
    llm_selected: Optional[int] = None
    avg_similarity: Optional[float] = None
    cache_hits: Optional[int] = None
    error: Optional[str] = None
