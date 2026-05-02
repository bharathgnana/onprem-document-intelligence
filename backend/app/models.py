from sqlalchemy import Column, Integer, String, DateTime, Text, Float, Enum, ForeignKey
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from app.database import Base
import enum

class ProcessingStatus(enum.Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class Case(Base):
    """
    A Case represents a collection of related documents (e.g., a legal case folder).
    Users can query across all documents in a case.
    """
    __tablename__ = "cases"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String, nullable=False, index=True)
    description = Column(Text)
    case_number = Column(String, index=True)  # Official case number (e.g., ECIR number)
    
    # Metadata
    created_by = Column(String, default="system")
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Relationships
    documents = relationship("Document", back_populates="case", cascade="all, delete-orphan")
    
    @property
    def document_count(self):
        return len(self.documents) if self.documents else 0
    
    @property
    def completed_documents(self):
        return [d for d in self.documents if d.status == ProcessingStatus.COMPLETED] if self.documents else []


class Document(Base):
    __tablename__ = "documents"
    
    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, nullable=False)
    original_filename = Column(String, nullable=False)
    file_path = Column(String, nullable=False)
    file_size = Column(Integer)
    mime_type = Column(String)
    
    # Case relationship (optional - document can be standalone or part of a case)
    case_id = Column(Integer, ForeignKey("cases.id"), nullable=True, index=True)
    case = relationship("Case", back_populates="documents")
    
    # Processing info
    status = Column(Enum(ProcessingStatus), default=ProcessingStatus.PENDING)
    language_detected = Column(String)
    page_count = Column(Integer)
    
    # OCR results
    ocr_text = Column(Text)
    ocr_confidence = Column(Float)
    
    # Metadata
    uploaded_by = Column(String, default="ed_jharkand")
    uploaded_at = Column(DateTime(timezone=True), server_default=func.now())
    processed_at = Column(DateTime(timezone=True))
    
    # Error tracking
    error_message = Column(Text)

class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    
    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, index=True)
    chunk_index = Column(Integer)
    text = Column(Text)
    page_number = Column(Integer)
    vector_id = Column(String)  # Chroma vector ID
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())


class Acronym(Base):
    """
    Domain acronyms database for terminology lookups.
    Supports semantic search and multi-meaning disambiguation.
    Seed with terminology specific to your vertical (legal, medical, finance, etc.).
    """
    __tablename__ = "acronyms"
    
    id = Column(Integer, primary_key=True, index=True)
    abvn = Column(String(50), index=True, nullable=False)  # Abbreviation (e.g., 'ASC', 'Bde')
    fullword = Column(String(500), nullable=False)  # Full expansion
    category = Column(String(50), index=True)  # logistics, formation, equipment, staff, operations, medical, signals, engineering
    description = Column(Text)  # Brief description of function/role
    context_hint = Column(String(100))  # Disambiguation context (e.g., 'formation_primary', 'medal_context')
    frequency = Column(Integer, default=0)  # Usage frequency counter
    
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())
    
    # Unique constraint on abvn + context_hint to allow same acronym with different meanings
    __table_args__ = (
        # Index for fast lookups
        {'extend_existing': True}
    )
