"""
Document Service - Handles document upload, processing, and OCR extraction.

Now includes Agentic OCR Decision Engine that intelligently selects between:
- Tesseract OCR (fast, traditional)
- LLM-based OCR (high-quality, using vision models)

The decision is based on sampling pages and comparing results.
"""
import os
import uuid
import logging
from typing import List, Tuple, Optional
from datetime import datetime
from pathlib import Path
from multiprocessing import cpu_count
from concurrent.futures import ThreadPoolExecutor, as_completed

import PyPDF2
import pdfplumber
from pdf2image import convert_from_path
from PIL import Image
from sqlalchemy.orm import Session

from app.models import Document, DocumentChunk, ProcessingStatus
from app.rag_service import rag_service
from app.config import settings


logger = logging.getLogger(__name__)

# Lazy-loaded OCR services
_tesseract_service = None
_smart_ocr_service = None


def _get_tesseract_service():
    """Get Tesseract OCR service (microservice client)"""
    global _tesseract_service
    if _tesseract_service is None:
        from app.tesseract_client import tesseract_client
        _tesseract_service = tesseract_client
        logger.info("Tesseract microservice client loaded")
    return _tesseract_service


def _get_smart_ocr_service():
    """Get Smart OCR Service (lazy loading)"""
    global _smart_ocr_service
    if _smart_ocr_service is None:
        try:
            from app.smart_ocr_service import smart_ocr_service
            _smart_ocr_service = smart_ocr_service
            logger.info("Smart OCR Service loaded (confidence-based LLM fallback)")
        except ImportError:
            logger.warning("Smart OCR Service not available")
    return _smart_ocr_service


class DocumentService:
    def __init__(self):
        """Initialize document service"""
        # Ensure upload directory exists
        Path(settings.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
        
        # Smart OCR settings (Tesseract first, TRT-LLM fallback)
        self.use_smart_ocr = getattr(settings, 'OCR_USE_SMART_SERVICE', True)
        self.smart_ocr_threshold = getattr(settings, 'OCR_CONFIDENCE_THRESHOLD', 0.93)
        
        # Initialize parallel processing settings
        available_workers = max(1, int(cpu_count() * 0.75))
        self.max_workers = min(available_workers, getattr(settings, 'OCR_MAX_WORKERS', 4))
        
        if self.use_smart_ocr:
            logger.info(f"Smart OCR ENABLED - Tesseract first, LLM fallback for confidence < {self.smart_ocr_threshold:.0%}")
    
    def save_uploaded_file(self, file_content: bytes, original_filename: str) -> str:
        """Save uploaded file and return path"""
        try:
            # Generate unique filename
            file_ext = Path(original_filename).suffix
            unique_filename = f"{uuid.uuid4()}{file_ext}"
            file_path = os.path.join(settings.UPLOAD_DIR, unique_filename)
            
            # Save file
            with open(file_path, 'wb') as f:
                f.write(file_content)
            
            return file_path
        except Exception as e:
            logger.error(f"Error saving file: {str(e)}")
            raise
    
    def _process_single_page(
        self, 
        image: Image.Image, 
        page_num: int, 
        temp_dir: str = "/tmp",
        use_tesseract: bool = False
    ) -> Tuple[str, float]:
        """
        Process a single page with OCR (designed for parallel execution).
        
        Args:
            image: PIL Image object
            page_num: Page number (for logging and temp file naming)
            temp_dir: Directory for temporary files
            use_tesseract: If True, use Tesseract OCR; otherwise use LLM OCR
            
        Returns:
            Tuple of (extracted_text, confidence_score)
        """
        temp_image_path = None
        try:
            # Save temporary image with unique name to avoid conflicts
            temp_image_path = os.path.join(temp_dir, f"page_{uuid.uuid4()}_{page_num}.png")
            image.save(temp_image_path, 'PNG')
            
            # Extract text using Tesseract OCR
            tesseract_service = _get_tesseract_service()
            if tesseract_service and tesseract_service.is_available():
                text, confidence, _ = tesseract_service.extract_text(temp_image_path)
                logger.info(f"[Tesseract] Processed page {page_num + 1} - {len(text)} chars, confidence: {confidence:.2f}")
            else:
                logger.error(f"Tesseract not available for page {page_num + 1}")
                text, confidence = "", 0.0
            
            return text, confidence
            
        except Exception as e:
            logger.error(f"Error processing page {page_num + 1}: {e}")
            return "", 0.0
        
        finally:
            # Clean up temp file
            if temp_image_path and os.path.exists(temp_image_path):
                try:
                    os.remove(temp_image_path)
                except Exception as e:
                    logger.warning(f"Failed to remove temp file {temp_image_path}: {e}")
    
    def _extract_text_sequential(self, pdf_path: str) -> Tuple[str, int, float]:
        """
        Extract text from PDF using sequential processing (original implementation).
        Used for small documents (<=5 pages).
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Tuple of (combined_text, page_count, average_confidence)
        """
        try:
            all_text = []
            total_confidence = 0
            page_count = 0
            
            # Convert PDF to images
            images = convert_from_path(pdf_path, dpi=getattr(settings, 'OCR_DPI', 300))
            page_count = len(images)
            
            logger.info(f"Processing {page_count} pages sequentially")
            
            for i, image in enumerate(images):
                text, confidence = self._process_single_page(image, i)
                all_text.append(text)
                total_confidence += confidence
            
            # Combine all text
            combined_text = "\n\n".join(all_text)
            avg_confidence = total_confidence / page_count if page_count > 0 else 0
            
            logger.info(f"Sequential processing completed: {len(combined_text)} chars, avg confidence: {avg_confidence:.2f}")
            
            return combined_text, page_count, avg_confidence
            
        except Exception as e:
            logger.error(f"Error in sequential PDF extraction: {str(e)}")
            raise
    
    def _extract_text_parallel(self, pdf_path: str) -> Tuple[str, int, float]:
        """
        Extract text from PDF using parallel processing.
        Used for medium-sized documents (6-50 pages by default).
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Tuple of (combined_text, page_count, average_confidence)
        """
        try:
            logger.info(f"Starting parallel OCR extraction from PDF: {pdf_path}")
            
            # Convert PDF to images
            images = convert_from_path(pdf_path, dpi=getattr(settings, 'OCR_DPI', 300))
            page_count = len(images)
            
            logger.info(f"PDF converted to {page_count} images, starting parallel processing with {self.max_workers} workers")
            
            # Process pages in parallel using ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                # Submit all pages for processing
                future_to_page = {
                    executor.submit(self._process_single_page, img, i): i 
                    for i, img in enumerate(images)
                }
                
                # Collect results in order
                page_results = [None] * page_count
                
                # Process completed futures as they finish
                for future in as_completed(future_to_page):
                    page_num = future_to_page[future]
                    try:
                        text, confidence = future.result()
                        page_results[page_num] = (text, confidence)
                    except Exception as e:
                        logger.error(f"Page {page_num + 1} processing failed: {e}")
                        page_results[page_num] = ("", 0.0)
            
            # Combine results
            all_text = [text for text, _ in page_results if text]
            all_confidences = [conf for _, conf in page_results if conf > 0]
            
            combined_text = "\n\n".join(all_text)
            avg_confidence = sum(all_confidences) / len(all_confidences) if all_confidences else 0.0
            
            logger.info(f"Parallel OCR completed: {len(combined_text)} chars, avg confidence: {avg_confidence:.2f}")
            
            return combined_text, page_count, avg_confidence
            
        except Exception as e:
            logger.error(f"Error in parallel PDF extraction: {str(e)}")
            raise
    
    def _extract_text_batched(self, pdf_path: str, batch_size: int = None) -> Tuple[str, int, float]:
        """
        Extract text from PDF using batched parallel processing.
        Used for large documents (>50 pages by default) to manage memory.
        
        Args:
            pdf_path: Path to the PDF file
            batch_size: Number of pages to process in each batch
            
        Returns:
            Tuple of (combined_text, page_count, average_confidence)
        """
        try:
            if batch_size is None:
                batch_size = getattr(settings, 'OCR_BATCH_SIZE', 10)
            
            logger.info(f"Starting batched parallel OCR extraction from PDF: {pdf_path}")
            
            # Get total page count first - with fallback
            page_count = self._get_pdf_page_count(pdf_path)
            
            logger.info(f"PDF has {page_count} pages, processing in batches of {batch_size}")
            
            all_texts = []
            all_confidences = []
            
            # Process in batches
            for batch_start in range(0, page_count, batch_size):
                batch_end = min(batch_start + batch_size, page_count)
                logger.info(f"Processing batch: pages {batch_start + 1} to {batch_end}")
                
                try:
                    # Convert only the current batch to images
                    images = convert_from_path(
                        pdf_path, 
                        dpi=getattr(settings, 'OCR_DPI', 300),
                        first_page=batch_start + 1,
                        last_page=batch_end
                    )
                    
                    # Process batch in parallel
                    with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                        future_to_page = {
                            executor.submit(self._process_single_page, img, batch_start + i): i 
                            for i, img in enumerate(images)
                        }
                        
                        batch_results = [None] * len(images)
                        
                        for future in as_completed(future_to_page):
                            page_num = future_to_page[future]
                            try:
                                text, confidence = future.result()
                                batch_results[page_num] = (text, confidence)
                            except Exception as e:
                                logger.error(f"Page {batch_start + page_num + 1} failed: {e}")
                                batch_results[page_num] = ("", 0.0)
                    
                    # Collect batch results
                    for text, conf in batch_results:
                        if text:
                            all_texts.append(text)
                        if conf > 0:
                            all_confidences.append(conf)
                    
                    logger.info(f"Batch completed: {len(batch_results)} pages processed")
                    
                except Exception as e:
                    logger.error(f"Error processing batch {batch_start + 1} to {batch_end}: {e}")
                    # Continue with next batch instead of failing completely
                    continue
            
            # Combine all results
            combined_text = "\n\n".join(all_texts)
            avg_confidence = sum(all_confidences) / len(all_confidences) if all_confidences else 0.0
            
            logger.info(f"Batched parallel OCR completed: {len(combined_text)} chars, avg confidence: {avg_confidence:.2f}")
            
            return combined_text, page_count, avg_confidence
            
        except Exception as e:
            logger.error(f"Error in batched parallel PDF extraction: {str(e)}")
            raise
    
    def _extract_text_parallel_direct(self, pdf_path: str) -> Tuple[str, int, float]:
        """
        Extract text from PDF using parallel processing without pre-checking page count.
        Used as fallback when PyPDF2 cannot read the PDF structure.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Tuple of (combined_text, page_count, average_confidence)
        """
        try:
            logger.info(f"Starting direct parallel OCR extraction from PDF (fallback): {pdf_path}")
            
            # Convert PDF to images (pdf2image is more robust than PyPDF2)
            images = convert_from_path(pdf_path, dpi=getattr(settings, 'OCR_DPI', 300))
            page_count = len(images)
            
            logger.info(f"PDF converted to {page_count} images, starting parallel processing with {self.max_workers} workers")
            
            # Process pages in parallel using ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                # Submit all pages for processing
                future_to_page = {
                    executor.submit(self._process_single_page, img, i): i 
                    for i, img in enumerate(images)
                }
                
                # Collect results in order
                page_results = [None] * page_count
                
                # Process completed futures as they finish
                for future in as_completed(future_to_page):
                    page_num = future_to_page[future]
                    try:
                        text, confidence = future.result()
                        page_results[page_num] = (text, confidence)
                    except Exception as e:
                        logger.error(f"Page {page_num + 1} processing failed: {e}")
                        page_results[page_num] = ("", 0.0)
            
            # Combine results
            all_text = [text for text, _ in page_results if text]
            all_confidences = [conf for _, conf in page_results if conf > 0]
            
            combined_text = "\n\n".join(all_text)
            avg_confidence = sum(all_confidences) / len(all_confidences) if all_confidences else 0.0
            
            logger.info(f"Direct parallel OCR completed: {len(combined_text)} chars, avg confidence: {avg_confidence:.2f}")
            
            return combined_text, page_count, avg_confidence
            
        except Exception as e:
            logger.error(f"Error in direct parallel PDF extraction: {str(e)}")
            raise
    
    def _get_pdf_page_count(self, pdf_path: str) -> int:
        """
        Get PDF page count with fallback methods.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            int: Page count
        """
        try:
            # Method 1: Try PyPDF2
            try:
                reader = PyPDF2.PdfReader(pdf_path)
                page_count = len(reader.pages)
                logger.info(f"Page count obtained from PyPDF2: {page_count}")
                return page_count
            except Exception as e:
                logger.warning(f"PyPDF2 failed to read PDF: {e}")
            
            # Method 2: Try pdfplumber
            try:
                with pdfplumber.open(pdf_path) as pdf:
                    page_count = len(pdf.pages)
                    logger.info(f"Page count obtained from pdfplumber: {page_count}")
                    return page_count
            except Exception as e:
                logger.warning(f"pdfplumber failed to read PDF: {e}")
            
            # Method 3: Fall back to pdf2image (convert one page to test)
            logger.info("Using pdf2image for page count detection (slow method)")
            images = convert_from_path(pdf_path, dpi=getattr(settings, 'OCR_DPI', 300))
            page_count = len(images)
            logger.info(f"Page count obtained from pdf2image: {page_count}")
            return page_count
            
        except Exception as e:
            logger.error(f"All methods failed to get page count: {e}")
            # Return default page count as last resort
            logger.warning("Using default page count of 1 as fallback")
            return 1
    
    def extract_text_from_pdf(self, pdf_path: str) -> Tuple[str, int, float]:
        """
        Smart PDF text extraction that automatically chooses optimal strategy.
        
        Strategy selection (in order of priority):
        1. Smart OCR Service: Tesseract first, LLM fallback for low-confidence pages
        2. OCR Decision Engine: Sample pages to decide Tesseract vs LLM
        3. Direct LLM OCR with parallel/sequential based on hardware
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Tuple of (combined_text, page_count, average_confidence)
        """
        try:
            # =========================================================
            # SMART OCR: Tesseract first, LLM fallback for low confidence
            # =========================================================
            if self.use_smart_ocr:
                smart_ocr = _get_smart_ocr_service()
                if smart_ocr:
                    try:
                        logger.info(
                            f"Using Smart OCR (threshold={self.smart_ocr_threshold:.0%}): "
                            f"Tesseract first, LLM fallback for low-confidence pages"
                        )
                        
                        # Run async in sync context
                        import asyncio
                        try:
                            loop = asyncio.get_event_loop()
                        except RuntimeError:
                            loop = asyncio.new_event_loop()
                            asyncio.set_event_loop(loop)
                        
                        result = loop.run_until_complete(
                            smart_ocr.process_document(pdf_path)
                        )
                        
                        combined_text = result.get_combined_text()
                        
                        logger.info(
                            f"Smart OCR complete: {result.total_pages} pages, "
                            f"{result.llm_pages} LLM-enhanced, "
                            f"avg confidence: {result.avg_final_confidence:.1%}, "
                            f"time: {result.total_time_ms:.0f}ms"
                        )
                        
                        return combined_text, result.total_pages, result.avg_final_confidence
                        
                    except Exception as e:
                        logger.warning(f"Smart OCR failed, falling back to legacy: {e}")
            
            # =========================================================
            # LEGACY: OCR Decision Engine or direct LLM OCR
            # =========================================================
            
            # Try to get page count first
            page_count = None
            try:
                reader = PyPDF2.PdfReader(pdf_path)
                page_count = len(reader.pages)
                logger.info(f"PDF has {page_count} pages")
            except Exception as e:
                logger.warning(f"PyPDF2 failed to read PDF structure: {e}")
                page_count = self._get_pdf_page_count(pdf_path)
            
            # Use Tesseract OCR via strategy method
            logger.info(f"Using TESSERACT OCR for {page_count} pages")
            return self._extract_text_with_strategy(pdf_path, use_tesseract=True)
                
        except Exception as e:
            logger.error(f"Primary extraction method failed: {str(e)}")
            logger.info("Attempting fallback: sequential LLM OCR extraction")
            try:
                return self._extract_text_sequential(pdf_path)
            except Exception as fallback_error:
                logger.error(f"Fallback extraction also failed: {str(fallback_error)}")
                raise Exception(f"All extraction methods failed. Primary: {str(e)}, Fallback: {str(fallback_error)}")
    
    def _extract_text_with_strategy(
        self, 
        pdf_path: str, 
        use_tesseract: bool = False
    ) -> Tuple[str, int, float]:
        """
        Extract text from PDF using specified OCR strategy.
        Tesseract is CPU-based and can run in parallel efficiently.
        
        Args:
            pdf_path: Path to the PDF file
            use_tesseract: If True, use Tesseract OCR; otherwise use LLM OCR
            
        Returns:
            Tuple of (combined_text, page_count, average_confidence)
        """
        try:
            all_text = []
            total_confidence = 0
            
            # Convert PDF to images
            images = convert_from_path(pdf_path, dpi=getattr(settings, 'OCR_DPI', 300))
            page_count = len(images)
            
            strategy_name = "Tesseract" if use_tesseract else "LLM"
            
            if use_tesseract:
                # Tesseract is CPU-based - can parallelize efficiently
                max_workers = min(4, page_count)
                logger.info(f"Processing {page_count} pages with {strategy_name} (parallel, {max_workers} workers)")
                
                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    future_to_page = {
                        executor.submit(
                            self._process_single_page, img, i, "/tmp", True
                        ): i for i, img in enumerate(images)
                    }
                    
                    page_results = [None] * page_count
                    
                    for future in as_completed(future_to_page):
                        page_num = future_to_page[future]
                        try:
                            text, confidence = future.result()
                            page_results[page_num] = (text, confidence)
                        except Exception as e:
                            logger.error(f"Page {page_num + 1} failed: {e}")
                            page_results[page_num] = ("", 0.0)
                    
                    all_text = [text for text, _ in page_results if text]
                    all_confidences = [conf for _, conf in page_results if conf > 0]
                    
                    combined_text = "\n\n".join(all_text)
                    avg_confidence = sum(all_confidences) / len(all_confidences) if all_confidences else 0.0
            else:
                # LLM OCR - sequential for GPU
                logger.info(f"Processing {page_count} pages with {strategy_name} (sequential)")
                
                for i, image in enumerate(images):
                    text, confidence = self._process_single_page(image, i, "/tmp", False)
                    all_text.append(text)
                    total_confidence += confidence
                
                combined_text = "\n\n".join(all_text)
                avg_confidence = total_confidence / page_count if page_count > 0 else 0
            
            logger.info(
                f"{strategy_name} extraction completed: "
                f"{len(combined_text)} chars, avg confidence: {avg_confidence:.2f}"
            )
            
            return combined_text, page_count, avg_confidence
            
        except Exception as e:
            logger.error(f"Error in {strategy_name} PDF extraction: {str(e)}")
            raise
    
    def extract_text_from_image(self, image_path: str) -> Tuple[str, int, float]:
        """Extract text from image using OCR"""
        try:
            tesseract_service = _get_tesseract_service()
            if tesseract_service and tesseract_service.is_available():
                text, confidence, _ = tesseract_service.extract_text(image_path)
                return text, 1, confidence
            else:
                logger.error("Tesseract not available for image extraction")
                return "", 1, 0.0
        except Exception as e:
            logger.error(f"Error extracting text from image: {str(e)}")
            raise
    
    def chunk_text(self, text: str, chunk_size: int = None, overlap: int = None) -> List[str]:
        """Split text into chunks with overlap"""
        if chunk_size is None:
            chunk_size = settings.CHUNK_SIZE
        if overlap is None:
            overlap = settings.CHUNK_OVERLAP
        
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk = ' '.join(words[i:i + chunk_size])
            if chunk:
                chunks.append(chunk)
        
        return chunks
    
    def process_document(self, db: Session, document_id: int):
        """Process a document through the complete pipeline"""
        try:
            # Get document from database
            document = db.query(Document).filter(Document.id == document_id).first()
            if not document:
                logger.error(f"Document {document_id} not found")
                return
            
            # Update status to processing
            document.status = ProcessingStatus.PROCESSING
            db.commit()
            
            logger.info(f"Starting processing for document {document_id}: {document.original_filename}")
            
            # Extract text based on file type
            file_ext = Path(document.file_path).suffix.lower()
            
            if file_ext == '.pdf':
                text, page_count, confidence = self.extract_text_from_pdf(document.file_path)
            elif file_ext in ['.png', '.jpg', '.jpeg', '.tiff']:
                text, page_count, confidence = self.extract_text_from_image(document.file_path)
            else:
                raise ValueError(f"Unsupported file type: {file_ext}")
            
            # Detect language
            from langdetect import detect
            try:
                language = detect(text)
            except:
                language = "unknown"
            
            # Update document with OCR results
            document.ocr_text = text
            document.ocr_confidence = confidence
            document.page_count = page_count
            document.language_detected = language
            
            # Chunk text
            chunks = self.chunk_text(text)
            
            # If OCR produced no usable text, mark the document failed and stop processing
            if not chunks:
                logger.error(f"No text chunks were created from OCR for document {document_id}; marking as FAILED")
                document.status = ProcessingStatus.FAILED
                document.error_message = "OCR produced no usable text"
                db.commit()
                return
            
            # Create document chunks and store in vector DB
            chunk_data = []
            for i, chunk_text in enumerate(chunks):
                # Save to database
                chunk = DocumentChunk(
                    document_id=document_id,
                    chunk_index=i,
                    text=chunk_text,
                    page_number=i // 5 + 1,  # Approximate page number
                    vector_id=f"doc_{document_id}_chunk_{i}"
                )
                db.add(chunk)
                
                chunk_data.append({
                    'chunk_index': i,
                    'text': chunk_text,
                    'page_number': chunk.page_number
                })
            
            # Add to vector database (ChromaDB)
            rag_service.add_documents(document_id, chunk_data)
            
            # Also index in Elasticsearch for hybrid search
            try:
                from app.elasticsearch_service import elasticsearch_service
                
                # Prepare chunks for Elasticsearch
                es_chunks = []
                for chunk in chunk_data:
                    es_chunks.append({
                        'text': chunk['text'],
                        'chunk_index': chunk['chunk_index'],
                        'page': chunk['page_number'],
                        'total_pages': page_count,
                        'metadata': {}
                    })
                
                # Index in Elasticsearch
                es_success = elasticsearch_service.index_document_chunks(
                    document_id=str(document_id),
                    chunks=es_chunks,
                    original_filename=document.original_filename,
                    document_type=getattr(document, 'document_type', None),
                    uploaded_at=document.uploaded_at.isoformat() if document.uploaded_at else None
                )
                
                if es_success:
                    logger.info(f"Successfully indexed {len(es_chunks)} chunks in Elasticsearch for document {document_id}")
                else:
                    logger.warning(f"Elasticsearch indexing failed for document {document_id}, but ChromaDB indexing succeeded")
            except Exception as e:
                logger.warning(f"Could not index in Elasticsearch (continuing with ChromaDB only): {e}")
            
            # Update status to completed
            document.status = ProcessingStatus.COMPLETED
            document.processed_at = datetime.utcnow()
            
            db.commit()
            
            logger.info(f"Successfully processed document {document_id}")
            
        except Exception as e:
            logger.error(f"Error processing document {document_id}: {str(e)}", exc_info=True)
            
            # Update status to failed
            document = db.query(Document).filter(Document.id == document_id).first()
            if document:
                document.status = ProcessingStatus.FAILED
                document.error_message = str(e)
                db.commit()


document_service = DocumentService()
