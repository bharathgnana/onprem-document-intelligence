"""
Smart OCR Service - Confidence-Based LLM Fallback

This service implements an optimized OCR pipeline:
1. First Pass: Run Tesseract on ALL pages (fast, via Tesseract Service)
2. Store Results: Save text, page numbers, and confidence scores
3. LLM Fallback: Only run LLM OCR on pages with confidence < threshold
4. Merge Results: Combine best results from both methods

Benefits:
- Faster processing (Tesseract is 10-100x faster than LLM OCR)
- Lower GPU memory usage (LLM only runs on problematic pages)
- Better overall quality (LLM fixes low-quality pages)

Performance Optimizations:
- ProcessPoolExecutor for true parallel page processing (bypasses GIL)
- OMP_THREAD_LIMIT=1 in Tesseract service (no internal threading contention)
- Configurable for DGX Spark (64+ workers)
- Speed-optimized Tesseract configs (--oem 1 --psm 6)
"""
import asyncio
import logging
import os
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
from pdf2image import convert_from_path

from app.config import settings

# Disable OpenMP threading for true parallelism in spawned processes
os.environ['OMP_THREAD_LIMIT'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'

# GPU preprocessing flag
USE_GPU_PREPROCESSING = os.getenv("USE_GPU_PREPROCESSING", "true").lower() == "true"

logger = logging.getLogger(__name__)


@dataclass
class PageOCRResult:
    """OCR result for a single page"""
    page_number: int
    text: str
    confidence: float
    char_count: int
    word_count: int
    method: str  # "tesseract" or "llm"
    processing_time_ms: float = 0.0
    needs_llm_fallback: bool = False
    llm_enhanced: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "page_number": self.page_number,
            "text": self.text,
            "confidence": self.confidence,
            "char_count": self.char_count,
            "word_count": self.word_count,
            "method": self.method,
            "processing_time_ms": self.processing_time_ms,
            "llm_enhanced": self.llm_enhanced,
        }


@dataclass
class DocumentOCRResult:
    """Complete OCR result for a document"""
    document_id: Optional[str] = None
    total_pages: int = 0
    pages: List[PageOCRResult] = field(default_factory=list)
    
    # Statistics
    tesseract_pages: int = 0
    llm_pages: int = 0
    avg_tesseract_confidence: float = 0.0
    avg_final_confidence: float = 0.0
    
    # Timing
    tesseract_time_ms: float = 0.0
    llm_time_ms: float = 0.0
    total_time_ms: float = 0.0
    
    def get_combined_text(self) -> str:
        """Get all text combined in page order"""
        sorted_pages = sorted(self.pages, key=lambda p: p.page_number)
        return "\n\n".join(p.text for p in sorted_pages if p.text)
    
    def get_page_text(self, page_number: int) -> Optional[str]:
        """Get text for a specific page"""
        for page in self.pages:
            if page.page_number == page_number:
                return page.text
        return None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "document_id": self.document_id,
            "total_pages": self.total_pages,
            "tesseract_pages": self.tesseract_pages,
            "llm_pages": self.llm_pages,
            "avg_tesseract_confidence": round(self.avg_tesseract_confidence, 3),
            "avg_final_confidence": round(self.avg_final_confidence, 3),
            "tesseract_time_ms": round(self.tesseract_time_ms, 1),
            "llm_time_ms": round(self.llm_time_ms, 1),
            "total_time_ms": round(self.total_time_ms, 1),
            "pages": [p.to_dict() for p in self.pages],
        }


class SmartOCRService:
    """
    Smart OCR Service with confidence-based LLM fallback.
    
    Usage:
        service = SmartOCRService()
        result = await service.process_document("/path/to/document.pdf")
        
        # Access results
        print(f"Total pages: {result.total_pages}")
        print(f"LLM enhanced: {result.llm_pages} pages")
        print(f"Combined text: {result.get_combined_text()[:500]}")
    """
    
    # Default confidence threshold (90%)
    DEFAULT_CONFIDENCE_THRESHOLD = 0.90
    
    def __init__(
        self,
        confidence_threshold: float = None,
        tesseract_lang: str = None,
        max_workers: int = None,
    ):
        """
        Initialize Smart OCR Service.
        
        Args:
            confidence_threshold: Pages below this confidence get LLM fallback (default 0.90)
            tesseract_lang: Tesseract language codes (default from settings)
            max_workers: Max parallel workers for Tesseract (default from settings)
        """
        self.confidence_threshold = confidence_threshold or float(
            getattr(settings, 'OCR_CONFIDENCE_THRESHOLD', self.DEFAULT_CONFIDENCE_THRESHOLD)
        )
        self.tesseract_lang = tesseract_lang or getattr(
            settings, 'TESSERACT_DEFAULT_LANG', 'eng+hin'
        )
        self.max_workers = max_workers or int(
            getattr(settings, 'OCR_MAX_WORKERS', 8)
        )
        
        # Lazy-loaded services
        self._tesseract_client = None
        self._llm_ocr = None
        
        logger.info(
            f"SmartOCRService initialized "
            f"(threshold={self.confidence_threshold:.0%}, lang={self.tesseract_lang})"
        )
    
    def _get_tesseract_client(self):
        """Get Tesseract client (microservice)"""
        if self._tesseract_client is None:
            from app.tesseract_client import tesseract_client
            self._tesseract_client = tesseract_client
            logger.info("Using Tesseract microservice client")
        return self._tesseract_client
    
    def _get_llm_ocr(self):
        """Get LLM OCR service (lazy loading) - uses Ollama vision models"""
        if self._llm_ocr is None:
            # Use LLM service for vision OCR
            try:
                from app.llm_service import llm_service
                self._llm_ocr = llm_service
                logger.info("Using Ollama for vision OCR fallback")
            except ImportError:
                logger.warning("LLM service not available for vision OCR")
            
            if self._llm_ocr is None:
                logger.warning("No LLM OCR service available - using Tesseract only")
        return self._llm_ocr
    
    async def process_document(
        self,
        pdf_path: str,
        document_id: str = None,
        dpi: int = 300,
    ) -> DocumentOCRResult:
        """
        Process a PDF document with smart OCR.
        
        Pipeline:
        1. Convert PDF to images
        2. GPU preprocessing (grayscale, binarization) - 2-5x faster
        3. First Pass: Tesseract on ALL pages (parallel)
        4. Second Pass: LLM on low-confidence pages only
        
        Args:
            pdf_path: Path to PDF file
            document_id: Optional document identifier
            dpi: DPI for PDF to image conversion
            
        Returns:
            DocumentOCRResult with all page results
        """
        start_time = time.perf_counter()
        
        result = DocumentOCRResult(
            document_id=document_id or str(uuid.uuid4())
        )
        
        logger.info(f"Starting smart OCR for: {pdf_path}")
        
        # Convert PDF to images
        try:
            images = convert_from_path(pdf_path, dpi=dpi)
            result.total_pages = len(images)
            logger.info(f"Converted PDF to {result.total_pages} images")
        except Exception as e:
            logger.error(f"Failed to convert PDF: {e}")
            raise
        
        # =====================================================
        # GPU PREPROCESSING: Accelerate image preparation
        # Uses GPU Preprocessing Service (microservice) for batch processing
        # Can cut per-page preprocessing time by 2-5x
        # =====================================================
        if USE_GPU_PREPROCESSING:
            try:
                from app.gpu_preprocess_client import gpu_preprocess_client
                
                preprocess_start = time.perf_counter()
                processed_images, metadata = await gpu_preprocess_client.preprocess_batch(
                    images,
                    grayscale=True,
                    binarize=True,
                    downsample=False  # Keep original resolution for OCR
                )
                
                # Replace original images with preprocessed versions
                if processed_images:
                    images = processed_images
                
                preprocess_time = (time.perf_counter() - preprocess_start) * 1000
                logger.info(
                    f"GPU preprocessing complete: {len(images)} images in {preprocess_time:.0f}ms "
                    f"(backend: {metadata.get('backend', 'unknown')})"
                )
            except ImportError as e:
                logger.warning(f"GPU preprocessing client not available: {e}")
            except Exception as e:
                logger.warning(f"GPU preprocessing failed, using raw images: {e}")
        
        # =============================================
        # FIRST PASS: Tesseract on ALL pages
        # =============================================
        tesseract_start = time.perf_counter()
        
        tesseract_results = await self._tesseract_first_pass(images)
        
        result.tesseract_time_ms = (time.perf_counter() - tesseract_start) * 1000
        
        # Analyze results and identify low-confidence pages
        low_confidence_pages = []
        tesseract_confidences = []
        
        for page_result in tesseract_results:
            result.pages.append(page_result)
            tesseract_confidences.append(page_result.confidence)
            
            if page_result.confidence < self.confidence_threshold:
                page_result.needs_llm_fallback = True
                low_confidence_pages.append(page_result.page_number)
        
        result.tesseract_pages = result.total_pages
        result.avg_tesseract_confidence = (
            sum(tesseract_confidences) / len(tesseract_confidences)
            if tesseract_confidences else 0.0
        )
        
        logger.info(
            f"First pass complete: {result.total_pages} pages, "
            f"avg confidence: {result.avg_tesseract_confidence:.1%}, "
            f"low confidence: {len(low_confidence_pages)} pages"
        )
        
        # =============================================
        # SECOND PASS: LLM on low-confidence pages only
        # =============================================
        if low_confidence_pages:
            llm_start = time.perf_counter()
            
            logger.info(
                f"Running LLM OCR on {len(low_confidence_pages)} low-confidence pages: "
                f"{low_confidence_pages}"
            )
            
            # Get images for low-confidence pages
            low_conf_images = [
                (page_num, images[page_num - 1])
                for page_num in low_confidence_pages
            ]
            
            llm_results = await self._llm_second_pass(low_conf_images)
            
            # Merge LLM results into main results
            for llm_result in llm_results:
                # Find and update the corresponding page
                for i, page in enumerate(result.pages):
                    if page.page_number == llm_result.page_number:
                        # Replace with LLM result if it's better
                        if llm_result.char_count > 0:
                            result.pages[i] = llm_result
                            result.pages[i].llm_enhanced = True
                        break
            
            result.llm_time_ms = (time.perf_counter() - llm_start) * 1000
            result.llm_pages = len(low_confidence_pages)
            
            logger.info(f"LLM pass complete: enhanced {result.llm_pages} pages")
        
        # Calculate final statistics
        final_confidences = [p.confidence for p in result.pages]
        result.avg_final_confidence = (
            sum(final_confidences) / len(final_confidences)
            if final_confidences else 0.0
        )
        
        result.total_time_ms = (time.perf_counter() - start_time) * 1000
        
        logger.info(
            f"Smart OCR complete: {result.total_pages} pages in {result.total_time_ms:.0f}ms, "
            f"final confidence: {result.avg_final_confidence:.1%}"
        )
        
        return result
    
    async def _tesseract_first_pass(
        self,
        images: List[Image.Image],
    ) -> List[PageOCRResult]:
        """
        Run Tesseract on all pages IN PARALLEL.
        
        Uses asyncio.gather to process all pages concurrently via the
        Tesseract service (which uses ProcessPoolExecutor internally).
        
        This achieves 4-10x speedup for multi-page documents by
        saturating all available CPU cores.
        
        Returns list of PageOCRResult for each page.
        """
        tesseract = self._get_tesseract_client()
        
        if tesseract is None:
            logger.error("Tesseract not available")
            return [
                PageOCRResult(
                    page_number=i + 1,
                    text="",
                    confidence=0.0,
                    char_count=0,
                    word_count=0,
                    method="tesseract",
                    needs_llm_fallback=True,
                )
                for i in range(len(images))
            ]
        
        temp_files = []
        
        try:
            # Save all images to temp files first
            for i, img in enumerate(images):
                temp_path = f"/tmp/smart_ocr_{uuid.uuid4()}_{i+1}.png"
                img.save(temp_path, 'PNG')
                temp_files.append((i + 1, temp_path))
            
            # =====================================================
            # PARALLEL PROCESSING: Process ALL pages concurrently
            # Using asyncio.gather to launch all Tesseract tasks at once
            # The Tesseract service uses ProcessPoolExecutor for true parallelism
            # =====================================================
            
            async def process_single_page(page_num: int, temp_path: str) -> PageOCRResult:
                """Process a single page with Tesseract"""
                start = time.perf_counter()
                
                try:
                    text, confidence, language = await tesseract.extract_text_async(
                        temp_path,
                        self.tesseract_lang
                    )
                    
                    processing_time = (time.perf_counter() - start) * 1000
                    
                    logger.debug(
                        f"Tesseract page {page_num}: {len(text)} chars, "
                        f"{confidence:.1%} confidence, {processing_time:.0f}ms"
                    )
                    
                    return PageOCRResult(
                        page_number=page_num,
                        text=text,
                        confidence=confidence,
                        char_count=len(text),
                        word_count=len(text.split()),
                        method="tesseract",
                        processing_time_ms=processing_time,
                    )
                    
                except Exception as e:
                    logger.error(f"Tesseract failed for page {page_num}: {e}")
                    return PageOCRResult(
                        page_number=page_num,
                        text="",
                        confidence=0.0,
                        char_count=0,
                        word_count=0,
                        method="tesseract",
                        needs_llm_fallback=True,
                    )
            
            # Launch ALL page processing tasks in parallel
            tasks = [
                process_single_page(page_num, temp_path)
                for page_num, temp_path in temp_files
            ]
            
            # Wait for all tasks to complete (parallel execution)
            results = await asyncio.gather(*tasks)
            
            logger.info(
                f"Parallel Tesseract complete: {len(results)} pages processed concurrently"
            )
            
            return list(results)
        
        finally:
            # Cleanup temp files
            for _, temp_path in temp_files:
                try:
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                except Exception:
                    pass
    
    async def _llm_second_pass(
        self,
        page_images: List[Tuple[int, Image.Image]],
    ) -> List[PageOCRResult]:
        """
        Run LLM OCR on specific pages.
        
        Args:
            page_images: List of (page_number, image) tuples
            
        Returns:
            List of PageOCRResult for processed pages
        """
        llm_ocr = self._get_llm_ocr()
        
        if llm_ocr is None:
            logger.error("LLM OCR not available")
            return []
        
        results = []
        
        for page_num, img in page_images:
            temp_path = f"/tmp/smart_ocr_llm_{uuid.uuid4()}_{page_num}.png"
            
            try:
                img.save(temp_path, 'PNG')
                start = time.perf_counter()
                
                text, confidence, language = await llm_ocr.extract_text_async(temp_path)
                
                processing_time = (time.perf_counter() - start) * 1000
                
                results.append(PageOCRResult(
                    page_number=page_num,
                    text=text,
                    confidence=confidence,
                    char_count=len(text),
                    word_count=len(text.split()),
                    method="llm",
                    processing_time_ms=processing_time,
                    llm_enhanced=True,
                ))
                
                logger.info(
                    f"LLM page {page_num}: {len(text)} chars, "
                    f"{confidence:.1%} confidence, {processing_time:.0f}ms"
                )
                
            except Exception as e:
                logger.error(f"LLM OCR failed for page {page_num}: {e}")
                results.append(PageOCRResult(
                    page_number=page_num,
                    text="",
                    confidence=0.0,
                    char_count=0,
                    word_count=0,
                    method="llm",
                ))
            
            finally:
                try:
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                except Exception:
                    pass
        
        return results
    
    async def process_single_image(
        self,
        image_path: str,
    ) -> PageOCRResult:
        """
        Process a single image with smart OCR.
        
        Args:
            image_path: Path to image file
            
        Returns:
            PageOCRResult
        """
        tesseract = self._get_tesseract_client()
        
        # First try Tesseract
        start = time.perf_counter()
        
        try:
            text, confidence, language = await tesseract.extract_text_async(
                image_path,
                self.tesseract_lang
            )
            
            processing_time = (time.perf_counter() - start) * 1000
            
            result = PageOCRResult(
                page_number=1,
                text=text,
                confidence=confidence,
                char_count=len(text),
                word_count=len(text.split()),
                method="tesseract",
                processing_time_ms=processing_time,
            )
            
            # Check if LLM fallback needed
            if confidence < self.confidence_threshold:
                logger.info(
                    f"Low confidence ({confidence:.1%}), running LLM fallback"
                )
                
                llm_ocr = self._get_llm_ocr()
                if llm_ocr:
                    llm_start = time.perf_counter()
                    llm_text, llm_conf, _ = await llm_ocr.extract_text_async(image_path)
                    llm_time = (time.perf_counter() - llm_start) * 1000
                    
                    result = PageOCRResult(
                        page_number=1,
                        text=llm_text,
                        confidence=llm_conf,
                        char_count=len(llm_text),
                        word_count=len(llm_text.split()),
                        method="llm",
                        processing_time_ms=processing_time + llm_time,
                        llm_enhanced=True,
                    )
            
            return result
            
        except Exception as e:
            logger.error(f"Smart OCR failed: {e}")
            return PageOCRResult(
                page_number=1,
                text="",
                confidence=0.0,
                char_count=0,
                word_count=0,
                method="error",
            )
    
    def get_stats(self) -> Dict[str, Any]:
        """Get service statistics"""
        return {
            "confidence_threshold": self.confidence_threshold,
            "tesseract_lang": self.tesseract_lang,
            "max_workers": self.max_workers,
        }


# Create singleton instance
smart_ocr_service = SmartOCRService()


async def get_smart_ocr_service() -> SmartOCRService:
    """Get the smart OCR service instance"""
    return smart_ocr_service
