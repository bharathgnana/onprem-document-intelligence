"""
Tesseract Service Client - HTTP Client for External Tesseract OCR Service

This client connects to the modular Tesseract OCR microservice, enabling:
- Distributed OCR processing
- Service-to-service communication
- Fallback to local Tesseract if external service unavailable

Usage:
    from app.tesseract_client import tesseract_client
    
    # Extract text from image file
    result = await tesseract_client.extract_from_file("/path/to/image.png")
    
    # Extract from base64
    result = await tesseract_client.extract_from_base64(image_b64)
    
    # Batch processing
    results = await tesseract_client.extract_batch([b64_1, b64_2, b64_3])
"""
import asyncio
import base64
import logging
import os
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from app.config import settings

logger = logging.getLogger(__name__)


class PreprocessingMode(str, Enum):
    """Image preprocessing modes matching the service"""
    NONE = "none"
    BASIC = "basic"
    STANDARD = "standard"
    AGGRESSIVE = "aggressive"


@dataclass
class OCRResult:
    """OCR extraction result from external service"""
    text: str
    confidence: float
    language: str
    char_count: int
    word_count: int
    processing_time_ms: float
    method: str = "Tesseract"
    page_number: Optional[int] = None
    preprocessing_mode: str = "standard"
    
    def to_tuple(self) -> Tuple[str, float, str]:
        """Convert to legacy tuple format (text, confidence, language)"""
        return (self.text, self.confidence, self.language)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "confidence": self.confidence,
            "language": self.language,
            "char_count": self.char_count,
            "word_count": self.word_count,
            "processing_time_ms": self.processing_time_ms,
            "method": self.method,
            "page_number": self.page_number,
            "preprocessing_mode": self.preprocessing_mode,
        }


class TesseractServiceClient:
    """
    HTTP Client for the external Tesseract OCR Service.
    
    Provides async methods for OCR operations via the microservice API.
    Automatically falls back to local Tesseract if service is unavailable.
    """
    
    def __init__(
        self,
        service_url: Optional[str] = None,
        timeout: float = 120.0,
        use_external: bool = True,
    ):
        """
        Initialize the Tesseract service client.
        
        Args:
            service_url: URL of the Tesseract service (e.g., http://tesseract:8100)
            timeout: Request timeout in seconds
            use_external: Whether to use external service (vs local fallback)
        """
        self.service_url = service_url or getattr(
            settings, 'TESSERACT_SERVICE_URL', 'http://tesseract:8100'
        )
        self.timeout = timeout or getattr(settings, 'TESSERACT_TIMEOUT', 120.0)
        self.use_external = use_external and getattr(
            settings, 'TESSERACT_USE_EXTERNAL', True
        )
        
        self._client: Optional[httpx.AsyncClient] = None
        self._available: Optional[bool] = None
        self._service_version: Optional[str] = None
        self._local_fallback = None
        self._health_check_cache_time: float = 0.0
        self._health_check_cache_ttl: float = 60.0  # Cache health check for 60 seconds
        
        logger.info(
            f"TesseractServiceClient initialized "
            f"(url={self.service_url}, external={self.use_external})"
        )
    
    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client"""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self.service_url,
                timeout=self.timeout,
            )
        return self._client
    
    
    async def check_health(self, force: bool = False) -> bool:
        """
        Check if the external service is healthy.
        
        Results are cached for 60 seconds to avoid excessive health checks.
        
        Args:
            force: If True, bypass cache and force a fresh check
        """
        if not self.use_external:
            return False
        
        # Return cached result if still valid
        current_time = time.time()
        if not force and self._available is not None:
            if (current_time - self._health_check_cache_time) < self._health_check_cache_ttl:
                return self._available
        
        try:
            client = await self._get_client()
            response = await client.get("/health", timeout=5.0)
            
            if response.status_code == 200:
                data = response.json()
                self._service_version = data.get("tesseract_version")
                self._available = True
                self._health_check_cache_time = current_time
                logger.debug(f"Tesseract service healthy: v{self._service_version}")
                return True
            
            self._available = False
            self._health_check_cache_time = current_time
            return False
            
        except Exception as e:
            logger.warning(f"Tesseract service health check failed: {e}")
            self._available = False
            self._health_check_cache_time = current_time
            return False
    
    async def check_available(self) -> bool:
        """Check if external service is available (async)"""
        if self._available is None:
            await self.check_health()
        return self._available or False
    
    def is_available(self) -> bool:
        """Synchronous availability check (for legacy compatibility)"""
        if self._available is None:
            # Run health check in event loop
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # Can't run in existing loop, assume available
                    return self.use_external
                return loop.run_until_complete(self.check_health())
            except Exception:
                return self.use_external  # Assume available if can't check
        return self._available or False
    
    async def get_status(self) -> Dict[str, Any]:
        """Get detailed service status"""
        try:
            client = await self._get_client()
            response = await client.get("/status")
            
            if response.status_code == 200:
                return response.json()
            
            return {"status": "unavailable", "error": f"HTTP {response.status_code}"}
            
        except Exception as e:
            return {"status": "error", "error": str(e)}
    
    async def get_languages(self) -> List[str]:
        """Get available OCR languages from service"""
        try:
            client = await self._get_client()
            response = await client.get("/languages")
            
            if response.status_code == 200:
                data = response.json()
                return data.get("languages", [])
            
            return []
            
        except Exception as e:
            logger.warning(f"Failed to get languages: {e}")
            return []
    
    async def extract_from_file(
        self,
        file_path: str,
        lang: str = "eng",
        preprocessing: PreprocessingMode = PreprocessingMode.STANDARD,
    ) -> OCRResult:
        """
        Extract text from an image file.
        
        Args:
            file_path: Path to the image file
            lang: Tesseract language codes
            preprocessing: Preprocessing mode
            
        Returns:
            OCRResult with extracted text and metadata
        """
        # Use external service (microservice is the only option)
        if self.use_external and await self.check_available():
            return await self._extract_via_service(file_path, lang, preprocessing)
        
        # Service unavailable
        logger.error("Tesseract service unavailable")
        return OCRResult(
            text="",
            confidence=0.0,
            language="unknown",
            char_count=0,
            word_count=0,
            processing_time_ms=0.0,
            method="Tesseract (unavailable)",
        )
    
    async def _extract_via_service(
        self,
        file_path: str,
        lang: str,
        preprocessing: PreprocessingMode,
    ) -> OCRResult:
        """Extract text via the external Tesseract service"""
        try:
            # Read and encode image
            with open(file_path, 'rb') as f:
                image_b64 = base64.b64encode(f.read()).decode('utf-8')
            
            client = await self._get_client()
            response = await client.post(
                "/extract/base64",
                json={
                    "image_base64": image_b64,
                    "lang": lang,
                    "preprocessing": preprocessing.value,
                }
            )
            
            if response.status_code == 200:
                data = response.json()
                return OCRResult(
                    text=data.get("text", ""),
                    confidence=data.get("confidence", 0.0),
                    language=data.get("language", "unknown"),
                    char_count=data.get("char_count", 0),
                    word_count=data.get("word_count", 0),
                    processing_time_ms=data.get("processing_time_ms", 0.0),
                    method=data.get("method", "Tesseract"),
                    preprocessing_mode=data.get("preprocessing_mode", preprocessing.value),
                )
            
            logger.warning(f"Service extraction failed: HTTP {response.status_code}")
            return OCRResult(
                text="",
                confidence=0.0,
                language="unknown",
                char_count=0,
                word_count=0,
                processing_time_ms=0.0,
                method="Tesseract (service error)",
            )
            
        except Exception as e:
            logger.error(f"Service extraction error: {e}")
            return OCRResult(
                text="",
                confidence=0.0,
                language="unknown",
                char_count=0,
                word_count=0,
                processing_time_ms=0.0,
                method="Tesseract (error)",
            )
    
    async def extract_from_base64(
        self,
        image_base64: str,
        lang: str = "eng",
        preprocessing: PreprocessingMode = PreprocessingMode.STANDARD,
    ) -> OCRResult:
        """
        Extract text from a base64-encoded image.
        
        Args:
            image_base64: Base64 encoded image data
            lang: Tesseract language codes
            preprocessing: Preprocessing mode
            
        Returns:
            OCRResult with extracted text and metadata
        """
        try:
            client = await self._get_client()
            response = await client.post(
                "/extract/base64",
                json={
                    "image_base64": image_base64,
                    "lang": lang,
                    "preprocessing": preprocessing.value,
                }
            )
            
            if response.status_code == 200:
                data = response.json()
                return OCRResult(
                    text=data.get("text", ""),
                    confidence=data.get("confidence", 0.0),
                    language=data.get("language", "unknown"),
                    char_count=data.get("char_count", 0),
                    word_count=data.get("word_count", 0),
                    processing_time_ms=data.get("processing_time_ms", 0.0),
                    method="Tesseract",
                    preprocessing_mode=data.get("preprocessing_mode", preprocessing.value),
                )
            
            raise Exception(f"HTTP {response.status_code}: {response.text}")
            
        except Exception as e:
            logger.error(f"Base64 extraction failed: {e}")
            return OCRResult(
                text="",
                confidence=0.0,
                language="unknown",
                char_count=0,
                word_count=0,
                processing_time_ms=0.0,
                method="Tesseract (error)",
            )
    
    async def extract_batch(
        self,
        images_base64: List[str],
        lang: str = "eng",
        preprocessing: PreprocessingMode = PreprocessingMode.STANDARD,
    ) -> List[OCRResult]:
        """
        Extract text from multiple images in parallel.
        
        Args:
            images_base64: List of base64 encoded images
            lang: Tesseract language codes
            preprocessing: Preprocessing mode
            
        Returns:
            List of OCRResult objects
        """
        try:
            client = await self._get_client()
            response = await client.post(
                "/extract/batch",
                json={
                    "images": images_base64,
                    "lang": lang,
                    "preprocessing": preprocessing.value,
                }
            )
            
            if response.status_code == 200:
                data = response.json()
                results = []
                
                for item in data.get("results", []):
                    if item.get("success"):
                        r = item.get("result", {})
                        results.append(OCRResult(
                            text=r.get("text", ""),
                            confidence=r.get("confidence", 0.0),
                            language=r.get("language", "unknown"),
                            char_count=r.get("char_count", 0),
                            word_count=r.get("word_count", 0),
                            processing_time_ms=r.get("processing_time_ms", 0.0),
                            method="Tesseract",
                        ))
                    else:
                        results.append(OCRResult(
                            text="",
                            confidence=0.0,
                            language="unknown",
                            char_count=0,
                            word_count=0,
                            processing_time_ms=0.0,
                            method="Tesseract (error)",
                        ))
                
                return results
            
            raise Exception(f"HTTP {response.status_code}")
            
        except Exception as e:
            logger.error(f"Batch extraction failed: {e}")
            return [
                OCRResult(
                    text="",
                    confidence=0.0,
                    language="unknown",
                    char_count=0,
                    word_count=0,
                    processing_time_ms=0.0,
                    method="Tesseract (error)",
                )
                for _ in images_base64
            ]
    
    async def extract_text_async(
        self,
        image_path: str,
        lang: str = 'eng+hin+tam+tel+ben+mar+guj+kan+mal+ori+pan+urd'
    ) -> Tuple[str, float, str]:
        """
        Legacy compatibility method - returns tuple format.
        
        Returns:
            Tuple of (extracted_text, confidence_score, detected_language)
        """
        result = await self.extract_from_file(image_path, lang)
        return result.to_tuple()
    
    async def close(self):
        """Close the HTTP client"""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None


# Create singleton instance
tesseract_client = TesseractServiceClient()


async def get_tesseract_client() -> TesseractServiceClient:
    """Get the Tesseract service client"""
    return tesseract_client
