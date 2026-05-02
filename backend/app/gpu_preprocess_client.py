"""
GPU Preprocessing Service Client - HTTP client for the GPU Preprocessing microservice.

Provides GPU-accelerated image preprocessing via the centralized service.
Falls back to local CPU preprocessing if microservice is unavailable.
"""
import base64
import io
import logging
import os
from typing import List, Optional, Dict, Any, Tuple
import httpx
from PIL import Image

logger = logging.getLogger(__name__)

# Configuration
GPU_PREPROCESS_SERVICE_URL = os.getenv("GPU_PREPROCESS_SERVICE_URL", "http://gpu-preprocess:8400")
GPU_PREPROCESS_SERVICE_ENABLED = os.getenv("GPU_PREPROCESS_SERVICE_ENABLED", "false").lower() == "true"
GPU_PREPROCESS_SERVICE_TIMEOUT = int(os.getenv("GPU_PREPROCESS_SERVICE_TIMEOUT", "60"))


class GPUPreprocessServiceClient:
    """
    HTTP client for the GPU Preprocessing Service microservice.
    
    Uses the centralized GPU preprocessing service for image operations.
    Falls back to local CPU-based preprocessing if unavailable.
    """
    
    def __init__(self):
        self.service_url = GPU_PREPROCESS_SERVICE_URL
        self.enabled = GPU_PREPROCESS_SERVICE_ENABLED
        self.timeout = GPU_PREPROCESS_SERVICE_TIMEOUT
        self._available: Optional[bool] = None
        self._backend: Optional[str] = None
        self._gpu_name: Optional[str] = None
    
    def _encode_image(self, image: Image.Image, format: str = "PNG") -> str:
        """Encode PIL Image to base64"""
        buffer = io.BytesIO()
        image.save(buffer, format=format)
        return base64.b64encode(buffer.getvalue()).decode()
    
    def _decode_image(self, image_base64: str) -> Image.Image:
        """Decode base64 to PIL Image"""
        image_data = base64.b64decode(image_base64)
        return Image.open(io.BytesIO(image_data))
    
    def _preprocess_cpu(
        self,
        image: Image.Image,
        grayscale: bool = True,
        binarize: bool = True,
        downsample: bool = True,
        downsample_factor: float = 0.5
    ) -> Image.Image:
        """CPU-based image preprocessing fallback"""
        import numpy as np
        
        # Downsample
        if downsample and downsample_factor < 1.0:
            new_size = (int(image.width * downsample_factor), int(image.height * downsample_factor))
            image = image.resize(new_size, Image.Resampling.LANCZOS)
        
        # Grayscale
        if grayscale:
            image = image.convert('L')
        
        # Binarize
        if binarize:
            arr = np.array(image)
            threshold = np.mean(arr)
            arr = ((arr > threshold) * 255).astype(np.uint8)
            image = Image.fromarray(arr)
        
        return image
    
    async def check_health(self) -> bool:
        """Check if GPU preprocessing service is available"""
        if not self.enabled:
            return False
        
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{self.service_url}/health")
                if response.status_code == 200:
                    data = response.json()
                    self._available = data.get("status") == "healthy"
                    self._backend = data.get("backend")
                    self._gpu_name = data.get("gpu_name")
                    return self._available
        except Exception as e:
            logger.debug(f"GPU preprocess service health check failed: {e}")
        
        self._available = False
        return False
    
    async def get_gpu_info(self) -> Dict[str, Any]:
        """Get GPU information from preprocessing service"""
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{self.service_url}/gpu/info")
                if response.status_code == 200:
                    data = response.json()
                    self._backend = data.get("backend")
                    self._gpu_name = data.get("gpu_name")
                    return data
        except Exception as e:
            logger.warning(f"Failed to get GPU info: {e}")
        return {}
    
    async def preprocess(
        self,
        image: Image.Image,
        grayscale: bool = True,
        binarize: bool = True,
        downsample: bool = True,
        downsample_factor: float = 0.5
    ) -> Tuple[Image.Image, Dict[str, Any]]:
        """
        Preprocess a single image using GPU service.
        
        Returns:
            Tuple of (processed_image, metadata)
        """
        metadata = {"backend": "cpu", "latency_ms": 0}
        
        # Try microservice first
        if self.enabled and (self._available is None or self._available):
            try:
                image_base64 = self._encode_image(image)
                
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    response = await client.post(
                        f"{self.service_url}/preprocess",
                        json={
                            "image_base64": image_base64,
                            "grayscale": grayscale,
                            "binarize": binarize,
                            "downsample": downsample,
                            "downsample_factor": downsample_factor
                        }
                    )
                    if response.status_code == 200:
                        data = response.json()
                        self._available = True
                        self._backend = data.get("backend")
                        
                        processed = self._decode_image(data["image_base64"])
                        metadata = {
                            "backend": data.get("backend"),
                            "latency_ms": data.get("latency_ms"),
                            "original_size": data.get("original_size"),
                            "processed_size": data.get("processed_size")
                        }
                        return processed, metadata
                        
            except Exception as e:
                logger.warning(f"GPU preprocess service error, using CPU fallback: {e}")
                self._available = False
        
        # CPU fallback
        processed = self._preprocess_cpu(image, grayscale, binarize, downsample, downsample_factor)
        metadata["backend"] = "cpu_fallback"
        return processed, metadata
    
    async def preprocess_batch(
        self,
        images: List[Image.Image],
        grayscale: bool = True,
        binarize: bool = True,
        downsample: bool = True,
        downsample_factor: float = 0.5
    ) -> Tuple[List[Image.Image], Dict[str, Any]]:
        """
        Preprocess multiple images using GPU service.
        
        Returns:
            Tuple of (processed_images, metadata)
        """
        if not images:
            return [], {"backend": "none"}
        
        metadata = {"backend": "cpu", "count": len(images)}
        
        # Try microservice first
        if self.enabled and (self._available is None or self._available):
            try:
                images_base64 = [self._encode_image(img) for img in images]
                
                async with httpx.AsyncClient(timeout=self.timeout * 2) as client:
                    response = await client.post(
                        f"{self.service_url}/preprocess/batch",
                        json={
                            "images_base64": images_base64,
                            "grayscale": grayscale,
                            "binarize": binarize,
                            "downsample": downsample,
                            "downsample_factor": downsample_factor
                        }
                    )
                    if response.status_code == 200:
                        data = response.json()
                        self._available = True
                        self._backend = data.get("backend")
                        
                        processed = [self._decode_image(b64) for b64 in data["images_base64"]]
                        metadata = {
                            "backend": data.get("backend"),
                            "latency_ms": data.get("latency_ms"),
                            "avg_latency_ms": data.get("avg_latency_ms"),
                            "count": data.get("count")
                        }
                        return processed, metadata
                        
            except Exception as e:
                logger.warning(f"GPU preprocess batch service error, using CPU fallback: {e}")
                self._available = False
        
        # CPU fallback
        processed = [
            self._preprocess_cpu(img, grayscale, binarize, downsample, downsample_factor)
            for img in images
        ]
        metadata["backend"] = "cpu_fallback"
        return processed, metadata
    
    @property
    def is_available(self) -> bool:
        """Check if microservice is available"""
        return self._available or False
    
    @property
    def backend(self) -> str:
        """Get current backend (pytorch, opencv_cuda, cpu)"""
        return self._backend or "cpu"
    
    @property
    def gpu_name(self) -> str:
        """Get GPU name"""
        return self._gpu_name or "N/A"


# Global singleton
gpu_preprocess_client = GPUPreprocessServiceClient()
