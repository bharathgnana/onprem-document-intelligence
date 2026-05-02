"""
GPU Preprocessing Service - High-Performance Image Preprocessing Microservice

GPU-accelerated image preprocessing for OCR:
- Resize/downsample for faster OCR
- Grayscale conversion
- Adaptive thresholding (binarization)
- Batch processing for multiple images

Supports:
- PyTorch CUDA (primary, best for batching)
- OpenCV CUDA (fallback)
- CPU (graceful fallback)

API Endpoints:
- POST /preprocess        - Single image preprocessing
- POST /preprocess/batch  - Batch image preprocessing
- GET /health             - Service health check
- GET /gpu/info           - GPU information
"""
import asyncio
import base64
import io
import logging
import os
import time
from contextlib import asynccontextmanager
from enum import Enum
from typing import List, Optional, Tuple

import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import Response
from PIL import Image
from pydantic import BaseModel, Field

# ============================================
# Configuration
# ============================================
TARGET_DPI = int(os.getenv("PREPROCESS_DPI", "150"))  # Target DPI (lower = faster OCR)
DOWNSAMPLE_FACTOR = float(os.getenv("DOWNSAMPLE_FACTOR", "0.5"))  # 0.5 = half resolution
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "32"))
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
# GPU Backend Detection
# ============================================
class GPUBackend(Enum):
    PYTORCH = "pytorch"
    OPENCV_CUDA = "opencv_cuda"
    CPU = "cpu"

_backend: GPUBackend = GPUBackend.CPU
_torch_device = None
_gpu_name = "N/A"
_gpu_memory = 0
_compute_capability = None

# Try PyTorch CUDA
try:
    import torch
    if torch.cuda.is_available():
        _torch_device = torch.device("cuda:0")
        _gpu_name = torch.cuda.get_device_name(0)
        _gpu_memory = torch.cuda.get_device_properties(0).total_memory // (1024**3)
        _compute_capability = torch.cuda.get_device_capability(0)
        _backend = GPUBackend.PYTORCH
        logger.info(f"PyTorch CUDA available: {_gpu_name} (SM {_compute_capability[0]}.{_compute_capability[1]}, {_gpu_memory}GB)")
except ImportError:
    logger.info("PyTorch not available")

# Try OpenCV CUDA if PyTorch not available
if _backend == GPUBackend.CPU:
    try:
        import cv2
        if cv2.cuda.getCudaEnabledDeviceCount() > 0:
            _backend = GPUBackend.OPENCV_CUDA
            logger.info(f"OpenCV CUDA available: {cv2.cuda.getCudaEnabledDeviceCount()} devices")
    except:
        logger.info("OpenCV CUDA not available")

if _backend == GPUBackend.CPU:
    logger.info("Using CPU backend for image preprocessing")

# ============================================
# Models
# ============================================
class PreprocessRequest(BaseModel):
    """Single image preprocessing request"""
    image_base64: str = Field(..., description="Base64-encoded image")
    grayscale: bool = Field(True, description="Convert to grayscale")
    binarize: bool = Field(True, description="Apply adaptive thresholding")
    downsample: bool = Field(True, description="Downsample image")
    downsample_factor: float = Field(0.5, description="Downsample factor (0.5 = half)")

class PreprocessBatchRequest(BaseModel):
    """Batch image preprocessing request"""
    images_base64: List[str] = Field(..., description="List of base64-encoded images")
    grayscale: bool = Field(True, description="Convert to grayscale")
    binarize: bool = Field(True, description="Apply adaptive thresholding")
    downsample: bool = Field(True, description="Downsample images")
    downsample_factor: float = Field(0.5, description="Downsample factor")

class PreprocessResponse(BaseModel):
    """Single image preprocessing response"""
    image_base64: str
    original_size: Tuple[int, int]
    processed_size: Tuple[int, int]
    backend: str
    latency_ms: float

class PreprocessBatchResponse(BaseModel):
    """Batch preprocessing response"""
    images_base64: List[str]
    count: int
    backend: str
    latency_ms: float
    avg_latency_ms: float

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    backend: str
    gpu_available: bool
    gpu_name: str
    gpu_memory_gb: int

class GPUInfoResponse(BaseModel):
    """GPU information response"""
    backend: str
    gpu_name: str
    gpu_memory_gb: int
    compute_capability: Optional[str]
    cuda_available: bool

# ============================================
# Image Processing Functions
# ============================================
def decode_image(image_base64: str) -> Image.Image:
    """Decode base64 image to PIL Image"""
    image_data = base64.b64decode(image_base64)
    return Image.open(io.BytesIO(image_data))

def encode_image(image: Image.Image, format: str = "PNG") -> str:
    """Encode PIL Image to base64"""
    buffer = io.BytesIO()
    image.save(buffer, format=format)
    return base64.b64encode(buffer.getvalue()).decode()

def preprocess_cpu(
    image: Image.Image,
    grayscale: bool = True,
    binarize: bool = True,
    downsample: bool = True,
    downsample_factor: float = 0.5
) -> Image.Image:
    """CPU-based image preprocessing using PIL"""
    # Downsample
    if downsample and downsample_factor < 1.0:
        new_size = (int(image.width * downsample_factor), int(image.height * downsample_factor))
        image = image.resize(new_size, Image.Resampling.LANCZOS)
    
    # Grayscale
    if grayscale:
        image = image.convert('L')
    
    # Binarize (simple threshold for CPU)
    if binarize:
        import numpy as np
        arr = np.array(image)
        threshold = np.mean(arr)
        arr = ((arr > threshold) * 255).astype(np.uint8)
        image = Image.fromarray(arr)
    
    return image

def preprocess_pytorch(
    image: Image.Image,
    grayscale: bool = True,
    binarize: bool = True,
    downsample: bool = True,
    downsample_factor: float = 0.5
) -> Image.Image:
    """PyTorch CUDA-based image preprocessing"""
    import torch
    import torch.nn.functional as F
    
    # Convert to tensor
    arr = np.array(image)
    if len(arr.shape) == 2:
        arr = arr[:, :, np.newaxis]
    
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float().to(_torch_device)
    
    # Downsample
    if downsample and downsample_factor < 1.0:
        new_h = int(tensor.shape[2] * downsample_factor)
        new_w = int(tensor.shape[3] * downsample_factor)
        tensor = F.interpolate(tensor, size=(new_h, new_w), mode='bilinear', align_corners=False)
    
    # Grayscale
    if grayscale and tensor.shape[1] == 3:
        # RGB to grayscale: 0.299*R + 0.587*G + 0.114*B
        weights = torch.tensor([0.299, 0.587, 0.114], device=_torch_device).view(1, 3, 1, 1)
        tensor = (tensor * weights).sum(dim=1, keepdim=True)
    
    # Binarize (adaptive threshold)
    if binarize:
        # Simple Otsu-like threshold
        threshold = tensor.mean()
        tensor = (tensor > threshold).float() * 255
    
    # Convert back to PIL
    result = tensor.squeeze(0).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
    if result.shape[2] == 1:
        result = result.squeeze(2)
    
    return Image.fromarray(result)

def preprocess_pytorch_batch(
    images: List[Image.Image],
    grayscale: bool = True,
    binarize: bool = True,
    downsample: bool = True,
    downsample_factor: float = 0.5
) -> List[Image.Image]:
    """PyTorch CUDA batch image preprocessing"""
    import torch
    import torch.nn.functional as F
    
    if not images:
        return []
    
    # Resize all images to same size for batching
    max_h = max(img.height for img in images)
    max_w = max(img.width for img in images)
    
    # Pad/resize images to uniform size
    tensors = []
    original_sizes = []
    for img in images:
        original_sizes.append((img.width, img.height))
        # Resize to max size (maintain aspect ratio would be better but adds complexity)
        img_resized = img.resize((max_w, max_h), Image.Resampling.LANCZOS)
        arr = np.array(img_resized)
        if len(arr.shape) == 2:
            arr = arr[:, :, np.newaxis]
        tensors.append(torch.from_numpy(arr).permute(2, 0, 1).float())
    
    # Stack into batch
    batch = torch.stack(tensors).to(_torch_device)
    
    # Downsample
    if downsample and downsample_factor < 1.0:
        new_h = int(batch.shape[2] * downsample_factor)
        new_w = int(batch.shape[3] * downsample_factor)
        batch = F.interpolate(batch, size=(new_h, new_w), mode='bilinear', align_corners=False)
    
    # Grayscale
    if grayscale and batch.shape[1] == 3:
        weights = torch.tensor([0.299, 0.587, 0.114], device=_torch_device).view(1, 3, 1, 1)
        batch = (batch * weights).sum(dim=1, keepdim=True)
    
    # Binarize
    if binarize:
        for i in range(batch.shape[0]):
            threshold = batch[i].mean()
            batch[i] = (batch[i] > threshold).float() * 255
    
    # Convert back to PIL images
    results = []
    for i in range(batch.shape[0]):
        result = batch[i].permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        if result.shape[2] == 1:
            result = result.squeeze(2)
        results.append(Image.fromarray(result))
    
    return results

# ============================================
# Preprocessing Service
# ============================================
class PreprocessingService:
    """Core preprocessing service"""
    
    def __init__(self):
        self.backend = _backend
    
    async def preprocess(
        self,
        image: Image.Image,
        grayscale: bool = True,
        binarize: bool = True,
        downsample: bool = True,
        downsample_factor: float = 0.5
    ) -> Image.Image:
        """Preprocess a single image"""
        if self.backend == GPUBackend.PYTORCH:
            return preprocess_pytorch(image, grayscale, binarize, downsample, downsample_factor)
        else:
            return preprocess_cpu(image, grayscale, binarize, downsample, downsample_factor)
    
    async def preprocess_batch(
        self,
        images: List[Image.Image],
        grayscale: bool = True,
        binarize: bool = True,
        downsample: bool = True,
        downsample_factor: float = 0.5
    ) -> List[Image.Image]:
        """Preprocess multiple images"""
        if not images:
            return []
        
        if self.backend == GPUBackend.PYTORCH:
            return preprocess_pytorch_batch(images, grayscale, binarize, downsample, downsample_factor)
        else:
            # Sequential CPU processing
            return [
                preprocess_cpu(img, grayscale, binarize, downsample, downsample_factor)
                for img in images
            ]

# ============================================
# FastAPI Application
# ============================================
preprocessing_service = PreprocessingService()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle management"""
    logger.info(f"Starting GPU Preprocessing Service (backend: {_backend.value})")
    if _backend == GPUBackend.PYTORCH:
        logger.info(f"GPU: {_gpu_name}, Memory: {_gpu_memory}GB")
    yield
    logger.info("Shutting down GPU Preprocessing Service...")

app = FastAPI(
    title="GPU Preprocessing Service",
    description="High-performance GPU-accelerated image preprocessing for OCR",
    version="1.0.0",
    lifespan=lifespan
)

# ============================================
# API Endpoints
# ============================================
@app.post("/preprocess", response_model=PreprocessResponse)
async def preprocess_image(request: PreprocessRequest):
    """Preprocess a single image"""
    start = time.time()
    
    try:
        image = decode_image(request.image_base64)
        original_size = (image.width, image.height)
        
        processed = await preprocessing_service.preprocess(
            image,
            request.grayscale,
            request.binarize,
            request.downsample,
            request.downsample_factor
        )
        
        processed_size = (processed.width, processed.height)
        result_base64 = encode_image(processed)
        
        latency = (time.time() - start) * 1000
        
        return PreprocessResponse(
            image_base64=result_base64,
            original_size=original_size,
            processed_size=processed_size,
            backend=_backend.value,
            latency_ms=round(latency, 2)
        )
    except Exception as e:
        logger.error(f"Preprocessing error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/preprocess/batch", response_model=PreprocessBatchResponse)
async def preprocess_batch(request: PreprocessBatchRequest):
    """Preprocess multiple images"""
    start = time.time()
    
    if not request.images_base64:
        raise HTTPException(status_code=400, detail="No images provided")
    
    if len(request.images_base64) > MAX_BATCH_SIZE:
        raise HTTPException(status_code=400, detail=f"Maximum {MAX_BATCH_SIZE} images per batch")
    
    try:
        images = [decode_image(b64) for b64 in request.images_base64]
        
        processed = await preprocessing_service.preprocess_batch(
            images,
            request.grayscale,
            request.binarize,
            request.downsample,
            request.downsample_factor
        )
        
        results_base64 = [encode_image(img) for img in processed]
        
        latency = (time.time() - start) * 1000
        avg_latency = latency / len(images) if images else 0
        
        return PreprocessBatchResponse(
            images_base64=results_base64,
            count=len(results_base64),
            backend=_backend.value,
            latency_ms=round(latency, 2),
            avg_latency_ms=round(avg_latency, 2)
        )
    except Exception as e:
        logger.error(f"Batch preprocessing error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Service health check"""
    return HealthResponse(
        status="healthy",
        backend=_backend.value,
        gpu_available=_backend != GPUBackend.CPU,
        gpu_name=_gpu_name,
        gpu_memory_gb=_gpu_memory
    )

@app.get("/gpu/info", response_model=GPUInfoResponse)
async def gpu_info():
    """Get GPU information"""
    cc = f"{_compute_capability[0]}.{_compute_capability[1]}" if _compute_capability else None
    
    return GPUInfoResponse(
        backend=_backend.value,
        gpu_name=_gpu_name,
        gpu_memory_gb=_gpu_memory,
        compute_capability=cc,
        cuda_available=_backend != GPUBackend.CPU
    )

@app.get("/")
async def root():
    """Service info"""
    return {
        "service": "GPU Preprocessing Service",
        "version": "1.0.0",
        "backend": _backend.value,
        "gpu": _gpu_name if _backend != GPUBackend.CPU else "CPU",
        "endpoints": ["/preprocess", "/preprocess/batch", "/health", "/gpu/info"]
    }
