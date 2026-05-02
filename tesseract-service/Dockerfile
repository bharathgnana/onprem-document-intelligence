# ==============================================================================
# Tesseract OCR Service - Standalone Modular OCR Container
# ==============================================================================
# A high-performance, API-driven Tesseract OCR service that can be used
# across multiple applications in a microservices architecture.
#
# Features:
# - REST API for OCR operations
# - Multiple language support (including Indian languages)
# - Image preprocessing options
# - Batch processing
# - Performance metrics
# - Health checks
# ==============================================================================

FROM python:3.11-slim

LABEL maintainer="On-Prem Document Intelligence"
LABEL description="Modular Tesseract OCR Service with REST API"
LABEL version="1.0.0"

# Install system dependencies
# First install core packages, then try to install language packs (some may not be available)
RUN apt-get update && apt-get install -y --no-install-recommends \
    # Tesseract OCR core
    tesseract-ocr \
    tesseract-ocr-eng \
    # PDF processing
    poppler-utils \
    # Image processing (libgl1 replaces libgl1-mesa-glx in newer Debian)
    libgl1 \
    libglib2.0-0 \
    # Utilities
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install additional language packs (ignore errors for unavailable packages)
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr-hin \
    tesseract-ocr-ara \
    tesseract-ocr-fra \
    tesseract-ocr-deu \
    tesseract-ocr-spa \
    tesseract-ocr-por \
    tesseract-ocr-rus \
    || true \
    && rm -rf /var/lib/apt/lists/*

# Try to install Asian and additional Indian language packs (may not be available in all repos)
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr-chi-sim \
    tesseract-ocr-chi-tra \
    tesseract-ocr-jpn \
    tesseract-ocr-kor \
    tesseract-ocr-tam \
    tesseract-ocr-tel \
    tesseract-ocr-ben \
    tesseract-ocr-mar \
    tesseract-ocr-guj \
    tesseract-ocr-kan \
    tesseract-ocr-mal \
    tesseract-ocr-ori \
    tesseract-ocr-pan \
    || true \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create directories for uploads and cache
RUN mkdir -p /app/uploads /app/cache

# Environment variables
ENV TESSERACT_PATH=/usr/bin/tesseract
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# =====================================================
# CRITICAL: Disable OpenMP internal threading in Tesseract
# This allows true parallel processing across multiple workers
# without thread contention. Each worker runs independently.
# =====================================================
ENV OMP_THREAD_LIMIT=1
ENV OMP_NUM_THREADS=1
ENV OPENBLAS_NUM_THREADS=1
ENV MKL_NUM_THREADS=1
ENV VECLIB_MAXIMUM_THREADS=1
ENV NUMEXPR_NUM_THREADS=1

# Default OCR workers (set higher for DGX Spark with 64+ cores)
ENV OCR_MAX_WORKERS=64

# Default port
EXPOSE 8100

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8100/health || exit 1

# Run the service
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8100", "--workers", "4"]
