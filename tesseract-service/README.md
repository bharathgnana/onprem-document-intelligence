# Tesseract OCR Service

A **modular, standalone OCR microservice** that provides high-performance Tesseract OCR through a REST API. This service is part of the On-Prem Document Intelligence stack and can be reused independently in any application.

## Features

- **REST API** - Simple HTTP interface for OCR operations
- **Multi-language Support** - English, Hindi, Tamil, Telugu, Bengali, and 20+ other languages
- **Image Preprocessing** - Configurable preprocessing for better accuracy
- **Batch Processing** - Process multiple images in parallel
- **PDF Support** - Extract text from PDF documents
- **Performance Metrics** - Built-in monitoring and statistics
- **Health Checks** - Docker-compatible health endpoints
- **Horizontal Scalability** - Run multiple instances behind a load balancer

## Quick Start

### Using Docker Compose

The service is included in the main `docker-compose.yml`:

```bash
docker compose up -d tesseract
```

### Standalone Docker

```bash
cd tesseract-service
docker build -t tesseract-service .
docker run -d -p 8100:8100 --name tesseract tesseract-service
```

### Local Development

```bash
cd tesseract-service
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8100 --reload
```

## API Endpoints

### Health & Status

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check (for Docker/Kubernetes) |
| `/status` | GET | Detailed service status with metrics |
| `/languages` | GET | List available OCR languages |
| `/metrics` | GET | Performance metrics |

### OCR Extraction

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/extract` | POST | Extract text from uploaded image file |
| `/extract/base64` | POST | Extract text from base64-encoded image |
| `/extract/batch` | POST | Process multiple images in parallel |
| `/extract/pdf` | POST | Extract text from PDF document |

### Management

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/metrics/reset` | POST | Reset performance metrics |

## Usage Examples

### Extract from File Upload

```bash
curl -X POST http://localhost:8100/extract \
  -F "file=@document.png" \
  -F "lang=eng+hin" \
  -F "preprocessing=standard"
```

### Extract from Base64

```python
import httpx
import base64

with open("document.png", "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode()

response = httpx.post(
    "http://localhost:8100/extract/base64",
    json={
        "image_base64": image_b64,
        "lang": "eng+hin",
        "preprocessing": "standard"
    }
)
print(response.json())
```

### Batch Processing

```python
import httpx

images_b64 = [...]  # List of base64 encoded images

response = httpx.post(
    "http://localhost:8100/extract/batch",
    json={
        "images": images_b64,
        "lang": "eng",
        "preprocessing": "standard"
    }
)
print(response.json())
```

### PDF Processing

```bash
curl -X POST http://localhost:8100/extract/pdf \
  -F "file=@document.pdf" \
  -F "lang=eng" \
  -F "dpi=300" \
  -F "max_pages=10"
```

## Configuration

Environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `OCR_DEFAULT_LANG` | `eng` | Default Tesseract language codes |
| `OCR_DEFAULT_DPI` | `300` | Default DPI for PDF conversion |
| `OCR_MAX_WORKERS` | `8` | Number of parallel OCR workers |
| `OCR_MAX_FILE_SIZE` | `52428800` | Max file size in bytes (50MB) |
| `TESSERACT_PATH` | `/usr/bin/tesseract` | Path to Tesseract binary |

## Preprocessing Modes

| Mode | Description |
|------|-------------|
| `none` | No preprocessing |
| `basic` | Grayscale + contrast enhancement |
| `standard` | + sharpening + binarization |
| `aggressive` | + median filter denoising |

## Response Format

```json
{
  "text": "Extracted text content...",
  "confidence": 0.87,
  "language": "en",
  "char_count": 1234,
  "word_count": 200,
  "processing_time_ms": 450.5,
  "method": "Tesseract",
  "preprocessing_mode": "standard"
}
```

## Integration with Backend

The backend automatically uses this service when `TESSERACT_USE_EXTERNAL=true`:

```yaml
# docker-compose.yml
backend:
  environment:
    - TESSERACT_SERVICE_URL=http://tesseract:8100
    - TESSERACT_USE_EXTERNAL=true
    - TESSERACT_TIMEOUT=120
```

### Python Client

Use the included client library:

```python
from app.tesseract_client import tesseract_client

# Extract text
result = await tesseract_client.extract_from_file("/path/to/image.png")
print(f"Text: {result.text}")
print(f"Confidence: {result.confidence:.1%}")

# Batch processing
results = await tesseract_client.extract_batch(images_b64)
```

## Available Languages

The service includes these language packs:

- **English**: `eng`
- **Indian Languages**: `hin`, `tam`, `tel`, `ben`, `mar`, `guj`, `kan`, `mal`, `ori`, `pan`
- **Asian**: `chi_sim`, `chi_tra`, `jpn`, `kor`
- **European**: `fra`, `deu`, `spa`, `por`, `rus`
- **Arabic**: `ara`

Use multiple languages: `lang=eng+hin+tam`

## Monitoring

Access the Swagger UI documentation at: `http://localhost:8100/docs`

Check metrics:
```bash
curl http://localhost:8100/metrics
```

## License

Part of the On-Prem Document Intelligence stack. MIT licensed.
