#!/bin/bash
# ==============================================================================
# On-Prem Document Intelligence - Startup Helper
# ==============================================================================
#
# Convenience wrapper around `docker compose` for the most common modes.
# You can also run docker compose directly; this script just sets sensible
# environment defaults for each tier.
#
# Usage:
#   ./scripts/start.sh [command]
#
# Commands:
#   start       Start in standard GPU mode (default)
#   optimized   Start with Blackwell / DGX Spark tuning
#   cpu         Start in CPU-only mode (Ollama on CPU, no nvidia runtime)
#   stop        Stop all services
#   restart     Restart all services
#   status      Show service status
#   logs        Follow service logs
# ==============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'

print_header() {
    echo -e "${BLUE}"
    echo "╔══════════════════════════════════════════════════════════════════╗"
    echo "║       On-Prem Document Intelligence - Startup Helper             ║"
    echo "╚══════════════════════════════════════════════════════════════════╝"
    echo -e "${NC}"
}

check_gpu() {
    echo -e "${YELLOW}Checking GPU availability...${NC}"
    if command -v nvidia-smi &> /dev/null; then
        GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo "")
        if [ -n "$GPU_INFO" ]; then
            echo -e "${GREEN}✓ GPU detected: $GPU_INFO${NC}"
            return 0
        fi
    fi
    echo -e "${YELLOW}⚠ No GPU detected.${NC}"
    return 1
}

check_docker() {
    echo -e "${YELLOW}Checking Docker...${NC}"
    if ! command -v docker &> /dev/null; then
        echo -e "${RED}✗ Docker not installed${NC}"
        exit 1
    fi
    if ! docker ps &> /dev/null; then
        echo -e "${YELLOW}Docker requires elevated permissions.${NC}"
        if sudo docker ps &> /dev/null; then
            DOCKER_CMD="sudo docker"
            COMPOSE_CMD="sudo -E docker compose"
        else
            echo -e "${RED}✗ Cannot access Docker. Try:${NC}"
            echo "  1. sudo usermod -aG docker \$USER && newgrp docker"
            echo "  2. Or run this script with sudo"
            exit 1
        fi
    else
        DOCKER_CMD="docker"
        COMPOSE_CMD="docker compose"
    fi
    if ! $COMPOSE_CMD version &> /dev/null; then
        echo -e "${RED}✗ Docker Compose v2 not available${NC}"
        exit 1
    fi
    echo -e "${GREEN}✓ Docker and Docker Compose available${NC}"
}

DOCKER_CMD="docker"
COMPOSE_CMD="docker compose"

start_default() {
    echo -e "\n${BLUE}Starting in standard GPU mode...${NC}"
    export OCR_MAX_WORKERS=${OCR_MAX_WORKERS:-16}

    echo -e "${YELLOW}Building images...${NC}"
    $COMPOSE_CMD build

    echo -e "${YELLOW}Starting infrastructure services...${NC}"
    $COMPOSE_CMD up -d postgres elasticsearch tesseract ollama

    echo "Waiting for infrastructure to be ready..."
    sleep 20

    echo -e "${YELLOW}Pulling LLM and embedding models (first run only, ~5-15 min)...${NC}"
    $COMPOSE_CMD up ollama-init || true

    echo -e "${YELLOW}Starting backend...${NC}"
    $COMPOSE_CMD up -d backend

    echo "Waiting for backend to initialize..."
    sleep 10

    echo -e "${YELLOW}Starting frontend...${NC}"
    $COMPOSE_CMD up -d frontend

    wait_for_services "GPU"
}

start_optimized() {
    echo -e "\n${BLUE}Starting in Blackwell / DGX Spark optimized mode...${NC}"

    export OCR_MAX_WORKERS=${OCR_MAX_WORKERS:-64}
    export OCR_BATCH_SIZE=${OCR_BATCH_SIZE:-16}
    export ES_JAVA_OPTS="${ES_JAVA_OPTS:--Xms1g -Xmx1g}"
    export TESSERACT_MAX_WORKERS=${TESSERACT_MAX_WORKERS:-64}
    export BACKEND_DOCKERFILE=${BACKEND_DOCKERFILE:-backend/Dockerfile.optimized}
    export OLLAMA_NUM_PARALLEL=${OLLAMA_NUM_PARALLEL:-16}
    export OLLAMA_MAX_LOADED_MODELS=${OLLAMA_MAX_LOADED_MODELS:-2}

    echo -e "${YELLOW}Building images...${NC}"
    $COMPOSE_CMD --profile trtllm --profile gpu build

    echo -e "${YELLOW}Starting infrastructure services...${NC}"
    $COMPOSE_CMD --profile gpu up -d postgres elasticsearch tesseract ollama gpu-preprocess

    echo "Waiting for infrastructure to be ready..."
    sleep 20

    echo -e "${YELLOW}Pulling LLM and embedding models (first run only)...${NC}"
    $COMPOSE_CMD up ollama-init || true

    echo -e "${YELLOW}Starting backend + frontend...${NC}"
    $COMPOSE_CMD --profile gpu up -d backend
    sleep 10
    $COMPOSE_CMD --profile gpu up -d frontend

    wait_for_services "Optimized (DGX Spark / Blackwell)"

    echo ""
    echo -e "${CYAN}Optimizations enabled:${NC}"
    echo "  - Ollama: ${OLLAMA_NUM_PARALLEL} parallel decode requests"
    echo "  - OCR_MAX_WORKERS=${OCR_MAX_WORKERS}"
    echo "  - GPU image preprocessing enabled"
    echo "  - To enable TensorRT-LLM vision OCR: rerun with --profile trtllm and TRTLLM_ENABLED=true"
}

start_cpu() {
    echo -e "\n${BLUE}Starting in CPU-only mode...${NC}"

    export OCR_MAX_WORKERS=${OCR_MAX_WORKERS:-4}
    export NVIDIA_VISIBLE_DEVICES=none

    echo -e "${YELLOW}Building images (excluding GPU services)...${NC}"
    $COMPOSE_CMD build backend frontend tesseract embedding-service reranker-service

    echo -e "${YELLOW}Starting infrastructure services...${NC}"
    $COMPOSE_CMD up -d postgres elasticsearch tesseract

    echo "Waiting for infrastructure to be ready..."
    sleep 15

    echo -e "${YELLOW}Starting backend (CPU mode)...${NC}"
    NVIDIA_VISIBLE_DEVICES=none $COMPOSE_CMD up -d backend

    sleep 10
    $COMPOSE_CMD up -d frontend

    wait_for_services "CPU"

    echo ""
    echo -e "${CYAN}CPU Mode notes:${NC}"
    echo "  - Ollama service may still try to use GPU; comment out runtime: nvidia"
    echo "    in docker-compose.yml under the 'ollama' service for pure CPU."
    echo "  - Use a smaller model: set OLLAMA_MODEL=qwen2.5:3b in your .env."
    echo "  - For hosted-API fallback, set LLM_PROVIDER=groq and GROQ_API_KEY."
}

wait_for_services() {
    local MODE="$1"
    echo -e "\n${GREEN}Services starting in ${MODE} mode...${NC}"
    echo ""
    echo "Current container status:"
    $COMPOSE_CMD ps
    echo ""
    echo -e "${GREEN}╔══════════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${GREEN}║                       System Ready!                              ║${NC}"
    echo -e "${GREEN}╚══════════════════════════════════════════════════════════════════╝${NC}"
    echo ""
    echo "Endpoints:"
    echo "  - Frontend:         http://localhost:3001"
    echo "  - Backend API:      http://localhost:8001"
    echo "  - Ollama:           http://localhost:11434"
    echo "  - Tesseract OCR:    http://localhost:8100"
    echo ""
    echo "Default login:        admin / changeme123  (change in .env)"
    echo ""
    echo "Commands:"
    echo "  - Monitor logs:     $0 logs"
    echo "  - Check status:     $0 status"
    echo "  - Stop services:    $0 stop"
}

stop_services() {
    echo -e "\n${YELLOW}Stopping all services...${NC}"
    check_docker
    $COMPOSE_CMD down
    echo -e "${GREEN}Services stopped.${NC}"
}

restart_services() {
    echo -e "\n${YELLOW}Restarting services...${NC}"
    check_docker
    $COMPOSE_CMD restart
    echo -e "${GREEN}Services restarted.${NC}"
}

show_status() {
    check_docker
    echo -e "\n${BLUE}Service Status:${NC}"
    $COMPOSE_CMD ps
    echo -e "\n${BLUE}GPU Status:${NC}"
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv 2>/dev/null || echo "GPU info not available"
    echo -e "\n${BLUE}Container Stats:${NC}"
    $DOCKER_CMD stats --no-stream 2>/dev/null | head -10 || echo "Containers not running"
}

show_logs() {
    check_docker
    echo -e "\n${BLUE}Following service logs (Ctrl+C to exit)...${NC}"
    $COMPOSE_CMD logs -f
}

show_help() {
    echo "Usage: $0 [command]"
    echo ""
    echo "Commands:"
    echo "  start       Start in standard GPU mode (default)"
    echo "  optimized   Start with Blackwell / DGX Spark tuning"
    echo "  cpu         Start in CPU-only mode"
    echo "  stop        Stop all services"
    echo "  restart     Restart all services"
    echo "  status      Show service status"
    echo "  logs        Follow service logs"
    echo "  help        Show this help message"
    echo ""
    echo "You can also use docker compose directly:"
    echo "  docker compose up -d"
    echo "  docker compose --profile trtllm --profile gpu up -d"
}

print_header
case "${1:-start}" in
    start|gpu|default)
        check_gpu || true
        check_docker
        start_default
        ;;
    optimized|blackwell|dgx)
        check_gpu
        check_docker
        start_optimized
        ;;
    cpu)
        check_docker
        start_cpu
        ;;
    stop)
        stop_services
        ;;
    restart)
        restart_services
        ;;
    status)
        show_status
        ;;
    logs)
        show_logs
        ;;
    help|--help|-h)
        show_help
        ;;
    *)
        echo -e "${RED}Unknown command: $1${NC}"
        show_help
        exit 1
        ;;
esac
