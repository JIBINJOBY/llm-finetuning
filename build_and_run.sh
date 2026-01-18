#!/bin/bash

echo "================================================"
echo "  LLM Fine-Tuning Docker Build & Run Script"
echo "================================================"

# Colors
GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo -e "${RED}Docker is not installed. Please install Docker first.${NC}"
    exit 1
fi

# Check if nvidia-docker is available
if ! docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi &> /dev/null; then
    echo -e "${RED}NVIDIA Docker runtime not found. Please install nvidia-docker2.${NC}"
    exit 1
fi

echo -e "${BLUE}GPU detected:${NC}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Build Docker image
echo -e "${BLUE}Building Docker image...${NC}"
docker build -t llm-finetuning:latest .

if [ $? -eq 0 ]; then
    echo -e "${GREEN}✓ Docker image built successfully${NC}"
else
    echo -e "${RED}✗ Docker build failed${NC}"
    exit 1
fi

# Ask user what to do
echo ""
echo "What would you like to do?"
echo "1) Run training pipeline"
echo "2) Run API server"
echo "3) Interactive bash shell"
echo "4) Export image to file (for transfer)"
read -p "Enter choice (1-4): " choice

case $choice in
    1)
        echo -e "${BLUE}Starting training pipeline...${NC}"
        docker run --rm --gpus all \
            -v $(pwd)/outputs:/app/outputs \
            --shm-size=16g \
            llm-finetuning:latest \
            python3 run_complete_pipeline.py
        ;;
    2)
        echo -e "${BLUE}Starting API server on http://localhost:8000${NC}"
        docker run --rm --gpus all \
            -v $(pwd)/outputs:/app/outputs \
            -p 8000:8000 \
            --shm-size=8g \
            llm-finetuning:latest \
            python3 src/deployment_api.py
        ;;
    3)
        echo -e "${BLUE}Starting interactive shell...${NC}"
        docker run --rm -it --gpus all \
            -v $(pwd)/outputs:/app/outputs \
            --shm-size=16g \
            llm-finetuning:latest \
            /bin/bash
        ;;
    4)
        echo -e "${BLUE}Exporting Docker image...${NC}"
        docker save llm-finetuning:latest | gzip > llm-finetuning-docker.tar.gz
        echo -e "${GREEN}✓ Image exported to llm-finetuning-docker.tar.gz${NC}"
        echo -e "${BLUE}File size:${NC}"
        ls -lh llm-finetuning-docker.tar.gz
        echo ""
        echo "To load on another machine:"
        echo "  docker load < llm-finetuning-docker.tar.gz"
        ;;
    *)
        echo -e "${RED}Invalid choice${NC}"
        exit 1
        ;;
esac