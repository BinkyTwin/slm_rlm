#!/bin/bash
# Quick start script for SLM + RLM experiments

set -e

echo "🚀 SLM + RLM Experiment Setup"
echo "=============================="

# Check for .env file
if [ ! -f ".env" ]; then
    echo ""
    echo "⚠️  No .env file found!"
    echo "Creating from template..."
    cp .env.example .env
    echo ""
    echo "📝 Please edit .env and add your OpenRouter API key:"
    echo "   OPENROUTER_API_KEY=sk-or-your-key-here"
    echo ""
    echo "Get your key at: https://openrouter.ai/keys"
    exit 1
fi

# Check if API key is set
if grep -q "your-api-key-here" .env; then
    echo ""
    echo "❌ API key not configured!"
    echo "Please edit .env and add your OpenRouter API key."
    exit 1
fi

echo "✅ .env file found"

# Check Docker
if ! command -v docker &> /dev/null; then
    echo ""
    echo "❌ Docker not found!"
    echo "Please install Docker Desktop: https://docs.docker.com/desktop/"
    exit 1
fi

echo "✅ Docker available"

# Build and start container
echo ""
echo "🐳 Building Docker container..."
cd docker
docker-compose up -d --build

echo ""
echo "⏳ Waiting for container to be ready..."
sleep 5

# Run quick test
echo ""
echo "🧪 Running quick test..."
docker exec slm_rlm python -c "
from experiments.config import SLM_MODELS, OPENROUTER_API_KEY
print('✅ Config loaded')
print(f'✅ API Key configured: {bool(OPENROUTER_API_KEY)}')
print(f'✅ Models available: {len(SLM_MODELS)}')
for name, config in SLM_MODELS.items():
    print(f'   - {name}: {config[\"model_id\"]}')
"

echo ""
echo "=============================="
echo "✨ Setup complete!"
echo ""
echo "To run experiments:"
echo "  docker exec -it slm_rlm python experiments/runner.py --quick"
echo ""
echo "To enter the container:"
echo "  docker exec -it slm_rlm bash"
echo ""
echo "To stop the container:"
echo "  cd docker && docker-compose down"
