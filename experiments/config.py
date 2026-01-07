"""Configuration for SLM + RLM experiments via OpenRouter."""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# API Configuration
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Validate API key
if not OPENROUTER_API_KEY or OPENROUTER_API_KEY == "sk-or-your-api-key-here":
    print("⚠️  Warning: OPENROUTER_API_KEY not set in .env file")

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
LOGS_DIR = RESULTS_DIR / "logs"
FIGURES_DIR = PROJECT_ROOT / "figures"

# Ensure directories exist
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Rate limiting (OpenRouter free tier)
RATE_LIMIT_RPM = int(os.getenv("RATE_LIMIT_RPM", "20"))  # Requests per minute
RATE_LIMIT_RPD = int(os.getenv("RATE_LIMIT_RPD", "1000"))  # Requests per day

# SLM Models available on OpenRouter (free tier)
SLM_MODELS = {
    "gemma-3n-e4b": {
        "model_id": "google/gemma-3n-e4b-it:free",
        "context_window": 32768,
        "description": "Gemma 3n E4B - 8B params (4B effective)",
        "strengths": ["edge-optimized", "multimodal", "code"],
    },
    "gemma-3n-e2b": {
        "model_id": "google/gemma-3n-e2b-it:free",
        "context_window": 32768,
        "description": "Gemma 3n E2B - 5B params (2B effective)",
        "strengths": ["ultra-light", "fast"],
    },
    "qwen3-4b": {
        "model_id": "qwen/qwen3-4b:free",
        "context_window": 32768,
        "description": "Qwen3 4B - Good reasoning",
        "strengths": ["reasoning", "instruction-following"],
    },
    "glm-4.5-air": {
        "model_id": "z-ai/glm-4.5-air:free",
        "context_window": 131072,
        "description": "GLM 4.5 Air - 128K context",
        "strengths": ["long-context", "multilingual"],
    },
    "llama-3.3-70b": {
        "model_id": "meta-llama/llama-3.3-70b-instruct:free",
        "context_window": 131072,
        "description": "Llama 3.3 70B - Reference model",
        "strengths": ["general", "instruction-following", "reference"],
    },
    # === PAID MODELS (better rate limits & capabilities) ===
    "deepseek-v3.2": {
        "model_id": "deepseek/deepseek-chat-v3-0324",
        "context_window": 163840,
        "description": "DeepSeek V3.2 - Excellent reasoning",
        "strengths": ["reasoning", "code", "math", "cost-effective"],
        "pricing": {"input": 0.25, "output": 0.38},  # per million tokens
    },
    "mimo-v2-flash": {
        "model_id": "xiaomi/mimo-vl-1b-flash",
        "context_window": 262144,
        "description": "Mimo V2 Flash - #1 SWE-Bench (FREE)",
        "strengths": ["coding", "agentic", "fast"],
        "pricing": {"input": 0, "output": 0},  # free
    },
    # === SLMs 32-64K CONTEXTE (pour reproduction graphique RLM) ===
    "olmo-3-7b-think": {
        "model_id": "allenai/olmo-3-7b-think",
        "context_window": 65536,
        "description": "Olmo 3 7B Think - Deep reasoning (65K)",
        "strengths": ["reasoning", "thinking", "open-source"],
        "pricing": {"input": 0.12, "output": 0.20},
    },
    "olmo-3-32b-think": {
        "model_id": "allenai/olmo-3-32b-think",
        "context_window": 65536,
        "description": "Olmo 3 32B Think - Best reasoning (65K)",
        "strengths": ["reasoning", "thinking", "large"],
        "pricing": {"input": 0.15, "output": 0.50},
    },
    "rnj-1-instruct": {
        "model_id": "essentialai/rnj-1-instruct",
        "context_window": 32768,
        "description": "EssentialAI RNJ-1 8B - Math & Code (32K)",
        "strengths": ["math", "programming", "efficient"],
        "pricing": {"input": 0.15, "output": 0.15},
    },
    "ministral-14b": {
        "model_id": "mistralai/ministral-14b-2512",
        "context_window": 262144,
        "description": "Ministral 14B - Fast & capable (256K)",
        "strengths": ["fast", "vision", "multilingual"],
        "pricing": {"input": 0.20, "output": 0.20},
    },
}

# Default model for testing
DEFAULT_MODEL = "olmo-3-7b-think"

# Context sizes for graph reproduction (matching RLM paper)
CONTEXT_SIZES = [8192, 16384, 32768, 65536]  # 8K, 16K, 32K, 64K

# RLM Configuration
RLM_CONFIG = {
    "environment": "local",  # Use "local" - we're already inside Docker container
    "verbose": True,
    "max_iterations": 50,  # Max REPL iterations
    "timeout_seconds": 300,  # 5 minute timeout per task
}

# Experiment configuration
EXPERIMENT_CONFIG = {
    "pause_between_calls_seconds": 3,  # Pause between API calls
    "pause_between_benchmarks_seconds": 5,  # Pause between benchmarks
    "save_intermediate_results": True,  # Save after each benchmark
    "log_trajectories": True,  # Save RLM trajectory logs
}
