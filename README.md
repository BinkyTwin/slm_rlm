# 🔄 SLM + RLM: Testing Recursive Language Models with Small Language Models

[![Paper](https://img.shields.io/badge/arXiv-2512.24601-b31b1b.svg)](https://arxiv.org/abs/2512.24601)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/docker-required-2496ED.svg)](https://www.docker.com/)

> **Research Question**: Can Recursive Language Models (RLM) amplify Small Language Models (SLMs) the same way they enhance frontier models like GPT-5?

## 📖 Overview

This project evaluates the **RLM paradigm** on **free SLMs** available via OpenRouter, reproducing the methodology from the original paper:

- **Paper**: [Recursive Language Models](https://arxiv.org/abs/2512.24601) (Zhang et al., 2025)
- **Original Repo**: [alexzhang13/rlm](https://github.com/alexzhang13/rlm)

### What is RLM?

RLM is an inference strategy that allows LLMs to handle near-infinite contexts by:
1. Treating prompts as variables in a REPL environment
2. Enabling programmatic examination and decomposition
3. Allowing recursive self-calls on sub-problems

```
Traditional: llm.completion(prompt, model)
RLM:         rlm.completion(prompt, model)  # Recursive + REPL
```

## 🤖 Models Tested

| Model | ID | Context | Type |
|-------|-----|---------|------|
| Gemma 3n E4B | `google/gemma-3n-e4b-it:free` | 32K | SLM |
| Gemma 3n E2B | `google/gemma-3n-e2b-it:free` | 32K | SLM |
| Qwen 3 4B | `qwen/qwen3-4b:free` | 32K | SLM |
| GLM 4.5 Air | `z-ai/glm-4.5-air:free` | 128K | SLM |
| Llama 3.3 70B | `meta-llama/llama-3.3-70b-instruct:free` | 128K | Reference |

## 🧪 Benchmarks

Adapted from the original paper for SLM context windows:

| Benchmark | Description | Complexity | Based On |
|-----------|-------------|------------|----------|
| **S-NIAH** | Find hidden phrase in large text | O(1) | RULER |
| **OOLONG-Mini** | Classify and aggregate categories | O(n) | OOLONG |
| **Reasoning** | Multi-step computation tasks | Variable | RLM Paper |

## 🚀 Quick Start

### Prerequisites

- [Docker Desktop](https://docs.docker.com/desktop/install/)
- [OpenRouter API Key](https://openrouter.ai/keys) (free tier works)

### 1. Clone & Setup

```bash
git clone https://github.com/yourusername/slm_rlm.git
cd slm_rlm

# Copy environment template
cp .env.example .env

# Add your OpenRouter API key
nano .env  # Set OPENROUTER_API_KEY=sk-or-...
```

### 2. Run Setup Script

```bash
./start.sh
```

This will:
- ✅ Validate your API key
- ✅ Build the Docker container
- ✅ Clone the RLM repository
- ✅ Install dependencies
- ✅ Run a quick test

### 3. Run Experiments

```bash
# Quick test (1 model, 1 benchmark)
docker exec -it slm_rlm python experiments/runner.py --quick

# Single model test
docker exec -it slm_rlm python experiments/runner.py --model gemma-3n-e4b

# Full experiment suite
docker exec -it slm_rlm python experiments/runner.py
```

### 4. Analyze Results

```bash
docker exec -it slm_rlm python experiments/analysis.py
```

Generates:
- `REPORT.md` - Markdown report with findings
- `figures/` - Comparison visualizations

## 📁 Project Structure

```
slm_rlm/
├── README.md                 # This file
├── CLAUDE.md                 # Claude Code configuration
├── objectif.md               # Detailed experiment plan
├── start.sh                  # Quick start script
├── .env.example              # Environment template
├── .gitignore
│
├── docker/
│   ├── Dockerfile            # Python 3.12 + RLM
│   └── docker-compose.yml
│
├── experiments/
│   ├── config.py             # Model configurations
│   ├── rate_limiter.py       # OpenRouter rate limiting
│   ├── runner.py             # Main experiment runner
│   ├── analysis.py           # Results analysis
│   └── benchmarks/
│       ├── sniah.py          # Needle-in-Haystack
│       ├── oolong_mini.py    # Semantic aggregation
│       └── reasoning.py      # Multi-step reasoning
│
├── results/                  # Experiment outputs
│   └── logs/                 # RLM trajectory logs
│
└── figures/                  # Generated visualizations
```

## ⚠️ Rate Limits

OpenRouter free tier has strict limits:

| Limit | Value |
|-------|-------|
| Requests/minute | 20 |
| Requests/day (< $10 credits) | 50 |
| Requests/day (≥ $10 credits) | 1000 |

The `rate_limiter.py` module handles this automatically with smart waiting.

## 📊 Methodology

### Comparison Strategy

For each model and benchmark:
1. **Baseline**: Direct API call without RLM
2. **RLM**: Recursive call with REPL environment
3. **Compare**: Success rate, time, token usage

### Metrics

| Metric | Description |
|--------|-------------|
| Success Rate | % of tasks completed correctly |
| Time Ratio | RLM time / Baseline time |
| Token Efficiency | Quality per token used |
| Recursive Depth | Average sub-calls per task |

## 🔧 Configuration

### Environment Variables

```bash
# .env file
OPENROUTER_API_KEY=sk-or-your-key-here
RATE_LIMIT_RPM=20      # Requests per minute
RATE_LIMIT_RPD=1000    # Requests per day
```

### Model Selection

Edit `experiments/config.py` to modify models or add new ones:

```python
SLM_MODELS = {
    "my-model": {
        "model_id": "provider/model-name:free",
        "context_window": 32768,
        "description": "My custom model",
    },
}
```

## 🔍 Visualizing RLM Trajectories

The RLM repo includes a trajectory visualizer:

```bash
docker exec -it slm_rlm bash
cd /app/rlm/visualizer
npm install
npm run dev
# Open http://localhost:3001
# Load .jsonl files from /app/results/logs/
```

## 📝 Results

*Results will be added after running experiments.*

### Expected Findings

Based on the original paper:
- RLM should help with **information-dense tasks** (OOLONG)
- RLM may not help with **simple retrieval** (S-NIAH)
- **Larger models** should benefit more from recursive decomposition

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Run experiments with your changes
4. Submit a pull request with results

## 📚 References

```bibtex
@misc{zhang2025recursivelanguagemodels,
    title={Recursive Language Models},
    author={Alex L. Zhang and Tim Kraska and Omar Khattab},
    year={2025},
    eprint={2512.24601},
    archivePrefix={arXiv},
    primaryClass={cs.AI},
    url={https://arxiv.org/abs/2512.24601},
}
```

## 📄 License

MIT License - See [LICENSE](LICENSE) for details.

---

**Made with 🧠 to explore the potential of Small Language Models**
