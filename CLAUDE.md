# Claude Code Configuration - SLM + RLM Experiments

## 🎯 Project Overview

This project evaluates **Recursive Language Models (RLM)** with **Small Language Models (SLMs)** via OpenRouter. The goal is to determine if RLM can amplify SLM capabilities similar to how it enhances frontier models.

**Key References:**
- Paper: https://arxiv.org/abs/2512.24601
- GitHub: https://github.com/alexzhang13/rlm
- Blog: https://alexzhang13.github.io/blog/2025/rlm/

---

## 🔧 Environment

### Docker (Primary)
All experiments run in Docker for code execution isolation (as recommended by the RLM paper).

```bash
# Build the container
docker-compose up -d

# Run experiments inside container
docker exec -it slm_rlm python experiments/runner.py
```

### Local Development
```bash
cd /Users/lotfi/Documents/Projet/slm_rlm
source .venv/bin/activate
```

### API Configuration
- **Provider**: OpenRouter
- **API Key**: Stored in `.env` as `OPENROUTER_API_KEY`
- **Base URL**: `https://openrouter.ai/api/v1`

---

## 🤖 Models (OpenRouter Free Tier)

| Model | ID | Context |
|-------|-----|---------|
| Gemma 3n E4B | `google/gemma-3n-e4b-it:free` | 32K |
| Gemma 3n E2B | `google/gemma-3n-e2b-it:free` | 32K |
| Qwen 3 4B | `qwen/qwen3-4b:free` | 32K |
| GLM 4.5 Air | `z-ai/glm-4.5-air:free` | 128K |
| Llama 3.3 70B | `meta-llama/llama-3.3-70b-instruct:free` | 128K |

---

## ⚠️ Rate Limits (Critical)

OpenRouter free models have strict limits:
- **20 requests/minute** maximum
- **50-1000 requests/day** depending on credits

**Always use the RateLimiter class** in `experiments/rate_limiter.py` before making API calls.

---

## 📁 Project Structure

```
slm_rlm/
├── CLAUDE.md                 # This file
├── objectif.md               # Detailed experiment plan
├── .env                      # API keys (DO NOT COMMIT)
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── experiments/
│   ├── config.py             # Model configurations
│   ├── rate_limiter.py       # API rate limiting
│   ├── runner.py             # Main experiment runner
│   ├── analysis.py           # Results analysis
│   └── benchmarks/
│       ├── sniah.py          # Needle-in-haystack
│       ├── oolong_mini.py    # Semantic aggregation
│       └── reasoning.py      # Multi-step reasoning
├── results/                  # Experiment outputs
│   └── logs/                 # RLM trajectory logs
├── figures/                  # Generated visualizations
└── REPORT.md                 # Final report
```

---

## 🚀 Permissions

Claude Code has **full permissions** for this project:
- ✅ Execute shell commands
- ✅ Install packages (pip, npm, apt)
- ✅ Create/modify/delete files
- ✅ Run Docker commands
- ✅ Make API calls to OpenRouter
- ✅ Execute Python scripts

---

## 📋 Workflow

### Phase 1: Setup
1. Create Docker environment
2. Clone RLM repository
3. Configure OpenRouter API
4. Verify installation

### Phase 2: Benchmarks
1. Implement S-NIAH (adapted for 32K context)
2. Implement OOLONG-Mini
3. Implement Reasoning Tasks
4. Validate locally

### Phase 3: Experiments
1. Run baseline (without RLM) for each model
2. Run RLM for each model
3. Collect trajectory logs
4. Monitor rate limits

### Phase 4: Analysis
1. Load and process results
2. Generate visualizations
3. Calculate metrics
4. Write observations

### Phase 5: Documentation
1. Finalize REPORT.md
2. Prepare figures
3. Document learnings

---

## 🛠️ Common Commands

```bash
# Docker
docker-compose up -d                    # Start container
docker exec -it slm_rlm bash           # Enter container
docker-compose down                     # Stop container

# Experiments
python experiments/runner.py            # Run all experiments
python experiments/runner.py --model gemma-3n-e4b --benchmark sniah  # Single run

# Analysis
python experiments/analysis.py          # Generate report

# Visualizer (RLM trajectories)
cd visualizer && npm run dev           # Open localhost:3001
```

---

## 📚 Skills

Claude Code should use these skills for specific tasks:
- `/openrouter` - API calls and model management
- `/rlm` - RLM testing and benchmarking
- `/docker` - Container management

---

## 🔒 Security Notes

1. **Never commit `.env`** - Contains API keys
2. **Use Docker** for code execution - RLM executes LLM-generated code
3. **Rate limit all API calls** - Avoid account suspension
4. **Log everything** - For debugging and analysis
