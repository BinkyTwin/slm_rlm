# Skill: RLM Testing

## Description
Run RLM (Recursive Language Models) experiments comparing baseline vs RLM performance on SLMs.

## What is RLM?

RLM is an inference paradigm that:
1. Treats long prompts as part of an external environment
2. Allows LLM to programmatically examine and decompose inputs
3. Enables recursive self-calls via a REPL environment

**Key insight**: Instead of `llm.completion(prompt)`, use `rlm.completion(prompt)` which offloads context as a variable the LLM can interact with.

## Repository

- **GitHub**: https://github.com/alexzhang13/rlm
- **Paper**: https://arxiv.org/abs/2512.24601

## Installation

```bash
# Clone inside Docker
git clone https://github.com/alexzhang13/rlm.git
cd rlm

# Install with uv
uv venv --python 3.12
uv pip install -e .
```

## Basic Usage

### Baseline Call (without RLM)
```python
from openai import OpenAI

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

response = client.chat.completions.create(
    model="google/gemma-3n-e4b-it:free",
    messages=[{"role": "user", "content": prompt}],
)
```

### RLM Call (with recursion)
```python
from rlm import RLM
from rlm.logger import RLMLogger

logger = RLMLogger(log_dir="./logs")

rlm = RLM(
    backend="openrouter",
    backend_kwargs={
        "model_name": "google/gemma-3n-e4b-it:free",
        "api_key": os.getenv("OPENROUTER_API_KEY"),
    },
    environment="docker",  # Recommended for safety
    verbose=True,
    logger=logger,
)

completion = rlm.completion(prompt)
print(completion.response)
```

## Benchmarks

### 1. S-NIAH (Needle in a Haystack)
Find a specific phrase in large unrelated text.
- Complexity: O(1)
- Metric: Exact match

### 2. OOLONG-Mini (Semantic Aggregation)
Classify and count semantic categories.
- Complexity: O(n)
- Metric: 0.75^|error|

### 3. Reasoning Tasks
Multi-step computation and analysis.
- Complexity: Variable
- Metric: Correctness + Structure

## Experiment Structure

```python
for model in MODELS:
    for benchmark in BENCHMARKS:
        # 1. Run baseline
        baseline_result = run_baseline(model, benchmark)
        
        # 2. Run RLM
        rlm_result = run_rlm(model, benchmark)
        
        # 3. Compare
        compare(baseline_result, rlm_result)
```

## Metrics to Capture

| Metric | Description |
|--------|-------------|
| success | Did the task complete? |
| total_time | Execution time (seconds) |
| num_recursive_calls | How many sub-LM calls |
| total_tokens | Tokens consumed |
| score | Quality score |

## Visualization

RLM provides a trajectory visualizer:

```bash
cd visualizer/
npm install
npm run dev
# Open localhost:3001
# Load .jsonl files from logs/
```

## Best Practices

1. **Start small**: Test one model + one benchmark first
2. **Use Docker**: RLM executes LLM-generated code
3. **Log everything**: Enable RLMLogger for debugging
4. **Mind rate limits**: 3-5s pause between tests
5. **Save results**: JSON + logs for reproducibility
