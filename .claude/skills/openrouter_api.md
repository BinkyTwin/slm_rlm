# Skill: OpenRouter API

## Description
Manage API calls to OpenRouter for accessing free SLM models.

## Models Available

| Model | ID | Context | Best For |
|-------|-----|---------|----------|
| Gemma 3n E4B | `google/gemma-3n-e4b-it:free` | 32K | General, edge |
| Gemma 3n E2B | `google/gemma-3n-e2b-it:free` | 32K | Ultra-light |
| Qwen 3 4B | `qwen/qwen3-4b:free` | 32K | Reasoning |
| GLM 4.5 Air | `z-ai/glm-4.5-air:free` | 128K | Long context |
| Llama 3.3 70B | `meta-llama/llama-3.3-70b-instruct:free` | 128K | Reference |

## Rate Limits (CRITICAL)

⚠️ **Free tier limits:**
- 20 requests/minute
- 50 requests/day (< $10 credits)
- 1000 requests/day (≥ $10 credits)

**Always wait 3+ seconds between calls.**

## Usage

### Basic API Call
```python
from openai import OpenAI

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

response = client.chat.completions.create(
    model="google/gemma-3n-e4b-it:free",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

### With Rate Limiting
```python
from rate_limiter import RateLimiter

limiter = RateLimiter(requests_per_minute=20)

# Before each API call:
limiter.wait_if_needed()
response = client.chat.completions.create(...)
```

### Check Rate Limit Status
```bash
curl -H "Authorization: Bearer $OPENROUTER_API_KEY" \
     https://openrouter.ai/api/v1/key
```

## Error Handling

| Error | Cause | Solution |
|-------|-------|----------|
| 429 | Rate limit exceeded | Wait and retry |
| 402 | Negative balance | Add credits |
| 503 | Model unavailable | Try different model |

## Best Practices

1. **Always use RateLimiter** before API calls
2. **Log all requests** for debugging
3. **Set timeouts** (60s recommended)
4. **Handle errors gracefully**
5. **Cache responses** when possible
