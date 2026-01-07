# Skill: Docker Execution

## Description
Manage Docker containers for isolated RLM code execution.

## Why Docker?

RLM executes LLM-generated code in a REPL environment. Using Docker:
- ✅ Isolates code execution from host
- ✅ Prevents malicious code from affecting system
- ✅ Provides reproducible environment
- ✅ Easy dependency management

## Setup

### Prerequisites
- Docker Desktop installed
- Docker Compose available

### Build & Run

```bash
cd /Users/lotfi/Documents/Projet/slm_rlm

# Build and start
docker-compose up -d --build

# Enter container
docker exec -it slm_rlm bash

# Stop
docker-compose down
```

## Dockerfile

```dockerfile
FROM python:3.12-slim

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv
RUN pip install uv

# Clone RLM
RUN git clone https://github.com/alexzhang13/rlm.git /app/rlm

# Install RLM
WORKDIR /app/rlm
RUN uv venv && uv pip install -e .

# Install additional dependencies
RUN uv pip install openai pandas matplotlib seaborn

# Copy experiment files
COPY experiments/ /app/experiments/

WORKDIR /app

# Keep container running
CMD ["tail", "-f", "/dev/null"]
```

## docker-compose.yml

```yaml
version: '3.8'

services:
  slm_rlm:
    build:
      context: .
      dockerfile: docker/Dockerfile
    container_name: slm_rlm
    volumes:
      - ./experiments:/app/experiments
      - ./results:/app/results
      - ./.env:/app/.env
    environment:
      - OPENROUTER_API_KEY=${OPENROUTER_API_KEY}
    stdin_open: true
    tty: true
```

## Common Commands

### Container Management
```bash
# Start container
docker-compose up -d

# View logs
docker-compose logs -f

# Stop container
docker-compose down

# Rebuild (after Dockerfile changes)
docker-compose up -d --build
```

### Execute Commands
```bash
# Run Python script
docker exec -it slm_rlm python experiments/runner.py

# Interactive bash
docker exec -it slm_rlm bash

# Run single command
docker exec slm_rlm python -c "print('Hello')"
```

### File Management
```bash
# Copy file to container
docker cp local_file.py slm_rlm:/app/

# Copy from container
docker cp slm_rlm:/app/results/output.json ./
```

## RLM with Docker Environment

RLM supports Docker as a REPL environment:

```python
from rlm import RLM

rlm = RLM(
    backend="openrouter",
    backend_kwargs={...},
    environment="docker",  # Use Docker REPL
    environment_kwargs={
        "image": "python:3.11-slim",  # Optional custom image
    },
)
```

## Debugging

### View Container Status
```bash
docker ps -a
docker logs slm_rlm
```

### Check Environment
```bash
docker exec slm_rlm env | grep OPENROUTER
docker exec slm_rlm python --version
docker exec slm_rlm pip list
```

### Resource Usage
```bash
docker stats slm_rlm
```

## Best Practices

1. **Mount volumes** for experiments and results
2. **Pass API key** via environment variable
3. **Keep container running** with `tail -f /dev/null`
4. **Rebuild** after Dockerfile changes
5. **Clean up** unused images with `docker system prune`
