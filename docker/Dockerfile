FROM python:3.12-slim

WORKDIR /app

# System dependencies
RUN apt-get update && apt-get install -y \
    git \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install uv (fast Python package manager)
RUN pip install uv

# Clone RLM repository
RUN git clone https://github.com/alexzhang13/rlm.git /app/rlm

# Setup RLM
WORKDIR /app/rlm
RUN uv venv --python 3.12
RUN . .venv/bin/activate && uv pip install -e .

# Install additional dependencies for experiments
RUN . .venv/bin/activate && uv pip install \
    openai \
    pandas \
    matplotlib \
    seaborn \
    python-dotenv \
    tqdm

# Create experiment directories
RUN mkdir -p /app/experiments/benchmarks /app/results/logs /app/figures

# Copy experiment files (these will be mounted in docker-compose)
WORKDIR /app

# Set environment
ENV PYTHONPATH="/app/rlm"
ENV PATH="/app/rlm/.venv/bin:${PATH}"

# Keep container running
CMD ["tail", "-f", "/dev/null"]
