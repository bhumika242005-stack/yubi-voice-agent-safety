FROM ghcr.io/astral-sh/uv:0.8.15-python3.13-bookworm-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Copy dependency manifests first for deterministic layer caching
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy source, configs, and verification tests
COPY configs/ ./configs/
COPY src/ ./src/
COPY tests/ ./tests/

RUN uv sync --frozen --no-dev

ENTRYPOINT ["uv", "run", "--frozen", "--no-dev", "voice-audit"]
CMD ["evaluate", "--calls", "100000", "--workers", "4"]
