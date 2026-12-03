FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/memory-kernel
COPY pyproject.toml ./
COPY memory_kernel ./memory_kernel
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --default-timeout=300 --retries=10 .

CMD ["memory-mcp-server", "--host", "0.0.0.0", "--port", "8765"]
