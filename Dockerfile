# Pinned Python 3.11 slim Debian image
FROM python:3.11.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Install strictly pinned runtime + test dependencies first for layer caching
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir --upgrade pip==24.3.1 && \
    pip install --no-cache-dir -r requirements-dev.txt

COPY pyproject.toml ./
COPY configs/ ./configs/
COPY src/ ./src/
COPY data/ ./data/
COPY scripts/ ./scripts/
COPY tests/ ./tests/

RUN pip install --no-cache-dir --no-deps -e .

EXPOSE 8000

# Default one-command offline evaluation run (< 3 minutes, zero API keys, zero GPU)
CMD ["python", "scripts/run_e2e.py"]
