FROM python:3.15.2-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_SOURCE=pickle

# Install Linux dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# Install Python libraries
COPY docker/requirements-api.txt .

RUN pip install --no-cache-dir -r requirements-api.txt

# Copy project source code
COPY src/ ./src/

# Copy an approved model version
ARG MODEL_VERSION

COPY artifacts/releases/v${MODEL_VERSION}/ ./artifacts/deploy/

# Copy expected model input columns
COPY artifacts/stage2b/feature_contract.json ./artifacts/stage2b/

# Create a non-root user
RUN useradd --create-home appuser && \
    mkdir -p /app/reports && \
    chown -R appuser:appuser /app/reports

USER appuser

EXPOSE 8000

# Start FastAPI
CMD ["python", "-m", "uvicorn", "src.serve.app:app", "--host", "0.0.0.0", "--port", "8000"]