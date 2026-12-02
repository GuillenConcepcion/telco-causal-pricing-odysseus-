FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# Rootless non-privileged user (UID 10001) per Odysseus MLOps Rule
RUN groupadd -g 10001 odysseus && \
    useradd -u 10001 -g odysseus -m -s /bin/bash odysseus

RUN pip install --no-cache-dir \
    fastapi>=0.110.0 \
    uvicorn>=0.27.0 \
    pydantic>=2.7.0 \
    "feast[redis]>=0.40.0" \
    joblib>=1.3.0 \
    numpy>=1.26.0 \
    pandas>=2.2.0 \
    scipy>=1.12.0 \
    scikit-learn>=1.4.0 \
    httpx>=0.27.0

COPY --chown=odysseus:odysseus feature_repo/ ./feature_repo/
COPY --chown=odysseus:odysseus odysseus_nlp/ ./odysseus_nlp/
COPY --chown=odysseus:odysseus src/ ./src/

RUN cp feature_repo/feature_store_redis.yaml feature_repo/feature_store.yaml

USER 10001:10001

EXPOSE 8000

CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
