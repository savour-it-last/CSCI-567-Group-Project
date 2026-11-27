# Acquisition is CPU-only and can also run on the local Mac.
# This is not the quantization image: CUDA dependencies come in that module.
FROM python:3.11-slim AS acquisition
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY base.py .
COPY configs/ configs/
ENTRYPOINT ["python", "-m", "src.pipeline_runner"]

FROM acquisition AS development
COPY requirement-dev.txt .
RUN python -m pip install --no-cache-dir -r requirement-dev.txt
COPY scripts/ scripts/
COPY setup.sh .
COPY tests/ tests/
COPY pyproject.toml .
ENTRYPOINT ["bash", "scripts/smoke_all.sh"]
