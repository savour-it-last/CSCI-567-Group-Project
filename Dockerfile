# Acquisition is CPU-only and can also run on the local Mac.
# This is not the quantization image: CUDA dependencies come in that module.
FROM python:3.11-slim AS acquisition
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY base.py .
COPY configs/ configs/
# Stamp immutable source provenance when building outside a Git checkout.
ARG SOURCE_COMMIT=unknown
ENV PROJECT_SOURCE_COMMIT=${SOURCE_COMMIT}
ENTRYPOINT ["python", "-m", "src.pipeline_runner"]

# Full-checkpoint loading and scoring calls; no method-specific quantization.
FROM acquisition AS model_loading
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
COPY environment/requirements-model-loading.txt environment/
# Keep the Torch version in sync with requirements-model-loading.txt. Install
# the chosen build first; the shared requirements preserve its CPU/cu130 variant.
RUN python -m pip install --no-cache-dir --index-url "${TORCH_INDEX_URL}" torch==2.9.1 \
    && python -m pip install --no-cache-dir -r environment/requirements-model-loading.txt \
    && python -m pip check
COPY scripts/check_model_loading_real.py scripts/check_accuracy_experiment_real.py scripts/check_perplexity_experiment_real.py scripts/check_inference_experiment_real.py scripts/model_fixture.py scripts/csv_checks.py scripts/__init__.py scripts/

FROM acquisition AS development
COPY requirement-dev.txt .
RUN python -m pip install --no-cache-dir -r requirement-dev.txt
COPY scripts/ scripts/
COPY setup.sh .
COPY tests/ tests/
COPY pyproject.toml .
ENTRYPOINT ["bash", "scripts/smoke_all.sh"]
