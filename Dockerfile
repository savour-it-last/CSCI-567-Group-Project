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

# One shared NVIDIA runtime for baselines and every quantizer; no per-method venv.
FROM nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS quantization
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates curl git xz-utils libssl-dev zlib1g-dev libbz2-dev \
    libreadline-dev libsqlite3-dev liblzma-dev libffi-dev \
    && rm -rf /var/lib/apt/lists/*
# Exact Python patch release, independent of the host's Python installation.
RUN curl -fsSLo /tmp/python.tar.xz https://www.python.org/ftp/python/3.11.14/Python-3.11.14.tar.xz \
    && echo '8d3ed8ec5c88c1c95f5e558612a725450d2452813ddad5e58fdb1a53b1209b78  /tmp/python.tar.xz' | sha256sum -c - \
    && tar -xJf /tmp/python.tar.xz -C /tmp \
    && cd /tmp/Python-3.11.14 && ./configure --with-ensurepip=install \
    && make -j2 && make install \
    && ln -s /usr/local/bin/python3.11 /usr/local/bin/python \
    && rm -rf /tmp/python.tar.xz /tmp/Python-3.11.14
WORKDIR /app
COPY requirements.txt .
COPY environment/requirements-model-loading.txt environment/requirements-quantization.txt environment/
RUN python -m pip install --no-cache-dir pip==25.3 setuptools==80.9.0 wheel==0.45.1 \
    && python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu130 torch==2.9.1 \
    && python -m pip install --no-cache-dir -r environment/requirements-quantization.txt
COPY environment/patches/smoothquant_compat.patch /tmp/smoothquant_compat.patch
RUN git clone https://github.com/mit-han-lab/smoothquant.git /opt/smoothquant \
    && cd /opt/smoothquant \
    && git checkout --detach c61476d728e42ae0d8a35e7e78494edcac3237b5 \
    && git apply --check /tmp/smoothquant_compat.patch \
    && git apply /tmp/smoothquant_compat.patch \
    && printf 'REVISION = "c61476d728e42ae0d8a35e7e78494edcac3237b5"\nPATCH = "qwen2_w4a8_v2"\n' > smoothquant/_project_build.py \
    && python -m pip install --no-cache-dir --no-deps --no-build-isolation . \
    && python -m pip check \
    && python -m pip freeze > /opt/quantization-environment.txt
# Compile against the SAME Torch/CUDA used above; no package installation at run time.
# NVIDIA build/run validation is pending; this Mac cannot compile CUDA extensions.
RUN git clone https://github.com/Dao-AILab/fast-hadamard-transform.git /opt/fast-hadamard-transform \
    && cd /opt/fast-hadamard-transform \
    && git checkout --detach e7706faf8d1c3b9f241e36860640ad1dac644ede \
    && FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE MAX_JOBS=2 python -m pip install --no-cache-dir --no-deps --no-build-isolation . \
    && python -m pip check \
    && python -m pip freeze > /opt/quantization-environment.txt
COPY environment/patches/ environment/patches/
COPY src/ src/
COPY base.py .
COPY configs/ configs/
COPY scripts/ scripts/
# Bake pinned compatibility sources into the same image; preparation installs no packages.
RUN python -m scripts.prepare_quantizer_source --config configs/omniquant_cuda_smoke.yaml \
    && python -m scripts.prepare_quantizer_source --config configs/spinquant_cuda_smoke.yaml
ENV TOKENIZERS_PARALLELISM=false
ARG SOURCE_COMMIT=unknown
ENV PROJECT_SOURCE_COMMIT=${SOURCE_COMMIT}
ENTRYPOINT ["python", "-m", "src.pipeline_runner"]
