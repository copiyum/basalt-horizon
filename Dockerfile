# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:latest AS uvbin

FROM nvcr.io/nvidia/cuda:13.4.3-runtime-ubuntu24.04

LABEL org.opencontainers.image.source="https://github.com/copiyum/basalt-horizon"
LABEL org.opencontainers.image.description="Basalt v0.10.0 inference server wrapper for Horizon LLM benchmarking"

ARG BASALT_VERSION=v0.10.0

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates curl libavcodec60 libavformat60 libavutil58 libswscale7 python3 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uvbin /uv /usr/local/bin/uv

WORKDIR /opt/basalt

RUN curl -fsSL "https://github.com/jesdga95/basalt/releases/download/${BASALT_VERSION}/basalt-${BASALT_VERSION}-linux-x64.tar.gz" \
    | tar -xz --strip-components=1 -C /opt/basalt \
    && UV_PYTHON=/usr/bin/python3 UV_PYTHON_PREFERENCE=only-system UV_PYTHON_DOWNLOADS=never uv sync --no-dev \
    && uv pip install --python /opt/basalt/.venv/bin/python huggingface_hub hf_transfer

COPY horizon_entrypoint.py /opt/basalt/horizon_entrypoint.py
RUN chmod +x /opt/basalt/horizon_entrypoint.py

RUN if getent passwd ubuntu >/dev/null; then userdel ubuntu && rm -rf /home/ubuntu; fi \
    && if getent group ubuntu >/dev/null; then groupdel ubuntu; fi \
    && groupadd --gid 1000 basalt \
    && useradd --uid 1000 --gid basalt --home-dir /data --no-create-home --shell /usr/sbin/nologin basalt \
    && mkdir -p /data /models \
    && chown -R basalt:basalt /data /models

ENV HOME=/data \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    PATH=/opt/basalt/bin:$PATH

USER 1000:1000

EXPOSE 8000

ENTRYPOINT ["/opt/basalt/.venv/bin/python", "/opt/basalt/horizon_entrypoint.py"]
