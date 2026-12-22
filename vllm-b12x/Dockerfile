# NemoChonk Nano 95B-A7B (Mistral 5 Nano Preview) on RTX PRO 6000 Blackwell (sm_120) with vLLM.
#   docker build -t vllm-nemochonk .
# Official vLLM nightly + vLLM pull requests 75326, 75384, 75378 + small sm_12x patches (patches/), and the b12x kernels of
# local-inference-lab/flashinfer @ cb71676c with its pull requests 591, 592, 593 (patches-b12x/). Python files only, nothing compiled here.
FROM vllm/vllm-openai@sha256:1e677792c92d1d34b53a2c26da904c039db035924cb5e36e41a158128c0f2c46
LABEL org.opencontainers.image.source="https://github.com/copiyum/basalt-horizon"
LABEL org.opencontainers.image.description="NemoChonk-Nano-95B SM120 b12x vLLM (willyb23 recipe, Apache-2.0)"
COPY patches /tmp/patches
COPY patches-b12x /tmp/patches-b12x
RUN set -eu; S=/usr/local/lib/python3.14/dist-packages; C=cb71676c433358f8b91d6ca1a12a052e9c7a73c1; \
    cd "$S"; for p in /tmp/patches/*.patch; do patch -p1 --fuzz=0 --no-backup-if-mismatch < "$p"; done; \
    mkdir /tmp/fi; curl -fsSL "https://github.com/local-inference-lab/flashinfer/archive/$C.tar.gz" | tar -xz -C /tmp/fi --strip-components=1 --wildcards \
      '*/flashinfer/experimental/b12x/*' '*/tests/experimental/b12x/*' '*/_flashinfer_device_constants.py' '*/_flashinfer_filelock.py'; \
    cd /tmp/fi; for p in /tmp/patches-b12x/*.diff; do patch -p1 --fuzz=0 --no-backup-if-mismatch < "$p"; done; \
    rm -rf "$S/flashinfer/experimental/b12x" "$S/b12x"; cp -r flashinfer/experimental/b12x "$S/flashinfer/experimental/b12x"; \
    cp -r flashinfer/experimental/b12x/_compat/b12x "$S/b12x"; rm -rf "$S/flashinfer/experimental/b12x/_compat"; cp _flashinfer_*.py "$S/"; \
    rm -rf /tmp/fi /tmp/patches /tmp/patches-b12x; python3 -m compileall -q "$S/vllm/models/mistral" "$S/b12x" "$S/flashinfer/experimental/b12x/moe"
COPY entrypoint.sh /usr/local/bin/vllm-horizon-entry.sh
RUN chmod +x /usr/local/bin/vllm-horizon-entry.sh
ENV VLLM_ML5_GDP=mxfp8 \
    VLLM_ENABLE_CUDA_COMPATIBILITY=1 \
    LD_LIBRARY_PATH=/usr/local/cuda/compat:/usr/local/nvidia/lib64:/usr/local/cuda/lib64
ENTRYPOINT ["/usr/local/bin/vllm-horizon-entry.sh"]
