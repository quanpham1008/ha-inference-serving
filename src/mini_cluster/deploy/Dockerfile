# ===== Base Image =====
FROM nvidia/cuda:12.6.2-runtime-ubuntu22.04

# ===== System setup =====
RUN apt-get update && apt-get install -y python3 python3-pip git && rm -rf /var/lib/apt/lists/*

# ===== Install Ray + vLLM =====
RUN --mount=type=cache,target=/root/.cache/pip pip install uv
RUN --mount=type=cache,target=/root/.cache/pip uv pip install --system \
    "ray[serve]==2.48.0" \
    "vllm==0.11.0" \
    "transformers>=4.56,<4.58" \
    "tokenizers>=0.19.1" \
    "accelerate>=0.34" \
    "torch==2.8.0" \
    --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu126

# Pin CLI deps to avoid Ray CLI Sentinel import error
RUN --mount=type=cache,target=/root/.cache/pip uv pip install --system \
    "typer<0.10.0" \
    "click<8.2.0"

# ===== Optional: monitoring =====
RUN --mount=type=cache,target=/root/.cache/pip uv pip install --system prometheus-client fastapi uvicorn

# ===== Copy app =====
WORKDIR /app
COPY serve_vllm.py /app

# ===== HF cache defaults (can be overridden) =====
ENV HF_HOME=/cache/huggingface \
    HF_HUB_CACHE=/cache/huggingface/hub \
    HF_DATASETS_CACHE=/cache/huggingface/datasets \
    DOWNLOAD_DIR=/cache/huggingface

# ===== Default command =====
CMD ["ray", "start", "--head", "--num-gpus=2", "--block"]