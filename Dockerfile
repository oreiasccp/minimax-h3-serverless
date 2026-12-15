# Lightweight dual-mode image (RunPod Serverless + Pod On-Demand) for MiniMax-H3.
# No model weights are baked in: GitHub Actions builds cleanly and workers stay $0/month idle.
FROM runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    COMFY_DIR=/comfyui \
    HF_XET_HIGH_PERFORMANCE=1 \
    HF_HUB_DISABLE_PROGRESS_BARS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        git ffmpeg aria2 libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install ComfyUI mainline (native MiniMax-H3 + INT8 ConvRot support)
RUN git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git ${COMFY_DIR} \
    && pip install --no-cache-dir -r ${COMFY_DIR}/requirements.txt

# Install worker + media + HF acceleration deps
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Curated MiniMax-H3 ecosystem custom nodes (non-fatal on optional upstream shifts)
WORKDIR ${COMFY_DIR}/custom_nodes
RUN git clone --depth 1 https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git \
        && pip install --no-cache-dir -r ComfyUI-VideoHelperSuite/requirements.txt \
    && (git clone --depth 1 https://github.com/Saganaki22/ComfyUI-sol-attn.git || true) \
    && (git clone --depth 1 https://github.com/wyzborrero/ComfyUI-H3-FunControl.git || true) \
    && (git clone --depth 1 https://github.com/rdh9616/ComfyUI-Open-H3-Regenerate.git || true) \
    && (git clone --depth 1 https://github.com/Adudeguyman/ComfyUI-H3-AudioRefine.git || true)

# Copy handler code in final layer so code updates reuse the full base cache
WORKDIR /app
COPY model_manager.py graph_compiler.py media_io.py handler.py entrypoint.sh /app/
RUN chmod +x /app/entrypoint.sh

EXPOSE 8188
ENTRYPOINT ["/app/entrypoint.sh"]
