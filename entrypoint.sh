#!/usr/bin/env bash
set -euo pipefail

COMFY_DIR="${COMFY_DIR:-/comfyui}"
RUNPOD_MODE="${RUNPOD_MODE:-serverless}"

# Auto-link /runpod-volume/models when a Network Volume is attached
if [ -d "/runpod-volume/models" ]; then
  cat > "${COMFY_DIR}/extra_model_paths.yaml" <<'EOF'
runpod_volume:
  base_path: /runpod-volume/models
  diffusion_models: diffusion_models
  text_encoders: text_encoders
  vae: vae
  loras: loras
  model_patches: model_patches
  latent_upscale_models: latent_upscale_models
  embeddings: embeddings
EOF
fi

if [ "${RUNPOD_MODE}" = "pod" ]; then
  echo "[entrypoint] Starting ComfyUI in interactive Pod mode on 0.0.0.0:8188"
  exec python3 "${COMFY_DIR}/main.py" --listen 0.0.0.0 --port 8188 --disable-auto-launch
fi

echo "[entrypoint] Starting headless ComfyUI on 127.0.0.1:8188 + RunPod Serverless handler"
python3 "${COMFY_DIR}/main.py" --listen 127.0.0.1 --port 8188 --disable-auto-launch > /tmp/comfyui.log 2>&1 &
exec python3 -u /app/handler.py
