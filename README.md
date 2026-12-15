# minimax-h3-serverless

Worker dual-mode (**RunPod Serverless** + **Pod On-Demand**) para **MiniMax-H3** com custo fixo parado de **`$0/mês`** (sem Network Volume obrigatório), download sob demanda (Hugging Face / Civitai / Cloudflare R2), Graph Compiler para todos os modos (`T2VA`, `I2VA`, `FL2VA`, `L2VA`, `Ref2VA`, `ControlNet Union 2.0`, `Open-H3-Regenerate-2K`) e relay de mídia em **Cloudflare R2** (egress `$0`).

## Arquitetura

- **Imagem Docker leve (`ghcr.io/oreiasccp/minimax-h3-serverless:latest`)**: ComfyUI mainline + `ComfyUI-VideoHelperSuite` + `ComfyUI-sol-attn` + `ComfyUI-H3-FunControl` + `ComfyUI-Open-H3-Regenerate` + `ComfyUI-H3-AudioRefine`. Sem pesos assados (build automático no GitHub Actions).
- **Dual-mode (`RUNPOD_MODE`)**:
  - `serverless` *(padrão)*: ComfyUI headless (`127.0.0.1:8188`) + `handler.py` (`workersMin=0`, `idleTimeout=120s`, `containerDiskInGb=100`, FlashBoot ON).
  - `pod`: mesma imagem rodando ComfyUI interativo (`0.0.0.0:8188`) para sessões longas (`>30 min`) ou debug visual.
- **3 portas no `handler.py`**:
  1. `action: "recipe"` — compila JSON enxuto em `workflow_api.json` validado (grade `17k+5`, múltiplos de `32`, `CFG=1.0`, `ref_image_size="max"`, `Lock Audio=True` no 2K sem `SaveLatent`).
  2. `action: "workflow"` — aceita qualquer `workflow_api.json` arbitrário.
  3. `action: "inventory"` / `"sync_models"` — lista GPU, nós instalados e modelos em cache no worker.
- **Cloudflare R2 Relay (`cloudflare_relay/`)**: Worker leve vinculado ao bucket `minimax-h3-media` (lifecycle de 14 dias em `tmp/`), evitando o limite de 10 MB do `/run` no RunPod e mantendo o cliente `client/h3_runpod.py` com zero dependências externas.

## Uso rápido

```powershell
# 1. Testes unitários locais
pytest -q

# 2. Provisionar Endpoint Serverless no RunPod (L40S 48GB ou BLACKWELL_96)
python deploy_runpod.py --image ghcr.io/oreiasccp/minimax-h3-serverless:latest --gpu-ids ADA_48_PRO --dry-run
python deploy_runpod.py --image ghcr.io/oreiasccp/minimax-h3-serverless:latest --gpu-ids ADA_48_PRO

# 3. Gerar vídeo via CLI (Draft 6-step Flex pruned -> Hero 20-step unpruned + 2K)
python client/h3_runpod.py --mode t2va --preset flex_6 --quality pruned --seconds 5.17 --prompt-file cena.txt --out draft.mp4
python client/h3_runpod.py --mode t2va --preset full_20 --quality unpruned --frames 362 --upscale-2k --prompt-file cena.txt --out hero_2k.mp4

# 4. Modo Pod On-Demand (sessão longa com UI visual usando a MESMA imagem)
python deploy_runpod.py --mode pod --pod-action up --gpu-type "NVIDIA L40S"
python deploy_runpod.py --mode pod --pod-action down --pod-id <POD_ID>
```
