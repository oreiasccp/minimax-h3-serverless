"""Provisiona Template + Endpoint RunPod Serverless OU Pod On-Demand (mesma imagem GHCR).

Exemplos:
  # Dry-run Serverless (zero custo):
  python deploy_runpod.py --image ghcr.io/oreiasccp/minimax-h3-serverless:latest --dry-run

  # Criar Endpoint Serverless ($0/mês parado, L40S 48GB ou Blackwell 96GB):
  python deploy_runpod.py --image ghcr.io/oreiasccp/minimax-h3-serverless:latest --gpu-ids ADA_48_PRO

  # Subir/encerrar Pod On-Demand interativo com a MESMA imagem (sessões longas >30 min):
  python deploy_runpod.py --mode pod --pod-action up --gpu-type "NVIDIA L40S" --image ghcr.io/oreiasccp/minimax-h3-serverless:latest
  python deploy_runpod.py --mode pod --pod-action down --pod-id <POD_ID>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

ENV_SEARCH_PATHS = (
    Path(__file__).resolve().parent / ".env",
    Path(r"d:\code\claudecode\clonagem_voz\.env"),
    Path(r"D:\code\claudecode\autodark.lab\.env"),
)


def load_env() -> dict[str, str]:
    merged: dict[str, str] = {}
    for path in reversed(ENV_SEARCH_PATHS):
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    merged[k.strip()] = v.strip()
    for k, v in os.environ.items():
        if v.strip():
            merged[k] = v.strip()
    return merged


def gql(api_key: str, query: str, variables: dict | None = None) -> dict:
    payload: dict = {"query": query}
    if variables:
        payload["variables"] = variables
    req = urllib.request.Request(
        "https://api.runpod.io/graphql",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "minimax-h3-deploy/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if data.get("errors"):
        raise RuntimeError(f"RunPod GraphQL error: {data['errors']}")
    return data["data"]


def build_env_pairs(env: dict[str, str], runpod_mode: str) -> list[dict[str, str]]:
    pairs = [
        {"key": "RUNPOD_MODE", "value": runpod_mode},
        {"key": "HF_XET_HIGH_PERFORMANCE", "value": "1"},
        {"key": "HF_HUB_DISABLE_PROGRESS_BARS", "value": "1"},
        {"key": "DOWNLOAD_CONCURRENCY", "value": "4"},
    ]
    for key in ("MEDIA_RELAY_URL", "MEDIA_RELAY_TOKEN", "HF_TOKEN", "CIVITAI_TOKEN", "R2_MIRROR_BASE_URL"):
        if env.get(key):
            pairs.append({"key": key, "value": env[key]})
    return pairs


def deploy_serverless(args: argparse.Namespace, env: dict[str, str]) -> None:
    template_input = {
        "name": f"{args.name}-tpl",
        "imageName": args.image,
        "containerDiskInGb": args.container_disk_gb,
        "volumeInGb": 0,
        "isServerless": True,
        "dockerArgs": "",
        "env": build_env_pairs(env, "serverless"),
    }
    ep_input = {
        "name": f"{args.name} -fb" if args.flashboot else args.name,
        "templateId": "<TEMPLATE_ID>",
        "gpuIds": args.gpu_ids,
        "gpuCount": 1,
        "workersMin": args.workers_min,
        "workersMax": args.workers_max,
        "idleTimeout": args.idle_timeout,
        "executionTimeoutMs": args.execution_timeout_ms,
        "scalerType": "QUEUE_DELAY",
        "scalerValue": 4,
    }
    if args.flashboot:
        ep_input["flashBootType"] = "FLASHBOOT"

    if args.dry_run:
        redacted_tpl = {**template_input, "env": [{**e, "value": "***" if "TOKEN" in e["key"] else e["value"]} for e in template_input["env"]]}
        print("DRY RUN — Template:", json.dumps(redacted_tpl, indent=2))
        print("DRY RUN — Endpoint:", json.dumps(ep_input, indent=2))
        return

    api_key = env.get("RUNPOD_API_KEY", "")
    if not api_key:
        raise RuntimeError("RUNPOD_API_KEY não encontrada.")
    tpl = gql(api_key, "mutation($input: SaveTemplateInput!) { saveTemplate(input: $input) { id name } }", {"input": template_input})["saveTemplate"]
    print("Template criado:", tpl)
    ep_input["templateId"] = tpl["id"]
    ep = gql(
        api_key,
        "mutation($input: EndpointInput!) { saveEndpoint(input: $input) { id name gpuIds flashBootType workersMin workersMax idleTimeout } }",
        {"input": ep_input},
    )["saveEndpoint"]
    print("Endpoint Serverless criado:", ep)
    print(f"URL /run: https://api.runpod.ai/v2/{ep['id']}/run")


def manage_pod(args: argparse.Namespace, env: dict[str, str]) -> None:
    api_key = env.get("RUNPOD_API_KEY", "")
    if args.pod_action == "status":
        if args.dry_run:
            print("DRY RUN — query myself { pods }")
            return
        pods = gql(api_key, "{ myself { pods { id name desiredStatus gpuCount machine { gpuDisplayName } costPerHr } } }")["myself"]["pods"]
        print(json.dumps(pods, indent=2))
        return

    if args.pod_action == "down":
        if not args.pod_id:
            raise SystemExit("Informe --pod-id para encerrar (Terminate) o Pod.")
        if args.dry_run:
            print(f"DRY RUN — podTerminate(podId={args.pod_id})")
            return
        gql(api_key, "mutation($id: String!) { podTerminate(input: { podId: $id }) }", {"id": args.pod_id})
        print(f"Pod {args.pod_id} terminado ($0/h).")
        return

    pod_input = {
        "name": f"{args.name}-pod",
        "imageName": args.image,
        "gpuTypeId": args.gpu_type,
        "gpuCount": 1,
        "cloudType": args.cloud_type,
        "containerDiskInGb": max(120, args.container_disk_gb),
        "volumeInGb": 0,
        "ports": "8188/http",
        "env": build_env_pairs(env, "pod"),
    }
    if args.dry_run:
        redacted = {**pod_input, "env": [{**e, "value": "***" if "TOKEN" in e["key"] else e["value"]} for e in pod_input["env"]]}
        print("DRY RUN — Pod On-Demand:", json.dumps(redacted, indent=2))
        return
    pod = gql(api_key, "mutation($input: PodFindAndDeployOnDemandInput!) { podFindAndDeployOnDemand(input: $input) { id name costPerHr } }", {"input": pod_input})["podFindAndDeployOnDemand"]
    print("Pod On-Demand criado:", pod)
    print(f"ComfyUI URL: https://{pod['id']}-8188.proxy.runpod.net")


def main() -> None:
    ap = argparse.ArgumentParser(description="Deploy RunPod Serverless ou Pod On-Demand para MiniMax-H3.")
    ap.add_argument("--mode", choices=["serverless", "pod"], default="serverless")
    ap.add_argument("--image", default="ghcr.io/oreiasccp/minimax-h3-serverless:latest")
    ap.add_argument("--name", default="minimax-h3-studio")
    ap.add_argument("--gpu-ids", default="ADA_48_PRO", help="Pool Serverless: ADA_48_PRO (L40S 48GB), BLACKWELL_96 (RTX PRO 6000 96GB), AMPERE_80 (A100 80GB)")
    ap.add_argument("--workers-min", type=int, default=0)
    ap.add_argument("--workers-max", type=int, default=1)
    ap.add_argument("--idle-timeout", type=int, default=60, help="Segundos quente após último job")
    ap.add_argument("--container-disk-gb", type=int, default=120)
    ap.add_argument("--execution-timeout-ms", type=int, default=1800000)
    ap.add_argument("--flashboot", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--pod-action", choices=["up", "down", "status"], default="status")
    ap.add_argument("--pod-id", default=None)
    ap.add_argument("--gpu-type", default="NVIDIA L40S")
    ap.add_argument("--cloud-type", choices=["COMMUNITY", "SECURE", "ALL"], default="ALL")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    env = load_env()
    if args.mode == "pod":
        manage_pod(args, env)
    else:
        deploy_serverless(args, env)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
