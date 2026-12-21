#!/usr/bin/env python3
"""Horizon-compatible entrypoint wrapper for Basalt v0.10.0.

Translates Horizon's server-jobs.yaml CLI flags (--model, --port, --host,
--max-model-len, --max-num-seqs, --kv-cache-dtype, ignoring vLLM-only flags)
into a Basalt v2 config file and execs `basalt serve --health-loading 503`.
"""

import argparse
import glob
import json
import os
import shutil
import sys
import time


def resolve_basalt_pack(model_arg: str) -> str:
    if os.path.isfile(model_arg) and model_arg.endswith(".basalt"):
        return model_arg

    if os.path.isdir(model_arg):
        matches = sorted(glob.glob(os.path.join(model_arg, "*.basalt")))
        if not matches:
            raise FileNotFoundError(f"No *.basalt file found in directory {model_arg}")
        return matches[0]

    # Treat as a HuggingFace repo ID containing a .basalt pack
    from huggingface_hub import HfApi, hf_hub_download

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    token = os.environ.get("HF_TOKEN") or None
    download_dir = os.environ.get("BASALT_DOWNLOAD_DIR", "/tmp/basalt-models")
    os.makedirs(download_dir, exist_ok=True)

    usage = shutil.disk_usage(download_dir)
    print(
        f"[horizon-basalt] Disk free at {download_dir}: {usage.free / (1024**3):.1f} GiB",
        flush=True,
    )

    api = HfApi(token=token)
    files = api.list_repo_files(repo_id=model_arg)
    preferred = os.environ.get("BASALT_FILE", "").strip()
    if preferred:
        if preferred not in files:
            raise FileNotFoundError(f"BASALT_FILE={preferred!r} not in {model_arg}")
        target = preferred
    else:
        basalt_files = sorted(f for f in files if f.endswith(".basalt"))
        if not basalt_files:
            raise FileNotFoundError(
                f"No *.basalt pack found in HuggingFace repo {model_arg} (files={files})"
            )
        target = basalt_files[0]

    print(
        f"[horizon-basalt] Downloading {model_arg}/{target} -> {download_dir} ...",
        flush=True,
    )
    t0 = time.monotonic()
    local_path = hf_hub_download(
        repo_id=model_arg,
        filename=target,
        local_dir=download_dir,
        token=token,
    )
    elapsed = time.monotonic() - t0
    size_gb = os.path.getsize(local_path) / (1024**3)
    print(
        f"[horizon-basalt] Downloaded {local_path} ({size_gb:.2f} GiB) in {elapsed:.1f}s",
        flush=True,
    )
    return local_path


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--max-model-len", type=int, default=262144)
    parser.add_argument("--max-num-seqs", type=int, default=48)
    parser.add_argument("--kv-cache-dtype", default="fp8")
    parser.add_argument("--served-model-name", default=None)

    args, unknown = parser.parse_known_args()
    print(f"[horizon-basalt] Parsed args: {vars(args)}", flush=True)
    if unknown:
        print(f"[horizon-basalt] Ignoring engine-specific flags: {unknown}", flush=True)

    pack_path = resolve_basalt_pack(args.model)

    kv_mode = args.kv_cache_dtype.lower().strip()
    if kv_mode not in ("fp8", "int8"):
        kv_mode = "fp8"

    max_running = max(1, min(64, int(args.max_num_seqs)))
    max_context = int(args.max_model_len)
    alias = args.served_model_name or args.model

    # Pre-allocate full KV pool when total slots*ctx fits comfortably in 96GB RTX PRO 6000
    # (e.g. 32 * 131072 = 4.19M tokens -> 25.6 GiB KV + 52 GiB weights + 6.4 GiB slot state = 84 GiB)
    kv_pool_env = os.environ.get("BASALT_KV_POOL", "").strip().lower()
    if kv_pool_env == "full":
        kv_pool: object = "full"
    elif kv_pool_env == "true":
        kv_pool = True
    elif kv_pool_env.isdigit():
        kv_pool = int(kv_pool_env)
    else:
        kv_pool = "full" if (max_running * max_context <= 4_200_000) else True

    model_cfg = {
        "model": pack_path,
        "alias": alias,
        "gpu": "0",
        "max-context": max_context,
        "max-running": max_running,
        "kv": kv_mode,
        "kv-pool": kv_pool,
        "spec": int(os.environ.get("BASALT_SPEC", "4")),
        "suffix-draft": int(os.environ.get("BASALT_SUFFIX_DRAFT", "3")),
        "prompt-cache": int(os.environ.get("BASALT_PROMPT_CACHE", "6")),
        "prompt-cache-root": int(os.environ.get("BASALT_PROMPT_CACHE_ROOT", "2048")),
        "checkpoint-pool-mib": int(os.environ.get("BASALT_CHECKPOINT_POOL_MIB", "8192")),
        "conversation-cache-mib": int(os.environ.get("BASALT_CONVERSATION_CACHE_MIB", "16384")),
        "conversation-cache-slots": int(os.environ.get("BASALT_CONVERSATION_CACHE_SLOTS", str(max_running))),
        "stall-seconds": int(os.environ.get("BASALT_STALL_SECONDS", "300")),
    }

    config = {
        "version": 2,
        "models": [model_cfg],
        "server": {
            "host": args.host,
            "port": int(args.port),
            "allowed-host": ["*"],
            "totals-file": "off",
        },
    }

    config_path = "/data/basalt_config.json"
    os.makedirs("/data", exist_ok=True)
    with open(config_path, "w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=2)

    print(f"[horizon-basalt] Wrote {config_path}:\n{json.dumps(config, indent=2)}", flush=True)

    cmd = [
        "/opt/basalt/bin/basalt",
        "serve",
        "--config",
        config_path,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--health-loading",
        "503",
    ]
    print(f"[horizon-basalt] Exec: {' '.join(cmd)}", flush=True)
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    main()
