#!/usr/bin/env bash
set -uo pipefail

# Default optimal + CUDA 13.2 forward-compat env vars (in case Horizon deploy omits server_env)
export VLLM_ML5_GDP="${VLLM_ML5_GDP:-mxfp8}"
export VLLM_ENABLE_CUDA_COMPATIBILITY="${VLLM_ENABLE_CUDA_COMPATIBILITY:-1}"
export LD_LIBRARY_PATH="/usr/local/cuda/compat:${LD_LIBRARY_PATH:-/usr/local/nvidia/lib64:/usr/local/cuda/lib64}"

MODEL=""
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      MODEL="$2"
      shift 2
      ;;
    --model=*)
      MODEL="${1#--model=}"
      shift
      ;;
    *)
      ARGS+=("$1")
      shift
      ;;
  esac
done

LOG_FILE="/tmp/vllm-startup.log"
{
  echo "=== GPU/DRIVER ==="
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1 || true
  echo "=== FILES ==="
  ls -lh "${MODEL:-/models/weights}" 2>&1 | head -n 15 || true
} | tee "$LOG_FILE"

if [[ -n "$MODEL" ]]; then
  echo "[vllm-horizon-entry] exec: vllm serve $MODEL ${ARGS[*]}" | tee -a "$LOG_FILE"
  vllm serve "$MODEL" "${ARGS[@]}" 2>&1 | tee -a "$LOG_FILE"
  RC=${PIPESTATUS[0]}
else
  echo "[vllm-horizon-entry] exec: vllm serve ${ARGS[*]}" | tee -a "$LOG_FILE"
  vllm serve "${ARGS[@]}" 2>&1 | tee -a "$LOG_FILE"
  RC=${PIPESTATUS[0]}
fi

if [[ $RC -ne 0 ]]; then
  {
    head -n 6 "$LOG_FILE"
    echo "=== ROOT CAUSE ==="
    # Strip the noisy parent api_server traceback so EngineCore's actual error fits in 3.8 KiB.
    python3 -c '
s = open("/tmp/vllm-startup.log", errors="replace").read()
cut = s.find("Traceback (most recent call last):\n  File \"/usr/local/bin/vllm\"")
if cut != -1:
    s = s[:cut]
print(s[-3300:])
' 2>/dev/null || tail -c 3300 "$LOG_FILE"
  } | head -c 3800 > /dev/termination-log 2>/dev/null || true
fi
exit "$RC"
