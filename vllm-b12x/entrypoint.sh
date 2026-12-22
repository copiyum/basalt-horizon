#!/usr/bin/env bash
set -uo pipefail

# Convert "--model <path>" (passed by Horizon) to positional <path> for `vllm serve`,
# while keeping all other flags intact.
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
if [[ -n "$MODEL" ]]; then
  echo "[vllm-horizon-entry] exec: vllm serve $MODEL ${ARGS[*]}"
  vllm serve "$MODEL" "${ARGS[@]}" 2>&1 | tee "$LOG_FILE"
  RC=${PIPESTATUS[0]}
else
  echo "[vllm-horizon-entry] exec: vllm serve ${ARGS[*]}"
  vllm serve "${ARGS[@]}" 2>&1 | tee "$LOG_FILE"
  RC=${PIPESTATUS[0]}
fi

if [[ $RC -ne 0 ]]; then
  # Write tail of logs to /dev/termination-log (4 KiB K8s limit) so exact traceback is visible via K8s Pod status.
  tail -c 3800 "$LOG_FILE" > /dev/termination-log 2>/dev/null || true
fi
exit "$RC"
