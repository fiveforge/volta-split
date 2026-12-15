#!/usr/bin/env bash
set -euo pipefail

profile=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${ENGINE_HOME:?set ENGINE_HOME to the PP2 build directory}"
: "${PROFILE_HOME:?set PROFILE_HOME to the staged runtime directory}"
: "${CUDA_VISIBLE_DEVICES:=0,1,2,3,4,5,6,7}"
export ENGINE_HOME CUDA_VISIBLE_DEVICES MODEL_HOME="$PROFILE_HOME"

exec 9>/tmp/dsv41-gpu-experiment.lock
flock -n 9
exec 8>/tmp/q38-islandB.lock
flock -n 8

source "$profile/../../engine/configs/rec.env"
if sha256sum --status --check "$PROFILE_HOME/engine-env.sha256"; then
    source "$PROFILE_HOME/engine-env.sh"
else
    source "$profile/../../engine/configs/env.sh"
fi
export VLLM_V41_DOWN_ROWS=1 VLLM_V41_SESSION_PREFIX=1 VLLM_V41_PACKED_KV=1 VLLM_V41_INDEX_TILE_MB=32
unset VLLM_V41_ASYNC
export VLLM_V41_SHORT_INDEX_GRAPH=1 VLLM_V41_HC_MIX_STREAM=1 VLLM_V41_SESSION_HISTORY_ROWS=16384
export VLLM_SM70_DSV4_DECODE_CONTEXT_BUCKETS=128,192,256,320,384,512
export VLLM_V41_SHORT_ATTN_SHAPES=1:128,1:192,1:256,1:320,1:384,2:128,2:192,2:256,2:320,2:384,2:512
export PYTHONPATH="$PROFILE_HOME/overlay:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PROFILE_HOME/cache" XDG_CONFIG_HOME="$PROFILE_HOME/cache/config"
export FLASHINFER_WORKSPACE_BASE="$PROFILE_HOME/cache" TRITON_CACHE_DIR="$PROFILE_HOME/cache/triton"

command=("$PY" -m vllm.entrypoints.openai.api_server --config "$PROFILE_HOME/serve.yaml")
if [[ -n ${NUMA_NODE:-} ]]; then
    exec numactl --cpunodebind="$NUMA_NODE" --preferred="$NUMA_NODE" "${command[@]}"
fi
exec "${command[@]}"
