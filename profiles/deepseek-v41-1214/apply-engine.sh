#!/usr/bin/env bash
set -euo pipefail

profile=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(dirname "$(dirname "$profile")")
mode=${1:?usage: apply-engine.sh base|profile SOURCE [OFFICIAL_ENCODER]}
src=$(realpath "${2:?provide source checkout}")
base=899e9ed3319a776416fc7042c6a9ece188a67b64
tree=e082b9540245059686c0da2afd943e434a85cefb

[[ $(git -C "$src" rev-parse HEAD) == "$base" ]]
git -C "$src" diff --quiet
case "$mode" in
    base)
        bash "$repo/forks/1cat-4xv100-tp4/tools/apply_series.sh" "$src"
        for patch in "$repo"/engine/production/005*.patch; do
            git -C "$src" -c apply.whitespace=nowarn apply --index "$patch"
        done
        [[ $(git -C "$src" write-tree) == "$tree" ]]
        ;;
    profile)
        [[ $(git -C "$src" write-tree) == "$tree" ]]
        encoder=$(realpath "${3:?provide pinned official encoding.py}")
        printf '%s  %s\n' bd194ea0bb5f65f0ceb16d9c7264edcc78e7abfee39b3722d943813626c5487f "$encoder" |
            sha256sum --check --status
        for patch in pp14-realized packed-attention resident-moe first-stage-route-group \
            pp-single-broadcast hc-mix-stream short-index-bucket short-attention-fine-buckets \
            session-history expert-split-dot index-lanes32 bounded-moe-grid; do
            git -C "$src" apply "$profile/patches/$patch.patch"
        done
        cp -a "$profile/chat/vllm/." "$src/vllm/"
        cp "$encoder" "$src/vllm/tokenizers/deepseek_v41_encoding.py"
        (cd "$src" && sha256sum --check "$profile/overlay.sha256")
        ;;
    *)
        echo "Expected base or profile" >&2
        exit 2
        ;;
esac
