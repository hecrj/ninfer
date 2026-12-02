#!/bin/sh
# Entrypoint for the Qwen3.8-27B serve image (Dockerfile.qwen3.8-27b).
#
# The image ships no weights. On first use the entrypoint downloads the
# official artifact from neroued/Qwen3.8-27B-NInfer into /models and checks
# the SHA-256 published in model-cards/Qwen3.8-27B-NInfer/README.md, then
# starts ninfer-serve with DFlash2 speculative decoding.
#
# A present, non-empty artifact is trusted as-is. A failed download leaves
# only a .part file, so a half-fetched artifact is never served. Mount a
# writable volume at /models so the artifact survives the container:
#
#   docker run --rm --gpus '"device=0"' --publish 9931:9931 \
#     --volume "$PWD/models:/models" --env API_KEY=... ninfer:qwen3.8-27b

set -eu

artifact=/models/qwen3_8_27b.ninfer
url='https://huggingface.co/neroued/Qwen3.8-27B-NInfer/resolve/main/qwen3_8_27b.ninfer'
sha256='81f924d440c27261d820c19a9f8d45794c5aee410f8a68bd358133fa8c0375da'

if [ ! -s "$artifact" ]; then
    dir=$(dirname "$artifact")
    mkdir -p "$dir"
    if [ ! -w "$dir" ]; then
        echo "entrypoint: $artifact is missing and $dir is not writable; mount a writable volume at /models" >&2
        exit 1
    fi
    echo "entrypoint: downloading $artifact (19.03 GiB) from the official repository" >&2
    curl -fL --retry 3 --output "$artifact.part" "$url"
    printf '%s  %s\n' "$sha256" "$artifact.part" | sha256sum --check
    mv "$artifact.part" "$artifact"
fi

exec ninfer-serve "$artifact" \
    --host 0.0.0.0 --port 9931 \
    --max-context 240000 --context-capacity auto --max-concurrency 2 \
    --kv-dtype fp8 \
    --spec dflash2 --draft-tokens 7 --proposal-head optimized \
    --preserve-thinking \
    --max-tokens 32768 \
    --api-key "${API_KEY:-}"
