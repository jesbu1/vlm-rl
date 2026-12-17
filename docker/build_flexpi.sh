#!/usr/bin/env bash
# Assemble docker/Dockerfile.flexpi's build context and build the image.
#   docker/build_flexpi.sh <flex-pi repo with .venv> <LIBERO-PRO tree> <image:tag>
# The Flex-π environment is frozen from <flex-pi>/.venv; the Hugging Face cache must hold timm's DINOv3 ViT-B/16.
set -euo pipefail
FP=$(realpath "$1"); PRO=$(realpath "$2"); TAG=$3
REPO=$(cd "$(dirname "$0")/.." && pwd)
CTX=$(mktemp -d)
trap 'rm -rf "$CTX"' EXIT
uv pip freeze --python "$FP/.venv/bin/python" | grep -v '^-e' > "$CTX/requirements-flexpi.txt"
rsync -a --exclude .venv --exclude __pycache__ --exclude third_party/RoboTwin --exclude '*.log' "$FP/" "$CTX/flex-pi/"
rsync -a --exclude __pycache__ "$PRO/" "$CTX/LIBERO-PRO/"
mkdir -p "$CTX/hf/hub"
cp -r "${HF_HOME:-$HOME/.cache/huggingface}/hub/models--timm--vit_base_patch16_dinov3.lvd1689m" "$CTX/hf/hub/"
rsync -a --exclude .venv --exclude __pycache__ --exclude runs --exclude .claude --exclude .git "$REPO/" "$CTX/vlmrl/"
docker build -f "$REPO/docker/Dockerfile.flexpi" -t "$TAG" "$CTX"
