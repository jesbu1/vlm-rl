#!/usr/bin/env bash
# Assemble docker/Dockerfile.libero's build context and build the image.
#   docker/build_libero.sh <training image> <Flex-π image> <Flex-π run dir> <camera_intrinsics.json> <LIBERO-plus tree> <image:tag>
# <Flex-π run dir>: the released LIBERO checkpoint's directory (config.yaml, dataset_stats.json; the weights are not
# copied); <camera_intrinsics.json>: a LIBERO suite's meta/camera_intrinsics.json from Flex-π's dataset.
set -euo pipefail
BASE=$1; FLEXPI=$2; RUN=$(realpath "$3"); INTR=$(realpath "$4"); PLUS=$(realpath "$5"); TAG=$6
REPO=$(cd "$(dirname "$0")/.." && pwd)
CTX=$(mktemp -d)
trap 'rm -rf "$CTX"' EXIT
mkdir -p "$CTX/flexpi-libero"
cp "$RUN/config.yaml" "$RUN/dataset_stats.json" "$CTX/flexpi-libero/"
cp "$INTR" "$CTX/flexpi-libero/camera_intrinsics.json"
rsync -a --exclude .git --exclude __pycache__ "$PLUS/" "$CTX/LIBERO-plus/"
docker build -f "$REPO/docker/Dockerfile.libero" --build-arg BASE="$BASE" --build-arg FLEXPI="$FLEXPI" -t "$TAG" "$CTX"
