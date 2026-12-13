#!/usr/bin/env bash
# Build Betelgeuse from source for RTX 30 series (SM86).
set -euo pipefail

SRC="${SRC:-$HOME/Betelgeuse}"
JOBS="${JOBS:-8}"

if [ ! -d "$SRC" ]; then
  git clone --recursive https://github.com/Betelgeuse-AI/Betelgeuse.git "$SRC"
fi

cd "$SRC"

cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_GRAPHS=ON \
  -DGGML_CUDA_ARCHITECTURES=86 \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_UI=OFF \
  -DGGML_CUDA_CCCL_VERSION=v3.3.4 \
  -DCMAKE_C_COMPILER=/usr/bin/gcc-13 \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-13 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13

cmake --build build --target bel-server -j"$JOBS"

echo "Built: $SRC/build/bin/bel-server"
