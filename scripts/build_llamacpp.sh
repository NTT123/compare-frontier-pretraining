#!/usr/bin/env bash
# Build llama.cpp, with CUDA, at the commit the pilot used, then the per-file scorer build/llama_score linked to it.
# Requires git, cmake, a C++17 compiler with OpenMP, and the CUDA toolkit. If your nvcc does not support your host
# compiler, set CUDACXX to a compatible nvcc (e.g. from the nvidia-cuda-nvcc pip package) and add its CUDA libraries
# to LD_LIBRARY_PATH when scoring.
set -euo pipefail
cd "$(dirname "$0")/.."

COMMIT=7258196bf3df9cd7d78e8a00111f5412cf8c55da
SRC=build/llama.cpp

if [ ! -d "$SRC" ]; then
  git clone --quiet https://github.com/ggml-org/llama.cpp "$SRC"
fi
git -C "$SRC" -c advice.detachedHead=false checkout --quiet "$COMMIT"

cmake -S "$SRC" -B "$SRC/build" -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build "$SRC/build" --target llama -j "$(nproc)"

g++ -O3 -march=native -fopenmp -std=c++17 csrc/llama_score.cpp \
    -I"$SRC/include" -I"$SRC/ggml/include" -L"$SRC/build/bin" -lllama -Wl,-rpath,"$PWD/$SRC/build/bin" \
    -o build/llama_score
echo "built build/llama_score (llama.cpp $COMMIT)"
