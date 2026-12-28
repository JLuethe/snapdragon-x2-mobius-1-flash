#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
z=${ZAYA_ROOT:-../snapdragon-x2-zaya-diffusion}
mkdir -p local
c++ -std=c++17 -O2 -Wall -Wextra -I"$z/local/llama/ggml/include" worker.cpp \
    -L"$z/build/bin" -lggml -lggml-base -o local/worker
