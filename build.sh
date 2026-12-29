#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
z=${ZAYA_ROOT:-../snapdragon-x2-zaya-diffusion}
mkdir -p local
g="$z/local/llama/ggml"
h="$g/src/ggml-hexagon"
flags=(-std=c++17 -O2 -I"$g/include" -isystem "$g/src" -isystem "$h" -isystem "$h/htp" -L"$z/build/bin")
c++ "${flags[@]}" -Wall -Wextra worker.cpp -lggml -lggml-base -o local/worker.tmp
mv local/worker.tmp local/worker
if [[ ${1:-} == --tiles ]]; then
    c++ "${flags[@]}" tile.cpp "$h/htp-repack.cpp" -lggml-base -pthread -o local/tile
fi
