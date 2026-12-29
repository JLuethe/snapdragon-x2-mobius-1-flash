# Measuring Hexagon graph and transfer costs

[HexEngine's DSP implementation](https://github.com/abdelkareemkobo/hexengine/blob/main/dsp/hex2_vm.c) inspired the per-operation timing and the experiment with sharing one input across several projections. These changes use the existing GGML Hexagon backend. The tests measure MOBIUS decisions on the X2, so generative decoding throughput is a different metric.

## Running the experiments

Rebuild with `./build.sh` after [setup](SETUP.md). For the same weights as these tests, [prepare the v81 tiles](ATTENTION.md). All switches below are optional.

```bash
./mobius example.json --fast --repeat 6
./mobius example.json --fast --final-only --repeat 6
./mobius example.json --fast --grouped --repeat 6
./mobius example.json --fast --joint --repeat 6
./mobius example.json --fast --merged --repeat 6
```

* `--final-only` skips copying the final convolution history and recurrent memory back to the host when all the core questions fit in the same run. Each of 33 recurrent blocks avoids exporting 3 × 8,192 history values and 32 × 128 × 128 state values at four bytes each. That saves 69.09 MiB on the short example. The graph still shares state between the document and its question branches. Split runs, sets, extensions and separate branch processing retain the normal export path. The output reports the number skipped as `omitted_notes`.
* `--grouped` uploads the activation once per full-attention pass and submits three products in the same graph. At up to 512 positions, that removes 22 worker exchanges in the example. Larger inputs use the original projection path.
* `--joint` uses a single masked Flash Attention operation for document and questions together up to 512 positions. All rows see the document. Only questions see their own question tokens. Each question is bidirectional within its own span. The [independent FP32 check](results/graphs/kernel-check.txt) constructs each branch separately and compares its output with the masked graph.
* `--merged` uses grouped projections and combines masked attention, gating multiplication, output projection, residuals, post-attention normalization and feed-forward layers up to 320 positions. Longer runs retain separate attention and feed-forward paths. Both masked modes require a fresh document and at least one question. The host still computes rotary positions, small gate projections, some normalization and the final readout.

## Warm decision times

On battery, four host cores, one Snapdragon X2 Elite Extreme, v81 pack, 171 input positions, two questions. Each process ran six calls, excluding the first from the warm median. Each row compares ten warm calls per configuration in the same trial. These measurements exclude startup and initialization. The profiler was disabled.

| Trial order | Mode | Baseline median | Mode median |
|---|---|---:|---:|
| joint, base, base, joint | Joint | 798.8 ms | 936.8 ms |
| g, j, b, b, j, g | Grouped (g) | 786.3 ms | 782.8 ms |
| Same trial | Grouped and joint (j) | 786.3 ms | 942.7 ms |
| m, a, a, m | Merged (m) | 790.9 ms | 813.3 ms |
| f, c, c, f | Final only (f) | 793.7 ms | 752.0 ms |

Skipping unused state exports reduced the warm median by 5.3% in this comparison. The ranges overlap, so timing on another workload or power profile may differ. The grouped and baseline timing ranges overlap substantially. The merged graph reduced worker exchanges from 99 to 55, but its warm median increased. We keep these experiments opt-in. See [individual calls](results/graphs/) and run `python3 compare_graphs.py` for ranges and probability changes.

On [six original requests](results/graphs/fcases.jsonl) and [three additional requests](results/graphs/ftransfer.jsonl), final-only and grouped projections each matched the standard layer graph's 23 labels and probabilities exactly. Joint and merged modes kept the same labels but changed some probabilities. The largest absolute change with the merged option was 0.00736 or less. These are synthetic regression tests. [Forcing two separate batches](results/graphs/split.jsonl) triggered 550 projection products and zero omitted notes with identical results for both settings.

## Profiling

Use a separate profiled process for each mode. Raw logs may contain system paths and addresses. Keep them in the ignored local directory.

```bash
HF_HUB_OFFLINE=1 taskset -c 0-3 .venv/bin/python profile_htp.py htp example.json --fast --merged --repeat 3 >local/decisions.jsonl 2>local/trace.log
python3 profile_htp.py report local/trace.log local/decisions.jsonl
taskset -c 0-3 .venv/bin/python validate_attention.py
HF_HUB_OFFLINE=1 taskset -c 0-3 .venv/bin/python validate_split.py
.venv/bin/python -m unittest
```

The report gives wall time, cumulative worker exchange time, host question attention time when present, and Hexagon operation and batch times. These intervals overlap. Device work is included in the exchange, which is included in wall time. Never sum them. Python profiling and verbose driver logging add overhead.

For example, the [last baseline call](results/graphs/prof-base.summary) took 894 ms including 491 ms waiting for worker exchanges. Hexagon recorded 297 ms of batches during the same request. The [merged graph](results/graphs/prof-merged.summary) took 950 ms including 481 ms in exchanges and 297 ms of device batches in its last call. A useful next measurement is to separate host tensor preparation, worker buffer copies and backend submission costs.
