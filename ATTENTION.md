# Hexagon attention on MOBIUS-1 Flash

## Quick start

After [preparing the X2 runtime and Q4_K pack](SETUP.md), rebuild the worker. The normal Q4_K pack works with all new attention modes.

```bash
./build.sh
./mobius example.json --fast --repeat 3
./mobius batch.json --fast
```

The first call uploads the weights. For sustained use, keep one process open with `./mobius --fast --stream` and send one compact JSON request per line. This runner is local and text-only.

For the optional native v81 pack, start with the verified Q4_K pack and about 7 GB additional disk space.

```bash
./build.sh --tiles
taskset -c 0-3 .venv/bin/python tile.py
(cd local/v81 && sha256sum -c SHA256SUMS)
./mobius example.json --fast --repeat 3
```

The converter uses the pinned Hexagon backend's tile repacker. It expands Q4_K scales for the accelerator and saves a complete 6.39 GB text pack including the host weights. Build with the same GGML and Hexagon revision used to run it. Regenerate tiles when that layout changes. The [published digest list](results/attention/v81.sha256) covers our conversion. The runner checks layout, shape and size at load. Verify file contents separately with sha256sum.

`--fast` selects the layer graph on Hexagon, with mapped transport and a device MLP. It selects v81 if installed and otherwise Q4_K. To force a specific pack use `MOBIUS_PACK=q4k ./mobius example.json --fast`. The original launcher behavior without the flag remains available. The GPU uses the previous Vulkan path and conventional packs.

## What runs where

A request has one document followed by independent questions. The reference uses bidirectional attention on the document. Each gated delta layer carries causal convolution history and recurrent memory. Each question receives the document's final history and memory, never the previous question's result. The upstream model keeps an independent state per layer and loop pass.

| Mode | Device work in addition to the original projections |
|---|---|
| host | Original behavior with host attention |
| flash | Bidirectional document attention, including grouped query heads |
| delta | Flash plus recurrent updates for each branch |
| fused | Convolution, SiLU, query and key normalization, recurrence, gated RMS normalization in one graph per branch |
| block | Combine those branches with the input and output projections, sharing the document state directly on the device |
| layer | Add residuals, post-attention normalization and the feed-forward network to the recurrent block |

Use `--attention MODE --device-mlp --mapped` to compare paths. The fast modes require HTP0. Unsupported operations fail explicitly. The host still handles tokenization, embeddings, input normalization, small gate projections, rotary positions, full-attention question mixing, loop interpolation and the final decision readout.

The layer graph accepts up to 320 total positions and eight questions with at least three document positions. Longer requests use the block graph up to 512 total positions and eight questions. Other shapes use separate fused branches, with recurrent state carried between chunks. The document Flash Attention path takes up to 4,096 key positions, including template overhead. Use host attention for longer documents. The largest tested end-to-end example used 612 total input tokens. The 4,096 limit is a buffer bound, not a tested context-length claim.

## Measurements on battery

One Zenbook A16 with Snapdragon X2 Elite Extreme, Hexagon v81, ARM64 Linux, four host cores (0–3), 171 input tokens and two questions. The previous mapped device-MLP path and the new block graph used identical Q4_K weights. Four processes ran in block, host, host, block order. Each made six calls. The first call includes weight upload. Times exclude startup, model initialization and teardown. OS file caches stayed intact.

| Q4_K configuration | First call median, n=2 | Warm median, n=10 | Warm range |
|---|---:|---:|---:|
| Host attention | 5.908 s | 4.017 s | 3.964–4.056 s |
| Hexagon block graph | 2.426 s | 0.877 s | 0.834–0.918 s |

All labels agreed across the 24 calls. The largest probability change was 0.00147. The separate [v81 layer run](results/attention/v81-repeat.jsonl) took 1.632 s for the first decision call and a median 0.797 s for ten warm calls. That run used a different pack and graph. It was not part of the crossover. [Eight questions](results/attention/v81-batch.jsonl) took 5.19 s including upload, with 8/8 expected answers.

The [device profile](results/attention/trace.json) counts positive-cycle events for the small example. Paired operations account for two projection products each. It verifies 275 products over 200 matrices, 11 Flash Attention operations, and 99 recurrence operations (33 passes × one document and two questions). Fusing nodes changes where values round. Treat the [short regression runs](results/attention/) as smoke tests. They do not measure general accuracy.

## Selective precision

The experimental 6.24 GB `turbo` pack uses Q8_0 for 27 attention input projections in repeated layers 4–15 and Q4_K for the rest. With both Q4_K and Q8 packs installed, run the following once.

```bash
.venv/bin/python compose.py turbo
MOBIUS_PACK=turbo ./mobius transfer.json --fast
```

All three packs below matched the 14 expected labels in [the original suite](cases.json) and nine more in [three additional requests](transfer.json). For each answer, we took the largest absolute difference in option probability from the Q8 layer run, then averaged across answers.

| Layer graph | Original suite | Additional requests |
|---|---:|---:|
| Q4_K (native tiles on additional requests) | 0.00557 | 0.00290 |
| Selective Q8 | 0.00604 | 0.00106 |
| Q8 reference | 0 | 0 |

Q8 serves as a comparison point only. The selective pack gave mixed results across these small samples. We recommend native Q4_K for speed. The native and standard Q4_K packs produced identical probabilities for the same graph on the original suite.

## Reproduce and verify

```bash
.venv/bin/python -m unittest
python3 compare_attention.py
taskset -c 0-3 .venv/bin/python validate_attention.py
MOBIUS_PROFILE=1 ./mobius example.json --fast 2>local/layer-trace.log
python3 attention_evidence.py local/v81/x2.json local/layer-trace.log
```

Use the Q4_K manifest in the last line if running without tiles. Keep raw driver logs local. The kernel check uses deterministic random inputs and an independent FP32 calculation for attention, recurrent outputs and the final memory. The trace checker is specific to the short example. To collect fresh crossover data, use a separate output directory.

```bash
for trial in block1 host1 host2 block2; do
  MOBIUS_PACK=q4k ./mobius example.json --attention "${trial%?}" --device-mlp --mapped --repeat 6 > "local/timing-$trial.jsonl"
done
python3 compare_attention.py local
```

The new battery runs used a 75 °C stop, a 6 GiB available memory floor and a 120-second timeout per process. Monitor your hardware and allow cooling between tests.
