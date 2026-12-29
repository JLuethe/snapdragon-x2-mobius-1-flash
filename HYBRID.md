# Running Möbius across Hexagon and Adreno

## Choose a command

After [setup](SETUP.md), build the worker with `./build.sh`. For the hybrid mode, prepare [all six extensions and OpenCV](EXTENSIONS.md) and keep the original vision and configuration files in `local/bf16`. The measurements below used the [v81 pack](ATTENTION.md). The runner can also use Q4_K. All processing is local.

```bash
./mobius example.json --fast --final-only
./mobius example.json --fast --final-only --npu-layers
./mobius extension.json --hybrid
./mobius --hybrid --stream
```

The first command is the existing text path. The second moves the remaining text RMS norms, small recurrent projections and full-attention question mixing onto Hexagon. The third extracts an invoice number. The fourth accepts one compact JSON request per line and keeps both workers resident after first use. Only send trusted local input. Requests may reference files on the machine. Relative paths are resolved from the repository root.

For an image, save a request like the following and supply its path before `--hybrid`.

```json
{
  "state": "Locate the shape.",
  "assets": ["/absolute/path/to/image.png"],
  "questions": {"target": {"type": "box", "instructions": "The red rectangle"}}
}
```

For video use a video path and a `track` question with `rate` 1 or 2. For Verify include the `roles` mapping. See [test requests](validate_extensions.py) for all six formats.

## Device placement

| Device | Work |
|---|---|
| Adreno X2-90 | Patch projection, all 27 vision blocks including attention, LayerNorm and rotary multiplication, and the final merger. One Vulkan graph per image or video moment. |
| Hexagon v81 | Base language matrix products, rank-16 adapter products, gate projections, document and question attention, RMS normalization, convolution and recurrence, and feed-forward graphs including SwiGLU. |
| Oryon CPU | Tokenization, media decoding and resizing, patch preparation, positional tables, text rotary transforms, embeddings, scalar gate functions, residual and loop updates, extension heads, output scoring and orchestration. |

The GPU starts on first media use. Its 907,529,152-byte cache in `local/vision-v1.bin` uses FP16 matrices, FP32 affine vectors and FP32 accumulation. The runner checks the digest against the pinned conversion. The hybrid CLI limits each image or video moment to 1,024 patches by reducing the processing grid in groups of 2 × 2. It logs reductions to stderr. This can obscure small objects. The direct validation API rejects oversized grids. Hexagon Flash Attention accepts up to 4,096 keys, including the document prefix and the current question.

Each question uses its own keys and values with the shared prefix. No question reads another question's tokens. The adapter graph forms the low-rank correction before applying the activation. A single graph runs the gate, up and down projections with all six adapter factors. This removes two exchanges per feed-forward pass. The [invoice trace](results/hybrid/trace.json) confirms 341 paired base and adapter projections, 341 correction additions, 44 SwiGLU operations, 111 RMS normalization and gain operations and 22 Flash Attention calls. The output field `htp_layers` counts the additional graphs. `device_mlp` refers to the original core-only option.

## Laptop measurements

One 48 GB Zenbook A16 on battery, ARM64 Linux, host affinity 0–3. These [hybrid results](results/hybrid/extensions.jsonl) and [earlier extension runs](results/extensions.jsonl) are individual decision calls with different initialization and run orders. They demonstrate behavior on these fixtures. They are not controlled speedup ratios.

| Fixture | Earlier hybrid with CPU vision and adapters | GPU vision and NPU adapters | Outcome |
|---|---:|---:|---|
| Extract | 2.45 s | 2.49 s | Exact invoice |
| Span | 1.32 s | 1.16 s | Correct person and offsets |
| Verify | 4.34 s / 2.30 s | 2.32 s / 2.20 s | Both correct |
| Relation | 9.17 s | 8.51 s | Administrative containment instead of capital |
| Box | 89.53 s | 4.74 s | Intersection over union 0.684 |
| Track | 46.00 s | 4.21 s | Correct direction, overlap 0.271 and 0.502, below 0.5 on the first sample |

The image and video rows ran after other requests had loaded the language weights. A separate [CLI run](results/hybrid/images.jsonl) with lazy GPU initialization took 6.41 seconds on the first rectangle. The second used the same pattern at 768 × 512 and reduced its processing grid to 608 × 416. The adapter-aware text path kept the earlier four passing extensions and the two known failures. All 23 expected core labels matched on the [original](results/hybrid/core.jsonl) and [additional](results/hybrid/transfer.jsonl) fixtures with `--fast --npu-layers --final-only`.

For the short core example the [extra NPU layers](results/hybrid/timed-layers.jsonl) took a warm median of 977 ms versus 754 ms on the [existing fast path](results/hybrid/timed-base.jsonl). Each process ran six requests with the first excluded. The offload run preceded the baseline. The extra worker calls can outweigh the computation saved. Use `--fast --final-only` for latency-sensitive core decisions.

The [isolated checks](results/hybrid/kernels.jsonl) compare Hexagon with FP32 on small random tensors. Maximum relative L2 error was below 0.00075. The [isolated vision test](results/hybrid/vision.txt) uses a 70-token image embedding. Two runs measured 0.33 s and [0.27 s warm](results/hybrid/vision-repeat.txt) for Vulkan, with 19.33 s and 19.55 s for the original BF16 encoder. Cosine similarity was 0.99775 and relative L2 error was 0.06762. These calls exclude the language model. Numeric differences may affect predicted boxes.

### Concurrent experiment

[Six warm pairs](results/hybrid/overlap.jsonl) combined a text-only invoice extraction and encoding an independent image. Median time for the two jobs together was 2.191 s sequential and 1.350 s concurrent, three measurements each. In concurrent runs the worker waits overlapped for 375–453 ms. All decisions and image embeddings matched their serial controls exactly. This measures simultaneous requests to two worker processes. It cannot resolve individual device cycles. Normal media decisions depend on their own image embeddings. The CLI does not automatically schedule independent requests in parallel.

## Reproduce

```bash
export HF_HUB_OFFLINE=1
taskset -c 0-3 .venv/bin/python validate_layers.py
taskset -c 0-3 .venv/bin/python validate_vision.py
taskset -c 0-3 .venv/bin/python validate_extensions.py --gpu-vision --npu-layers
taskset -c 0-3 .venv/bin/python overlap.py
MOBIUS_PROFILE=1 ./mobius extension.json --hybrid 2>local/invoice.log
python3 hybrid_evidence.py local/invoice.log
.venv/bin/python -m unittest
```

The extension command intentionally exits nonzero when any prediction misses its expected answer. The replay tests independently check that the recorded outcomes report those failures. Keep raw driver traces local.
