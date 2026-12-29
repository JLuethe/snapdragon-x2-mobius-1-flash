# MOBIUS-1 Flash on Snapdragon X2

**A Swiss Army knife for decisions on Snapdragon X2.** Möbius can score a choice, pull a value from an invoice or locate an object in a video. This experimental ARM64 Linux port runs locally on an ASUS Zenbook A16 with Hexagon v81, Adreno X2-90 and the Oryon CPU.

[Build and installation](SETUP.md) · [Graph experiments and profiling](GRAPHS.md) · [Example input](example.json) · [Hardware evidence](results/) · [Upstream model](https://huggingface.co/vllm-sr/mobius-1-flash)

[![New Year fireworks, a dragon, six extensions around a red pocketknife and a diagram of Möbius on Snapdragon X2 showing Q4_K conversion, Hexagon language processing, Adreno vision and CPU orchestration](assets/Mobius-Dragon.png)](assets/Mobius-Dragon.png)

[Open the New Year poster](assets/Mobius-Dragon.png) · [Check the claims and replay the fireworks example](POSTER.md) · [Download the v81 pack on Hugging Face](https://huggingface.co/Jpluethe/MOBIUS-1-Flash-Snapdragon-X2-HTP)

## One document, two decisions

Give Möbius “Fireworks start at midnight.” Ask when the fireworks start and whether that’s before 10 pm on the preceding evening. In the [recorded run](results/poster/fast.jsonl), midnight received **97.4%** across three choices. The second question returned a **7.7%** probability of yes, so a 50% threshold gives no. Both answers came from one 196-token request with zero generated tokens.

## Nine question types on one backbone

[TypeSafe’s Jev](https://docs.typesafe.ai/llms.txt) and [Möbius](https://huggingface.co/vllm-sr/mobius-1-flash) both document Choice, Yes/No, Score and Box. Möbius also exposes Extract, Span, Verify, Relation and Track directly. Jev can handle some of these workflows by combining its primitives with application code. TypeSafe shows how to [verify claims](https://docs.typesafe.ai/cookbooks/verify_llm_outputs) and [select a value from candidates](https://docs.typesafe.ai/cookbooks/pre_parsed_value_extraction_cookbook). This comparison covers interfaces. Only Möbius was benchmarked here.

The core handles Choice, Yes/No and Score. The six [extensions](EXTENSIONS.md) add task-specific adapters and output heads to the shared backbone.

| Extension | What it returns | [Snapdragon test](results/hybrid/extensions.jsonl) |
|---|---|---|
| Extract | A value and its source location | Passed · exact invoice number |
| Span | Labeled text with start and end positions | Passed · correct name and offsets |
| Verify | Whether a source supports a claim | Passed · supported and contradicted examples |
| Relation | A relationship between two entities, or none | Missed · chose administrative containment instead of capital |
| Box | An object’s location in an image | Passed · 0.684 intersection over union |
| Track | Object locations over time | Missed · correct direction, first-frame overlap below 0.5 |

## How Qwen became a decision model

[The MOBIUS Team](https://huggingface.co/vllm-sr/mobius-1-flash#citation) built MOBIUS-1 Flash on [Qwen3.5-9B](https://huggingface.co/vllm-sr/mobius-1-flash/blob/main/NOTICE). [Semantic Router Labs](https://huggingface.co/vllm-sr) publishes the checkpoint. The model card also describes serving it with [vLLM Semantic Router](https://vllm-sr.ai/).

The team trained Qwen’s weights further and replaced its next-token head. At the final input position of each core question, the [decision head](https://huggingface.co/vllm-sr/mobius-1-flash/blob/4b60ab29d4ad62381f4af3deffca7c731031cc88/mobius_request.py) scores the allowed answer codes and converts those scores to probabilities. Questions can share the document’s attention keys, values and recurrent memory while keeping their own tokens separate.

Each four-layer group contains three Gated DeltaNet layers and one bidirectional attention layer. The groups covering layers 5–8, 9–12 and 13–16 each run twice using the same weights. Each pass blends its input and output equally. This gives 44 layer passes from 32 distinct layers. [See the model implementation](https://huggingface.co/vllm-sr/mobius-1-flash/blob/4b60ab29d4ad62381f4af3deffca7c731031cc88/mobius_network.py).

## What ran on Snapdragon X2

The [6.39 GB text pack](https://huggingface.co/Jpluethe/MOBIUS-1-Flash-Snapdragon-X2-HTP) stores 200 projection matrices in Q4_K using native v81 tiles. A C++ worker builds graphs with llama.cpp’s GGML. In hybrid mode, Hexagon handles language projections, adapter products, attention and recurrent updates. Adreno runs all 27 vision blocks through Vulkan when media is present. The CPU handles input preparation, some math, orchestration and answer scoring.

| Test | Result on one Zenbook A16 |
|---|---|
| [Fireworks, two questions](POSTER.md) | 1.56 s first call, 851 ms warm median |
| [Separate 171-token request](HYBRID.md#laptop-measurements) | 754 ms warm median on the fast path, 977 ms with extra NPU operations |
| [Vision encoder only](results/hybrid/vision-repeat.txt) | 271 ms warm on Adreno, 19.55 s on the CPU reference for the same image |

Text medians cover five warm calls and exclude process startup and initialization. All 23 expected core labels matched in [separate text checks](HYBRID.md#laptop-measurements). These small tests measure specific requests on one laptop.

[Abdelkareem Elkhateb](https://github.com/abdelkareemkobo)’s [HexEngine DSP code](https://github.com/abdelkareemkobo/hexengine/blob/main/dsp/hex2_vm.c) inspired two [Snapdragon experiments](GRAPHS.md). The profiler measures individual operations, and the grouped projection graph reuses one input for queries, keys and values. This port implements those ideas with GGML.

## Run the hybrid runtime

Run `./mobius extension.json --hybrid` after [preparing the extensions](EXTENSIONS.md) and rebuilding with `./build.sh`. The runtime starts a second worker on Adreno for image and video encoding when needed. See [device placement, limits and measurements](HYBRID.md).

## First decision

On a [prepared machine](SETUP.md) with the Q4_K pack, run the example three times in one session. The launcher defaults to Hexagon with four host cores.

```bash
./mobius example.json --fast --repeat 3
MOBIUS_BACKEND=vk ./mobius example.json
```

**For repeated decisions, keep the worker open** with `./mobius --fast --stream` and send one JSON request per line. On battery, the same Q4_K example fell from 4.017 s to 0.877 s per warm pair with the Hexagon block graph. The layer graph with optional native v81 weights took 0.797 s per warm pair in a separate run. These are medians of ten calls each, excluding startup and initialization. See [measurements and pack conversion](ATTENTION.md).

Try `./mobius example.json --fast --final-only --repeat 6` to skip unused recurrent state transfers. On battery this brought the warm median from 794 ms to 752 ms in a separate [comparison with ten warm calls per mode](GRAPHS.md). Rebuild the worker after updating.

To compare the larger Q8 pack, use `MOBIUS_PACK=q8 ./mobius example.json` or call the Python runner directly.

```bash
taskset -c 0-3 .venv/bin/python run.py htp example.json --pack q8 --repeat 2
```

Use `vk` for Adreno. The first request uploads weights. Later requests reuse them. The two questions ask whether a fix is available and which platform is affected. The Hexagon Q8 run returned **yes** with probability 0.9431 and **Linux** with probability 0.9937.

## What runs on the accelerator

A GGML worker holds 200 quantized matrices on Hexagon or Adreno. Twelve of the 32 layers run twice, so the short example executes **275 matrix products** on the device. The worker selects HTP0 or Vulkan0 directly and rejects unsupported operations.

With `--fast`, Hexagon also runs document Flash Attention, convolution, recurrent updates, gated normalization and feed-forward operations. The [device trace](results/attention/trace.json) confirms 11 Flash Attention and 99 recurrent operations on the example. The host still handles embeddings, some normalization and gating, rotary positions, full-attention mixing for questions, loop interpolation and decision readout. The original projection path keeps attention and recurrence on the host. The BF16 control is for validation only. Use `--hybrid` for the six optional extensions, including image and video inputs.

The [Hexagon profile](results/evidence.json) confirms positive HMX cycle counts for each of the 275 expected matrix products on the Q4_K example. A [separate restore](results/restored.jsonl) loaded the Q8 pack with the pinned Python code and no original BF16 shards. Both streamed requests reproduced the original Q8 answers and probabilities.

## Which pack to use

**Start with Q4_K on Hexagon.** It has the smallest footprint and works with `--fast`. That option automatically uses the 6.39 GB v81 pack when installed. The [selective Q8 experiment](ATTENTION.md#selective-precision) is available separately.

## Original projection benchmarks

These measurements predate the new attention graphs. Q8 stayed closest to BF16 probabilities on the two-question control. The mixed build stores attention projections in Q8_0 and feed-forward projections in Q4_K. The other two use one format for all 200 accelerator matrices. Sizes include the host tensors and are decimal GB.

| Device and pack | Disk | First pair with upload | Warm pair | Warm separate calls combined | Largest probability change vs BF16 |
|---|---:|---:|---:|---:|---:|
| [Hexagon Q4_K](results/htp-q4k.jsonl) | 5.95 GB | 6.01 s | 3.34 s | 5.06 s | 0.00567 |
| [Hexagon mixed](results/htp-mixed.jsonl) | 6.99 GB | 6.38 s | 3.36 s | 5.08 s | 0.01553 |
| [Hexagon Q8](results/htp-q8.jsonl) | 9.41 GB | 7.61 s | 3.38 s | 5.09 s | 0.00228 |
| [Adreno Q4_K](results/vk-q4k.jsonl) | 5.95 GB | 11.70 s | 7.35 s | 11.07 s | 0.00660 |
| [Adreno mixed](results/vk-mixed.jsonl) | 6.99 GB | 12.67 s | 7.34 s | 11.17 s | 0.01517 |
| [Adreno Q8](results/vk-q8.jsonl) | 9.41 GB | 14.01 s | 7.44 s | 11.81 s | 0.00187 |

Each combination matched **14/14 expected labels** in one pass over [six synthetic requests](cases.json) on a 48 GB Zenbook A16. These include repeats. Treat them as regression checks. The [BF16 control](results/reference.jsonl) covered only the first request. All times measure the decision call and exclude imports, initialization and shutdown. The warm pair reverses question order. Some Q4_K testing overlapped with assembling the mixed pack, so small timing differences warrant a separate controlled benchmark.

The Vulkan constant-input probe initially returned 16 instead of 32. The worker now requests FP32 accumulation and the probe returns 32. See [matrix tests](SETUP.md#build-and-check) for how to check a new build.

## Keep feed-forward operations on the device

Run `./mobius example.json --device-mlp` to include SwiGLU in the accelerator graph. This experimental option avoids sending intermediate activation matrices to the host. The [Q4_K Hexagon run](results/htp-mlp.jsonl) matched 14/14 labels. The warm pair took 2.82 s and the two separate calls took 4.39 s combined. The [Adreno run](results/vk-mlp.jsonl) also matched 14/14 labels, with a 6.26 s warm pair. The new graph changes intermediate precision, so the default remains the individually verified projection path.

For a larger example, run `./mobius batch.json --device-mlp`. The [museum example](batch.json) asks eight questions about one notice. [Hexagon returned all eight expected answers](results/batch.jsonl) in 16.92 s including weight upload. The 612 input tokens crossed the worker's 512-row limit, so it dispatched 550 projection products. This shows how the runner splits larger inputs and does not imply a 512-token context limit.

## Reduce accelerator transfer time

Rebuild with `./build.sh` and try `./mobius example.json --device-mlp --mapped`. The worker reads compressed matrices directly from a file mapping and shares a reusable activation buffer with the host. This option requires no new model download.

[Battery comparison](results/transport/) on the Q4_K Hexagon feed-forward path, with the same two questions and four host cores. Every answer and probability matched across all 16 calls.

| Decision call | Socket median | Mapped median | Time saved |
|---|---:|---:|---:|
| First including weight upload, two samples per mode | 7.700 s | 5.998 s | 22.1% |
| Resident, six samples per mode | 4.351 s | 4.052 s | 6.9% |

The original projection benchmarks used external power. Compare the two modes within this battery test. [Reproduction instructions](SETUP.md#mapped-worker-transport) include the run order and validation command.

## Reuse and attribution

The independent runner and tools use the MIT license. The worker adapts the [LLaDA resident worker](https://github.com/JLuethe/snapdragon-x2-llada-diffusion/blob/a20dd77f916a107dab2e294729d4b4e0a395001b/npu/worker.cpp). GGML, device software and upstream files retain their respective licenses. The original [Apache 2.0 license](https://huggingface.co/vllm-sr/mobius-1-flash/blob/main/LICENSE) and [NOTICE](https://huggingface.co/vllm-sr/mobius-1-flash/blob/main/NOTICE) accompany local conversions. These are repacked and quantized versions of the original model. No training was performed. No weights are stored in Git.
