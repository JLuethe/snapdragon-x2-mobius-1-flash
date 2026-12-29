# MOBIUS-1 Flash on Snapdragon X2

Run a local decision model on the ASUS Zenbook A16 using **Hexagon v81** or **Adreno X2-90**. Give it a document and ask several questions in one call. This experimental ARM64 Linux port supports text decisions with yes/no, choice and score outputs.

[Build and installation](SETUP.md) · [Example input](example.json) · [Hardware evidence](results/) · [Upstream model](https://huggingface.co/vllm-sr/mobius-1-flash)

## First decision

On a [prepared machine](SETUP.md) with the Q4_K pack, run the example twice in one session. The launcher defaults to Hexagon with four host cores.

```bash
./mobius example.json --repeat 2
MOBIUS_BACKEND=vk ./mobius example.json
```

To compare the larger Q8 pack, use `MOBIUS_PACK=q8 ./mobius example.json` or call the Python runner directly.

```bash
taskset -c 0-3 .venv/bin/python run.py htp example.json --pack q8 --repeat 2
```

Use `vk` for Adreno. The first request uploads weights. Later requests reuse them. The two questions ask whether a fix is available and which platform is affected. The Hexagon Q8 run returned **yes** with probability 0.9431 and **Linux** with probability 0.9937.

## What runs on the accelerator

The Python host uses the upstream model's tokenizer, recurrence, attention and decision readout. A separate GGML process holds 200 quantized matrices on the selected device. It performs the large attention and feed-forward projections in all 32 layers. Twelve layers run twice, so the short example executes **275 matrix products** on the device. The worker selects HTP0 or Vulkan0 directly and rejects unsupported operations.

This is hybrid inference. Embeddings, normalization, small gating projections, convolution, recurrent state, attention mixing and final probability calculation remain on the CPU. A standalone BF16 run is used only as a functional control. This project does not implement chat generation or the optional multimodal extensions.

The [Hexagon profile](results/evidence.json) confirms positive HMX cycle counts for each of the 275 expected matrix products on the Q4_K example. A [separate restore](results/restored.jsonl) loaded the Q8 pack with the pinned Python code and no original BF16 shards. Both streamed requests reproduced the original Q8 answers and probabilities.

## Which pack to use

**Start with Q4_K on Hexagon.** It has the smallest footprint and the shortest first call in this test. Q8 stayed closest to BF16 probabilities on the two-question control. The mixed build stores attention projections in Q8_0 and feed-forward projections in Q4_K. The other two use one format for all 200 accelerator matrices. Sizes include the host tensors and are decimal GB.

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

The earlier tables used external power. Compare the two modes within this battery test. [Reproduction instructions](SETUP.md#mapped-worker-transport) include the run order and validation command.

## Reuse and attribution

The independent runner and tools use the MIT license. The worker adapts the [LLaDA resident worker](https://github.com/JLuethe/snapdragon-x2-llada-diffusion/blob/a20dd77f916a107dab2e294729d4b4e0a395001b/npu/worker.cpp). GGML, device software and upstream files retain their respective licenses. The original [Apache 2.0 license](https://huggingface.co/vllm-sr/mobius-1-flash/blob/main/LICENSE) and [NOTICE](https://huggingface.co/vllm-sr/mobius-1-flash/blob/main/NOTICE) accompany local conversions. These are repacked and quantized versions of the original model. No training was performed. No weights are stored in Git.
