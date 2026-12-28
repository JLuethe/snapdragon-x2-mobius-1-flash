# MOBIUS-1 Flash on Snapdragon X2

Run a local decision model on the ASUS Zenbook A16 using **Hexagon v81** or **Adreno X2-90**. Give it a document and ask several questions in one call. This experimental ARM64 Linux port supports text decisions with yes/no, choice and score outputs.

[Build and installation](SETUP.md) · [Example input](example.json) · [Hardware evidence](results/) · [Upstream model](https://huggingface.co/vllm-sr/mobius-1-flash)

## First decision

On a prepared machine with the Q8 pack, run the example twice in one session.

```bash
taskset -c 0-3 .venv/bin/python run.py htp example.json --pack q8 --repeat 2
```

Use `vk` for Adreno. The first request uploads weights. Later requests reuse them. The two questions ask whether a fix is available and which platform is affected. The Hexagon Q8 run returned **yes** with probability 0.9431 and **Linux** with probability 0.9937.

## What runs on the accelerator

The Python host uses the upstream model's tokenizer, recurrence, attention and decision readout. A separate GGML process holds 200 quantized matrices on the selected device. It performs the large attention and feed-forward projections in all 32 layers. Twelve layers run twice, so the short example executes **275 matrix products** on the device. The worker selects HTP0 or Vulkan0 directly and rejects unsupported operations.

This is hybrid inference. Embeddings, normalization, small gating projections, convolution, recurrent state, attention mixing and final probability calculation remain on the CPU. A standalone BF16 run is used only as a functional control. This project does not implement chat generation or the optional multimodal extensions.

## First Q8 results

One pass over [six synthetic requests](cases.json) on a 48 GB Zenbook A16. The 14 answers include repeats, so they provide a regression check only. Times measure the decision call and exclude imports, initialization and shutdown.

| Device | First 2 questions with upload | Same 2 in reverse order, resident | Expected labels |
|---|---:|---:|---:|
| [Hexagon v81](results/htp-q8.jsonl) | 7.61 s | 3.38 s | 14/14 |
| [Adreno Vulkan](results/vk-q8.jsonl) | 14.01 s | 7.44 s | 14/14 |

The [BF16 control](results/reference.jsonl) ran only the first request. The largest absolute probability changes on it were 0.00228 on Hexagon and 0.00187 on Adreno. A Vulkan constant-input probe initially returned 16 instead of 32. The worker now requests FP32 accumulation and the probe returns 32. See [matrix tests](SETUP.md#build-and-check) for how to check a new build.

## Reuse and attribution

The independent runner and tools use the MIT license. The worker adapts the [LLaDA resident worker](https://github.com/JLuethe/snapdragon-x2-llada-diffusion/blob/a20dd77f916a107dab2e294729d4b4e0a395001b/npu/worker.cpp). GGML, device software and upstream files retain their respective licenses. The original [Apache 2.0 license](https://huggingface.co/vllm-sr/mobius-1-flash/blob/main/LICENSE) and [NOTICE](https://huggingface.co/vllm-sr/mobius-1-flash/blob/main/NOTICE) accompany local conversions. These are repacked and quantized versions of the original model. No training was performed. No weights are stored in Git.
