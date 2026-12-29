# Checking the New Year poster

[Open the artwork](assets/Mobius-Dragon.png) · [Download the v81 pack](https://huggingface.co/Jpluethe/MOBIUS-1-Flash-Snapdragon-X2-HTP) · [Device results](HYBRID.md)

The graphic shows the hybrid runtime on an ASUS Zenbook A16 with Snapdragon X2 Elite Extreme running ARM64 Linux. The device icons are illustrations. Adreno is integrated into the chip.

## The fireworks example

The [request](new-year.json) specifies that “before 10 pm” refers to the evening leading up to midnight. Both paths chose **midnight** and gave a yes score below 0.08 for the second question, which means **no** at a 0.5 threshold. The model scored both answers from 196 input tokens with zero generated tokens.

| Run | Result |
|---|---|
| [Fast text](results/poster/fast.jsonl) | 1.564 s first call, 851 ms median of the next five. All six decisions agreed. |
| [Hybrid with profiling](results/poster/hybrid.jsonl) | The document and two questions together used 99 recurrent calls and 33 full-attention calls. Text alone used zero vision graphs. |

Times exclude process startup and model initialization. The first request includes weight transfer. Profiling adds overhead. The [754 ms measurement](results/hybrid/timed-base.jsonl) used a different, 171-token document and question set. These small tests do not establish general accuracy or throughput.

## What each diagram means

* **One read, many questions.** In the [upstream network](https://huggingface.co/vllm-sr/mobius-1-flash/blob/4b60ab29d4ad62381f4af3deffca7c731031cc88/mobius_network.py), the document supplies attention keys and values plus recurrent memory. Each core question continues from that state with its own tokens. The decision head scores answers directly. Some extension requests require additional runs.
* **32 layers, 44 passes.** The [schedule](https://huggingface.co/vllm-sr/mobius-1-flash/blob/4b60ab29d4ad62381f4af3deffca7c731031cc88/decision_config.json) repeats groups 5–8, 9–12 and 13–16 using the same weights. Each lap blends its input and output equally. The extra 12 applications bring the total to 44 per branch. Each group has three Gated DeltaNet layers followed by one bidirectional full-attention layer. That gives 33 recurrent and 11 attention applications.
* **Six extensions.** [All six ran](results/hybrid/extensions.jsonl). Extract, Span, Verify and Box passed the included checks. Relation chose the wrong relationship. Track followed the motion but missed the first-frame overlap threshold.
* **Conversion.** [Quantization](pack.py) and [repacking](tile.py) turn 200 language projection matrices into Q4_K weights in native Hexagon v81 tiles. Other tensors remain separate. The [nine file checksums](results/attention/v81.sha256) matched. The port did not retrain the model.
* **Device placement.** The [C++ worker](worker.cpp) builds GGML graphs using the [pinned llama.cpp build](SETUP.md). In hybrid mode, Hexagon executes language projections, low-rank adapter products, normalization, attention and recurrent updates. The [invoice profile](results/hybrid/trace.json) records device operations. For images and video a second worker uses Vulkan on Adreno for [all 27 vision blocks](vision.py). See the [vision comparison](results/hybrid/vision-repeat.txt). The CPU handles Python orchestration, tokenization, media preparation, embeddings, text rotary transforms, scalar gates, residual updates, heads and scoring. The fast text path keeps more work on the CPU.
* **Credit.** [The MOBIUS Team](https://huggingface.co/vllm-sr/mobius-1-flash#citation) built the model on [Qwen3.5-9B](https://huggingface.co/vllm-sr/mobius-1-flash/blob/main/NOTICE). [Semantic Router Labs](https://huggingface.co/vllm-sr) publishes the model. [vLLM Semantic Router](https://vllm-sr.ai/) is the serving project. [Abdelkareem Elkhateb](https://github.com/abdelkareemkobo)’s [HexEngine](https://github.com/abdelkareemkobo/hexengine/blob/main/dsp/hex2_vm.c) inspired per-operation timing and the [grouped Q/K/V experiment](GRAPHS.md) that shares one input across projections. The port implements these ideas with GGML. Grouping is optional.

## Reproduce

After [setup](SETUP.md) and [hybrid preparation](HYBRID.md), run from the checkout. These commands keep fresh measurements separate from saved evidence.

```bash
root=$PWD
(cd local/v81 && sha256sum -c "$root/results/attention/v81.sha256")
.venv/bin/python validate_poster.py
.venv/bin/python -m unittest
mkdir -p local/poster
./mobius new-year.json --fast --final-only --repeat 6 > local/poster/fast.jsonl
MOBIUS_PROFILE=1 ./mobius new-year.json --hybrid > local/poster/hybrid.jsonl 2> local/poster/device.log
.venv/bin/python -c 'from pathlib import Path; from validate_poster import check; print(check(runs=Path("local/poster")))'
```
