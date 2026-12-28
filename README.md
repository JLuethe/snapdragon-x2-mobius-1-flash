# MOBIUS-1 Flash on Snapdragon X2

Experimental local decision inference for the ASUS Zenbook A16 on ARM64 Linux. The first target is Hexagon v81, followed by Adreno Vulkan. The CPU provides a short correctness reference and hosts the parts of the model outside the accelerator.

This project uses the [MOBIUS-1 Flash](https://huggingface.co/vllm-sr/mobius-1-flash) decision model. One document can support multiple independent questions. It returns structured answers and probabilities.

## Bring-up

1. Verify the pinned BF16 checkpoint on a short text fixture.
2. Build custom projection packs for Snapdragon and compare Hexagon results to the reference.
3. Test the same decisions on Adreno and record changed labels, probability differences and device coverage.

Run `python3 fetch.py` with Python 3.12 and curl to download and verify the upstream core under `local/bf16`. Allow about 16 GiB for weights. No model weights are included in Git. The upstream model and its code retain their [Apache 2.0 terms](https://huggingface.co/vllm-sr/mobius-1-flash/blob/main/LICENSE).

Independent project. Hardware results pending.
