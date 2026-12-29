# Six extension smoke tests

Use the [prepared ARM64 Linux runtime](SETUP.md), the pinned model files in `local/bf16` including the vision encoder, and a [native v81 pack](ATTENTION.md). The text-only pack by itself does not contain the extension weights. The additional download is about 1.11 GB. Video decoding and the synthetic video fixture need OpenCV.

```bash
.venv/bin/python fetch.py --extensions-only
uv pip install --no-deps opencv-python-headless==5.1.0.95
HF_HUB_OFFLINE=1 taskset -c 0-3 .venv/bin/python validate_extensions.py
```

For individual checks, append one or more of `extract span verify relation box track`. Use `--pack q4k` for the conventional Q4_K pack. The test outputs JSON Lines, returning a nonzero status on errors or failed expectations. The [accelerated runtime](HYBRID.md) is available with `./mobius extension.json --hybrid`. To test it here add `--gpu-vision --npu-layers` to the validation command.

## Original test path without acceleration flags

The pinned model attaches its low-rank adapters to individual projections. The test uses the fused recurrent branch and keeps the upstream projection calls so the adapters run. The original core-only fused graphs skip adapter updates. The new extension graph includes each low-rank update. Hexagon runs the large base projections, document Flash Attention, convolution and recurrence. The CPU runs the adapter factors, extension readouts, question attention and original vision encoder. The media checks measure hybrid execution. They do not establish accelerator support for the vision encoder.

## What counts as a pass

| Extension | Expected result |
|---|---|
| Extract | Locate the exact invoice number ZX-4821 with presence probability at least 0.5. |
| Span | Mark Alice Carter as a person. |
| Verify | Accept Paris as the location in the evidence and reject the conflicting Madrid claim. |
| Relation | Identify Paris as the capital of France in the correct direction. |
| Box | Locate a red rectangle with intersection over union of at least 0.5. |
| Track | Report at least two moments, move right, and meet both visibility and intersection over union thresholds of 0.5 at each sample. |

Every check also requires at least one projection product on HTP. Timings cover individual decision calls, including any first-use weight uploads. The synthetic examples check basic functionality only. They cannot establish accuracy on real documents or video.

## Observed results on the Zenbook A16

All six extensions produced structured answers using the v81 pack. Four met their complete criteria across these seven cases. The test script reports failure for wrong answers even when the hardware executed successfully. The [captured results](results/extensions.jsonl) include those misses.

| Extension | v81 result | Decision time |
|---|---|---:|
| Extract | Exact invoice number | 2.45 s |
| Span | Correct name and offsets | 1.32 s |
| Verify | Supported claim scored 0.998 and contradiction scored 0.002 | 4.34 s and 2.30 s |
| Relation | Chose administrative containment instead of capital of | 9.17 s |
| Box | Intersection over union of 0.687 | 89.53 s |
| Track | Correct direction, with overlaps of 0.271 and 0.508 | 46.00 s |

The Q8 repeats also chose administrative containment and failed the Track overlap test. The Q8 Track monitoring wrapper terminated early, but the model process completed and wrote the full answer and device counts. This comparison alone cannot attribute the error to the upstream model or to the port. These runs used separate processes for Verify and Box together, Extract through Relation together, and Track alone. The laptop was on battery with four host cores. Times include CPU work such as video decoding during the request and vision encoding. There was no repeated warm benchmark.
