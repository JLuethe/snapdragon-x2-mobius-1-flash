# Preparing an X2 Linux machine

Use a 64-bit ARM Linux environment. The development target is a 48 GB ASUS Zenbook A16. Keep model files on a local filesystem with at least 30 GiB available for one conversion and the reference. Reserve more space for additional variants. The accelerator runtime requires a prepared machine with compatible drivers and GGML libraries.

## Download the prebuilt v81 pack

For **text on Hexagon**, create the Python environment below and install the accelerator dependencies. Skip the full BF16 download, reference run and local conversion. Run the following from the project root before enabling offline mode. The [6.39 GB pack](https://huggingface.co/Jpluethe/MOBIUS-1-Flash-Snapdragon-X2-HTP) uses a custom layout specific to this worker. Review the pinned Python modules in `local/bf16` before inference.

```bash
.venv/bin/python fetch.py --code-only
.venv/bin/hf download Jpluethe/MOBIUS-1-Flash-Snapdragon-X2-HTP --local-dir local/v81
root=$PWD
(cd local/v81 && sha256sum -c "$root/results/attention/v81.sha256")
./build.sh
MOBIUS_PACK=v81 ./mobius new-year.json --fast --final-only
```

Expect midnight and a score below 0.5 for the early start. The optional [hybrid path](HYBRID.md) needs additional files including upstream vision weights and extensions.

## Python and checkpoint

Run commands from the checkout. Use an isolated environment. Python 3.12, uv, curl and a C++17 compiler are required for the procedure below.

```bash
uv venv --python 3.12
uv pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt
.venv/bin/python fetch.py
export HF_HUB_OFFLINE=1
```

The downloader pins [this revision](https://huggingface.co/vllm-sr/mobius-1-flash/tree/4b60ab29d4ad62381f4af3deffca7c731031cc88) and checks the file digests before naming each file. Re-run after an interrupted download. The runner imports Python code from that snapshot, so review the files under `local/bf16` before inference. No extensions are loaded. The optional BF16 check is a short functional control.

```bash
.venv/bin/python run.py reference example.json
```

## Accelerator dependencies

The worker uses the GGML headers and shared libraries of the [ZAYA build](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion/blob/0f22313d420b0a05a65bb62c107e5d86bfdbe696/REPRODUCE.md), based on llama.cpp revision `2aefca1ff323eda6bf667344c5b63e90704ae706`. Skip the ZAYA model downloads. The default sibling directory is `../snapdragon-x2-zaya-diffusion`. Set `ZAYA_ROOT` at build and run time to override it. Both backends use this host build.

**Hexagon v81** — Follow the [ZAYA Hexagon instructions](https://github.com/JLuethe/snapdragon-x2-zaya-diffusion/blob/0f22313d420b0a05a65bb62c107e5d86bfdbe696/HEXAGON.md) for compatible firmware, SDK, DSP library, FastRPC and plugin. Build the standard plugin with `scripts/npu/plugins.sh` in ZAYA. Set `FASTRPC_LIB` to the directory containing the compatible libcdsprpc.so if the default Dory sibling build is absent. Check read/write access to /dev/fastrpc-cdsp and /dev/dri/renderD128. No proprietary runtime binaries are included.

**Adreno X2-90** — Use the Turnip Vulkan driver and a compatible [Vulkan module](https://github.com/JLuethe/snapdragon-x2-opencl-lab/blob/440a2390f175bdcfc764d5a7cffd8403b7ab5e99/vulkan-build.sh). The tested source checkout for that module was `5ceda6dfc410503d493fb303e9ddb72e0b4ef6f5`. Set `VK_MODULE` to the absolute path of libggml-vulkan.so and `VK_DRIVER_FILES` to the Turnip ICD JSON if installed elsewhere. Check the reported device name.

## Build and check

Use external power and run one workload at a time. The commands below use the same four-core host affinity as the lab checks. Adapt the CPU list to your system. Monitor temperature and available RAM. For the lab measurements we used the [X2 guard](https://github.com/JLuethe/snapdragon-x2-hexengine-lab/blob/main/scripts/guard.py) with a 75 °C stop, memory monitoring and a 600-second timeout.

```bash
./build.sh
.venv/bin/python probe.py htp
taskset -c 0-3 .venv/bin/python verify.py htp
.venv/bin/python probe.py vk
taskset -c 0-3 .venv/bin/python verify.py vk
```

Each backend can be tested independently. The probe repeats a known Q8_0 product with resident weights. The longer test uses seeded inputs, all five projection shapes and widths 16 and 65. It compares device output with FP32 multiplication after decoding exactly the same blocks. A relative L2 error of 3% or higher fails the test. This threshold catches gross execution problems and says nothing about model quality.

## Pack and run

```bash
taskset -c 0-3 .venv/bin/python pack.py q4k
(cd local/q4k && sha256sum -c SHA256SUMS)
taskset -c 0-3 .venv/bin/python run.py htp example.json --pack q4k --repeat 2
taskset -c 0-3 .venv/bin/python run.py vk example.json --pack q4k --repeat 2
```

Replace q4k throughout with mixed or q8 for another packing policy. Each pack includes host tensors and all 200 projection matrices. It uses the pinned upstream Python files under local/bf16. No BF16 projection shard is read during packed inference. The format is specific to this runner. It cannot be opened as a conventional GGUF.

Pass a single request or an array of requests. Standard output is JSON Lines, one result per request. Device diagnostics go to standard error and can include local paths or addresses. Keep raw logs private.

```bash
taskset -c 0-3 .venv/bin/python run.py reference example.json > local/reference.jsonl
taskset -c 0-3 .venv/bin/python run.py htp cases.json --pack q4k > local/test.jsonl
.venv/bin/python check.py local/reference.jsonl local/test.jsonl
```

The six synthetic cases repeat the same questions together, reversed and individually, then exercise a refund request and meeting notes. The score check uses the most probable level. The reference comparison covers only the initial two-question example. The upstream template lists questions in the state, so reordering can change probabilities even when decisions agree.

## Keep the model resident

For a long-lived local process pass `--stream` and supply one complete request per line. The worker exits at end of input. No port is opened.

```bash
python -c 'import json; print(json.dumps(json.load(open("example.json"))))' | \
  taskset -c 0-3 .venv/bin/python run.py htp --pack q8 --stream
```

If restoring an existing X2 pack under `local/<mode>`, use `fetch.py --code-only` to get the pinned upstream Python code and license files without redownloading BF16 weights. Verify the pack against the matching published checksums before use.

## Verify dispatch

Profile a single request. Use the summary script to check for one positive-cycle matrix event per projection in each layer and two events per projection in each recurrent layer. Keep the raw log private.

```bash
MOBIUS_PROFILE=1 taskset -c 0-3 .venv/bin/python run.py htp example.json --pack q4k 2>local/trace.log
python3 evidence.py local/q4k/x2.json local/trace.log
```

## Build the mixed pack from two existing packs

If both `local/q4k` and `local/q8` exist, `python3 compose.py` checks both manifests, copies the Q8_0 attention and Q4_K feed-forward blocks and writes a new `local/mixed` directory. This avoids a second quantization pass. The script refuses to replace an existing mixed directory. The direct `pack.py mixed` route only needs the original BF16 checkpoint.

## Regression checks

```bash
python3 -m unittest
python3 report.py results
python3 check.py results/reference.jsonl results/{htp,vk}-{q4k,q8,mixed}.jsonl
```

Use Bash for the brace expansion above. The report computes the sum of the two single-question timings alongside the warm paired request. The first request for every run includes loading matrices onto the device. To verify a restored pack against the independent repository record, run e.g. `(cd local/q8 && sha256sum -c ../../results/q8.sha256)` when local is a regular directory. With symlinked storage use an absolute path to the checksums.

## Device feed-forward graphs

Run `./build.sh` again after updating the worker protocol. With `--device-mlp`, each feed-forward invocation sends one input to the backend. The backend computes gate and up projections, SwiGLU and the down projection in a single graph. Three projection results no longer travel back and forth through the Python host. For the short fixture this reduces graph submissions from 275 to 187 while keeping all 275 matrix products. The graph changes intermediate precision, so compare probabilities before choosing it for a workload. Use the separate-projection path for the per-matrix profile script.

```bash
./mobius cases.json --device-mlp >local/mlp.jsonl
python3 check.py results/reference.jsonl local/mlp.jsonl
./mobius batch.json --device-mlp
```

## Mapped worker transport

Rebuild with `./build.sh` after updating. Run `./mobius example.json --device-mlp --mapped` for the experimental shared-memory path. Leave out `--mapped` to send weights and activations over the socket. Both paths use the same packs. Finish inference before replacing a pack.

The worker maps projections.bin read-only and receives each matrix offset once. The host and worker share one 24 MiB Linux memfd, large enough for 512 × 12,288 FP32 values. Commands and completion notifications still use a private socket. The worker consumes each input before writing back its output. The host copies that result out before submitting another graph. The accelerator still loads weights and transfers activations through GGML.

To reproduce the short battery comparison on an already prepared machine, keep the power source, affinity and pack constant. The tests used four new processes in mapped, socket, socket, mapped order. Each process measured the first decision call and three warm calls. File caches were left intact. Use the same thermal and memory monitoring for both modes.

```bash
./mobius example.json --device-mlp --repeat 4 --mapped > local/direct1.jsonl
./mobius example.json --device-mlp --repeat 4 > local/control1.jsonl
./mobius example.json --device-mlp --repeat 4 > local/control2.jsonl
./mobius example.json --device-mlp --repeat 4 --mapped > local/direct2.jsonl
python3 compare_transport.py local/{direct1,control1,control2,direct2}.jsonl
```

The comparison fails on a different answer, probability, token count or projection count. The reported medians cover this example only. The first decision includes weight upload and excludes Python startup and model initialization.

## FastRPC shutdown after resume

After a suspend and resume on the A16, a short HTP probe occasionally returned both correct products and then failed with SIGSEGV. A second trace showed a FastRPC listener in remote_handle_invoke_domain during process teardown. Keeping the driver mapped alone did not resolve the problem.

The dedicated HTP worker now frees its GGML buffers, context and backend, flushes diagnostics and uses C++ `std::_Exit` to skip process-wide exit handlers. This workaround applies only to normal HTP worker shutdown. Computation errors and unexpected process failures still propagate. Vulkan keeps its usual exit path. The system FastRPC library is unchanged.

On the affected machine, 25 consecutive fresh HTP probe processes completed after the workaround, with all 50 products equal to 32. A [full-model check](results/transport/post.jsonl) then matched the saved Q4_K feed-forward result exactly. This test covered a single resumed laptop. The [Adreno smoke test](results/transport/mapped-vk.jsonl) also matched its saved first request. The [six mapped Hexagon requests](results/transport/mapped-cases.jsonl) and crossover measurements preceded the final exit-only change.
