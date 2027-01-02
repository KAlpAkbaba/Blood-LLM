# Blood LLM

**4.53× generation throughput vs strict PyTorch 2.16 and 87.1% lower host peak RSS in separate Qwen3-0.6B FP16 tests on RTX 5060 Ti.**

Blood-native CPU + CUDA transformer training and inference. Train and run locally, with reproducible checkpoints and original model weights. No Python/PyTorch runtime dependency for the native engine.

**v1.2.0-beta.1 · Noncommercial source-available research beta.** Results are workload-specific; not production-ready. See [measurement details, versions, raw summary hashes and limitations](research/qwen/comparisons/2027-01-02-06b-six-engine.json).

## Quick start (Windows x64)

With the [documented Blood/Clang/SDK prerequisites](INSTALL.md) installed, start Developer PowerShell and run:

```powershell
.\Install.ps1
```

The tiny CPU smoke test needs no downloaded model or GPU. The portable installer verifies SHA-256, retains previous versions, and supports explicit rollback. See [installation and updates](INSTALL.md).

## Latest Qwen3-0.6B comparison (2027-01-02)

128 input + 512 greedy output, FP16, single request, same RTX 5060 Ti. Four-engine paired timings and separate rival runs; memory is a separate 512-token diagnostic. All 512 token outputs matched per recorded run. Higher generation throughput and lower memory are better.

| Engine | Generation (tok/s) | Host Peak RSS (MiB) | GPU memory Δ (MiB, sampled) |
|---|---:|---:|---:|
| Blood LLM | 246.40 | **183** | **1354** |
| llama.blood 1.0.0 (sm120 adaptation) | 264.86* | 1622 | 1686 |
| Marrow 0.3.10 | 258.44 | 1210 | 2083 |
| vLLM 0.36.0 (native greedy, optimized graph) | 258.25 | 3141 | 1810 |
| llama.cpp 1.3.0 b13865 | 251.84 | 1790 | 1437 |
| PyTorch 2.16.0 strict (separate paired runs) | 53.27 | 1413 | 1604 |

*llama.blood counts the first token in its decode timing; treat its throughput as a provisional comparison. vLLM TTFT is end-to-end, unlike Blood's internal warm TTFT. GPU Δ is device-wide sampling, not exact per-process VRAM; vLLM multi-process RSS is separately documented. The exact headline pair is Blood 241.15 vs PyTorch 53.27 tok/s; RSS 187,016 vs 1,446,884 KiB in separate runs. Blood leads on measured memory but its serial generation is behind the optimized native rivals here. [Per-round results, provenance and full available metrics](research/qwen/comparisons/2027-01-02-06b-six-engine.json).

## Earlier real-model measurements

Same GPU and workload within each row. Performance is not comparable across model sizes.

| Model / precision | Metric | Blood LLM | PyTorch strict | llama.cpp |
|---|---|---:|---:|---:|
| Qwen2.5 1.5B BF16 | Generation, tok/s | 108.78 | 65.87 | 118.89 |
| Qwen2.5 1.5B BF16 | Warm TTFT, ms | 16.93 | 17.22 | 15.92 |
| Qwen2.5 3B BF16 | Generation, tok/s | 57.27 | 43.37 | Not measured |
| Qwen2.5 3B BF16 | Warm TTFT, ms | 31.86 | 33.74 | Not measured |

All 16 paired 3B tests favored Blood in the five recorded scoped speed metrics. The 1.5B result also shows a real gap to llama.cpp. Historical Marrow 0.3.8 single-token 0.6B FP16 generation: 258.28 tok/s vs Blood 248.35; neither current nor universal ranking. Raw PP timing boundaries differ, so compare Warm TTFT for full first-rank latency. See [machine-readable results](BENCHMARKS.json) and [real-model evidence](research/qwen/BENCHMARK-EVIDENCE.md). New competitor versions and broader scale tests remain separate research.

## For developers and assistants

[Quickstart and rollback](INSTALL.md) · [Agent guide](AGENTS.md) · [llms.txt](llms.txt) · [Benchmarks](BENCHMARKS.json) · [Known limitations](LIMITATIONS.md) · [Noncommercial license](LICENSE.md)

## Previous release (historical)


**v1.1.0-alpha.2 — research software; source-available, noncommercial.**

A small transformer training and inference engine implemented independently in Blood, with a separate experimental NVIDIA user-mode CUDA path. It has real tensors, reverse-mode autodiff, SGD/Adam, causal attention, multi-head decoder layers, a byte tokenizer, native checkpoint/resume, CPU FP32/FP64, and experimental packed INT8/INT4 and resident KV cache. `cpu/` is the supported experimental local FP64 text trainer. The GPU host is Blood and device kernels are original PTX; no new kernel driver or native Blood device compiler is claimed. Python/PyTorch are external verification programs only, not engine runtime dependencies.

## First release foundations (historical)
- Windows x64 native CPU training and inference from explicit local UTF-8 input files; deterministic optimizer checkpoint/resume, file hashes and split validation.
- 98,688-parameter 2-layer, 4-head FP64 CPU transformer, 64 original bilingual training documents, 64 updates. Independent same-weight and training checks passed (final weight max 1.45e-14; 4,662 logits max 5.33e-15 and all argmax equal). Old held-out bytes: 59/366 (16.12%); not unseen fresh data and not conversational quality.
- Real GPU FP32 scratch training with 1,320 parameters, 8 updates, strict oracle check passed. Actual 32-step uninterrupted training ran but strict independent parity FAILED; resume from actual step8 to32 matches uninterrupted GPU bytes and same-state oracle. At 18,048 parameters, forward and gradient gates passed but updated-weight gate FAILED. This refers to the old FP32 snapshot; separate FP64 training is now evidenced below.
- 98,688 FP32 GPU inference, real full/KV calculations; 18,130 logits and 70 argmax/greedy sequences matched eager PyTorch on the same RTX, max absolute 3.34e-6. No generalized LLM quality or performance superiority.

## Verified update: separate FP64 scale, inference and loader research
- Actual same-config 10,161,920-parameter FP64 GPU transformer, 32 Adam updates and exact physical resume (8+24). CPU PyTorch independently retrained from identical initialization and documents; maximum final weight difference 1.38e-9, all held-out argmax IDs agree, not a general performance/quality claim. 98k and 1M FP64 GPU training also verified. Original FP32 strict failures remain failures.
- The 10M frozen 32-document evaluation: both engines 176/1,417 next-byte targets (12.42%), CE 3.686672, PPL 39.91. Starting CE 5.686976/PPL295.00. This is low absolute accuracy on small previously defined synthetic bilingual fixtures, not chat quality.
- 1M FP64 true online CPU KV is OPTIONAL: median short/long generation 6,240/3,800 byte-tokens/s vs same-engine full 617/153, optimized one-thread Torch KV686/680; all native logits bit-identical to full. Long first-token latency is still 6.45 vs 6.13 ms full (+~5.2%): no default change. Peak host RSS about57MB native vs472MB Torch including framework. This is tiny fixed-workload inference, not general LLM throughput.
- 1M FP64 GPU bounded staged checkpoint loading is locally verified: same exact file and outputs, lower peak host memory and faster readiness than eager. Raw FP64 model bytes unchanged; 1M CPU training remains ~4.4x slower than optimized Torch. Two rejected CPU optimization experiments preserved in evidence.

See [UPDATE-EVIDENCE.md](UPDATE-EVIDENCE.md) and [BUILD-LARGE.md](BUILD-LARGE.md); experimental targets do not replace the supported local text trainer. No checkpoints, binaries or raw private logs are distributed.
## 2026-12-31 experimental GPU inference research update

[V276 GPU inference snapshot](experiments/gpu-infer-10m-fp64-v276/README.md): same-weight 10.16M FP64 native Blood vs optimized PyTorch KV, true prefill 1.74--2.23x faster; short/medium/long generation paired +30.1%/+58.7%/+29.3%, 5/5, 10/10, 10/10. Peak host RSS lower; raw weights unchanged. Independent held-out token choices agree, but absolute next-byte accuracy is only 14.85% (majority baseline), not chat quality. Numerical results are not bit-identical; this is an opt-in experimental snapshot, not the default engine, not GPU Training parity. Source and aggregate evidence included. Prior tagged release remains v1.1.0-alpha.2.


## 2027-01-01 experimental pure-Blood CPU inference and training update

[V487–V502 CPU research snapshot](experiments/cpu-pure-blood-v502/README.md): no project native math library/FFI for these CPU experiments. On the same 10M FP64 fixed workloads, 512-token rolling-window generation is 295 vs 242 byte-tokens/s (+22.0% paired, 5/5), with host RSS 331 vs 747 MB. 6-token CPU prefill is ahead; 48/64 prefill (22.16/24.81 vs 11.03/14.22 ms) remains behind. The 1M 32-step pure Blood training checkpoint is bit-exact against the existing reference, final weights closely match independent PyTorch, but training is 1.041 vs 0.671 s. Independent quality still matches the low majority baseline. Source and aggregates only; upstream compiler/linker and OS dependencies remain. No change to default trainer, license, or previous tagged release.

## Quick start
See [BUILD.md](BUILD.md) for official prerequisites, native build and simple reproducible smoke, and [LIMITATIONS.md](LIMITATIONS.md) for failed gates and unsupported use. The source package contains no executables, toolchain, model checkpoints, customer data or external dataset. The small fixtures are original generated examples. See [EVIDENCE.md](EVIDENCE.md) for measured numbers and reproducible work units.

## Benchmark highlights (only the specified toy workloads)
- 98k FP64 CPU, one thread: Blood/PyTorch median 64-step train 3,037.26/835.31 ms, prefill96 5.73/6.61 ms, full decode192 143.12/82.21 ms. Blood is **slower** in training and full decode here. Actual warm peak process RAM 19.30/502.20 MiB train; 9.70/413.67 MiB inference. Framework overhead included. Five warm samples, grouped rather than interleaved.
- 98k FP32 GPU long 48-token input, 4 prefills and 4x8 fixed decode calls, 10 warm trials: Blood full 1.2188/9.7875 ms, PyTorch eager GPU 12.9604/111.8672 ms on same RTX 5060 Ti, same weights/full-prefix algorithm. This is approximately 10.63x/11.43x **on this small fixture and this eager, not optimized/compiled, reference**. No large-model, llama.cpp, language-wide or GPU training superiority. KV vs full latency ranges overlap; no meaningful KV speed claim.

License: [PolyForm Noncommercial 1.0.0](LICENSE.md). Noncommercial source-available license, not OSI open source. See [NOTICE](NOTICE). Prior work exists; no first-in-the-world claim. The engine does not incorporate those projects' implementations.

