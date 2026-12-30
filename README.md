# Blood LLM

**v1.0.0-alpha.1 — research software; source-available, noncommercial.**

A small transformer training and inference engine implemented independently in Blood, with a separate experimental NVIDIA user-mode CUDA path. It has real tensors, reverse-mode autodiff, SGD/Adam, causal attention, multi-head decoder layers, a byte tokenizer, native checkpoint/resume, CPU FP32/FP64, and experimental packed INT8/INT4 and resident KV cache. `cpu/` is the supported experimental local FP64 text trainer. The GPU host is Blood and device kernels are original PTX; no new kernel driver or native Blood device compiler is claimed. Python/PyTorch are external verification programs only, not engine runtime dependencies.

## What works
- Windows x64 native CPU training and inference from explicit local UTF-8 input files; deterministic optimizer checkpoint/resume, file hashes and split validation.
- 98,688-parameter 2-layer, 4-head FP64 CPU transformer, 64 original bilingual training documents, 64 updates. Independent same-weight and training checks passed (final weight max 1.45e-14; 4,662 logits max 5.33e-15 and all argmax equal). Old held-out bytes: 59/366 (16.12%); not unseen fresh data and not conversational quality.
- Real GPU FP32 scratch training with 1,320 parameters, 8 updates, strict oracle check passed. Actual 32-step uninterrupted training ran but strict independent parity FAILED; resume from actual step8 to32 matches uninterrupted GPU bytes and same-state oracle. At 18,048 parameters, forward and gradient gates passed but updated-weight gate FAILED. No 98k GPU training shown.
- 98,688 FP32 GPU inference, real full/KV calculations; 18,130 logits and 70 argmax/greedy sequences matched eager PyTorch on the same RTX, max absolute 3.34e-6. No generalized LLM quality or performance superiority.

## Quick start
See [BUILD.md](BUILD.md) for official prerequisites, native build and simple reproducible smoke, and [LIMITATIONS.md](LIMITATIONS.md) for failed gates and unsupported use. The source package contains no executables, toolchain, model checkpoints, customer data or external dataset. The small fixtures are original generated examples. See [EVIDENCE.md](EVIDENCE.md) for measured numbers and reproducible work units.

## Benchmark highlights (only the specified toy workloads)
- 98k FP64 CPU, one thread: Blood/PyTorch median 64-step train 3,037.26/835.31 ms, prefill96 5.73/6.61 ms, full decode192 143.12/82.21 ms. Blood is **slower** in training and full decode here. Actual warm peak process RAM 19.30/502.20 MiB train; 9.70/413.67 MiB inference. Framework overhead included. Five warm samples, grouped rather than interleaved.
- 98k FP32 GPU long 48-token input, 4 prefills and 4x8 fixed decode calls, 10 warm trials: Blood full 1.2188/9.7875 ms, PyTorch eager GPU 12.9604/111.8672 ms on same RTX 5060 Ti, same weights/full-prefix algorithm. This is approximately 10.63x/11.43x **on this small fixture and this eager, not optimized/compiled, reference**. No large-model, llama.cpp, language-wide or GPU training superiority. KV vs full latency ranges overlap; no meaningful KV speed claim.

License: [PolyForm Noncommercial 1.0.0](LICENSE.md). Noncommercial source-available license, not OSI open source. See [NOTICE](NOTICE). Prior work exists; no first-in-the-world claim. The engine does not incorporate those projects' implementations.
