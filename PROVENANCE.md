# Source provenance

Blood LLM is independent research code developed for this project. The CPU numerical routines, training loop and checkpoints, GPU host bindings and PTX numerical kernels, scripts and small generated fixture texts were created as part of this work; no external project implementation, pretrained weight, proprietary customer dataset, or vendor files are bundled. Existing independent work (microgpt-blood and llama.blood) was identified for context, not copied or claimed as ours. No novel-first claim.

Original snapshots are kept separate deliberately:
- `cpu/`: native local FP64 UTF8-file release-v2. Public wrapper removes unavailable fixed fixture modes; `demo/` holds eight original example sentences (4/2/2).
- `fixtures/cpu-1320`, `cpu-18048`, `cpu-98688`: deterministic CPU checkpoint generators and optional independent oracles. The 18k and 98k experiments have known failed numerical gates documented.
- `experiments/gpu-train-1320`: V11 scratch8, failed scratch32 and exact resume (Blood host and original PTX).
- `experiments/gpu-train-18048`: V12 forward accepted, updated-weight failed.
- `experiments/gpu-infer-98688`: V15 resident full/KV inference and independent CPU/GPU external references. `corpus.json` is the original generated bilingual fixture, reproduced in `fixtures/cpu-98688` so the independent oracle can locate it.
- `tests/corpus-trace`: separately built trace used for FP64 user-corpus numerical oracle. Not required for everyday CPU use.

No binary checkpoints or full raw logs are included: deterministic generators produce fresh output locally. Native libraries/compilers, Microsoft SDK, NVIDIA CUDA driver, and PyTorch are separately obtained dependencies under their own terms. The included official PolyForm Noncommercial 1.0.0 license text is taken from the project's pinned 1.0.0 source at https://github.com/polyformproject/polyform-licenses/blob/1.0.0/PolyForm-Noncommercial-1.0.0.md. See NOTICE for copyright and license scope. This is not an OSI open-source license.
