# Blood LLM — private reproducibility draft (2027-01-02)
 
This is a **fixed experimental benchmark**, not a general-purpose installer. It preserves the original Qwen2.5-1.5B BF16 weights and uses the same 128-token prompt/128 forced continuation. No model weights or executables are distributed here. The runner requires an existing verified Linux binary, a pre-existing pinned container image, and the audited PyTorch 2.8.0 CUDA 12.8 tree. Model and native binary SHA256 are checked. The only external dependencies during the native run are Linux, its standard system ABI, the NVIDIA driver/CUDA Driver API and the previously compiled Blood binary; Python/PyTorch is the separate oracle. Compilation still depends on Blood v0.0.26 and LLVM/Clang/LLD. No claim of total toolchain independence. 
 
## Reproduce one case (offline)
 
`python reproduce.py --model PATH_TO_ORIGINAL_SAFETENSORS --binary PATH_TO_VERIFIED_LINUX_BLOOD_BINARY --torch PATH_TO_PINNED_TORCH_SITE_PACKAGES --output NEW_OUTPUT_DIRECTORY --case en-code`
 
Omit --case for all eight (16 paired runs). Use --validate-only for input digest checks without running GPU work. Output must not exist; raw logs preserved, warmup excluded from median. Check GPU occupancy, RAM, CPU and disk floors before each run. Use an isolated test device; no benchmark while another resource-heavy process runs. Exact runtime binary is required. A fresh isolated same-toolchain rebuild on the test host produced the identical SHA256; different-hardware or independent peer proof is still outstanding.
 
## Current measured scope: V940
| Metric | Blood | strict functional PyTorch | Paired wins |
|---|---:|---:|---:|
| PP | 16.1817 ms | 15.3576 ms | 4/16 |
| TTFT | 17.6071 ms | 16.8397 ms | 4/16 |
| TG | 108.893 tok/s | 68.060 tok/s | 16/16 |
| P95 decode | 9.3392 ms | 16.6149 ms | 16/16 |
| P99 decode | 9.3940 ms | 18.4295 ms | 16/16 |
 
Eight independent original test texts, each with two reversed process orderings, 128/128 tokens, same weights, same GPU, same BF16 precision; output rank counts agree with separate V938 proof, **not all tokens equal to PyTorch**. PPL 13.25207 vs 13.24250 on 1024 targets; actual top1 451/1024 vs 453/1024. Teacher rank matches 992/1024. Preserve benchmark failures separately. No general speed, free generation or quality superiority claim. Explicit allocation about 3.12GB plus graph; no comparable full-process VRAM claim.
 
## Before public release
Verify reproducible source build, dependency manifest and licenses; test fresh setup on independent hardware; extend comparable competitors. llama.cpp original-equivalent GGUF confirmed all 1,543,714,304 values, but only Windows Vulkan build is available, not a matched Linux CUDA binary. No speed claim for llama.cpp; vLLM and BloodTorch not measured here. See next revision of evidence report.

## Rebuild from source (offline)

`python build.py --blood-archive PATH_TO_VERIFIED_BLOOD_TAR --llvm-debs PATH_TO_VERIFIED_LLVM_DEB_DIRECTORY --output NEW_BUILD_DIRECTORY`

Then use the output model-linux with reproduce.py; package contains source, no compiler binaries or model payloads. A fresh same-image rebuild matched the original binary SHA256 8bc5c8882eef50a6df5dce7aee5664438ec36ab59c396889f3723ca41fe3e1bc. The first smoke reproduction matched the expected 125/129 teacher rank count both rotations; native TG 108.8–109.0 tok/s. PyTorch timing varied (52.76–62.15 tok/s; PP23.71–29.57 ms). This is a reproducer check, not a replacement headline measurement. All logs are retained. No independent host result yet. 

