# Reproduce GPU: Qwen2.5-1.5B BF16, async GateUp (V957)
This is a fixed research benchmark, not a general-purpose installer. It requires existing verified Linux x86_64 Blood v0.0.26 archive, audited LLVM/Clang/LLD packages, pinned container image, audited PyTorch 2.8.0 CUDA 12.8 site-packages, NVIDIA driver and original Qwen2.5-1.5B BF16 model. No weights, binaries or vendor artifacts included. The dependency manifest is in the enclosing evidence package. Run with Python 3.11+ and Docker, NVIDIA GPU support configured; allow the existing host resource guards. No downloads or persistent OS changes are performed by these scripts.
 
## Prepare the local model-specific fixtures (offline)

From this directory, run:

    python ../../materialize_fixtures.py --scope qwen25-15b --model PATH_TO_ORIGINAL_SAFETENSORS

This verifies the exact model SHA-256, generates only small token inputs and extracts the matching safetensors header locally. No model weights are included or copied. Generated binary fixtures are not distributed in the source release.

## Rebuild (offline)
python build.py --blood-archive PATH_TO_VERIFIED_BLOOD_TAR --llvm-debs PATH_TO_VERIFIED_LLVM_DEB_DIRECTORY --output NEW_BUILD_DIRECTORY
 
## Reproduce one case (offline)
python reproduce.py --model PATH_TO_ORIGINAL_SAFETENSORS --binary PATH_TO_NEW_BUILD/model-linux --torch PATH_TO_PINNED_TORCH_SITE_PACKAGES --output NEW_OUTPUT_DIRECTORY --case en-code
 
Omit --case for eight independent texts, 16 paired rotations. Add --validate-only to check model, binary, fixtures before GPU execution. A fixed SHA256 of native IDs per cohort is checked, plus the expected count of rank agreement with strict PyTorch. Raw logs are retained and warmup is excluded. Native and Torch use identical 128 input and 128 forced continuation IDs; forced throughput is not greedy server throughput.
 
V960 measured native PP 15.4563 ms vs strict PyTorch 15.4184 (6/16); TTFT 16.8606 vs16.9144 (9/16); TG 108.8108 vs66.8985 tok/s (16/16); P95 9.3543 vs17.9471ms (16/16); P99 9.4036 vs20.5954ms (16/16). PP and TTFT near parity, not established superiority. Independent-host reproduction is outstanding; no general memory, quality or all-competitor claim.
