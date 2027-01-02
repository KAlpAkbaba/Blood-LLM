# Blood LLM - recorded historical evidence
 
The Marrow comparison below used its earlier grouped default (v0.3.8). Later genuine single-step, llama.cpp and two near-tie checks are in [Comparator updates](comparisons/README.md). All measurements remain scoped to their recorded conditions.

Before reproducing, see [local fixture preparation](README.md). Binary research fixtures are generated locally from user-supplied exact weights and published token ID lists, not distributed in the source archive.

## Overview
Same host GPU (RTX 5060 Ti 16 GiB), fixed original weights, no quantization. 0.6B original BF16 converted to identical FP16 for competitors; 1.5B and 3B original BF16. These differ in architecture and numerical precision, so ratios are scoped to each model. All speed comparisons refer to warm measurement, not download, build or first cold load. Lower latency is better, higher tok/s is better. PyTorch results use a strict functional reference, not vLLM or all optimized PyTorch configurations.
 
| Model and workload | Blood | Comparator | Outcome |
|---|---:|---:|---|
| Qwen3-0.6B FP16, 128+512 greedy, standard | 620.22 tok/s adaptive | Marrow 264.99 tok/s | 2.34x, 3/3 exact |
| Qwen3-0.6B FP16 TTFT | 7.236 ms adaptive | Marrow 7.90 ms | 8.4% shorter |
| Qwen3-0.6B serial | 247.62 tok/s | Marrow 264.99 tok/s | 6.56% slower |
| Qwen2.5-1.5B BF16 128+128 forced, eight heldouts | 108.893 tok/s | PyTorch 68.060 tok/s | +60.0%, 16/16 |
| 1.5B heldout PP | 16.182 ms | 15.358 ms | 5.37% slower, 4/16 |
| 1.5B heldout TTFT | 17.607 ms | 16.840 ms | 4.56% slower, 4/16 |
| 1.5B heldout P95 decode | 9.339 ms | 16.615 ms | 43.8% shorter |
| 1.5B heldout P99 decode | 9.394 ms | 18.429 ms | 49.0% shorter |
| 1.5B BF16 128+1024 forced | 107.57 tok/s | PyTorch 67.69 tok/s | +58.9%, 3/3 |
| 3B BF16 128+512 forced | 53.16 tok/s | PyTorch 41.39 tok/s | +28.4%, 3 rotations |
| 3B PP | 32.324 ms | 34.708 ms | 6.87% shorter |
| 3B TTFT | 34.364 ms | 36.724 ms | 6.43% shorter |
| 3B P95 decode | 19.732 ms | 25.513 ms | 22.7% shorter |
 
### 0.6B: independent texts, no cherry-picking
Eight heldout prompts with four rotated runs; Blood native serial, M2 and M4 exact 4,128/4,128 IDs across each mode. Marrow differs on two cohorts; no matched-speed victory for those two. Six exact cohorts, five adaptive TG wins, Spanish still loses; TTFT median advantage all six. M4 is optional, burst-delivery P95 worse than serial; Marrow P95 unavailable.
| Cohort | Adaptive TG | Marrow TG | Equal output IDs? |
|---|---:|---:|---|
| English code | 326.67 | 282.695 | yes |
| English math | 405.07 | 282.435 | yes |
| Turkish dialogue | 546.48 | 282.755 | yes |
| Turkish explanation | 303.74 | 282.645 | no |
| French explanation | 454.66 | 282.685 | yes |
| Spanish analysis | 263.07 | 282.595 | yes |
| Japanese description | 298.92 | 282.535 | no |
| Structured rare | 464.12 | 282.44 | yes |
 
### Numerical verification and quality
- 0.6B V911: all 156,342,144 FP16 values exact old/new native, all five fixtures. V916 M4 six positions: 3,646,464 FP16 logits +1,376,256 KV values exact, verified draft rejection rollback. V925 512 natural greedy IDs exact all three engines, three rounds. Prior independent PPL Blood28.0267 / Torch28.0309 / Marrow28.0163; teacher agreement Blood/Torch 510/512, actual top1 180/512 each, aggregate Marrow PPL only.
- 1.5B V923: 77,943,168 BF16 logits old/new native bit-exact. V932 extended 1152 total context: 155,734,400 BF16 values exact, 1025/1025 greedy and forced. 1024 stress continuation is repeated synthetic data, not heldout language quality. Context-window native TG108.83/109.85/105.64, Torch68.12/68.51/67.06; no fourfold cliff on this tested path. Initial cold model load measured 62.8s, warm cache about7s.
- 1.5B V938: eight independently authored texts, 1024 real targets; PPL13.25207 versus13.24250 (+0.0723% worse), teacher top1 match992/1024, actual accuracy451/1024 versus453/1024, mean KL0.00101108, max0.00664891. Not bit-exact PyTorch and no quality dominance. V940 same counts in 16 matched timings.
- 3B V863: old/new native 97,542,912 BF16 values exact and 642/642 greedy/forced IDs; independent matched ordinary 3B language quality still missing.
 
### CPU & own model separate
10M synthetic FP64 CPU Training8.066s vs9.357s, 5/5 matched, RAM674 vs1278MB; 1M GPU Training204.719ms vs695.886ms (functional Adam); 10M GPU Training comparison was blocked so no matched claim. The old synthetic byte model is not a quality chatbot. CPU PP6 and PP64 scoped accepted, PP48 and broader CPU validation pending. Different workloads cannot be mixed with Qwen numbers.
 
### Reproduction and dependencies
- 1.5B source rebuilt byte-for-byte by pinned local Blood compiler and LLVM; single-command reproduction smoke passed twice, whole eight-cohort rerun pending at time of draft. No model/checkpoint binaries or personal paths in proposed source distribution. Current project is source-available noncommercial; preserve existing PolyForm Noncommercial license and separately audit every included artifact before publishing.
- llama.cpp Qwen2.5-1.5B original BF16→GGUF all 338 tensors / 1,543,714,304 original values exactly equal (197 BF16, 141 exactly widened FP32 vectors). Existing Windows Vulkan binary is not a matched Linux CUDA competitor measurement. vLLM/BloodTorch local matched comparison not yet available. No claims of victory over these.
- Remaining gates: verified competitor Linux CUDA runner; 3B independent quality, long context/shape variety, 0.6B adaptive Spanish and outputs that differ; independent host benchmark; setup instructions; release audit. Then CPU+Training broader.


## Verified updates after the earlier draft
- V943 offline source rebuild produced the exact same executable hash twice; complete single-command reproduction from freshly rebuilt V944 repeated all eight 1.5B cohorts and expected ranks. Blood/Torch medians PP16.2253/16.4286 ms (8/16), TTFT17.7236/17.9363 ms (8/16), TG108.7948/66.8021 tok/s (16/16), P95 9.3571/17.7981 ms (16/16), P99 9.4016/20.4576 ms (16/16). Torch showed noise/outliers; retain V940 as original predeclared headline. PP/TTFT superiority remains unproven.
- V946 3B BF16 eight independent 128+128 texts using the identical verified Qwen tokenizer: actual accuracy464/1024 vs462/1024, PPL11.10378977 vs11.10252579 (difference +0.01138%); teacher top1 1004/1024, mean KL0.0009137162, max0.0075731334. Not equivalent bits or a statistical quality win.
- V952 3B eight independent 128+128 forced texts, 16 paired reverse rotations: PP30.01489/31.92130 ms (-5.97%); TTFT31.85579/33.73516 (-5.57%); TG57.26850/43.37409 (+32.03%); P95 17.69095/28.43405 (-37.78%); P99 17.76308/32.42294 (-45.21%). All five metrics win 16/16 paired, native rank counts agree with V946, not exact Torch greedy equivalence. Native explicit allocation6,219,106,056 bytes, graph observed delta2MiB; Torch allocated6,219,077,632/reserved6,226,444,288. No broad VRAM win.
- V949 3B 1152 total context proof: old/new native 1025/1025 greedy and forced, all 155,734,400 BF16 values exact, SHA a163d02489d6dc094c0c6352a8912a68bb44cf2a0818b5f0b001de695bd6e64e, original 513-vector prefix hash unchanged. V953 three 128+1024 synthetic forced runs: PP29.97256/31.78822 ms, TTFT31.70536/33.61816 ms, TG56.65479/42.14909 (+34.42%), P95 18.11083/33.34612, P99 18.20761/34.67749. All3 wins; context windows native57.188/57.433/55.922 vs Torch41.721/42.370/40.952. No 4x cliff in this tested context. Explicit native6,238,242,568 bytes + graph4MiB; Torch allocated6,238,345,216/reserved6,251,610,112. Synthetic stress is not quality proof.
- V954 actual 1.5B six-layer role sample indicates GateUp and Down dominate; approximately 8.39ms and4.19ms extrapolated to28 layers. V955 dual BF16 candidate rejected (20.59ms PP versus prior ~16.18), V958 Down async near baseline. V957 separate double-buffered GateUp pilot15.43ms, V959 three independent proofs 58,799,232 BF16 values exact and 387/387 each greedy/forced. Full new performance comparison V960 in progress; do not promote yet.
- Existing 0.6B Marrow result differs by mode: serial TG247.62 vs264.99 (-6.56%); optional adaptive 620.22 vs264.99, exact standard and 5/6 exact heldouts ahead. Marrow P95 unavailable; native adaptive burst-delivery P95 worse than serial. Separate latency metrics and independent outputs. 
- Missing competitor benchmark: pinned official llama.cpp docs describe integer prompt arrays and disabling cache reuse, but a verified equivalent Linux CUDA build is not installed. Need same BF16 original-equivalent weights, raw integer token IDs, forced-input engine lane (feed same IDs despite predictions) versus separate greedy server end-to-end lane. Do not compare server timing to engine timing. See official pinned https://github.com/ggml-org/llama.cpp/blob/f48d38cc2985ac28cab5e6414623ddaedcee496d/docs/build.md#cuda and tools/server/README.md at that revision. No external release yet, no unsupported universal or world-first claim.


## V960 accepted narrow 1.5B prefill update (eight cohorts, 16 reverse pairs)
All old/new native 2064/2064 rank IDs match; Torch agreement matches V938 expected counts. V959 58,799,232 BF16 logits bit-identical old/new, 387/387 greedy and forced. V957 double-buffered GateUp is accepted for the verified 128-token workload: old/new PP 16.22285/15.45625 ms (16/16), TTFT 17.75284/16.86060 ms (16/16); TG 108.86954/108.81085 tok/s (8/16, median effectively unchanged). Compared with strict Torch PP 15.41835 ms (6/16), TTFT 16.91441 ms (9/16), TG 66.89850 tok/s (16/16), P95 9.35430/17.94711 ms (16/16), P99 9.40358/20.59536 ms (16/16). PP and TTFT are near parity, not proven superiority. V936 remains previous reproduced reference and long-context independently tested engine; V957 raw logs and source are separate. V957 binary SHA256 f820f7e38dc01991ebc7152f9683297138fb86bb750b6892e86025542f6354c6. Not an optimized all-competitor benchmark.

 
## V965–V968 follow-up, measured after V960
- V964 and V968 rebuilt the V957 artifact from a source-only directory with the exact same executable SHA256 f820f7e38dc01991ebc7152f9683297138fb86bb750b6892e86025542f6354c6. V968 ran the documented build.py/reproduce.py commands with the existing pinned inputs; all 16 pairs passed exact native rank ID digests and the expected Torch rank counts. Med PP 15.46698/15.77964 ms (9/16); TTFT 16.90061/17.32969 (10/16); TG 109.01576/63.24476 tok/s (16/16); P95 9.35113/19.96498 and P99 9.39408/24.36728 (16/16 each). Torch has substantial variability; all outliers retained. V960 remains the predeclared paired headline; no inference of PP/TTFT dominance. Same-device clean source-directory reproduction only, not independent host or clean dependency installation.
- V965 long context diagnostic 128+1024 forced/greedy: all 1025 IDs per mode matched old native, 155,734,400 BF16 values bit-identical, SHA256 38432b31c866990108153bfc0a845bbc413c5253e79b2000ea47fed88b6bd98e, exact previous V932. V966 matching normal source executable SHA256 5866b017becb9fb7100a8b5d4ef1a4dd35109d89f1fe74ca4f71cee6e7175b25.
- V967 matched three rotated long synthetic stress runs: old/new/Torch PP 16.15034/15.41851/15.14566 ms (new 3/3 vs old, 1/3 vs Torch); TTFT 17.60660/16.83470/16.62046 (3/3 old, 1/3 Torch); TG 107.38427/107.66867/67.68509 tok/s (3/3 each); P95 9.65049/9.64227/16.50165 (2/3 old, 3/3 Torch), P99 9.71962/9.69595/18.54440 (3/3 each). Native IDs 3075/3075 exact, Torch rank agreement 3048/3075 as before. Three context windows native 108.903/109.870/105.828 vs strict Torch 68.428/68.390/66.985; no fourfold cliff at 1152 tested context. Synthetic stress is not language quality.
- No additional competitor has been measured. Marrow serial gap remains; 0.6B adaptive output divergence and streaming burst latency remain limitations. No new public publication, no independent-host claim, no broad memory or universal superiority claim.
