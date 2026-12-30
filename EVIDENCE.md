# Benchmark and evidence summary — alpha.1

Recorded experiments were on Windows x64, single CPU thread (CPU identity not asserted), RTX 5060 Ti 16GB, existing NVIDIA driver 610.88, Blood 0.0.26 native O3, PyTorch 2.8.0+cu128 reference. Original synthetic or generated text only. Raw source/fixture regeneration is included, rather than publishing full native logs or binary model weights. The figures are historical engineering receipts, not a new independent third-party replication. Only publication candidate CPU rebuild and two-step smoke were rerun at packaging.

| Test | Result | Important scope |
|---|---|---|
| CPU original 1,320→2,928→18,048 parameters | tensor/autodiff, Adam/SGD, FP32, FP64 and checkpoint proofs | tiny models, previous regression reached 74/74; not all later full regression rerun |
| CPU 98,688 FP32, 64 updates | actual checkpoint and restart byte exact, independent final weight .11203 / logit .06702 failed | strict gate retained, not released as parity |
| CPU 98,688 FP64, 64 updates | weight 1.45e-14, same-weight 4,662 logits max 5.33e-15, all argmax exact | old separately split text already viewed in FP32; no new independence |
| CPU user corpus demo 2 steps | actual checkpoint 2,369,272 bytes, exact 1+resume1, max independent gradient 2.11e-15 | native strict invalid UTF8, duplicate, context, changed hash etc rejected; test 5/100 bytes, not language quality |
| GPU FP32 1,320 scratch8 | independent final weight 1.70767e-5 and all 13 greedy IDs exact | strict gate2e-5 passed; heldout 11/35 |
| GPU FP32 1,320 scratch32 | strict final weight .00325173, gradient .00427449 FAILED | actual execution; 8+resume24 checkpoint same as uninterrupted GPU32 and independent same-state resume passed |
| GPU FP32 18,048 forward | max9.54e-7 vs independent CPU PyTorch, all19 greedy IDs exact | real GPU forward proof |
| GPU FP32 18,048 one update | gradient max5.96e-8, updated-weight max9.9167e-5 FAILED threshold2e-5 | loss/moment gates passed, not accepted training parity |
| GPU V13 own V12 optimization | prefill 4.9296→1.2406 ms (3.97x), decode36.2478→10.3516 ms (3.50x) | same 18k checkpoint, 494 logits byte identical,10 warm samples/variant; launch overhead reduction |
| GPU V14 KV | exact resident cache/full bytes, decode H2D3968→256 B | 8.5114→8.4918 ms decode; no meaningful timing gain; two serial slots |
| GPU 98,688 FP32 inference | 18,130 logits max3.34e-6 against PyTorch GPU; all70 argmax and greedy outputs match; full/KV byte identical | same actual CPU checkpoint, no 98k GPU training |

CPU 98k FP64 fixed old data: training loss3.047746/PPL21.0678, validation3.128172/48 of359, test3.120638/59 of366, challenge3.065623/55 of357. All losses/counts matched PyTorch. Exact training raw FP64 payload789,504 B, optimizer checkpoint2,369,128 B. Five warm trials and one fresh process cold per motor. Training64 ms Blood3,037.26[2226.73–3076.50] vs PyTorch835.31[777.57–869.85]; prefill96 5.7285[5.50–6.52] vs6.6089[6.33–17.76]; decode192 143.1242[138.54–159.41] vs82.2097[78.68–212.98]. Train and decode slower, prefill weak/variable. Peak actual process WS train19.30/502.20MiB, infer9.70/413.67MiB; framework runtime overhead included. Both full-prefix infer; same data, exact init, precision, updates and CPU thread. Grouped measurements, no statistical significance claims.

GPU 1320 accepted comparable scratch8 warm medians in ms (10 warm per engine): Blood CPU1.1511, PyTorch CPU12.6557, Blood GPU25.9779, PyTorch GPU75.0993; GPU launch overhead dominates this small model. Blood GPU host150.38MiB, PyTorch GPU1298–1301MiB. Explicit device buffers349,192 bytes+48 metadata; per-process total VRAM unknown under WDDM.

GPU FP32 exact 98k checkpoint on same RTX, **eager PyTorch** not compiled/optimized, both full-prefix algorithm. Two reversed orders, 10 warm/2 cold trials per engine, 4 prefills and 4x8 fixed decode calls, four prefill preparations excluded from decode timing. Milliseconds:

| Mode | short6 prefill | short6 decode | long48 prefill | long48 decode |
|---|---:|---:|---:|---:|
| Blood full |1.1330|9.0523|1.2188|9.7875|
| Blood KV |1.0964|9.0422|1.2017|9.3739|
| PyTorch eager GPU |5.7216|88.2149|12.9604|111.8672|

Long native GPU full median vs eager GPU ~10.63x and11.43x faster on this **specific small model**, with strongly separated measured ranges; KV/full ranges overlap, no KV speed claim. Actual Blood native GPU host peak156.52–156.62 MB vs Torch1,043–1,044 MB. Explicit native device2,458,624B full/2,589,696B KV vs Torch allocator34,166,272B allocated/35,651,584B reserved, scopes differ; not exact total VRAM. Raw FP32 model394,752 bytes. CPU/GPU hardware comparisons recorded separately; no claims on real LLM speed, real conversation, an optimized inference engine or long-run training superiority.

## Provenance and reproducibility
Source snapshots originally independently implemented during local research, no vendor model code or weights included. Fixture texts are original generated examples, not customer or externally downloaded content. CPU and GPU source-only snapshot dependencies are intentionally duplicated in separate packages to preserve exact accepted/failed configurations. See BUILD.md for reproducing checkpoints; executable outputs and logs are excluded. License covers only original project contributions. No raw machine-specific logs or paths in package except the documented standard Windows system CUDA library location. Files checked by local publication manifest; no public repository or release was created by the preparer.
