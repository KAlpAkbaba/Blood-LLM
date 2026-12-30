# Verified update evidence — scoped FP64 research (not a general benchmark)

All numbers below are actual project results; no raw logs/checkpoints bundled. Fixed deterministic synthetic bilingual corpus, same architecture/weights/dtype within each comparison; RTX 5060 Ti, Windows x64, Blood 0.0.26, optimized PyTorch 2.8 independent reference where specified. Distinguish cold fresh process from OS disk-cache cold. Python is not runtime for Blood. GPU host Blood, device kernels original PTX, unchanged standard driver.

## Training and held-out quality
- 10M: 10,161,920 weights, 3 layers, width640, hidden1280, 8 heads, context64, vocab259, batch2, FP64, Adam lr.005 eps1e-8, 64 original train docs. Actual GPU32 scratch vs actual GPU8+resume24 checkpoint byte-identical, SHA256 D1ADD40FC6FAC8A48A0B2831A395D347F3F04F3D449FC0D8E061AE13BDE366B5. Independently optimized one-thread PyTorch CPU 32 updates: max weight1.379218e-9, gradient1.611e-13, loss path1.719e-13, prompt logits1.641e-12, exact14 greedy IDs. Native CPU2/8 passed; native CPU32 not run due 25s cap. GPU one-off training 2.001964s; native CPU Torch32 13.623s is not matched GPU throughput benchmark. Raw81,295,360B, optimizer-inclusive checkpoint243,886,792B; explicit GPU allocations394,388,496B+48, not total device RSS.
- Independent same-init PyTorch held-out, all 32 prior frozen original synthetic documents, 1,417 next-byte targets including EOS, exact full argmax agreement. Max across every logit3.386e-10, CE difference under1e-7. These documents are held out from training but previously used in the wider research; not a newly independent population.

|Split|Targets|Initial CE|Both trained CE|Correct both|Both PPL|
|---|---:|---:|---:|---:|---:|
|Validation|359|5.689764|3.682388|43 (11.98%)|39.7412|
|Test|366|5.694440|3.692702|44 (12.02%)|40.1532|
|Challenge|357|5.683471|3.744413|47 (13.17%)|42.2842|
|Fresh named split|335|5.679569|3.623142|42 (12.54%)|37.4551|
|All|1417|5.686976|3.686672|176 (12.42%)|39.9118|

Initial0/1417, PPL295.00. Absolute accuracy is low; numerical parity, not language or chat quality. No held-out tuning. 1M FP64 GPU32 also proved byte-exact 8+24 resume and independent max weight6.928e-12 optimized Torch; five paired GPU runs, native median809.478ms vs optimized Torch1374.641ms for 32 updates (~1.70x specific workload). 98k FP64 GPU32 actual paired median374.415 vs899.622ms; not FP32 fixes. Original FP32 strict gates still fail as documented.

## 1M FP64 online CPU inference
Actual greedy, same V21 trained checkpoint; short6+12 and long48+8; one thread, ten warm samples in two reverse orders. PP prompt logits only; TTFT setup+prefill+argmax; TG after first byte. All 19,166 native full/cache prefix logits bit-identical, independent optimized Torch full/KV maximum1.066e-14, all IDs exact. 84 native tests passed including max context/reset/invalid token. A separate same-source process memory diagnostic corrects unreliable external sampling for the fast native KV process; Torch actual child peak. FP64 raw weights8,659,200B.

|Metric|Blood full|Blood KV optional|Torch full|Torch KV|
|---|---:|---:|---:|---:|
|Short PP ms|0.88|0.76|1.48|1.93|
|Short TTFT ms|0.88|0.76|1.51|2.12|
|Short TG byte-token/s|616.86|6239.99|515.36|685.88|
|Long PP ms|6.13|6.44|5.53|6.10|
|Long TTFT ms|6.13|6.45|5.56|6.27|
|Long TG byte-token/s|153.40|3799.66|170.98|680.42|
|Peak RSS B|57131008|57139200|471834624|471900160|

Native cache decode 10/10 wins both, long TTFT only3/10 and +~5.2% median; optional, not default. Cache limit payload720,896B (64 positions), not raw weights. Raw full FP64 checkpoint25,978,408B.

## 1M FP64 GPU loader
Same checkpoint, same GPU, five rotated triple warm-file-cache fresh-process trials. Eager/staged/Torch respectively: peak host RSS at ready stage184.51/134.93/890.57MB, peak private commit327.30/276.63/1587.03MB; Ready RSS132.56/133.44/864.60MB. Loader latency35.579/19.454/20.119ms; Time to Ready116.77/99.291/227.476ms; first TTFT3.298/3.461/37.329ms; warm TTFT3.182/3.170/3.557ms; warm TG285.79/300.26/346.85 byte-token/s (Torch faster). All 3367 logits native bit exact, Torch max1.066e-14, exact14 greedy. Same full raw file and CRC checked, three negative file tests rejected. Native explicit device24,126,208B+48 vs Torch allocator42,214,400B ready/44,040,192 reserved; different accounting. No model size change. File cache warm mapped IO not physical disk benchmark. Original staged loader won separate direct default gate locally but remains experimental public source.

## Rejected CPU optimization gates
1M native baseline 32-step med7.1–7.2s vs optimized Torch1.58–1.65s. V38 graph leaf reuse exact checkpoint/19166 logits/83 tests, 7141.55→6983.31ms (2.22%, below5%), no default. V40 explicit official SIMD4 84/84 and same exact checkpoint, 7199.92→7012.85ms (2.60%, below5%), fixed-ID replay short decode72.01→162.86ms and long101.50→256.28ms (severe regression), rejected. These are replay metrics, not true online TG. Original accepted CPU baseline retained. No lossless archive or quantization improvements claimed in this update.
