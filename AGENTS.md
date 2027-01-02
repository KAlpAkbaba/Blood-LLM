# Repository guide

Blood LLM is a noncommercial experimental native transformer training and inference engine, implemented in Blood with original project GPU kernels and NVIDIA user-mode Driver API. Python and PyTorch are external benchmark references, not runtime dependencies.

- `Install.ps1` / `Update.ps1`: Windows x64 portable source build, manifest check, smoke test, previous-version retention and rollback. Prerequisites and exact instructions: [INSTALL.md](INSTALL.md).
- `cpu/`: native CPU trainer/inference and original small demo files.
- `experiments/` and `fixtures/`: scoped synthetic experiments. Some old gates are known to fail; see [LIMITATIONS.md](LIMITATIONS.md).
- `research/qwen/`: original Qwen inference source, fixed integer-token fixtures, independent reference and recorded evidence. Read the model-specific README before a build.
- `BENCHMARKS.json`: machine-readable measured comparisons; never conflate model/precision/workload or treat unmeasured data as a loss.
- Keep model download and training data explicit and separate from source. No model checkpoints, personal paths, credential material, vendor artifacts or customer data are required. Do not represent the project as unrestricted open source; [LICENSE.md](LICENSE.md) is PolyForm Noncommercial.
- For performance reports, record commit, exact model and precision, fixture checksums, hardware, runtime versions, warmup and repeat methodology, complete output-rank match counts, and failed gates. The first-token latency includes rank selection; raw PP measurement boundaries can differ by engine. Real-model rank alignment is not dialogue quality.
- Existing accepted code and prior release tags remain available; keep experimental changes separate until correctness and performance are verified.
Real-model binary fixtures are generated locally by [materialize_fixtures.py](research/qwen/materialize_fixtures.py) from exact user-supplied models and integer token lists; see [the fixture guide](research/qwen/README.md).
