# Real-model research fixtures

No model weights or binary model metadata are distributed. The small fixed token sequences are integer arrays in token-fixtures.json. The expected local safetensors header SHA-256 and lengths are in local-header-checks.json. The original models are external, under their own licenses.

Materialize local benchmark inputs with:
- Qwen2.5-1.5B BF16: python materialize_fixtures.py --scope qwen25-15b --model PATH_TO_ORIGINAL_SAFETENSORS
- Qwen2.5-3B BF16: python materialize_fixtures.py --scope qwen25-3b --model PATH_TO_ORIGINAL_SHARD_1 --model PATH_TO_ORIGINAL_SHARD_2
- Qwen3-0.6B: python materialize_fixtures.py --scope qwen3-06b --model PATH_TO_EXACT_FP16_CONVERTED_SAFETENSORS

The 0.6B input is the exact, non-quantized FP16 conversion used in the benchmark, not the unconverted BF16 model. The helper requires its pinned full file hash. If input hashes differ it refuses rather than substituting another model.

The helper checks all original model hashes, generates only the specified local binary fixtures from integer arrays and local model headers, verifies every expected fixture digest, and refuses mismatching pre-existing files. No downloads, no network, no weights copied. See each model's evidence and the 1.5B reproducer for build and measurement instructions.
