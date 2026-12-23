# Verification Receipts (`release-v1`)

This directory holds sanitized `release-v1` verification receipt bundles for the unified TensorFold
engine tree (`0eea3aedaccf9455678222b5c932bb77f5c40354`, commit `ab77e843e7`) across both shipped targets:

- [`gb10x1/`](gb10x1/) — 1x NVIDIA DGX Spark (`sm_121`, CUDA)
- [`r9700x1/`](r9700x1/) — 1x AMD Radeon AI PRO R9700 (`gfx1201`, HIP)

## `tensorfold-recipe-kit` schema-1 receipts (`recipe results`)

- `gb10x1/gate-default.json` — `recipe gate` (**9/9 PASS**, conformance, hashes, cache parity, long-context 262K/460.8K, nondeterminism 16/16, canary, MMLU-200 182/200, grounded 17/17 + 0/13 fabricated, tools 8/8)
- `gb10x1/soak.json` — `recipe soak` (**STABLE**, 30 min, 7 probes, 489 requests, 0 errors)
- `r9700x1/gate.json` — `recipe gate` (**8/9 PASS** against pre-fold `ceaef13b` hashes; deterministic `ab77e843e7` hashes recorded in `observed_hashes` and pinned in `recipes/muse-glimmer-nvfp4/gates/hashes.json` for 9/9)
- `r9700x1/soak.json` — `recipe soak` (**STABLE**, 10 min, 3 probes, 218 requests, 0 errors)

Regenerate and verify the automated results tables in both READMEs from the schema-1 kit receipts:

```sh
recipe results receipts/*/gate*.json receipts/*/soak*.json --write README.md
recipe results receipts/*/gate*.json receipts/*/soak*.json --write recipes/muse-glimmer-nvfp4/README.md
recipe results receipts/*/gate*.json receipts/*/soak*.json --check README.md
recipe results receipts/*/gate*.json receipts/*/soak*.json --check recipes/muse-glimmer-nvfp4/README.md
```

## Supplementary `release-v1` verification bundles

Each target directory also includes sanitized build, kernel contract, exactness, NVMe cold-restart restore,
clean cold prefill, decode (`x1` / `x16`), 228-item quality suite, and summary JSON receipts:

- `gb10x1/`: `summary.json`, `build.json`, `contracts.json`, `exactness.json`, `nvme_restore.json`, `prefill.json`, `decode.json`, `quality_suite.json`
- `r9700x1/`: `summary.json`, `build-and-contracts.json`, `exactness-and-nvme.json`, `prefill-clean.json`, `decode-clean.json`, `quality-suite.json`
