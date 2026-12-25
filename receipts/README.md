# Verification Receipts (`release-v2`)

This directory holds sanitized verification receipt bundles for the unified TensorFold engine tree across both
shipped targets. Most files are the `release-v2` main receipt bundle (`05f5c7163d7abebfc2f2e3addbdb4168c531fa81`,
commit `fe8ac543d3`, 151 linear patches over upstream `c7c270d1652f30851310bdcef40ce1abda8afd3b`);
`gb10x1/decode.json` and `gb10x1/prefill.json` were refreshed on 2026-12-25 for the 153-patch patched tree
(`b91545b02f468d3abbdb1f1285ef66b84e2473ac`) and carry the release-v2 main baseline and same-day main controls;
`gb10x1/summary.json` is updated to the patched tree and refreshed decode/prefill numbers while carrying the
unchanged kernel/quality highlights from `05f5c7163d7a`:

- [`gb10x1/`](gb10x1/) — 1x NVIDIA DGX Spark (`sm_121`, CUDA)
- [`r9700x1/`](r9700x1/) — 1x AMD Radeon AI PRO R9700 (`gfx1201`, HIP)

## `tensorfold-recipe-kit` schema-1 receipts (`recipe results`)

- `gb10x1/gate-default.json` — `recipe gate` (**9/9 PASS**: conformance, hashes 12/12, cache parity, long-context 262K/460.8K, nondeterminism 16/16, canary 3/3, MMLU-200 179/200, grounded 17/17 + 0/13 fabricated, tools 8/8)
- `gb10x1/soak.json` — `recipe soak` (**STABLE**, 30 min, 4 workers: **7 probes, 605 requests, 0 errors, 0 check fails**, constant probe hashes `48a8c61cc83d` / `501fa60145f9`, `cache_parity` PASS, `memory_min_gib: 9.11 GiB`, `temp_max_c: 85.0 C`)
- `r9700x1/gate.json` — `recipe gate` (**9/9 PASS**: conformance, hashes 12/12, cache parity, long-context 262K/460.8K, nondeterminism 16/16, canary 3/3, MMLU-200 181/200, grounded 17/17 + 0/13 fabricated, tools 8/8)
- `r9700x1/soak.json` — `recipe soak` (**STABLE**, 25 min, 4 workers: **6 probes, 747 requests, 0 errors, 0 check fails**, constant probe hashes `26d3f3e6c652` / `a9cc31a02596`, `cache_parity` PASS, `memory_min_gib: 1.04 GiB`, `temp_max_c: 99.0 C`)

Regenerate and verify the automated results tables in both READMEs from the schema-1 kit receipts:

```sh
recipe results receipts/*/gate*.json receipts/*/soak*.json --write README.md
recipe results receipts/*/gate*.json receipts/*/soak*.json --write recipes/muse-glimmer-nvfp4/README.md
recipe results receipts/*/gate*.json receipts/*/soak*.json --check README.md
recipe results receipts/*/gate*.json receipts/*/soak*.json --check recipes/muse-glimmer-nvfp4/README.md
```

## Supplementary `release-v2` verification bundles

Each target directory also includes sanitized build, kernel contract (Gates 1–5, 0 limit problems, 0 spills),
exactness (`drafted == plain`, `x16 == solo`, vision, structured output), NVMe cold-restart restore,
coding-workflow acceptance (`coding-acceptance.json`, Gates A–D), OpenCode/prompt-cache/vision torture
(`opencode-torture.json`, including real `opencode` CLI v1.18.31 on `gb10x1` and cold-restart NVMe restore on both),
clean cold prefill (`4K`/`32K`/`106K`/`450K–460K`), decode (`x1`/`x16`), 228-item quality suite,
and summary JSON receipts. The `gb10x1` `decode.json` and `prefill.json` bundles are the refreshed patched-tree
receipts; `r9700x1` remains the `release-v2` main bundle pending fresh R9700 hardware receipts:

- `gb10x1/`: `summary.json`, `build.json`, `contracts.json`, `exactness.json`, `nvme_restore.json`, `gate-default.json`, `soak.json`, `coding-acceptance.json`, `opencode-torture.json`, `prefill.json`, `decode.json`, `quality_suite.json`
- `r9700x1/`: `summary.json`, `build-and-contracts.json`, `exactness-and-nvme.json`, `gate.json`, `soak.json`, `coding-acceptance.json`, `opencode-torture.json`, `prefill-clean.json`, `decode-clean.json`, `quality-suite.json`
