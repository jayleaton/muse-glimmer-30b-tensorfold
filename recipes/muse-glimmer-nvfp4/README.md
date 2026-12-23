# Muse-Glimmer-1.5-30B-NVFP4 Recipe (`default`)

Unified `tensorfold-recipe-kit` (schema 2) recipe for
[`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
with the DFlash-2 assistant
[`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant).

| Target | Engine | Context | KV Cache | Status |
| --- | --- | ---: | --- | --- |
| 1x NVIDIA DGX Spark (`gb10x1`, `sm_121`) | `cuda` (`release-v1`) | `460,800` (450K) | 8-bit WHT-128 (`fp8_wht` default on `sm_89+`) | **VERIFIED** ([`gb10x1`](../../receipts/gb10x1/summary.json)) |
| 1x AMD Radeon AI PRO R9700 (`r9700x1`, `gfx1201`) | `hip` (`release-v1`) | `460,800` (450K) | 8-bit WHT-128 (`i8_wht` shared page pool) | **VERIFIED** ([`r9700x1`](../../receipts/r9700x1/summary.json)) |

## Results

Generated strictly from verified kit receipts (`recipe results receipts/*/gate*.json receipts/*/soak*.json --write recipes/muse-glimmer-nvfp4/README.md`):

<!-- recipe:results:start -->
### Gates and soak

| Machine / SKU | Power | Topology | TP/PP | Target | Kind | Verdict | Summary | Receipt |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| 1x NVIDIA GB10 | - | single | TP=1 PP=1 | `default` | gate | PASS | 9/9 passed | [gate-default.json](../../receipts/gb10x1/gate-default.json) |
| 1x NVIDIA GB10 | - | single | TP=1 PP=1 | `default` | soak | STABLE | STABLE: 7 probes, 489 requests; probe hashes constant; failed requests 0 | [soak.json](../../receipts/gb10x1/soak.json) |
| 2x AMD Radeon AI PRO R9700 + AMD Radeon Graphics | 300 W | pcie | TP=1 PP=1 | `default` | gate | FAIL | 8/9 passed (failed: hashes) | [gate.json](../../receipts/r9700x1/gate.json) |
| 2x AMD Radeon AI PRO R9700 + AMD Radeon Graphics | 300 W | pcie | TP=1 PP=1 | `default` | soak | STABLE | STABLE: 3 probes, 218 requests; probe hashes constant; failed requests 0 | [soak.json](../../receipts/r9700x1/soak.json) |
<!-- recipe:results:end -->

## Quickstart

Pin `tensorfold-recipe-kit` at `78c01df0ec660a4908b82c3f658a44ddd8cc770b`, then build and serve `default`:

```sh
# 1x DGX Spark (CUDA sm_121)
recipe prepare --recipe recipes/muse-glimmer-nvfp4 --engine cuda engine-cuda
recipe serve default engine-cuda /path/to/Muse-Glimmer-1.5-30B-NVFP4 --hardware gb10x1

# 1x AMD Radeon AI PRO R9700 (HIP gfx1201)
recipe prepare --recipe recipes/muse-glimmer-nvfp4 --engine hip engine-hip
recipe serve default engine-hip /path/to/Muse-Glimmer-1.5-30B-NVFP4 --hardware r9700x1
```

## Validation

```sh
recipe check recipes/muse-glimmer-nvfp4
recipe gate --recipe recipes/muse-glimmer-nvfp4 --url http://127.0.0.1:8080
recipe betterbench --recipe recipes/muse-glimmer-nvfp4 --hardware gb10x1 default engine-cuda /path/to/Muse-Glimmer-1.5-30B-NVFP4
recipe soak --recipe recipes/muse-glimmer-nvfp4 --hardware gb10x1 default engine-cuda /path/to/Muse-Glimmer-1.5-30B-NVFP4
```
