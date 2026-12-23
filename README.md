# Muse-Glimmer-1.5-30B-NVFP4 on TensorFold

Unified `tensorfold-recipe-kit` (schema 2) recipe repository for serving
[`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
with its paired DFlash-2 assistant
[`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
from a single `default` profile and a single `release-v1` TensorFold engine tree across two single-GPU targets:

- **1x NVIDIA DGX Spark (`gb10x1`)** — CUDA `sm_121`, 128 GB unified LPDDR5X (`engine = "cuda"`)
- **1x AMD Radeon AI PRO R9700 (`r9700x1`)** — HIP `gfx1201`, 32 GB GDDR6 (`engine = "hip"`, `[profile.default.on.r9700x1]`)

Both targets ship the exact same `default` feature contract:

- **`460,800`-token (450K) context window** (`--context 460800 --parallel 16`)
- **8-bit WHT-128 global NoPE KV cache** (`fp8_wht` FP8 E4M3 default on CUDA `sm_89+`; `i8_wht` symmetric INT8 shared page pool on HIP `gfx1201` and CUDA `sm_80`/`sm_86`)
- **DFlash-2 speculative decoding** (`--drafter meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`)
- **Native vision tower** (`--vision`, up to 4,096 visual tokens per image)
- **NVMe prompt-cache offload and restore across restarts** (`--prompt-cache-disk prompt-cache --prompt-cache-gib 16`)
- **Structured output** (`response_format` JSON schema & required/named tool calls via `xgrammar` `v0.2.8` / `libtfgrammar.so`)
- **Thinking-off & recipient-reply support** (`chat_template_kwargs`, recipient `self` messages returned as reasoning)

## Quickstart

### 1. Clone the pinned recipe kit

This repository pins `tensorfold-recipe-kit` at `78c01df0ec660a4908b82c3f658a44ddd8cc770b` (never vendored):

```sh
git clone https://github.com/jayleaton/tensorfold-recipe-kit.git ../tensorfold-recipe-kit
git -C ../tensorfold-recipe-kit checkout 78c01df0ec660a4908b82c3f658a44ddd8cc770b
export PATH="$(pwd)/../tensorfold-recipe-kit/bin:$PATH"
```

### 2. Download and verify weights

Download both Hugging Face repositories (base weights at pinned revision `10be8b0abc62ea899ac715f7d9ad29517b203604`
and the DFlash-2 assistant):

```sh
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --revision 10be8b0abc62ea899ac715f7d9ad29517b203604 \
  --local-dir ./models/Muse-Glimmer-1.5-30B-NVFP4

hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --local-dir ./models/Muse-Glimmer-1.5-30B-NVFP4-assistant

(cd ./models/Muse-Glimmer-1.5-30B-NVFP4 && sha256sum -c ../../recipes/muse-glimmer-nvfp4/config/weights.sha256)
```

### 3. Build and serve on 1x NVIDIA DGX Spark (`gb10x1`, CUDA `sm_121`)

Requires Zig (matching upstream TensorFold) and CUDA (`nvcc`; override with `NVCC=...` or `GPU=sm_121`):

```sh
recipe prepare --recipe recipes/muse-glimmer-nvfp4 --engine cuda engine-cuda
recipe serve default engine-cuda ./models/Muse-Glimmer-1.5-30B-NVFP4 --hardware gb10x1
```

### 4. Build and serve on 1x AMD Radeon AI PRO R9700 (`r9700x1`, HIP `gfx1201`)

Requires Zig and ROCm (`hipcc`; override with `HIPCC=...`, `GPU=gfx1201`, or `HIP_DEVICE_LIB=...`):

```sh
recipe prepare --recipe recipes/muse-glimmer-nvfp4 --engine hip engine-hip
recipe serve default engine-hip ./models/Muse-Glimmer-1.5-30B-NVFP4 --hardware r9700x1
```

`[profile.default.on.r9700x1]` automatically selects `engine = "hip"` and applies R9700's 32 GB deployment flags
(`--checkpoint-slots 64 --decode-share 0.25 --learn-daily-gib 300`) on top of the shared `default` profile.

### 5. Smoke test (text, thinking-off, and structured output)

```sh
# Plain chat with thinking disabled
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer",
    "messages": [{"role": "user", "content": "Explain GPU matrix multiplication in two sentences."}],
    "chat_template_kwargs": {"enable_thinking": false},
    "max_tokens": 128,
    "temperature": 0
  }'

# Structured JSON output (uses libtfgrammar.so)
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer",
    "messages": [{"role": "user", "content": "Return the first three prime numbers as JSON."}],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "primes",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {"primes": {"type": "array", "items": {"type": "integer"}}},
          "required": ["primes"],
          "additionalProperties": false
        }
      }
    },
    "max_tokens": 128,
    "temperature": 0
  }'
```

## Architecture & Kernel Summary

Muse-Glimmer-1.5-30B-NVFP4 is a dense 30B hybrid-attention multimodal model (52 layers: 39 sliding-window RoPE
layers with window 2,048 + 13 global NoPE layers; 32 Q heads, 2 KV heads, head dim 128, hidden 6,656, vocab
202,048; ModelOpt mixed group-16 NVFP4 FFN + W4A16 NVFP4 attention/embeddings/LM head, `14.914 GB` active
decode weight read per token).

Both targets build from the exact same pinned `release-v1` TensorFold engine tree:
base `c7c270d1652f30851310bdcef40ce1abda8afd3b` + 146 linear patches in
[`recipes/muse-glimmer-nvfp4/patches/`](recipes/muse-glimmer-nvfp4/patches/README.md) -> verified tree
`0eea3aedaccf9455678222b5c932bb77f5c40354`.

| Subsystem | 1x DGX Spark (`gb10x1`, CUDA `sm_121`) | 1x Radeon AI PRO R9700 (`r9700x1`, HIP `gfx1201`) |
| --- | --- | --- |
| Linear & prompt math | Two-term W4A4 FFN (`MLP4=two`, `DOWN4=two`), prompt attention `q|gate` + `o` (`ATTN4=qgo`), two-term W4A4 `lm_head`, 4,096-row prompt passes, SMEM fused norms | gfx12 NVFP4 WMMA projections, full-decoder W4A8 FP8 WMMA decode/verify, pipelined tall BF16 prompt GEMMs (512-row blocks from 4,096 rows) & SwiGLU bands |
| Global NoPE KV cache (13L) | 8-bit WHT-128 `fp8_wht` (FP8 E4M3 default on `sm_89+`) with warp-specialized prefill attention; `i8_wht` fallback on `sm_80`/`sm_86` | 8-bit WHT-128 `i8_wht` symmetric INT8 in one shared global KV page pool; INT8 prefill attention (`qk_kv_row` wave32, LDS K+V staging, overlapped PV reads) |
| Speculative decoding | DFlash-2 `x16` batching, dynamic draft pricing, one-term W4A4 drafter, BF16 MMA draft attention, `d64w` verify tiles, fused softcap argmax, CUDA graph precapture | DFlash-2 drafter with `r48`/`r64` BF16 + W4A8 FP8 WMMA kernels, BF16 WMMA draft attention, batched absorb, decode/verify/prompt HIP graph precapture |
| Prompt cache & fairness | 16 GiB RAM prompt cache + NVMe disk persistence across restarts, exact drafted tap resume, prefill decode sharing | 16 GiB pinned host RAM prompt cache (`--checkpoint-slots 64`) over NVMe disk tier (`--learn-daily-gib 300`), `--decode-share 0.25` during long fills |
| Vision & structured output | Native CUDA vision tower (`--vision`), xgrammar `v0.2.8` grammar-masked draws, thinking-off recipient replies | Native HIP vision tower (`--vision`), xgrammar `v0.2.8` grammar-masked draws, thinking-off recipient replies |

## Benchmarks (`release-v1`)

Verified `tensorfold-recipe-kit` automated tables (`recipe results receipts/*/gate*.json receipts/*/soak*.json --write README.md`; verified with `--check`):

<!-- recipe:results:start -->
### Gates and soak

| Machine / SKU | Power | Topology | TP/PP | Target | Kind | Verdict | Summary | Receipt |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| 1x NVIDIA GB10 | - | single | TP=1 PP=1 | `default` | gate | PASS | 9/9 passed | [gate-default.json](receipts/gb10x1/gate-default.json) |
| 1x NVIDIA GB10 | - | single | TP=1 PP=1 | `default` | soak | STABLE | STABLE: 7 probes, 489 requests; probe hashes constant; failed requests 0 | [soak.json](receipts/gb10x1/soak.json) |
| 2x AMD Radeon AI PRO R9700 + AMD Radeon Graphics | 300 W | pcie | TP=1 PP=1 | `default` | gate | FAIL | 8/9 passed (failed: hashes) | [gate.json](receipts/r9700x1/gate.json) |
| 2x AMD Radeon AI PRO R9700 + AMD Radeon Graphics | 300 W | pcie | TP=1 PP=1 | `default` | soak | STABLE | STABLE: 3 probes, 218 requests; probe hashes constant; failed requests 0 | [soak.json](receipts/r9700x1/soak.json) |
<!-- recipe:results:end -->

### Target Summary (`release-v1`, commit `ab77e843e7`, tree `0eea3aedaccf`)

| Target | Profile & Engine | Analytical Plain Decode Roof (`14.914 GB/tok`) | Single-Stream Drafted Decode (`x1`) | Concurrent Aggregate (`x16`) | Cold Prefill (`4K` / `32K` / `106K` / `450K–460K`) | NVMe Restore | `% of roof` | Gates, Soak & Quality | Receipts |
| --- | --- | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| `1x DGX Spark` (`gb10x1`, `sm_121`) | `default` (`cuda`, `460,800` ctx, `fp8_wht` KV, DFlash-2, vision) | `15.8 tok/s` (`236.3 GB/s` DRAM) | `72.2 tok/s` code / `43.5 tok/s` chat (`42.9` server) | `757.8 tok/s` code greedy (`464.3` sampled) / `508.2` chat greedy (`427.2` sampled) | `2,661` / `2,466` / `2,102` / `1,363 tok/s` (`450K`) | `9.42x` at `106K` (`4.96x` `32K`, `2.60x` chat) | `~80%` FP8 WHT global attn roof | `9/9` gate, `30m` soak `STABLE` (`489` req, `0` err), `211/228 (92.54%)` quality, 100% bit-exact | [`receipts/gb10x1/`](receipts/gb10x1/) ([`summary.json`](receipts/gb10x1/summary.json)) |
| `1x Radeon AI PRO R9700` (`r9700x1`, `gfx1201`) | `default` (`hip`, `460,800` ctx, `i8_wht` KV, DFlash-2, vision) | `42.7 tok/s` (`636.4 GB/s` DRAM) | `177.8 tok/s` code / `105.1 tok/s` chat | `828.2 tok/s` code (`1,057.5` steady) / `564.4` chat (`544.4` steady) | `1,980` / `2,208` / `2,003` / `1,346 tok/s` (`460K`) | `8.20x` (`7,641/7,643` tok, `269 ms`) | `99.75%` DRAM (`M=1`), `81.5%` compute (`M=256`), `80–83.5%` prefill | `8/9` gate on pre-fold hashes (`ab77e843e7` hashes now pinned for `9/9`), `10m` soak `STABLE` (`218` req, `0` err), `208/228 (91.2%)` quality, 100% bit-exact | [`receipts/r9700x1/`](receipts/r9700x1/) ([`summary.json`](receipts/r9700x1/summary.json)) |

Verification receipt bundles committed in `receipts/`:

- **1x DGX Spark (`gb10x1`)**: [`summary.json`](receipts/gb10x1/summary.json), [`build.json`](receipts/gb10x1/build.json), [`contracts.json`](receipts/gb10x1/contracts.json), [`exactness.json`](receipts/gb10x1/exactness.json), [`nvme_restore.json`](receipts/gb10x1/nvme_restore.json), [`gate-default.json`](receipts/gb10x1/gate-default.json), [`soak.json`](receipts/gb10x1/soak.json), [`prefill.json`](receipts/gb10x1/prefill.json), [`decode.json`](receipts/gb10x1/decode.json), [`quality_suite.json`](receipts/gb10x1/quality_suite.json)
- **1x Radeon AI PRO R9700 (`r9700x1`)**: [`summary.json`](receipts/r9700x1/summary.json), [`build-and-contracts.json`](receipts/r9700x1/build-and-contracts.json), [`exactness-and-nvme.json`](receipts/r9700x1/exactness-and-nvme.json), [`gate.json`](receipts/r9700x1/gate.json), [`soak.json`](receipts/r9700x1/soak.json), [`prefill-clean.json`](receipts/r9700x1/prefill-clean.json), [`decode-clean.json`](receipts/r9700x1/decode-clean.json), [`quality-suite.json`](receipts/r9700x1/quality-suite.json)

See [receipts/README.md](receipts/README.md) for the receipt layout and regeneration command,
[docs/FIELD.md](docs/FIELD.md) for public prior art, and [docs/GAP.md](docs/GAP.md) for roofline cost modeling.

## Verification & Local Checks

Run the CPU-only recipe validation, tests, lint, shellcheck, and public hygiene checks locally:

```sh
make check KIT_DIR=../tensorfold-recipe-kit
scripts/check-public.sh --history
```

Run live GPU gates, ABBA bench, BetterBench, coding acceptance (Gates A–D), and 30-minute soak:

```sh
recipe gate --recipe recipes/muse-glimmer-nvfp4 --url http://127.0.0.1:8080
recipe bench --recipe recipes/muse-glimmer-nvfp4 --hardware gb10x1 default w4a16 engine-cuda ./models/Muse-Glimmer-1.5-30B-NVFP4
recipe betterbench --recipe recipes/muse-glimmer-nvfp4 --hardware gb10x1 default engine-cuda ./models/Muse-Glimmer-1.5-30B-NVFP4
recipes/muse-glimmer-nvfp4/bench/run_coding_acceptance.sh
recipe soak --recipe recipes/muse-glimmer-nvfp4 --hardware gb10x1 default engine-cuda ./models/Muse-Glimmer-1.5-30B-NVFP4
```

## Repository Layout

| Path | Contents |
| --- | --- |
| `recipes/muse-glimmer-nvfp4/recipe.toml` | Unified schema-2 recipe manifest (`gb10x1` CUDA + `r9700x1` HIP) |
| `recipes/muse-glimmer-nvfp4/patches/` | 146 linear `release-v1` TensorFold patches (`c7c270d165` -> tree `0eea3aedaccf`) |
| `recipes/muse-glimmer-nvfp4/gates/` | Conformance profile, deterministic token hashes, and vision test fixture |
| `recipes/muse-glimmer-nvfp4/config/weights.sha256` | Verified SHA-256 manifest for `meta-models/Muse-Glimmer-1.5-30B-NVFP4` |
| `recipes/muse-glimmer-nvfp4/bench/` | Coding-workflow acceptance harness (Gates A–D) |
| `recipes/muse-glimmer-nvfp4/tests/` | Kit manifest, rendering, gate, and patch-series unit tests |
| `scripts/` | Public hygiene (`check-public.sh`) and credential (`check_secrets.py`) scanners |
| `tests/` | Top-level repository, legal, hygiene, and mock-kit test suite |
| `receipts/` | Verified `release-v1` receipt bundles for `gb10x1` and `r9700x1` |
| `docs/` | Public field survey (`FIELD.md`) and roofline analysis (`GAP.md`) |

## Licensing

- This repository's code, manifests, patches, scripts, tests, and docs: **Apache License, Version 2.0** ([LICENSE](LICENSE)).
- Model weights (`meta-models/Muse-Glimmer-1.5-30B-NVFP4` and `-assistant`): **Apache License, Version 2.0** plus
  Meta's **Muse Glimmer Usage Policy** ([MODEL_LICENSE.md](MODEL_LICENSE.md)).
- Third-party attributions: [NOTICE](NOTICE).
