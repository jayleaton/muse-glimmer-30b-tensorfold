<p align="center">
  <a href="https://x.com/jayleaton"><img src="https://img.shields.io/badge/Follow-%40jayleaton-000000?logo=x&logoColor=white" alt="Follow @jayleaton"></a>
  <a href="https://buymeacoffee.com/jayleaton"><img src="https://img.shields.io/badge/Buy_Me_a_Coffee-Support-FFDD00?logo=buymeacoffee&logoColor=black" alt="Buy Me a Coffee: Support"></a>
</p>

Follow me on X for more updates: https://x.com/jayleaton  
Support my work here: https://buymeacoffee.com/jayleaton

# Muse-Glimmer-1.5-30B-NVFP4 on TensorFold (DGX Spark + AMD R9700)

Self-contained, reproducible recipe for serving Meta's dense 30B multimodal model
[`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
with its paired DFlash-2 assistant
[`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
on [TensorFold](https://github.com/ashhart/TensorFold) — from a single `release-v1` engine tree and a single
one-command launcher across both NVIDIA CUDA and AMD ROCm/HIP:

- **450K (`460,800`-token) context window** (`--context 460800 --parallel 16`) with **8-bit WHT-128 global NoPE KV cache** (`fp8_wht` default on CUDA `sm_89+`; `i8_wht` shared page pool on HIP `gfx1201`)
- **100% bit-exact DFlash-2 speculative decoding** (`drafted == plain` and `x16 == solo` verified on both GPUs)
- **Native vision tower** (`--vision`, up to 4,096 visual tokens per image)
- **NVMe prompt-cache offload & cold-restart restore** (`9.42x` speedup at `106K` on Spark; `8.20x` on R9700)
- **Structured output & tool calling** (`response_format` JSON schema + required/named tool calls via `xgrammar v0.2.8` / `libtfgrammar.so`) and **thinking-off recipient replies** (`chat_template_kwargs`)

### Headline Numbers (`release-v1`)

| Target | Single-Stream Decode (`x1`, Code / Chat) | Concurrent Aggregate (`x16`, Code / Chat) | Cold Prefill (`4K` / `32K` / `106K` / `450K–460K`) | NVMe Restore | Quality (`228` Suite) | Receipts |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| **1x NVIDIA DGX Spark** (`gb10x1`, CUDA `sm_121`, 128 GB unified) | **`72.2`** / **`43.5 tok/s`** | **`757.8`** / **`508.2 tok/s`** greedy (`464.3` / `427.2` sampled) | `2,661` / `2,466` / `2,102` / `1,363 tok/s` (`450K`) | **`9.42x`** (`106K`) | `211/228` (**`92.54%`**) | [`receipts/gb10x1/`](receipts/gb10x1/) |
| **1x AMD Radeon AI PRO R9700** (`r9700x1`, HIP `gfx1201`, 32 GB) | **`177.8`** / **`105.1 tok/s`** | **`828.2`** / **`564.4 tok/s`** (`1,057.5` / `544.4` steady) | `1,980` / `2,208` / `2,003` / `1,346 tok/s` (`460K`) | **`8.20x`** (`7.6K`) | `208/228` (**`91.2%`**) | [`receipts/r9700x1/`](receipts/r9700x1/) |

## Quick Start (One Command)

```bash
git clone https://github.com/jayleaton/muse-glimmer-30b-tensorfold.git
cd muse-glimmer-30b-tensorfold
./run.sh start
```

`./run.sh start` auto-detects NVIDIA CUDA (`spark`) or AMD ROCm/HIP (`r9700`), downloads and SHA-256-verifies both
Hugging Face repositories into `$HOME/models`, clones and patches TensorFold to the verified `release-v1` tree
(`0eea3aedaccf`) in `$HOME/src/tensorfold-muse-glimmer`, compiles `tensorfold-native` + `libtfgrammar.so`, starts the
OpenAI-compatible server on `http://127.0.0.1:8080/v1`, and waits until `/health` / `/v1/models` is ready.

> **Prerequisites (Linux):** Zig `0.17.0` (`./setup.sh` prints the exact install snippet if missing), CUDA Toolkit
> (`nvcc`) for DGX Spark / NVIDIA GPUs **or** ROCm HIP SDK (`hipcc`) for Radeon AI PRO R9700, Hugging Face CLI
> (`pip install -U 'huggingface_hub[cli]'`), `git`, `curl`, and `python3`.

### Managing the Server & Manual Steps

```bash
./run.sh check                     # verify GPU, Zig, nvcc/hipcc, hf CLI, weights, and binary
./run.sh status                    # check PID, target, and /v1/models health
./run.sh logs -f                   # stream server logs
./run.sh stop                      # cleanly stop the server

# Force a specific target or run in the foreground
./run.sh start --target spark
./run.sh start --target r9700 --foreground

# Or run the individual stages manually
./fetch.sh "$HOME/models"                           # download & SHA-256 verify weights + DFlash-2 assistant
./setup.sh --target auto "$HOME/src/tensorfold-muse-glimmer"  # clone, apply 146 patches, build engine + xgrammar
```

Set `XGRAMMAR=none` when running `./setup.sh` or `./run.sh start` if you want to skip building `libtfgrammar.so`.
Override `PORT`, `HOST`, `MODELS_DIR`, `ENGINE_DIR`, `GPU`, `NVCC`, or `HIPCC` via environment variables (run
`./run.sh --help`, `./setup.sh --help`, or `./fetch.sh --help` for all options).

### Smoke Tests (Thinking-Off Chat & Structured JSON Output)

```bash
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

# Structured JSON output (grammar-constrained via libtfgrammar.so)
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

Both targets build from the exact same pinned `release-v1` TensorFold engine tree: upstream base
`c7c270d1652f30851310bdcef40ce1abda8afd3b` + 146 linear patches in
[`recipes/muse-glimmer-nvfp4/patches/`](recipes/muse-glimmer-nvfp4/patches/README.md) -> verified tree
`0eea3aedaccf9455678222b5c932bb77f5c40354`.

| Subsystem | 1x DGX Spark (`gb10x1`, CUDA `sm_121`) | 1x Radeon AI PRO R9700 (`r9700x1`, HIP `gfx1201`) |
| --- | --- | --- |
| Linear & prompt math | Two-term W4A4 FFN (`MLP4=two`, `DOWN4=two`), prompt attention `q\|gate` + `o` (`ATTN4=qgo`), two-term W4A4 `lm_head`, 4,096-row prompt passes, SMEM fused norms | gfx12 NVFP4 WMMA projections, full-decoder W4A8 FP8 WMMA decode/verify, pipelined tall BF16 prompt GEMMs (512-row blocks from 4,096 rows) & SwiGLU bands |
| Global NoPE KV cache (13L) | 8-bit WHT-128 `fp8_wht` (FP8 E4M3 default on `sm_89+`) with warp-specialized prefill attention; `i8_wht` fallback on `sm_80`/`sm_86` | 8-bit WHT-128 `i8_wht` symmetric INT8 in one shared global KV page pool; INT8 prefill attention (`qk_kv_row` wave32, LDS K+V staging, overlapped PV reads) |
| Speculative decoding | DFlash-2 `x16` batching, dynamic draft pricing, one-term W4A4 drafter, BF16 MMA draft attention, `d64w` verify tiles, fused softcap argmax, CUDA graph precapture | DFlash-2 drafter with `r48`/`r64` BF16 + W4A8 FP8 WMMA kernels, BF16 WMMA draft attention, batched absorb, decode/verify/prompt HIP graph precapture |
| Prompt cache & fairness | 16 GiB RAM prompt cache + NVMe disk persistence across restarts, exact drafted tap resume, prefill decode sharing | 16 GiB pinned host RAM prompt cache (`--checkpoint-slots 64`) over NVMe disk tier (`--learn-daily-gib 300`), `--decode-share 0.25` during long fills |
| Vision & structured output | Native CUDA vision tower (`--vision`), `xgrammar v0.2.8` grammar-masked draws, thinking-off recipient replies | Native HIP vision tower (`--vision`), `xgrammar v0.2.8` grammar-masked draws, thinking-off recipient replies |

## Verified `release-v1` Benchmarks & Receipts

Automated kit gate & soak summary (`recipe results receipts/*/gate*.json receipts/*/soak*.json --check README.md`):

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

Committed `release-v1` receipt bundles:

- **1x DGX Spark (`gb10x1`)**: [`summary.json`](receipts/gb10x1/summary.json), [`build.json`](receipts/gb10x1/build.json), [`contracts.json`](receipts/gb10x1/contracts.json), [`exactness.json`](receipts/gb10x1/exactness.json), [`nvme_restore.json`](receipts/gb10x1/nvme_restore.json), [`gate-default.json`](receipts/gb10x1/gate-default.json), [`soak.json`](receipts/gb10x1/soak.json), [`prefill.json`](receipts/gb10x1/prefill.json), [`decode.json`](receipts/gb10x1/decode.json), [`quality_suite.json`](receipts/gb10x1/quality_suite.json)
- **1x Radeon AI PRO R9700 (`r9700x1`)**: [`summary.json`](receipts/r9700x1/summary.json), [`build-and-contracts.json`](receipts/r9700x1/build-and-contracts.json), [`exactness-and-nvme.json`](receipts/r9700x1/exactness-and-nvme.json), [`gate.json`](receipts/r9700x1/gate.json), [`soak.json`](receipts/r9700x1/soak.json), [`prefill-clean.json`](receipts/r9700x1/prefill-clean.json), [`decode-clean.json`](receipts/r9700x1/decode-clean.json), [`quality-suite.json`](receipts/r9700x1/quality-suite.json)

See [receipts/README.md](receipts/README.md) for receipt structure and regeneration commands,
[docs/FIELD.md](docs/FIELD.md) for public prior art, and [docs/GAP.md](docs/GAP.md) for roofline cost modeling.

## Credits

- **Ash Hart ([`ashhart`](https://github.com/ashhart))** — creator of [TensorFold](https://github.com/ashhart/TensorFold)
- **Christopher Swenor** — initial CUDA `muse_glimmer` family scaffolding in TensorFold (PR #10478, Apache-2.0)
- **Meta** — [`meta-models/Muse-Glimmer-1.5-30B-NVFP4`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) and the paired DFlash-2 assistant [`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
- **MLC AI** — [`xgrammar`](https://github.com/mlc-ai/xgrammar) (`v0.2.8`) for grammar-constrained decoding

## Links & Related Recipes

- **Engine:** [ashhart/TensorFold](https://github.com/ashhart/TensorFold)
- **Model:** [meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)
- **DFlash-2 Assistant:** [meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)
- **Other TensorFold Recipes:** [jayleaton/deepseek-v41-tensorfold-spark](https://github.com/jayleaton/deepseek-v41-tensorfold-spark) · [jayleaton/mistral5-nano-r9700-tensorfold](https://github.com/jayleaton/mistral5-nano-r9700-tensorfold) · [jayleaton/mistral5-flash-tensorfold](https://github.com/jayleaton/mistral5-flash-tensorfold)
- **Updates & Support:** [X (@jayleaton)](https://x.com/jayleaton) · [Buy Me a Coffee](https://buymeacoffee.com/jayleaton)

## Maintainer Verification (`tensorfold-recipe-kit`)

General users do **not** need `tensorfold-recipe-kit` — `./run.sh`, `./fetch.sh`, and `./setup.sh` are completely
self-contained. Maintainers with a local checkout of `tensorfold-recipe-kit` at pinned rev
`78c01df0ec660a4908b82c3f658a44ddd8cc770b` can run the full CPU validation suite, live gates, ABBA benchmarks,
BetterBench, coding acceptance (Gates A–D), and soak tests:

```bash
# CPU-only recipe validation, tests, lint, shellcheck, and public hygiene
make check KIT_DIR=/path/to/tensorfold-recipe-kit
scripts/check-public.sh --history

# Live GPU verification (gb10x1 or r9700x1)
recipe gate --recipe recipes/muse-glimmer-nvfp4 --url http://127.0.0.1:8080
recipe bench --recipe recipes/muse-glimmer-nvfp4 --hardware gb10x1 default w4a16 engine-cuda "$HOME/models/Muse-Glimmer-1.5-30B-NVFP4"
recipe betterbench --recipe recipes/muse-glimmer-nvfp4 --hardware gb10x1 default engine-cuda "$HOME/models/Muse-Glimmer-1.5-30B-NVFP4"
recipes/muse-glimmer-nvfp4/bench/run_coding_acceptance.sh
recipe soak --recipe recipes/muse-glimmer-nvfp4 --hardware gb10x1 default engine-cuda "$HOME/models/Muse-Glimmer-1.5-30B-NVFP4"
```

## Repository Layout

| Path | Contents |
| --- | --- |
| `run.sh`, `fetch.sh`, `setup.sh` | Self-contained one-command lifecycle CLI, SHA-256 weight fetcher, and CUDA/HIP patch+build script |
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
