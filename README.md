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
on [TensorFold](https://github.com/ashhart/TensorFold) — from a single `release-v3` engine tree and a single
one-command launcher across both NVIDIA CUDA and AMD ROCm/HIP:

- **450K (`460,800`-token) context window** (`--context 460800 --parallel 16`) with **8-bit WHT-128 global NoPE KV cache** (`fp8_wht` default on CUDA `sm_89+`; `i8_wht` shared page pool on HIP `gfx1201`)
- **100% bit-exact DFlash-2 speculative decoding** (`drafted == plain`, `x16 == solo`, and `bench_concurrent --alone --serial` verified on both GPUs)
- **Native vision tower** (`--vision`, up to 4,096 visual tokens per image)
- **NVMe prompt-cache offload & cold-restart restore** (`9.49x` engine TTFT speedup at `106K` on Spark; `6.44x` at `7.6K` and `11.1x` at `20K` on R9700)
- **Structured output & tool calling** (`response_format` JSON schema + required/named tool calls via `xgrammar v0.2.8` / `libtfgrammar.so`) and **thinking-off recipient replies** (`chat_template_kwargs`)

### Headline Numbers (`release-v3` vs `release-v2`)

| Target | Single-Stream Decode (`x1`, Code / Chat) | Concurrent Aggregate (`x16` Greedy / Sampled `t=0.7`, Code & Chat) | Cold Prefill (`4K` / `32K` / `106K` / `450K–460K`) | NVMe Restore (TTFT) | Gates & Quality (`228` Suite) | Receipts |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| **1x NVIDIA DGX Spark** (`gb10x1`, CUDA `sm_121`, 128 GB unified) | **`84.3`**\* / **`61.5 tok/s`** *(chat **+3.7%** vs v2 `59.3`; per-round latency `-1.8%` on both)* | **`927.1`**\* / **`742.8`** greedy (`974.8` / `716.1` steady; chat **+7.0%** vs v2 `694.2`, round gap `-5.1%`/`-4.1%`); **`722.4`** / **`563.4`** sampled (**+17.8%** / **+23.4%** vs v2) | **`3,490`** / **`3,387`** / **`2,784`** / **`1,589 tok/s`** *(v2: `3,324` / `3,279` / `2,512` / `1,542`, **+3.0% to +10.8%**)* | **`9.49x`** (`106K`) | **9/9 PASS**, `209/228` (**`91.7%`**) | [`receipts/gb10x1/`](receipts/gb10x1/) |
| **1x AMD Radeon AI PRO R9700** (`r9700x1`, HIP `gfx1201`, 32 GB) | **`203.4`** / **`127.9 tok/s`** *(code **+3.4%** vs v2 `196.8`; **+14.4%** / **+21.7%** vs v1)* | **`1,391.9`** / **`1,248.4`** greedy (`1,497.6` / `1,211.7` steady; **+2.3%** / **+8.6%** vs v2 `1,361.0` / `1,149.3`); **`1,040.0`** / **`954.0`** sampled | **`3,151`** / **`3,196`** / **`2,766`** / **`1,677 tok/s`** *(v2: `2,738` / `3,018` / `2,616` / `1,616`, **+3.8% to +15.1%**)* | **`6.44x`** (`7.6K`) / **`11.1x`** (`20K`) | **9/9 PASS**, `209/228` (**`91.7%`**) | [`receipts/r9700x1/`](receipts/r9700x1/) |

*\*Spark greedy `fibonacci-raw` note: every decode cell is strictly faster per round than `release-v2` (`x1` `79.23 -> 77.78 ms` code / `79.68 -> 78.23 ms` chat; `x16` `103.49 -> 98.25 ms` `-5.1%` code / `102.21 -> 97.97 ms` `-4.1%` chat). Greedy `fibonacci-raw` branched from v2's `48a8c61cc83d` (`8.0` tok/round) to `9304b6c5a325` (`6.4` tok/round) after M8a shared-KV reduction-order changes, while chat `x1`/`x16` and sampled `x16` (`+17.8%` code / `+23.4%` chat) all rose substantially.*

## Quick Start (One Command)

```bash
git clone https://github.com/jayleaton/muse-glimmer-30b-tensorfold.git
cd muse-glimmer-30b-tensorfold
./run.sh start
```

`./run.sh start` auto-detects NVIDIA CUDA (`spark`) or AMD ROCm/HIP (`r9700`), downloads and SHA-256-verifies both
Hugging Face repositories into `$HOME/models`, clones and patches TensorFold to the verified engine tree
(`088a80245af7`) in `$HOME/src/tensorfold-muse-glimmer`, compiles `tensorfold-native` + `libtfgrammar.so`, starts the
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
./setup.sh --target auto "$HOME/src/tensorfold-muse-glimmer"  # clone, apply 163 patches, build engine + xgrammar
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

### JSON output (`response_format`) and tools that force it

Before patch `0163` the grammar held the reply from its first token, so the model could write neither its thought nor the
header of its answer. With `response_format` it could return `{}`, leave out required fields, or run to `max_tokens`.
Patch `0163` fixes this.

If you cannot rebuild, do not force a JSON format: ask for JSON in the prompt and leave `response_format` out. In
[Hindsight](https://github.com/hindsightai/hindsight), which sends `{"type": "json_object"}` by default, set
`HINDSIGHT_API_LLM_OPENAI_COMPATIBLE_JSON_MODE=false`.

## Architecture & What's New in `release-v3`

Muse-Glimmer-1.5-30B-NVFP4 is a dense 30B hybrid-attention multimodal model (52 layers: 39 sliding-window RoPE
layers with window 2,048 + 13 global NoPE layers; 32 Q heads, 2 KV heads, head dim 128, hidden 6,656, vocab
202,048; ModelOpt mixed group-16 NVFP4 FFN + W4A16 NVFP4 attention/embeddings/LM head, `14.914 GB` active
decode weight read per token).

Both targets build from the exact same pinned TensorFold engine tree: upstream base
`c7c270d1652f30851310bdcef40ce1abda8afd3b` + 163 linear patches in
[`recipes/muse-glimmer-nvfp4/patches/`](recipes/muse-glimmer-nvfp4/patches/README.md) -> verified tree
`088a80245af774e3b8b545ac7c681112e472bb92` (`release-v3` `059f314160` + cold-start & HIP calibration consistency `0160`–`0161` + split-round HIP `xsc` stride fix `0162` + `response_format` on recipient replies `0163`).

| Subsystem | 1x DGX Spark (`gb10x1`, CUDA `sm_121`) | 1x Radeon AI PRO R9700 (`r9700x1`, HIP `gfx1201`) |
| --- | --- | --- |
| Prefill (`v3` upgrades) | 18,432-row prompt chunks, large-batch W4A4 / FP8 WHT-128 Q2 prompt attention & SwiGLU upgrades, fused QKVG prompt projection, Pair2 + Last-K fused norms | Zero-spill fused FP8 SwiGLU+quantization (`tf_mg_pre_swiglu_fp8`), FP8/INT8 W4A8 WMMA prompt GEMMs, 0-spill sliding-window attention, lazy wide ring buffer, overlapped `i8_wht` global prefill |
| Decode & `x16` (`v3` upgrades) | M8a–M8g shared-KV multi-stream decode/verify, deferred FSK/norm fusion, tree verify + FP8 WHT decode/tree segment attention, M32 DFlash-2 drafter, CUDA graph precapture | Fused QK decode/verify, M32 decode/verify WMMA (`BLK256` FP8), `verifyQ8`/`mergeQ8` fused KV-8 verification, staged snap + batched absorb, decode/verify/prompt HIP graph precapture |
| Global NoPE KV cache (13L) | 8-bit WHT-128 `fp8_wht` (FP8 E4M3 default on `sm_89+`); `i8_wht` fallback on `sm_80`/`sm_86` | 8-bit WHT-128 `i8_wht` symmetric INT8 in one shared global KV page pool |
| Prompt cache & fairness | 16 GiB RAM prompt cache + NVMe disk persistence across restarts, exact drafted tap resume, prefill decode sharing | 16 GiB pinned host RAM prompt cache (`--checkpoint-slots 64`) over NVMe disk tier (`--learn-daily-gib 300`), `--decode-share 0.25` during long fills |
| Vision & structured output | Native CUDA vision tower (`--vision`), `xgrammar v0.2.8` grammar-masked draws, thinking-off recipient replies | Native HIP vision tower (`--vision`), `xgrammar v0.2.8` grammar-masked draws, thinking-off recipient replies |
| Kernel contracts (Gates 1–5) | **137/137 PASS**, 122/122 controls red, **0 limit problems, 0 spills** | **86/86 PASS**, 49/49 controls red, **0 limit problems, 0 spills** |

## Verified `release-v3` Benchmarks & Receipts

Automated kit gate & soak summary (`recipe results receipts/*/gate*.json receipts/*/soak*.json --check README.md`):

<!-- recipe:results:start -->
### Gates and soak

| Machine / SKU | Power | Topology | TP/PP | Target | Kind | Verdict | Summary | Receipt |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| 1x NVIDIA GB10 | - | single | TP=1 PP=1 | `default` | gate | PASS | 9/9 passed | [gate-default.json](receipts/gb10x1/gate-default.json) |
| 1x NVIDIA GB10 | - | single | TP=1 PP=1 | `default` | soak | STABLE | STABLE: 7 probes, 616 requests; probe hashes constant; failed requests 0 | [soak.json](receipts/gb10x1/soak.json) |
| 2x AMD Radeon AI PRO R9700 + AMD Radeon Graphics | 300 W | pcie | TP=1 PP=1 | `default` | gate | PASS | 9/9 passed | [gate.json](receipts/r9700x1/gate.json) |
| 2x AMD Radeon AI PRO R9700 + AMD Radeon Graphics | 300 W | pcie | TP=1 PP=1 | `default` | soak | STABLE | STABLE: 7 probes, 900 requests; probe hashes constant; failed requests 0 | [soak.json](receipts/r9700x1/soak.json) |
<!-- recipe:results:end -->

### Target Summary (`release-v3`, commit `059f314160`, tree `2bad793ef6de`)

Measured before patch `0163`, which changes only the server's handling of `response_format`.

| Target | Profile & Engine | Analytical Plain Decode Roof (`14.914 GB/tok`) | Single-Stream Drafted Decode (`x1`) | Concurrent Aggregate (`x16`) | Cold Prefill (`4K` / `32K` / `106K` / `450K–460K`) | NVMe Restore | `% of roof` | Gates & Quality | Receipts |
| --- | --- | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| `1x DGX Spark` (`gb10x1`, `sm_121`) | `default` (`cuda`, `460,800` ctx, `fp8_wht` KV, DFlash-2, vision) | `15.8 tok/s` (`236.3 GB/s` DRAM) | `84.3 tok/s` code (`77.8 ms/rd`) / `61.5 tok/s` chat (`78.2 ms/rd`) | `927.1 tok/s` code greedy (`974.8` steady, `722.4` sampled) / `742.8` chat greedy (`716.1` steady, `563.4` sampled) | `3,490` / `3,387` / `2,784` / `1,589 tok/s` (`450K`) | `9.49x` TTFT at `106K` (`6.44x` `32K` raw, `5.98x` `32K` chat) | `>100%` plain roof (`5.3x` code `x1`), `~88%+` FP8 WHT prefill | **9/9 PASS** (`182/200` MMLU, `17/17` grounded, `8/8` tools, `262K`/`460.8K` LC), `209/228 (91.7%)` quality, `137/137` CUDA contracts, 100% bit-exact | [`receipts/gb10x1/`](receipts/gb10x1/) ([`summary.json`](receipts/gb10x1/summary.json)) |
| `1x Radeon AI PRO R9700` (`r9700x1`, `gfx1201`) | `default` (`hip`, `460,800` ctx, `i8_wht` KV, DFlash-2, vision) | `42.7 tok/s` (`636.4 GB/s` DRAM) | `203.4 tok/s` code / `127.9 tok/s` chat | `1,391.9 tok/s` code greedy (`1,497.6` steady, `1,040.0` sampled) / `1,248.4` chat greedy (`1,211.7` steady, `954.0` sampled) | `3,151` / `3,196` / `2,766` / `1,677 tok/s` (`460K`) | `6.44x` TTFT (`7.6K`, `226 ms`), `11.1x` (`20K`) | `>100%` plain roof (`4.8x` code `x1`), `100–107%` BF16 / `~62–72%` W4A8 prefill | **9/9 PASS** (`178/200` MMLU, `17/17` grounded, `8/8` tools, `262K`/`460.8K` LC), `209/228 (91.7%)` quality, `86/86` HIP contracts, 100% bit-exact | [`receipts/r9700x1/`](receipts/r9700x1/) ([`summary.json`](receipts/r9700x1/summary.json)) |

Committed `release-v3` receipt bundles:

- **1x DGX Spark (`gb10x1`)**: [`summary.json`](receipts/gb10x1/summary.json), [`build.json`](receipts/gb10x1/build.json), [`contracts.json`](receipts/gb10x1/contracts.json), [`exactness.json`](receipts/gb10x1/exactness.json), [`nvme_restore.json`](receipts/gb10x1/nvme_restore.json), [`gate-default.json`](receipts/gb10x1/gate-default.json), [`soak.json`](receipts/gb10x1/soak.json), [`coding-acceptance.json`](receipts/gb10x1/coding-acceptance.json), [`opencode-torture.json`](receipts/gb10x1/opencode-torture.json), [`prefill.json`](receipts/gb10x1/prefill.json), [`decode.json`](receipts/gb10x1/decode.json), [`quality_suite.json`](receipts/gb10x1/quality_suite.json), [`coldstart.json`](receipts/gb10x1/coldstart.json)
- **1x Radeon AI PRO R9700 (`r9700x1`)**: [`summary.json`](receipts/r9700x1/summary.json), [`build-and-contracts.json`](receipts/r9700x1/build-and-contracts.json), [`exactness-and-nvme.json`](receipts/r9700x1/exactness-and-nvme.json), [`gate.json`](receipts/r9700x1/gate.json), [`soak.json`](receipts/r9700x1/soak.json), [`coding-acceptance.json`](receipts/r9700x1/coding-acceptance.json), [`opencode-torture.json`](receipts/r9700x1/opencode-torture.json), [`prefill-clean.json`](receipts/r9700x1/prefill-clean.json), [`decode-clean.json`](receipts/r9700x1/decode-clean.json), [`quality-suite.json`](receipts/r9700x1/quality-suite.json), [`coldstart.json`](receipts/r9700x1/coldstart.json), [`coldstart-consistency.json`](receipts/r9700x1/coldstart-consistency.json), [`power-300w-vs-210w.json`](receipts/r9700x1/power-300w-vs-210w.json)

### Cold-Start Speedup & 210W/300W Consistency (`0160`–`0161`)

Patches `0160`–`0161` replace `mmap` weight loading with lazy header-only checkpoint opening, `(file_idx, offset)`-sorted
parallel `pread`, double-buffered pinned host staging (with 64-byte aligned pageable fallback when pinned allocation is
unavailable), async H2D + GPU NVFP4/vision packing, and GPU-event (`hip.Event.elapsedMs`) steady-state HIP calibration:

| Target & Condition | `release-v3` (`0159`) | After (`0160`–`0161`) | Speedup / Stability | Exactness | Receipt |
| --- | ---: | ---: | --- | --- | --- |
| **DGX Spark (`gb10x1`)** — cold / warm boot | `54.73s` / `51.54s` | **`18.15s`** / **`10.88s`** | **`3.02x`** cold / **`4.74x`** warm | Bit-identical text & vision SHAs | [`coldstart.json`](receipts/gb10x1/coldstart.json) |
| **R9700 (`r9700x1`, 300W)** — cold / warm boot | `191.54s` / `201.01s` | **`9.38s`** / **`5.36s`** | **`20.42x`** cold / **`37.48x`** warm | Bit-identical text & vision SHAs | [`coldstart.json`](receipts/r9700x1/coldstart.json) |
| **R9700 (`r9700x1`, 300W)** — N=10 cold consistency | `176.9s`–`213.9s` | **`9.71s`** med (`9.69–9.88s`) | `0.19s` spread (CV **`0.56%`**), **0** cal inversions | 10/10 exact (`abfb63e8f3847b95`) | [`coldstart-consistency.json`](receipts/r9700x1/coldstart-consistency.json) |
| **R9700 (`r9700x1`, 210W)** — N=10 cold consistency | `257.4s` / `>360s` timeout | **`10.45s`** med (`10.31–10.54s`) | `0.24s` spread (CV **`0.74%`**), **0** cal inversions | 10/10 exact (`abfb63e8f3847b95`) | [`coldstart-consistency.json`](receipts/r9700x1/coldstart-consistency.json) |

### R9700 Power-Cap Scaling (`300W` vs `210W` PPT)

Measured back-to-back on the same `r9700x1` GPU (`100%` bit-exact at `t=0` across all 8 deterministic decode and prefill cells;
see [`power-300w-vs-210w.json`](receipts/r9700x1/power-300w-vs-210w.json)):

| Workload | `300W` Cap | `210W` Cap | Perf Delta | Avg Power | Efficiency (`tok/s/W`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Single-Stream Decode (`x1` Code / Chat)** | `204.1` / `128.6 tok/s` | **`199.3`** / **`125.5 tok/s`** | **`-2.3%`** / **`-2.4%`** | `298W -> 210W` (`-30%`) | **`+38.3%`** / **`+39.6%`** |
| **Concurrent Decode (`x16` Code / Chat Greedy Steady)** | `1,550.2` / `1,228.9 tok/s` | `1,259.5` / `1,020.0 tok/s` | `-18.8%` / `-17.0%` | `298W -> 210W` (`-30%`) | **`+14.8%`** / **`+18.6%`** |
| **Concurrent Decode (`x16` Code / Chat Sampled Steady)** | `1,220.0` / `1,099.9 tok/s` | `1,036.5` / `880.6 tok/s` | `-15.0%` / `-19.9%` | `298W -> 210W` (`-30%`) | **`+20.6%`** / **`+14.4%`** |
| **Cold Prefill (`4K` / `32K` / `106K` / `460K`)** | `3,007` / `3,158` / `2,754` / `1,670 tok/s` | `2,460` / `2,495` / `2,185` / `1,348 tok/s` | `-18.2%` to `-21.0%` | `299W -> 210W` (`-30%`) | **`+12.5%`** to **`+15.4%`** |

### `release-v3` Stability, Coding Acceptance (Gates A–D), OpenCode, Prompt-Cache & Vision Verification

| Check | 1x DGX Spark (`gb10x1`, CUDA `sm_121`) | 1x Radeon AI PRO R9700 (`r9700x1`, HIP `gfx1201`) |
| --- | --- | --- |
| **`recipe soak`** (30 min, 4 workers, cancels/disconnects) | **STABLE** — 30 min, 7 probes, **616 reqs / 0 errors**, constant hashes, `cache_parity` PASS, min free `13.03 GiB`, max `84 C` ([`soak.json`](receipts/gb10x1/soak.json)) | **STABLE** — 30 min, 7 probes, **900 reqs / 0 errors**, constant hashes, `cache_parity` PASS, min free `1.05 GiB`, max `96 C` ([`soak.json`](receipts/r9700x1/soak.json)) |
| **Coding Acceptance (Gates A–D)** | **4/4 PASS** (`47.0s`): tools + parallel + `role=tool`, 2x 19K needle recall + `0.440s` interleaved TTFT, `nvme_kv` `sha_match=true` (`0.246s` tiered), `274` `tensorfold:` metrics ([`coding-acceptance.json`](receipts/gb10x1/coding-acceptance.json)) | **4/4 PASS** (`44.1s`): tools + parallel + `role=tool`, 2x 19K needle recall + `0.545s` interleaved TTFT, `nvme_kv` `sha_match=true` (`0.266s` tiered), `277` `tensorfold:` metrics ([`coding-acceptance.json`](receipts/r9700x1/coding-acceptance.json)) |
| **OpenCode & Constrained Decoding** | **PASS**: 6-turn streaming agentic loop (`9.19s`), `enable_thinking` toggle + `xgrammar` `json_schema` + `required`/named tools, 4-way concurrent isolation, plus live **`opencode` CLI v1.18.31** end-to-end tool loop ([`opencode-torture.json`](receipts/gb10x1/opencode-torture.json)) | **PASS**: 6-turn streaming agentic loop (`7.94s`), `enable_thinking` toggle + `xgrammar` `json_schema` + `required`/named tools, 4-way concurrent isolation ([`opencode-torture.json`](receipts/r9700x1/opencode-torture.json)) |
| **Prompt-Cache & Cold-Restart NVMe Torture** | **PASS**: 20K RAM hit `30.7x` (`sha_match`), mid-prefix divergence, 6x 24K eviction replay (`28.9x`, `sha_match`), 6-way concurrent cache pressure (6/6), cold-restart NVMe restore (`37,974/42,045` cached tokens, exact parity) | **PASS**: 20K RAM hit `31.7x` (`sha_match`), mid-prefix divergence, 6x 24K eviction replay (`36.6x`, `sha_match`), 6-way concurrent cache pressure (6/6), cold-restart NVMe restore (`11.1x` / `6.8x` TTFT, exact parity) |
| **Image / Vision Torture (`--vision`)** | **PASS**: 5x `shapes.png` bit-identical SHA, 3 multi-res PNGs + 2-image single turn, mixed image+tool+`role=tool`+2nd-image turn, 4-way concurrent vision+text, vision+cache repeat (`7.2x`) + follow-up | **PASS**: 5x `shapes.png` bit-identical SHA, 3 multi-res PNGs + 2-image single turn, mixed image+tool+`role=tool`+2nd-image turn, 4-way concurrent vision+text, vision+cache repeat (`7.5x`) + follow-up |

See [receipts/README.md](receipts/README.md) for receipt structure and regeneration commands,
[docs/FIELD.md](docs/FIELD.md) for public prior art, and [docs/GAP.md](docs/GAP.md) for roofline cost modeling.

## Credits

- **Ash Hart ([`ashhart`](https://github.com/ashhart))** — creator of [TensorFold](https://github.com/ashhart/TensorFold)
- **Christopher Swenor** — initial CUDA `muse_glimmer` family scaffolding in TensorFold (PR #10478, Apache-2.0)
- **Ruud Seydel ([`@ruuts`](https://github.com/ruuts))** — defensive `HostBuffer.alloc` pageable-staging fallback idea (from closed PR #7) and 210W/USB4 R9700 cold-start feedback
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
| `recipes/muse-glimmer-nvfp4/patches/` | 163 linear TensorFold patches (`c7c270d165` -> tree `088a80245af7`) |
| `recipes/muse-glimmer-nvfp4/gates/` | Conformance profile, deterministic token hashes, and vision test fixture |
| `recipes/muse-glimmer-nvfp4/config/weights.sha256` | Verified SHA-256 manifest for `meta-models/Muse-Glimmer-1.5-30B-NVFP4` |
| `recipes/muse-glimmer-nvfp4/bench/` | Coding-workflow acceptance harness (Gates A–D) |
| `recipes/muse-glimmer-nvfp4/tests/` | Kit manifest, rendering, gate, and patch-series unit tests |
| `scripts/` | Public hygiene (`check-public.sh`) and credential (`check_secrets.py`) scanners |
| `tests/` | Top-level repository, legal, hygiene, and mock-kit test suite |
| `receipts/` | Verified `release-v3` receipt bundles for `gb10x1` and `r9700x1` |
| `docs/` | Public field survey (`FIELD.md`) and roofline analysis (`GAP.md`) |

## Licensing

- This repository's code, manifests, patches, scripts, tests, and docs: **Apache License, Version 2.0** ([LICENSE](LICENSE)).
- Model weights (`meta-models/Muse-Glimmer-1.5-30B-NVFP4` and `-assistant`): **Apache License, Version 2.0** plus
  Meta's **Muse Glimmer Usage Policy** ([MODEL_LICENSE.md](MODEL_LICENSE.md)).
- Third-party attributions: [NOTICE](NOTICE).
