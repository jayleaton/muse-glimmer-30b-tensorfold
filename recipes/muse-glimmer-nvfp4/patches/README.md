# Unified `release-v2` + `#11109` backport + recipe-local TensorFold Patch Series

This directory holds the 153 linear `git format-patch` patches: the 151 `release-v2` patches
exported from the folded `muse-glimmer/release-v2` TensorFold branch
(`fe8ac543d3baa79e9c943d96d92d98f8cb6a9692`), followed by the `#11109` backport and a
recipe-local ATEM parser patch. Both `[engine.cuda]` (`gb10x1`, `sm_121`) and
`[engine.hip]` (`r9700x1`, `gfx1201`) apply this single series onto the same pinned upstream base.

- **Upstream repository:** `https://github.com/ashhart/TensorFold.git`
- **Pinned base commit:** `c7c270d1652f30851310bdcef40ce1abda8afd3b`
- **Patch count:** `153` (`0001`–`0153`)
- **Verified tree SHA:** `b91545b02f468d3abbdb1f1285ef66b84e2473ac`

## Highlights

1. **`release-v2` Unified Fold (`0147`–`0151`):**
   - `0147` (`spark-prefill3`): Fused QKVG prompt projection, FP8 WHT-128 Q2 global & window prompt attention (`muse_glimmer_kv8_q2`), and Pair2+Last-K fused RMS norm on CUDA (`+13%` to `+33%` cold prefill `4K`–`450K`).
   - `0148` (`spark-x16`): DFlash-2 tree verify, FP8 WHT-128 decode & tree segment attention, FSK + `head2` decode kernels, and M32 drafter (`+45.5%` `code.x1`, `+119.6%` `chat.x1`, `+48.4%` `code.x16` greedy, `+86.1%` `chat.x16` greedy).
   - `0149` (`hip-r9700-prefill3`): FP8/INT8 W4A8 WMMA prompt GEMMs, zero-spill sliding-window attention (SWA), and lazy wide KV ring on HIP `gfx1201` (`+20%` to `+38%` cold prefill `4K`–`460K`).
   - `0150` (`hip-r9700-x16`): M32 decode/verify, BLK256 FP8 WMMA, `verifyQ8`/`mergeQ8`, and staged snapshots on HIP `gfx1201` (`+10.7%` `code.x1`, `+22.5%` `chat.x1`, `+64.3%` `code.x16`, `+103.6%` `chat.x16`).
   - `0151` (integration & Gate 5): Cross-branch CUDA/HIP integration alignment and refreshed `sm_121` (`nvcc 13.0`) + `gfx1201` (ROCm) Gate 5 kernel resource records (`0` limit problems across all `104` CUDA and `84` HIP contract kernels).
2. **ATEM parser patches (`0152`–`0153`):**
   - `0152` backports `ashhart/TensorFold#11109` (merge `8b915c5f`, 2026-12-22): parse inline `<atem:function_calls>` blocks in answer messages inside `Reading`, unwrap doubled `x.x` tool names, and skip Markdown state over parameter values in `tool_parse_bounds.zig` so a fenced first call does not hide the second. Its commit message notes the release-v1 test adjustment (`other.get_weather` -> `other.get_time`, because patch 0048's `resolved()` still strips at the last `.`).
   - `0153` is recipe-local: match offered tool names across a leading `_` the client added (`bash` for offered `_bash`, documented direction only; exact offered names win), trim whitespace around invoke names, treat a prose `<atem:function_calls>` mention as text, recognize prose naming both `<atem:function_calls>` and `<atem:invoke name="...">` before a real block, keep the Markdown scanner over literal unoffered blocks, and end an unclosed invoke's parameter at the block closer while keeping ATEM text inside a closed parameter value as data. Covered by whole and 1-byte streamed tests, including inline code spans, unoffered blocks, `bash` + `_bash` offered together, and parameter-value text containing `<atem:invoke ...>`.
3. **Native CUDA `muse_glimmer` base (`0001`–`0055`, `0119`–`0133`, `0146`):**
   - ModelOpt mixed NVFP4 / W4A16 loader, paged KV engine, native CUDA vision tower (`--vision`), raw-prompt resume, NVMe disk prompt-cache persistence, `chat_template_kwargs`, DFlash-2 drafter, two-term W4A4 FFN/`lm_head`, 8-bit WHT-128 global NoPE KV cache (`fp8_wht` default on `sm_89+`; `i8_wht` fallback on `sm_80`/`sm_86`), and `xgrammar v0.2.8` constrained decoding.
4. **Native HIP `muse_glimmer` base (`0056`–`0118`, `0134`–`0146`):**
   - Full native HIP `muse_glimmer` text & vision tower on RDNA4 (`gfx1201`), ModelOpt NVFP4 loader, shared WHT-128 INT8 global KV page pool (`i8_wht`), DFlash-2 drafter with batched absorb & HIP graph precapture, pinned host RAM prompt cache (`--checkpoint-slots 64`, `--prompt-cache-gib 16`) over NVMe offload, and `--decode-share`.

## Manual Apply Check

```sh
git clone --filter=blob:none https://github.com/ashhart/TensorFold.git tf-check
git -C tf-check checkout --detach c7c270d1652f30851310bdcef40ce1abda8afd3b
git -C tf-check am --whitespace=nowarn /path/to/recipes/muse-glimmer-nvfp4/patches/*.patch
git -C tf-check rev-parse HEAD^{tree}
# Expected: b91545b02f468d3abbdb1f1285ef66b84e2473ac
```
