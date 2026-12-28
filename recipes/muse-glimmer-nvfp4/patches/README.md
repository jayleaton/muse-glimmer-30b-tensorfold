# Unified `release-v3` TensorFold Patch Series

This directory holds the 160 linear `git format-patch` patches exported from the folded
`muse-glimmer/release-v3` TensorFold branch (`059f31416041dbd3345baa8ebc8daa8bdd32d9f2`).
Both `[engine.cuda]` (`gb10x1`, `sm_121`) and `[engine.hip]` (`r9700x1`, `gfx1201`) apply
this single series onto the same pinned upstream base.

- **Upstream repository:** `https://github.com/ashhart/TensorFold.git`
- **Pinned base commit:** `c7c270d1652f30851310bdcef40ce1abda8afd3b`
- **Patch count:** `160` (`0001`–`0160`)
- **Verified tree SHA:** `d85578e05d36339aa4cda984dcfd525311750fe6`

## Highlights

0. **Startup fix (`0160`):**
   - `0160` (`hip-release-once`): Move `ck.release()` out of the per-layer load loop in the HIP `muse_glimmer` loader.
     The call performs `fadvise(POSIX_FADV_DONTNEED)` on every shard file; releasing after each of the 52 layers wiped
     the page cache and readahead state every layer, so the loader restarted cold on each layer (measured 683 s to
     `/health` on an R9700 with the shards on a Lenovo X800 NVMe; 64–70 s cold / 41.5 s warm after the change).
     One release after the loop keeps the room-for-unified-memory intent.
1. **`release-v3` Unified Fold (`0152`–`0159`):**
   - `0152` (`spark-prefill3`): 18,432-row prompt chunks, large-batch W4A4 / FP8 WHT-128 Q2 prompt attention & SwiGLU optimizations on CUDA (`+3.0%` to `+10.8%` cold prefill `4K`–`450K` over `release-v2`).
   - `0153` (`spark-x16`): M8a–M8g shared-KV multi-stream decode/verify, deferred FSK/norm fusion, and lower per-round latency (`-5.1%` code `x16`, `-4.1%` chat `x16`, `+7.0%` chat `x16` greedy, `+17.8%` code `x16` sampled, `+23.4%` chat `x16` sampled over `release-v2`).
   - `0154` (`hip-r9700-prefill3`): Fused FP8 SwiGLU+quantization (0-spill), W4A8 prompt GEMM & prefill pipeline upgrades on HIP `gfx1201` (`+3.8%` to `+15.1%` cold prefill `4K`–`460K` over `release-v2`).
   - `0155` (`hip-r9700-x16`): Fused QK decode/verify, batched drafter/verify improvements, and HIP `x16` throughput upgrades (`+3.4%` `code.x1`, `+2.3%` `code.x16`, `+8.6%` `chat.x16` over `release-v2`).
   - `0156`–`0159` (unified integration & Gate 5): Cross-branch CUDA/HIP alignment, 0-spill HIP SwiGLU fix, `MAXSEG=16` QKVG contract alignment, and refreshed `sm_121` (`nvcc 13.0`) + `gfx1201` (ROCm) Gate 5 kernel resource records (`0` limit problems, `0` spills across all `137` CUDA and `86` HIP contract kernels).
2. **`release-v2` Unified Fold (`0147`–`0151`):**
   - `0147` (`spark-prefill3`): Fused QKVG prompt projection, FP8 WHT-128 Q2 global & window prompt attention (`muse_glimmer_kv8_q2`), and Pair2+Last-K fused RMS norm on CUDA.
   - `0148` (`spark-x16`): DFlash-2 tree verify, FP8 WHT-128 decode & tree segment attention, FSK + `head2` decode kernels, and M32 drafter.
   - `0149` (`hip-r9700-prefill3`): FP8/INT8 W4A8 WMMA prompt GEMMs, zero-spill sliding-window attention (SWA), and lazy wide KV ring on HIP `gfx1201`.
   - `0150` (`hip-r9700-x16`): M32 decode/verify, BLK256 FP8 WMMA, `verifyQ8`/`mergeQ8`, and staged snapshots on HIP `gfx1201`.
   - `0151` (integration & Gate 5): Cross-branch CUDA/HIP integration alignment and refreshed `sm_121` + `gfx1201` Gate 5 records.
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
# Expected: d85578e05d36339aa4cda984dcfd525311750fe6
```
