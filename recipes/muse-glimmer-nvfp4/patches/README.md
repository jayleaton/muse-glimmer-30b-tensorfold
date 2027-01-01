# Unified TensorFold Patch Series (`release-v3` + Cold-Start, Consistency & HIP Vision Limits)

This directory holds the 164 linear `git format-patch` patches exported on top of the
`muse-glimmer/cold-start-consistency` TensorFold branch (`4417d63e1fd712b5412322a6defa20506d867d23`,
built cleanly on top of `muse-glimmer/release-v3` `059f31416041dbd3345baa8ebc8daa8bdd32d9f2`).
Both `[engine.cuda]` (`gb10x1`, `sm_121`) and `[engine.hip]` (`r9700x1`, `gfx1201`) apply
this single series onto the same pinned upstream base.

- **Upstream repository:** `https://github.com/ashhart/TensorFold.git`
- **Pinned base commit:** `c7c270d1652f30851310bdcef40ce1abda8afd3b`
- **Patch count:** `164` (`0001`–`0164`)
- **Verified tree SHA:** `2c1a51375fa695aba51da934eb7c227bcb5db029`

## Highlights

0. **HIP Vision Limits (`0163`–`0164`):**
   - `0163`: Raises the HIP family's compile-time `max_images` bound in `zig/src/families/muse_glimmer/hip/lanes.zig` from 8 to 64 (the server CLI's ceiling), derives the `explainVision(error.TooManyImages)` message from `max_images`, and adds a host test (`test-muse-glimmer-hip-host`). Verified on R9700: 5/16/32/64-image requests return 200; 17 against a 16 limit returns the documented 400.
   - `0164`: Drops the `Offer.init` clamp of the request-wide visual-token budget to `tower.c.max_image_tokens` in `hip_vision.zig` (the per-image cap remains in `media.prepareRgbImage`), so `--vision-image-tokens 65536` with 16 images gives every image up to 4096 tokens; adds a host test (`test-muse-glimmer-vision-hip-host`). Measured: 16×512px 326 tok/img (was 258), 16×1024px 1298 tok/img, 4×2048px 4096 tok/img; KV pool 10,082 pages / 645,248 positions / 4.12 GiB, context 460,800 declared. Note: the tower's lazy scratch (~1.26 GiB) and concurrent `Lane.vis` rows (~0.81 GiB each) are outside the startup sizing; high-budget concurrent vision can exhaust VRAM (clean request failure).
1. **HIP Split-Round `xsc` Stride Fix (`0162`):**
   - `0162`: Adds an explicit `xsc_ld` leading dimension (with bounds guards across `mergeQ8For`, `decodeQ8`/`verifyQ8`, and `decodeQ8Qk`/`verifyQ8Qk`) to `MergeQ8Args` and `DecodeQ8Args` so `merge256_q8`, `store_q8_1chunk`, `decode_4c_q8`, `decode_pc5_q8_qk`, and `decode_4c_q8_qk` write `o_proj`'s transposed `[16][xsc_ld]` FP8 activation scales with the full-round row stride (`n_rows`) during split rounds (`e.round.split = true`, `rows * max_chunks > 32,768`) instead of the part row count (`p.r1 - p.r0`), fixes `engine.zig`'s split-part `d.xsc` offset to `+ p.r0 * 4`, and adds split-round contract regression tests for `mergeQ8For`, `decodeQ8`, and `verifyQ8`. Restores 100% bit-exact `draft=true == draft=false` output past 32K context on R9700 (`0 B` spills across all Q8 kernels).
2. **Cold-Start Speedup & 210W/300W Calibration Consistency (`0160`–`0161`):**
   - `0160` (`f5d15c5b0c`): Lazy header-only checkpoint opening (`openModelLazy` / `openModelLazyPrefixes`) and multi-threaded positional `pread` (`readParallel`) replacing `mmap` page-fault and `munmap`/TLB-shootdown storms. Adds double-buffered pinned host staging + async H2D + GPU NVFP4 packing and column-absmax kernels (`mg_nvfp4_col_amax` / `mg_nvfp4_col_amax_g128`) on HIP, reusable pinned `HostStage` + GPU MXFP8/NVFP4 vision weight decode kernels (`tf_mgv_mxfp8` / `tf_mgv_nvfp4`) on CUDA, zero-mmap DFlash-2 drafter loading, and anchor-based verify calibration. Cuts cold ready time from `191.5s -> 9.4s` (`20.4x`) / warm `201.0s -> 5.4s` (`37.5x`) on R9700 and `54.7s -> 18.2s` (`3.0x`) / warm `51.5s -> 10.9s` (`4.7x`) on DGX Spark with bit-identical outputs.
   - `0161` (`4417d63e1f`): Stabilizes HIP cold-start calibration and I/O across both 210W PPT throttling and 300W using GPU hardware events (`hip.Event.elapsedMs`), adaptive clock-ramp warmup (300–1000 ms), steady-state convergence sampling with inversion/spike re-measurement and backward-min monotonicity, `(file_idx, offset)`-sorted `pread` chunk ordering, bump-packed vision staging slots, and a defensive 64-byte aligned pageable-buffer fallback when `hipHostMalloc` pinned staging is unavailable on memory-constrained hosts (carrying over the fallback pattern suggested by [`@ruuts`](https://github.com/ruuts) in closed PR #7 alongside 210W/USB4 cold-start feedback). Eliminates calibration inversions (`0` across N=10 cold runs at both 210W and 300W) and tightens cold boot spread to `0.24s` (CV `0.74%`) at 210W and `0.19s` (CV `0.56%`) at 300W.
3. **`release-v3` Unified Fold (`0152`–`0159`):**
   - `0152` (`spark-prefill3`): 18,432-row prompt chunks, large-batch W4A4 / FP8 WHT-128 Q2 prompt attention & SwiGLU optimizations on CUDA (`+3.0%` to `+10.8%` cold prefill `4K`–`450K` over `release-v2`).
   - `0153` (`spark-x16`): M8a–M8g shared-KV multi-stream decode/verify, deferred FSK/norm fusion, and lower per-round latency (`-5.1%` code `x16`, `-4.1%` chat `x16`, `+7.0%` chat `x16` greedy, `+17.8%` code `x16` sampled, `+23.4%` chat `x16` sampled over `release-v2`).
   - `0154` (`hip-r9700-prefill3`): Fused FP8 SwiGLU+quantization (0-spill), W4A8 prompt GEMM & prefill pipeline upgrades on HIP `gfx1201` (`+3.8%` to `+15.1%` cold prefill `4K`–`460K` over `release-v2`).
   - `0155` (`hip-r9700-x16`): Fused QK decode/verify, batched drafter/verify improvements, and HIP `x16` throughput upgrades (`+3.4%` `code.x1`, `+2.3%` `code.x16`, `+8.6%` `chat.x16` over `release-v2`).
   - `0156`–`0159` (unified integration & Gate 5): Cross-branch CUDA/HIP alignment, 0-spill HIP SwiGLU fix, `MAXSEG=16` QKVG contract alignment, and refreshed `sm_121` (`nvcc 13.0`) + `gfx1201` (ROCm) Gate 5 kernel resource records (`0` limit problems, `0` spills across all `137` CUDA and `86` HIP contract kernels).
4. **`release-v2` Unified Fold (`0147`–`0151`):**
   - `0147` (`spark-prefill3`): Fused QKVG prompt projection, FP8 WHT-128 Q2 global & window prompt attention (`muse_glimmer_kv8_q2`), and Pair2+Last-K fused RMS norm on CUDA.
   - `0148` (`spark-x16`): DFlash-2 tree verify, FP8 WHT-128 decode & tree segment attention, FSK + `head2` decode kernels, and M32 drafter.
   - `0149` (`hip-r9700-prefill3`): FP8/INT8 W4A8 WMMA prompt GEMMs, zero-spill sliding-window attention (SWA), and lazy wide KV ring on HIP `gfx1201`.
   - `0150` (`hip-r9700-x16`): M32 decode/verify, BLK256 FP8 WMMA, `verifyQ8`/`mergeQ8`, and staged snapshots on HIP `gfx1201`.
   - `0151` (integration & Gate 5): Cross-branch CUDA/HIP integration alignment and refreshed `sm_121` + `gfx1201` Gate 5 records.
5. **Native CUDA `muse_glimmer` base (`0001`–`0055`, `0119`–`0133`, `0146`):**
   - ModelOpt mixed NVFP4 / W4A16 loader, paged KV engine, native CUDA vision tower (`--vision`), raw-prompt resume, NVMe disk prompt-cache persistence, `chat_template_kwargs`, DFlash-2 drafter, two-term W4A4 FFN/`lm_head`, 8-bit WHT-128 global NoPE KV cache (`fp8_wht` default on `sm_89+`; `i8_wht` fallback on `sm_80`/`sm_86`), and `xgrammar v0.2.8` constrained decoding.
6. **Native HIP `muse_glimmer` base (`0056`–`0118`, `0134`–`0146`):**
   - Full native HIP `muse_glimmer` text & vision tower on RDNA4 (`gfx1201`), ModelOpt NVFP4 loader, shared WHT-128 INT8 global KV page pool (`i8_wht`), DFlash-2 drafter with batched absorb & HIP graph precapture, pinned host RAM prompt cache (`--checkpoint-slots 64`, `--prompt-cache-gib 16`) over NVMe offload, and `--decode-share`.

## Manual Apply Check

```sh
git clone --filter=blob:none https://github.com/ashhart/TensorFold.git tf-check
git -C tf-check checkout --detach c7c270d1652f30851310bdcef40ce1abda8afd3b
git -C tf-check am --whitespace=nowarn /path/to/recipes/muse-glimmer-nvfp4/patches/*.patch
git -C tf-check rev-parse HEAD^{tree}
# Expected: 2c1a51375fa695aba51da934eb7c227bcb5db029
```
