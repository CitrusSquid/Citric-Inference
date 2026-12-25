# NemoChonk Nano 95B A7B — Optimization Record (Tiers 1–3)

Summary of everything tested on `NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL` (native `MXFP4` MoE,
`BF16` dense + output head) with draft `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0` (`output.weight`
is `Q8_0`) on Strix Halo (`gfx1151`, 96 GB carve, HIP).

Rejected ideas are also mirrored in [dead-ends.md](dead-ends.md#nemochonk-nano-95b-a7b-tiers-13).

## Cumulative Results

### Tier 0 → Tier 2 (Low-TDP / battery, `draft_max=2`, `draft_p_min=0.05`)

| Metric | Tier 0 Baseline | Tier 1 Final | Tier 2 Final | Total Gain |
|---|---:|---:|---:|---:|
| Warm load / VRAM delta | `43.89 s` | `39.92 s` (`-503 MiB`) | `41.6–41.8 s` (`-510 MiB`) | **`-510 MiB` VRAM** |
| `pp2k_tg2k` `tg` (`dec_ms`) | `16.48 t/s` (`144.1 ms`) | `18.62 t/s` (`129.1 ms`) | `19.44 t/s` (`124.7 ms`) | **`+18.0%`** (`-19.4 ms`) |
| `pp8k_tg8k` `tg` (`dec_ms`) | `14.72 t/s` (`138.45 ms`) | `16.56 t/s` (`126.8 ms`) | `17.07 t/s` (`122.8 ms`) | **`+16.0%`** (`-15.65 ms`) |
| `code` `tg` (`dec_ms`) | `14.50 t/s` (`139.7 ms`) | `15.72 t/s` (`126.6 ms`) | `16.18 t/s` (`123.15 ms`) | **`+11.6%`** (`-16.55 ms`) |
| `pp2k` / `pp8k` `pp` | `349.1` / `339.3 t/s` | `339.3` / `330.2 t/s` | `349.0` / `334.5 t/s` | parity |

### Tier 2 → Tier 3 (High-TDP / AC, warm thermal-bracketed, `draft_max=2`, `draft_p_min=0.05`)

| Config | `pp2k` `dec` | `pp8k` `dec` | `code` `dec` | `sampled` `dec` | Sum (4) | vs Tier 2 | `kld_2k` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `c_base0` (Tier 2) | `34.7 ms` | `36.2 ms` | `35.2 ms` | `34.7 ms` | `140.8 ms` | — | `0.00000` |
| `c_base1` (Tier 2) | `34.8 ms` | `35.9 ms` | `34.8 ms` | `34.2 ms` | `139.7 ms` | — | `0.00000` |
| `c_q6k` (`Q6_K i8 ncols>=2`) | `34.3 ms` | `35.5 ms` | `34.0 ms` | `34.4 ms` | `138.2 ms` | `-2.1 ms` | `0.00000` |
| `c_b4` (`W2_KM BATCH=1`) | `33.7 ms` | `35.0 ms` | `33.1 ms` | `33.1 ms` | `134.9 ms` | `-5.4 ms` | `0.00000` |
| `c_b8` (`W2_KM BATCH=2`) | `33.5 ms` | `35.7 ms` | `33.1 ms` | `33.0 ms` | `135.3 ms` | `-5.0 ms` | `0.00000` |
| **`c_b4_q6k` (shipped)** | **`32.9 ms`** | **`34.0 ms`** | **`32.4 ms`** | **`32.3 ms`** | **`131.6 ms`** | **`-8.7 ms` (`-6.2%`)** | **`0.00000`** |
| `c_b8_q6k` (`BATCH=2`) | `32.6 ms` | `34.0 ms` | `32.4 ms` | `32.9 ms` | `131.9 ms` | `-8.4 ms` | `0.00000` |

Representative end-to-end throughput on AC power with shipped Tier 3 defaults (`q4hs_stats` run,
`draft_max=2`, `kld=0.000000`):
- `pp2k_tg2k`: **`56.55 t/s`** (`pp=1074.8 t/s`, `pass=42.4 ms`, `p90=44.1 ms`, `dec=33.3 ms`)
- `pp8k_tg8k`: **`52.09 t/s`** (`pp=1023.6 t/s`, `pass=39.7 ms`, `p90=52.4 ms`, `dec=34.1 ms`)
- `code`: **`48.11 t/s`** (`pass=41.2 ms`, `p90=43.2 ms`, `dec=32.7 ms`)
- `sampled`: **`44.05 t/s`** (`pass=38.6 ms`, `p90=40.4 ms`, `dec=32.45 ms`)

## What Worked (Kept & Enabled in `tools/manager.py`)

| Tier | Optimization | Files | Flags / Defaults | Verified Impact |
|---|---|---|---|---|
| 1A | Draft `Q1S` sketch head | `q1s-head.{cuh,cu}`, `llama-model.cpp` | `STRIX_DRAFT_HEAD_Q1S=1`, `STRIX_Q1S_K=3072` | `97.0 MiB` vs `0.40 GiB` `IQ4_XS` twin (**`-313 MiB` VRAM**) |
| 1C | In-place K-major `ffn_down_exps` (`W2_KM`) + exact ReLU² zero-skip + `v_perm_b32` MMQ tile loader | `nemo-w2-km.{cuh,cu}`, `mmq-load-tiles.cuh`, `mmq.{cuh,cu}` | `STRIX_NEMO_W2_KM=1` | `0 B` steady VRAM, FP32 `max_err <= 2.24e-8`, `-8.3 to -8.7 ms` decode |
| 1D | Target `Q4HS` screened `BF16`/`Q8_0` output head | `head-screen-q4.{cuh,cu}`, `llama-model.cpp` | `STRIX_HEAD_SCREEN_Q4=1`, `SIGMA=6.0`, `MARGIN=10.0` | `433.0 MiB` vs `0.62 GiB` `Q6_K` twin (**`-190 MiB` VRAM**, `-3.93 s` warm load), skips 99.97% rows |
| 1 | Buffer-scoped release in `ggml_backend_cuda_buffer_free_buffer()` | `ggml-cuda.cu` | always on | Fixes double-repack of trunk tensors when freeing temp draft backend |
| 2A | Eliminate `Q4HS` `d_hat_y` buffer + raise `Q4HS_MAX_CAND` to `32768` + `hipStreamIsCapturing` guard | `head-screen-q4.cu` | always on | Scratch `8.2 -> 1.0 MiB` (**`-7.2 MiB` VRAM**); `STRIX_HEAD_SCREEN_STATS=1` capture-safe |
| 2B | Guard sparse attention to `F16` KV cache | `src/models/nemochonk.cpp` | always on | Prevents `GGML_ASSERT(buffer)` crash on `-ctk q8_0 -ctv q8_0`; clean dense FA fallback (`pp=330.4, tg=20.07`) |
| 2B | Hard-cap NemoChonk MTP `draft_max <= 2` | `tools/manager.py`, `ConfigurationView.tsx` | always on | Prevents throughput regression from `draft_max >= 3` |
| 2D | 4 rows/WG on fused `MXFP4` `W1` (`ffn_up_exps`) | `mmvq.cu`, `tools/manager.py` | `STRIX_MMVQ_MOE_R4=3` | **`+2.5% to +2.6%` decode** (`-2.25 to -3.1 ms`, `p90 -8 ms`) |
| 2 | Concurrent conversations (`-np 1..16`, `-kvu`, `--kv-unified-per-slot`) | `tools/manager.py`, `ConfigurationView.tsx` | `STRIX_MOE_VEC_MAX=6` when `parallel > 1` | Verified `-np 2` (`16.41 t/s` agg) and `-np 4` (`18.32 t/s` agg) low-TDP, coherent across slots |
| 2 | Accurate VRAM breakdown + stacked `VramBar` UI | `tools/manager.py`, `integrations/jan/*` | always on | Accounts for `Q6_K` twins, `Q4HS`, `Q1S`, KV/indexer/recurrent, MTP, vision, compute, RAM offload |
| 3A | Lane-ordered `Q6_K` i8 GEMV at `ncols = 2, 3` | `mmvq.cu`, `tools/manager.py` | `STRIX_MMVQ_Q6K_I8_MIN_COLS=2` | **`-0.53 ms/pass`**, `kld = 0.00000`, `62/62` `test-backend-ops` pass |
| 3C | 4-way batched channel loads + hoisted `sc4` scale load in `W2_KM` | `nemo-w2-km.cu`, `tools/manager.py` | `STRIX_W2_KM_BATCH=1` (default) | **`-1.35 ms/pass`**, bit-identical accumulation order (`kld = 0.00000`), `74/74` `test-backend-ops` pass |
| 3C | Coalesced `uint32_t` E8M0 scale loads in `ggml_cuda_mmq_load_tiles_mxfp4_km` | `mmq-load-tiles.cuh` | always on | 4× fewer scale load instructions, bitwise identical |

Combined Tier 3 decode gain (`3A + 3C`): **`-1.9` to `-2.4 ms/pass`** (`-5.3%` to `-6.9%` decode
kernel time, **`-8.7 ms`** across the 4-workload sum) with exact parity (`kld = 0.00000`).

## What Did NOT Work (Do Not Retry)

| Idea | Outcome | Action |
|---|---|---|
| EXL3 quant | Inferior vs native `MXFP4` GGUF + `Q6_K` decode twins | Ruled out |
| MTP `draft_max > 2` | Lower net `tg` than `draft_max=2` | Hard-capped at `2` |
| `STRIX_MMB_MXFP4=1` (MXFP4 WMMA prefill) | `-4.6%` to `-6.0%` slower than `NEMO_MMQ_PAIR` | Gated off (`0`) |
| Global Cauchy-Schwarz bound in `Q4HS_HEAD` | 100% candidate overflow on `BF16` head | Replaced with statistical bound |
| Tightening `Q4HS_HEAD` `SIGMA < 6.0` | Already shortlists `15–67 / 262,144` rows (`0.006%–0.026%`, 0 overflows) | Leave at `SIGMA=6.0, MARGIN=10.0` |
| `q8_0` KV inside sparse attention | `GGML_ASSERT(buffer)` crash in `sparse_dec` / `sparse_pre` | Guarded to `F16` KV; dense FA fallback |
| `build_gdp` QKV reorder + `Q6_K` QKV fusion | Neutral under HIP graphs (`18.87 -> 18.83`, `16.67 -> 16.61`) | Kept (harmless/clean) |
| `mul_mat_vec_q6_K_i8` `rows_per_wave = 2` | Slower than `rpw = 1` (`+0.5 to +0.7 ms/pass`) | Reverted |
| `hc_post_3` at decode (`NEMO_HC_POST3_MIN_T=1`) | Slower than default (`+1.0 ms/pass` warm) | Reverted |
| `hc_post_3_vec4` / `dsv4_hc_pre_f32_vec4` | Slower than default (`+0.7 to +0.8 ms/pass` warm) | Reverted |
| `W1` (`MXFP4` fused) `rows_per_block = 8` (`MOE_R4=7`) | Neutral vs `rows_per_block = 4` (`MOE_R4=3`) | Reverted |
| `W2_KM` `NWAVES = 2` | Regressed severely (`+3.5 ms/pass`, `-10%` `tg`) | Rejected |
| `W2_KM` `NWAVES = 8` | Minor solo gain, worse in combo with `BATCH=1` + `sampled` variance | Env override only (`auto 4/2/1` default) |
| `W2_KM` 8-way batch (`BATCH=2`) | Slightly behind `BATCH=1` (`131.9` vs `131.6 ms` sum, higher regs) | Env override only (`BATCH=1` default) |

## Gotchas for Future Agents

1. **Thermal throttling thermometer (`STAPM`).** On AC power, run 1 of a sweep runs cold
   (`pp2k_pp ~ 1158 t/s`) while later runs settle warm (`pp2k_pp ~ 1050–1086 t/s`, ~6% lower clock).
   Always bracket A/B sweeps with baseline before **and** after (`c_base0 ... c_base1`), and compare
   `decode_ms_med` (immune to `populate_token_probs()` `other/post` host noise) alongside `pp2k_pp`.
2. **Do not confuse `STRIX_NODE_TIMING` per-node times with HIP-graph times.**
   `GGML_CUDA_DISABLE_GRAPHS=1` adds ~35–40 µs of event/dispatch overhead to every kernel, inflating
   tiny `ADD` / `PAD` / `DSV4_HC_*` ops. Always verify real wins with HIP graphs **enabled**.
3. **Never run `git -C src/llama.cpp checkout -- <file>`.** `src/llama.cpp` is an uncommitted patched
   upstream tree. Restoring from git reverts *existing* engine patches (such as `hc_pre_norm_3` and
   `hc_post_3` in `dsv4-hc.cu`).
4. **Target vs draft `output.weight` types differ.** Target shard 2 is `BF16` (type 30); draft MTP
   is `Q8_0`. Any head-screening or twin logic must handle both.
5. **Patch syncing is two-part.** Overlay files (e.g. `nemo-w2-km.cu`, `head-screen-q4.cu`,
   `q1s-head.cu`) sync to `patches/files/ggml/src/ggml-cuda/`. Non-overlay files (e.g. `mmvq.cu`,
   `mmq-load-tiles.cuh`, `dsv4-hc.cu`, `llama-model.cpp`) sync via `patches/apply_ggml_cuda.py` /
   `patches/apply_llama.py`.
6. **Frontend rebuild note.** `integrations/jan/*` changes (stacked `VramBar`, unlocked `parallel`
   for NemoChonk) require a desktop UI rebuild/repackage to appear in the packaged app.
