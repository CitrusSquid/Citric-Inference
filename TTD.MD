# Things To Do (Phase 2 — Completed Summary & Phase 3 Backlog)

Phase 1 (VerifyPlanner V2) optimized the online draft/verify planner in `common/speculative.{h,cpp}`, `tools/server/server-context.cpp`, and `tools/manager.py` (including gating NemoChonk drafting off at `c >= 3` for both greedy and sampled).
Phase 2 implemented and benchmarked the GPU kernel and multi-slot batching optimizations below on AMD Strix Halo (`gfx1151`, Windows, ROCm/Clang 24).

## Phase 2 Completed

### 1. Batched Q1S Draft Head (`src/llama.cpp/ggml/src/ggml-cuda/q1s-head.cu`, `src/models/nemochonk.cpp`, `tools/manager.py`)
- **Status**: **DONE & synced**
- Implemented `q1s_shortlist_v2_batched_kernel<N_WORDS, TB>` (`TB = 2, 3, 4`, tiled `Q1S_V2_TILE_W = 16`, reads `d_signs_pair` once across `TB` tokens; `T = 1` kept on original V2 kernel), batched `q1s_fill_neginf_kernel` / `q1s_rescore_q8_0_kernel` (`blockIdx.y`), `Q1S_MAX_T = 8`, and updated `src/models/nemochonk.cpp:246` from `n_tokens == 1` to `1..8`.
- Updated `tools/manager.py` NemoChonk `parallel > 1` slot cap table to `'2,1,0'` (matching the measured `c=2 d=1` sweet spot and `c >= 3` AR).
- **Measured (`conc-p2b-before.json` -> `conc-p2b-after.json`)**:
  - `c2_greedy d=1`: draft **`5.4 -> 2.7 ms` (`2.00x`)**, pass `54.0 -> 51.9 ms`, `dec_sum 52.97 -> 53.11 t/s` (beats `d=0` `50.22` and `d=2` `46.86`)
  - `c2_sampled d=1`: draft **`5.5 -> 2.8 ms` (`1.96x`)**, pass `54.2 -> 52.5 ms`, `dec_sum 62.48 -> 61.11 t/s` (beats `d=0` `56.52` and `d=2` `52.58`)
  - `c2_greedy d=2`: draft **`10.0 -> 4.7 ms` (`2.13x`)**, pass `70.6 -> 66.0 ms`
  - `c4_greedy d=1`: draft **`5.8 -> 3.9 ms` (`1.49x`)**, `dec_sum 67.38 t/s` (AR `d=0` still wins at `c=4`: `74.85` greedy / `77.70` sampled vs `d=1` `67.38` / `73.67` due to target verify jumping `48 -> 78 ms` at `T=8`)

### 2. Templated Single-Pass `q4hs_scan_kernel<5..8>` (`src/llama.cpp/ggml/src/ggml-cuda/head-screen-q4.cu`)
- **Status**: **DONE & synced**
- Added `T = 5, 6, 7, 8` single-pass template specializations (reads 433 MiB `Q4_G32` table once instead of `T` times) plus `STRIX_HEAD_SCREEN_GENERIC` env toggle.
- **Measured (`LLAMA_GRAPH_TIMING` `gpu_wait`, `graph=1`)**:
  - `b=1`: `24.05 -> 22.80 ms` (`-1.25 ms`)
  - `b=2`: `26.70 -> 25.90 ms` (`-0.80 ms`)
  - `b=3`: `31.30 -> 30.10 ms` (`-1.20 ms`)
  - `b=4`: `34.80 -> 34.10 ms` (`-0.70 ms`)
  - **`b=5`: `49.95 -> 42.50 ms` (`-7.45 ms`)** — cut half of NemoChonk's `+15.2 ms` cliff
- `STRIX_HEAD_SCREEN_STATS=1`: `overflows=0` on all post-warmup calls (`T=5`: `c0=11..19`, `max_c=23..37`).
- **Measured single-slot (`results-p2a-nemo.json`, vs `base` avg `50.61 t/s`)**: `vp_d2` **`53.25 t/s` (`+5.2%`)**, `vp_d3` `51.77 t/s` (`+2.3%`), `vp_d4` `52.54 t/s` (`+3.8%`, `T4=47.0 ms` down from `52.9–56.9 ms`), `vp_d5` `51.67 t/s` (`+2.1%`).

### 3. Q4HS Exact-Rescore Row Deduplication (`src/llama.cpp/ggml/src/ggml-cuda/head-screen-q4.cu`)
- **Status**: **Measured & SKIPPED**
- `STRIX_HEAD_SCREEN_STATS=1` confirmed Q4HS shortlists only **`11–34` rows** (`max_c = 19–66` out of 262,144) at `T = 1..5`, which takes `< 0.01 ms`. Not worth adding atomic/hash dedup complexity.

### 4. MALL-Resident 2-Stage Q1S Draft Sketch + Nontemporal Target Loads
- **2-Stage Q1S (`512 + 1536`, `16,384 -> 2,048`) (`src/llama.cpp/ggml/src/ggml-cuda/q1s-head.cu`)**:
  - **Status**: **DONE & synced — default OFF (opt-in via `STRIX_Q1S_2STAGE=1`)**
  - Stage 1 is a `17.0 MiB` (`512`-col signs + scales) MALL-resident sketch; Stage 2 refines `16,384` candidates with `1536` extra cols (`49.0 MiB` row-major, `3.0 MiB` read) down to `2,048` exact-rescore candidates. Also added a HIP-graph-capture skip guard to `STRIX_Q1S_CHECK=1`.
  - **Recall**: `5/5` exact matches on `STRIX_Q1S_CHECK=1` (`1063, 1073, 1073, 145038, 1073`, matching V2).
  - **Latency**: cut `t_dft` from `1.66–1.71 ms` (V2) to `1.31–1.54 ms` (`NT=0`) and **`1.29–1.31 ms`** (`Q4HS_NT=1`, **`-23%`**); under `c=2 d=1` concurrent (`conc-p2c2-conc.json`), lifted `c2_greedy` **`53.11 -> 56.77 t/s` (`+6.9%`, `dft 2.7 -> 2.2 ms`)**, `c2_sampled` `61.11 -> 62.26 t/s` (`dft 2.8 -> 2.0 ms`), `c4_greedy` `67.38 -> 69.30 t/s` (`dft 3.9 -> 3.1 ms`), `c4_sampled` `73.67 -> 75.38 t/s` (`dft 4.1 -> 3.2 ms`).
  - **Why opt-in (default `0`)**: on single-slot workloads, Stage 1's 512-dim 1-bit sketch drops the true draft top-1 slightly more often on `code_greedy` (unthrottled `vp_d2..d4` avg `tg`: V2 `p2a-nemo` **`52.52 t/s`** vs 2-stage+Q4HS_NT `p2c2-nt-best` `50.79 t/s`; clamped `pp≈280` `vp_d2..d4` avg `tg`: V2 `18.71 t/s` with `code_greedy` acc `70.4%/69.4%/71.4%` vs 2-stage `18.50 t/s` with `code_greedy` acc `63.0%/63.5%/71.8%`). Keep `STRIX_Q1S_2STAGE=0` default for single-slot quality/throughput; use `STRIX_Q1S_2STAGE=1` for ultra-low draft latency or multi-slot `c=2` workloads.
- **`__builtin_nontemporal_load` on streaming target weights**:
  - **`head-screen-q4.cu`**: **DONE & synced — default ON (`STRIX_Q4HS_NT=1`, or `STRIX_NT_LOAD=0` to disable)**. NT loads on `d_qs` (`ext_vector_type(4)`) and `d_sc` (`uint16_t`); `x` and `d_rad` remain cached. Cut post-verify first draft step `gpu_wait` from **`1.5–1.9 ms` -> `1.0–1.1 ms`**, lowered `GT=1` `t_dft` from **`1.70 -> 1.33 ms`**, and lifted unthrottled `vp_d4` avg `tg` from **`49.07 -> 51.71 t/s` (`+5.4%`)** with identical `prose_greedy` acceptance (`142/238`, `59.7%`).
  - **`nemo-w2-km.cu`**: **DONE & synced — default OFF (opt-in via `STRIX_W2_KM_NT=1`)**. NT loads on `q_base` (`uint16_t`) and `scales` (`uint32_t`). Slightly regressed post-verify draft `gpu_wait` (`1.1 -> 1.7 ms`) and `t_dft` (`1.33 -> 1.38 ms`) vs Q4HS-only, likely due to cross-token MoE expert reuse within a verify batch.

### 5. Post-Phase-1 Default Review
- **NemoChonk**: keep `draft_max = 2` default (single-slot `vp_d2` `53.25 t/s` still edges `vp_d3` `51.77` on average, while `vp_d4` excels on `code_greedy` `56.63 t/s`). Multi-slot cap `'2,1,0'` is active for `parallel > 1`.
- **Gemma-4 26B**: keep `draft_max = 3` default (`vp_d3` `92.86 t/s` vs `vp_d5` `92.53 t/s`).

## Phase 3 Backlog (Deferred)
- Eliminate per-draft H2D/D2H copy launches (pass draft token via kernel arg + pinned-memory pick writeback).
- Benchmark `__builtin_nontemporal_load` on streaming decode weights in `src/llama.cpp/ggml/src/ggml-cuda/mmvq.cu` (gated by env flag, checking cross-token cache reuse).
- Investigate why `Q1S_2STAGE=1` loses `code_greedy` acceptance on single-slot despite `5/5` on `Q1S_CHECK` (e.g., evaluate `K1=768` / `K2=1280` or keeping `Q1S_2STAGE=1` only when `T >= 2`).
