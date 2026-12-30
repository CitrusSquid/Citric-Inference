# Measured and rejected

Ideas that were built and measured, and did not earn their place. They are here so they are not
rebuilt — several look obviously right and are not.

## Speculation

**Batching the per-query gather in the sparse attention path.** Removes ~900 nodes from a 4-token
graph. Exactly neutral: 83.8 ± 6.0 ms per pass per-query against 83.6 ± 5.7 batched, same binary,
same draft, same prompt. With HIP graphs replaying, node count is nearly free. This one first
appeared to be +10% — that was draft acceptance moving from 68% to 78%, not the change.

**Sparse attention on the draft's own context** (`LLAMA_MTP_QSA_MIN_T=1`). Slower. A single layer's
indexer costs more than the 0.8 ms dense read it replaces.

**Folding the catch-up into the first draft step.** No time saved, perturbs the drafts, and a
deferred stash breaks the batch position check when the cache is cleared.

**FR-Spec vocabulary pruning** (restrict the draft head to the frequent 64K). Chinese token ids sit
at 95K-131K in this vocabulary, so a 64K set covers only 84-96% of held-out text. The head is
bandwidth-bound, so a pruned head is genuinely cheaper — but not on text this model is used for.

## Kernels and quantisation

**A counting sort for expert ordering.** Reported elsewhere as +4.6-8.1%; here it lost ~4% (904/906
against 946). The atomic per-expert cursor serialises the scatter, and a 512-wide scan costs more
than a 1024-element all-LDS bitonic sort with no atomics.

**Elementwise chain fusion.** Correct and bit-identical (self-check finds 0 mismatches; 600 greedy
tokens identical), and worth at most ~1 ms/token — inside the decode probe's noise. It also loses to
the specialised binary kernels on prefill-sized tensors, so it is bounded to 262144 output elements.
Kept, because it is free and correct, but it is not a win.

Two traps it produced are worth keeping:

- **Folding a REPEAT that runs *before* the chain into a read of its source is a use-after-free** in
  allocator terms: the source's lifetime ends at the REPEAT node and the allocator hands that memory
  on. Only fold REPEATs inside the chain.
- The verification harness lied twice. A null-stream copy is not ordered against the non-blocking
  compute stream; and recomputing a chain "plain" *after* the fused write is invalid when the output
  is allocated in place over an operand. Snapshot operands, run plain first, restore, then fused.

**Requantising the trunk to IQ4_NL.** +10-12% perplexity. Double quantization: IQ3_S at 3.4 bpw
cannot be restored at 4.5 bpw. The same experiment on the whole model proved the prefill hypothesis
— an all-IQ4_NL file reached 1020 t/s against 903 — and must not ship for the same reason.

**Q6_K trunk, as a file or as in-memory twins.** A real trade-off, not a win: perplexity-neutral,
decode -7%, prefill -6%. The in-memory version costs +2.9 GB of commit, which at ctx 262144 / ubatch
8192 is enough to push production over: prefill fell to 816 t/s and a multi-turn chat died at turn 2
with `bad allocation`. Shipped inert, usable at ctx ≤ 131072, default off. The better design is a
native Q6_K dequant path in the matrix-core kernel rather than twins.

**Wider tiles for the IQ3_S expert gate/up.** The dequantization is paid per tile, so a wider token tile
would amortize it over more WMMAs - but gate and up keep 2 x 64 x BN F32 accumulators a block. BN 256
spills (41.5 ms against 25.2), BN 192 fits only at 4 waves per SIMD and is slower (27.1), BN 64 too
(28.4). Prefetching two steps ahead did nothing for the small tiles and spills the big one.

**Wave-local syncs in the MMB epilogue.** Each wave stages its fragments in its own 1 KB, so the two
block barriers per fragment are more than the epilogue needs. Bitwise the same, and no measurable change
(gate/up 20.9 vs 20.9 ms, down 12.7 vs 12.8). Neither did hoisting the valid-fragment dispatch out of the
IQ4_NL down projection's step loop (12.01 vs 12.01 ms): its tiles are ten steps deep, and its F32 output
write alone is ~11% of it.

**Sparse attention in the MTP draft beside idle conversations.** The draft attends densely over the
whole pool, idle conversations included, so the sparse path looked like a way out: `LLAMA_MTP_QSA_MIN_T=1`
gave 85.5 ms a pass against 85.1 dense (one slot: 82.6 against 81.0).

**Rebuilding the block keys after a conversation moves.** Correct, but a batched rebuild does not round like
the keys built as blocks complete: the moved conversation's second token went from -0.154 to -0.231. The
keys now move with their cells. Tracking "rebuild every key" as one flag for the pool was worse still: it
had to widen the window to the pool, and only a graph of 128+ tokens clears it, so after any restore the MTP
draft viewed the whole pool for the rest of the generation (+5 ms a pass). It is per sequence now.

**Moving conversations through `memory_update`.** Returning FAILED_PREPARE so that `llama_context::decode`
runs `memory_update(true)` and retries is the upstream route for cache maintenance, and it worked, but it
re-reserves the worst-case graph every time: 353 ms for the target. The moves are queued in `init_batch` on
the stream the graphs run on instead.

**Starting a new conversation in the middle of the largest free run.** The first layout of the regions round
gave every conversation room to grow that way, and moved one that ran out of room to a run twice its size.
It spread four conversations over the whole pool, and a step of several conversations views the span from the
first of them to the last: the mixed steps' host inputs took 0.5-0.7 ms more, and the MTP draft's dense
attention read the gaps. Conversations are now packed in order with a fixed room after each - four of ~24K
tokens sit in ~121K cells - and a batch that does not fit has the pool laid out again.

**F16 weights for the routed experts (0.4.3).** gufo, the fastest prefill on this chip (Linux), dequantizes the
expert weights to F16 for its WMMA and keeps the codes in LDS. Tried in glu3 with the same tiles: the output was fine
(not bitwise; the same perplexity was the bar), but glu3 got 5% slower. The dequantization is ~11% of the 2K-token
kernel (switches that skip each part, garbage output: WMMA 22%, LDS fragment reads ~1.1 ms, LDS writes and barriers
~0.5 ms, the skeleton ~1.8 ms), so a cheaper conversion had little to win, and the F16 path's extra LDS traffic cost more.

**Waves along the expert rows.** A wave owning 16 rows, its weights dequantized straight into WMMA registers and the
half-waves' duplicate operands exchanged with `permlanex16`, as gufo's waves along M: correct, but +16% (gate/up) and
+38% (down) at 2K tokens. The activations each wave then reads again outweigh the LDS writes saved.

**BF16 copies of the Q8_0 dense weights for prefill.** +10% slower: the dense GEMMs are bound by memory and LDS, not
by the Q8_0 dequantization, and the copies double their reads. Nor did `LLAMA_MMB_TALL=1` (slower) or wave barriers
in the MMB store epilogue (no change) help.

## Configuration

**A 64 GB carve.** Worse on both axes than 96 GB and now dead: the model does not fit, ~9.8 GB spills
into shared memory, and the driver pages during decode. 839 vs 942 t/s prefill, 49.6 vs 38.6 ms/token
decode, 17-19 vs 26-30 tok/s multi-turn — measured with the 64 GB arm at the *higher* power limit.
The user's own 84K chat: 96 GB 854.0 t/s / 58.5 ms against 64 GB 752.6 / 82.1.

**`parallel > 1` as a default.** Costs ~12 GB: the worst-case graph reserve uses a mixed-sequence
ubatch, which fails the sparse path's single-sequence visibility test and reserves the dense
per-block bias and the dense mask. Default is back to 1. (It remains free throughput for genuinely
concurrent users — see [decode-budget.md](decode-budget.md).)

**`-lzm on`** (mmap-style paging for the PLE table) is 4.2× slower than `-lzm on-direct` here.

**IOMMU off** (halogen reports +13-16% prefill, gfx1151-engine +5%) is not a lever for this stack, and
the GTR9 Pro's BIOS greys the option out anyway. Those engines read their weights in place from host
memory registered with the GPU, the path the IOMMU translates. Here the weights and the KV cache live
in the carve: with the model loaded and 33.6K tokens prefilled, the server's WDDM counters read 84.56 GB
dedicated and 1.62 GB shared (staging and pinned buffers).

**Windows power mode "Best performance", and Memory Integrity (HVCI) off.** Neither shows. With both
changed and the machine rebooted, the same 0.1.8 build: a speculative pass at short context
72.20 / 72.50 / 71.75 ms (median of 68 passes each, three runs) against 72.05 before; a 95.6K-token
real-text prefill 892.9 / 889.7 t/s against 888.3-891.9. The host work these would speed up is either
overlapped with the GPU (prefill) or a few percent of a pass that the kernel calls do not dominate
(decode). Memory Integrity is a security feature, so it is worth keeping on.

**`QSA3_FORCE=1`** is a null test, not a shortcut. It lifts the kernel's `< 128 queries` gate, but the
packed K/V operands it needs are only built under the prefill layout, so the predicate declines
anyway. Perplexity, equivalence and speed all came back identical. Feeding that kernel at decode
would mean maintaining a packed copy of the whole cache incrementally: +6.4 GB at ctx 262144.
Gathering the selected cells for the ordinary attention kernel is what worked instead.

## Upstream

**Moving past the pinned revision.** Upstream HEAD, ten commits later and none of them benchmarked
upstream, measured 752.0 t/s against 810.8 on the same config — and does not compile on Windows. The
pin is deliberate.

## NemoChonk Nano 95B A7B (Tiers 1–3)

Ideas tested specifically on `NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL` (native `MXFP4` MoE, `BF16`
dense + output head) and `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0` on Strix Halo (`gfx1151`). See
[nemochonk-optimizations.md](nemochonk-optimizations.md) for the winning changes and full numbers.

**EXL3 quantization.** Ruled out in favor of native `MXFP4` GGUF + `Q6_K` dense decode twins, which
already preserve native expert precision and fit comfortably inside 96 GB (`~69.7 GiB` at `ctx=32k`
with MTP + vision + compute headroom).

**MTP `draft_max > 2`.** Lowered net throughput compared to `draft_max = 2` (the MTP draft head is
designed for 1–2 speculative steps max). Hard-capped to `2` in `tools/manager.py` and the UI.

**`STRIX_MMB_MXFP4=1` (MXFP4 WMMA prefill in `mmb.cu`).** Regressed prefill by `-4.6%` to `-6.0%`
versus the existing INT8 WMMA `NEMO_MMQ_PAIR` path. Kept gated off (`0`).

**Global Cauchy-Schwarz error bound in `Q4HS_HEAD`.** Overflowed the candidate buffer on 100% of
tokens when applied to NemoChonk's `BF16` output head. Replaced with the statistical bound
`k_sigma * ||e_r||_2 * ||x||_2 / sqrt(K)` (`SIGMA=6.0`, `MARGIN=10.0`), which skips 99.97% of BF16
rows on real tokens with `kld = 0.000000` and 0 overflows.

**Tightening `Q4HS_HEAD` `SIGMA` below `6.0`.** Rejected after `STRIX_HEAD_SCREEN_STATS=1` showed
real tokens already shortlist only `15–67 / 262,144` rows (`0.006%–0.026%`, 0 overflows) at
`SIGMA=6.0, MARGIN=10.0`. Tightening further has no meaningful speed upside and risks dropping tail
logits on high-entropy tokens.

**Enabling `q8_0` KV cache inside NemoChonk's sparse attention path.** Crashed with
`ggml-backend.cpp:348: GGML_ASSERT(buffer) failed` inside `sparse_dec` / `sparse_pre` when
`type_k == GGML_TYPE_Q8_0` (`NEMO_SPARSE_PREFILL=0 NEMO_SPARSE_DECODE=0` ran cleanly at
`pp=330.4 t/s, tg=20.07 t/s`). Sparse attention is now guarded to `GGML_TYPE_F16` KV so `-ctk q8_0`
falls back cleanly to dense flash attention; `F16` KV at `32k` context is only `0.47 GiB` anyway.

**Reordering `build_gdp` (`q, k, v` adjacent + `Q6_K` QKV MMVQ/MMQ fusion).** Valid and clean, but
neutral under HIP graphs (`pp2k 18.87 -> 18.83 t/s`, `pp8k 16.67 -> 16.61 t/s`).

**`mul_mat_vec_q6_K_i8` with 2 rows per wave (`STRIX_MMVQ_Q6K_I8_ROWS=2`).** Slower than 1 row per
wave at `ncols = 2, 3` (`pp2k_dec 34.6 vs 34.1 ms`, `pp8k_dec 35.8 vs 35.1 ms`, `sm_dec 33.9 vs
33.4 ms`). Reverted; `rows_per_wave = 1` with `STRIX_MMVQ_Q6K_I8_MIN_COLS=2` won cleanly.

**Lowering `hc_post_3` to decode (`NEMO_HC_POST3_MIN_T=1`) and `float4`-vectorizing HC kernels
(`NEMO_HC_POST3_VEC=1`, `NEMO_HC_PRE_VEC=1`).** All three were slower than the existing decode path
at matched warm clocks (`pp2k_dec 35.1 / 34.9 / 34.8 ms` vs `34.1 ms` for `q6k_i8_c2`). Vectorizing
`hc_post_3` improved over scalar `hc_post_3` (`35.1 -> 34.9 ms`), but still lost to the default
path. All three probes were reverted (`dsv4-hc.cu` kept at its pre-Tier-3 patched state).

**`rows_per_block = 8` on fused `MXFP4` `W1` (`STRIX_MMVQ_MOE_R4=7`).** Neutral on decode against
`rows_per_block = 4` (`STRIX_MMVQ_MOE_R4=3`): `35.0 vs 34.8 ms` (`pp2k`), `36.0 vs 35.9 ms` (`pp8k`),
`34.8 vs 34.8 ms` (`code`), `34.4 vs 34.4 ms` (`sampled`). Reverted; `STRIX_MMVQ_MOE_R4=3` stays.

**Changing `W2_KM` `NWAVES` from the auto `4/2/1` schedule (`STRIX_W2_KM_NWAVES=2` or `8`).**
- `NWAVES=2` regressed severely across every workload (`pp2k_dec 38.3 vs 34.8 ms`, `-10%` `tg`).
- `NWAVES=8` gave a small solo gain (`-0.3 to -0.6 ms`) but was slightly worse when combined with
  `BATCH=1` (`pp2k_dec 33.8 vs 33.7 ms`, `pp8k_dec 35.1 vs 35.0 ms`) and increased variance on
  `sampled`. Auto `4/2/1` remains the default; `STRIX_W2_KM_NWAVES` is retained only as an override.

**8-way batched channel loads in `W2_KM` (`STRIX_W2_KM_BATCH=2`) vs 4-way (`BATCH=1`).** Both beat
unbatched (`BATCH=0`), and 4-way (`BATCH=1`) won overall with lower register pressure and a simpler
loop (`c_b4_q6k` sum `131.6 ms` vs `c_b8_q6k` sum `131.9 ms`, faster `code`/`sampled` `tg`). Kept
`BATCH=1` as default (`BATCH=2` remains available as an override).

## GUFO v0.45.0 Phase 1 experiments (2026-12-30)

**Setting `GPU_MAX_HW_QUEUES=3` or `4`.** Regressed prefill on both Qwen4-35B-A3B (`Q4_K_M`) and
NemoChonk Nano (`UD-Q8_K_XL`) in bracketed `llama-bench` (`-p 2048 -n 128 -r 3`): Qwen4
`2020.7 -> 1952.1 (-2.5%) / 1956.0 (-2.3%) -> 1985.5`, NemoChonk `1213.8 -> 1160.5 (-4.4%) /
1188.8 (-2.1%)`. Not added to `tools/manager.py`.

**`Q1S_V2` draft head at `K_sketch=1536`.** Cut draft latency `-1.75 ms/pass` (`10.5 -> 8.75 ms`)
and VRAM `-48 MiB`, but `STRIX_Q1S_CHECK=1` top-1 recall dropped from `16/16` to `13/16` (3 misses)
and MTP acceptance slipped (`64.9% -> 63.8%` prose, `62.4% -> 60.4%` code). Kept `Q1S_V2` at
`K_sketch=2048` instead (`16/16` recall, `-32 MiB`, `draft 10.2 -> 8.9 ms`, `+0.23%` prose /
`+1.26%` code `tg`). `V2 K=3072` was also slower than `V2 K=2048` (`draft 9.6-9.7 ms`, `97 MiB`).

**XOR LDS swizzle (`chunk ^ (row & 7)`) across `mmb.cu` GEMM kernels (`STRIX_MMB_SWZ=1` and `2`).**
Measured at full clocks (`-p 2048,4096 -n 128 -b 2048 -ub 2048 -r 3`):
- NemoChonk (`UD-Q8_K_XL`): `0a 1236.0/1170.2 -> swz1 1132.8/1090.4 (-7.1%/-5.7%) -> swz2 1146.2/1093.2 (-6.0%/-5.5%) -> 0b 1201.9/1143.1`
- Qwen4-35B-A3B (`Q4_K_M`): `0a 2129.4/2028.2 -> swz1 1990.3/1909.0 (-3.2%/-3.5%) -> swz2 1966.1/1897.1 -> 0b 1984.4/1929.5`
- Gemma 4 26B A4B (`UD-Q4_K_XL`): `0a 2069.5/1885.5 -> swz1 2030.4/1868.9 (-1.1%/-1.1%) -> swz2 2031.6/1875.9 -> 0b 2036.1/1895.5`
Staging quantized rows via `uint32_t tmp[32]` added register pressure; `swz2` (`glu3` direct swizzle +
dead `grid16` trim) also trailed `swz0` on Qwen4 and Gemma 4. Reverted all `SWZ` edits from `mmb.cu`.

**Extending `mmb_pad_ld` to `K=3072` and threading `ldx` into routed `glu3` (`STRIX_MMB_GLU_PAD`).**
- `K=3072` on NemoChonk (`tg ~31.55`): `0a 1284.5/1212.3 -> 1 1197.1/1146.9 -> 0b 1211.6/1153.8` (`-1.2%/-0.6%` even vs cooler `0b`). Dropped `3072`; kept `K=2560` only (`+3.3%/+4.4%` on Qwen3.8-Flash-Next `IQ4_XS`: `205.7/195.1 -> 215.0/208.1 -> 210.6/203.7`).
- `STRIX_MMB_GLU_PAD` on warm Qwen4 (`K=2048`): `0b 1970.2/1892.6` vs `1 1949.7/1890.4` and `1b 1958.9/1901.8` (flat, `-0.8%/+0.2%`). Reverted all `GLU_PAD`/`ldx` plumbing from `mmb.cu`.

**NemoChonk `batch/ubatch = 4096` vs `2048`.** Regressed prefill on both `llama-bench` and MTP
`llama-server` (`ctx=32768`, `prose:4096,code:4096`, `n_predict=256`):
- `llama-bench`: `pp4096 361.2 -> 338.9 (-7.0%) -> 367.3`, `pp8192 357.4 -> 334.3 (-6.7%) -> 359.3` (note: low-clock state, `tg128 ~12.6`).
- `llama-server` (full clocks, `draft=9.2-9.4 ms`, `dec=100.5-102.0 ms`): `prose pp 335.8 -> 303.2 (-9.8%) -> 336.5`, `code pp 335.3 -> 307.5 (-8.8%) -> 339.4`, and code acceptance dipped `71.0% -> 67.6%`. Kept `batch=2048, ubatch=2048` in `tools/manager.py`.

## Tier 1 + Tier 2 overnight experiments (2026-12-31, locked clocks)

Note: these runs were executed under Windows lock-screen clock capping (`LockApp.exe`, AC plugged in, ~2.1× slower MCLK / ~3.3× slower SCLK than Turbo). All comparisons used tight `base0 -> cand -> base1` brackets; entries marked "Turbo re-check" should be re-measured on unlocked Turbo clocks before dismissing permanently.

**`STRIX_FA_WMMA_512=1` / `2` and `STRIX_MMVQ_MOE_R4=2` (Stage 0).** Neither beat defaults; kept off.

**`rb2` / `rb3` FWHT RaBitQ `lm_head` screening (`head-screen-q4.cu`, `margin=10.0, sigma=6.0`).** Residual RMS (`0.186` for `rb3`, `0.343` for `rb2` × `sigma_w`) is ~3.5–6× larger than `Q4_G32` (`~0.055 × sigma_w`), shortlisting `41K–260K` rows and overflowing `Q4HS_MAX_CAND=32768`, forcing a full exact fallback scan on top of the RaBitQ scan:
- `gemma4` (`Q4_0`): `off 29.26` vs `rb3 25.61 (-12.5%, ovf=1, DIFF)` vs `rb2 26.60 (-9.1%, ovf=1, DIFF)`.
- `medgemma` (`Q8_0`): `q4 19.32` vs `rb3 17.98 (-6.9%, ovf=1)` vs `rb2 18.24 (-5.6%, ovf=1)` (exact).
- `nemo` (`BF16`): `q4 15.23` vs `rb3 14.44 (-5.2%, ovf=1)` vs `rb2 13.22 (-13.2%, ovf=1)` (exact).
Reverted permanently; exact `Q4_G32` `Q4HS` remains enabled for `Q8_0`, `BF16`, and `Q6_K` (`Q4_0` stays unscreened).

**`K2`: `Q1S_V2` (`K_sketch=1024`) draft head on `gemma4-assistant` (`q1s-head.cu`).** Gemma 4's draft head (`134 MiB` at `Q4_0`/`IQ4_XS`, `K=1024`) has 3× less bandwidth headroom than NemoChonk's `Q8_0` head (`K=3072`), so the 33 MiB sketch + fill + 2048-row rescore kernels did not beat the native/twin path at locked clocks:
- `medgemma` MTP (`Q8_0` draft vs `IQ4_XS` twin): `draft 12.40/12.30 -> 14.70 ms (+2.35 ms, +19.0% slower; min 12.00/11.90 -> 14.00 ms)`, `tg 28.21/28.88 -> 27.94 t/s (-2.1%)`, target greedy text `EXACT MATCH`.
- `gemma4` MTP (`Q4_0` draft): `draft 12.20(sd=1.50)/11.25(sd=0.62) -> 11.10(sd=0.47) ms (min 11.00/8.70 -> 10.60 ms)`, neutral/noise, target greedy text `EXACT MATCH`.
Reverted (`q1s-head.cu`, `gemma4-assistant.cpp`, `llama-model.cpp`). **Turbo re-check note:** unlocked Turbo has ~1.57× more ALU-to-bandwidth headroom (3.3× SCLK vs 2.1× MCLK), so `Q1S_V2` on `Q4_0` draft could be revisited on Turbo clocks if desired.

**`K4`: Shared KV storage for Gemma 4 26B-A4B (`llama-kv-cache.cpp`, `gemma4.cpp:258-274`).** Gemma 4 26B-A4B has `shared_kv_layers=0`, and K (weighted `attn_k_norm + RoPE`) and V (unweighted `rms_norm`, no RoPE) are mathematically asymmetric and cannot share KV cache tensors.

**`K5`: WMMA `lightning-indexer`.** Already implemented in the baseline tree.

**`K6`: Split-KV in `qsa.cu` for NemoChonk decode.** `nemochonk.cpp:501,507` dispatches `ggml_flash_attn_ext_gather` for decode (`n_tokens < 128`); `qsa3_attn<16>` is prefill-only (`n_tokens >= 128`, already launching `>= 32` workgroups). Not applicable to NemoChonk decode.

**Gemma 4 26B trailing-layer token crop (`shared_kv_layers=0`).** Not applicable when no layers share KV.
