# Experiments

Summary of the optimization attempts behind the current [performance notes](speed.md). Figures are copied from the original log.

Early rows used different model files, so compare within a row, not with the README.

| Try | Result | Adopted |
| --- | --- | :---: |
| 13-type templated 32-lane cooperative 2-row GEMV | Decode 21.30 → 25.30 tok/s (+18.8%) | Yes |
| Q8_1 + RDNA4 sudot4 + LDS-LUT + 8-wave/WG + fused QKVG/Attention-Gate/FFN-SwiGLU + RP2_IQ1 | Decode 44.90 tok/s; IQ1 repack 269 → 477 GB/s | Yes |
| Pure F32 activations + LDS-LUT microbenchmark, without Q8_1 | Max ~38–40 tok/s (431.6 GB/s limit); did not reach 46.7 tok/s | No |
| Multi-stream HIP Graph fork/join | 42.89 → 22.12 tok/s (-48%) | No |
| Bundled decode micro-optimizations: 16 KB iq1s_grid LDS, RP3 repack, Zero-LDS sign, KSPLIT=2, 16-lane-per-SB, all-type 2rpw, 4rpw FFN | All slower: IQ1 269 → 210 GB/s; RP3 43.54 → 42.79; Zero-LDS+KSPLIT=2 43.58 → 41.12; 16-lane 372 vs 414 GB/s; 2rpw 44.36 → 42.01 | No |
| int2-vectorized QKVG + single-xq-loop FFN SwiGLU + Q3_K 2rpw Up + 256t quantize_q8_1 | Decode 45.45 tok/s (+0.55 tok/s) | Yes |
| 4-superblock/wave dot_sb32_q8_1 | Decode 49.02 tok/s; IQ4_XS output.weight 700.0 GB/s | Yes |
| 40 KB LDS double-buffered 128×128×32 WMMA | WMMA 475 → 660 ms; pp2638 936.0 tok/s | No |
| 115 TFLOPS 128×128×64 interleaved-prefetch WMMA + WMMA FlashAttention-2 + F16 direct-output fusions + chunk=3072 | pp643 1,228.2, pp2638 1,540.0 tok/s; decode 49.10 tok/s | Yes |
| DFlash-2 + Tile16/WMMA16 verify + HIP Graph (Stages 1–3) | Code 32.29 → 121.83 → 168.87 tok/s; Stage 2 verify 43.9 ms; 3/3 256/256 exact | Yes |
| 15-node tree draft instead of single-line chain | Code 104.49 tok/s (+33.9%); tree == linear 256/256 | Yes |
| IU8 prefill WMMA + 128×128×128 0-spill + direct int8 output fusion | pp2638 1,539.1 → 1,743.6 → 2,194.4 tok/s (+42.6% vs FP16) | Yes |
| IU8 WMMA16 verification | Verify -5.97 / -5.76 / -5.61 ms/r (ko/en/code); code 188.13 tok/s | Yes |
| IL verify layout + FFN gate/up fusion + tree attention permlane | Verify 35.21 → 32.15 ms/r; code 84.96 → 91.51 tok/s | Yes |
| Alternative tree-attention groupings (prefix KV sharing, H=16, 16-lane/query, exp2 branch, 2-position prefetch, KCHUNK=64) | 4.04/4.52, 3.82, 3.93, 3.76, 3.62, 6.80 ms; slower than 2.69 ms | No |
| Decode without a draft: one weight-product kernel for all types, up to 4 matrices per launch | 46.2 → 49.6 tok/s, same bits | Yes |
| Warm the last-level cache for the next product from a second stream, 8 workgroups that touch one word per cache line | 49.6 → 54.7 tok/s, same bits | Yes |
| The same warmer with more workgroups, or with groups that read as fast as they can | Slower than 8 light ones: the small kernels wait for single VRAM reads | No |
| Second stream on any hardware queue | Same queue 62 ms per token; same compute pipe +1.4 ms; needs a queue that passes a two-way timing check | No |
| Read all inputs first in attention (16 rows at a time) and post-norm | 54.7 → 56.1 tok/s, same bits | Yes |
| Instruction prefetch in short kernels (`s_prefetch_inst` after setting MODE.SCALAR_PREFETCH_EN; without that bit it does nothing) | 56.1 → 57.7 tok/s, same bits | Yes |
| QK norm, RoPE and KV write inside the attention kernel | 58.0 → 58.1 tok/s, same bits | Yes |
| Step input and token through mapped host memory instead of copies | 58.2 → 58.8 tok/s, same bits | Yes |
| Draft check: int8 activations in blocks next to each other, one weight-product kernel with up to 4 matrices per launch, small steps merged, one graph; the same kernels for DFlash-2 | 36 prompts: code 114.6 → 164.0, English 100.7 → 142.3, Korean 89.6 → 127.9 tok/s, together with the next row | Yes |
| Draft tree grown by fitted chances of acceptance instead of the drafter's own | Part of the row above | Yes |
| Block scales of IQ2 and Q3_K rounded into the int8 weights | Check 20.65 → 20.4 ms, but fewer drafts accepted: 4.03 → 3.68 tokens per round (`code-01`), 3.79 → 3.45 (`en-02`) | No |
| All steps of a check in one launch that stays on the GPU, instead of a graph | Code 160.2 → 153.6 tok/s, same tokens | No |
| Trees of 24 or 32 tokens | Simulated: about 7% more tokens per round for 32, but a second WMMA pass per block | No |
| Short list for the output matrix from a 1-bit copy or a low-rank projection | 1-bit finds the best token in its first 256 rows 80.6% of the time; low rank is far worse | No |
| Continue the draft tree from earlier places in the text that end the same way (3 to 16 tokens), together with DFlash-2 | Not built: over the same 36 prompts, where the drafter gave that token under 5%, it was right 16 times in 266 | No |
| Output matrix for drafts: the high two bits of its IQ4_XS codes pick 64 tiles of 16 tokens per position, only those are multiplied in full | Proposal 4.23 → 3.61 ms, check 20.58 → 20.13 ms; code 164.4 → 171.6 tok/s. The best token was never missed over 4 prompts; +0.35 GiB | Yes |
| Draft tree scored with the target's answers for the previous tree (same position, or after the same token), as a multinomial fit | 768 tokens: code 177.4 → 180.4, Korean 135.9 → 142.7 tok/s. No gain on code at 256 tokens. Simulated with other prompts than those of the fit: 2.3% (code) to 4.5% (Korean) more tokens per round | Yes |
| Accepted tokens go into DFlash-2 inside the proposal graph, one launch for the KV rows of all layers, columns shared by more small matrices | Round 24.35 → 24.1 ms together | Yes |
| Last kernel of a step writes a flag that the host polls, instead of waiting for the runtime | About 0.1 ms per round, for a busy CPU core | No |
| Draft rounds after a 2,638-token prompt with VRAM nearly full (WSL2, DFlash-2 and the default prefill chunk) | Some buffers move to system memory: a round takes 32.5 instead of 28.8 ms. Which ones move changes with the size of the buffers | Open |
| Coarser DFlash-2 weights: feed-forward Q3_K, Q2_K; everything Q3_K with a Q2_K output matrix | Proposal 4.2 → 3.84, 3.50, 3.35 ms, but 4.19 → 4.13, 3.94, 3.84 tokens per round | No |
| Prefetch weights into the L2 cache 2 to 8 blocks ahead | Check 20.4 → 20.9 to 21.1 ms | No |
| Candidates from a table of what followed each 1 to 3 tokens so far, next to DFlash-2 | Simulated: no gain on code, 1 to 2% on English and Korean | No |
