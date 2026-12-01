# Softmax RegBase walkthrough

[Русский сценарий](DEMO_STORY_RU.md) · [Setup and reports](README.md) · [Open the profiling viewer](https://profiling-report.vercel.app/?locale=en)

Softmax subtracts the row maximum, exponentiates the shifted values and divides by their sum. The demo follows all eight implementations on the same FP32 input, `32 × 2048`. Each of four AIV blocks processes eight rows. The timing comparisons below use simulated kernel clocks.

December 1, 2026, CANN `20261125000323343` and NPUSim `7cac6a5`. All eight reference checks passed. In this recording, `4_pipeline` is fastest at **5,233 clocks**.

| Variant | Clocks | vs. previous | VF total | MTE2 / MTE3 | AIV0 overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0_membase` | 13,253 | — | 160 | 4 / 4 | 1.44% |
| `1_vf_fused` | 6,942 | -47.6% | 96 | 4 / 4 | 33.33% |
| `2_binary_fold` | 6,131 | -11.7% | 96 | 4 / 4 | 44.60% |
| `3_multi_row` | 5,478 | -10.7% | 48 | 4 / 4 | 29.66% |
| `4_pipeline` | 5,233 | -4.5% | 48 | 4 / 4 | 33.01% |
| `5_bigtile` | 5,731 | +9.5% | 48 | 2 / 2 | 16.30% |
| `6_merged_vf` | 5,774 | +0.8% | 16 | 2 / 2 | 13.13% |
| `7_merged_vf_direct` | 5,353 | -7.3% | 16 | 2 / 2 | 15.21% |

Open the report in the viewer, choose **Timeline**, and compare the same AIV0 MTE2, PUSHQ and MTE3 lanes. Use **Report statistics → Performance analysis** for hints. DMA counts and bytes in this story are for core 0 / AIV0. VF totals span four AIVs.

## 0 → 1 — from MemBase operators to three RegBase passes

The baseline calls the MemBase vector APIs for maximum, subtraction, exponentiation, sum and scaling. It materializes intermediate values in UB and reads the maximum and denominator from scalar code. The RegBase version uses three explicit VFs per row. The first computes the maximum, the second writes exponentials and computes the sum, and the third loads the sum and normalizes. Inspect PUSHQ and the vector lanes alongside the identical two-row DMA tiles.

![RegBase timeline from case 1](figures/01-regbase-vf.png)

**Measured.** 13,253 → 6,942 clocks (-47.6%).

![Baseline timeline](figures/00-membase.png)

## 1 → 2 — split one row into independent reduction chains

Binary fold puts alternating chunks of the same row into separate accumulators, then merges them before the horizontal reduction. This shortens the accumulator dependence chain for max and sum. Each row still uses three VF calls and the DMA tile still spans two rows. Compare vector execution and PMU stalls with the same DMA schedule.

**Measured.** 6,942 → 6,131 clocks (-11.7%). Across all four AIVs, VF dispatches changed from **96 to 96**.

![Binary-fold timeline and hints](figures/02-binary-fold.png)

## 2 → 3 — work on two different rows at once

The two independent chains now represent separate rows. Each row gets its own max and sum, and the three VF calls cover the pair. Compare the number of VF dispatches in PUSHQ and verify that the number of MTE2 and MTE3 transfers stays fixed.

**Measured.** 6,131 → 5,478 clocks (-10.7%). Across all four AIVs, VF dispatches changed from **96 to 48**.

![Two-row VF grouping](figures/03-multi-row.png)

## 3 → 4 — prefetch the next two-row tile

Case 4 loads the first tile before the loop. Each iteration submits the next tile to the alternate X buffer before computing the current tile. Use the overlap metric and the MTE2 / vector tracks to see whether the earlier submission creates useful overlap. The grid and bytes moved stay the same.

**Measured.** 5,478 → 5,233 clocks (-4.5%). AIV0 MTE2–vector overlap changed from **29.66% to 33.01%**.

![Prefetch timeline](figures/04-prefetch.png)

## 4 → 5 — return to the case 3 schedule with four rows per DMA tile

Case 5 returns to the non-prefetch loop, doubles the input and output tile from two rows to four, and broadcasts normalization scalars with register operations. The two-row VF grouping remains. On the same AIV, compare **four to two** MTE2 and MTE3 transfers and **64 KiB** in each direction across both cases. The change combines tile sizing with the switch away from the case 4 prefetch experiment.

**Measured.** 5,233 → 5,731 clocks (+9.5%). Overlap fell from **33.01% to 16.30%**, and kernel time increased with fewer transfers. The same case 5 also takes 4.6% more clocks than case 3. Across all four AIVs, VF dispatches changed from **48 to 48**.

![Four-row DMA tiles](figures/05-bigtile.png)

## 5 → 6 — combine three calls and recompute exponentials

The new two-row VF keeps both reductions in registers and replaces three `asc_vf_call` calls with one. To avoid a store-to-load dependency inside that call, it recomputes the shifted exponentials during normalization. Compare VF dispatches and total clocks. The same bytes move through DMA.

**Measured.** 5,731 → 5,774 clocks (+0.8%). Across all four AIVs, VF dispatches changed from **48 to 16**.

## 6 → 7 — call the merged VF directly and reload exponentials

The caller now invokes the merged VF directly. It stores exponentials to UB and uses `LocalMemBar<VEC_STORE, VEC_LOAD>` before reloading them for normalization. This replaces recomputation with a synchronized store/reload. Check the kernel clocks and MTE2–vector overlap together.

**Measured.** 5,774 → 5,353 clocks (-7.3%). Across all four AIVs, VF dispatches changed from **16 to 16**.

![Direct merged VF](figures/07-direct.png)

## Verification and coverage

The original MemBase produced NaNs in this simulator. Half the output failed comparison.
Case 0 was recorded after adding a `V → S` wait before scalar reads of the
vector reductions. The absolute tolerance stayed at `1e-3`. The sync
detector reports 128 findings for the patched MemBase. The archive retains
the console and detector logs.

The reports include per-address SIMD sampling, Roofline and Speed of Light.
UB Bank Conflicts contains zero rows. The transitions above use DMA, VF
dispatches, overlap and kernel clocks as their primary checks.
