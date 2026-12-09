# Softmax RegBase walkthrough

[Русский сценарий](DEMO_STORY_RU.md) · [Setup and report downloads](README.md) · [Open the profiling viewer](https://profiling-report.vercel.app/?locale=en)

Softmax subtracts each row’s maximum, exponentiates the shifted values and divides by their sum. The eight Ascend950 timing-simulator recordings use the original FP32 **256 × 2048** input, with **32 active AIV blocks** of eight rows. The December 2, 2026 run used CANN `20261125000323343`, NPUSim `9d6bfb8` and `-O3 -g`. Every variant passed the same NumPy reference check with absolute tolerance `1e-3`.

| Variant | Kernel clocks | Change from previous | VF calls across 32 AIVs | MTE2 / MTE3 copies on core 0 / AIV0 |
| --- | ---: | ---: | ---: | ---: |
| `0_membase` | 13,762 | — | 1,280 | 4 / 4 |
| `1_vf_fused` | 8,328 | −39.5% | 768 | 4 / 4 |
| `2_binary_fold` | 7,959 | −4.4% | 768 | 4 / 4 |
| `3_multi_row` | 7,035 | −11.6% | 384 | 4 / 4 |
| `4_pipeline` | 7,244 | +3.0% | 384 | 4 / 4 |
| `5_bigtile` | 7,484 | +3.3% | 384 | 2 / 2 |
| `6_merged_vf` | 6,919 | −7.5% | 128 | 2 / 2 |
| `7_merged_vf_direct` | **6,521** | **−5.8%** | 128 | 2 / 2 |

Variant 7 is fastest in this run. It takes **52.6% fewer clocks than MemBase** and **10.0% fewer than variant 4**. Kernel clocks come from `kernel_info.kernel_total_clocks` in each `summary.json`. The paired timelines plot selected events from the archived core 0 / AIV0 traces on a shared time scale. Their timestamps are local to the trace. Memory topology request counts cover the full report, while the UB heatmaps show the address footprint of the selected AIV. The viewer’s grid hint counts physical core IDs. This recording has 16 such IDs with two active AIVs each.

## 0 → 1 · Fuse MemBase operations into three RegBase passes

**What points to the change.** In report 0, **Report statistics → Performance analysis** flags `send_stall` at **49.4%** of optimal slots on **core 5 / AIV1** and suggests reducing subcore communication. In **Source**, find `ReadReduction(reduce)`. The scalar pipeline waits for the vector pipeline to write each reduction result into UB, then reads it before the next row operation. Keeping more work in a VF can reduce those handoffs.

![Report 0 Performance analysis, send-channel backpressure on core 5 / AIV1](figures/full-shape/hint-0.png)

**What changed.** Variant 1 groups row max, exponentials plus sum, and normalization into three explicit RegBase VFs. On core 0 / AIV0, **PUSHQ** shows **40 → 24** VF calls. DMA keeps four loads and four stores. The kernel falls from **13,762 to 8,328 clocks**.

![Full-shape Timeline, report 0 above report 1](figures/full-shape/timeline-0-to-1.png)

In **Compute load analysis**, select **Vector 0**. Scalar active time drops from **31.81% to 11.27%**, while Vector rises from **29.39% to 47.17%**. In **Memory load analysis → Number of requests**, the **UB → Vec** edge drops from **57,975 to 42,579** requests and **Vec → UB** from **42,496 to 33,280**, with **128** requests from L2 to UB in both reports. Click **UB** and select **Core 0 · AIV0 UB**. The used footprint changes by only two 128-byte cells, from **515 to 513**. Fusion chiefly changes how often the buffers are accessed.

![Reports 0 and 1 side by side, Compute load analysis for Vector 0](figures/full-shape/compute-0-to-1.png)

<details>
<summary>Memory topology and UB heatmaps for reports 0 and 1</summary>

![Report 0 topology and UB heatmap before fusion](figures/full-shape/ub-0.png)

![Report 1 topology and UB heatmap after fusion](figures/full-shape/ub-1.png)

</details>

## 1 → 2 · Split the reductions into two independent accumulators

**What points to the change.** Report 1’s **Performance analysis** flags `vloop_iteration_change_stall` at **36.4%** on **core 21 / AIV0** and suggests unrolling. In **Source**, follow `maxReg` and `sumReg`. Each update depends on the previous iteration’s value. That dependency suggests using two accumulators when unrolling.

![Report 1 Performance analysis, vector loop iteration switches on core 21 / AIV0](figures/full-shape/hint-1.png)

**What changed.** Variant 2 accumulates even and odd chunks separately and combines them before the horizontal reduction. The VF launch count stays at **768**. In **Timeline → Details**, the first max VF on core 0 / AIV0 (`0x268` in report 1 and `0x2a8` in report 2) falls from **117 to 81 ns**, while Exec IPC rises from **0.596 to 0.804**. Kernel time falls from **8,328 to 7,959 clocks**.

![Full-shape Timeline, report 1 above report 2 with the max VF lane](figures/full-shape/timeline-1-to-2.png)

## 2 → 3 · Process both rows of a DMA tile in each VF pass

**What points to the change.** In report 2, **Performance analysis** flags `idu_instr_stall` at **18.9%** on **core 16 / AIV0** and suggests improving code density. In **Source**, the group beginning with `asc_vf_call<VfReduceMax1RowBF>` does one row at a time. Select an MTE2 copy in **Timeline → Details → Parameter**. Its two 8 KiB bursts show that both rows already arrive in the same DMA tile. The two independent accumulators can now work on different rows.

![Report 2 Performance analysis, instruction fetch stall on core 16 / AIV0](figures/full-shape/hint-2.png)

**What changed.** Variant 3 keeps a separate maximum and sum for each row and runs max, exp/sum and normalization once per pair. On core 0 / AIV0, **PUSHQ** drops from **24 to 12** VF events with the same four MTE2 loads. Across the kernel, **768 → 384** VF calls take **7,959 → 7,035 clocks**. The first max VF’s Exec IPC rises from **0.804 to 0.982** in **Details**. It now covers two rows and lasts about **118 ns**.

![Full-shape Timeline, report 2 above report 3](figures/full-shape/timeline-2-to-3.png)

<details>
<summary>3 → 4 · Prefetch the next tile (+3.0% kernel time)</summary>

**What points to the change.** Select an MTE2 wait on the **BUBBLE** lane in report 3. **Details** classifies it as `d_mte2_implicit`: the vector pipeline is waiting for input while MTE2 is busy. The hint recommends overlapping the load with vector work. Variant 3 already has alternating input buffers, which provide a place to put the next tile.

**What changed.** Variant 4 loads the first tile before the loop and submits the next load into the alternate buffer before computing the current tile. On core 0 / AIV0, classified MTE2 waits drop from **three events totaling 555 ns** to **one event of 198 ns**. The measured **MTE2/VEC overlap falls from 30.69% to 27.58%**, and the whole kernel grows from **7,035 to 7,244 clocks**. Counts and bytes transferred are the same. The change removes parts of this local wait without reducing the full kernel time.

![Full-shape Timeline, report 3 above report 4 with classified MTE2 waits](figures/full-shape/timeline-3-to-4.png)

![Reports 3 and 4 side by side, Compute load analysis for Vector 0](figures/full-shape/compute-3-to-4.png)

</details>

<details>
<summary>4 → 5 · Double the DMA tile to four rows (+3.3% kernel time)</summary>

**What points to the change.** Click the first MTE2 `MOV_SRC_TO_DST_ALIGNv2` in report 4. **Details → Parameter** shows `burst_number=2`, `burst_length_bytes=8192`, `processed_bytes=16384`. Each block processes eight rows. Grouping copies in pairs can reduce the transfer count.

**What changed.** Variant 5 doubles the tile, broadcasts normalization scalars with register operations and returns to a loop without prefetch. Each VF group still handles two rows. The first MTE2 copy now has **four 8 KiB bursts**. Each direction goes from **four 16 KiB copies to two 32 KiB copies** per AIV. In **Memory load analysis → Number of requests**, L2 to UB falls from **128 to 64** for the report. The UB heatmap on core 0 / AIV0 grows from **513 to 1,025 cells**. Core 0 / AIV0 MTE2/VEC overlap falls from **27.58% to 16.57%** and the kernel grows from **7,244 to 7,484 clocks**. Tile size and scheduling changed together.

![Full-shape Timeline, report 4 above report 5](figures/full-shape/timeline-4-to-5.png)

![Report 4 topology and UB heatmap with a two-row tile](figures/full-shape/ub-4.png)

![Report 5 topology and UB heatmap with a four-row tile](figures/full-shape/ub-5.png)

</details>

## 5 → 6 · Merge the three VF passes

**What points to the change.** In report 5, **PUSHQ** still shows **12** VF events on core 0 / AIV0. In **Source**, find the three calls starting at `asc_vf_call<VfReduceMax2Row>`. They share the input, output and reduction state. **Memory load analysis → Number of requests** shows **33,024** Vec-to-UB requests and **64** from L2 to UB for the report. Keeping the reduction state in registers across the passes can eliminate intermediate writes.

![Report 5 Source, three calls per row pair](figures/full-shape/source-5.png)

**What changed.** Variant 6 merges max, exp/sum and normalization into one VF per pair. It recomputes the exponentials during normalization to avoid storing and reloading them. **PUSHQ** shows **12 → 4** VF calls on core 0 / AIV0. Vec-to-UB requests fall to **24,576**, and L2-to-UB requests stay at **64**. The kernel goes from **7,484 to 6,919 clocks** despite the extra exponentials.

![Full-shape Timeline, report 5 above report 6](figures/full-shape/timeline-5-to-6.png)

![Reports 5 and 6 side by side, memory topology request counts](figures/full-shape/requests-5-to-6.png)

## 6 → 7 · Reuse the exponentials inside the merged VF

**What points to the change.** In report 6, find `uint32_t n3 = n` in **Source**. The previous loop already computed the shifted exponentials to accumulate the sums. The normalization loop loads the inputs again and repeats subtract and exp for both rows. In **Timeline**, the **RVECEX** lane records **512 `RV_VEXP`** on core 0 / AIV0. The repeated computation is the opportunity.

![Reports 6 and 7 in Source, recomputation above and UB reuse below](figures/full-shape/source-6-to-7.png)

**What changed.** Variant 7 calls the merged VF directly, saves the exponentials in the existing output buffers and reloads them after `LocalMemBar<VEC_STORE, VEC_LOAD>`. **PUSHQ** keeps four VF calls on core 0 / AIV0. `RV_VEXP` halves to **256** and four `RV_SMEM_BAR` events appear. The kernel falls from **6,919 to 6,521 clocks**. Direct invocation and reuse changed together.

![Full-shape Timeline, report 6 above report 7 with RV_VEXP and RV_SMEM_BAR](figures/full-shape/timeline-6-to-7.png)

**What it costs in UB.** Reports 6 and 7 touch the same **1,024 cells (128 KiB)** on core 0 / AIV0. In the topology’s **Number of requests**, Vec to UB rises from **24,576 to 32,768** for the report. L2 to UB stays at **64**. The trade is more access to the existing buffers in exchange for fewer exponentials and lower kernel latency.

![Report 6 topology and UB heatmap before reusing exponentials](figures/full-shape/ub-6.png)

![Report 7 topology and UB heatmap after reusing exponentials](figures/full-shape/ub-7.png)

## Baseline verification

Variant 0 includes the [scalar synchronization fix](membase-scalar-sync.patch). The sync detector flags **512 redundant `SET_FLAG`** and **512 redundant `WAIT_FLAG`** instructions in this recording. The data race detector reports zero findings for all eight variants.
