# Softmax RegBase walkthrough

[Русский сценарий](DEMO_STORY_RU.md) · [Setup and reports](README.md) · [Open the profiling viewer](https://profiling-report.vercel.app/?locale=en)

Softmax subtracts the row maximum, exponentiates the shifted values and divides by their sum. The demo follows all eight implementations on the same FP32 input, `32 × 2048`. The upstream sample uses `256 × 2048` and 32 AIV blocks. For the memory-limited recording I reduced the row count to 32 to collect instruction traces and PMU data across eight variants. This keeps the original row width and eight rows of work per AIV block while reducing the grid to four blocks. Peak process-tree RSS was 5,388–5,402 MiB. The ranking below applies to this four-block run. The original 32-block shape was not measured.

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

Open the named `.npu-rep` from the archive index before each step. The captions identify the open report. **Source** shows executed code and its instruction counters. **Timeline** shows when work ran on each pipeline. DMA and overlap figures below refer to core 0 / AIV0. VF totals count all four AIV blocks. The clock deltas compare adjacent recordings.

The paired **Timeline** screenshots show selected events from the archived core 0 / AIV0 traces (`records/<variant>/core_0/`) in the web viewer. The **Before** and **After** headings name the two reports. Both panels repeat the same horizontal scale. The viewer sets zero to the earliest displayed event in each pair. The counts in parentheses refer to the displayed events.

## 0 → 1 · Fuse MemBase operations into three RegBase passes

**Where to look.** In report `0_membase`, open **Source** and search for `AscendC::ReduceMax(reduce`. The two reductions each have a vector-to-scalar wait and scalar read. Between them the code separately subtracts the maximum and computes the exponentials. Those boundaries point to a way to remove intermediate UB traffic and scalar handoffs.

![Source in 0_membase, the patched baseline](figures/00-membase.png)

*Report 0, before the change. Follow the two `ReadReduction(reduce)` calls on lines 96 and 106 to the helper on lines 77–83.*

**Performance analysis → send-channel backpressure.** In report 0, the PMU hint attributes **45.1% of optimal slots** to `send_stall` on core 0 / AIV0 and suggests reducing subcore communication. That directs attention to handoffs between separate MemBase operations. Fusion is the experiment suggested by those handoffs in Source and the volume of UB traffic. In report 1, the matched AIV0 PMU counter falls to **9.8%**. The baseline also flags **1.44%** VEC/MTE2 overlap, a lead for the scheduling experiment in step 3 → 4.

![Report 0 Performance analysis, send-channel backpressure and low overlap](figures/hints-0-performance.png)

**What changed.** Three explicit RegBase VFs handle max, exponentials plus sum, and normalization. DMA still transfers two rows at a time. Kernel time falls from **13,253 to 6,942 clocks (−47.6%)**, with **160 → 96** VF executions.

![Timeline 0 → 1 · Fewer VF calls with the same DMA count](figures/timeline-0-to-1.png)

**Timeline 0 → 1.** Compare the two **PUSHQ** lanes. The AIV0 trace shows **40** VF events for MemBase and **24** for RegBase. Both variants keep four **MTE2** loads and four **MTE3** stores.

**Compute load analysis → Vector 0.** Before fusion, Scalar is active **34.09%** of the time and Vector **30.54%**. That is a reason to inspect scalar handoffs inside a row. After fusion, Scalar falls to **12.93%** and Vector rises to **56.58%**, alongside the drop in kernel clocks. These percentages measure active time for each unit.

![Compute load analysis in report 0, before RegBase fusion](figures/metrics-0-compute.png)

**Memory topology → UB heatmap.** Open **Report statistics → Memory load analysis**, click **UB** and select **Core 0 · AIV0 UB**. The map changes from **515 to 513 of 2,048 cells**. Two 128-byte cells disappear, so the touched address footprint changes only slightly. Switch the diagram to **Number of requests** to see the larger change: **UB → Vec** falls from **7,245 to 5,450** and **Vec → UB** from **5,312 to 4,160**, with **16** requests on **L2 Cache → UB** in both reports. The counters support the original fusion hypothesis: the same external input needs fewer local requests.

![Report 0, Memory topology and the 515-cell UB heatmap before fusion](figures/ub-heatmap-0.png)

![Report 1, fewer UB requests with a 513-cell footprint after fusion](figures/ub-heatmap-1.png)

## 1 → 2 · Split a reduction into two independent accumulators

**Where to look.** In report `1_vf_fused`, open **Source** and find the max loop. The same `maxReg` is read and written in every iteration. The sum loop uses the same pattern with `sumReg`. The code associated with the profile exposes a loop-carried dependency and suggests splitting the accumulation.

![Source in 1_vf_fused, the single max accumulator](figures/01-regbase-vf.png)

*Report 1, before the change. The loop at line 42 has counters in **Instructions Executed** and **Instruction Ticks**. The update on line 45 reads and writes `maxReg`.*

**Performance analysis → unroll the vector loop.** In report 1, `vloop_iteration_change_stall` on core 0 / AIV0 accounts for **36.4% of optimal slots**. The hint recommends doing more work per iteration. Binary fold processes two chunks per iteration in the max and sum loops, using independent accumulators. The matching PMU counter drops to **15.7%**. The hint points to unrolling, while the accumulator split follows from the dependence visible in Source.

![Report 1 Performance analysis, vector loop iteration switch overhead](figures/hints-1-performance.png)

**What changed.** Binary fold accumulates even and odd chunks separately, then combines them before horizontal reduction. Kernel time falls from **6,942 to 6,131 clocks (−11.7%)**. Both reports record **96** VF executions and the same DMA counts. Aggregate stall percentages mix multiple VFs and cannot isolate the effect of this dependency.

![Source in 2_binary_fold, separate even and odd accumulators](figures/02-accumulators.png)

*Report 2, after the split. Compare the independent updates at lines 49 and 51 with the single update in report 1.*

![Timeline 1 → 2 · Shorter max VFs with the same number of calls](figures/timeline-1-to-2.png)

**Timeline 1 → 2.** Compare **Max VF** in the top and bottom halves. Each shows eight calls on AIV0. The first call shrinks from about **117 ns to 81 ns**. The max lane groups both call sites for the max pass. **Source** above shows the accumulator change inside those calls.

**Roofline bottleneck analysis → hover the max VF point.** The point for `VfReduceMax` in report 1 is at **0.258 ops/byte** and **13.56 GFLOP/s**. The max reduction has room to improve at its existing data volume. Test whether splitting the dependent accumulator helps. In report 2, the max VF reaches **20.08 GFLOP/s** at **0.266 ops/byte** and still processes **256 KiB** in the Roofline model. The nearly unchanged horizontal position and higher throughput support speeding up the reduction at roughly the same intensity. The point alone does not identify a register dependency.

![Report 1 Roofline point for VfReduceMax](figures/metrics-1-roof.png)

![Report 2 Roofline point for VfReduceMax1RowBF](figures/metrics-2-roof.png)

## 2 → 3 · Process two rows per group of VF calls

**Where to look.** In report `2_binary_fold`, use **Source** to find `asc_vf_call<VfReduceMax1RowBF>`. The three consecutive calls still consume one row even though DMA already brings in two. That mismatch suggests using the two independent accumulators for two different rows.

![Source in 2_binary_fold, three calls consume one row](figures/02-binary-fold.png)

*Report 2, before the change. Lines 182–184 pass the input, output and reduction buffer for a single row.*

**Performance analysis → improve instruction fetch efficiency.** In report 2, the core 0 / AIV1 hint highlights `fetch_bandwidth` at **42.3% of optimal slots** and recommends improving code density. Since each VF group still handles one row, try processing two rows per group to amortize control and instruction fetch. On the same AIV1 in report 3, `fetch_bandwidth` falls to **24.1%**, while `phy_vreg_stall` rises from **14.1% to 36.4%**. The kernel gains time even as the additional live registers put more pressure on the vector backend.

![Report 2 Performance analysis, instruction fetch bandwidth hint](figures/hints-2-performance.png)

**What changed.** Each row keeps its own maximum and sum. Three VFs now cover a pair. VF executions halve from **96 to 48** with the same four input and four output transfers on AIV0. Kernel time falls from **6,131 to 5,478 clocks (−10.7%)**.

![Timeline 2 → 3 · Fewer dispatches for the same four input transfers](figures/timeline-2-to-3.png)

**Timeline 2 → 3.** The **MTE2** lanes still show four transfers. The **PUSHQ** lanes drop from **24 to 12** VF events on AIV0 as each group of three starts processing a pair of rows.

**Instruction Details → VF IPC.** In report 2, the first max VF (PC `0x2a4`) shows **0.804 Exec IPC** and **0.327 Load/Store IPC**. The counters make SIMD issue rate a concrete metric to check when testing more independent work. The MTE2 parameters already show two bursts of 8 KiB, so try giving the VF independent work from the second row in the same tile. The first max VF in report 3 (PC `0x268`) reaches **0.988 Exec IPC** and **0.407 Load/Store IPC**. Both IPC readings are for the selected VF instances.

![IPC fields for the first max VF in 2_binary_fold](figures/metrics-2-vf.png)

## 3 → 4 · Prefetch the next input tile

**Where to look.** Open report `3_multi_row` in **Timeline**. Compare orange `AIV0_MTE2` events with the teal `AIV0_RVECEX` bursts below. The first large input transfers precede the vector work, and later transfers overlap only part of it. Earlier submission is worth trying because the kernel already has alternate input buffers.

![AIV0 DMA and vector timing in 3_multi_row](figures/03-multi-row.png)

*Report 3, before prefetch. Read the horizontal positions of MTE2 and RVECEX against the same time ruler.*

**BUBBLE Details → overlap DMA and vector work.** Select the **MTE2 bubble** in the report 3 trace. The event flags `d_mte2_implicit`, records MTE2 busy throughout the gap, and recommends double buffering to overlap MTE2 with VEC. Variant 3 already has alternating input buffers. Variant 4 uses them to move the next copy ahead of current computation. The matched bubble shrinks from **240.6 to 127.3 ns**.

![Report 3 Details for the MTE2 bubble and its double-buffering hint](figures/hints-3-bubble.png)

In report 3, click the bubble for scheduling advice. Its whole-report panel focuses on VF PMU findings.

**What changed.** Variant 4 loads the first tile before the loop and submits the next load into the alternate buffer before computing the current tile. On the same lanes in report `4_pipeline`, useful overlap rises from **29.66% to 33.01%**. DMA traffic is unchanged and time falls from **5,478 to 5,233 clocks (−4.5%)**.

![AIV0 DMA and vector timing in 4_pipeline](figures/04-prefetch.png)

*Report 4, after prefetch. Compare the MTE2 bars with the vector bursts and use the time labels to compare the two captures.*

The **Performance analysis** panel in report 4 still flags register pressure. For core 0 / AIV0, `phy_vreg_stall` is nearly unchanged at **36.2% → 36.4%** across reports 3 and 4. The bubble explains where the schedule gains time, and the PMU hint shows a cost that remains.

![Report 4 Performance analysis, register pressure after prefetch](figures/hints-4-performance.png)

![Timeline 3 → 4 · Shorter MTE2 stall between groups of VF calls](figures/timeline-3-to-4.png)

**Timeline 3 → 4.** Find the **MTE2 bubble** between the two groups of VF events. The profiler classifies it as a vector data stall while MTE2 is busy. Its duration drops from **241 ns to 127 ns** with prefetch.

**Compute load analysis → Vector 0.** In report 3, **MTE2 is active 53.45%** and **Vector 41.69%**. Both need a substantial share of the kernel window, so check whether their active intervals can overlap more. The Roofline tuples for the exp/sum and divide VFs are identical in reports 3 and 4. The gain comes with the prefetch schedule while these two VFs perform the same work at the same measured throughput.

![Compute load analysis in report 3 before prefetch](figures/metrics-3-compute.png)

**UB footprint through variants 1–4.** Core 0 · AIV0 shows the same 513 address cells and the same per-cell counters in all four archived heatmaps. Over the same series the architecture diagram counts fewer total **UB → Vec** requests (**5,450 → 5,354 → 5,306 → 5,265**, summed over the Vector 0 and Vector 1 paths). The footprint stays stable through binary fold, processing two rows at once and prefetch. Use VF IPC and overlap to investigate the speedup at each step.

## 4 → 5 · Try four-row DMA tiles

**Where to look.** The screenshot of report `4_pipeline` above still shows four input and four output transfers on AIV0. With eight rows per block, combining the two-row loads and stores in pairs could reduce setup and synchronization events.

**What changed.** Variant 5 doubles the tile from two rows to four, broadcasts normalization scalars with register operations and returns to a loop without prefetch. VF still works on two rows. In report `5_bigtile`, the Timeline shows **two** transfers in each direction, moving the same **64 KiB** each way. AIV0 overlap falls from **33.01% to 16.30%**, and time rises from **5,233 to 5,731 clocks (+9.5%)**. It is also **4.6% slower** than non-prefetch variant 3. This experiment changes both tile size and scheduling.

![AIV0 DMA and vector timing in 5_bigtile](figures/05-bigtile.png)

*Report 5, after the tile change. Count the wide orange MTE2 and salmon MTE3 transfer bars. The narrow flag events are synchronization, separate from data moves.*

![Timeline 4 → 5 · Fewer and longer DMA transfers with larger tiles](figures/timeline-4-to-5.png)

**Timeline 4 → 5.** Compare **MTE2** and **MTE3** above and below. Each direction goes from **four 16 KiB transfers to two 32 KiB transfers** on AIV0. The **PUSHQ** count stays at 12 and the final output transfer ends later.

**Instruction Details → Parameter on an MTE2 copy.** In report 4, the selected `MOV_SRC_TO_DST_ALIGNv2` has `burst_number=2`, `burst_length_bytes=8192`, `processed_bytes=16384`. This suggests testing whether four rows can share one DMA request. Report 5 shows **4 × 8 KiB**, with the same stride. For the selected first copy, `memory_traffic_gb_sec` rises from **19.47 to 35.56 GB/s**. This per-instruction win coexists with the slower kernel and lower overlap.

![Report 4 DMA instruction Details, two bursts and 16 KiB](figures/metrics-4-dma.png)

![Report 5 DMA instruction Details, four bursts and 32 KiB](figures/metrics-5-dma.png)

**Memory topology → UB heatmap.** In **Report statistics → Memory load analysis**, click **UB** in the AIV part of the diagram. Keep **Core 0 · AIV0 UB** in the **View** selector. The diagram shows the traffic path from GM through L2 and MTE2 into UB, then between UB and SIMD and back through MTE3. It displays bandwidth per operator on the left. The map on the right shows which 128-byte address cells the recording touched.

Report 4 touches **513 of 2,048 cells** (about **64.13 KiB**). Report 5 touches **1,025 cells** (about **128.13 KiB**). Doubling the tile increases the touched range of the two input and two output buffers from 64 to 128 KiB, plus one cell for the reduction scalars in both variants. **Used** is the address footprint over the recording. The diagram’s **L2 Cache → UB** bandwidth per operator falls from **38.49 to 35.15 GB/s** even though the selected larger copy is faster per byte. The DMA schedule above shows where the variant loses overlap.

![Report 4 architecture diagram and UB heatmap showing 64.13 KiB used](figures/ub-heatmap-4.png)

![Report 5 architecture diagram and UB heatmap showing 128.13 KiB used](figures/ub-heatmap-5.png)

## 5 → 6 · Merge the three VF passes

**Where to look.** In report `5_bigtile`, look up `asc_vf_call<VfReduceMax2Row>` in **Source**. The max, exp/sum and divide calls still occur separately for each pair, even with fewer DMA transfers. Their shared arguments suggest keeping the reductions in registers across the three passes.

![Source in 5_bigtile, three VF calls per row pair](figures/05-vf-calls.png)

*Report 5, before merging. The three `asc_vf_call` sites are at lines 170–172.*

**What changed.** Variant 6 combines the passes in one VF and recomputes the shifted exponentials at normalization to avoid a UB store/reload dependency. VF executions drop from **48 to 16**, but time rises from **5,731 to 5,774 clocks (+0.8%)**. Transfer counts and bytes stay the same.

![Timeline 5 → 6 · Three passes per pair become one longer VF](figures/timeline-5-to-6.png)

**Timeline 5 → 6.** Count **12 → 4** VF events on AIV0 in **PUSHQ**. The merged calls span longer intervals. The **MTE2** and **MTE3** lanes still have two moves each.

**Memory load analysis → Number of requests.** In report 5 the **Vec → UB** edge shows **4,128** requests summed over the Vector 0 and Vector 1 paths. With reduced external DMA counts, this suggests testing the cost of the intermediate writes between the three VFs. Report 6 brings **Vec → UB** down to **3,072** requests, while the diagram still shows **8** requests on the **L2 Cache → UB** edge. The drop is real, while recomputing exponentials trades this local traffic for more arithmetic and kernel time still rises.

![Report 5 Memory load analysis with Number of requests](figures/metrics-5-memory.png)

![Report 6 Memory load analysis with Number of requests](figures/metrics-6-memory.png)

On the **UB heatmap**, report 5 has one touched cell starting at `0x20000` after the four tile buffers. Report 6 drops this cell when the merged VF keeps the reduction scalars in registers. The remaining buffer footprint is **1,024 cells (128 KiB)**. The diagrams in the next step show the request counts for these same buffers.

## 6 → 7 · Reuse the exponentials inside the merged VF

**Where to look.** Use **Source** in report `6_merged_vf` and find `uint32_t n3 = n`. The exp/sum loop above already computed the exponentials. The normalization loop below reads the inputs again and repeats subtract and exp for both rows. **Report statistics → Performance analysis** adds context: VF PMU flags register pressure, and the low-overlap hint reports **13.13%** on AIV0. The repeated computation in **Source** is the specific opportunity explored in variant 7.

![Source in 6_merged_vf, exponentials are computed twice](figures/06-recompute.png)

*Report 6, before reuse. Compare the `Exp` calls on lines 63–64 and 80–81. The normalization loop starts at line 74 and shows **5,680** in **Instructions Executed**.*

![Performance analysis in 6_merged_vf, overlap and PMU hints](figures/06-hints.png)

*Report 6, before reuse. The low-overlap row shows `0.1313` for AIV0. The small-grid hint counts two physical core IDs with two active AIVs each. The UB store/reload change is a separate experiment guided by the Source view.*

**What changed.** Variant 7 calls the merged VF directly, saves exponentials to UB and reloads them after `LocalMemBar<VEC_STORE, VEC_LOAD>`. Compare the two loops in report `7_merged_vf_direct`. VF executions stay at **16** and time falls from **5,774 to 5,353 clocks (−7.3%)**. Direct invocation and reuse change together. Variant 4 still leads this recording at **5,233 clocks**.

![Source in 7_merged_vf_direct, a memory barrier precedes the reload](figures/07-direct.png)

*Report 7, after reuse. `LocalMemBar` is on line 73. The normalization loop at line 77 shows **3,632** in **Instructions Executed**, compared with **5,680** in report 6.*

![Timeline 6 → 7 · Same four VFs, half as many vector exponentials](figures/timeline-6-to-7.png)

**Timeline 6 → 7.** Compare **RV_VEXP** under each **PUSHQ** lane. The dispatch count stays at four, while **RV_VEXP** goes from **512 to 256** on AIV0. The bottom lane shows four **RV_SMEM_BAR** events for reuse in variant 7.

**Roofline bottleneck analysis → hover the merged VF point.** Report 6 plots **0.445 ops/byte** and **62.29 GFLOP/s**. That rate includes recomputation. To test reuse, compare the profiler’s totals for this point and the point in report 7. The SIMD-UB model counts **466,944 → 335,872 FP operations** and **1.00 → 1.25 MiB** of processed bytes. The arithmetic intensity drops to **0.256 ops/byte** and the rate to **52.11 GFLOP/s**, while the kernel gets faster. The lower point reflects doing less arithmetic per result in exchange for more local memory traffic.

![Report 6 Roofline point for recomputing exponentials](figures/metrics-6-roof.png)

![Report 7 Roofline point for reusing exponentials](figures/metrics-7-roof.png)

**Same UB footprint, different traffic.** Both heatmaps show **1,024 of 2,048 used cells** on Core 0 · AIV0. With **Number of requests** selected, the architecture diagram shows **Vec → UB** rising from **3,072 to 4,096**, while **L2 Cache → UB** stays at **8**. The map shows where memory was touched and the arrows show how often the paths were used. The recorded cell counters confirm the extra writes in the output region. For example, the cell starting at `0x10000` goes from **32 to 64 write addresses** as variant 7 stores and reloads the exponentials in the existing output buffers.

![Report 6 architecture diagram in Number of requests and the 128 KiB UB heatmap](figures/ub-heatmap-6.png)

![Report 7 architecture diagram with more Vec to UB requests and the same 128 KiB UB heatmap](figures/ub-heatmap-7.png)

## Baseline and input scope

The published baseline `0_membase` contains an explicit `V → S` wait before each scalar read of a vector reduction. The unpatched source produced NaNs and half the output failed comparison on this simulator. The patched run passed with absolute tolerance `1e-3`. The archive contains its logs and the sync detector's 128 findings.
