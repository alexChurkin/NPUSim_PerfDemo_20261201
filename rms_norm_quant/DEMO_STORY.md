# From repeated traffic to batched computation — new CANN recordings

[Русская версия](DEMO_STORY_RU.md) · [Setup](README.md) · [Download the report archive](https://media.githubusercontent.com/media/alexChurkin/NPUSim_PerfDemo_20261105/main/rms_norm_quant/NPUSim_Prof_Live_Demo.tar.gz)

**Full walkthrough: 0 → 1 → 2 → 3 → 4 → 5 → 6.** The short demo follows
0 → 1 → 2 → 5. These reports were recorded on
November 30, 2026 with CANN **9.3.0 / V100R001C13B076**, build **20261125000323343**,
and NPUSim **`7cac6a5`**. Each kernel was compiled with **`-g -O3`**.
The shape is **128 × 256**, the target is Ascend950/dav-3510, and all seven
numerical checks pass with absolute int8 tolerance 1.

Variants 0 and 1 intentionally launch and record one vector core. Variants 2–6
launch all **32 AIV lanes** and record with `--core-id all`. The database has
16 physical core IDs (0–7 and 16–23), each with AIV0 and AIV1. The report has 16 per-core trace
files and `ai_core_active=32`. The VF totals below span all active AIV lanes;
the timeline event table further down is explicitly for core 0 / AIV0.

| Variant | Nov 5 clocks | Nov 30 clocks | Active AIV | VF total | VF / AIV |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0_naive | 112,319 | 112,338 | 1 | 384 | 384 |
| 1_preload_gamma | 111,462 | 111,486 | 1 | 385 | 385 |
| 2_multi_core | 8,789 | 8,750 | 32 | 416 | 13 |
| 3_vf | 8,780 | 9,016 | 32 | 160 | 5 |
| 4_double_buffer | 7,746 | 7,830 | 32 | 160 | 5 |
| 5_ub_utilization | 7,720 | 7,654 | 32 | 64 | 2 |
| 6_binary_sum | 7,759 | 7,698 | 32 | 96 | 3 |

The November 5 suite used the same shape and AIV scope on CANN build
`20261104000324968`. Kernel clocks measure simulated device execution.
Host recording and analysis are measured separately. Paths, hashes and settings are in
`recording-manifest.json` inside the extracted package.

## Open the viewer before the presentation

Extract the archive and open `RESULTS.html` for links to all seven local `.npu-rep`
files. In the [web viewer](https://profiling-report.vercel.app/), select **en**
and import a file with **Open file…**. README also describes the VS Code extension.

The main view is **Timeline**. Use the **AIV0** groups from core 0, collapse the
SCALAR slot rows, and expand MTE2, MTE3, PUSHQ, RVECLD and RVECST for comparison.
Selecting an instruction opens **Details → Parameter**. Match instruction names
and source call sites; a PC belongs to a particular binary and can change after
recompilation. Count `VF` on `AIV0_PUSHQ`, not producer events on PUSHQ_DISPATCH.

In **Report statistics**, click **Performance analysis** at the top right.
Messages appear in the bottom panel's **Hint Message** column. `HintPassed=1`
means the rule ran. Source-line fields may be unspecified for kernel-level hints.
Small Grid counts physical IDs, so it can show 16 of 32 even for a full 32-AIV launch.

For memory coverage, expand **Memory load analysis → Memory topology**, choose
**UB**, and check the owner (AIV0 UB). The grid shows addresses touched by
recorded accesses; it does not measure live allocation or bandwidth saturation.
The viewer's other memory tabs do not imply those datasets were collected.

## 0 → 1: remove repeated gamma traffic

**Start with Unit utilization, then open Timeline and instruction details.**
AIV0 MTE2 is the most active pipeline in the baseline at **58.7%**.
On core 0 / AIV0, the two
recurring MTE2 copies have distinct PCs and the same inlined `DataCopyPad`
implementation line. Use the order in `Process()` to identify
`CopyInGamma()` followed by `CopyInX()`. Gamma is shared across rows,
so move its load and conversion before the loop and look for a single
gamma copy in the version 1 trace.

The recorded AIV0 input transfers change from
**256 to 129**.
The sum of `ProcessedBytes` on MTE2 drops from **131,072 to
66,048 bytes**, while MTE3 stays at **32,768 bytes**.
Kernel clocks change from **112,338 to 111,486**
(0.8% reduction). The byte count measures
the saved traffic. Kernel Summary measures the speedup.

Sources `0_naive.asc` and `1_preload_gamma.asc`.

## 1 → 2: distribute rows across all vector cores

**Start with Kernel Summary, AI-core occupancy, and the Small Grid hint.**
Version 1 records one working AIV for 128 independent rows. The actionable
change is to split the rows across blocks. Version 2 gives each AIV four
contiguous rows using `GetBlockIdx()` and preloads gamma once per AIV. Check
`ai_core_active=32` in Kernel Summary and the occupancy of AIV0 and AIV1 on
each of the 16 physical IDs.

Recorded output transfers change from
**128 to 4**,
and VF executions per AIV from **385 to 13**. Kernel clocks change
from **111,486 to 8,750** (12.74×).
Use the per-core trace for event counts and the summary for whole-kernel totals.

Source `2_multi_core.asc`.

## 2 → 3: group row-level operations into MicroAPI routines

Version 2 calls separate AscendC vector operators for casts, squaring,
reduction, normalization and quantization. Version 3 groups those operations
in two explicit SIMD routines per row. `ComputeRmsVf` reduces in registers and
writes one RMS value to UB. `ComputeNormQuantVf` broadcasts it and performs
normalization with gamma, scaling and int8 quantization. Row partitioning,
single buffering and the row-by-row DMA schedule carry over.

Compare PUSHQ and per-VF IPC. VF dispatches per AIV drop from **13 to
5**. The compiled version shows one gamma conversion and one VF
dispatch for each of the four rows. Kernel Summary shows a slowdown from **8,750 to
9,016 clocks** (**3.0% more**).
Source `3_vf.asc`.

## 3 → 4: give input and output queues two buffers each

Increase `BUF_NUM` from 1 to 2 for the X and Y queues. While the VFs process
one row, the next input can be loaded into a spare X buffer and the previous
output can be written from the other Y buffer. The VF bodies and the number
and size of DMA transfers carry over.

Use Pipe Dependency to inspect waits for UB buffer release and compare the MTE2
and vector tracks. The low-overlap hint clears as reported AIV0 MTE2–vector
overlap rises from **1.71% to 22.23%**.
Kernel clocks drop from **9,016 to 7,830**.
Source `4_double_buffer.asc`.

## 4 → 5: batch whole rows in UB

Version 4 applies double buffering to individual rows. Version 5 sizes the
input, output and RMS buffers for a tile of rows. It computes the tile limit
from the UB budget, handles a partial last tile and moves the row loop inside
both VFs. In this recording, all four rows assigned to each AIV fit in one
batch with one X transfer and one Y transfer.

On core 0 / AIV0, Timeline shows **5 → 2** MTE2 copies, including gamma,
and **4 → 1** MTE3 copies. The DMA byte totals stay at
**2,560 inbound and 1,024 outbound**. VF calls per
AIV fall from **5 to 2**. VF PMU top-down shows the
load-barrier stall fraction on this AIV falling from **18.4% to
0.5%** of optimal slots.

With one batch per AIV, the low-overlap hint returns at **1.99%**.
Kernel clocks still drop from **7,830 to 7,654**. The short
demo compares 2 → 5 to show the combined effect of MicroAPI, buffering and
batching (**8,750 → 7,654 clocks**).
Source `5_ub_utilization.asc`.

## 5 → 6: fold the reduction and precompute reciprocal RMS

Version 5 accumulates squares across vector chunks, computes RMS and divides
each input by it. Version 6 folds the squared chunks in pairs before
reducing. At width 256 the fold point is 128. A separate `ComputeRstdVf`
computes reciprocal RMS from the row sums. The final VF multiplies each input
by that reciprocal and applies gamma and int8 quantization.

DMA counts and bytes stay the same on core 0 / AIV0. VF calls per AIV increase
from **2 to 3**, and PMU vector-loop stalls on that AIV
rise from **8.3% to 35.3%** of optimal slots. Kernel Summary
shows **7,654 → 7,698 clocks** (**0.6% more**)
for this shape. Source `6_binary_sum.asc`.

## What the saved reports can show

Unit utilization and the architecture diagram help choose which pipe to open.
Instruction-cache events, per-instruction vector utilization and VF IPC help
inspect a specific VF. Match the same core, source location and work shape when
using them. For example, a reduction that stores a single result can have
low lane utilization by design.

These seven reports have no populated Roofline, Speed-of-Light, critical-path,
bubble, queue-full or UB bank-conflict results. SIMD sampling has raw rows
without per-address stall attribution in this export. The kernels run on SIMD,
so the Cube and SIMT analyses are outside this walkthrough.

## Measured timeline reference: core 0 / AIV0

These counts come directly from the core-0 Chrome traces, deduplicated by
instruction ID within a lane group. One DMA instruction can appear on multiple
slot tracks, so visible boxes are not necessarily distinct instructions.
DMA counts use `MOV_SRC_TO_DST_ALIGNv2`, excluding `MOV_SPR_XN` setup. `RV_VST` is one mnemonic;
the RVECST lane also contains barriers and end markers.

| Lane / event | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AIV0_MTE2 / `MOV_SRC_TO_DST_ALIGNv2` | 256 | 129 | 5 | 5 | 5 | 2 | 2 |
| AIV0_MTE3 / `MOV_SRC_TO_DST_ALIGNv2` | 128 | 128 | 4 | 4 | 4 | 1 | 1 |
| AIV0_PUSHQ / `VF` | 384 | 385 | 13 | 5 | 5 | 2 | 3 |
| AIV0_PUSHQ / `PUSH_PB` | 640 | 513 | 17 | 9 | 9 | 4 | 8 |
| AIV0_RVECLD / `RV_VLD` | 2816 | 2308 | 76 | 52 | 52 | 56 | 61 |
| AIV0_RVECLD / `RV_VLDI` | 640 | 640 | 20 | 4 | 4 | 0 | 0 |
| AIV0_RVECST / `RV_VST` | 3328 | 2820 | 92 | 20 | 20 | 24 | 33 |
| AIV0_RVECST / `RV_SMEM_BAR` | 256 | 256 | 8 | 4 | 4 | 1 | 2 |
| AIV0_RVECST / `RV_SEND` | 384 | 385 | 13 | 5 | 5 | 2 | 3 |

Do not label arbitrary whitespace as a measured stall or infer that every
dependency disappeared. Check the actual overlap values and emitted hints in
each report. PMU/stall data availability is listed below; the old recordings'
absence of PMU data no longer describes this suite.

| Variant | VF PMU rows | SIMD sampling rows |
| --- | ---: | ---: |
| 0 | 215 | 4096 |
| 1 | 215 | 3972 |
| 2 | 215 | 3753 |
| 3 | 215 | 3584 |
| 4 | 215 | 3507 |
| 5 | 215 | 3716 |
| 6 | 215 | 3404 |

## Numerical checks and detectors

All seven output comparisons pass. Synchronization and race detectors answer
different questions, and their findings remain visible:

| Variant | Sync detector | Race detector |
| --- | --- | --- |
| 0 | [sync_instruction_detection] Found 254 violation(s) — offending input lines: | [data_race_detection] No violations found. |
| 1 | [sync_instruction_detection] Found 254 violation(s) — offending input lines: | [data_race_detection] No violations found. |
| 2 | [sync_instruction_detection] Found 192 violation(s) — offending input lines: | [data_race_detection] No violations found. |
| 3 | [sync_instruction_detection] No violations found. | [data_race_detection] No violations found. |
| 4 | [sync_instruction_detection] No violations found. | [data_race_detection] No violations found. |
| 5 | [sync_instruction_detection] No violations found. | [data_race_detection] No violations found. |
| 6 | [sync_instruction_detection] No violations found. | [data_race_detection] No violations found. |

## Reproduce or regenerate

From the repository: `bash start.sh` builds and records all seven examples;
`bash start.sh 0 1 2 5` records the four presentation stops. From the extracted
package the same commands work. Python and NumPy are bundled; CANN and host
build tools must be installed. A physical NPU is unnecessary.

Single-core variants 0 and 1 have a one-hour timeout; the other variants default
to 15 minutes. `DEMO_TIMEOUT_SECONDS` overrides either limit. CPU affinity is
two slots; the RSS guard is 12 GiB with 1536 MiB of host memory kept available.

To regenerate report 5 from raw data without simulating again:

```bash
cd NPUSim_Prof_Live_Demo
source demo/env.sh
RUN="$DEMO_ROOT/results/rms_norm_quant_5_ub_utilization/npusim_20261130160452_rms_norm_quant_5_ub_utilization"
python3 -m npusim.main report -e "$RUN/record" -n all -o "$RUN/report-regenerated" \
  --feature-list scalar-ipc,vec-ipc,simd-perf,memory-utilization,vf-report-json
```

`CANNSIM_COLLECT=all` selects categories, not cores. `REPORT_CORES` defaults to
`0` for variants 0–1 and `all` for 2–6; `RMS_DEMO_CORES=32` is the build-time
launch cap for multi-core variants.

## Historical viewer screenshots

The PNGs in [figures/demo](figures/demo/) are captures of the previous October 28
CANN multi-core suite. They illustrate the UI only; their timings, instruction
PCs, counts and hint lists are not evidence for the new recordings. The old raw
profiles are excluded from the current archive. For the current values, import
the November 30 `.npu-rep` files from `RESULTS.html` in the extracted package.
