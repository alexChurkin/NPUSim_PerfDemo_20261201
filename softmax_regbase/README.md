# Softmax RegBase

[English walkthrough](DEMO_STORY.md) · [Русский сценарий](DEMO_STORY_RU.md) · [Download all eight reports](https://media.githubusercontent.com/media/alexChurkin/NPUSim_PerfDemo_20261201/main/softmax_regbase/Softmax_RegBase_Reports.tar.gz) · [SHA-256](https://raw.githubusercontent.com/alexChurkin/NPUSim_PerfDemo_20261201/main/softmax_regbase/Softmax_RegBase_Reports.tar.gz.sha256)

Extract the archive and open `Softmax_RegBase_Reports/RESULTS.html`. It links to eight local `.npu-rep` files. Open any of them in the [viewer](https://profiling-report.vercel.app/?locale=en). The archive also contains the bilingual walkthroughs, screenshots, source snapshot, SQLite recordings and logs.

## Standalone build

The FP32 sample for variants 0–4 lives in `softmax_regbase/sample/`. It includes the host harness, NumPy reference generator, and CANN Samples license. The code is based on `cann-samples` **`a1f8eedd`**, with the `32 × 2048` shape and the baseline synchronization fix used in the published measurements.

From the repository root, build with the installed CANN toolkit:

```bash
export CANN_SETENV=/path/to/cann-9.3.0/set_env.sh
bash softmax_regbase/sample/build.sh       # build variants 0–4
bash softmax_regbase/sample/build.sh 4     # build just the pipeline variant
```

Bisheng builds for `dav-3510` with `-O3 -g`, with SIMD VF fusion off for case 0 and on for the other cases. Each executable and its `gen_data.py` are written together under `softmax_regbase/work/build/<variant>/`. Set `BUILD_DIR` to choose another output directory. NumPy is needed when running the binaries for the reference check.

## Reciprocal normalization experiment

Variant `8_pipeline_reciprocal` has its own source file. It uses the grid, FP32 reductions, prefetch and DMA tiles of the original `4_pipeline`. In the normalization VF it divides 1 by each row's sum once, then multiplies the stored exponentials by that reciprocal. It uses FP32 division to compute the reciprocal.

Build or profile just these two cases:

```bash
bash softmax_regbase/sample/build.sh 4 8
bash softmax_regbase/run.sh 4 8
```

Case 8 also requires finite, nonnegative outputs, a maximum absolute error of `1e-6` against the reference and a maximum row sum error of `1e-5`. The host sums rows in FP64 for this check.

For the comparison, both cases also passed the stricter checks in a functional simulator run with an FP64 NumPy
reference rounded to FP32. That input mixed equal and nearly equal logits,
wide random logits, and rows dominated by two values with other values as
low as −150. The maximum absolute error was **5.96e-8** in both cases.
Maximum row sum error was **6.65e-8** for case 4 and **8.53e-8** for case 8.

A matched Ascend950 timing-simulator run on December 2, 2026 used CANN build
`20261125000323343` and NPUSim `9d6bfb8`. Both variants passed the checks on
the default `32 × 2048` input.

| Metric | 4 · Pipeline | 8 · Reciprocal normalization |
| --- | ---: | ---: |
| Kernel clocks | 5,433 | **5,145 (−5.3%)** |
| Normalization VF duration, summed over all calls | 4,048 clocks | 3,248 clocks |
| Executed `RV_VDIV` | 1,024 | 32 |
| Executed `RV_VMUL` | 0 | 1,024 |

The 5,233-clock variant 4 in the published walkthrough comes from the earlier
NPUSim build. Use the matched pair above to compare the normalization change.
`run.sh 4 8` writes both .npu-rep files to the new run's `reports/` directory.

## Record with NPUSim

The published recordings used CANN **9.3.0**, build **20261125000323343**, and NPUSim **`7cac6a5`**. Recording also requires Git, a C compiler, Python 3, NumPy, and NPUSim with the Ascend950 timing simulator.

```bash
export CANN_SETENV=/path/to/cann-9.3.0/set_env.sh
export SIMULATOR_DIR=/path/to/npu-simulator
bash softmax_regbase/run.sh                # record variants 0–4
bash softmax_regbase/run.sh 4              # record just the pipeline variant
```

For experiments 5–7, set `CANN_SAMPLES_DIR` to a checkout containing the revision pinned in `softmax_regbase/sample/upstream-commit.txt` and call `bash softmax_regbase/run.sh 5 6 7`. With that variable set, a run without case numbers records all eight cases.

The runner builds from an isolated snapshot using the same build script. Each variant compares the output against the NumPy reference with absolute tolerance `1e-3`. Simulation requires no NPU hardware. The input is FP32 `32 × 2048` and uses four AIV blocks of eight rows. The upstream sample uses the same width and rows per block across 32 blocks. The published performance results cover the four-block run.

On this simulator, the original MemBase case produced NaNs and failed comparison on half the output. In case 0, the scalar pipeline explicitly waits for the vector pipeline to finish writing each reduction result before reading it from UB. The patched case passes the same comparison. [Baseline synchronization patch](membase-scalar-sync.patch)

The runner records one case at a time, with two host CPUs, a 7 GiB process-tree RSS limit and a 1.5 GiB system memory reserve. The simulation timeout is 720 seconds. The wall-clock limit, including report generation, is 900 seconds. Each invocation gets its own directory under `softmax_regbase/work/`. The recording service also used a 7 GiB systemd memory limit with swap disabled for its cgroup. The resource guard logged peak process-tree RSS of 5,388–5,402 MiB across the eight successful recordings.

To refresh the published eight-case archive from completed invocations for variants 0–7, pass their work directories to `report_bundle.py`. The last successful recording of a case takes precedence. The script validates reports and prints the path to the manifest. Add `--package` after updating the walkthroughs and screenshots.

```bash
python3 softmax_regbase/report_bundle.py softmax_regbase/work/run.EXAMPLE --package
```
