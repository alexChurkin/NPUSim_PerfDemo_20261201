# Softmax RegBase

[English walkthrough](DEMO_STORY.md) · [Русский сценарий](DEMO_STORY_RU.md) · [Download all eight reports](https://media.githubusercontent.com/media/alexChurkin/NPUSim_PerfDemo_20261201/main/softmax_regbase/Softmax_RegBase_Reports.tar.gz) · [SHA-256](https://raw.githubusercontent.com/alexChurkin/NPUSim_PerfDemo_20261201/main/softmax_regbase/Softmax_RegBase_Reports.tar.gz.sha256)

Extract the archive and open `Softmax_RegBase_Reports/RESULTS.html`. It links to eight local `.npu-rep` files. Open any of them in the [viewer](https://profiling-report.vercel.app/?locale=en). The archive also contains the bilingual walkthroughs, screenshots, source snapshot, SQLite recordings and logs.

## Build and record

The demo uses CANN **9.3.0**, build **20261125000323343**, NPUSim **`7cac6a5`** and updated `cann-samples` **`a1f8eedd`**. Requires Bash, Git, `patch`, a C compiler, Python 3, NumPy and the Ascend950 timing simulator.

From the repository root:

```bash
export CANN_SETENV=/path/to/cann-9.3.0/set_env.sh
export CANN_SAMPLES_DIR=/path/to/cann-samples
export SIMULATOR_DIR=/path/to/npu-simulator
bash softmax_regbase/run.sh              # all eight variants
bash softmax_regbase/run.sh 3 4 5        # selected variants
```

The runner copies the source into an isolated work directory and builds each kernel with Bisheng `-O3 -g`. SIMD VF fusion is disabled for case 0 and enabled for cases 1–7, as in the upstream build. Each variant compares the output against the NumPy reference with absolute tolerance `1e-3`. GPU/NPU hardware is unnecessary. The published recordings use FP32 `32 × 2048`, with four AIV blocks of eight rows. The runner reduces the grid from the upstream 32 blocks to four to keep instruction-level profiling within the memory budget. The row width and eight rows per block are the same in both shapes. The performance results cover the four-block run.

On this simulator, the original MemBase case produced NaNs and failed comparison on half the output. In case 0, the scalar pipeline explicitly waits for the vector pipeline to finish writing each reduction result before reading it from UB. The patched case passes the same comparison. [Baseline synchronization patch](membase-scalar-sync.patch)

The runner records one case at a time, with two host CPUs, a 7 GiB process-tree RSS limit and a 1.5 GiB system memory reserve. The simulation timeout is 720 seconds. The wall-clock limit, including report generation, is 900 seconds. Each invocation gets its own directory under `softmax_regbase/work/`. The recording service also used a 7 GiB systemd memory limit with swap disabled for its cgroup. The resource guard logged peak process-tree RSS of 5,388–5,402 MiB across the eight successful recordings.

To refresh the archive from completed invocations, pass their work directories to `report_bundle.py`. The last successful recording of a case takes precedence. The script validates reports and prints the path to the manifest. Add `--package` after updating the walkthroughs and screenshots.

```bash
python3 softmax_regbase/report_bundle.py softmax_regbase/work/run.EXAMPLE --package
```
