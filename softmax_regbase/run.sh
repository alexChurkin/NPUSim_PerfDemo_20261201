#!/usr/bin/env bash
set -eo pipefail
demo=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${CANN_SETENV:?Set CANN_SETENV to the toolkit set_env.sh}"
: "${CANN_SAMPLES_DIR:?Set CANN_SAMPLES_DIR to the cann-samples checkout}"
: "${SIMULATOR_DIR:?Set SIMULATOR_DIR to the npu-simulator checkout}"
CANN_SAMPLES_DIR=$(realpath "$CANN_SAMPLES_DIR")
SIMULATOR_DIR=$(realpath "$SIMULATOR_DIR")
source "$CANN_SETENV"
export PYTHONPATH="$SIMULATOR_DIR${PYTHONPATH:+:$PYTHONPATH}"
python3 -c 'import numpy, npusim'
variants=(0_membase 1_vf_fused 2_binary_fold 3_multi_row 4_pipeline 5_bigtile 6_merged_vf 7_merged_vf_direct)
(( $# )) || set -- 0 1 2 3 4 5 6 7
for stage in "$@"; do
    [[ $stage =~ ^[0-7]$ ]] || { printf 'Invalid stage %s\n' "$stage" >&2; exit 2; }
done
mkdir -p "$demo/work"
work=$(mktemp -d "$demo/work/run.XXXXXXXX")
printf 'Working directory: %s\n' "$work"
upstream="$CANN_SAMPLES_DIR/Samples/2_Performance"
sample="$work/source/softmax_regbase_story"
mkdir -p "$work/source/common" "$work/logs" "$work/reports" "$work/results" "$work/acl-logs"
cp -R "$upstream/softmax_regbase_story" "$sample"
cp "$upstream/common/host_compare.h" "$work/source/common/"
cp "$CANN_SAMPLES_DIR/LICENSE" "$work/source/"
git -C "$CANN_SAMPLES_DIR" rev-parse HEAD > "$work/samples-commit.txt"
git -C "$SIMULATOR_DIR" rev-parse HEAD > "$work/npusim-commit.txt"
python3 - "$sample" <<'PY'
from pathlib import Path
import re
import sys
sample = Path(sys.argv[1])
for path, pattern, replacement in (
    (sample / 'include/sample_common.h', r'(constexpr uint32_t TOTAL_M = )\d+;', r'\g<1>32;'),
    (sample / 'scripts/gen_data.py', r'\[\d+, 2048\]', '[32, 2048]'),
):
    text, count = re.subn(pattern, replacement, path.read_text())
    if not count:
        raise SystemExit(f'Could not set the demo shape in {path}')
    path.write_text(text)
PY
patch --batch -d "$sample" -p1 < "$demo/membase-scalar-sync.patch"
export NPUSIM_SCOPE_FILTER_LIB="$work/libdlopen_scope_filter.so"
cc -shared -fPIC -O2 "$SIMULATOR_DIR/npusim/core/record/dlopen_scope_filter.c" -o "$NPUSIM_SCOPE_FILTER_LIB"
export CAMODEL_CONFIG_PATH="$work/camodel.json"
printf '%s\n' '{"sysconf":{"esl_top_thread_cnt":2}}' > "$CAMODEL_CONFIG_PATH"
export ASCEND_PROCESS_LOG_PATH="$work/acl-logs" SAMPLE_DEVICE_ID=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DEMO_MAX_RSS_MB=7168 DEMO_RESERVE_MB=1536 DEMO_TIMEOUT_SECONDS=900
export CANNSIM_HELPER_REGISTER_DELAY_MS=1000
unset CORE_ENABLE_MASK CANNSIM_COLLECT ASCEND_RT_VISIBLE_DEVICES CAMODEL_SIM_RANK_SIZE
export BIPROF_OPTS='-j 1'
features=scalar-ipc,vec-ipc,simd-perf,simd-sampling,memory-utilization,roofline,sol,bubble
for stage in "$@"; do
    variant=${variants[stage]}
    bin="$work/bin/$variant"
    mkdir -p "$bin"
    cp "$sample/scripts/gen_data.py" "$bin/"
    fusion=true
    [[ $stage != 0 ]] || fusion=false
    (
        set -x
        "$ASCEND_HOME_PATH/bin/bisheng" --npu-arch=dav-3510 -O3 -g \
            "--cce-simd-vf-fusion=$fusion" -I"$sample/include" "$sample/src/$variant.asc" \
            -lm -ldl -lplatform -ltiling_api -lascendcl -lruntime -lstdc++ -o "$bin/softmax_regbase_$variant"
    ) > "$work/logs/$variant.build.log" 2>&1 || { cat "$work/logs/$variant.build.log" >&2; exit 1; }
done
failed=0
for stage in "$@"; do
    variant=${variants[stage]}
    out="$work/results/$variant"
    log="$work/logs/$variant.record.log"
    printf 'Recording %s (%s)\n' "$variant" "$log"
    if python3 "$demo/../shared/limited_run.py" python3 -m npusim.main record \
        "$work/bin/$variant/softmax_regbase_$variant" -s Ascend950 -n all -g vf \
        --feature-list "$features" --timeout 720 -o "$out" > "$log" 2>&1 &&
        grep -Fq "step $stage PASSED" "$log"; then
        mapfile -t reports < <(find "$out" -name '*.npu-rep' -type f)
        if (( ${#reports[@]} == 1 )); then
            cp "${reports[0]}" "$work/reports/softmax_regbase_$variant.npu-rep"
            printf 'Passed %s\n' "$variant"
            continue
        fi
    fi
    tail -25 "$log" >&2
    failed=1
done
exit "$failed"
