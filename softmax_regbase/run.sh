#!/usr/bin/env bash
set -eo pipefail
demo=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${CANN_SETENV:?Set CANN_SETENV to the toolkit set_env.sh}"
: "${SIMULATOR_DIR:?Set SIMULATOR_DIR to the npu-simulator checkout}"
SIMULATOR_DIR=$(realpath "$SIMULATOR_DIR")
variants=(0_membase 1_vf_fused 2_binary_fold 3_multi_row 4_pipeline 5_bigtile 6_merged_vf 7_merged_vf_direct 8_pipeline_reciprocal)
if (( ! $# )); then
    if [[ -n ${CANN_SAMPLES_DIR:-} ]]; then
        set -- 0 1 2 3 4 5 6 7
    else
        set -- 0 1 2 3 4
    fi
fi
for stage in "$@"; do
    [[ $stage =~ ^[0-8]$ ]] || { printf 'Invalid stage %s\n' "$stage" >&2; exit 2; }
    if (( stage >= 5 && stage <= 7 )); then
        : "${CANN_SAMPLES_DIR:?Set CANN_SAMPLES_DIR to record variants 5–7}"
    fi
done

mkdir -p "$demo/work"
work=$(mktemp -d "$demo/work/run.XXXXXXXX")
printf 'Working directory: %s\n' "$work"
sample="$work/source"
mkdir -p "$work/logs" "$work/reports" "$work/results" "$work/acl-logs"
cp -R "$demo/sample" "$sample"
upstream_commit=$(cat "$sample/upstream-commit.txt")
printf '%s\n' "$upstream_commit" > "$work/samples-commit.txt"
git -C "$SIMULATOR_DIR" rev-parse HEAD > "$work/npusim-commit.txt"
for stage in "$@"; do
    if (( stage >= 5 && stage <= 7 )); then
        variant=${variants[stage]}
        git -C "$CANN_SAMPLES_DIR" show \
            "$upstream_commit:Samples/2_Performance/softmax_regbase_story/src/$variant.asc" > "$sample/src/$variant.asc"
    fi
done
BUILD_DIR="$work/bin" BUILD_LOG_DIR="$work/logs" bash "$sample/build.sh" "$@"

source "$CANN_SETENV"
export PYTHONPATH="$SIMULATOR_DIR${PYTHONPATH:+:$PYTHONPATH}"
python3 -c 'import numpy, npusim'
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
