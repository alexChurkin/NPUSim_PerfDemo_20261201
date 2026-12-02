#!/usr/bin/env bash
set -eo pipefail

sample=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${CANN_SETENV:?Set CANN_SETENV to the toolkit set_env.sh}"
source "$CANN_SETENV"
: "${ASCEND_HOME_PATH:?The toolkit environment must set ASCEND_HOME_PATH}"

variants=(0_membase 1_vf_fused 2_binary_fold 3_multi_row 4_pipeline 5_bigtile 6_merged_vf 7_merged_vf_direct 8_pipeline_reciprocal)
(( $# )) || set -- 0 1 2 3 4
for stage in "$@"; do
    if [[ ! $stage =~ ^[0-8]$ || ! -f $sample/src/${variants[stage]}.asc ]]; then
        printf 'Source for stage %s is unavailable in %s\n' "$stage" "$sample/src" >&2
        exit 2
    fi
done

build=${BUILD_DIR:-"$sample/../work/build"}
mkdir -p "$build"
build=$(realpath "$build")
logs=${BUILD_LOG_DIR:-"$build/logs"}
mkdir -p "$logs"

for stage in "$@"; do
    variant=${variants[stage]}
    bin="$build/$variant"
    mkdir -p "$bin"
    cp "$sample/scripts/gen_data.py" "$bin/"
    fusion=true
    [[ $stage != 0 ]] || fusion=false
    (
        set -x
        "$ASCEND_HOME_PATH/bin/bisheng" --npu-arch=dav-3510 -O3 -g \
            "--cce-simd-vf-fusion=$fusion" -I"$sample/include" "$sample/src/$variant.asc" \
            -lm -ldl -lplatform -ltiling_api -lascendcl -lruntime -lstdc++ -o "$bin/softmax_regbase_$variant"
    ) > "$logs/$variant.build.log" 2>&1 || { cat "$logs/$variant.build.log" >&2; exit 1; }
    printf '%s\n' "$bin/softmax_regbase_$variant"
done
