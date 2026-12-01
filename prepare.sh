#!/usr/bin/env bash
set -e
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec bash "$repo/rms_norm_quant/prepare.sh" "$@"
