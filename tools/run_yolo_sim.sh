#!/usr/bin/env bash
set -eo pipefail
if [ "$#" -lt 2 ]; then
  echo 'Usage: bash tools/run_yolo_sim.sh SIM_ROOT sim|aim|fire [blue|red] [fixed|random_fixed|small|big]' >&2
  exit 2
fi
ALG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$ALG_ROOT/tools/run_official.sh" "$1" "$2" "${3:-blue}" "${4:-fixed}" \
  -p detector_backend:=yolo-roi -p yolo_weights:="$ALG_ROOT/models/rune_plate_harsh_v1.onnx" -p yolo_device:=cpu "${@:5}"
