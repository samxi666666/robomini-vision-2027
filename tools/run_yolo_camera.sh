#!/usr/bin/env bash
set -eo pipefail
ALG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE="${1:-0}"
if [ "$#" -gt 0 ]; then shift; fi
cd "$ALG_ROOT"
exec "${ROBOMINI_PYTHON:-python3}" -m energy_aim.app --source "$SOURCE" \
  --detector yolo-roi --yolo-weights "$ALG_ROOT/models/rune_plate_harsh_v1.onnx" \
  --yolo-device cpu "$@"
