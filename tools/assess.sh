#!/usr/bin/env bash
# Launch the two isolated 2027 ROBOMINI simulation runs.
set -eo pipefail
if [[ $# -lt 1 ]]; then echo "Usage: bash tools/assess.sh SIM_ROOT [simple|complex|both]" >&2; exit 2; fi
export ROBOMINI_SIM_ROOT="$(cd "$1" && pwd)"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
for setup in /opt/ros/jazzy/setup.bash "$ROBOMINI_SIM_ROOT/ros2_ws/install/setup.bash" "$ROOT/ros_install/setup.bash"; do
    if [[ ! -f "$setup" ]]; then echo "Missing $setup. Run bash tools/build_ros.sh first." >&2; exit 2; fi
    source "$setup"
done
if [[ -d "$ROOT/runtime_onnx" ]]; then export PYTHONPATH="$ROOT/runtime_onnx:${PYTHONPATH:-}"; fi
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
source "$ROOT/tools/local_transport.sh"
exec /usr/bin/python3 tools/assess.py "${2:-both}"
