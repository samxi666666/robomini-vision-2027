#!/usr/bin/env bash
# Start simulator or image-based controller; no simulator target oracle.
set -eo pipefail
if [ "$#" -lt 2 ]; then
  echo "Usage: bash tools/run_official.sh SIM_ROOT sim|aim|fire [blue|red] [fixed|random_fixed|small|big] [extra ROS arguments]" >&2
  exit 2
fi
SIM_ROOT="$(cd "$1" && pwd)"
ACTION="$2"
SIDE="${3:-blue}"
RUNE_MODE="${4:-fixed}"
EXTRA_ROS_ARGS=("${@:5}")
ALG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/jazzy/setup.bash
source "$SIM_ROOT/ros2_ws/install/setup.bash"
source "$ALG_ROOT/tools/local_transport.sh"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export ROBOMINI_SIM_ROOT="$SIM_ROOT"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-27}"
export GZ_PARTITION="${GZ_PARTITION:-ruihan_midterm}"
if [ "$ACTION" = sim ]; then
  exec ros2 launch robomini_sim sim.launch.py side:="$SIDE" gui:=false render_backend:=cpu \
    auto_advance:=false control_mode:=auto ammo_mode:=unlimited partition:="$GZ_PARTITION"
fi
source "$ALG_ROOT/ros_install/setup.bash"
if [ -d "$ALG_ROOT/runtime_onnx" ]; then
  export PYTHONPATH="$ALG_ROOT/runtime_onnx${PYTHONPATH:+:$PYTHONPATH}"
fi
if [ "$ACTION" = aim ] || [ "$ACTION" = fire ]; then
  FIRE=false
  if [ "$ACTION" = fire ]; then FIRE=true; fi
  exec ros2 run robomini_aim robomini_aim --ros-args -p use_sim_time:=true -p side:="$SIDE" \
    -p fire_enabled:="$FIRE" -p show:=true -p rune_mode:="$RUNE_MODE" -p output_dir:="$ALG_ROOT/runs/official" "${EXTRA_ROS_ARGS[@]}"
fi
echo "Unknown action: $ACTION" >&2
exit 2
