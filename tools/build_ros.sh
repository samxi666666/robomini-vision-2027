#!/usr/bin/env bash
# Build the unmodified simulator and this algorithm in Ubuntu 24.04/Jazzy.
set -eo pipefail
if [ "$#" -ne 1 ]; then
  echo "Usage: bash tools/build_ros.sh /absolute/path/to/robomini_sim" >&2
  exit 2
fi
SIM_ROOT="$(cd "$1" && pwd)"
ALG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ ! -f /opt/ros/jazzy/setup.bash ]; then
  echo "ROS 2 Jazzy is missing. Follow the official Ubuntu installation first." >&2
  exit 1
fi
source /opt/ros/jazzy/setup.bash
if [ ! -f "$SIM_ROOT/worlds/robomini.sdf" ]; then
  echo "Not a complete robomini_sim tree: $SIM_ROOT" >&2
  exit 1
fi
cmake -S "$SIM_ROOT/gz_plugins" -B "$SIM_ROOT/gz_plugins/build" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_INSTALL_PREFIX="$SIM_ROOT/gz_plugins/install"
# Limit compilation concurrency for the existing 6 GB virtual machine.
cmake --build "$SIM_ROOT/gz_plugins/build" -j2
cmake --install "$SIM_ROOT/gz_plugins/build"
cd "$SIM_ROOT/ros2_ws"
colcon build --symlink-install --parallel-workers 2
source "$SIM_ROOT/ros2_ws/install/setup.bash"
cd "$ALG_ROOT"
colcon build --base-paths "$ALG_ROOT" --build-base "$ALG_ROOT/ros_build" \
  --install-base "$ALG_ROOT/ros_install" --parallel-workers 2 --symlink-install
echo "Build finished. Source: $ALG_ROOT/ros_install/setup.bash"
