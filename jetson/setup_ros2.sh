#!/usr/bin/env bash
# =============================================================================
# Mini-SPOT: ROS 2 + micro-ROS agent on the Jetson Orin Nano.
# Ubuntu 24.04 -> ROS 2 Jazzy (the Mini-SPOT Jetson), Ubuntu 22.04 -> ROS 2 Humble.
# Run once, as your normal user (not sudo):
#
#   ./jetson/setup_ros2.sh                       # ROS 2 + agent via Docker
#   ./jetson/setup_ros2.sh --agent-from-source   # also build the agent natively
#
# Safe to re-run: every step checks first.
# =============================================================================
set -euo pipefail

if [ "$(id -u)" -eq 0 ]; then echo "run without sudo"; exit 1; fi
REPO="$(cd "$(dirname "$0")/.." && pwd)"
AGENT_FROM_SOURCE=0
[ "${1:-}" = "--agent-from-source" ] && AGENT_FROM_SOURCE=1

step() { echo; echo ">> $1"; }

. /etc/os-release
case "$VERSION_CODENAME" in
  noble) DISTRO=jazzy ;;
  jammy) DISTRO=humble ;;
  *) echo "Needs Ubuntu 24.04 (Jazzy) or 22.04 (Humble), found $PRETTY_NAME."; exit 1 ;;
esac

# the firmware's micro-ROS library must be built for the same ROS 2 distro as the agent
FW_DISTRO=$(sed -n 's/^board_microros_distro *= *//p' "$REPO/firmware/platformio.ini" | head -1)
if [ "$FW_DISTRO" != "$DISTRO" ]; then
  echo "firmware/platformio.ini has board_microros_distro = $FW_DISTRO, but this Jetson needs $DISTRO."
  echo "Change it to $DISTRO first (then: cd firmware && pio run -e microros -t clean_microros)."
  exit 1
fi

# --- ROS 2 (official deb install, docs.ros.org Ubuntu-Install-Debs) ---
if [ -f "/opt/ros/$DISTRO/setup.bash" ]; then
  step "ROS 2 $DISTRO already installed."
else
  step "Installing ROS 2 $DISTRO..."
  sudo apt-get update
  sudo apt-get install -y software-properties-common curl
  sudo add-apt-repository -y universe
  ROS_APT_SOURCE_VERSION=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest | grep -F "tag_name" | awk -F\" '{print $4}')
  curl -L -o /tmp/ros2-apt-source.deb \
    "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.${VERSION_CODENAME}_all.deb"
  sudo dpkg -i /tmp/ros2-apt-source.deb
  sudo apt-get update
  sudo apt-get install -y ros-$DISTRO-ros-base ros-dev-tools
  step "ROS 2 $DISTRO installed."
fi

if ! grep -q "/opt/ros/$DISTRO/setup.bash" "$HOME/.bashrc"; then
  echo "source /opt/ros/$DISTRO/setup.bash" >> "$HOME/.bashrc"
  step "added 'source /opt/ros/$DISTRO/setup.bash' to ~/.bashrc"
fi
# ROS setup scripts use unset variables, so relax -u while sourcing
set +u; source /opt/ros/$DISTRO/setup.bash; set -u

# --- micro-ROS agent ---
if command -v docker >/dev/null; then
  step "Pulling micro-ROS agent Docker image (arm64 build exists)..."
  sudo docker pull microros/micro-ros-agent:$DISTRO
  if ! groups "$USER" | grep -qw docker; then
    sudo usermod -aG docker "$USER"
    step "!!! added $USER to the docker group: log out and in again !!!"
  fi
else
  step "Docker not found; building the agent from source instead."
  AGENT_FROM_SOURCE=1
fi

if [ "$AGENT_FROM_SOURCE" -eq 1 ]; then
  if [ -f "$HOME/microros_ws/install/setup.bash" ]; then
    step "micro-ROS agent workspace already built."
  else
    step "Building micro-ROS agent from source (micro_ros_setup, $DISTRO branch)..."
    mkdir -p "$HOME/microros_ws/src"
    cd "$HOME/microros_ws"
    [ -d src/micro_ros_setup ] || git clone -b "$DISTRO" https://github.com/micro-ROS/micro_ros_setup.git src/micro_ros_setup
    sudo rosdep init 2>/dev/null || true
    rosdep update
    rosdep install --from-paths src --ignore-src -y
    colcon build
    set +u; source install/local_setup.bash; set -u
    ros2 run micro_ros_setup create_agent_ws.sh
    ros2 run micro_ros_setup build_agent.sh
  fi
  if ! grep -q "microros_ws/install/setup.bash" "$HOME/.bashrc"; then
    echo "source $HOME/microros_ws/install/setup.bash" >> "$HOME/.bashrc"
  fi
fi

# --- Mini-SPOT ROS 2 package ---
step "Building ros2_ws (mini_spot_ros)..."
cd "$REPO/ros2_ws"
colcon build --symlink-install
if ! grep -q "$REPO/ros2_ws/install/setup.bash" "$HOME/.bashrc"; then
  echo "source $REPO/ros2_ws/install/setup.bash" >> "$HOME/.bashrc"
fi

step "Done. Open a new terminal, then: ros2 launch mini_spot_ros robot.launch.py"
