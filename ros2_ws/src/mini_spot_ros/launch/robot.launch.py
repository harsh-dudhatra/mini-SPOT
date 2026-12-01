"""Start the micro-ROS agent (and optionally a test node) in one command.

    ros2 launch mini_spot_ros robot.launch.py                     # agent only
    ros2 launch mini_spot_ros robot.launch.py test:=home          # + hold home pose
    ros2 launch mini_spot_ros robot.launch.py test:=walk          # + Harsh's trot, IN THE AIR
    ros2 launch mini_spot_ros robot.launch.py test:=joints        # + one topic per servo (/joint/<name>)
    ros2 launch mini_spot_ros robot.launch.py agent:=native       # agent built from source
    ros2 launch mini_spot_ros robot.launch.py agent:=fake         # no robot: fake ESP32 node
    ros2 launch mini_spot_ros robot.launch.py baud:=115200        # only if 921600 fails; then set BAUD = 115200 in the firmware too
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import LaunchConfigurationEquals
from launch.substitutions import EnvironmentVariable, LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    dev = LaunchConfiguration("dev")
    baud = LaunchConfiguration("baud")
    agent = LaunchConfiguration("agent")
    test = LaunchConfiguration("test")

    return LaunchDescription([
        DeclareLaunchArgument("dev", default_value="/dev/mini-spot", description="ESP32 serial port"),
        DeclareLaunchArgument("baud", default_value="921600", description="must match BAUD in the firmware"),
        DeclareLaunchArgument("agent", default_value="docker", description="docker | native | fake | none"),
        DeclareLaunchArgument("test", default_value="none", description="none | home | walk | joints"),

        # micro-ROS agent in Docker (image has amd64 and arm64 builds), same distro as the
        # sourced ROS 2 (jazzy on the Jetson); the firmware must be built for it too
        ExecuteProcess(
            condition=LaunchConfigurationEquals("agent", "docker"),
            cmd=["docker", "run", "--rm", "--name", "micro_ros_agent", "--net=host", "--privileged",
                 "-v", "/dev:/dev", "-v", "/dev/shm:/dev/shm",
                 ["microros/micro-ros-agent:", EnvironmentVariable("ROS_DISTRO", default_value="jazzy")], "serial", "--dev", dev, "-b", baud],
            output="screen",
        ),
        # micro-ROS agent built from source (jetson/setup_ros2.sh --agent-from-source)
        Node(
            condition=LaunchConfigurationEquals("agent", "native"),
            package="micro_ros_agent", executable="micro_ros_agent",
            arguments=["serial", "--dev", dev, "-b", baud], output="screen",
        ),
        # no robot: python stand-in with the same topics and checks
        Node(
            condition=LaunchConfigurationEquals("agent", "fake"),
            package="mini_spot_ros", executable="fake_esp32", output="screen",
        ),

        Node(condition=LaunchConfigurationEquals("test", "home"),
             package="mini_spot_ros", executable="home_pose", output="screen"),
        Node(condition=LaunchConfigurationEquals("test", "walk"),
             package="mini_spot_ros", executable="walk_test", output="screen"),
        Node(condition=LaunchConfigurationEquals("test", "joints"),
             package="mini_spot_ros", executable="joint_controller", output="screen"),
    ])
