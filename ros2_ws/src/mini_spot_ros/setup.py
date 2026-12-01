from glob import glob
from setuptools import setup

package_name = "mini_spot_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Mini-SPOT team",
    maintainer_email="noreply@example.com",
    description="Mini-SPOT ROS 2 test nodes for the micro-ROS ESP32 firmware",
    license="TODO",
    entry_points={
        "console_scripts": [
            "home_pose = mini_spot_ros.home_pose:main",
            "walk_test = mini_spot_ros.walk_test:main",
            "bringup_check = mini_spot_ros.bringup_check:main",
            "fake_esp32 = mini_spot_ros.fake_esp32:main",
            "joint_controller = mini_spot_ros.joint_controller:main",
        ],
    },
)
