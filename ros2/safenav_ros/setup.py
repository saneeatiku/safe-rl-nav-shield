from setuptools import find_packages, setup

package_name = "safenav_ros"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/shield.launch.py"]),
    ],
    install_requires=["setuptools", "safenav"],
    zip_safe=True,
    maintainer="Your Name",
    maintainer_email="you@example.com",
    description="ROS 2 cmd_vel safety filter wrapping the safenav predictive shield",
    license="MIT",
    entry_points={"console_scripts": ["shield_node = safenav_ros.shield_node:main"]},
)
