from glob import glob
import os

from setuptools import find_packages, setup


package_name = "mecanum_ftc"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "urdf"), glob("urdf/*")),
        (os.path.join("share", package_name, "worlds"), glob("worlds/*")),
        (os.path.join("share", package_name, "config"), glob("config/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Mecanum FTC Project",
    maintainer_email="maintainer@example.com",
    description="Data-driven fault-tolerant control for a Mecanum robot",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "ftc_controller = mecanum_ftc.ros_controller:main",
        ],
    },
)
