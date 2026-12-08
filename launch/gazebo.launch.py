import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
import xacro


def generate_launch_description():
    package_share = get_package_share_directory("mecanum_ftc")
    gazebo_share = get_package_share_directory("ros_gz_sim")
    xacro_path = os.path.join(package_share, "urdf", "mecanum_robot.urdf.xacro")
    world_path = os.path.join(package_share, "worlds", "mecanum_world.sdf")
    robot_description = xacro.process_file(xacro_path).toxml()

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(gazebo_share, "launch", "gz_sim.launch.py")
        ),
        launch_arguments={"gz_args": f"-r {world_path}"}.items(),
    )
    state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        parameters=[
            {"robot_description": robot_description, "use_sim_time": True}
        ],
        output="screen",
    )
    spawn = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=[
            "-name",
            "mecanum_robot",
            "-topic",
            "robot_description",
            "-x",
            "0",
            "-y",
            "0",
            "-z",
            "0.10",
        ],
        output="screen",
    )
    bridge_arguments = [
        "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
        "/world/default/model/mecanum_robot/joint_state@sensor_msgs/msg/JointState[gz.msgs.Model",
    ]
    for wheel in ("front_left", "front_right", "rear_left", "rear_right"):
        bridge_arguments.append(
            f"/model/mecanum_robot/joint/{wheel}_joint/cmd_vel@std_msgs/msg/Float64]gz.msgs.Double"
        )
    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=bridge_arguments,
        remappings=[
            (
                "/world/default/model/mecanum_robot/joint_state",
                "/joint_states",
            )
        ],
        output="screen",
    )
    controller = Node(
        package="mecanum_ftc",
        executable="ftc_controller",
        parameters=[
            os.path.join(package_share, "config", "ros_parameters.yaml"),
            {"use_sim_time": True},
        ],
        output="screen",
    )
    return LaunchDescription([gazebo, state_publisher, spawn, bridge, controller])
