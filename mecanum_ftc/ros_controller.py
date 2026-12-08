"""ROS 2 wheel allocator with online actuator-effectiveness estimation."""

import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray

from mecanum_ftc.simulation import WHEELS, mecanum_matrix


class MecanumFTCController(Node):
    def __init__(self) -> None:
        super().__init__("mecanum_ftc_controller")
        self.declare_parameter("wheel_radius_m", 0.04)
        self.declare_parameter("half_length_m", 0.09)
        self.declare_parameter("half_width_m", 0.09)
        self.declare_parameter("actuator_time_constant_s", 0.08)
        self.declare_parameter("max_wheel_speed_rad_s", 20.0)
        self.declare_parameter("fault_schedule", [20.0, 0.0, 0.60, 40.0, 1.0, 0.80, 60.0, 2.0, 0.40, 80.0, 3.0, 0.0])
        self.declare_parameter("fault_injection", True)
        self.declare_parameter("ftc_enabled", True)

        matrix = mecanum_matrix(
            self.get_parameter("wheel_radius_m").value,
            self.get_parameter("half_length_m").value,
            self.get_parameter("half_width_m").value,
        )
        self._body_matrix = matrix
        self._inverse_matrix = np.linalg.pinv(matrix)
        self._tau = float(self.get_parameter("actuator_time_constant_s").value)
        self._wheel_limit = float(self.get_parameter("max_wheel_speed_rad_s").value)
        self._schedule = np.asarray(
            self.get_parameter("fault_schedule").value, dtype=float
        ).reshape((-1, 3))
        self._fault_injection = bool(self.get_parameter("fault_injection").value)
        self._ftc_enabled = bool(self.get_parameter("ftc_enabled").value)
        self._efficiency = np.ones(4, dtype=float)
        self._estimate = np.ones(4, dtype=float)
        self._measurement = np.zeros(4, dtype=float)
        self._previous_measurement = np.zeros(4, dtype=float)
        self._previous_request = np.zeros(4, dtype=float)
        self._body_command = np.zeros(3, dtype=float)
        self._pose = np.zeros(3, dtype=float)
        self._start_time: float | None = None
        self._previous_tick: float | None = None
        self._measurement_ready = False
        self._warned_missing_joints = False

        self._command_publishers = [
            self.create_publisher(
                Float64,
                f"/model/mecanum_robot/joint/{wheel}_joint/cmd_vel",
                10,
            )
            for wheel in WHEELS
        ]
        self._health_publisher = self.create_publisher(
            Float64MultiArray, "/fault_effectiveness", 10
        )
        self._odom_publisher = self.create_publisher(Odometry, "/odom", 10)
        self.create_subscription(Twist, "/cmd_vel", self._command_callback, 10)
        self.create_subscription(
            JointState, "/joint_states", self._joint_state_callback, 10
        )
        self.create_timer(0.01, self._control_tick)

    def _command_callback(self, message: Twist) -> None:
        self._body_command = np.array(
            [message.linear.x, message.linear.y, message.angular.z], dtype=float
        )

    def _joint_state_callback(self, message: JointState) -> None:
        positions = {name: index for index, name in enumerate(message.name)}
        try:
            velocities = np.array(
                [
                    message.velocity[positions[f"{wheel}_joint"]]
                    for wheel in WHEELS
                ],
                dtype=float,
            )
        except (KeyError, IndexError):
            if not self._warned_missing_joints:
                self.get_logger().warning(
                    "Waiting for all four wheel joints in /joint_states"
                )
                self._warned_missing_joints = True
            return
        self._previous_measurement = self._measurement.copy()
        self._measurement = velocities
        self._measurement_ready = True

    def _fault_levels(self, elapsed: float) -> np.ndarray:
        levels = np.ones(4, dtype=float)
        if self._fault_injection:
            for event_time, wheel, level in self._schedule:
                if elapsed >= event_time:
                    levels[int(wheel)] = level
        return levels

    def _control_tick(self) -> None:
        now = self.get_clock().now().nanoseconds * 1e-9
        if self._start_time is None:
            self._start_time = now
            self._previous_tick = now
        elapsed = max(0.0, now - self._start_time)
        dt = max(1e-4, now - self._previous_tick)
        self._previous_tick = now

        decay = math.exp(-dt / self._tau)
        input_gain = 1.0 - decay
        if self._measurement_ready and input_gain > 1e-8:
            for wheel in range(4):
                if abs(self._previous_request[wheel]) > 0.15:
                    raw = (
                        self._measurement[wheel]
                        - decay * self._previous_measurement[wheel]
                    ) / (input_gain * self._previous_request[wheel])
                    self._estimate[wheel] += 0.12 * (
                        np.clip(raw, 0.0, 1.0) - self._estimate[wheel]
                    )

        if self._ftc_enabled:
            requested = np.linalg.pinv(
                self._body_matrix @ np.diag(self._estimate)
            ) @ self._body_command
        else:
            requested = self._inverse_matrix @ self._body_command
        requested = np.clip(requested, -self._wheel_limit, self._wheel_limit)
        levels = self._fault_levels(elapsed)
        applied = requested * levels
        for publisher, value in zip(self._command_publishers, applied):
            message = Float64()
            message.data = float(value)
            publisher.publish(message)
        self._previous_request = requested

        health = Float64MultiArray()
        health.data = [float(value) for value in self._estimate]
        self._health_publisher.publish(health)

        if self._measurement_ready:
            self._integrate_odometry(dt)
            self._publish_odometry()

    def _integrate_odometry(self, dt: float) -> None:
        body_twist = self._body_matrix @ self._measurement
        heading = self._pose[2]
        self._pose[0] += dt * (
            math.cos(heading) * body_twist[0] - math.sin(heading) * body_twist[1]
        )
        self._pose[1] += dt * (
            math.sin(heading) * body_twist[0] + math.cos(heading) * body_twist[1]
        )
        self._pose[2] = math.atan2(
            math.sin(heading + dt * body_twist[2]),
            math.cos(heading + dt * body_twist[2]),
        )

    def _publish_odometry(self) -> None:
        message = Odometry()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = "odom"
        message.child_frame_id = "base_link"
        message.pose.pose.position.x = float(self._pose[0])
        message.pose.pose.position.y = float(self._pose[1])
        message.pose.pose.orientation.z = math.sin(self._pose[2] / 2.0)
        message.pose.pose.orientation.w = math.cos(self._pose[2] / 2.0)
        body_twist = self._body_matrix @ self._measurement
        message.twist.twist.linear.x = float(body_twist[0])
        message.twist.twist.linear.y = float(body_twist[1])
        message.twist.twist.angular.z = float(body_twist[2])
        self._odom_publisher.publish(message)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MecanumFTCController()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
