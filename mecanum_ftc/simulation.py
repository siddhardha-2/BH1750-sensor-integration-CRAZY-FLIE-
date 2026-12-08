"""Mecanum kinematics, synthetic DMD identification, and FTC experiment."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


WHEELS = ("front_left", "front_right", "rear_left", "rear_right")


def mecanum_matrix(radius: float, half_length: float, half_width: float) -> np.ndarray:
    """Map wheel angular rates to body twist for a standard Mecanum layout."""
    lever = half_length + half_width
    return (radius / 4.0) * np.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0, -1.0],
            [-1.0 / lever, 1.0 / lever, -1.0 / lever, 1.0 / lever],
        ],
        dtype=float,
    )


def identify_healthy_dmd(dt: float, time_constant: float) -> tuple[float, float, float]:
    """Fit the scalar DMDc model omega[k+1] = a*omega[k] + b*u[k]."""
    count = int(10.0 / dt) + 1
    times = np.arange(count) * dt
    command = 5.0 * np.sin(0.7 * times) + 3.0 * np.sin(1.9 * times + 0.4)
    decay = np.exp(-dt / time_constant)
    velocity = np.zeros(count, dtype=float)
    for index in range(count - 1):
        velocity[index + 1] = decay * velocity[index] + (1.0 - decay) * command[index]
    design = np.column_stack((velocity[:-1], command[:-1]))
    coefficients, _, _, _ = np.linalg.lstsq(design, velocity[1:], rcond=None)
    residual = velocity[1:] - design @ coefficients
    fit_rmse = float(np.sqrt(np.mean(residual**2)))
    return float(coefficients[0]), float(coefficients[1]), fit_rmse


def reference(time_s: float, radius: float, frequency: float) -> tuple[np.ndarray, np.ndarray]:
    """Circular reference, parameterized to match the supplied figure's phase."""
    angle = frequency * time_s
    pose = np.array([radius * np.sin(angle), radius * np.cos(angle), 0.0])
    velocity = np.array(
        [radius * frequency * np.cos(angle), -radius * frequency * np.sin(angle), 0.0]
    )
    return pose, velocity


def wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def _simulate_case(
    name: str,
    times: np.ndarray,
    config: dict,
    inverse_kinematics: np.ndarray,
    body_kinematics: np.ndarray,
    dmd_a: float,
    dmd_b: float,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    trajectory = config["trajectory"]
    actuator = config["actuator"]
    controller = config["controller"]
    observer = config["observer"]
    wheel_limit = float(actuator["max_wheel_speed_rad_s"])
    dt = float(times[1] - times[0])

    states = np.zeros((len(times), 3), dtype=float)
    states[0] = reference(
        float(times[0]),
        float(trajectory["radius_m"]),
        float(trajectory["angular_frequency_rad_s"]),
    )[0]
    references = np.zeros_like(states)
    body_twists = np.zeros_like(states)
    wheel_commands = np.zeros((len(times), 4), dtype=float)
    wheel_speeds = np.zeros_like(wheel_commands)
    true_efficiencies = np.ones_like(wheel_commands)
    estimated_efficiencies = np.ones_like(wheel_commands)
    efficiency = np.ones(4, dtype=float)
    estimate = np.ones(4, dtype=float)
    omega = np.zeros(4, dtype=float)
    measured_omega = np.zeros(4, dtype=float)
    previous_command = np.zeros(4, dtype=float)
    previous_measurement = measured_omega.copy()

    events = sorted(
        (
            (float(event[0]), int(event[1]), float(event[2]))
            for event in config["faults"]["schedule"]
        )
        if name != "nominal"
        else ()
    )
    event_index = 0
    decay = dmd_a
    input_gain = dmd_b
    estimator_gain = float(observer["effectiveness_filter_gain"])
    min_command = float(observer["minimum_identifiable_command_rad_s"])

    for index, time_s in enumerate(times):
        while event_index < len(events) and time_s >= events[event_index][0]:
            _, wheel, level = events[event_index]
            efficiency[wheel] = level
            event_index += 1

        desired_pose, desired_velocity = reference(
            time_s,
            float(trajectory["radius_m"]),
            float(trajectory["angular_frequency_rad_s"]),
        )
        references[index] = desired_pose
        x, y, heading = states[index]
        position_error = desired_pose[:2] - np.array([x, y])
        global_velocity = desired_velocity[:2] + float(controller["position_gain"]) * position_error
        cos_heading, sin_heading = np.cos(heading), np.sin(heading)
        rotation_inverse = np.array(
            [[cos_heading, sin_heading], [-sin_heading, cos_heading]]
        )
        body_velocity = rotation_inverse @ global_velocity
        body_velocity = np.clip(
            body_velocity,
            -float(controller["max_linear_speed_m_s"]),
            float(controller["max_linear_speed_m_s"]),
        )
        heading_error = wrap_angle(desired_pose[2] - heading)
        body_twist = np.array(
            [
                body_velocity[0],
                body_velocity[1],
                desired_velocity[2] + float(controller["heading_gain"]) * heading_error,
            ]
        )
        body_twist[2] = np.clip(
            body_twist[2],
            -float(controller["max_angular_speed_rad_s"]),
            float(controller["max_angular_speed_rad_s"]),
        )
        body_twists[index] = body_twist
        if name == "ftc":
            allocated = np.linalg.pinv(body_kinematics @ np.diag(estimate)) @ body_twist
        else:
            allocated = inverse_kinematics @ body_twist
        command = np.clip(allocated, -wheel_limit, wheel_limit)
        wheel_commands[index] = command
        true_efficiencies[index] = efficiency

        if index + 1 < len(times):
            omega = decay * omega + input_gain * efficiency * command
            measurement = omega + rng.normal(
                0.0, float(actuator["measurement_noise_std_rad_s"]), size=4
            )
            for wheel in range(4):
                if abs(previous_command[wheel]) >= min_command and input_gain > 1e-8:
                    raw = (
                        measurement[wheel] - decay * previous_measurement[wheel]
                    ) / (input_gain * previous_command[wheel])
                    raw = float(np.clip(raw, 0.0, 1.0))
                    estimate[wheel] += estimator_gain * (raw - estimate[wheel])
            measured_omega = measurement
            wheel_speeds[index + 1] = measured_omega
            estimated_efficiencies[index + 1] = estimate
            previous_measurement = measured_omega.copy()
            previous_command = command.copy()

            actual_body_twist = body_kinematics @ omega
            next_x, next_y, next_heading = states[index]
            global_x_velocity = (
                np.cos(next_heading) * actual_body_twist[0]
                - np.sin(next_heading) * actual_body_twist[1]
            )
            global_y_velocity = (
                np.sin(next_heading) * actual_body_twist[0]
                + np.cos(next_heading) * actual_body_twist[1]
            )
            states[index + 1] = [
                next_x + dt * global_x_velocity,
                next_y + dt * global_y_velocity,
                wrap_angle(next_heading + dt * actual_body_twist[2]),
            ]

    errors = states - references
    errors[:, 2] = np.array([wrap_angle(value) for value in errors[:, 2]])
    return {
        "time_s": times,
        "pose_x_m": states[:, 0],
        "pose_y_m": states[:, 1],
        "pose_yaw_rad": states[:, 2],
        "ref_x_m": references[:, 0],
        "ref_y_m": references[:, 1],
        "ref_yaw_rad": references[:, 2],
        "error_x_m": errors[:, 0],
        "error_y_m": errors[:, 1],
        "error_yaw_rad": errors[:, 2],
        "cmd_vx_m_s": body_twists[:, 0],
        "cmd_vy_m_s": body_twists[:, 1],
        "cmd_wz_rad_s": body_twists[:, 2],
        **{
            f"cmd_{wheel}_rad_s": wheel_commands[:, i]
            for i, wheel in enumerate(WHEELS)
        },
        **{
            f"omega_{wheel}_rad_s": wheel_speeds[:, i]
            for i, wheel in enumerate(WHEELS)
        },
        **{
            f"lambda_{wheel}": true_efficiencies[:, i]
            for i, wheel in enumerate(WHEELS)
        },
        **{
            f"lambda_hat_{wheel}": estimated_efficiencies[:, i]
            for i, wheel in enumerate(WHEELS)
        },
    }


def run_experiment(config: dict, output: Path, duration: float, dt: float) -> None:
    """Run all three cases and persist raw time-series, metrics, and DMD fit."""
    if duration <= 0.0 or dt <= 0.0:
        raise ValueError("duration and dt must be positive")
    geometry = config["geometry"]
    body_matrix = mecanum_matrix(
        float(geometry["wheel_radius_m"]),
        float(geometry["half_length_m"]),
        float(geometry["half_width_m"]),
    )
    inverse = np.linalg.pinv(body_matrix)
    times = np.arange(0.0, duration + dt * 0.5, dt)
    dmd_a, dmd_b, dmd_rmse = identify_healthy_dmd(
        dt, float(config["actuator"]["time_constant_s"])
    )
    cases = {
        case: _simulate_case(
            case,
            times,
            config,
            inverse,
            body_matrix,
            dmd_a,
            dmd_b,
            np.random.default_rng(20261208 + index),
        )
        for index, case in enumerate(("nominal", "faulty", "ftc"))
    }
    output.mkdir(parents=True, exist_ok=True)

    first = next(iter(cases.values()))
    fields = ["case", *first.keys()]
    with (output / "timeseries.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for case, values in cases.items():
            for row in range(len(times)):
                writer.writerow(
                    {"case": case, **{key: float(value[row]) for key, value in values.items()}}
                )

    metrics = {}
    for case, values in cases.items():
        metrics[case] = {}
        for axis in ("error_x_m", "error_y_m", "error_yaw_rad"):
            metrics[case][axis.replace("error_", "rmse_")] = float(
                np.sqrt(np.mean(values[axis] ** 2))
            )
        metrics[case]["peak_position_error_m"] = float(
            np.max(np.hypot(values["error_x_m"], values["error_y_m"]))
        )
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=["case", *next(iter(metrics.values())).keys()],
            lineterminator="\n",
        )
        writer.writeheader()
        for case, values in metrics.items():
            writer.writerow({"case": case, **values})

    with (output / "dmd_model.json").open("w", encoding="utf-8") as stream:
        json.dump(
            {
                "model": "omega[k+1] = a*omega[k] + b*u[k]",
                "a": dmd_a,
                "b": dmd_b,
                "healthy_fit_rmse_rad_s": dmd_rmse,
                "training_data": "synthetic healthy multisine",
                "wheel_order": list(WHEELS),
            },
            stream,
            indent=2,
        )

    _write_plots(cases, output)


def _write_plots(cases: dict[str, dict[str, np.ndarray]], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"nominal": "#1677c8", "faulty": "#ef6c00", "ftc": "#d81b60"}
    labels = {"nominal": "Healthy", "faulty": "Faulty, no FTC", "ftc": "FTC"}
    for key, filename, ylabel, title in (
        ("pose_x_m", "tracking_x.png", "x (m)", "Global x tracking"),
        ("pose_y_m", "tracking_y.png", "y (m)", "Global y tracking"),
        ("pose_yaw_rad", "heading.png", "Heading (rad)", "Heading tracking"),
    ):
        figure, axis = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
        for case, values in cases.items():
            axis.plot(values["time_s"], values[key], color=colors[case], label=labels[case])
        axis.plot(
            next(iter(cases.values()))["time_s"],
            next(iter(cases.values()))[{"pose_x_m": "ref_x_m", "pose_y_m": "ref_y_m", "pose_yaw_rad": "ref_yaw_rad"}[key]],
            "k--",
            linewidth=1.2,
            label="Reference",
        )
        axis.set(xlabel="Time (s)", ylabel=ylabel, title=title)
        axis.grid(True, alpha=0.3)
        axis.legend()
        figure.savefig(output / filename, dpi=160)
        plt.close(figure)

    figure, axis = plt.subplots(figsize=(6, 6), constrained_layout=True)
    for case, values in cases.items():
        axis.plot(values["pose_x_m"], values["pose_y_m"], color=colors[case], label=labels[case])
    values = next(iter(cases.values()))
    axis.plot(values["ref_x_m"], values["ref_y_m"], "k--", linewidth=1.2, label="Reference")
    axis.set(xlabel="x (m)", ylabel="y (m)", title="Circular trajectory")
    axis.set_aspect("equal", adjustable="datalim")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.savefig(output / "trajectory_xy.png", dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(4, 1, figsize=(9, 8), sharex=True, constrained_layout=True)
    values = cases["ftc"]
    for wheel_index, (wheel, axis) in enumerate(zip(WHEELS, axes)):
        axis.step(
            values["time_s"],
            values[f"lambda_{wheel}"],
            where="post",
            color="#777777",
            label="True injected efficiency",
        )
        axis.plot(
            values["time_s"],
            values[f"lambda_hat_{wheel}"],
            color="#1677c8",
            linewidth=1.0,
            label="DMD observer estimate",
        )
        axis.set_ylabel(f"Wheel {wheel_index + 1}\nEffectiveness")
        axis.set_ylim(-0.05, 1.1)
        axis.grid(True, alpha=0.3)
        if wheel_index == 0:
            axis.legend(loc="upper right", ncol=2)
    axes[-1].set_xlabel("Time (s)")
    figure.suptitle("Actuator effectiveness estimation (FTC run)")
    figure.savefig(output / "effectiveness.png", dpi=160)
    plt.close(figure)
