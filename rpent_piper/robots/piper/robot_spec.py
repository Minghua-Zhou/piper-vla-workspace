"""Official RLinf/RPent RobotSpec entry points (`get_robot_spec` & `get_toolkit`) for Single-Arm PiPER."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .handeye_3d import CameraIntrinsics, RigidTransform
from .toolkit import PiperRPentToolkit, PiperToolkitConfig


@dataclass
class PiperRobotSpec:
    name: str = "piper"
    dof: int = 7
    control_hz: float = 15.0
    vla_backend: str = "lerobot_pi05_rtc"
    perception_backend: str = "sam3_realsense_d405"
    motion_backend: str = "agx_arm_ros_moveit2"
    cli_args: List[str] = field(
        default_factory=lambda: [
            "--vla-endpoint",
            "--sam3-endpoint",
            "--calibration-json",
            "--memory-dir",
            "--mode",
        ]
    )
    system_prompt: str = (
        "You are controlling a single-arm AgileX PiPER (6-DoF + parallel gripper) with a wrist "
        "RealSense D405 RGB-D camera and an exterior eMeet C960 camera. "
        "Use `segment` (SAM 3) + `back_project` for 3D grounding, `push_aside` to clear blocking "
        "obstacles cleanly, `stage_above` to place the wrist into pi05's in-distribution view, "
        "`pi0_pick` (frozen LeRobot pi05) strictly for short-burst local contact grasping, and "
        "`move_to` + `release` for collision-free transport."
    )


def get_robot_spec() -> PiperRobotSpec:
    return PiperRobotSpec()


def get_toolkit(
    *,
    runtime_kwargs: Dict[str, Any],
    dashboard_events: Optional[Any] = None,
    config: Optional[PiperToolkitConfig] = None,
) -> PiperRPentToolkit:
    """Standard RPent toolkit factory binding hardware/MuJoCo callbacks and memory directory."""
    del dashboard_events
    cfg = config or PiperToolkitConfig(
        vla_endpoint=str(runtime_kwargs.get("vla_endpoint", "http://127.0.0.1:8000")),
        sam3_endpoint=str(runtime_kwargs.get("sam3_endpoint", "http://127.0.0.1:8001")),
        memory_dir=Path(runtime_kwargs.get("memory_dir", "./rpent_memory/piper")),
    )
    intrinsics: CameraIntrinsics = runtime_kwargs["intrinsics"]
    t_ee_cam: RigidTransform = runtime_kwargs["t_ee_cam"]
    return PiperRPentToolkit(
        cfg=cfg,
        intrinsics=intrinsics,
        t_ee_cam=t_ee_cam,
        get_env_state_fn=runtime_kwargs["get_env_state_fn"],
        move_to_xyz_fn=runtime_kwargs["move_to_xyz_fn"],
        set_gripper_fn=runtime_kwargs["set_gripper_fn"],
        vla_pick_fn=runtime_kwargs["vla_pick_fn"],
        calib_bundle=runtime_kwargs.get("calib_bundle"),
    )
