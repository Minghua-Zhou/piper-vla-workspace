from __future__ import annotations

import ast
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple


@dataclass
class RobotConfig:
    model: str = "piper"
    firmware: str = "default"
    can_interface: str = "socketcan"
    can_channel: str = "can0"
    can_bitrate: int = 1000000
    control_hz: float = 30.0
    num_joints: int = 6
    joint_min_rad: List[float] = field(
        default_factory=lambda: [-2.60, 0.00, -2.90, -1.80, -1.20, -2.80]
    )
    joint_max_rad: List[float] = field(
        default_factory=lambda: [2.60, 3.10, 0.00, 1.80, 1.20, 2.80]
    )
    park_pose_rad: List[float] = field(
        default_factory=lambda: [0.0, 0.15, -0.30, 0.0, 0.15, 0.0]
    )
    ready_pose_rad: List[float] = field(
        default_factory=lambda: [0.0, 0.85, -1.10, 0.0, 0.55, 0.0]
    )
    gripper_min_m: float = 0.0
    gripper_max_m: float = 0.07
    gripper_default_force: float = 1.2
    gripper_max_force: float = 2.0


@dataclass
class SafetyConfig:
    default_max_joint_speed_rad_s: float = 0.45
    hard_max_joint_speed_rad_s: float = 0.90
    max_single_step_rad: float = 0.05
    homing_speed_rad_s: float = 0.35
    max_continuous_clamp_s: float = 25.0
    max_network_stall_s: float = 2.5


@dataclass
class CameraSpec:
    name: str
    type: str
    width: int = 640
    height: int = 480
    fps: int = 30
    policy_size: Tuple[int, int] = (224, 224)
    openpi_key: str = "observation/exterior_image_1_left"
    device: Any = 0
    fourcc: str = "MJPG"
    serial_number: str = ""
    enable_depth: bool = False
    enhance_wrist_rgb: bool = False
    ros2_rgb_topic: str = ""
    ros2_depth_topic: str = ""


@dataclass
class EndpointSpec:
    host: str = "127.0.0.1"
    port: int = 8000
    timeout_s: float = 3.0


@dataclass
class AsyncChunkConfig:
    chunk_size: int = 50
    refill_threshold: int = 18
    blend_steps: int = 6
    compensate_latency: bool = True
    max_skip_steps: int = 25
    action_mode: str = "absolute_joint"


@dataclass
class GraspRecoveryConfig:
    enabled: bool = True
    close_cmd_threshold_m: float = 0.025
    empty_width_threshold_m: float = 0.004
    confirm_frames: int = 6
    detect_mid_transit_drop: bool = True
    retreat_j2_delta_rad: float = -0.20
    retreat_j3_delta_rad: float = 0.20
    max_retries: int = 3


@dataclass
class WorkspaceConfig:
    robot: RobotConfig = field(default_factory=RobotConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    exterior_camera: CameraSpec = field(
        default_factory=lambda: CameraSpec(
            name="emeet_c960",
            type="opencv",
            openpi_key="observation/exterior_image_1_left",
        )
    )
    wrist_camera: CameraSpec = field(
        default_factory=lambda: CameraSpec(
            name="realsense_d405",
            type="realsense",
            enable_depth=True,
            openpi_key="observation/wrist_image_left",
        )
    )
    vla_endpoint: EndpointSpec = field(
        default_factory=lambda: EndpointSpec(host="127.0.0.1", port=8000, timeout_s=3.0)
    )
    sam3_endpoint: EndpointSpec = field(
        default_factory=lambda: EndpointSpec(host="127.0.0.1", port=8001, timeout_s=5.0)
    )
    async_chunking: AsyncChunkConfig = field(default_factory=AsyncChunkConfig)
    grasp_recovery: GraspRecoveryConfig = field(default_factory=GraspRecoveryConfig)


def _strip_yaml_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line


def _parse_yaml_scalar(raw: str) -> Any:
    val = raw.strip()
    if not val:
        return ""
    lower = val.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower in ("null", "none", "~"):
        return None
    if val.startswith("[") and val.endswith("]"):
        return ast.literal_eval(val)
    if (val.startswith('"') and val.endswith('"')) or (
        val.startswith("'") and val.endswith("'")
    ):
        return val[1:-1]
    try:
        if "." in val or "e" in lower:
            return float(val)
        return int(val)
    except ValueError:
        return val


def _fallback_parse_yaml(text: str) -> Dict[str, Any]:
    """Minimal indentation-based YAML parser for stdlib-only Mac testing."""
    root: Dict[str, Any] = {}
    stack: List[Tuple[int, Dict[str, Any]]] = [(-1, root)]

    for raw_line in text.splitlines():
        cleaned = _strip_yaml_comment(raw_line).rstrip()
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        stripped = cleaned.strip()
        if ":" not in stripped:
            continue
        key, rest = stripped.split(":", 1)
        key = key.strip()
        rest = rest.strip()

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if rest == "":
            child: Dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
        else:
            parent[key] = _parse_yaml_scalar(rest)
    return root


def load_raw_config(path: str | Path) -> Dict[str, Any]:
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8")
    if file_path.suffix.lower() == ".json":
        return json.loads(text)
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        return data or {}
    except ImportError:
        return _fallback_parse_yaml(text)


def _to_camera_spec(raw: Dict[str, Any], default: CameraSpec) -> CameraSpec:
    merged = {
        "name": raw.get("name", default.name),
        "type": raw.get("type", default.type),
        "width": int(raw.get("width", default.width)),
        "height": int(raw.get("height", default.height)),
        "fps": int(raw.get("fps", default.fps)),
        "policy_size": tuple(raw.get("policy_size", default.policy_size)),
        "openpi_key": raw.get("openpi_key", default.openpi_key),
        "device": raw.get("device", default.device),
        "fourcc": raw.get("fourcc", default.fourcc),
        "serial_number": str(raw.get("serial_number", default.serial_number)),
        "enable_depth": bool(raw.get("enable_depth", default.enable_depth)),
        "enhance_wrist_rgb": bool(raw.get("enhance_wrist_rgb", default.enhance_wrist_rgb)),
        "ros2_rgb_topic": str(raw.get("ros2_rgb_topic", default.ros2_rgb_topic)),
        "ros2_depth_topic": str(raw.get("ros2_depth_topic", default.ros2_depth_topic)),
    }
    return CameraSpec(**merged)


def load_workspace_config(path: str | Path | None = None) -> WorkspaceConfig:
    if path is None:
        cfg = WorkspaceConfig()
        _validate_config(cfg)
        return cfg

    raw = load_raw_config(path)
    r = raw.get("robot", {})
    s = raw.get("safety", {})
    cams = raw.get("cameras", {})
    eps = raw.get("endpoints", {})
    ac = raw.get("async_chunking", {})
    gr = raw.get("grasp_recovery", {})

    cfg = WorkspaceConfig(
        robot=RobotConfig(
            **{k: v for k, v in r.items() if k in RobotConfig.__dataclass_fields__}
        ),
        safety=SafetyConfig(
            **{k: v for k, v in s.items() if k in SafetyConfig.__dataclass_fields__}
        ),
        exterior_camera=_to_camera_spec(
            cams.get("exterior", {}), WorkspaceConfig().exterior_camera
        ),
        wrist_camera=_to_camera_spec(
            cams.get("wrist", {}), WorkspaceConfig().wrist_camera
        ),
        vla_endpoint=EndpointSpec(
            **{
                k: v
                for k, v in eps.get("vla", {}).items()
                if k in EndpointSpec.__dataclass_fields__
            }
        ),
        sam3_endpoint=EndpointSpec(
            **{
                k: v
                for k, v in eps.get("sam3", {}).items()
                if k in EndpointSpec.__dataclass_fields__
            }
        ),
        async_chunking=AsyncChunkConfig(
            **{
                k: v
                for k, v in ac.items()
                if k in AsyncChunkConfig.__dataclass_fields__
            }
        ),
        grasp_recovery=GraspRecoveryConfig(
            **{
                k: v
                for k, v in gr.items()
                if k in GraspRecoveryConfig.__dataclass_fields__
            }
        ),
    )
    _validate_config(cfg)
    return cfg


def _validate_config(cfg: WorkspaceConfig) -> None:
    if cfg.robot.num_joints != 6:
        raise ValueError("Single-arm PiPER expects exactly 6 arm joints.")
    for name, arr in [
        ("joint_min_rad", cfg.robot.joint_min_rad),
        ("joint_max_rad", cfg.robot.joint_max_rad),
        ("park_pose_rad", cfg.robot.park_pose_rad),
        ("ready_pose_rad", cfg.robot.ready_pose_rad),
    ]:
        if len(arr) != 6:
            raise ValueError(f"{name} must have length 6, got {len(arr)}")

    for i in range(6):
        lo, hi = cfg.robot.joint_min_rad[i], cfg.robot.joint_max_rad[i]
        if lo >= hi:
            raise ValueError(f"Invalid joint limit on J{i + 1}: [{lo}, {hi}]")
        if not (lo <= cfg.robot.park_pose_rad[i] <= hi):
            raise ValueError(f"park_pose_rad[{i}]={cfg.robot.park_pose_rad[i]} out of [{lo}, {hi}]")

    if cfg.safety.hard_max_joint_speed_rad_s > 1.0:
        raise ValueError(
            "Safety policy forbids hard_max_joint_speed_rad_s > 1.00 rad/s without explicit override."
        )
    if cfg.safety.default_max_joint_speed_rad_s > cfg.safety.hard_max_joint_speed_rad_s:
        raise ValueError("default_max_joint_speed_rad_s cannot exceed hard_max_joint_speed_rad_s.")
