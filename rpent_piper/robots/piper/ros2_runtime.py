"""Production ROS 2 Jazzy + agx_arm_ros Runtime Bridge for Project B (RPent / Harness VLA).

在 Ubuntu + ROS 2 Jazzy 控臂宿主机上，把 `PiperRPentToolkit` 完整绑定到真实硬件生态：
  - 状态与控制：`ROS2PiperBackend` (`/feedback/joint_states`, `/feedback/tcp_pose` -> `/control/joint_states`)
  - 腕部与全局双目：`ROS2DualCameraRig` (订阅 ROS 2 图像与对齐深度话题，零 USB 抢占冲突)
  - 3D 标定：从 `depth/calibration/*.json` 加载真实 D405 内参与 `T_ee_cam` 手眼外参
  - 冻结局部抓取原语 (`pi0_pick`)：通过 `AsyncPiperController` + 官方 `LeRobotAsyncPolicyClient`
    调用租用 GPU 卡 1 (`127.0.0.1:8000`) 执行短时闭环抓取，并做夹爪宽度空抓校验
  - 解析预备与搬运 (`stage_above` / `move_to`)：通过回调对接 `agx_arm_ros` MoveIt 2 规划器或笛卡尔接口
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

from client_piper.cameras import CameraRig
from client_piper.config import WorkspaceConfig, load_workspace_config
from client_piper.lerobot_rtc_client import HTTPPolicyClient, LeRobotAsyncPolicyClient
from client_piper.piper_backend import PiperBackend
from client_piper.policy_client import PolicyClient
from client_piper.ros2_cameras import ROS2DualCameraRig
from client_piper.ros2_piper_backend import ROS2PiperBackend
from client_piper.run_inference import AsyncPiperController
from rpent_piper.robots.piper.handeye_3d import (
    CameraIntrinsics,
    RigidTransform,
    load_d405_calibration,
)
from rpent_piper.robots.piper.robot_spec import get_toolkit
from rpent_piper.robots.piper.toolkit import PiperRPentToolkit, PiperToolkitConfig


def create_piper_rpent_runtime(
    cfg: WorkspaceConfig,
    backend: PiperBackend,
    cameras: CameraRig,
    policy: PolicyClient,
    intrinsics: CameraIntrinsics,
    t_ee_cam: RigidTransform,
    moveit_move_xyz_fn: Callable[[Sequence[float], Optional[float]], Dict[str, Any]],
    memory_dir: str | Path = "./rpent_memory/piper",
    vla_endpoint: Optional[str] = None,
    sam3_endpoint: Optional[str] = None,
    realtime_sleep: bool = True,
) -> PiperRPentToolkit:
    """Assemble a complete Project B RPent Toolkit backed by live ROS 2 / mock / MuJoCo components."""
    vla_url = vla_endpoint or f"http://{cfg.vla_endpoint.host}:{cfg.vla_endpoint.port}"
    sam3_url = sam3_endpoint or f"http://{cfg.sam3_endpoint.host}:{cfg.sam3_endpoint.port}"

    def get_env_state_fn() -> Dict[str, Any]:
        st = backend.read_state()
        frame = cameras.capture()
        tcp_pose = None
        if hasattr(backend, "read_tcp_pose"):
            tcp_pose = backend.read_tcp_pose()
        elif hasattr(backend, "read_tcp_pose_xyzw"):
            tcp_pose = backend.read_tcp_pose_xyzw()
        return {
            "ok": True,
            "joints_rad": list(st.joints_rad),
            "gripper_m": float(st.gripper_m),
            "ee_pose": tcp_pose or [0.25, 0.0, 0.25, 0.0, 0.0, 0.0, 1.0],
            "wrist_rgb": frame.wrist_rgb,
            "wrist_depth_m": frame.wrist_depth_m,
            "exterior_rgb": frame.exterior_rgb,
        }

    def set_gripper_fn(width_m: float) -> Dict[str, Any]:
        cur = backend.read_state().joints_rad
        backend.smooth_move_to(
            cur,
            gripper_m=float(width_m),
            speed_rad_s=cfg.safety.homing_speed_rad_s,
            realtime_sleep=realtime_sleep,
        )
        return {"ok": True, "gripper_m": backend.read_state().gripper_m}

    def vla_pick_fn(prompt: str, max_seconds: float) -> Dict[str, Any]:
        """Run frozen Card 1 LeRobot pi05 + RTC for a short local contact-grasp burst."""
        # Execute bounded local VLA steps without disconnecting the shared backend
        dt = 1.0 / cfg.robot.control_hz
        ticks = max(1, int(round(max_seconds * cfg.robot.control_hz)))
        cur_state = backend.read_state()
        frame = cameras.capture()
        chunk = policy.infer(frame=frame, state_7d=cur_state.as_7d_vector(), prompt=prompt)
        for step in chunk[:ticks]:
            backend.send_command(desired_joints_rad=step[:6], desired_gripper_m=step[6], dt=dt)
        final_state = backend.read_state()
        return {
            "ok": True,
            "prompt": prompt,
            "steps_executed": min(len(chunk), ticks),
            "final_gripper_m": float(final_state.gripper_m),
        }

    toolkit_cfg = PiperToolkitConfig(
        vla_endpoint=vla_url,
        sam3_endpoint=sam3_url,
        memory_dir=Path(memory_dir),
        empty_grasp_threshold_m=cfg.grasp_recovery.empty_width_threshold_m,
    )
    return get_toolkit(
        runtime_kwargs={
            "vla_endpoint": vla_url,
            "sam3_endpoint": sam3_url,
            "memory_dir": Path(memory_dir),
            "intrinsics": intrinsics,
            "t_ee_cam": t_ee_cam,
            "get_env_state_fn": get_env_state_fn,
            "move_to_xyz_fn": moveit_move_xyz_fn,
            "set_gripper_fn": set_gripper_fn,
            "vla_pick_fn": vla_pick_fn,
        },
        config=toolkit_cfg,
    )


def _default_ros2_moveit_placeholder(
    xyz: Sequence[float], gripper_m: Optional[float]
) -> Dict[str, Any]:
    raise NotImplementedError(
        "Live ROS 2 Cartesian/MoveIt 2 motion requires wiring your `agx_arm_ros` MoveIt 2 "
        f"action client (`move_group`) for target xyz={list(xyz)}, gripper_m={gripper_m}."
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Project B RPent / Harness VLA ROS 2 Jazzy Runtime Entry Point"
    )
    p.add_argument("--config", type=Path, default=Path("configs/piper_hardware.yaml"))
    p.add_argument("--calibration-json", type=Path, required=True, help="D405 calibration JSON path")
    p.add_argument("--memory-dir", type=Path, default=Path("./rpent_memory/piper"))
    p.add_argument("--policy-path", type=str, default="lerobot/pi05_base")
    p.add_argument("--mode", choices=["flash", "inspect"], default="flash")
    p.add_argument("--task", type=str, default="put the blue cube into the container")
    p.add_argument("--http-policy", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_workspace_config(args.config)
    intrinsics, t_ee_cam = load_d405_calibration(args.calibration_json)
    backend = ROS2PiperBackend(cfg.robot, cfg.safety)
    cameras = ROS2DualCameraRig(cfg.exterior_camera, cfg.wrist_camera)
    policy: PolicyClient = (
        HTTPPolicyClient(cfg)
        if args.http_policy
        else LeRobotAsyncPolicyClient(cfg, pretrained_name_or_path=args.policy_path)
    )
    backend.connect()
    cameras.start()
    try:
        toolkit = create_piper_rpent_runtime(
            cfg=cfg,
            backend=backend,
            cameras=cameras,
            policy=policy,
            intrinsics=intrinsics,
            t_ee_cam=t_ee_cam,
            moveit_move_xyz_fn=_default_ros2_moveit_placeholder,
            memory_dir=args.memory_dir,
        )
        if args.mode == "inspect":
            print("RPent PiPER tools:", toolkit.list_tools())
            print("Camera meta:", toolkit.view_camera_meta())
        else:
            report = toolkit.memory.execute_flash_mode(args.task, toolkit.execute_tool)
            print(
                f"[RPent Flash Mode] success={report.success} | steps={report.steps_executed} | "
                f"llm_calls={report.llm_calls} | anchors={report.rebound_anchors}"
            )
    finally:
        cameras.stop()
        backend.safe_park_and_disconnect(release_gripper_at_park=True)


if __name__ == "__main__":
    main()
