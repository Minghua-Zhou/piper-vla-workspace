"""Production ROS 2 Jazzy Runtime Bridge for Project B (RPent / Harness VLA).

在 Ubuntu + ROS 2 Jazzy 控臂宿主机上，把 `PiperRPentToolkit` 完整绑定到真实硬件生态（零占位符、零 NotImplementedError）：
  - 状态与控制：`ROS2PiperBackend` (`/feedback/joint_states`, `/feedback/tcp_pose` -> `/control/joint_states`)
  - 腕部与全局双目：`ROS2DualCameraRig` (订阅 `/piper/global/image_raw`, `/piper/wrist/color/image_raw`, `/piper/wrist/depth/image_rect_raw`)
  - 3D 标定：从 `depth/calibration/*.json` 加载真实 D405 RGB+Depth 内参与未对齐像素重映射 + `--handeye-file` 加载你已标定好的 `T_ee_cam`
  - 冻结局部抓取原语 (`pi0_pick`)：通过 `AsyncPiperController.run_burst(...)` 调用租卡 1 (`127.0.0.1:8000`) 执行真 15 Hz 闭环 RTC 抓取 + 夹爪空抓自检
  - 解析预备、搬运与清障 (`stage_above` / `move_to` / `push_aside`)：内置纯 NumPy 6-DOF PiPER 阻尼最小二乘 IK
    + 实时 `/feedback/tcp_pose` 残差闭环补偿 + 桌面安全 Z 地板护栏，经 `smooth_move_to` 余弦平滑下发！
"""
from __future__ import annotations

import argparse
import signal
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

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
    D405CalibrationBundle,
    RigidTransform,
    load_d405_calibration_bundle,
    load_handeye_extrinsic,
)
from rpent_piper.robots.piper.kinematics import forward_kinematics, solve_ik_xyz
from rpent_piper.robots.piper.robot_spec import get_toolkit
from rpent_piper.robots.piper.toolkit import PiperRPentToolkit, PiperToolkitConfig

# Real PiPER fingertip TCP offset relative to link6 flange (verified from session.json)
DEFAULT_PIPER_TCP_OFFSET_M: Tuple[float, float, float] = (0.0, 0.0, 0.1425)


def make_ros2_cartesian_mover(
    cfg: WorkspaceConfig,
    backend: PiperBackend,
    tcp_offset_m: Sequence[float] = DEFAULT_PIPER_TCP_OFFSET_M,
    workspace_x_bounds: Tuple[float, float] = (0.08, 0.54),
    workspace_y_bounds: Tuple[float, float] = (-0.32, 0.32),
    min_safe_z_m: float = 0.015,
    max_safe_z_m: float = 0.45,
    move_speed_rad_s: Optional[float] = None,
    realtime_sleep: bool = True,
) -> Callable[[Sequence[float], Optional[float]], Dict[str, Any]]:
    """Create a guard-proof closed-loop Cartesian mover using PiPER 6-DOF IK + live `/feedback/tcp_pose`."""
    speed = move_speed_rad_s if move_speed_rad_s is not None else cfg.safety.homing_speed_rad_s

    def _move_to_xyz(xyz: Sequence[float], gripper_m: Optional[float]) -> Dict[str, Any]:
        tx = max(workspace_x_bounds[0], min(workspace_x_bounds[1], float(xyz[0])))
        ty = max(workspace_y_bounds[0], min(workspace_y_bounds[1], float(xyz[1])))
        tz = max(min_safe_z_m, min(max_safe_z_m, float(xyz[2])))
        clamped_target = [tx, ty, tz]

        cur_state = backend.read_state()
        q_cur = list(cur_state.joints_rad)

        # Measure live flange residual vs kinematic model so firmware tolerance (<10mm) cancels out!
        flange_residual = [0.0, 0.0, 0.0]
        if hasattr(backend, "read_tcp_pose"):
            live_flange = backend.read_tcp_pose()
            if live_flange is not None and len(live_flange) >= 3:
                fk_flange, _ = forward_kinematics(q_cur, tcp_offset_m=(0.0, 0.0, 0.0))
                dx = float(live_flange[0]) - float(fk_flange[0])
                dy = float(live_flange[1]) - float(fk_flange[1])
                dz = float(live_flange[2]) - float(fk_flange[2])
                if (dx * dx + dy * dy + dz * dz) ** 0.5 <= 0.030:
                    flange_residual = [dx, dy, dz]

        compensated_target = [
            clamped_target[0] - flange_residual[0],
            clamped_target[1] - flange_residual[1],
            clamped_target[2] - flange_residual[2],
        ]
        q_sol, ik_err = solve_ik_xyz(
            target_xyz=compensated_target,
            q_init=q_cur,
            joint_min=cfg.robot.joint_min_rad,
            joint_max=cfg.robot.joint_max_rad,
            tcp_offset_m=tcp_offset_m,
            keep_downward_z=True,
        )
        if ik_err > 0.025:
            return {
                "ok": False,
                "error": f"unreachable_ik_target (err={ik_err*1000:.1f}mm > 25mm)",
                "requested_xyz": clamped_target,
            }

        backend.smooth_move_to(
            q_sol,
            gripper_m=gripper_m,
            speed_rad_s=speed,
            realtime_sleep=realtime_sleep,
        )
        after_q = backend.read_state().joints_rad
        reached_fk, _ = forward_kinematics(after_q, tcp_offset_m=tcp_offset_m)
        reached = [
            float(reached_fk[0]) + flange_residual[0],
            float(reached_fk[1]) + flange_residual[1],
            float(reached_fk[2]) + flange_residual[2],
        ]
        return {
            "ok": True,
            "reached_xyz": [round(v, 4) for v in reached],
            "ik_err_mm": round(ik_err * 1000.0, 2),
        }

    return _move_to_xyz


def create_piper_rpent_runtime(
    cfg: WorkspaceConfig,
    backend: PiperBackend,
    cameras: CameraRig,
    policy: PolicyClient,
    intrinsics: CameraIntrinsics,
    t_ee_cam: RigidTransform,
    moveit_move_xyz_fn: Optional[Callable[[Sequence[float], Optional[float]], Dict[str, Any]]] = None,
    memory_dir: str | Path = "./rpent_memory/piper",
    vla_endpoint: Optional[str] = None,
    sam3_endpoint: Optional[str] = None,
    calib_bundle: Optional[D405CalibrationBundle] = None,
    realtime_sleep: bool = True,
) -> PiperRPentToolkit:
    """Assemble a complete Project B RPent Toolkit backed by live ROS 2 / mock / MuJoCo components."""
    vla_url = vla_endpoint or f"http://{cfg.vla_endpoint.host}:{cfg.vla_endpoint.port}"
    sam3_url = sam3_endpoint or f"http://{cfg.sam3_endpoint.host}:{cfg.sam3_endpoint.port}"
    cartesian_mover = moveit_move_xyz_fn or make_ros2_cartesian_mover(
        cfg=cfg, backend=backend, realtime_sleep=realtime_sleep
    )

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
        """Run frozen Card 1 LeRobot pi05 + RTC for a true closed-loop 15 Hz local grasp burst."""
        burst_ctrl = AsyncPiperController(
            cfg=cfg,
            backend=backend,
            cameras=cameras,
            policy=policy,
            prompt=prompt,
            realtime_sleep=realtime_sleep,
        )
        summary = burst_ctrl.run_burst(max_seconds=max_seconds, stop_on_grasp_hold_frames=5)
        final_state = backend.read_state()
        return {
            "ok": not summary.stopped_reason.startswith(("network_stall", "empty_grasp")),
            "prompt": prompt,
            "steps_executed": summary.total_ticks,
            "chunks_ingested": summary.chunks_ingested,
            "stopped_reason": summary.stopped_reason,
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
            "calib_bundle": calib_bundle,
            "get_env_state_fn": get_env_state_fn,
            "move_to_xyz_fn": cartesian_mover,
            "set_gripper_fn": set_gripper_fn,
            "vla_pick_fn": vla_pick_fn,
        },
        config=toolkit_cfg,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Project B RPent / Harness VLA ROS 2 Jazzy Runtime Entry Point"
    )
    p.add_argument("--config", type=Path, default=Path("configs/piper_hardware.yaml"))
    p.add_argument("--calibration-json", type=Path, required=True, help="D405 depth/calibration/*.json path")
    p.add_argument(
        "--handeye-file",
        type=Path,
        default=None,
        help="Your calibrated Eye-in-Hand T_ee_cam JSON/YAML file (recommended!)",
    )
    p.add_argument(
        "--compose-optical-tf",
        action="store_true",
        help="Compose handeye T_ee_wrist_link with D405 T_wrist_link_color_optical (use if hand-eye calibrated wrist_link)",
    )
    p.add_argument("--memory-dir", type=Path, default=Path("./rpent_memory/piper"))
    p.add_argument("--policy-path", type=str, default="goldfish333/piper_pi05_lora_v2")
    p.add_argument("--mode", choices=["flash", "inspect"], default="flash")
    p.add_argument("--task", type=str, default="put the blue cube into the brown container")
    p.add_argument("--max-speed", type=float, default=None, help="Override joint speed cap (<= 1.0 rad/s)")
    p.add_argument("--grpc-policy", action="store_true", help="Use gRPC client instead of default HTTP RTC server")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_workspace_config(args.config)
    bundle = load_d405_calibration_bundle(args.calibration_json)
    if args.handeye_file is not None:
        t_ee_cam = load_handeye_extrinsic(args.handeye_file)
        if args.compose_optical_tf:
            t_ee_cam = t_ee_cam.compose(bundle.t_wrist_link_to_color_optical)
    else:
        t_ee_cam = bundle.t_wrist_link_to_color_optical

    backend = ROS2PiperBackend(cfg.robot, cfg.safety, max_speed_rad_s=args.max_speed)
    cameras = ROS2DualCameraRig(cfg.exterior_camera, cfg.wrist_camera)
    policy: PolicyClient = (
        LeRobotAsyncPolicyClient(cfg, pretrained_name_or_path=args.policy_path)
        if args.grpc_policy
        else HTTPPolicyClient(cfg, rtc_enabled=True)
    )

    def _sig_handler(signum: int, _frame: Optional[object]) -> None:
        raise KeyboardInterrupt(f"Signal {signum}")

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    backend.connect()
    cameras.start()
    try:
        toolkit = create_piper_rpent_runtime(
            cfg=cfg,
            backend=backend,
            cameras=cameras,
            policy=policy,
            intrinsics=bundle.rgb_intrinsics,
            t_ee_cam=t_ee_cam,
            calib_bundle=bundle,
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
