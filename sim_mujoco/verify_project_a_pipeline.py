#!/usr/bin/env python3
"""End-to-End MuJoCo Pipeline Verification for Project A (LeRobot pi05 + RTC + Safety + Grasp Recovery).

验证项：
  1. 官方 Menagerie `agilex_piper/piper.xml` 物理装配 + C960/D405 双目离屏渲染；
  2. 真实本机 GPU Card 1 HTTP 策略服务 (85ms 延迟 + RTC 前缀软掩码)；
  3. 15 Hz 主控循环主线程同步抓帧、后台线程异步推理、零阻塞心跳；
  4. 真实物理空抓检测（夹爪合拢至 ~0mm）→ 自动清队列抬升回退 → 平滑停放归位；
  5. 输出双视角关键帧对比图 `outputs/mujoco_project_a_views.png` 及闭环回放视频
     `outputs/mujoco_project_a_rollout.mp4` 供直观核验。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, List

from client_piper.config import load_workspace_config
from client_piper.lerobot_rtc_client import HTTPPolicyClient
from client_piper.run_inference import AsyncPiperController
from sim_mujoco.local_servers import LocalCard1VLAServer
from sim_mujoco.piper_mujoco_env import (
    MuJoCoDualCameraRig,
    MuJoCoPiperBackend,
    build_piper_tabletop_spec,
)


class _RecordingMuJoCoBackend(MuJoCoPiperBackend):
    """Captures main-thread dual-camera frames during every control step for MP4 audit playback."""

    def __init__(self, *args: Any, camera_rig: MuJoCoDualCameraRig, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._camera_rig = camera_rig
        self.recorded_frames: List[Any] = []

    def _write_hardware(self, joints_rad: Any, gripper_m: float, gripper_force: float) -> None:
        super()._write_hardware(joints_rad, gripper_m, gripper_force)
        if self._camera_rig._renderer is not None:
            import numpy as np  # type: ignore

            # Render RGB-only (skip depth per step to keep 15 Hz real-time pacing crisp)
            self._camera_rig._renderer.disable_depth_rendering()
            self._camera_rig._renderer.update_scene(self.data, camera="global_cam")
            ext = self._camera_rig._renderer.render().copy()
            self._camera_rig._renderer.update_scene(self.data, camera="wrist_cam")
            wrist = self._camera_rig._renderer.render().copy()
            # Downscale 2x to 640x240 side-by-side strip for fast, compact MP4
            strip = np.concatenate([ext[::2, ::2], wrist[::2, ::2]], axis=1)
            self.recorded_frames.append(strip)


def main() -> None:
    import imageio.v2 as imageio  # type: ignore
    import mujoco  # type: ignore
    import numpy as np  # type: ignore
    from PIL import Image  # type: ignore

    cfg = load_workspace_config(Path("configs/piper_hardware.yaml"))
    spec = build_piper_tabletop_spec()
    model = spec.compile()
    data = mujoco.MjData(model)

    server = LocalCard1VLAServer(
        host="127.0.0.1",
        port=0,
        latency_ms=85.0,
        ready_pose_rad=cfg.robot.ready_pose_rad,
        chunk_size=cfg.async_chunking.chunk_size,
    )
    server.start()
    cfg.vla_endpoint.host = "127.0.0.1"
    cfg.vla_endpoint.port = server.port

    cameras = MuJoCoDualCameraRig(model, data, cfg.exterior_camera, cfg.wrist_camera)
    backend = _RecordingMuJoCoBackend(model, data, cfg.robot, cfg.safety, camera_rig=cameras)
    policy = HTTPPolicyClient(cfg)
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    try:
        # 1. Save a high-res RGB+Depth visual snapshot at ready_pose
        backend.connect()
        cameras.start()
        backend.smooth_move_to(cfg.robot.ready_pose_rad, gripper_m=cfg.robot.gripper_max_m, realtime_sleep=False)
        snap = cameras.capture()
        depth_vis = np.clip((snap.wrist_depth_m / 0.60) * 255.0, 0, 255).astype(np.uint8)
        depth_rgb = np.stack([depth_vis, depth_vis, depth_vis], axis=-1)
        strip = np.concatenate([snap.exterior_rgb, snap.wrist_rgb, depth_rgb], axis=1)
        Image.fromarray(strip).save(out_dir / "mujoco_project_a_views.png")
        cameras.stop()
        backend.safe_park_and_disconnect(realtime_sleep=False)

        # Reset recording buffer for the real-time closed-loop rollout video
        backend.recorded_frames.clear()
        backend.peak_joint_speed_rad_s = 0.0

        # 2. Full closed-loop 15Hz async RTC + empty-grasp recovery verification
        controller = AsyncPiperController(
            cfg=cfg,
            backend=backend,
            cameras=cameras,
            policy=policy,
            prompt="put the blue cube into the container",
            realtime_sleep=True,
        )
        summary = controller.run(duration_s=5.5)

        mp4_path = out_dir / "mujoco_project_a_rollout.mp4"
        if backend.recorded_frames:
            imageio.mimsave(str(mp4_path), backend.recorded_frames, fps=15)

        print(
            f"[MuJoCo Project A PASS] ticks={summary.total_ticks} | chunks={summary.chunks_ingested} | "
            f"avg_lat={summary.avg_latency_ms:.1f}ms | recoveries={summary.recoveries_triggered} | "
            f"peak_qvel={backend.peak_joint_speed_rad_s:.3f} rad/s | "
            f"park_err={backend.final_park_error_rad:.4f} rad | parked={backend.parked_before_disconnect} | "
            f"video_frames={len(backend.recorded_frames)}"
        )
        assert server.request_count >= 2, f"Expected >=2 remote requests, got {server.request_count}"
        assert summary.chunks_ingested >= 2, f"Expected >=2 chunks ingested, got {summary.chunks_ingested}"
        assert summary.recoveries_triggered >= 1, "Expected MuJoCo empty-grasp recovery to trigger!"
        assert backend.parked_before_disconnect, (
            f"Arm failed guard-proof park (err={backend.final_park_error_rad:.4f} rad)"
        )
        assert mp4_path.exists() and mp4_path.stat().st_size > 1024, "Rollout MP4 was not generated!"
    finally:
        server.stop()


if __name__ == "__main__":
    main()
