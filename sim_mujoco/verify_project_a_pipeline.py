#!/usr/bin/env python3
"""End-to-End MuJoCo Pipeline Verification for Project A (LeRobot pi05 + RTC + Safety + Grasp Recovery).

运行方式（在 Mac 完成 `bash scripts/setup_mac_dev.sh` 后）：
  .venv/bin/python -m sim_mujoco.verify_project_a_pipeline
"""
from __future__ import annotations

from pathlib import Path

from client_piper.config import load_workspace_config
from client_piper.lerobot_rtc_client import HTTPPolicyClient
from client_piper.run_inference import AsyncPiperController
from sim_mujoco.local_servers import LocalCard1VLAServer
from sim_mujoco.piper_mujoco_env import (
    MuJoCoDualCameraRig,
    MuJoCoPiperBackend,
    build_piper_tabletop_spec,
)


def main() -> None:
    import mujoco  # type: ignore

    cfg = load_workspace_config(Path("configs/piper_hardware.yaml"))
    spec = build_piper_tabletop_spec()
    model = spec.compile()
    data = mujoco.MjData(model)

    # 1. Start real localhost GPU Card 1 simulator (15Hz + 95ms RTT + RTC prefix handling)
    server = LocalCard1VLAServer(
        host="127.0.0.1",
        port=0,
        latency_ms=95.0,
        ready_pose_rad=cfg.robot.ready_pose_rad,
        chunk_size=cfg.async_chunking.chunk_size,
    )
    server.start()
    cfg.vla_endpoint.host = "127.0.0.1"
    cfg.vla_endpoint.port = server.port

    backend = MuJoCoPiperBackend(model, data, cfg.robot, cfg.safety)
    cameras = MuJoCoDualCameraRig(model, data, cfg.exterior_camera, cfg.wrist_camera)
    policy = HTTPPolicyClient(cfg)

    try:
        controller = AsyncPiperController(
            cfg=cfg,
            backend=backend,
            cameras=cameras,
            policy=policy,
            prompt="put the blue cube into the container",
            realtime_sleep=False,
        )
        summary = controller.run(duration_s=5.0)
        print(
            f"[MuJoCo Project A PASS] ticks={summary.total_ticks} | chunks={summary.chunks_ingested} | "
            f"avg_lat={summary.avg_latency_ms:.1f}ms | recoveries={summary.recoveries_triggered} | "
            f"peak_qvel={backend.peak_joint_speed_rad_s:.3f} rad/s | parked={backend.parked_before_disconnect}"
        )
        assert backend.parked_before_disconnect, "Arm failed guard-proof smooth park!"
        assert server.request_count >= 1, "Remote Card 1 server was never queried!"
    finally:
        server.stop()


if __name__ == "__main__":
    main()
