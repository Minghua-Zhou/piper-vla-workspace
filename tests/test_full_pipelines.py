"""Comprehensive Automated Pipeline Test Suite (runs cleanly on vanilla macOS Python 3.9+).

覆盖验证：
  1. 硬件配置加载与真实 15Hz LeRobot v3.0 契约一致性；
  2. SafetyGuard 关节硬限位、速度上限 (<=0.45 rad/s)、余弦插值峰值速度验证与夹爪热保护；
  3. AsyncChunkBuffer 延迟跳帧补偿、余弦无缝拼接、清空作废过期在途推理、断联看门狗；
  4. 项目 A 全链路端到端（真实 localhost TCP/HTTP Card 1 策略服务 + 15Hz 异步 RTC 前缀透传 +
     空抓检测自动清队列抬升重试 + finally 平滑停放验证）；
  5. 项目 B 全链路端到端（真实 D405 Eye-in-Hand 3D 反投影精度 < 0.01mm + 双卡 localhost 服务 +
     Exploration 沉淀三层记忆 JSONL + 场景打乱后 Flash Mode 零 LLM 调用成功复现）；
  6. 真实本地数据集 `/Users/goldfish/piper_testdata/piper_vla_v2_test` 健康体检验证；
  7. Colab LeRobot pi05 训练脚本 `--dry-run` 命令完整性校验。
"""
from __future__ import annotations

import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from client_piper.async_chunk_buffer import AsyncChunkBuffer
from client_piper.cameras import MockCameraRig
from client_piper.config import load_workspace_config
from client_piper.grasp_recovery import GraspRecoveryMonitor, GraspState
from client_piper.lerobot_rtc_client import HTTPPolicyClient
from client_piper.piper_backend import MockPiperBackend
from client_piper.policy_client import MockPolicyClient
from client_piper.run_inference import AsyncPiperController
from client_piper.safety_guard import SafetyGuard
from rpent_piper.robots.piper.handeye_3d import (
    CameraIntrinsics,
    RigidTransform,
    back_project_pixel_to_base,
    load_d405_calibration,
)
from sim_mujoco.local_servers import LocalCard1VLAServer
from sim_mujoco.verify_project_b_pipeline import run_split_card_rpent_pipeline_check
from train_colab.inspect_dataset_health import audit_dataset


REPO_ROOT = Path(__file__).resolve().parent.parent


class TestPiperFullPipelines(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_workspace_config(REPO_ROOT / "configs" / "piper_hardware.yaml")

    def test_01_config_matches_locked_15hz_contract(self) -> None:
        self.assertEqual(self.cfg.robot.control_hz, 15.0)
        self.assertEqual(self.cfg.robot.num_joints, 6)
        # Ensure YAML list overrides (default_factory fields) are actually loaded, not silently dropped!
        self.assertEqual(self.cfg.robot.park_pose_rad, [0.0, 0.28, -0.35, 0.0, 0.20, 0.0])
        self.assertEqual(self.cfg.robot.ready_pose_rad, [0.0, 1.25, -0.75, 0.0, 0.35, 0.0])
        self.assertAlmostEqual(self.cfg.robot.joint_min_rad[0], -2.617994, places=5)
        self.assertAlmostEqual(self.cfg.robot.joint_max_rad[1], 3.141593, places=5)
        self.assertEqual(self.cfg.exterior_camera.openpi_key, "observation.images.global")
        self.assertEqual(self.cfg.wrist_camera.openpi_key, "observation.images.wrist")
        self.assertEqual(self.cfg.async_chunking.action_mode, "absolute_joint")
        self.assertLessEqual(self.cfg.safety.default_max_joint_speed_rad_s, 0.50)
        self.assertLessEqual(self.cfg.safety.hard_max_joint_speed_rad_s, 1.00)

    def test_02_safety_guard_speed_limits_cosine_and_thermal(self) -> None:
        guard = SafetyGuard(self.cfg.robot, self.cfg.safety)
        dt = 1.0 / self.cfg.robot.control_hz

        # Large raw jump must be speed-clamped to <= max_speed * dt
        cur = [0.0, 1.0, -1.0, 0.0, 0.0, 0.0]
        wild_jump = [2.0, 2.8, -0.1, 1.5, 1.0, 2.0]
        res = guard.guard_command(cur, wild_jump, desired_gripper_m=0.05, dt=dt)
        self.assertTrue(res.speed_clamped)
        max_step = max(abs(a - b) for a, b in zip(res.joints_rad, cur))
        self.assertLessEqual(max_step, self.cfg.safety.default_max_joint_speed_rad_s * dt + 1e-9)

        # Cosine trajectory peak speed must never exceed requested speed
        traj = guard.cosine_trajectory(
            self.cfg.robot.park_pose_rad,
            self.cfg.robot.ready_pose_rad,
            speed_rad_s=0.35,
            control_hz=15.0,
        )
        prev = self.cfg.robot.park_pose_rad
        for wp in traj:
            step_speed = max(abs(a - b) for a, b in zip(wp, prev)) * 15.0
            self.assertLessEqual(step_speed, 0.35 + 1e-4)
            prev = wp

        # Thermal protection triggers after prolonged hard clamping
        thermal_seen = False
        for _ in range(int(self.cfg.safety.max_continuous_clamp_s * 15) + 5):
            r = guard.guard_command(cur, cur, desired_gripper_m=0.002, dt=dt, actual_gripper_m=0.028)
            if r.thermal_warning:
                thermal_seen = True
                self.assertLessEqual(r.gripper_force, 0.8)
                break
        self.assertTrue(thermal_seen)

    def test_03_async_chunk_buffer_latency_skip_blend_and_clear(self) -> None:
        buf = AsyncChunkBuffer(self.cfg.async_chunking)
        gen = buf.try_begin_request()
        self.assertIsNotNone(gen)

        chunk = [[0.01 * i, 1.2, -0.7, 0.0, 0.3, 0.0, 0.05] for i in range(50)]
        ok = buf.ingest_chunk(chunk, capture_tick=10, current_tick=13, latency_ms=110.0, generation=gen)
        self.assertTrue(ok)
        tel = buf.telemetry()
        # Skipped 3 ticks elapsed during RTT
        self.assertEqual(tel.last_skipped_steps, 3)
        self.assertEqual(tel.remaining_steps, 47)

        # Clear invalidates stale in-flight requests (crucial during grasp recovery!)
        gen2 = buf.try_begin_request()  # remaining=47 > threshold=12 -> None
        self.assertIsNone(gen2)
        buf.clear()
        gen3 = buf.try_begin_request()
        self.assertIsNotNone(gen3)
        buf.clear()  # Simulate recovery clearing queue while gen3 is in flight
        accepted = buf.ingest_chunk(chunk, capture_tick=20, current_tick=22, latency_ms=80.0, generation=gen3)
        self.assertFalse(accepted)

    def test_04_project_a_end_to_end_localhost_rtc_and_empty_grasp_recovery(self) -> None:
        server = LocalCard1VLAServer(
            host="127.0.0.1",
            port=0,
            latency_ms=80.0,
            ready_pose_rad=self.cfg.robot.ready_pose_rad,
            chunk_size=self.cfg.async_chunking.chunk_size,
        )
        server.start()
        try:
            self.cfg.vla_endpoint.host = "127.0.0.1"
            self.cfg.vla_endpoint.port = server.port

            # Inject 1 empty grasp on attempt 1 -> must detect collapsed gripper, recover, then grasp 28mm cube!
            backend = MockPiperBackend(
                self.cfg.robot,
                self.cfg.safety,
                inject_empty_grasp_attempts=1,
                object_width_m=0.028,
            )
            cameras = MockCameraRig(self.cfg.exterior_camera, self.cfg.wrist_camera)
            policy = HTTPPolicyClient(self.cfg)

            controller = AsyncPiperController(
                cfg=self.cfg,
                backend=backend,
                cameras=cameras,
                policy=policy,
                prompt="put the blue cube into the container",
                realtime_sleep=True,
            )
            summary = controller.run(duration_s=6.5)

            self.assertGreaterEqual(server.request_count, 2, "Must issue multiple async GPU requests")
            self.assertGreaterEqual(summary.chunks_ingested, 2)
            self.assertGreaterEqual(summary.recoveries_triggered, 1, "Must detect empty grasp and auto-recover")
            self.assertLessEqual(
                backend.peak_joint_speed_rad_s,
                self.cfg.safety.default_max_joint_speed_rad_s + 0.02,
                "Peak joint speed exceeded safety limit!",
            )
            self.assertTrue(backend.parked_before_disconnect, "Must smoothly park before disconnecting!")
        finally:
            server.stop()

    def test_05_network_stall_watchdog_aborts_safely_and_parks(self) -> None:
        self.cfg.safety.max_network_stall_s = 0.25
        backend = MockPiperBackend(self.cfg.robot, self.cfg.safety)
        cameras = MockCameraRig(self.cfg.exterior_camera, self.cfg.wrist_camera)
        # First call stalls & throws TimeoutError
        policy = MockPolicyClient(
            self.cfg, mean_latency_ms=20.0, stall_on_call_idx=1, stall_duration_s=0.35
        )
        controller = AsyncPiperController(
            cfg=self.cfg,
            backend=backend,
            cameras=cameras,
            policy=policy,
            prompt="test stall",
            realtime_sleep=True,
        )
        summary = controller.run(duration_s=2.0)
        self.assertIn("network_stall_timeout", summary.stopped_reason)
        self.assertTrue(backend.parked_before_disconnect)

    def test_06_project_b_handeye_3d_exact_math_and_split_card_flash_mode(self) -> None:
        # 1. Exact Eye-in-Hand 3D projection precision check (< 0.01mm)
        intr = CameraIntrinsics(width=640, height=480, fx=392.0089, fy=391.3246, cx=321.5117, cy=233.2260)
        t_ee_cam = RigidTransform(translation=(0.05, -0.02, 0.03), quat_xyzw=(0.0, 0.0, 0.0, 1.0))
        t_base_ee = RigidTransform(translation=(0.25, 0.10, 0.30), quat_xyzw=(0.0, 0.0, 0.0, 1.0))
        # Optical center (cx, cy) at depth 0.20m -> P_cam = (0, 0, 0.20) -> P_base = (0.30, 0.08, 0.53)
        x, y, z = back_project_pixel_to_base(intr.cx, intr.cy, 0.20, intr, t_ee_cam, t_base_ee)
        self.assertAlmostEqual(x, 0.30, places=5)
        self.assertAlmostEqual(y, 0.08, places=5)
        self.assertAlmostEqual(z, 0.53, places=5)

        # 2. Load real Linux calibration JSON if present on this Mac
        real_calib = Path("/Users/goldfish/piper_testdata/piper_vla_v2_test/depth/calibration/ad2af5e5b4c43244049a.json")
        if real_calib.exists():
            r_intr, _ = load_d405_calibration(real_calib)
            self.assertAlmostEqual(r_intr.fx, 392.0089, places=2)
            self.assertEqual((r_intr.width, r_intr.height), (640, 480))

        # 3. Full split-card (Card 1 VLA + Card 2 SAM 3) + 3-tier Memory + Flash Mode end-to-end
        with tempfile.TemporaryDirectory() as tmp:
            run_split_card_rpent_pipeline_check(Path(tmp))

    def test_07_real_dataset_audit_and_colab_dry_run(self) -> None:
        real_ds = Path("/Users/goldfish/piper_testdata/piper_vla_v2_test")
        if real_ds.exists():
            rep = audit_dataset(real_ds)
            self.assertEqual(rep.fps, 15.0)
            self.assertEqual(rep.total_episodes, 3)
            self.assertEqual(rep.inferred_action_mode, "absolute_joint")
            # Known pre-fix state of the old test capture: missing q01/q99 caught automatically!
            self.assertFalse(rep.has_quantiles)

        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "train_colab" / "colab_train_lerobot_pi05.py"),
                "--dataset-repo-id",
                "user/piper_vla_v2_clean",
                "--job-name",
                "piper_pi05_test",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("lerobot-train", proc.stdout)
        self.assertIn("--policy.type=pi05", proc.stdout)
        self.assertIn("--peft.method_type=LORA", proc.stdout)
        self.assertIn("augment_dataset_quantile_stats.py", proc.stdout)


if __name__ == "__main__":
    unittest.main()
