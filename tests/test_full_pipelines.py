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

import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from client_piper.async_chunk_buffer import AsyncChunkBuffer
from client_piper.cameras import DualCameraFrame, MockCameraRig
from client_piper.config import load_workspace_config
from client_piper.grasp_recovery import GraspRecoveryMonitor, GraspState
from client_piper.lerobot_rtc_client import HTTPPolicyClient, LeRobotAsyncPolicyClient
from client_piper.piper_backend import MockPiperBackend
from client_piper.policy_client import MockPolicyClient
from client_piper.ros2_cameras import ROS2DualCameraRig, decode_ros_image_msg
from client_piper.ros2_piper_backend import ROS2PiperBackend
from client_piper.run_inference import AsyncPiperController
from client_piper.safety_guard import SafetyGuard
from rpent_piper.robots.piper.handeye_3d import (
    CameraIntrinsics,
    RigidTransform,
    back_project_pixel_to_base,
    load_d405_calibration,
)
from rpent_piper.robots.piper.ros2_runtime import create_piper_rpent_runtime
from sim_mujoco.local_servers import LocalCard1VLAServer, LocalCard2SAM3Server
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
        self.assertEqual(self.cfg.robot.ready_pose_rad, [-0.04, 0.39, -0.13, 0.05, 0.75, -0.13])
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

    def test_08_ros2_cameras_and_backend_message_contract(self) -> None:
        # 1. Verify ROS 2 topics loaded from piper_hardware.yaml (matching real Linux session.json!)
        self.assertEqual(self.cfg.exterior_camera.ros2_rgb_topic, "/piper/global/image_raw")
        self.assertEqual(self.cfg.wrist_camera.ros2_rgb_topic, "/piper/wrist/color/image_raw")
        self.assertTrue(self.cfg.wrist_camera.enhance_wrist_rgb)
        self.assertEqual(
            self.cfg.wrist_camera.ros2_depth_topic,
            "/piper/wrist/depth/image_rect_raw",
        )

        # 2. Verify ROS 2 JointState name-based mapping (even if scrambled!) + DiagnosticArray bytes level
        ros_backend = ROS2PiperBackend(self.cfg.robot, self.cfg.safety)
        ros_backend._on_diagnostic(
            "arm",
            SimpleNamespace(
                status=[
                    SimpleNamespace(
                        name="arm",
                        level=b"\x00",
                        message="OK",
                        values=[
                            SimpleNamespace(key="ctrl_mode", value="1"),
                            SimpleNamespace(key="err_status", value="0"),
                        ],
                    )
                ]
            ),
        )
        self.assertEqual(ros_backend.read_diagnostics()["diagnostics"]["arm"]["arm"]["level"], 0)
        ros_backend._on_joint_state(
            SimpleNamespace(
                name=["gripper", "joint6", "joint5", "joint4", "joint3", "joint2", "joint1"],
                position=[0.042, 0.0, 0.3, 0.0, -0.7, 1.2, 0.1],
            )
        )
        ros_backend._on_tcp_pose(
            SimpleNamespace(
                pose=SimpleNamespace(
                    position=SimpleNamespace(x=0.31, y=-0.04, z=0.22),
                    orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
                )
            )
        )
        st = ros_backend.read_state()
        self.assertEqual(len(st.as_7d_vector()), 7)
        self.assertAlmostEqual(st.joints_rad[0], 0.1, places=6)
        self.assertAlmostEqual(st.joints_rad[1], 1.2, places=6)
        self.assertAlmostEqual(st.joints_rad[2], -0.7, places=6)
        self.assertAlmostEqual(st.gripper_m, 0.042, places=6)
        self.assertEqual(ros_backend.read_tcp_pose(), [0.31, -0.04, 0.22, 0.0, 0.0, 0.0, 1.0])

        # 3. Verify pure-NumPy ROS 2 Image decoding (bgr8, padded step stride, yuyv, 16UC1 mm -> meters)
        try:
            import numpy as np  # type: ignore
        except ImportError:
            return
        bgr_raw = np.zeros((4, 6, 3), dtype=np.uint8)
        bgr_raw[:, :, 0] = 200  # Blue channel in BGR
        bgr_raw[:, :, 2] = 50   # Red channel in BGR
        # Test row-padded step stride (step = 24 bytes vs width*3 = 18 bytes)
        padded_rows = np.zeros((4, 24), dtype=np.uint8)
        padded_rows[:, :18] = bgr_raw.reshape(4, 18)
        rgb = decode_ros_image_msg(
            SimpleNamespace(height=4, width=6, step=24, encoding="bgr8", data=padded_rows.tobytes())
        )
        self.assertEqual(int(rgb[0, 0, 0]), 50)   # R
        self.assertEqual(int(rgb[0, 0, 2]), 200)  # B

        # Test wrist RGB enhancement parity with `robot_host/.../piper_capture/common.py` (gamma=0.50 lift)
        from client_piper.ros2_cameras import enhance_wrist_rgb

        dark_wrist = np.full((16, 16, 3), 76, dtype=np.uint8)  # ~0.30 brightness
        bright_wrist = enhance_wrist_rgb(dark_wrist)
        self.assertEqual(bright_wrist.shape, (16, 16, 3))
        self.assertEqual(bright_wrist.dtype, np.uint8)
        self.assertGreater(int(bright_wrist.mean()), 130)  # Lifted to ~0.54 matching training distribution!

        # Test YUYV422 pure-NumPy decode (neutral gray Y=128, U=128, V=128 -> RGB ~128)
        yuyv_buf = np.full((4, 6 * 2), 128, dtype=np.uint8)
        rgb_yuyv = decode_ros_image_msg(
            SimpleNamespace(height=4, width=6, step=12, encoding="yuyv", data=yuyv_buf.tobytes())
        )
        self.assertEqual(rgb_yuyv.shape, (4, 6, 3))
        self.assertTrue(125 <= int(rgb_yuyv[0, 0, 0]) <= 131)

        depth_mm = np.full((4, 6), 250, dtype=np.uint16)  # 0.250 m
        depth_m = decode_ros_image_msg(
            SimpleNamespace(height=4, width=6, encoding="16UC1", data=depth_mm.tobytes())
        )
        self.assertAlmostEqual(float(depth_m[0, 0]), 0.25, places=5)

        rig = ROS2DualCameraRig(
            self.cfg.exterior_camera, self.cfg.wrist_camera, max_frame_age_s=0.05
        )
        rig._on_exterior_image(SimpleNamespace(height=4, width=6, encoding="bgr8", data=bgr_raw.tobytes()))
        rig._on_wrist_image(SimpleNamespace(height=4, width=6, encoding="rgb8", data=rgb.tobytes()))
        rig._on_wrist_depth(SimpleNamespace(height=4, width=6, encoding="16UC1", data=depth_mm.tobytes()))
        frame = rig.capture()
        self.assertEqual(frame.exterior_rgb.shape, (4, 6, 3))
        self.assertAlmostEqual(float(frame.wrist_depth_m[0, 0]), 0.25, places=5)
        time.sleep(0.07)
        with self.assertRaises(TimeoutError):
            rig.capture()

    def test_09_lerobot_grpc_contract_and_colab_cli_launcher_dry_run(self) -> None:
        client = LeRobotAsyncPolicyClient(
            self.cfg,
            pretrained_name_or_path="user/piper_pi05_lora_v1",
            rtc_enabled=True,
            execution_horizon=15,
        )
        rcfg = client.build_remote_policy_config_dict()
        self.assertEqual(rcfg["policy_type"], "pi05")
        self.assertEqual(rcfg["fps"], 15.0)
        self.assertTrue(rcfg["rtc_enabled"])
        self.assertIn("observation.images.global", rcfg["lerobot_features"])
        self.assertIn("observation.images.wrist", rcfg["lerobot_features"])

        dummy_frame = DualCameraFrame(exterior_rgb="g", wrist_rgb="w", wrist_depth_m=None, timestamp_s=0.0)
        obs = client.build_observation_dict(dummy_frame, [0.0, 1.2, -0.7, 0.0, 0.3, 0.0, 0.05], "put cube")
        self.assertEqual(obs["task"], "put cube")
        self.assertEqual(len(obs["observation.state"]), 7)

        # Verify colab_launch.sh dry-run emits exact google-colab-cli 0.8.1 commands (both HF & local stream modes)
        env = os.environ.copy()
        env["DATASET_REPO_ID"] = "user/piper_vla_v2_clean"
        env["JOB_NAME"] = "ci_smoke"
        env["DRY_RUN"] = "true"
        env["PATH"] = f"{Path.home() / '.local' / 'bin'}:{env.get('PATH', '')}"
        if (Path.home() / ".local" / "bin" / "colab").exists():
            proc = subprocess.run(
                ["bash", str(REPO_ROOT / "train_colab" / "colab_launch.sh")],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("colab new -s piper-pi05-ci_smoke --gpu A100 (fallback --gpu L4)", proc.stdout)
            self.assertIn("av>=14.2.0,<17.0.0", proc.stdout)
            self.assertIn("colab exec -s piper-pi05-ci_smoke --timeout 0 -> python3 -u /content/workspace/colab_train_lerobot_pi05.py", proc.stdout)
            self.assertIn("colab download -s piper-pi05-ci_smoke /content/workspace/ci_smoke_status.txt", proc.stdout)
            self.assertIn("KEEP_ON_FAILURE=true", proc.stdout)

    def test_10_project_b_runtime_bridge_and_empty_grasp_detection(self) -> None:
        card2 = LocalCard2SAM3Server(host="127.0.0.1", port=0, latency_ms=10.0)
        card2.start()
        try:
            backend = MockPiperBackend(
                self.cfg.robot,
                self.cfg.safety,
                inject_empty_grasp_attempts=1,
                object_width_m=0.028,
            )
            backend.connect()
            cameras = MockCameraRig(self.cfg.exterior_camera, self.cfg.wrist_camera)
            cameras.start()
            policy = MockPolicyClient(self.cfg, mean_latency_ms=10.0)
            intr = CameraIntrinsics(640, 480, 392.0, 391.3, 321.5, 233.2)
            t_ee_cam = RigidTransform((0.0, 0.0, 0.05), (0.0, 0.0, 0.0, 1.0))

            with tempfile.TemporaryDirectory() as tmp:
                tk = create_piper_rpent_runtime(
                    cfg=self.cfg,
                    backend=backend,
                    cameras=cameras,
                    policy=policy,
                    intrinsics=intr,
                    t_ee_cam=t_ee_cam,
                    moveit_move_xyz_fn=lambda xyz, g: {"ok": True, "reached_xyz": list(xyz)},
                    memory_dir=Path(tmp),
                    sam3_endpoint=f"http://127.0.0.1:{card2.port}",
                    realtime_sleep=False,
                )
                # First pi0_pick closes into an injected empty grasp -> toolkit must flag ok=False & empty_grasp!
                res_empty = tk.execute_tool("pi0_pick", prompt="pick blue cube", max_seconds=3.0)
                self.assertFalse(res_empty["ok"])
                self.assertEqual(res_empty.get("failure_mode"), "empty_grasp")

                # Release & retry -> attempt 2 grasps 28mm cube cleanly!
                tk.execute_tool("release", open_width_m=0.068)
                policy.reset_phase()
                res_ok = tk.execute_tool("pi0_pick", prompt="pick blue cube", max_seconds=3.0)
                self.assertTrue(res_ok["ok"])
                self.assertGreater(res_ok["final_gripper_m"], 0.020)
            cameras.stop()
            backend.safe_park_and_disconnect(realtime_sleep=False)
        finally:
            card2.stop()

    def test_11_dataset_health_gate_passes_clean_v30_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            meta = root / "lerobot" / "meta"
            meta.mkdir(parents=True)
            for ck in ("observation.images.global", "observation.images.wrist"):
                vdir = root / "lerobot" / "videos" / ck / "chunk-000"
                vdir.mkdir(parents=True)
                (vdir / "file-000.mp4").write_bytes(b"")  # Presence check in stdlib mode

            (meta / "info.json").write_text(
                json.dumps(
                    {
                        "codebase_version": "v3.0",
                        "robot_type": "piper_single_arm",
                        "fps": 15,
                        "total_episodes": 20,
                        "total_frames": 4500,
                        "features": {
                            "observation.state": {"shape": [7], "names": ["j1", "j2", "j3", "j4", "j5", "j6", "g"]},
                            "action": {"shape": [7], "names": ["j1", "j2", "j3", "j4", "j5", "j6", "g"]},
                            "observation.images.global": {"shape": [480, 640, 3]},
                            "observation.images.wrist": {"shape": [480, 640, 3]},
                        },
                    }
                ),
                encoding="utf-8",
            )
            (meta / "stats.json").write_text(
                json.dumps(
                    {
                        "observation.state": {
                            "mean": [0.0, 1.25, -0.75, 0.0, 0.35, 0.0, 0.045],
                            "min": [-0.5, 0.3, -1.5, -0.3, -0.2, -0.5, 0.025],
                            "max": [0.5, 1.8, -0.3, 0.3, 0.8, 0.5, 0.068],
                            "q01": [-0.4, 0.4, -1.4, -0.2, -0.1, -0.4, 0.026],
                            "q99": [0.4, 1.7, -0.35, 0.2, 0.75, 0.4, 0.067],
                        },
                        "action": {
                            "mean": [0.002, 1.255, -0.755, 0.0, 0.352, 0.0, 0.044],
                            "min": [-0.5, 0.3, -1.5, -0.3, -0.2, -0.5, 0.015],
                            "max": [0.5, 1.8, -0.3, 0.3, 0.8, 0.5, 0.068],
                            "q01": [-0.4, 0.4, -1.4, -0.2, -0.1, -0.4, 0.018],
                            "q99": [0.4, 1.7, -0.35, 0.2, 0.75, 0.4, 0.067],
                        },
                        "observation.images.global": {
                            "mean": [[[0.48]], [[0.49]], [[0.47]]],
                            "std": [[[0.22]], [[0.21]], [[0.23]]],
                        },
                        "observation.images.wrist": {
                            "mean": [[[0.42]], [[0.44]], [[0.43]]],
                            "std": [[[0.19]], [[0.20]], [[0.18]]],
                        },
                    }
                ),
                encoding="utf-8",
            )
            rep = audit_dataset(root)
            self.assertTrue(rep.gate_passed, f"Unexpected blockers: {rep.blockers}")
            self.assertEqual(rep.warnings, [])
            self.assertTrue(rep.has_quantiles)
            self.assertEqual(rep.inferred_action_mode, "absolute_joint")

    def test_12_push_aside_kinematics_handeye_preflight_and_deploy_pack(self) -> None:
        import tarfile
        import numpy as np  # type: ignore
        from client_piper.preflight_check import run_preflight_checks
        from rpent_piper.robots.piper.handeye_3d import (
            load_d405_calibration_bundle,
            load_handeye_extrinsic,
        )
        from rpent_piper.robots.piper.kinematics import forward_kinematics, solve_ik_xyz
        from rpent_piper.robots.piper.ros2_runtime import make_ros2_cartesian_mover
        from server_deploy.sam3_grounding_server import compute_robust_mask_anchor

        # 1. Verify hand-eye matrix + dict loader & real D405 unaligned RGB->Depth calibration bundle
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp) / "handeye_mat.json"
            tpath.write_text(
                json.dumps(
                    {
                        "T_ee_cam": [
                            [1.0, 0.0, 0.0, 0.04],
                            [0.0, 1.0, 0.0, -0.01],
                            [0.0, 0.0, 1.0, 0.05],
                            [0.0, 0.0, 0.0, 1.0],
                        ]
                    }
                ),
                encoding="utf-8",
            )
            tf = load_handeye_extrinsic(tpath)
            self.assertAlmostEqual(tf.translation[0], 0.04, places=6)
            self.assertAlmostEqual(tf.translation[2], 0.05, places=6)

            # Also verify exact `robot_host/.../handeye_check.py` list schema: {"position": [x,y,z], "orientation": [qx,qy,qz,qw]}
            lpath = Path(tmp) / "handeye_piper_real.json"
            lpath.write_text(
                json.dumps({"position": [0.042, -0.008, 0.051], "orientation": [0.0, 0.0, 0.0, 1.0]}),
                encoding="utf-8",
            )
            tf_list = load_handeye_extrinsic(lpath)
            self.assertAlmostEqual(tf_list.translation[0], 0.042, places=6)
            self.assertAlmostEqual(tf_list.translation[1], -0.008, places=6)
            self.assertAlmostEqual(tf_list.quat_xyzw[3], 1.0, places=6)

        real_calib = Path("/Users/goldfish/joycon/202612071513/pi05_quality/depth/calibration/e5b687525d1eb33584b6.json")
        if real_calib.exists():
            bundle = load_d405_calibration_bundle(real_calib)
            self.assertIsNotNone(bundle.depth_intrinsics)
            self.assertFalse(bundle.depth_aligned_to_rgb)
            # Confirm optical rotation was NOT overwritten by wrist_depth_frame
            self.assertAlmostEqual(abs(bundle.t_wrist_link_to_color_optical.quat_xyzw[3]), 0.5, delta=0.02)

        # 2. Verify pure-NumPy 6-DOF PiPER IK & closed-loop ROS 2 Cartesian mover (zero NotImplementedError!)
        q_sol, ik_err = solve_ik_xyz([0.28, -0.04, 0.12], q_init=self.cfg.robot.ready_pose_rad, tcp_offset_m=(0.0, 0.0, 0.1425))
        self.assertLess(ik_err, 0.005)
        p_check, _ = forward_kinematics(q_sol, tcp_offset_m=(0.0, 0.0, 0.1425))
        self.assertLess(float(np.linalg.norm(p_check - np.array([0.28, -0.04, 0.12]))), 0.005)

        backend = MockPiperBackend(self.cfg.robot, self.cfg.safety)
        backend.connect()
        cameras = MockCameraRig(self.cfg.exterior_camera, self.cfg.wrist_camera)
        cameras.start()
        policy = MockPolicyClient(self.cfg, mean_latency_ms=10.0)
        mover = make_ros2_cartesian_mover(self.cfg, backend, realtime_sleep=False)
        move_res = mover([0.28, -0.04, 0.12], 0.068)
        self.assertTrue(move_res["ok"])

        # 3. Verify `push_aside` obstacle-clearing primitive executes 5-stage safe sweep with Z floor clamp
        recorded_moves = []
        with tempfile.TemporaryDirectory() as tmp:
            tk = create_piper_rpent_runtime(
                cfg=self.cfg,
                backend=backend,
                cameras=cameras,
                policy=policy,
                intrinsics=CameraIntrinsics(640, 480, 392.0, 391.3, 321.5, 233.2),
                t_ee_cam=RigidTransform((0.0, 0.0, 0.05), (0.0, 0.0, 0.0, 1.0)),
                moveit_move_xyz_fn=lambda xyz, g: (recorded_moves.append((list(xyz), g)) or {"ok": True}),
                memory_dir=Path(tmp),
                realtime_sleep=False,
            )
            self.assertIn("push_aside", tk.list_tools())
            push_res = tk.execute_tool(
                "push_aside",
                xyz=[0.26, 0.00, 0.005],
                direction_xy=[0.0, 1.0],
                distance_m=0.12,
                sweep_waypoints=3,
            )
            self.assertTrue(push_res["ok"])
            self.assertEqual(len(recorded_moves), 6)  # hover + descend + 3 sweep + vertical retreat
            # Every single waypoint respects min_safe_z_m >= 0.015 m (never slams tabletop!)
            for xyz_pt, _g in recorded_moves:
                self.assertGreaterEqual(xyz_pt[2], tk.cfg.min_safe_z_m - 1e-6)
            # Gripper closed to rigid blade (0.005m) during sweep and reopened (0.068m) at retreat
            self.assertAlmostEqual(recorded_moves[2][1], 0.005, places=4)
            self.assertAlmostEqual(recorded_moves[-1][1], 0.068, places=4)
        cameras.stop()
        backend.safe_park_and_disconnect(realtime_sleep=False)

        # 4. Verify Card 2 SAM 3 interior mask centroid stays inside a concave C-shaped mask
        c_mask = np.zeros((100, 100), dtype=bool)
        c_mask[20:80, 20:35] = True
        c_mask[20:35, 20:70] = True
        c_mask[65:80, 20:70] = True
        u, v, bbox, area, pts = compute_robust_mask_anchor(c_mask)
        self.assertTrue(c_mask[int(round(v)), int(round(u))])
        self.assertGreaterEqual(len(pts), 5)

        # 5. Verify read-only preflight doctor passes end-to-end against live local Card 1 + Card 2 servers
        card1 = LocalCard1VLAServer(host="127.0.0.1", port=0, latency_ms=10.0)
        card2 = LocalCard2SAM3Server(host="127.0.0.1", port=0, latency_ms=10.0)
        card1.start()
        card2.start()
        try:
            cfg_pf = load_workspace_config(REPO_ROOT / "configs" / "piper_hardware.yaml")
            cfg_pf.vla_endpoint.port = card1.port
            cfg_pf.sam3_endpoint.port = card2.port
            checks = run_preflight_checks(
                cfg_pf,
                skip_ros2=True,
                check_sam3=True,
                calibration_json=real_calib if real_calib.exists() else None,
            )
            self.assertGreaterEqual(len(checks), 3)
            for chk in checks:
                self.assertTrue(chk.passed, f"Preflight check failed: {chk.name} -> {chk.detail}")
        finally:
            card1.stop()
            card2.stop()

        # 6. Verify deploy packager produces clean, tiny tarball (< 500 KB, zero .venv/.git/__pycache__/._*)
        with tempfile.TemporaryDirectory() as tmp:
            out_tar = Path(tmp) / "deploy.tar.gz"
            env = os.environ.copy()
            env["OUT_TAR"] = str(out_tar)
            subprocess.run(
                ["bash", str(REPO_ROOT / "scripts" / "pack_for_deploy.sh")],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue(out_tar.exists())
            self.assertLess(out_tar.stat().st_size, 500 * 1024)
            with tarfile.open(out_tar, "r:gz") as tf_arc:
                names = tf_arc.getnames()
            self.assertTrue(any("client_piper/preflight_check.py" in n for n in names))
            self.assertTrue(any("server_deploy/pi05_rtc_server.py" in n for n in names))
            self.assertTrue(any("server_deploy/sam3_grounding_server.py" in n for n in names))
            self.assertFalse(any("__pycache__" in n or "/._" in n or ".venv" in n for n in names))


if __name__ == "__main__":
    unittest.main()
