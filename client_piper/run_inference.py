from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from client_piper.async_chunk_buffer import AsyncChunkBuffer
from client_piper.cameras import CameraRig, MockCameraRig, RealDualCameraRig
from client_piper.config import WorkspaceConfig, load_workspace_config
from client_piper.grasp_recovery import GraspRecoveryMonitor, GraspState
from client_piper.lerobot_rtc_client import HTTPPolicyClient, LeRobotAsyncPolicyClient
from client_piper.piper_backend import MockPiperBackend, PiperBackend, PyAgxArmBackend
from client_piper.policy_client import MockPolicyClient, PolicyClient
from client_piper.ros2_cameras import ROS2DualCameraRig
from client_piper.ros2_piper_backend import ROS2PiperBackend


@dataclass
class RunSummary:
    total_ticks: int
    chunks_ingested: int
    avg_latency_ms: float
    recoveries_triggered: int
    stall_ticks: int
    peak_joint_speed_rad_s: float
    stopped_reason: str


class AsyncPiperController:
    """Closed-loop single-arm PiPER runner with async chunk buffering, safety guards & grasp recovery."""

    def __init__(
        self,
        cfg: WorkspaceConfig,
        backend: PiperBackend,
        cameras: CameraRig,
        policy: PolicyClient,
        prompt: str,
        realtime_sleep: bool = True,
    ) -> None:
        self.cfg = cfg
        self.backend = backend
        self.cameras = cameras
        self.policy = policy
        self.prompt = prompt
        self.realtime_sleep = realtime_sleep

        self.buffer = AsyncChunkBuffer(cfg.async_chunking)
        self.recovery = GraspRecoveryMonitor(cfg.grasp_recovery, cfg.robot)
        self._stop_event = threading.Event()
        self._tick_lock = threading.Lock()
        self._current_tick = 0
        self._last_ingest_tick = 0
        self._last_cmd_7d = list(cfg.robot.ready_pose_rad) + [cfg.robot.gripper_max_m]
        self._worker_threads: list[threading.Thread] = []
        self._z_floor_hits = 0

    def _enforce_ee_z_floor(
        self,
        cur_joints: list[float],
        target_joints: list[float],
        min_ee_z_m: Optional[float],
    ) -> list[float]:
        """Soft Jacobian Z-floor clamp: prevents downward table slams while preserving X/Y motion."""
        if min_ee_z_m is None or min_ee_z_m <= 0.0:
            return target_joints
        try:
            import numpy as np  # type: ignore
            from rpent_piper.robots.piper.kinematics import (
                forward_kinematics,
                positional_jacobian,
            )

            fk_cur, _ = forward_kinematics(cur_joints)
            fk_tgt, _ = forward_kinematics(target_joints)
            # Anchor differential FK to live firmware /feedback/tcp_pose.z when available (zero bias!)
            live_tcp = (
                self.backend.read_tcp_pose()
                if hasattr(self.backend, "read_tcp_pose")
                else None
            )
            cur_z = float(live_tcp[2]) if live_tcp is not None else float(fk_cur[2])
            pred_z = cur_z + float(fk_tgt[2] - fk_cur[2])
            if pred_z >= min_ee_z_m:
                return target_joints

            # Project target_joints smoothly upward along Jacobian Z-row so X/Y stays free
            q_out = np.asarray(target_joints, dtype=np.float64).copy()
            for _ in range(5):
                p_now, _, J_pos = positional_jacobian(q_out)
                z_now = cur_z + float(p_now[2] - fk_cur[2])
                deficit = float(min_ee_z_m) - z_now
                if deficit <= 1e-4:
                    break
                J_z = J_pos[2, :]
                denom = float(np.dot(J_z, J_z)) + 1e-5
                dq = np.clip((deficit / denom) * J_z, -0.10, 0.10)
                q_out = q_out + dq
                for i in range(6):
                    q_out[i] = max(
                        self.cfg.robot.joint_min_rad[i],
                        min(self.cfg.robot.joint_max_rad[i], float(q_out[i])),
                    )
            self._z_floor_hits += 1
            return [float(x) for x in q_out.tolist()]
        except Exception:
            return target_joints

    def request_stop(self) -> None:
        self._stop_event.set()

    def _get_tick(self) -> int:
        with self._tick_lock:
            return self._current_tick

    def _dispatch_async_inference(
        self,
        capture_tick: int,
        generation: int,
        frame: object,
        state_7d: list[float],
        prev_tail: Optional[list[list[float]]],
        est_delay_steps: int,
    ) -> None:
        """Background thread: ONLY performs blocking remote GPU network I/O (zero OpenGL / hardware lock)."""
        try:
            t0 = time.monotonic()
            if isinstance(self.policy, HTTPPolicyClient):
                steps_consumed = max(0, capture_tick - self._last_ingest_tick)
                chunk = self.policy.infer(
                    frame=frame,  # type: ignore[arg-type]
                    state_7d=state_7d,
                    prompt=self.prompt,
                    prev_chunk_tail=prev_tail,
                    delay_steps=est_delay_steps,
                    steps_consumed=steps_consumed,
                )
            else:
                chunk = self.policy.infer(
                    frame=frame,  # type: ignore[arg-type]
                    state_7d=state_7d,
                    prompt=self.prompt,
                )
            latency_ms = (time.monotonic() - t0) * 1000.0
            ingested = self.buffer.ingest_chunk(
                chunk=chunk,
                capture_tick=capture_tick,
                current_tick=self._get_tick(),
                latency_ms=latency_ms,
                generation=generation,
                last_commanded=self._last_cmd_7d,
            )
            if ingested:
                self._last_ingest_tick = capture_tick
        except Exception as exc:
            self.buffer.abort_request(generation)
            print(f"[AsyncWorker] Remote inference error: {exc}", file=sys.stderr)

    def _execute_recovery_maneuver(self, retreat_pose_rad: list[float], reason: str) -> None:
        print(f"[Recovery] {reason} -> Clearing buffer, retreating & re-staging for retry...")
        self.buffer.clear()
        if isinstance(self.policy, MockPolicyClient):
            self.policy.reset_phase()
        elif hasattr(self.policy, "reset"):
            self.policy.reset()

        # 1. Open gripper to avoid dragging partial objects and lift smoothly upward
        self.backend.smooth_move_to(
            retreat_pose_rad,
            gripper_m=self.cfg.robot.gripper_max_m,
            speed_rad_s=self.cfg.safety.homing_speed_rad_s,
            realtime_sleep=self.realtime_sleep,
        )
        # 2. Return smoothly to ready_pose so pi0.5 sees a clean in-distribution pre-grasp view
        self.backend.smooth_move_to(
            self.cfg.robot.ready_pose_rad,
            gripper_m=self.cfg.robot.gripper_max_m,
            speed_rad_s=self.cfg.safety.homing_speed_rad_s,
            realtime_sleep=self.realtime_sleep,
        )
        self._last_cmd_7d = list(self.cfg.robot.ready_pose_rad) + [
            self.cfg.robot.gripper_max_m
        ]
        self.recovery.reset_for_new_attempt()

    def run_burst(
        self,
        max_seconds: float = 4.0,
        stop_on_grasp_hold_frames: int = 5,
    ) -> RunSummary:
        """Execute a bounded closed-loop 15 Hz RTC burst on ALREADY-CONNECTED backend/cameras (for Project B `pi0_pick`).

        Does NOT move to ready_pose and does NOT park/disconnect the shared backend on exit!
        """
        dt = 1.0 / self.cfg.robot.control_hz
        max_ticks = max(1, int(round(max_seconds * self.cfg.robot.control_hz)))
        stopped_reason = "burst_timeout"
        recoveries_triggered = 0
        hold_frames = 0

        self.buffer.clear()
        if hasattr(self.policy, "reset"):
            self.policy.reset()
        cur_init = self.backend.read_state()
        self._last_cmd_7d = cur_init.as_7d_vector()
        self._last_ingest_tick = 0

        # Synchronously prime the first action chunk so burst executes from tick 1 with zero empty-buffer lag
        init_gen = self.buffer.try_begin_request()
        if init_gen is not None:
            init_frame = self.cameras.capture()
            self._dispatch_async_inference(
                capture_tick=0,
                generation=init_gen,
                frame=init_frame,
                state_7d=cur_init.as_7d_vector(),
                prev_tail=None,
                est_delay_steps=0,
            )

        for tick in range(1, max_ticks + 1):
            if self._stop_event.is_set():
                stopped_reason = "signal_stop"
                break

            loop_t0 = time.monotonic()
            with self._tick_lock:
                self._current_tick = tick

            gen = self.buffer.try_begin_request()
            if gen is not None:
                frame = self.cameras.capture()
                state_7d = self.backend.read_state().as_7d_vector()
                prev_tail = self.buffer.snapshot_tail()
                tel = self.buffer.telemetry()
                est_delay_steps = (
                    max(1, int(round((tel.avg_latency_ms / 1000.0) * self.cfg.robot.control_hz)))
                    if tel.avg_latency_ms > 0
                    else 2
                )
                th = threading.Thread(
                    target=self._dispatch_async_inference,
                    args=(tick, gen, frame, state_7d, prev_tail, est_delay_steps),
                    daemon=True,
                )
                th.start()
                self._worker_threads.append(th)

            action_7d, from_buf, stall_s = self.buffer.pop_next(
                fallback_action=self._last_cmd_7d
            )
            if not from_buf and stall_s > self.cfg.safety.max_network_stall_s:
                stopped_reason = f"network_stall_timeout ({stall_s:.2f}s)"
                break

            if self.cfg.async_chunking.action_mode == "delta_joint" and from_buf:
                cur_state = self.backend.read_state()
                target_joints = [c + d for c, d in zip(cur_state.joints_rad, action_7d[:6])]
                target_gripper = action_7d[6]
            else:
                target_joints = action_7d[:6]
                target_gripper = action_7d[6]

            guard_res = self.backend.send_command(
                desired_joints_rad=target_joints,
                desired_gripper_m=target_gripper,
                dt=dt,
            )
            self._last_cmd_7d = list(guard_res.joints_rad) + [guard_res.gripper_m]

            cur_state = self.backend.read_state()
            decision = self.recovery.update(
                cmd_gripper_m=guard_res.gripper_m,
                actual_gripper_m=cur_state.gripper_m,
                current_joints_rad=cur_state.joints_rad,
            )
            if stop_on_grasp_hold_frames > 0 and decision.state == GraspState.HOLDING:
                hold_frames += 1
                if hold_frames >= stop_on_grasp_hold_frames:
                    stopped_reason = "grasp_holding"
                    break
            else:
                hold_frames = 0

            if decision.trigger_recovery:
                stopped_reason = f"empty_grasp: {decision.reason}"
                break

            if self.realtime_sleep:
                rem = dt - (time.monotonic() - loop_t0)
                if rem > 0:
                    time.sleep(rem)

        for th in self._worker_threads:
            th.join(timeout=0.3)
        self._worker_threads.clear()

        tel = self.buffer.telemetry()
        return RunSummary(
            total_ticks=self._get_tick(),
            chunks_ingested=tel.total_chunks_ingested,
            avg_latency_ms=tel.avg_latency_ms,
            recoveries_triggered=recoveries_triggered,
            stall_ticks=tel.total_stall_ticks,
            peak_joint_speed_rad_s=float(getattr(self.backend, "peak_joint_speed_rad_s", 0.0)),
            stopped_reason=stopped_reason,
        )

    def run(
        self,
        duration_s: float = 30.0,
        move_to_ready: bool = True,
        start_gripper_m: Optional[float] = None,
        min_ee_z_m: Optional[float] = None,
    ) -> RunSummary:
        dt = 1.0 / self.cfg.robot.control_hz
        max_ticks = max(1, int(duration_s * self.cfg.robot.control_hz))
        stopped_reason = "completed"
        recoveries_triggered = 0
        ready_grip_m = (
            float(start_gripper_m)
            if start_gripper_m is not None
            else float(self.cfg.robot.gripper_max_m)
        )

        self.backend.connect()
        self.cameras.start()

        try:
            if move_to_ready:
                print(
                    f"[Controller] Smoothly moving to ready_pose (grip={ready_grip_m*1000:.1f}mm) "
                    f"at <= {self.cfg.safety.homing_speed_rad_s:.2f} rad/s..."
                )
                self.backend.smooth_move_to(
                    self.cfg.robot.ready_pose_rad,
                    gripper_m=ready_grip_m,
                    speed_rad_s=self.cfg.safety.homing_speed_rad_s,
                    realtime_sleep=self.realtime_sleep,
                )
                self._last_cmd_7d = list(self.cfg.robot.ready_pose_rad) + [ready_grip_m]
            else:
                self._last_cmd_7d = self.backend.read_state().as_7d_vector()
            if hasattr(self.policy, "reset"):
                self.policy.reset()

            for tick in range(1, max_ticks + 1):
                if self._stop_event.is_set():
                    stopped_reason = "signal_stop"
                    break

                loop_t0 = time.monotonic()
                with self._tick_lock:
                    self._current_tick = tick

                # 1. Non-blocking prefetch check: capture synchronized (frame, state_7d) on main thread
                #    (ensures strict timestamp alignment & macOS OpenGL thread safety), then offload ONLY network I/O
                gen = self.buffer.try_begin_request()
                if gen is not None:
                    frame = self.cameras.capture()
                    state_7d = self.backend.read_state().as_7d_vector()
                    prev_tail = self.buffer.snapshot_tail()
                    tel = self.buffer.telemetry()
                    est_delay_steps = (
                        max(1, int(round((tel.avg_latency_ms / 1000.0) * self.cfg.robot.control_hz)))
                        if tel.avg_latency_ms > 0
                        else 2
                    )
                    th = threading.Thread(
                        target=self._dispatch_async_inference,
                        args=(tick, gen, frame, state_7d, prev_tail, est_delay_steps),
                        daemon=True,
                    )
                    th.start()
                    self._worker_threads.append(th)

                # 2. Pop next scheduled 7-DoF action WITHOUT EVER BLOCKING motor heartbeat
                action_7d, from_buf, stall_s = self.buffer.pop_next(
                    fallback_action=self._last_cmd_7d
                )
                if not from_buf and stall_s > self.cfg.safety.max_network_stall_s:
                    stopped_reason = f"network_stall_timeout ({stall_s:.2f}s)"
                    print(f"[Watchdog] {stopped_reason} -> aborting safely to park pose.")
                    break

                # 3. Apply action mode (absolute vs delta) + Z-floor tabletop clamp + SafetyGuard
                cur_state_pre = self.backend.read_state()
                if self.cfg.async_chunking.action_mode == "delta_joint" and from_buf:
                    target_joints = [
                        c + d for c, d in zip(cur_state_pre.joints_rad, action_7d[:6])
                    ]
                    target_gripper = action_7d[6]
                else:
                    target_joints = action_7d[:6]
                    target_gripper = action_7d[6]

                if from_buf and min_ee_z_m is not None and min_ee_z_m > 0.0:
                    target_joints = self._enforce_ee_z_floor(
                        cur_state_pre.joints_rad, target_joints, min_ee_z_m
                    )

                guard_res = self.backend.send_command(
                    desired_joints_rad=target_joints,
                    desired_gripper_m=target_gripper,
                    dt=dt,
                )
                self._last_cmd_7d = list(guard_res.joints_rad) + [guard_res.gripper_m]

                # 4. Grasp failure monitor (detects empty grasps & mid-transit drops)
                cur_state = self.backend.read_state()
                decision = self.recovery.update(
                    cmd_gripper_m=guard_res.gripper_m,
                    actual_gripper_m=cur_state.gripper_m,
                    current_joints_rad=cur_state.joints_rad,
                )
                if decision.trigger_recovery and decision.retreat_pose_rad is not None:
                    recoveries_triggered += 1
                    self._execute_recovery_maneuver(
                        decision.retreat_pose_rad, decision.reason
                    )
                elif decision.state == GraspState.EXHAUSTED:
                    stopped_reason = f"recovery_exhausted: {decision.reason}"
                    print(f"[Recovery] {stopped_reason}")
                    break

                if tick % int(max(1, self.cfg.robot.control_hz)) == 0:
                    tel = self.buffer.telemetry()
                    print(
                        f"[Tick {tick:04d}] buf={tel.remaining_steps:02d} "
                        f"chunks={tel.total_chunks_ingested} "
                        f"lat={tel.last_latency_ms:5.1f}ms "
                        f"skip={tel.last_skipped_steps:02d} "
                        f"grasp={decision.state.value} "
                        f"grip={cur_state.gripper_m*1000:4.1f}mm(cmd={target_gripper*1000:4.1f}) "
                        f"j2={cur_state.joints_rad[1]:.2f}->{target_joints[1]:.2f}"
                    )

                if self.realtime_sleep:
                    rem = dt - (time.monotonic() - loop_t0)
                    if rem > 0:
                        time.sleep(rem)
        finally:
            # Wait briefly for any active inference thread so exit logs stay clean
            for th in self._worker_threads:
                th.join(timeout=0.3)
            self.cameras.stop()
            print("[Controller] Executing guard-proof smooth park before disconnecting...")
            self.backend.safe_park_and_disconnect(
                release_gripper_at_park=True,
                realtime_sleep=self.realtime_sleep,
            )

        tel = self.buffer.telemetry()
        peak_speed = float(getattr(self.backend, "peak_joint_speed_rad_s", 0.0))
        return RunSummary(
            total_ticks=self._get_tick(),
            chunks_ingested=tel.total_chunks_ingested,
            avg_latency_ms=tel.avg_latency_ms,
            recoveries_triggered=recoveries_triggered,
            stall_ticks=tel.total_stall_ticks,
            peak_joint_speed_rad_s=peak_speed,
            stopped_reason=stopped_reason,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-arm AgileX PiPER Asynchronous OpenPI pi0.5 Controller"
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--mock", action="store_true", help="Run full simulation on Mac without hardware")
    mode.add_argument("--ros2", action="store_true", help="Run on Ubuntu ROS 2 Jazzy host (/feedback -> /control/joint_states)")
    mode.add_argument("--real", action="store_true", help="Run direct pyAgxArm CAN0 backend on Linux host")
    parser.add_argument(
        "--policy-path",
        type=str,
        default="lerobot/pi05_base",
        help="Hugging Face repo ID or remote GPU checkpoint path for official lerobot-policy-server",
    )
    parser.add_argument(
        "--http-policy",
        action="store_true",
        help="Use HTTP JSON+JPEG policy client talking to Card 1 `pi05_rtc_server.py` (default for --ros2/--real)",
    )
    parser.add_argument(
        "--grpc-policy",
        action="store_true",
        help="Use upstream LeRobot gRPC client (`lerobot-policy-server`) instead of HTTP RTC server",
    )
    parser.add_argument(
        "--no-rtc",
        action="store_true",
        help="Disable RTC prefix guidance & latency skipping (for Project A Sync vs RTC A/B ablation)",
    )
    parser.add_argument(
        "--skip-ready-move",
        action="store_true",
        help="Start policy rollout from current arm pose without first moving to ready_pose_rad",
    )
    parser.add_argument(
        "--start-gripper-m",
        type=float,
        default=None,
        help="Initial gripper opening at ready_pose (default: 0.009m on --ros2/--real matching 100/101 training demos)",
    )
    parser.add_argument(
        "--no-recovery",
        action="store_true",
        help="Disable GraspRecoveryMonitor to evaluate pure policy output without recovery maneuvers",
    )
    parser.add_argument(
        "--min-ee-z",
        type=float,
        default=None,
        help="Soft Jacobian tabletop Z-floor clamp on flange /feedback/tcp_pose.z in meters (default: 0.092 on --ros2; 0 to disable)",
    )
    parser.add_argument(
        "--direct-cameras",
        action="store_true",
        help="Open USB cameras directly via OpenCV/pyrealsense2 instead of ROS 2 image topics",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/piper_hardware.yaml"),
        help="Path to piper_hardware.yaml",
    )
    parser.add_argument("--prompt", type=str, default="pick up the object", help="Language prompt for pi0.5")
    parser.add_argument("--duration", type=float, default=15.0, help="Run duration in seconds")
    parser.add_argument("--max-speed", type=float, default=None, help="Override joint speed cap (<= 1.0 rad/s)")
    parser.add_argument(
        "--inject-empty-grasp",
        action="store_true",
        help="[Mock only] Inject an empty grasp on attempt 1 to test automatic recovery",
    )
    parser.add_argument("--mock-latency-ms", type=float, default=95.0, help="[Mock only] Simulated remote GPU RTT")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_workspace_config(args.config)
    rtc_enabled = not args.no_rtc
    if args.no_rtc:
        cfg.async_chunking.compensate_latency = False
        cfg.async_chunking.blend_steps = 0
    if args.no_recovery:
        cfg.grasp_recovery.enabled = False

    if args.mock:
        backend: PiperBackend = MockPiperBackend(
            cfg.robot,
            cfg.safety,
            max_speed_rad_s=args.max_speed,
            inject_empty_grasp_attempts=1 if args.inject_empty_grasp else 0,
        )
        cameras: CameraRig = MockCameraRig(cfg.exterior_camera, cfg.wrist_camera)
        policy: PolicyClient = (
            HTTPPolicyClient(cfg, rtc_enabled=rtc_enabled)
            if args.http_policy
            else MockPolicyClient(cfg, mean_latency_ms=args.mock_latency_ms)
        )
    elif args.ros2:
        backend = ROS2PiperBackend(cfg.robot, cfg.safety, max_speed_rad_s=args.max_speed)
        cameras = (
            RealDualCameraRig(cfg.exterior_camera, cfg.wrist_camera)
            if args.direct_cameras
            else ROS2DualCameraRig(cfg.exterior_camera, cfg.wrist_camera)
        )
        policy = (
            LeRobotAsyncPolicyClient(cfg, pretrained_name_or_path=args.policy_path, rtc_enabled=rtc_enabled)
            if args.grpc_policy
            else HTTPPolicyClient(cfg, rtc_enabled=rtc_enabled)
        )
    else:
        backend = PyAgxArmBackend(cfg.robot, cfg.safety, max_speed_rad_s=args.max_speed)
        cameras = RealDualCameraRig(cfg.exterior_camera, cfg.wrist_camera)
        policy = (
            LeRobotAsyncPolicyClient(cfg, pretrained_name_or_path=args.policy_path, rtc_enabled=rtc_enabled)
            if args.grpc_policy
            else HTTPPolicyClient(cfg, rtc_enabled=rtc_enabled)
        )

    controller = AsyncPiperController(
        cfg=cfg,
        backend=backend,
        cameras=cameras,
        policy=policy,
        prompt=args.prompt,
    )

    def _handle_signal(signum: int, _frame: Optional[object]) -> None:
        print(f"\n[Signal {signum}] Graceful stop requested — will smoothly park before exit...")
        controller.request_stop()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    # Default start gripper on real PiPER matches 100/101 training demos (median 8.9mm closed!)
    start_grip_m = args.start_gripper_m
    if start_grip_m is None and (args.ros2 or args.real):
        start_grip_m = 0.009

    # Default tabletop Z-floor protection on real PiPER (matches dataset blue grasp avg=0.103m, q01=0.088m)
    min_ee_z_m = args.min_ee_z
    if min_ee_z_m is None and (args.ros2 or args.real):
        min_ee_z_m = 0.092
    elif min_ee_z_m is not None and min_ee_z_m <= 0.0:
        min_ee_z_m = None

    summary = controller.run(
        duration_s=args.duration,
        move_to_ready=not args.skip_ready_move,
        start_gripper_m=start_grip_m,
        min_ee_z_m=min_ee_z_m,
    )
    print(
        f"[Done] reason={summary.stopped_reason} | ticks={summary.total_ticks} | "
        f"chunks={summary.chunks_ingested} | avg_lat={summary.avg_latency_ms:.1f}ms | "
        f"recoveries={summary.recoveries_triggered} | peak_speed={summary.peak_joint_speed_rad_s:.3f} rad/s"
    )


if __name__ == "__main__":
    main()
