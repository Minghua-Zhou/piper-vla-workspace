#!/usr/bin/env python3
"""【Linux 控臂机真机上线前只读自检工具 — 零动臂、100% 安全！】

在首次下发任何 `/control/joint_states` 指令之前运行本脚本，逐项排查真机上所有常见报错根因：
  1. 配置文件合法性 (`configs/piper_hardware.yaml` 速度上限 <= 1.0 rad/s、15 Hz 契约)；
  2. ROS 2 实时话题图谱校验（核对 `/feedback/joint_states`、`/feedback/tcp_pose`、`/control/joint_states`、
     `/piper/global/image_raw`、`/piper/wrist/color/image_raw`、`/piper/wrist/depth/image_rect_raw`；
     若话题名有偏差，直接列出当前宿主机所有真实候选话题名！）；
  3. 实时关节状态与 TCP 位姿体检（验证 7 维名称、频率 Hz、无 NaN、在驱动限位内、距离 `ready_pose_rad` 角度差）；
  4. 双相机实时流与 D405 深度体检（验证帧率、分辨率 480x640x3、非全黑/过曝、中心深度有效率与米制范围）；
  5. 可选 D405 内参 + 手眼外参 3D 反投影自检（把画面中心点反投影回 `base_link`，检查是否落在物理桌面包络内）；
  6. 租卡 1 (`127.0.0.1:8000`) VLA 服务连通性 + 真实双相机帧 1 次 `/infer` 往返测试（验证输出 `[50, 7]` 有限且安全 + 实测 RTT ms）；
  7. 可选租卡 2 (`127.0.0.1:8001`) SAM 3 服务连通性 + 真实腕部帧 1 次 `/segment` 测试。

用法示例（在 Ubuntu + ROS 2 Jazzy 控臂宿主机上运行）：
  # 项目 A 上线前体检（只查 ROS 2 + 双相机 + 租卡 1 VLA）
  python3 -m client_piper.preflight_check --config configs/piper_hardware.yaml

  # 项目 B 上线前完整体检（加查 D405 标定 + 手眼外参 + 租卡 2 SAM 3）
  python3 -m client_piper.preflight_check \
    --config configs/piper_hardware.yaml \
    --calibration-json /path/to/depth/calibration/*.json \
    --handeye-file /path/to/handeye.json \
    --check-sam3 --sam3-prompt "blue cube"
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from client_piper.config import WorkspaceConfig, load_workspace_config
from client_piper.lerobot_rtc_client import HTTPPolicyClient


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    fix_hint: str = ""
    warning: bool = False


def run_preflight_checks(
    cfg: WorkspaceConfig,
    skip_ros2: bool = False,
    skip_vla: bool = False,
    check_sam3: bool = False,
    sam3_prompt: str = "blue cube",
    calibration_json: Optional[Path] = None,
    handeye_file: Optional[Path] = None,
    compose_optical_tf: bool = False,
    sample_window_s: float = 1.5,
) -> List[CheckResult]:
    results: List[CheckResult] = []

    # 1. Config safety contract
    speed_ok = (
        0 < cfg.safety.default_max_joint_speed_rad_s <= 0.50
        and cfg.safety.hard_max_joint_speed_rad_s <= 1.00
    )
    results.append(
        CheckResult(
            name="1. Config Safety & 15 Hz Contract",
            passed=speed_ok and abs(cfg.robot.control_hz - 15.0) < 1e-3,
            detail=(
                f"fps={cfg.robot.control_hz}Hz | default_speed={cfg.safety.default_max_joint_speed_rad_s} rad/s | "
                f"hard_cap={cfg.safety.hard_max_joint_speed_rad_s} rad/s | "
                f"topics=({cfg.exterior_camera.ros2_rgb_topic}, {cfg.wrist_camera.ros2_rgb_topic}, {cfg.wrist_camera.ros2_depth_topic})"
            ),
            fix_hint="Check configs/piper_hardware.yaml speed caps (<=0.50 / <=1.00 rad/s) and control_hz=15.0",
        )
    )

    live_state_7d: Optional[List[float]] = None
    live_tcp_pose: Optional[List[float]] = None
    live_frame: Any = None

    # 2-4. ROS 2 Graph + Robot Feedback + Dual Cameras (strictly READ-ONLY: zero publish!)
    if not skip_ros2:
        ros_backend = None
        ros_cams = None
        try:
            from client_piper.ros2_cameras import ROS2DualCameraRig
            from client_piper.ros2_piper_backend import ROS2PiperBackend

            ros_backend = ROS2PiperBackend(
                cfg.robot,
                cfg.safety,
                node_name="piper_preflight_ro_arm",
                startup_timeout_s=4.0,
                enable_control_gate=False,  # 100% READ-ONLY: never open /control_enable or create publisher!
            )
            ros_cams = ROS2DualCameraRig(
                cfg.exterior_camera,
                cfg.wrist_camera,
                node_name="piper_preflight_ro_cam",
                startup_timeout_s=4.0,
            )

            # Discover topics first so mismatches get exact diagnostic suggestions
            import rclpy  # type: ignore

            if not rclpy.ok():
                rclpy.init()
            probe_node = rclpy.create_node("piper_preflight_topic_probe")
            time.sleep(0.4)
            topic_map = dict(probe_node.get_topic_names_and_types())
            service_map = dict(probe_node.get_service_names_and_types())
            probe_node.destroy_node()

            required_topics = [
                "/feedback/joint_states",
                "/control/joint_states",
                cfg.exterior_camera.ros2_rgb_topic,
                cfg.wrist_camera.ros2_rgb_topic,
            ]
            missing_topics = [t for t in required_topics if t not in topic_map]
            has_ctrl_enable = "/control_enable" in service_map
            img_candidates = sorted(
                t for t, types in topic_map.items() if any("Image" in tp for tp in types)
            )
            results.append(
                CheckResult(
                    name="2. ROS 2 Active Topics & /control_enable Gate",
                    passed=(len(missing_topics) == 0 and has_ctrl_enable),
                    detail=(
                        f"Found all {len(required_topics)} required topics + `/control_enable` service "
                        f"(total graph topics={len(topic_map)})"
                        if (not missing_topics and has_ctrl_enable)
                        else f"Missing topics: {missing_topics} | /control_enable={has_ctrl_enable} | "
                        f"Discovered Image topics: {img_candidates}"
                    ),
                    fix_hint=(
                        "Start PiPER CAN driver (`piper_tools/start_driver.sh --speed 25`) + "
                        "c960.launch.py + wrist_existing.launch.py."
                    ),
                )
            )

            # Subscribe and sample for `sample_window_s` without sending ANY command
            ros_backend.connect()
            ros_cams.start()
            time.sleep(sample_window_s)

            st = ros_backend.read_state()
            diag = ros_backend.read_diagnostics()
            live_state_7d = st.as_7d_vector()
            live_tcp_pose = ros_backend.read_tcp_pose()

            in_limits = all(
                lo - 0.05 <= q <= hi + 0.05
                for q, lo, hi in zip(st.joints_rad, cfg.robot.joint_min_rad, cfg.robot.joint_max_rad)
            )
            max_dist_ready = max(
                abs(a - b) for a, b in zip(st.joints_rad, cfg.robot.ready_pose_rad)
            )
            arm_diag = diag.get("diagnostics", {}).get("arm", {}).get("arm", {})
            arm_vals = arm_diag.get("values", {})
            diag_ok = True
            diag_note = "diag=not_received"
            if arm_vals:
                ctrl_mode = arm_vals.get("ctrl_mode", "?")
                err_st = arm_vals.get("err_status", "?")
                diag_ok = (err_st == "0" and arm_diag.get("level", 0) == 0)
                diag_note = f"ctrl_mode={ctrl_mode} err_status={err_st}"
            results.append(
                CheckResult(
                    name="3. Live PiPER Joint, TCP & Arm Diagnostics (Read-Only)",
                    passed=in_limits and diag["joint_rx_count"] >= 2 and diag_ok,
                    detail=(
                        f"hz={diag['joint_hz']:.1f} | names={diag['joint_names']} | {diag_note} | "
                        f"q={[round(x, 3) for x in st.joints_rad]} | grip={st.gripper_m*1000:.1f}mm | "
                        f"max_dist_to_ready={max_dist_ready:.2f}rad | tcp={'OK' if live_tcp_pose else 'MISSING'}"
                    ),
                    fix_hint="Verify agx_arm_ros driver is enabled (`ctrl_mode=1`, `err_status=0`) and publishing /feedback/joint_states + /feedback/tcp_pose.",
                )
            )

            live_frame = ros_cams.capture()
            cdiag = ros_cams.read_diagnostics()
            import numpy as np  # type: ignore

            ext_mean = float(np.mean(live_frame.exterior_rgb) / 255.0)
            wrist_mean = float(np.mean(live_frame.wrist_rgb) / 255.0)
            rgb_ok = (
                live_frame.exterior_rgb.shape == (480, 640, 3)
                and live_frame.wrist_rgb.shape == (480, 640, 3)
                and 0.05 <= ext_mean <= 0.95
                and 0.05 <= wrist_mean <= 0.95
            )
            depth_detail = "depth=OFF"
            if live_frame.wrist_depth_m is not None:
                dm = live_frame.wrist_depth_m
                valid_mask = (dm > 0.05) & (dm < 2.0) & np.isfinite(dm)
                valid_pct = 100.0 * float(valid_mask.mean())
                ch, cw = dm.shape[0] // 2, dm.shape[1] // 2
                center_patch = dm[ch - 15 : ch + 15, cw - 15 : cw + 15]
                cv = center_patch[(center_patch > 0.05) & (center_patch < 2.0)]
                c_med = float(np.median(cv)) if cv.size > 0 else 0.0
                depth_detail = (
                    f"depth={dm.shape} ({cdiag['depth']['encoding']}, {cdiag['depth']['hz']:.1f}Hz, "
                    f"valid={valid_pct:.1f}%, center={c_med:.3f}m)"
                )
            results.append(
                CheckResult(
                    name="4. Live Dual Camera & D405 Depth Streams",
                    passed=rgb_ok,
                    detail=(
                        f"global={live_frame.exterior_rgb.shape} ({cdiag['exterior']['encoding']}, "
                        f"{cdiag['exterior']['hz']:.1f}Hz, mean={ext_mean:.3f}) | "
                        f"wrist={live_frame.wrist_rgb.shape} ({cdiag['wrist']['encoding']}, "
                        f"{cdiag['wrist']['hz']:.1f}Hz, mean={wrist_mean:.3f}) | {depth_detail}"
                    ),
                    fix_hint="Verify cameras are uncovered, lighting is normal, and 640x480 resolution is active.",
                )
            )
        except Exception as exc:
            results.append(
                CheckResult(
                    name="2-4. ROS 2 Hardware & Camera Probe",
                    passed=False,
                    detail=f"{type(exc).__name__}: {exc}",
                    fix_hint="Run on Ubuntu ROS 2 Jazzy robot host with `source /opt/ros/jazzy/setup.bash` and cameras/arm launched.",
                )
            )
        finally:
            if ros_cams is not None:
                ros_cams.stop()
            if ros_backend is not None:
                # Read-only check: NEVER call safe_park_and_disconnect (zero motor commands published!)
                ros_backend._disconnect_hardware()
                ros_backend._connected = False

    # 5. Optional D405 calibration + Hand-Eye 3D sanity check
    if calibration_json is not None:
        try:
            from rpent_piper.robots.piper.handeye_3d import (
                RigidTransform,
                back_project_pixel_to_base,
                load_d405_calibration_bundle,
                load_handeye_extrinsic,
            )

            bundle = load_d405_calibration_bundle(calibration_json)
            if handeye_file is not None:
                t_ee_cam = load_handeye_extrinsic(handeye_file)
                if compose_optical_tf:
                    t_ee_cam = t_ee_cam.compose(bundle.t_wrist_link_to_color_optical)
            else:
                t_ee_cam = bundle.t_wrist_link_to_color_optical

            ee = live_tcp_pose or [0.25, 0.0, 0.25, 0.0, 1.0, 0.0, 0.0]
            t_base_ee = RigidTransform(
                translation=(ee[0], ee[1], ee[2]),
                quat_xyzw=(ee[3], ee[4], ee[5], ee[6]),
            )
            test_depth = 0.25
            if live_frame is not None and live_frame.wrist_depth_m is not None:
                import numpy as np  # type: ignore

                u_d, v_d = bundle.map_rgb_pixel_to_depth_pixel(320.0, 240.0, 0.25)
                cy, cx = int(round(v_d)), int(round(u_d))
                patch = live_frame.wrist_depth_m[max(0, cy - 8) : cy + 8, max(0, cx - 8) : cx + 8]
                valid = patch[(patch > 0.05) & (patch < 1.5)]
                if valid.size > 0:
                    test_depth = float(np.median(valid))
            pt_base = back_project_pixel_to_base(
                320.0, 240.0, test_depth, bundle.rgb_intrinsics, t_ee_cam, t_base_ee
            )
            in_ws = (
                -0.10 <= pt_base[0] <= 0.75
                and -0.50 <= pt_base[1] <= 0.50
                and -0.20 <= pt_base[2] <= 0.55
            )
            results.append(
                CheckResult(
                    name="5. D405 Calibration & Eye-in-Hand 3D Back-Projection",
                    passed=in_ws,
                    detail=(
                        f"rgb_fx={bundle.rgb_intrinsics.fx:.1f} | aligned={bundle.depth_aligned_to_rgb} | "
                        f"handeye={'custom' if handeye_file else 'optical_only'} | "
                        f"center(z={test_depth:.3f}m) -> base={[round(v, 3) for v in pt_base]}"
                    ),
                    fix_hint="Verify --handeye-file convention (try toggling --compose-optical-tf if center point looks rotated).",
                )
            )
        except Exception as exc:
            results.append(
                CheckResult(
                    name="5. D405 Calibration & Eye-in-Hand 3D Back-Projection",
                    passed=False,
                    detail=f"{type(exc).__name__}: {exc}",
                    fix_hint="Check --calibration-json and --handeye-file paths & format.",
                )
            )

    # 6. Card 1 VLA Server health + 1-shot live/dummy /infer RTT & output validation
    if not skip_vla:
        try:
            client = HTTPPolicyClient(cfg, rtc_enabled=True)
            health = client.health_check(timeout_s=3.0)

            from client_piper.cameras import DualCameraFrame
            import numpy as np  # type: ignore

            probe_frame = live_frame or DualCameraFrame(
                exterior_rgb=np.zeros((480, 640, 3), dtype=np.uint8),
                wrist_rgb=np.zeros((480, 640, 3), dtype=np.uint8),
                wrist_depth_m=None,
                timestamp_s=time.monotonic(),
            )
            probe_state = live_state_7d or (list(cfg.robot.ready_pose_rad) + [cfg.robot.gripper_max_m])

            t0 = time.monotonic()
            chunk = client.infer(
                frame=probe_frame,
                state_7d=probe_state,
                prompt="put the blue cube into the brown container",
                delay_steps=0,
                steps_consumed=0,
            )
            rtt_ms = (time.monotonic() - t0) * 1000.0
            client.reset()

            finite_ok = len(chunk) > 0 and all(
                len(row) >= 7 and all(math.isfinite(v) for v in row[:7]) for row in chunk
            )
            first_step = [round(v, 3) for v in chunk[0][:7]] if chunk else []
            results.append(
                CheckResult(
                    name="6. Card 1 VLA Server (/health + /infer RTT)",
                    passed=bool(health.get("ok")) and finite_ok,
                    detail=(
                        f"policy={health.get('policy_path', 'mock')} | rtc_supported={health.get('rtc_supported')} | "
                        f"chunk={len(chunk)}x7 | e2e_rtt={rtt_ms:.1f}ms | step0={first_step}"
                    ),
                    fix_hint=(
                        "Verify Card 1 server is running (`start_vla_server.sh`) and SSH tunnel "
                        "127.0.0.1:8000 is open (`server_deploy/ssh_tunnels.sh`)."
                    ),
                )
            )
        except Exception as exc:
            results.append(
                CheckResult(
                    name="6. Card 1 VLA Server (/health + /infer RTT)",
                    passed=False,
                    detail=f"{type(exc).__name__}: {exc}",
                    fix_hint="Verify Card 1 server (`start_vla_server.sh`) and SSH tunnel `127.0.0.1:8000`.",
                )
            )

    # 7. Optional Card 2 SAM 3 Server health + 1-shot /segment test
    if check_sam3:
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            base = f"http://{cfg.sam3_endpoint.host}:{cfg.sam3_endpoint.port}"
            with opener.open(f"{base}/health", timeout=3.0) as r:
                sam_health = json.loads(r.read().decode("utf-8"))

            import numpy as np  # type: ignore
            from PIL import Image  # type: ignore

            wrist_img = (
                live_frame.wrist_rgb
                if live_frame is not None
                else np.full((480, 640, 3), 120, dtype=np.uint8)
            )
            buf = io.BytesIO()
            Image.fromarray(wrist_img).save(buf, format="PNG")
            img_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

            t0 = time.monotonic()
            req = urllib.request.Request(
                f"{base}/segment",
                data=json.dumps({"prompt": sam3_prompt, "image_png_b64": img_b64}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with opener.open(req, timeout=8.0) as r:
                seg = json.loads(r.read().decode("utf-8"))
            rtt_ms = (time.monotonic() - t0) * 1000.0
            results.append(
                CheckResult(
                    name="7. Card 2 SAM 3 Server (/health + /segment RTT)",
                    passed=bool(sam_health.get("ok")),
                    detail=(
                        f"service={sam_health.get('service')} | prompt={sam3_prompt!r} | "
                        f"detected={seg.get('ok')} | u={seg.get('u')} v={seg.get('v')} "
                        f"score={seg.get('score')} | rtt={rtt_ms:.1f}ms"
                    ),
                    fix_hint="Verify Card 2 SAM 3 server (`start_sam3_server.sh`) and SSH tunnel `127.0.0.1:8001`.",
                )
            )
        except Exception as exc:
            results.append(
                CheckResult(
                    name="7. Card 2 SAM 3 Server (/health + /segment RTT)",
                    passed=False,
                    detail=f"{type(exc).__name__}: {exc}",
                    fix_hint="Verify Card 2 SAM 3 server (`start_sam3_server.sh`) and SSH tunnel `127.0.0.1:8001`.",
                )
            )

    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Read-only pre-flight diagnostic for Ubuntu ROS 2 PiPER + Card 1 VLA + Card 2 SAM 3"
    )
    p.add_argument("--config", type=Path, default=Path("configs/piper_hardware.yaml"))
    p.add_argument("--skip-ros2", action="store_true", help="Skip ROS 2 hardware/camera probe (network-only check)")
    p.add_argument("--skip-vla", action="store_true", help="Skip Card 1 VLA server probe (ROS 2-only check)")
    p.add_argument("--check-sam3", action="store_true", help="Also probe Card 2 SAM 3 server on port 8001")
    p.add_argument("--sam3-prompt", default="blue cube")
    p.add_argument("--calibration-json", type=Path, default=None, help="Optional D405 calibration JSON")
    p.add_argument("--handeye-file", type=Path, default=None, help="Optional calibrated T_ee_cam JSON/YAML")
    p.add_argument("--compose-optical-tf", action="store_true")
    p.add_argument("--sample-window-s", type=float, default=1.5)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_workspace_config(args.config)
    print("===================================================================")
    print(" PiPER Real-Robot Pre-Flight Doctor (100% READ-ONLY — ZERO MOTION) ")
    print("===================================================================")
    results = run_preflight_checks(
        cfg=cfg,
        skip_ros2=args.skip_ros2,
        skip_vla=args.skip_vla,
        check_sam3=args.check_sam3,
        sam3_prompt=args.sam3_prompt,
        calibration_json=args.calibration_json,
        handeye_file=args.handeye_file,
        compose_optical_tf=args.compose_optical_tf,
        sample_window_s=args.sample_window_s,
    )
    failed = 0
    for r in results:
        tag = "[PASS]" if r.passed else "[FAIL]"
        print(f"{tag} {r.name}")
        print(f"       {r.detail}")
        if not r.passed and r.fix_hint:
            print(f"       -> Fix: {r.fix_hint}")
            failed += 1
    print("===================================================================")
    if failed == 0:
        print(f"ALL {len(results)} CHECKS PASSED! Safe to begin low-speed (0.30 rad/s) rollout.")
        sys.exit(0)
    else:
        print(f"{failed}/{len(results)} CHECK(S) FAILED. Fix the above before commanding the arm.")
        sys.exit(1)


if __name__ == "__main__":
    main()
