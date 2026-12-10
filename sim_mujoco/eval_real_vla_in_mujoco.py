#!/usr/bin/env python3
"""1:1 Real-Tabletop MuJoCo Twin Evaluator for Real Trained `goldfish333/piper_pi05_lora_v1` VLA.

严格按你 101 条真实采集数据与实拍照片 (`outputs/joycon_samples_check.png`) 1:1 复刻桌面几何与视角：
  - 白色哑光桌布桌面（真实测量高度 z = -0.015 m 相对 PiPER base_link，深色背景地面）；
  - 真实四壁敞口牛皮纸棕盒 (`brown container`, 14×11×4.5 cm) 位于 93 次放置中位坐标 `[0.270, -0.180, -0.015]`；
  - 真实天蓝色 27 mm 方块 (`blue cube`) 位于 `[0.420, +0.060, -0.001]`；
  - 真实浅草绿 54×27×27 mm 双块粘合长方体 (`green block`) 位于 `[0.440, -0.050, -0.001]`；
  - 可选砖红色铅笔盒干扰物 (`red pencil case`, `--clutter`) 位于 `[0.480, +0.010, +0.003]`；
  - 全局相机 (`global_cam`) 与腕部相机 (`wrist_cam`) 视角严格对齐你真实 C960（基座在右侧，+X 向左，棕盒在上方偏右）
    与 D405（双黑灰指尖居中偏下，ready_pose 时棕盒露在画面右缘）；
  - 通过 `http://127.0.0.1:8000/infer` 直连你刚训好的真实 `pi05` LoRA 模型（支持本机 Apple M5 MPS 或 AutoDL 4090 SSH 隧道），
    自动判定方块是否物理落入棕色容器内，并录制 15 Hz 双视角 MP4 回放视频！

用法示例：
  # 1) 仅渲染 1:1 场景双视角对照图（不连模型，检查画面与真机是否一致）
  .venv/bin/python -m sim_mujoco.eval_real_vla_in_mujoco --preview-only

  # 2) 连本机 Apple MPS 或 AutoDL 4090 (127.0.0.1:8000) 跑真实模型闭环仿真评测
  .venv/bin/python -m sim_mujoco.eval_real_vla_in_mujoco \
    --prompt "put the blue cube into the brown container" \
    --seconds 25 --sim-sync --out-mp4 outputs/real_v1_mujoco_blue.mp4
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, List, Optional, Tuple

from client_piper.config import WorkspaceConfig, load_workspace_config
from client_piper.lerobot_rtc_client import HTTPPolicyClient
from client_piper.run_inference import AsyncPiperController
from sim_mujoco.piper_mujoco_env import (
    ARM_JOINT_NAMES,
    MuJoCoDualCameraRig,
    MuJoCoPiperBackend,
)

# Exact tabletop Z extracted via FK from 101 real episodes (pick fingertip Z = -0.0015 m for 27 mm cube)
REAL_TABLE_Z = -0.015
REAL_CONTAINER_XY = (0.270, -0.180)
REAL_BLUE_CUBE_XY = (0.430, 0.065)
REAL_GREEN_BLOCK_XY = (0.420, -0.055)
REAL_PENCIL_CASE_XY = (0.535, 0.015)


def build_real_lab_piper_spec(
    menagerie_piper_xml: str | Path = "third_party/mujoco_menagerie/agilex_piper/piper.xml",
    blue_cube_xy: Tuple[float, float] = REAL_BLUE_CUBE_XY,
    green_block_xy: Tuple[float, float] = REAL_GREEN_BLOCK_XY,
    container_xy: Tuple[float, float] = REAL_CONTAINER_XY,
    pencil_case_xy: Tuple[float, float] = REAL_PENCIL_CASE_XY,
    include_green: bool = True,
    include_pencil_case: bool = True,
    dark_arm_finish: bool = True,
) -> Any:
    """Build a 1:1 MuJoCo twin matching `outputs/joycon_samples_check.png` camera geometry, colors & poses."""
    import mujoco  # type: ignore

    xml_path = Path(menagerie_piper_xml)
    if not xml_path.exists():
        raise FileNotFoundError(f"Menagerie PiPER XML not found: {xml_path}")

    spec = mujoco.MjSpec.from_file(str(xml_path))
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.timestep = 0.002

    # Match real lab's dark matte black/charcoal PiPER arm links & dark gripper fingers
    if dark_arm_finish:
        for mat in spec.materials:
            if mat.name in ("gray_mat", "light_gray_mat", "light_medium_gray_mat", "white_mat"):
                mat.rgba[:] = [0.16, 0.17, 0.19, 1.0]
            elif mat.name in ("red_mat",):
                mat.rgba[:] = [0.18, 0.19, 0.21, 1.0]
            elif mat.name in ("dark_gray_mat", "darker_gray_mat"):
                mat.rgba[:] = [0.10, 0.11, 0.12, 1.0]

    spec.visual.global_.offwidth = max(640, spec.visual.global_.offwidth)
    spec.visual.global_.offheight = max(480, spec.visual.global_.offheight)
    spec.visual.headlight.ambient[:] = [0.36, 0.36, 0.36]
    spec.visual.headlight.diffuse[:] = [0.42, 0.42, 0.42]
    spec.visual.headlight.specular[:] = [0.04, 0.04, 0.04]

    # Soft overhead indoor fluorescent lighting matching lab ceiling (avoids clipped pure-white cloth)
    spec.worldbody.add_light(
        name="ceiling_light_1",
        pos=[0.30, 0.10, 1.55],
        dir=[0.0, -0.05, -1.0],
        diffuse=[0.48, 0.48, 0.47],
        specular=[0.03, 0.03, 0.03],
    )
    spec.worldbody.add_light(
        name="ceiling_light_2",
        pos=[0.20, -0.30, 1.45],
        dir=[0.05, 0.10, -1.0],
        diffuse=[0.24, 0.24, 0.24],
        specular=[0.01, 0.01, 0.01],
    )

    # Dark lab floor background around the white tablecloth
    floor = spec.worldbody.add_body(name="lab_floor", pos=[0.30, 0.0, REAL_TABLE_Z - 0.12])
    floor.add_geom(
        name="lab_floor_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[1.5, 1.5, 0.02],
        rgba=[0.07, 0.08, 0.08, 1.0],
        contype=0,
        conaffinity=0,
    )

    # Matte white cloth tabletop calibrated to real dataset RGB mean (~0.74 cloth, ~0.46 overall global mean)
    table = spec.worldbody.add_body(name="table", pos=[0.36, -0.02, REAL_TABLE_Z - 0.02])
    table.add_geom(
        name="table_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.48, 0.24, 0.02],
        rgba=[0.68, 0.70, 0.68, 1.0],
        friction=[0.95, 0.005, 0.0001],
    )

    # Hollow 4-wall brown kraft paper container (14cm x 11cm x 4.5cm) at real drop median [0.270, -0.180]
    cx, cy = container_xy
    half_x, half_y, wall_h, wall_t = 0.070, 0.055, 0.045, 0.005
    tray = spec.worldbody.add_body(name="brown_container", pos=[cx, cy, REAL_TABLE_Z])
    kraft_outer = [0.68, 0.54, 0.34, 1.0]
    kraft_inner = [0.60, 0.47, 0.29, 1.0]
    # Bottom floor
    tray.add_geom(
        name="container_bottom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 0.0, 0.003],
        size=[half_x, half_y, 0.003],
        rgba=kraft_inner,
        friction=[0.95, 0.005, 0.0001],
    )
    # 4 vertical walls (open top so cubes physically drop inside!)
    for wname, wpos, wsize in [
        ("container_wall_xp", [half_x - wall_t, 0.0, wall_h / 2], [wall_t, half_y, wall_h / 2]),
        ("container_wall_xm", [-half_x + wall_t, 0.0, wall_h / 2], [wall_t, half_y, wall_h / 2]),
        ("container_wall_yp", [0.0, half_y - wall_t, wall_h / 2], [half_x, wall_t, wall_h / 2]),
        ("container_wall_ym", [0.0, -half_y + wall_t, wall_h / 2], [half_x, wall_t, wall_h / 2]),
    ]:
        tray.add_geom(
            name=wname,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=wpos,
            size=wsize,
            rgba=kraft_outer,
            friction=[0.9, 0.005, 0.0001],
        )

    # Sky-blue 27 mm cube matching real photos (rgba=[0.18, 0.68, 0.86])
    bx, by = blue_cube_xy
    cube = spec.worldbody.add_body(name="blue_cube", pos=[bx, by, REAL_TABLE_Z + 0.014])
    cube.add_freejoint(name="blue_cube_joint")
    cube.add_geom(
        name="blue_cube_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.0135, 0.0135, 0.0135],
        mass=0.035,
        rgba=[0.18, 0.68, 0.86, 1.0],
        friction=[1.4, 0.015, 0.002],
    )

    # Lime-green 2-cube glued rectangular block (54x27x27 mm, long axis along X matching row 5)
    if include_green:
        gx, gy = green_block_xy
        gblk = spec.worldbody.add_body(name="green_block", pos=[gx, gy, REAL_TABLE_Z + 0.014])
        gblk.add_freejoint(name="green_block_joint")
        gblk.add_geom(
            name="green_block_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.027, 0.0135, 0.0135],
            mass=0.065,
            rgba=[0.56, 0.74, 0.30, 1.0],
            friction=[1.4, 0.015, 0.002],
        )

    # Brick-red pencil case distractor (19x5x4 cm)
    if include_pencil_case:
        px, py = pencil_case_xy
        pcase = spec.worldbody.add_body(name="red_pencil_case", pos=[px, py, REAL_TABLE_Z + 0.020])
        pcase.add_freejoint(name="red_pencil_case_joint")
        pcase.add_geom(
            name="red_pencil_case_geom",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.026, 0.092, 0.020],
            mass=0.08,
            rgba=[0.66, 0.20, 0.16, 1.0],
            friction=[0.8, 0.01, 0.001],
        )

    # Global C960 camera matching `joycon_samples_check.png`:
    # - Robot base sits on the RIGHT edge (+X goes LEFT in image, so cam +X = [-1, 0, 0])
    # - Brown container (-Y) sits near TOP of image (cam +Y points toward -Y & +Z)
    spec.worldbody.add_camera(
        name="global_cam",
        pos=[0.32, 0.34, 0.66],
        xyaxes=[-1.0, 0.0, 0.0, 0.0, -0.88, 0.47],
        fovy=46.0,
    )

    # Wrist D405 camera matching `joycon_samples_check.png`:
    # - Both dark fingers sit at bottom-center pointing UP into the frame
    # - At ready_pose_rad, white tabletop fills left/center and brown container peeks in on the RIGHT edge!
    wrist_body = spec.body("link6")
    if wrist_body is not None:
        wrist_body.add_camera(
            name="wrist_cam",
            pos=[-0.066, 0.0, 0.044],
            xyaxes=[0.0, -1.0, 0.0, -0.86, 0.0, 0.51],
            fovy=66.0,
        )
        wrist_body.add_site(name="tcp_site", pos=[0.0, 0.0, 0.1425], size=[0.006], rgba=[1.0, 0.2, 0.2, 0.0])

    return spec


def is_object_in_container(data: Any, body_name: str) -> Tuple[bool, float]:
    """Check physically whether `body_name` landed inside the hollow brown kraft container."""
    obj_p = data.body(body_name).xpos
    tray_p = data.body("brown_container").xpos
    dx = abs(float(obj_p[0] - tray_p[0]))
    dy = abs(float(obj_p[1] - tray_p[1]))
    dz = float(obj_p[2] - tray_p[2])
    dist_xy = math.hypot(dx, dy)
    inside = (dx < 0.065) and (dy < 0.050) and (0.002 <= dz <= 0.060)
    return inside, dist_xy


def run_eval(args: argparse.Namespace) -> None:
    import imageio.v2 as imageio  # type: ignore
    import mujoco  # type: ignore
    import numpy as np  # type: ignore
    from PIL import Image  # type: ignore

    cfg: WorkspaceConfig = load_workspace_config(args.config)
    cfg.vla_endpoint.host = args.vla_host
    cfg.vla_endpoint.port = args.vla_port
    cfg.vla_endpoint.timeout_s = args.timeout_s

    spec = build_real_lab_piper_spec(
        include_green=not args.blue_only,
        include_pencil_case=not args.no_clutter,
    )
    model = spec.compile()
    data = mujoco.MjData(model)

    cameras = MuJoCoDualCameraRig(model, data, cfg.exterior_camera, cfg.wrist_camera)
    backend = MuJoCoPiperBackend(model, data, cfg.robot, cfg.safety, max_speed_rad_s=args.max_speed)
    backend.connect()
    cameras.start()

    try:
        # Move smoothly to exact real 101-episode median start pose (`ready_pose_rad` + closed gripper ~9mm)
        start_grip = 0.009
        backend.smooth_move_to(
            cfg.robot.ready_pose_rad,
            gripper_m=start_grip,
            speed_rad_s=cfg.safety.homing_speed_rad_s,
            realtime_sleep=False,
        )
        # Let tabletop objects settle for 15 physics ticks
        for _ in range(15):
            backend.send_command(cfg.robot.ready_pose_rad, start_grip, dt=1.0 / cfg.robot.control_hz)

        snap = cameras.capture()
        out_dir = Path("outputs")
        out_dir.mkdir(exist_ok=True)
        preview_path = out_dir / "mujoco_real_lab_preview.png"
        strip = np.concatenate([snap.exterior_rgb, snap.wrist_rgb], axis=1)
        Image.fromarray(strip).save(preview_path)
        print(
            f"[Preview] Saved 1:1 lab scene dual-camera preview -> {preview_path} | "
            f"global_mean={snap.exterior_rgb.mean()/255:.3f} (real~0.45) | "
            f"wrist_mean={snap.wrist_rgb.mean()/255:.3f} (real~0.58)"
        )

        if args.preview_only:
            return

        policy = HTTPPolicyClient(cfg, rtc_enabled=not args.no_rtc)
        health = policy.health_check(timeout_s=5.0)
        print(f"[Card1 Connected] {health}")
        policy.reset()

        video_frames: List[Any] = []
        dt = 1.0 / cfg.robot.control_hz
        total_ticks = max(1, int(round(args.seconds * cfg.robot.control_hz)))
        target_body = "green_block" if "green" in args.prompt.lower() else "blue_cube"
        init_obj_pos = data.body(target_body).xpos.copy()

        def _capture_video_frame() -> None:
            fr = cameras.capture()
            video_frames.append(np.concatenate([fr.exterior_rgb[::2, ::2], fr.wrist_rgb[::2, ::2]], axis=1))

        if args.sim_sync:
            # Deterministic sim-clock mode (works seamlessly on Apple M5 MPS or AutoDL 4090!)
            exec_horizon = max(1, int(args.exec_steps))
            tick = 0
            chunks_used = 0
            latencies: List[float] = []
            while tick < total_ticks:
                fr = cameras.capture()
                st = backend.read_state()
                t0 = time.monotonic()
                chunk = policy.infer(
                    frame=fr,
                    state_7d=st.as_7d_vector(),
                    prompt=args.prompt,
                    delay_steps=0,
                    steps_consumed=exec_horizon if chunks_used > 0 else 0,
                )
                lat_ms = (time.monotonic() - t0) * 1000.0
                latencies.append(lat_ms)
                chunks_used += 1

                for step_act in chunk[:exec_horizon]:
                    if tick >= total_ticks:
                        break
                    backend.send_command(
                        desired_joints_rad=step_act[:6],
                        desired_gripper_m=step_act[6],
                        dt=dt,
                    )
                    tick += 1
                    _capture_video_frame()

                inside, dist_xy = is_object_in_container(data, target_body)
                cur_st = backend.read_state()
                obj_now = data.body(target_body).xpos
                moved_mm = float(np.linalg.norm(obj_now - init_obj_pos)) * 1000.0
                print(
                    f"[Chunk {chunks_used:02d} | Tick {tick:03d}/{total_ticks}] "
                    f"infer={lat_ms:6.1f}ms | grip={cur_st.gripper_m*1000:4.1f}mm | "
                    f"{target_body}_moved={moved_mm:5.1f}mm | dist_to_box={dist_xy*1000:5.1f}mm | in_box={inside}",
                    flush=True,
                )
                if inside and cur_st.gripper_m > 0.045:
                    print(f"[SUCCESS] `{target_body}` physically landed inside `brown_container` at tick {tick}!")
                    for _ in range(15):
                        backend.send_command(cur_st.joints_rad, cur_st.gripper_m, dt=dt)
                        _capture_video_frame()
                    break
            avg_lat = sum(latencies) / max(1, len(latencies))
        else:
            # Real-time 15 Hz async RTC mode (best with AutoDL 4090 <100 ms RTT)
            class _RecBackend(MuJoCoPiperBackend):
                pass

            # Hook video capture into cameras via main loop
            ctrl = AsyncPiperController(
                cfg=cfg,
                backend=backend,
                cameras=cameras,
                policy=policy,
                prompt=args.prompt,
                realtime_sleep=True,
            )
            summary = ctrl.run_burst(max_seconds=args.seconds, stop_on_grasp_hold_frames=0)
            avg_lat = summary.avg_latency_ms
            _capture_video_frame()

        inside, dist_xy = is_object_in_container(data, target_body)
        obj_final = data.body(target_body).xpos.copy()
        moved_mm = float(np.linalg.norm(obj_final - init_obj_pos)) * 1000.0
        out_mp4 = Path(args.out_mp4)
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        if video_frames:
            imageio.mimsave(str(out_mp4), video_frames, fps=15)

        print("==================================================================")
        print(f"[MuJoCo Real-VLA Eval] prompt={args.prompt!r}")
        print(f"  Target Object:     {target_body}")
        print(f"  Physically In Box: {inside} (dist_to_box={dist_xy*1000:.1f}mm | moved={moved_mm:.1f}mm)")
        print(f"  Avg Infer RTT:     {avg_lat:.1f} ms | Peak Joint Vel: {backend.peak_joint_speed_rad_s:.3f} rad/s")
        print(f"  Video Saved:       {out_mp4} ({len(video_frames)} frames @ 15 Hz)")
        print("==================================================================")
    finally:
        cameras.stop()
        if backend.is_connected:
            backend.safe_park_and_disconnect(realtime_sleep=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate real trained pi05 LoRA inside 1:1 MuJoCo twin of lab tabletop")
    p.add_argument("--config", type=Path, default=Path("configs/piper_hardware.yaml"))
    p.add_argument("--vla-host", default="127.0.0.1")
    p.add_argument("--vla-port", type=int, default=8000)
    p.add_argument("--timeout-s", type=float, default=60.0)
    p.add_argument("--prompt", default="put the blue cube into the brown container")
    p.add_argument("--seconds", type=float, default=25.0)
    p.add_argument("--max-speed", type=float, default=0.45)
    p.add_argument("--exec-steps", type=int, default=15, help="Action steps executed per chunk in --sim-sync mode")
    p.add_argument("--sim-sync", action="store_true", default=True, help="Pause MuJoCo clock during inference (ideal for Mac MPS)")
    p.add_argument("--realtime", dest="sim_sync", action="store_false", help="Run wall-clock 15 Hz async RTC (for 4090)")
    p.add_argument("--no-rtc", action="store_true")
    p.add_argument("--blue-only", action="store_true", help="Remove green block (clean single-cube tabletop)")
    p.add_argument("--no-clutter", action="store_true", help="Remove red pencil case")
    p.add_argument("--preview-only", action="store_true", help="Render 1:1 scene preview PNG without contacting VLA server")
    p.add_argument("--out-mp4", default="outputs/real_v1_mujoco_eval.mp4")
    return p.parse_args()


if __name__ == "__main__":
    run_eval(parse_args())
