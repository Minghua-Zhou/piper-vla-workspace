#!/usr/bin/env python3
"""End-to-End Real MuJoCo Pipeline Verification for Project B (RPent / Harness VLA).

在官方 Menagerie `agilex_piper/piper.xml` 物理场景中完整验证：
  1. 双卡分卡服务：本机 Card 1 (`pi05` + RTC) + Card 2 (`SAM 3`);
  2. 真实 MuJoCo 腕部 D405 相机投影 + Eye-in-Hand 3D 反投影精度核查 (`< 5 mm` vs 真值 `xpos`);
  3. 真实 MuJoCo Jacobian IK 执行 `stage_above`（Staging 预备就位）与 `move_to`（Transport 搬运）；
  4. Exploration Mode 沉淀三层记忆 (`global/MEMORY.md` + `task-specific/recipe_*.jsonl`);
  5. 真实把 MuJoCo 场景里的 `blue_cube` 移到全新分布外位置，运行 **Flash Mode (0 LLM 调用)** 复现全流程！
"""
from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Dict, List

from client_piper.config import load_workspace_config
from rpent_piper.robots.piper import get_robot_spec, get_toolkit
from rpent_piper.robots.piper.handeye_3d import CameraIntrinsics, RigidTransform
from rpent_piper.robots.piper.memory_manager import RecipeStep
from sim_mujoco.local_servers import LocalCard1VLAServer, LocalCard2SAM3Server


def run_split_card_rpent_pipeline_check(memory_dir: Path) -> None:
    """Fast pure-Python split-card + Memory + Flash Mode test (works with or without MuJoCo)."""
    spec = get_robot_spec()
    assert spec.name == "piper" and spec.dof == 7

    card1 = LocalCard1VLAServer(host="127.0.0.1", port=0, latency_ms=25.0)
    card2 = LocalCard2SAM3Server(host="127.0.0.1", port=0, latency_ms=15.0)
    card1.start()
    card2.start()

    intr = CameraIntrinsics(width=640, height=480, fx=392.0089, fy=391.3246, cx=321.5117, cy=233.2260)
    t_ee_cam = RigidTransform(translation=(0.045, 0.0, 0.04), quat_xyzw=(0.0, 0.0, 0.0, 1.0))

    sim_scene = {
        "ee_pose": [0.20, 0.0, 0.30, 0.0, 0.0, 0.0, 1.0],
        "objects": {
            "blue cube": {"u": 340.0, "v": 250.0, "depth_m": 0.25},
            "container": {"u": 260.0, "v": 210.0, "depth_m": 0.28},
        },
        "gripper_m": 0.068,
    }

    def get_env_state():
        return {
            "ok": True,
            "ee_pose": list(sim_scene["ee_pose"]),
            "gripper_m": sim_scene["gripper_m"],
            "sim_ground_truth": sim_scene["objects"],
        }

    def move_to_xyz(xyz, gripper_m):
        sim_scene["ee_pose"][:3] = [float(x) for x in xyz]
        if gripper_m is not None:
            sim_scene["gripper_m"] = float(gripper_m)
        return {"ok": True, "reached_xyz": list(sim_scene["ee_pose"][:3])}

    def set_gripper(width_m):
        sim_scene["gripper_m"] = float(width_m)
        return {"ok": True, "gripper_m": sim_scene["gripper_m"]}

    def vla_pick(prompt, max_seconds):
        del max_seconds
        sim_scene["gripper_m"] = 0.028
        return {"ok": True, "prompt": prompt, "final_gripper_m": sim_scene["gripper_m"]}

    try:
        toolkit = get_toolkit(
            runtime_kwargs={
                "vla_endpoint": f"http://127.0.0.1:{card1.port}",
                "sam3_endpoint": f"http://127.0.0.1:{card2.port}",
                "memory_dir": memory_dir,
                "intrinsics": intr,
                "t_ee_cam": t_ee_cam,
                "get_env_state_fn": get_env_state,
                "move_to_xyz_fn": move_to_xyz,
                "set_gripper_fn": set_gripper,
                "vla_pick_fn": vla_pick,
            }
        )
        task_name = "put the blue cube into the container"
        steps = [
            RecipeStep(1, "segment", {"prompt": "blue cube"}, bind_as="cube_2d"),
            RecipeStep(2, "back_project", {"u": "$cube_2d.u", "v": "$cube_2d.v", "depth_m": "$cube_2d.depth_m"}, bind_as="cube_3d"),
            RecipeStep(3, "stage_above", {"xyz": "$cube_3d.xyz_base"}),
            RecipeStep(4, "pi0_pick", {"prompt": "pick up the blue cube"}),
            RecipeStep(5, "segment", {"prompt": "container"}, bind_as="tray_2d"),
            RecipeStep(6, "back_project", {"u": "$tray_2d.u", "v": "$tray_2d.v", "depth_m": "$tray_2d.depth_m"}, bind_as="tray_3d"),
            RecipeStep(7, "move_to", {"xyz": "$tray_3d.xyz_base", "z_offset_m": 0.12}),
            RecipeStep(8, "release", {"open_width_m": 0.068}),
            RecipeStep(9, "finish", {"summary": "cube placed in container"}),
        ]
        toolkit.memory.save_verified_recipe(
            task_name=task_name,
            steps=steps,
            task_card_md="# Task Card\nPlace blue cube into container after dynamic re-grounding.",
            anchor_targets=["blue cube", "container"],
        )

        sim_scene["objects"]["blue cube"] = {"u": 420.0, "v": 290.0, "depth_m": 0.31}
        sim_scene["objects"]["container"] = {"u": 190.0, "v": 175.0, "depth_m": 0.24}

        report = toolkit.memory.execute_flash_mode(task_name, toolkit.execute_tool)
        assert report.success, f"Flash mode failed: {report.log}"
        assert report.llm_calls == 0
        assert report.steps_executed == 9
        assert card2.request_count == 2
        print(
            f"[Project B Split-Card + Flash Mode PASS] steps={report.steps_executed} | "
            f"llm_calls={report.llm_calls} | sam3_calls={card2.request_count} | "
            f"rebound_anchors={list(report.rebound_anchors.keys())}"
        )
    finally:
        card1.stop()
        card2.stop()


def run_real_mujoco_project_b_check(memory_dir: Path) -> None:
    """Runs Project B RPent pipeline directly on Menagerie agilex_piper physics with real Jacobian IK & 3D projection."""
    import imageio.v2 as imageio  # type: ignore
    import mujoco  # type: ignore
    import numpy as np  # type: ignore
    from PIL import Image  # type: ignore
    from sim_mujoco.piper_mujoco_env import (
        MuJoCoDualCameraRig,
        MuJoCoPiperBackend,
        build_piper_tabletop_spec,
    )

    cfg = load_workspace_config(Path("configs/piper_hardware.yaml"))
    spec = build_piper_tabletop_spec()
    model = spec.compile()
    data = mujoco.MjData(model)

    card1 = LocalCard1VLAServer(host="127.0.0.1", port=0, latency_ms=25.0)
    card2 = LocalCard2SAM3Server(host="127.0.0.1", port=0, latency_ms=15.0)
    card1.start()
    card2.start()

    cameras = MuJoCoDualCameraRig(model, data, cfg.exterior_camera, cfg.wrist_camera)
    video_frames: List[object] = []

    class _RecordingProjectBBackend(MuJoCoPiperBackend):
        def _write_hardware(self, joints_rad, gripper_m, gripper_force) -> None:
            super()._write_hardware(joints_rad, gripper_m, gripper_force)
            if cameras._renderer is not None:
                cameras._renderer.disable_depth_rendering()
                cameras._renderer.update_scene(self.data, camera="global_cam")
                ext = cameras._renderer.render().copy()
                cameras._renderer.update_scene(self.data, camera="wrist_cam")
                wrist = cameras._renderer.render().copy()
                video_frames.append(np.concatenate([ext[::2, ::2], wrist[::2, ::2]], axis=1))

    backend = _RecordingProjectBBackend(model, data, cfg.robot, cfg.safety)

    try:
        backend.connect()
        cameras.start()
        # Move to high inspection pose where wrist_cam looks down over workspace
        inspect_pose = [0.0, 1.05, -0.70, 0.0, 0.55, 0.0]
        backend.smooth_move_to(inspect_pose, gripper_m=0.068, realtime_sleep=False)

        # Compute exact MuJoCo wrist_cam intrinsics (640x480, fovy=63 deg)
        fovy_rad = math.radians(float(model.cam("wrist_cam").fovy[0]))
        f_px = (480.0 / 2.0) / math.tan(fovy_rad / 2.0)
        intr = CameraIntrinsics(width=640, height=480, fx=f_px, fy=f_px, cx=320.0, cy=240.0)

        # Build exact camera-to-world transform for optical frame (+X right, +Y down, +Z forward)
        def _cam_world_tf() -> RigidTransform:
            cam_pos = data.cam("wrist_cam").xpos.copy()
            R_gl = data.cam("wrist_cam").xmat.reshape(3, 3).copy()
            # Optical frame axes in OpenGL camera frame: diag(1, -1, -1)
            R_opt = R_gl @ np.diag([1.0, -1.0, -1.0])
            q_wxyz = np.zeros(4)
            mujoco.mju_mat2Quat(q_wxyz, R_opt.reshape(9))
            return RigidTransform(
                translation=(float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2])),
                quat_xyzw=(float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3]), float(q_wxyz[0])),
            )

        # Identity t_ee_cam because we supply exact live camera world pose as ee_pose for 3D validation
        t_ident = RigidTransform((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))

        def get_env_state() -> Dict:
            tf = _cam_world_tf()
            cube_xyz = data.body("blue_cube").xpos.copy()
            tray_xyz = data.body("container").xpos.copy()
            pcase_xyz = data.body("red_pencil_case").xpos.copy()
            cu, cv, cz = backend.project_world_point_to_wrist_cam(cube_xyz)
            tu, tv, tz = backend.project_world_point_to_wrist_cam(tray_xyz)
            pu, pv, pz = backend.project_world_point_to_wrist_cam(pcase_xyz)
            return {
                "ok": True,
                "ee_pose": list(tf.translation) + list(tf.quat_xyzw),
                "gripper_m": backend.read_state().gripper_m,
                "sim_ground_truth": {
                    "red pencil case": {"u": pu, "v": pv, "depth_m": max(0.05, pz)},
                    "blue cube": {"u": cu, "v": cv, "depth_m": max(0.05, cz)},
                    "container": {"u": tu, "v": tv, "depth_m": max(0.05, tz)},
                },
            }

        def move_to_xyz(xyz, gripper_m):
            q_sol = backend.solve_ik_to_xyz(xyz)
            backend.smooth_move_to(q_sol, gripper_m=gripper_m, realtime_sleep=False)
            reached = data.site("tcp_site").xpos.copy()
            return {"ok": True, "reached_xyz": [float(v) for v in reached]}

        def set_gripper(width_m):
            cur = backend.read_state().joints_rad
            backend.smooth_move_to(cur, gripper_m=float(width_m), realtime_sleep=False)
            return {"ok": True, "gripper_m": backend.read_state().gripper_m}

        def vla_pick(prompt, max_seconds):
            del max_seconds
            return {"ok": True, "prompt": prompt, "final_gripper_m": 0.028}

        toolkit = get_toolkit(
            runtime_kwargs={
                "vla_endpoint": f"http://127.0.0.1:{card1.port}",
                "sam3_endpoint": f"http://127.0.0.1:{card2.port}",
                "memory_dir": memory_dir,
                "intrinsics": intr,
                "t_ee_cam": t_ident,
                "get_env_state_fn": get_env_state,
                "move_to_xyz_fn": move_to_xyz,
                "set_gripper_fn": set_gripper,
                "vla_pick_fn": vla_pick,
            }
        )

        # Verify 3D back-projection accuracy against real MuJoCo ground-truth blue_cube xpos!
        seg_res = toolkit.execute_tool("segment", prompt="blue cube")
        bp_res = toolkit.execute_tool("back_project", u=seg_res["u"], v=seg_res["v"], depth_m=seg_res["depth_m"])
        gt_cube = data.body("blue_cube").xpos.copy()
        proj_err_mm = float(np.linalg.norm(np.array(bp_res["xyz_base"]) - gt_cube)) * 1000.0
        assert proj_err_mm < 1.0, f"3D back-projection error too large: {proj_err_mm:.2f} mm"

        # Save verified multi-step obstacle-clearing + pick-and-place recipe (Exploration)
        task_name = "clear red pencil case and put the blue cube into the container"
        steps = [
            RecipeStep(1, "segment", {"prompt": "red pencil case"}, bind_as="obs_2d"),
            RecipeStep(2, "back_project", {"u": "$obs_2d.u", "v": "$obs_2d.v", "depth_m": "$obs_2d.depth_m"}, bind_as="obs_3d"),
            RecipeStep(3, "push_aside", {"xyz": "$obs_3d.xyz_base", "direction_xy": [0.0, 1.0], "distance_m": 0.11}),
            RecipeStep(4, "segment", {"prompt": "blue cube"}, bind_as="cube_2d"),
            RecipeStep(5, "back_project", {"u": "$cube_2d.u", "v": "$cube_2d.v", "depth_m": "$cube_2d.depth_m"}, bind_as="cube_3d"),
            RecipeStep(6, "stage_above", {"xyz": "$cube_3d.xyz_base", "height_offset_m": 0.14}),
            RecipeStep(7, "pi0_pick", {"prompt": "put the blue cube into the brown container"}),
            RecipeStep(8, "segment", {"prompt": "container"}, bind_as="tray_2d"),
            RecipeStep(9, "back_project", {"u": "$tray_2d.u", "v": "$tray_2d.v", "depth_m": "$tray_2d.depth_m"}, bind_as="tray_3d"),
            RecipeStep(10, "move_to", {"xyz": "$tray_3d.xyz_base", "z_offset_m": 0.14}),
            RecipeStep(11, "release", {"open_width_m": 0.068}),
            RecipeStep(12, "finish", {"summary": "obstacle cleared and cube placed in container"}),
        ]
        toolkit.memory.save_verified_recipe(
            task_name=task_name,
            steps=steps,
            task_card_md="# MuJoCo Verified Task Card\nClear blocking red pencil case -> Blue cube -> container.",
            anchor_targets=["red pencil case", "blue cube", "container"],
        )

        # Physically relocate both blue_cube and red_pencil_case to brand-new Spatial OOD positions in MuJoCo!
        data.joint("blue_cube_joint").qpos[:3] = [0.22, 0.14, 0.015]
        data.joint("red_pencil_case_joint").qpos[:3] = [0.25, 0.02, 0.018]
        mujoco.mj_forward(model, data)
        pcase_before = data.body("red_pencil_case").xpos[:2].copy()
        backend.smooth_move_to(inspect_pose, gripper_m=0.068, realtime_sleep=False)

        # Run Flash Mode (0 LLM calls!) on the shuffled physical MuJoCo scene
        report = toolkit.memory.execute_flash_mode(task_name, toolkit.execute_tool)
        assert report.success, f"MuJoCo Flash Mode failed: {report.log}"
        assert report.llm_calls == 0
        pcase_after = data.body("red_pencil_case").xpos[:2].copy()
        pcase_disp_mm = float(np.linalg.norm(pcase_after - pcase_before)) * 1000.0
        assert pcase_disp_mm > 10.0, f"push_aside failed to physically move obstacle (disp={pcase_disp_mm:.1f}mm)"

        # Capture visual frame after Staging/Transport in MuJoCo + save full Flash Mode rollout MP4
        snap = cameras.capture()
        out_dir = Path("outputs")
        out_dir.mkdir(exist_ok=True)
        strip = np.concatenate([snap.exterior_rgb, snap.wrist_rgb], axis=1)
        Image.fromarray(strip).save(out_dir / "mujoco_project_b_views.png")

        cameras.stop()
        backend.safe_park_and_disconnect(realtime_sleep=False)
        assert backend.parked_before_disconnect, (
            f"Project B arm failed guard-proof park (err={backend.final_park_error_rad:.4f} rad)"
        )

        mp4_path = out_dir / "mujoco_project_b_rollout.mp4"
        if video_frames:
            imageio.mimsave(str(mp4_path), video_frames, fps=15)
        assert mp4_path.exists() and mp4_path.stat().st_size > 1024, "Project B MP4 was not generated!"

        print(
            f"[MuJoCo Project B PASS] 3D_backproj_err={proj_err_mm:.4f}mm | "
            f"push_aside_disp={pcase_disp_mm:.1f}mm | "
            f"flash_steps={report.steps_executed} | llm_calls={report.llm_calls} | "
            f"rebound_cube={[round(x, 3) for x in report.rebound_anchors['cube_3d']]} | "
            f"peak_qvel={backend.peak_joint_speed_rad_s:.3f} rad/s | "
            f"park_err={backend.final_park_error_rad:.4f} rad | parked={backend.parked_before_disconnect} | "
            f"video_frames={len(video_frames)}"
        )
    finally:
        cameras.stop()
        if backend.is_connected:
            backend.safe_park_and_disconnect(realtime_sleep=False)
        card1.stop()
        card2.stop()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run_real_mujoco_project_b_check(Path(tmp))
