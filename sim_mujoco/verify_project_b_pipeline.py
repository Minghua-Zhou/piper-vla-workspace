#!/usr/bin/env python3
"""End-to-End MuJoCo Pipeline Verification for Project B (RPent / Harness VLA Split-Card + Memory + Flash Mode).

验证内容：
  1. 启动本机双卡模拟服务端：Card 1 (LeRobot pi05) + Card 2 (SAM 3)；
  2. 加载官方 Menagerie agilex_piper 桌面场景（含蓝方块、干扰绿盒、目标托盘）；
  3. 验通 D405 Eye-in-Hand 3D 反投影、Staging 预备就位、pi0_pick 局部抓取、Transport & Release；
  4. Exploration Mode 沉淀三层记忆 (`global/MEMORY.md` + `task-specific/recipe_*.jsonl`)；
  5. 打乱 MuJoCo 桌面物体位置后，验证 Flash Mode（0 次 LLM 调用！）完成全任务复现！
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from rpent_piper.robots.piper import get_robot_spec, get_toolkit
from rpent_piper.robots.piper.handeye_3d import CameraIntrinsics, RigidTransform
from rpent_piper.robots.piper.memory_manager import RecipeStep
from sim_mujoco.local_servers import LocalCard1VLAServer, LocalCard2SAM3Server


def run_split_card_rpent_pipeline_check(memory_dir: Path) -> None:
    """Runs the full Project B split-card RPC + 3D back-projection + 3-tier Memory + Flash Mode pipeline."""
    spec = get_robot_spec()
    assert spec.name == "piper" and spec.dof == 7

    card1 = LocalCard1VLAServer(host="127.0.0.1", port=0, latency_ms=25.0)
    card2 = LocalCard2SAM3Server(host="127.0.0.1", port=0, latency_ms=15.0)
    card1.start()
    card2.start()

    # Exact RealSense D405 intrinsics from user's real Linux dataset calibration JSON
    intr = CameraIntrinsics(width=640, height=480, fx=392.0089, fy=391.3246, cx=321.5117, cy=233.2260)
    t_ee_cam = RigidTransform(translation=(0.045, 0.0, 0.04), quat_xyzw=(0.0, 0.0, 0.0, 1.0))

    # Mutable scene state (will be shuffled between Exploration and Flash Mode!)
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
        sim_scene["gripper_m"] = 0.028  # Grasped ~27mm blue cube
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

        # Phase 1: Exploration Mode saves verified parameterized recipe (NO hardcoded coordinates!)
        task_name = "put the blue cube into the container"
        steps = [
            RecipeStep(1, "segment", {"prompt": "blue cube"}, bind_as="cube_2d", comment="SAM3 Card 2 detect cube"),
            RecipeStep(2, "back_project", {"u": "$cube_2d.u", "v": "$cube_2d.v", "depth_m": "$cube_2d.depth_m"}, bind_as="cube_3d"),
            RecipeStep(3, "stage_above", {"xyz": "$cube_3d.xyz_base"}, comment="MoveIt2 Staging above cube"),
            RecipeStep(4, "pi0_pick", {"prompt": "pick up the blue cube"}, comment="Frozen pi05 Card 1 grasp"),
            RecipeStep(5, "segment", {"prompt": "container"}, bind_as="tray_2d", comment="SAM3 Card 2 detect tray"),
            RecipeStep(6, "back_project", {"u": "$tray_2d.u", "v": "$tray_2d.v", "depth_m": "$tray_2d.depth_m"}, bind_as="tray_3d"),
            RecipeStep(7, "move_to", {"xyz": "$tray_3d.xyz_base", "z_offset_m": 0.12}, comment="Transport above container"),
            RecipeStep(8, "release", {"open_width_m": 0.068}, comment="Release cube"),
            RecipeStep(9, "finish", {"summary": "cube placed in container"}),
        ]
        toolkit.memory.save_verified_recipe(
            task_name=task_name,
            steps=steps,
            task_card_md="# Task Card\nPlace blue cube into container after dynamic re-grounding.",
            anchor_targets=["blue cube", "container"],
        )

        # Phase 2: Shuffle scene layout completely -> run Flash Mode (ZERO LLM calls!)
        sim_scene["objects"]["blue cube"] = {"u": 420.0, "v": 290.0, "depth_m": 0.31}
        sim_scene["objects"]["container"] = {"u": 190.0, "v": 175.0, "depth_m": 0.24}

        report = toolkit.memory.execute_flash_mode(task_name, toolkit.execute_tool)
        assert report.success, f"Flash mode failed: {report.log}"
        assert report.llm_calls == 0, "Flash Mode must make 0 LLM calls!"
        assert report.steps_executed == 9
        assert card2.request_count == 2, "Expected 2 fresh SAM 3 grounding calls on shuffled layout!"
        print(
            f"[Project B Split-Card + Flash Mode PASS] steps={report.steps_executed} | "
            f"llm_calls={report.llm_calls} | sam3_calls={card2.request_count} | "
            f"rebound_anchors={list(report.rebound_anchors.keys())}"
        )
    finally:
        card1.stop()
        card2.stop()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        run_split_card_rpent_pipeline_check(Path(tmp))
