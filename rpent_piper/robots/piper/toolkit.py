"""RPent Toolkit for Single-Arm AgileX PiPER (Project B: Harness VLA).

Exposes the exact official RPent tool set to the high-level planner & Flash Mode:
  - Perception (Card 2 SAM 3 + Wrist D405): `view_env_state`, `view_camera_meta`, `segment`, `back_project`
  - Analytic Motion (agx_arm_ros MoveIt 2 / MuJoCo IK): `move_to`, `stage_above`, `release`
  - Frozen VLA Primitive (Card 1 LeRobot pi05 + RTC): `pi0_pick`
  - Control flow: `finish`
"""
from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .handeye_3d import CameraIntrinsics, RigidTransform, back_project_pixel_to_base
from .memory_manager import RPentMemoryManager


@dataclass
class PiperToolkitConfig:
    vla_endpoint: str = "http://127.0.0.1:8000"   # Rented GPU Card 1 (LeRobot pi05 + RTC)
    sam3_endpoint: str = "http://127.0.0.1:8001"  # Rented GPU Card 2 (SAM 3 Grounding)
    memory_dir: Path = Path("./rpent_memory/piper")
    staging_z_offset_m: float = 0.14
    empty_grasp_threshold_m: float = 0.010


class PiperRPentToolkit:
    """Hardware-agnostic RPent Toolkit that runs identically on ROS 2 Jazzy PiPER AND MuJoCo PiPER."""

    def __init__(
        self,
        cfg: PiperToolkitConfig,
        intrinsics: CameraIntrinsics,
        t_ee_cam: RigidTransform,
        get_env_state_fn: Callable[[], Dict[str, Any]],
        move_to_xyz_fn: Callable[[Sequence[float], Optional[float]], Dict[str, Any]],
        set_gripper_fn: Callable[[float], Dict[str, Any]],
        vla_pick_fn: Callable[[str, float], Dict[str, Any]],
    ) -> None:
        self.cfg = cfg
        self.intrinsics = intrinsics
        self.t_ee_cam = t_ee_cam
        self._get_env_state_fn = get_env_state_fn
        self._move_to_xyz_fn = move_to_xyz_fn
        self._set_gripper_fn = set_gripper_fn
        self._vla_pick_fn = vla_pick_fn
        self.memory = RPentMemoryManager(cfg.memory_dir)
        # Bypass system HTTP proxies (Clash/Surge) when talking to local/SSH-tunneled GPU Card 2
        self._http_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        self._tools: Dict[str, Callable[..., Dict[str, Any]]] = {
            "view_env_state": self.view_env_state,
            "view_camera_meta": self.view_camera_meta,
            "segment": self.segment,
            "back_project": self.back_project,
            "move_to": self.move_to,
            "stage_above": self.stage_above,
            "pi0_pick": self.pi0_pick,
            "release": self.release,
            "finish": self.finish,
        }

    def list_tools(self) -> List[str]:
        return list(self._tools.keys())

    def execute_tool(self, tool_name: str, **kwargs: Any) -> Dict[str, Any]:
        if tool_name not in self._tools:
            raise KeyError(f"Unknown RPent PiPER tool: {tool_name}")
        return self._tools[tool_name](**kwargs)

    def view_env_state(self) -> Dict[str, Any]:
        return self._get_env_state_fn()

    def view_camera_meta(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "intrinsics": {
                "width": self.intrinsics.width,
                "height": self.intrinsics.height,
                "fx": self.intrinsics.fx,
                "fy": self.intrinsics.fy,
                "cx": self.intrinsics.cx,
                "cy": self.intrinsics.cy,
                "frame_id": self.intrinsics.frame_id,
            },
            "t_ee_cam": {
                "translation": list(self.t_ee_cam.translation),
                "quat_xyzw": list(self.t_ee_cam.quat_xyzw),
            },
        }

    def segment(self, prompt: str) -> Dict[str, Any]:
        """Call Rented GPU Card 2 (`--sam3-endpoint`) for open-vocabulary object segmentation."""
        state = self._get_env_state_fn()
        payload = {
            "prompt": prompt,
            "camera": "wrist",
            "scene_hint": state.get("sim_ground_truth", None),
        }
        req = urllib.request.Request(
            f"{self.cfg.sam3_endpoint.rstrip('/')}/segment",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._http_opener.open(req, timeout=5.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data

    def back_project(self, u: float, v: float, depth_m: float) -> Dict[str, Any]:
        """Lift 2D SAM 3 mask center + D405 depth into PiPER base frame via Eye-in-Hand extrinsics."""
        state = self._get_env_state_fn()
        ee = state["ee_pose"]  # [x, y, z, qx, qy, qz, qw]
        t_base_ee = RigidTransform(
            translation=(float(ee[0]), float(ee[1]), float(ee[2])),
            quat_xyzw=(float(ee[3]), float(ee[4]), float(ee[5]), float(ee[6])),
        )
        xyz = back_project_pixel_to_base(
            u=u,
            v=v,
            depth_m=depth_m,
            intrinsics=self.intrinsics,
            t_ee_cam=self.t_ee_cam,
            t_base_ee=t_base_ee,
        )
        return {"ok": True, "xyz_base": [xyz[0], xyz[1], xyz[2]]}

    def move_to(
        self,
        xyz: Sequence[float],
        z_offset_m: float = 0.0,
        gripper_m: Optional[float] = None,
    ) -> Dict[str, Any]:
        target = [float(xyz[0]), float(xyz[1]), float(xyz[2]) + float(z_offset_m)]
        return self._move_to_xyz_fn(target, gripper_m)

    def stage_above(
        self, xyz: Sequence[float], height_offset_m: Optional[float] = None
    ) -> Dict[str, Any]:
        dz = self.cfg.staging_z_offset_m if height_offset_m is None else float(height_offset_m)
        return self.move_to(xyz=xyz, z_offset_m=dz)

    def pi0_pick(self, prompt: str, max_seconds: float = 4.0) -> Dict[str, Any]:
        """Invoke frozen Project A LeRobot pi05 (Card 1) for short-burst local contact grasping."""
        res = self._vla_pick_fn(prompt, max_seconds)
        actual_g = float(res.get("final_gripper_m", 0.0))
        if actual_g <= self.cfg.empty_grasp_threshold_m:
            res["ok"] = False
            res["failure_mode"] = "empty_grasp"
        return res

    def release(self, open_width_m: float = 0.068) -> Dict[str, Any]:
        return self._set_gripper_fn(float(open_width_m))

    def finish(self, summary: str = "completed") -> Dict[str, Any]:
        return {"ok": True, "finished": True, "summary": summary}
