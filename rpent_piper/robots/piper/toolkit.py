"""RPent Toolkit for Single-Arm AgileX PiPER (Project B: Harness VLA).

Exposes the complete RPent tool set to the high-level planner & 0-LLM Flash Mode:
  - Perception (Card 2 SAM 3 + Wrist D405): `view_env_state`, `view_camera_meta`, `segment`, `back_project`
  - Analytic Motion (PiPER IK / MoveIt 2): `move_to`, `stage_above`, `push_aside`, `release`
  - Frozen VLA Primitive (Card 1 LeRobot pi05 + RTC): `pi0_pick`
  - Control flow: `finish`
"""
from __future__ import annotations

import base64
import io
import json
import math
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from .handeye_3d import (
    CameraIntrinsics,
    D405CalibrationBundle,
    RigidTransform,
    back_project_pixel_to_base,
)
from .memory_manager import RPentMemoryManager


@dataclass
class PiperToolkitConfig:
    vla_endpoint: str = "http://127.0.0.1:8000"   # Rented GPU Card 1 (LeRobot pi05 + RTC)
    sam3_endpoint: str = "http://127.0.0.1:8001"  # Rented GPU Card 2 (Meta SAM 3 Grounding)
    memory_dir: Path = Path("./rpent_memory/piper")
    staging_z_offset_m: float = 0.14
    empty_grasp_threshold_m: float = 0.010
    min_safe_z_m: float = 0.015                   # Hard tabletop safety floor for analytic moves/pushes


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
        calib_bundle: Optional[D405CalibrationBundle] = None,
    ) -> None:
        self.cfg = cfg
        self.intrinsics = intrinsics
        self.t_ee_cam = t_ee_cam
        self.calib_bundle = calib_bundle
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
            "push_aside": self.push_aside,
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
            "depth_aligned_to_rgb": (
                self.calib_bundle.depth_aligned_to_rgb if self.calib_bundle is not None else True
            ),
        }

    def segment(self, prompt: str) -> Dict[str, Any]:
        """Call Rented GPU Card 2 (`--sam3-endpoint`) for open-vocabulary object segmentation."""
        state = self._get_env_state_fn()
        payload: Dict[str, Any] = {
            "prompt": prompt,
            "camera": "wrist",
            "scene_hint": state.get("sim_ground_truth", None),
        }
        if state.get("wrist_rgb_png_b64"):
            payload["image_png_b64"] = str(state["wrist_rgb_png_b64"])
        elif state.get("wrist_rgb") is not None:
            encoded = _encode_rgb_png_b64(state["wrist_rgb"])
            if encoded is not None:
                payload["image_png_b64"] = encoded

        req = urllib.request.Request(
            f"{self.cfg.sam3_endpoint.rstrip('/')}/segment",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._http_opener.open(req, timeout=8.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        # Sample robust D405 metric depth when server returns 2D anchor/interior points without depth_m
        if data.get("ok") and "depth_m" not in data and state.get("wrist_depth_m") is not None:
            pts = data.get("sample_points") or [[float(data["u"]), float(data["v"])]]
            sampled = _sample_robust_depth_m(
                depth_map=state["wrist_depth_m"],
                rgb_points=pts,
                calib_bundle=self.calib_bundle,
            )
            if sampled is not None:
                data["depth_m"] = sampled
            else:
                data["ok"] = False
                data["error"] = "no_valid_d405_depth_at_mask"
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
        target_z = max(self.cfg.min_safe_z_m, float(xyz[2]) + float(z_offset_m))
        target = [float(xyz[0]), float(xyz[1]), target_z]
        return self._move_to_xyz_fn(target, gripper_m)

    def stage_above(
        self, xyz: Sequence[float], height_offset_m: Optional[float] = None
    ) -> Dict[str, Any]:
        dz = self.cfg.staging_z_offset_m if height_offset_m is None else float(height_offset_m)
        return self.move_to(xyz=xyz, z_offset_m=dz)

    def push_aside(
        self,
        xyz: Sequence[float],
        direction_xy: Sequence[float] = (0.0, 1.0),
        distance_m: float = 0.12,
        approach_offset_m: float = 0.055,
        push_z_offset_m: float = 0.012,
        clearance_z_m: float = 0.14,
        sweep_waypoints: int = 3,
    ) -> Dict[str, Any]:
        """Analytic obstacle-clearing primitive (e.g., push blocking red pencil case clear of target cube).

        Safe 5-stage motion strictly clamped above `min_safe_z_m`:
          1. Close gripper (`0.005 m`) into a clean rigid pusher blade;
          2. Move to safe hover above push start (`start_xy, clearance_z`);
          3. Descend vertically to contact height (`start_xy, push_z`);
          4. Sweep laterally through bounded intermediate waypoints to (`end_xy, push_z`);
          5. Retract straight upward to (`end_xy, clearance_z`) and reopen gripper (`0.068 m`).
        """
        dx = float(direction_xy[0])
        dy = float(direction_xy[1])
        norm = math.hypot(dx, dy)
        if norm < 1e-6:
            raise ValueError("direction_xy must be a non-zero 2D vector.")
        ux, uy = dx / norm, dy / norm

        dist = max(0.04, min(0.22, float(distance_m)))
        approach = max(0.03, min(0.12, float(approach_offset_m)))
        ox, oy, oz = float(xyz[0]), float(xyz[1]), float(xyz[2])

        push_z = max(self.cfg.min_safe_z_m, oz + float(push_z_offset_m))
        hover_z = max(push_z + 0.08, oz + float(clearance_z_m))

        start_x = ox - ux * approach
        start_y = oy - uy * approach
        end_x = ox + ux * dist
        end_y = oy + uy * dist

        closed_blade_m = 0.005
        self._set_gripper_fn(closed_blade_m)

        # 1. Hover above approach point
        r1 = self._move_to_xyz_fn([start_x, start_y, hover_z], closed_blade_m)
        if isinstance(r1, dict) and r1.get("ok") is False:
            return {"ok": False, "stage": "hover_start", "detail": r1}

        # 2. Descend vertically to push height
        r2 = self._move_to_xyz_fn([start_x, start_y, push_z], closed_blade_m)
        if isinstance(r2, dict) and r2.get("ok") is False:
            return {"ok": False, "stage": "descend", "detail": r2}

        # 3. Linear lateral sweep across bounded intermediate waypoints
        n_steps = max(1, int(sweep_waypoints))
        last_res: Dict[str, Any] = r2
        for k in range(1, n_steps + 1):
            alpha = k / n_steps
            wx = start_x + alpha * (end_x - start_x)
            wy = start_y + alpha * (end_y - start_y)
            last_res = self._move_to_xyz_fn([wx, wy, push_z], closed_blade_m)
            if isinstance(last_res, dict) and last_res.get("ok") is False:
                # Retreat straight up on any error before aborting
                self._move_to_xyz_fn([wx, wy, hover_z], 0.068)
                return {"ok": False, "stage": f"sweep_{k}", "detail": last_res}

        # 4. Lift straight up & reopen gripper ready for next staging/grasp
        r_retreat = self._move_to_xyz_fn([end_x, end_y, hover_z], 0.068)
        self._set_gripper_fn(0.068)
        return {
            "ok": True,
            "start_xyz": [round(start_x, 4), round(start_y, 4), round(push_z, 4)],
            "end_xyz": [round(end_x, 4), round(end_y, 4), round(push_z, 4)],
            "direction_xy": [round(ux, 4), round(uy, 4)],
            "distance_m": round(dist, 4),
            "retreat": r_retreat,
        }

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


def _encode_rgb_png_b64(img: Any) -> Optional[str]:
    """Encode an HxWx3 uint8 RGB array as a base64 PNG string for GPU Card 2 SAM 3 server."""
    if not hasattr(img, "shape"):
        return None
    try:
        from PIL import Image  # type: ignore

        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


def _sample_median_depth_m(
    depth_map: Any, u: float, v: float, window_radius: int = 3
) -> Optional[float]:
    """Sample robust median depth (meters) around pixel (u, v), ignoring zero/invalid D405 pixels."""
    if not hasattr(depth_map, "shape") or len(depth_map.shape) != 2:
        return None
    try:
        import numpy as np  # type: ignore

        h, w = depth_map.shape
        cx = max(0, min(w - 1, int(round(u))))
        cy = max(0, min(h - 1, int(round(v))))
        y0, y1 = max(0, cy - window_radius), min(h, cy + window_radius + 1)
        x0, x1 = max(0, cx - window_radius), min(w, cx + window_radius + 1)
        patch = np.asarray(depth_map[y0:y1, x0:x1], dtype=np.float32)
        valid = patch[(patch > 0.05) & (patch < 2.0) & np.isfinite(patch)]
        if valid.size == 0:
            return None
        return float(np.median(valid))
    except Exception:
        return None


def _sample_robust_depth_m(
    depth_map: Any,
    rgb_points: Sequence[Sequence[float]],
    calib_bundle: Optional[D405CalibrationBundle] = None,
) -> Optional[float]:
    """Sample median depth across multiple eroded interior mask pixels with RGB->Depth unaligned mapping."""
    samples: List[float] = []
    for pt in rgb_points:
        u_rgb, v_rgb = float(pt[0]), float(pt[1])
        if calib_bundle is not None and not calib_bundle.depth_aligned_to_rgb:
            u_d, v_d = calib_bundle.map_rgb_pixel_to_depth_pixel(u_rgb, v_rgb, approx_depth_m=0.25)
        else:
            u_d, v_d = u_rgb, v_rgb
        d = _sample_median_depth_m(depth_map, u_d, v_d, window_radius=3)
        if d is not None:
            samples.append(d)
    if not samples:
        return None
    samples.sort()
    return samples[len(samples) // 2]
