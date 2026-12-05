"""Eye-in-Hand 3D Back-Projection for Wrist-Mounted RealSense D405 on Single-Arm PiPER.

直接兼容你本机 `/Users/goldfish/piper_testdata/piper_vla_v2_test/depth/calibration/*.json`
导出的真实 ROS 2 CameraInfo + `/tf_static` 格式：
  - 内参 K: fx=392.0089, fy=391.3246, cx=321.5117, cy=233.2260 (640x480)
  - 坐标链: P_base = T_base^ee(q) · T_ee^cam · P_cam
纯 Python 数学实现（零 numpy 强依赖，在 Mac 与 Linux 均可精确运行并可单元测试验证 < 0.01mm 精度）。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


@dataclass
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    frame_id: str = "wrist_color_optical_frame"


@dataclass
class RigidTransform:
    """3D rigid transform (translation [x, y, z] in meters, quaternion [qx, qy, qz, qw] ROS scalar-last)."""

    translation: Tuple[float, float, float]
    quat_xyzw: Tuple[float, float, float, float]

    def rotation_matrix(self) -> List[List[float]]:
        qx, qy, qz, qw = self.quat_xyzw
        norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
        if norm < 1e-12:
            return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm
        return [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ]

    def apply(self, pt: Sequence[float]) -> Tuple[float, float, float]:
        R = self.rotation_matrix()
        tx, ty, tz = self.translation
        x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
        return (
            R[0][0] * x + R[0][1] * y + R[0][2] * z + tx,
            R[1][0] * x + R[1][1] * y + R[1][2] * z + ty,
            R[2][0] * x + R[2][1] * y + R[2][2] * z + tz,
        )

    def compose(self, other: "RigidTransform") -> "RigidTransform":
        """Compute self * other."""
        t = self.apply(other.translation)
        x1, y1, z1, w1 = self.quat_xyzw
        x2, y2, z2, w2 = other.quat_xyzw
        q = (
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        )
        return RigidTransform(translation=t, quat_xyzw=q)


def load_d405_calibration(calib_json_path: str | Path) -> Tuple[CameraIntrinsics, RigidTransform]:
    """Load real D405 wrist intrinsics + wrist_link->wrist_color_optical_frame extrinsics from Linux calibration JSON."""
    data: Dict[str, Any] = json.loads(Path(calib_json_path).read_text(encoding="utf-8"))
    wrist = data["cameras"]["wrist_rgb"]
    k = wrist["k"]
    intr = CameraIntrinsics(
        width=int(wrist["width"]),
        height=int(wrist["height"]),
        fx=float(k[0]),
        fy=float(k[4]),
        cx=float(k[2]),
        cy=float(k[5]),
        frame_id=str(wrist.get("header", {}).get("frame_id", "wrist_color_optical_frame")),
    )

    # Compose static chain wrist_link -> wrist_color_frame -> wrist_color_optical_frame if present
    tf_list = data.get("transforms", {}).get("/tf_static", {}).get("transforms", [])
    by_parent = {}
    for item in tf_list:
        parent = item.get("header", {}).get("frame_id", "")
        child = item.get("child_frame_id", "")
        tr = item["transform"]["translation"]
        ro = item["transform"]["rotation"]
        by_parent[parent] = (
            child,
            RigidTransform(
                translation=(float(tr["x"]), float(tr["y"]), float(tr["z"])),
                quat_xyzw=(float(ro["x"]), float(ro["y"]), float(ro["z"]), float(ro["w"])),
            ),
        )

    ext = RigidTransform((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
    cur = "wrist_link"
    visited = set()
    while cur in by_parent and cur not in visited:
        visited.add(cur)
        nxt, step_tf = by_parent[cur]
        ext = ext.compose(step_tf)
        cur = nxt

    return intr, ext


def back_project_pixel_to_base(
    u: float,
    v: float,
    depth_m: float,
    intrinsics: CameraIntrinsics,
    t_ee_cam: RigidTransform,
    t_base_ee: RigidTransform,
) -> Tuple[float, float, float]:
    """Project a 2D pixel (u, v) + metric depth (m) from wrist optical frame into robot base frame.

    Optical frame convention (ROS / RealSense standard):
      +X right, +Y down, +Z forward (optical axis).
    """
    if depth_m <= 0.01 or depth_m > 3.0:
        raise ValueError(f"Invalid D405 metric depth: {depth_m:.4f} m (expected within 0.07..0.50 m optimal range)")
    x_cam = (float(u) - intrinsics.cx) * float(depth_m) / intrinsics.fx
    y_cam = (float(v) - intrinsics.cy) * float(depth_m) / intrinsics.fy
    z_cam = float(depth_m)

    p_ee = t_ee_cam.apply((x_cam, y_cam, z_cam))
    return t_base_ee.apply(p_ee)
