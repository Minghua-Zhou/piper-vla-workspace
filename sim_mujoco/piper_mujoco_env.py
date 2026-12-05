"""MuJoCo Simulation Backend & Dual-Camera Rig using Official Google DeepMind Menagerie AgileX PiPER.

严格遵循 mujoco-python 与 mujoco-rendering 规范：
  - 基于官方 `third_party/mujoco_menagerie/agilex_piper/piper.xml` 用 `MjSpec` 动态装配桌面场景
    （蓝色待抓方块 + 目标容器 + 干扰物绿盒 + 外部 C960 相机 + 腕部 D405 RGB-D 相机）；
  - 全程使用 MuJoCo 3.x 具名访问 (`data.joint('...').qpos`, `data.body('...').xpos`, `data.actuator('...').ctrl`)，
    绝不使用 `mj_name2id` 或裸下标硬编码；
  - `mujoco.Renderer` 在 `with` 上下文管理器中统一生命周期，渲染帧全部 `.copy()` 防缓冲区复用覆盖；
  - 仅用于验证项目 A（异步 RTC + 安全限速 + 空抓恢复）与项目 B（手眼反投影 + Staging + 记忆）的软件 Pipeline。
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from client_piper.cameras import CameraRig, DualCameraFrame
from client_piper.config import CameraSpec, RobotConfig, SafetyConfig
from client_piper.piper_backend import PiperBackend, RobotState

ARM_JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
GRIPPER_JOINT_NAMES = ["joint7", "joint8"]  # Menagerie agilex_piper parallel finger joints


def build_piper_tabletop_spec(
    menagerie_piper_xml: str | Path = "third_party/mujoco_menagerie/agilex_piper/piper.xml",
    cube_pos: Tuple[float, float, float] = (0.28, 0.02, 0.02),
    container_pos: Tuple[float, float, float] = (0.26, -0.18, 0.025),
    distractor_pos: Tuple[float, float, float] = (0.24, 0.12, 0.025),
) -> Any:
    """Compose official Menagerie AgileX PiPER arm onto a tabletop scene with dual cameras via MjSpec."""
    import mujoco  # type: ignore

    xml_path = Path(menagerie_piper_xml)
    if not xml_path.exists():
        raise FileNotFoundError(
            f"Official Menagerie PiPER MJCF not found at {xml_path}.\n"
            "Run `bash scripts/setup_mac_dev.sh` once network is available to sparse-clone "
            "`google-deepmind/mujoco_menagerie/agilex_piper`."
        )

    spec = mujoco.MjSpec.from_file(str(xml_path))
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.timestep = 0.002

    # Ensure single consolidated visual offscreen framebuffer >= 640x480
    spec.visual.global_.offwidth = max(640, spec.visual.global_.offwidth)
    spec.visual.global_.offheight = max(480, spec.visual.global_.offheight)

    # Tabletop surface
    table = spec.worldbody.add_body(name="table", pos=[0.30, 0.0, -0.02])
    table.add_geom(
        name="table_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.45, 0.45, 0.02],
        rgba=[0.86, 0.88, 0.90, 1.0],
        friction=[0.9, 0.005, 0.0001],
    )

    # Blue cube (~27mm matching user's real dataset min gripper width 27.2mm!)
    cube = spec.worldbody.add_body(name="blue_cube", pos=list(cube_pos))
    cube.add_freejoint(name="blue_cube_joint")
    cube.add_geom(
        name="blue_cube_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.014, 0.014, 0.014],
        mass=0.04,
        rgba=[0.12, 0.42, 0.88, 1.0],
        friction=[1.2, 0.01, 0.001],
    )

    # Distractor green box (for Project B occlusion/distractor tests)
    dist = spec.worldbody.add_body(name="green_box", pos=list(distractor_pos))
    dist.add_freejoint(name="green_box_joint")
    dist.add_geom(
        name="green_box_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.020, 0.020, 0.025],
        mass=0.06,
        rgba=[0.16, 0.72, 0.34, 1.0],
        friction=[1.0, 0.01, 0.001],
    )

    # Target container tray
    tray = spec.worldbody.add_body(name="container", pos=list(container_pos))
    tray.add_geom(
        name="container_base",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.065, 0.065, 0.005],
        rgba=[0.88, 0.52, 0.16, 1.0],
    )

    # Global exterior camera (matching eMeet C960)
    spec.worldbody.add_camera(
        name="global_cam",
        pos=[0.65, -0.40, 0.52],
        xyaxes=[0.55, 0.83, 0.0, -0.45, 0.30, 0.84],
        fovy=52.0,
    )

    # Wrist Eye-in-Hand RGB-D camera (matching RealSense D405 vertical FOV ~63 deg for fy=391, H=480)
    wrist_body = spec.body("link6")
    if wrist_body is not None:
        wrist_body.add_camera(
            name="wrist_cam",
            pos=[0.045, 0.0, 0.04],
            xyaxes=[0.0, -1.0, 0.0, 1.0, 0.0, 0.0],
            fovy=63.0,
        )
        wrist_body.add_site(name="tcp_site", pos=[0.0, 0.0, 0.135], size=[0.008])

    return spec


class MuJoCoPiperBackend(PiperBackend):
    """Real MuJoCo physics backend implementing the exact same PiperBackend contract as Linux ROS2/pyAgxArm."""

    def __init__(
        self,
        model: Any,
        data: Any,
        robot_cfg: RobotConfig,
        safety_cfg: SafetyConfig,
        max_speed_rad_s: Optional[float] = None,
    ) -> None:
        super().__init__(robot_cfg, safety_cfg, max_speed_rad_s)
        self.model = model
        self.data = data
        self.substeps = max(1, int(round((1.0 / robot_cfg.control_hz) / model.opt.timestep)))
        self.peak_joint_speed_rad_s = 0.0
        self.parked_before_disconnect = False

    def connect(self) -> None:
        import mujoco  # type: ignore

        for name, val in zip(ARM_JOINT_NAMES, self.robot_cfg.park_pose_rad):
            self.data.joint(name).qpos[:] = val
            self.data.actuator(name).ctrl[:] = val
        half_g = self.robot_cfg.gripper_max_m / 2.0
        for gname in GRIPPER_JOINT_NAMES:
            if self._has_joint(gname):
                self.data.joint(gname).qpos[:] = half_g if gname == "joint7" else -half_g
        if self._has_actuator("gripper"):
            self.data.actuator("gripper").ctrl[:] = half_g
        mujoco.mj_forward(self.model, self.data)
        self._connected = True

    def _has_joint(self, name: str) -> bool:
        try:
            _ = self.data.joint(name)
            return True
        except KeyError:
            return False

    def _has_actuator(self, name: str) -> bool:
        try:
            _ = self.data.actuator(name)
            return True
        except KeyError:
            return False

    def read_state(self) -> RobotState:
        joints = [float(self.data.joint(n).qpos[0]) for n in ARM_JOINT_NAMES]
        if self._has_joint("joint7") and self._has_joint("joint8"):
            g_width = abs(float(self.data.joint("joint7").qpos[0])) + abs(
                float(self.data.joint("joint8").qpos[0])
            )
        else:
            g_width = self._last_cmd_gripper
        return RobotState(joints_rad=joints, gripper_m=g_width, timestamp_s=time.monotonic())

    def read_tcp_pose_xyzw(self) -> List[float]:
        """Return [x, y, z, qx, qy, qz, qw] (ROS scalar-last convention, swizzled from MuJoCo wxyz)."""
        import mujoco  # type: ignore
        import numpy as np  # type: ignore

        pos = self.data.site("tcp_site").xpos.copy()
        mat9 = self.data.site("tcp_site").xmat.copy()
        quat_wxyz = np.zeros(4)
        mujoco.mju_mat2Quat(quat_wxyz, mat9)
        quat_xyzw = quat_wxyz[[1, 2, 3, 0]]
        return [float(x) for x in pos] + [float(q) for q in quat_xyzw]

    def _write_hardware(
        self, joints_rad: Sequence[float], gripper_m: float, gripper_force: float
    ) -> None:
        del gripper_force
        import mujoco  # type: ignore

        for name, val in zip(ARM_JOINT_NAMES, joints_rad):
            self.data.actuator(name).ctrl[:] = float(val)
        if self._has_actuator("gripper"):
            self.data.actuator("gripper").ctrl[:] = float(gripper_m) / 2.0

        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
            inst_vel = max(abs(float(self.data.joint(n).qvel[0])) for n in ARM_JOINT_NAMES)
            self.peak_joint_speed_rad_s = max(self.peak_joint_speed_rad_s, inst_vel)

    def _disconnect_hardware(self) -> None:
        cur = [float(self.data.joint(n).qpos[0]) for n in ARM_JOINT_NAMES]
        err = max(abs(a - b) for a, b in zip(cur, self.robot_cfg.park_pose_rad))
        self.parked_before_disconnect = err < 0.04


class MuJoCoDualCameraRig(CameraRig):
    """Offscreen MuJoCo Renderer mimicking eMeet C960 (RGB) + RealSense D405 (RGB + metric Depth)."""

    def __init__(
        self,
        model: Any,
        data: Any,
        exterior_cfg: CameraSpec,
        wrist_cfg: CameraSpec,
    ) -> None:
        self.model = model
        self.data = data
        self.exterior_cfg = exterior_cfg
        self.wrist_cfg = wrist_cfg
        self._renderer: Any = None

    def start(self) -> None:
        import mujoco  # type: ignore

        self._renderer = mujoco.Renderer(
            self.model,
            height=self.wrist_cfg.height,
            width=self.wrist_cfg.width,
        )

    def capture(self) -> DualCameraFrame:
        if self._renderer is None:
            raise RuntimeError("MuJoCoDualCameraRig must be started before capture().")

        self._renderer.disable_depth_rendering()
        self._renderer.update_scene(self.data, camera="global_cam")
        ext_rgb = self._renderer.render().copy()

        self._renderer.update_scene(self.data, camera="wrist_cam")
        wrist_rgb = self._renderer.render().copy()

        wrist_depth = None
        if self.wrist_cfg.enable_depth:
            self._renderer.enable_depth_rendering()
            self._renderer.update_scene(self.data, camera="wrist_cam")
            wrist_depth = self._renderer.render().copy()
            self._renderer.disable_depth_rendering()

        return DualCameraFrame(
            exterior_rgb=ext_rgb,
            wrist_rgb=wrist_rgb,
            wrist_depth_m=wrist_depth,
            timestamp_s=time.monotonic(),
        )

    def stop(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
