"""MuJoCo Simulation Backend, Jacobian IK & Dual-Camera Rig using Official Menagerie AgileX PiPER.

严格遵循 mujoco-python 与 mujoco-rendering 规范：
  - 基于官方 `third_party/mujoco_menagerie/agilex_piper/piper.xml` 用 `MjSpec` 动态装配桌面场景
    （蓝色方块 + 绿色干扰盒 + 橙色容器 + 外部 C960 相机 + 腕部 D405 RGB-D 相机 + 工作室光照）；
  - 全程使用 MuJoCo 3.x 具名访问 (`data.joint('...').qpos`, `data.body('...').xpos`, `data.cam('...').xpos`)，
    绝不使用 `mj_name2id` 或裸下标；
  - 仅用于在 Mac 上验证项目 A & 项目 B 的软件 Pipeline（非评估模型泛化性能）。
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
GRIPPER_JOINT_NAMES = ["joint7", "joint8"]


def build_piper_tabletop_spec(
    menagerie_piper_xml: str | Path = "third_party/mujoco_menagerie/agilex_piper/piper.xml",
    cube_pos: Tuple[float, float, float] = (0.30, 0.04, 0.015),
    container_pos: Tuple[float, float, float] = (0.28, -0.18, 0.006),
    distractor_pos: Tuple[float, float, float] = (0.25, 0.15, 0.025),
    pencil_case_pos: Tuple[float, float, float] = (0.26, 0.01, 0.018),
) -> Any:
    """Compose official Menagerie AgileX PiPER arm onto a well-lit tabletop scene with dual cameras."""
    import mujoco  # type: ignore

    xml_path = Path(menagerie_piper_xml)
    if not xml_path.exists():
        raise FileNotFoundError(
            f"Official Menagerie PiPER MJCF not found at {xml_path}.\n"
            "Run `bash scripts/setup_mac_dev.sh` to sparse-clone `google-deepmind/mujoco_menagerie/agilex_piper`."
        )

    spec = mujoco.MjSpec.from_file(str(xml_path))
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.timestep = 0.002

    # Consolidated visual settings (single global visual block)
    spec.visual.global_.offwidth = max(640, spec.visual.global_.offwidth)
    spec.visual.global_.offheight = max(480, spec.visual.global_.offheight)
    spec.visual.headlight.ambient[:] = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse[:] = [0.65, 0.65, 0.65]

    # Overhead studio light
    spec.worldbody.add_light(
        name="top_light",
        pos=[0.35, -0.15, 1.35],
        dir=[-0.1, 0.05, -1.0],
        diffuse=[0.85, 0.85, 0.85],
    )

    # Tabletop surface (top at z = 0.0)
    table = spec.worldbody.add_body(name="table", pos=[0.25, 0.0, -0.02])
    table.add_geom(
        name="table_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.55, 0.55, 0.02],
        rgba=[0.90, 0.91, 0.93, 1.0],
        friction=[0.9, 0.005, 0.0001],
    )

    # Blue cube (~28mm matching real dataset cube ~27.2mm)
    cube = spec.worldbody.add_body(name="blue_cube", pos=list(cube_pos))
    cube.add_freejoint(name="blue_cube_joint")
    cube.add_geom(
        name="blue_cube_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.014, 0.014, 0.014],
        mass=0.04,
        rgba=[0.12, 0.44, 0.90, 1.0],
        friction=[1.2, 0.01, 0.001],
    )

    # Distractor green box
    dist = spec.worldbody.add_body(name="green_box", pos=list(distractor_pos))
    dist.add_freejoint(name="green_box_joint")
    dist.add_geom(
        name="green_box_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.020, 0.020, 0.025],
        mass=0.06,
        rgba=[0.18, 0.72, 0.36, 1.0],
        friction=[1.0, 0.01, 0.001],
    )

    # Blocking red pencil case obstacle (for Project B `push_aside` obstacle clearing)
    pcase = spec.worldbody.add_body(name="red_pencil_case", pos=list(pencil_case_pos))
    pcase.add_freejoint(name="red_pencil_case_joint")
    pcase.add_geom(
        name="red_pencil_case_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.022, 0.055, 0.016],
        mass=0.05,
        rgba=[0.84, 0.16, 0.14, 1.0],
        friction=[0.5, 0.005, 0.0001],
    )

    # Target orange container tray
    tray = spec.worldbody.add_body(name="container", pos=list(container_pos))
    tray.add_geom(
        name="container_base",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.065, 0.065, 0.006],
        rgba=[0.90, 0.52, 0.16, 1.0],
    )

    # Exterior global camera (eMeet C960 view)
    spec.worldbody.add_camera(
        name="global_cam",
        pos=[0.78, -0.45, 0.56],
        xyaxes=[0.55, 0.83, 0.0, -0.45, 0.30, 0.84],
        fovy=48.0,
    )

    # Wrist Eye-in-Hand RGB-D camera (RealSense D405 mounted on top bracket of link6 looking forward/down toward fingertips & workspace)
    wrist_body = spec.body("link6")
    if wrist_body is not None:
        # In link6 frame: -X is world-up, +Y is robot-left, +Z points along gripper fingers.
        # Mount above gripper housing (x = -0.072m) pitched 32 deg toward +X so both fingertips and tabletop objects are unobstructed.
        wrist_body.add_camera(
            name="wrist_cam",
            pos=[-0.072, 0.0, 0.052],
            xyaxes=[0.0, -1.0, 0.0, -0.848, 0.0, 0.530],
            fovy=68.0,
        )
        wrist_body.add_site(name="tcp_site", pos=[0.0, 0.0, 0.135], size=[0.008], rgba=[1.0, 0.2, 0.2, 0.8])

    return spec


class MuJoCoPiperBackend(PiperBackend):
    """Real MuJoCo physics backend wrapping Menagerie agilex_piper."""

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
        self.final_park_error_rad = 0.0

    def connect(self) -> None:
        import mujoco  # type: ignore

        for name, val in zip(ARM_JOINT_NAMES, self.robot_cfg.park_pose_rad):
            self.data.joint(name).qpos[:] = val
            self.data.actuator(name).ctrl[:] = val
        half_g = self.robot_cfg.gripper_max_m / 2.0
        self.data.joint("joint7").qpos[:] = half_g
        self.data.joint("joint8").qpos[:] = -half_g
        self.data.actuator("gripper").ctrl[:] = half_g
        mujoco.mj_forward(self.model, self.data)
        self._connected = True

    def read_state(self) -> RobotState:
        joints = [float(self.data.joint(n).qpos[0]) for n in ARM_JOINT_NAMES]
        g_width = abs(float(self.data.joint("joint7").qpos[0])) + abs(
            float(self.data.joint("joint8").qpos[0])
        )
        return RobotState(joints_rad=joints, gripper_m=g_width, timestamp_s=time.monotonic())

    def read_tcp_pose_xyzw(self) -> List[float]:
        import mujoco  # type: ignore
        import numpy as np  # type: ignore

        pos = self.data.site("tcp_site").xpos.copy()
        mat9 = self.data.site("tcp_site").xmat.copy()
        quat_wxyz = np.zeros(4)
        mujoco.mju_mat2Quat(quat_wxyz, mat9)
        quat_xyzw = quat_wxyz[[1, 2, 3, 0]]
        return [float(x) for x in pos] + [float(q) for q in quat_xyzw]

    def solve_ik_to_xyz(
        self, target_xyz: Sequence[float], max_iters: int = 80, tol_m: float = 0.005
    ) -> List[float]:
        """Damped least-squares Jacobian IK on Menagerie agilex_piper targeting `tcp_site`."""
        import mujoco  # type: ignore
        import numpy as np  # type: ignore

        # Solve on an isolated copy of MjData so live simulation state is untouched!
        ik_data = mujoco.MjData(self.model)
        ik_data.qpos[:] = self.data.qpos.copy()
        mujoco.mj_forward(self.model, ik_data)

        site_id = self.model.site("tcp_site").id
        dof_ids = [int(self.model.joint(n).dofadr[0]) for n in ARM_JOINT_NAMES]
        target = np.asarray(target_xyz, dtype=np.float64)
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        lam = 1e-2

        for _ in range(max_iters):
            cur_pos = ik_data.site("tcp_site").xpos.copy()
            err = target - cur_pos
            if float(np.linalg.norm(err)) < tol_m:
                break
            mujoco.mj_jacSite(self.model, ik_data, jacp, None, site_id)
            J = jacp[:, dof_ids]
            # Damped pseudoinverse: dq = J^T (J J^T + lam I)^-1 err
            dq = J.T @ np.linalg.solve(J @ J.T + lam * np.eye(3), err)
            dq = np.clip(dq, -0.15, 0.15)
            for idx, name in enumerate(ARM_JOINT_NAMES):
                q_new = float(ik_data.joint(name).qpos[0]) + float(dq[idx])
                q_new = max(self.robot_cfg.joint_min_rad[idx], min(self.robot_cfg.joint_max_rad[idx], q_new))
                ik_data.joint(name).qpos[:] = q_new
            mujoco.mj_forward(self.model, ik_data)

        return [float(ik_data.joint(n).qpos[0]) for n in ARM_JOINT_NAMES]

    def project_world_point_to_wrist_cam(
        self, world_xyz: Sequence[float], width: int = 640, height: int = 480
    ) -> Tuple[float, float, float]:
        """Compute exact pixel (u, v) and metric depth in MuJoCo `wrist_cam` (OpenGL -> optical frame)."""
        import numpy as np  # type: ignore

        cam_pos = self.data.cam("wrist_cam").xpos.copy()
        # cam xmat columns are camera +X (right), +Y (up), +Z (backwards from view) in world frame
        R_wc = self.data.cam("wrist_cam").xmat.reshape(3, 3).copy()
        p_gl = R_wc.T @ (np.asarray(world_xyz, dtype=np.float64) - cam_pos)
        # Convert MuJoCo OpenGL camera (+X right, +Y up, -Z forward) -> ROS optical (+X right, +Y down, +Z forward)
        x_opt, y_opt, z_opt = float(p_gl[0]), float(-p_gl[1]), float(-p_gl[2])
        fovy_rad = math.radians(float(self.model.cam("wrist_cam").fovy[0]))
        fy = (height / 2.0) / math.tan(fovy_rad / 2.0)
        fx = fy
        cx, cy = width / 2.0, height / 2.0
        u = cx + fx * (x_opt / max(z_opt, 1e-6))
        v = cy + fy * (y_opt / max(z_opt, 1e-6))
        return u, v, z_opt

    def _write_hardware(
        self, joints_rad: Sequence[float], gripper_m: float, gripper_force: float
    ) -> None:
        del gripper_force
        import mujoco  # type: ignore

        for name, val in zip(ARM_JOINT_NAMES, joints_rad):
            self.data.actuator(name).ctrl[:] = float(val)
        self.data.actuator("gripper").ctrl[:] = float(gripper_m) / 2.0

        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
            inst_vel = max(abs(float(self.data.joint(n).qvel[0])) for n in ARM_JOINT_NAMES)
            self.peak_joint_speed_rad_s = max(self.peak_joint_speed_rad_s, inst_vel)

    def _disconnect_hardware(self) -> None:
        cur = [float(self.data.joint(n).qpos[0]) for n in ARM_JOINT_NAMES]
        err = max(abs(a - b) for a, b in zip(cur, self.robot_cfg.park_pose_rad))
        self.final_park_error_rad = err
        # Menagerie piper.xml has frictionloss=0.3 and kp=10 on J5/J6 (~0.03 rad static deadband)
        self.parked_before_disconnect = err < 0.06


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
