"""PiPER URDF chain: base_link -> link6 -> model gripper reference.

No B601 DH parameters, hardware import, GUI, or nonlinear solver dependency.
The TCP reference (0,0,0.1425 m) is from the local gripper xacro (0.0045+0.138).
It is a model reference, not a measured hand-eye/tool calibration.
"""
from dataclasses import dataclass, field
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import lsq_linear

URDF = Path('/home/minghuaz/pan1/agx_arm_ws/src/agx_arm_ros/src/agx_arm_description/agx_arm_urdf/piper/urdf/piper_description.urdf')


def checked_vector(value, size):
    a = np.asarray(value, dtype=float)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError(f'需要有限的 {size} 维向量')
    return a


@dataclass
class IKResult:
    q: np.ndarray
    success: bool
    position_error_m: float
    rotation_error_rad: float
    iterations: int
    diagnostics: dict = field(default_factory=dict)


class PiperKinematics:
    def __init__(self, limits, tcp_offset=(0, 0, 0.1425), urdf=URDF):
        root = ET.parse(urdf).getroot()
        self.origins, self.axes = [], []
        parent = 'base_link'
        self.lower = np.array([limits[f'joint{i}'][0] for i in range(1, 7)])
        self.upper = np.array([limits[f'joint{i}'][1] for i in range(1, 7)])
        for i in range(1, 7):
            j = root.find(f"joint[@name='joint{i}']")
            if j is None or j.get('type') != 'revolute' or j.find('parent').get('link') != parent:
                raise ValueError('PiPER URDF 六轴链与预期不一致')
            parent = j.find('child').get('link')
            origin = j.find('origin')
            t = np.eye(4)
            t[:3, 3] = checked_vector([float(x) for x in origin.get('xyz').split()], 3)
            t[:3, :3] = Rotation.from_euler('xyz', [float(x) for x in origin.get('rpy').split()]).as_matrix()
            axis = checked_vector([float(x) for x in j.find('axis').get('xyz').split()], 3)
            if abs(np.linalg.norm(axis) - 1) > 1e-6:
                raise ValueError('URDF 关节轴必须是单位向量')
            bound = j.find('limit')
            if self.lower[i-1] < float(bound.get('lower'))-1e-6 or self.upper[i-1] > float(bound.get('upper'))+1e-6:
                raise ValueError('控制限位超出 URDF 范围')
            self.origins.append(t)
            self.axes.append(axis)
        if parent != 'link6':
            raise ValueError('不匹配的末端链')
        self.tool = np.eye(4)
        self.tool[:3, 3] = checked_vector(tcp_offset, 3)
        if np.linalg.norm(self.tool[:3, 3]) > 0.3:
            raise ValueError('TCP 偏移长度上限 0.3m')

    def chain(self, q):
        q = checked_vector(q, 6)
        t = np.eye(4)
        points, axes = [], []
        for angle, origin, axis in zip(q, self.origins, self.axes):
            t = t @ origin
            points.append(t[:3, 3].copy())
            axes.append(t[:3, :3] @ axis)
            r = np.eye(4)
            r[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()
            t = t @ r
        return t @ self.tool, points, axes

    def fk(self, q):
        return self.chain(q)[0]

    def control_pose(self, q, wrist_pivot=False):
        t, points, _ = self.chain(q)
        if wrist_pivot:
            t[:3, 3] = points[4]  # joint4/joint5 wrist centre, before wrist rotations
        return t

    def jacobian(self, q):
        t, points, axes = self.chain(q)
        return np.column_stack([np.r_[np.cross(a, t[:3, 3]-p), a] for p, a in zip(points, axes)])

    def _servo_task(self, desired, q, wrist_pivot, jacobian=True):
        """Full spatial pose error and its analytic local Jacobian."""
        t, points, axes = self.chain(q)
        position = points[4] if wrist_pivot else t[:3, 3]
        angular_error = Rotation.from_matrix(desired[:3, :3] @ t[:3, :3].T).as_rotvec()
        error = np.r_[desired[:3, 3]-position, angular_error]
        if not jacobian:
            return error, None
        linear = np.column_stack([np.cross(axis, position-p) if not wrist_pivot or i < 4 else np.zeros(3)
                                  for i, (p, axis) in enumerate(zip(points, axes))])
        # d Log(Rdesired Rcurrent.T) = -Jr(error)^-1 * spatial_dtheta.
        # Use the SO(3) log Jacobian, not Euler-angle differentiation.
        x, y, z = angular_error
        skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
        angle = float(np.linalg.norm(angular_error))
        coefficient = (1./12.+angle*angle/720. if angle < 1e-4 else
                       (1.-.5*angle/np.tan(.5*angle))/(angle*angle))
        log_jacobian = np.eye(3)+.5*skew+coefficient*(skew @ skew)
        j = np.vstack([linear, log_jacobian @ np.column_stack(axes)])
        return error, j

    def _limit_preference(self, q):
        """Soft potential in the outer 20% of EVERY joint range; no new limit."""
        centre = .5*(self.lower+self.upper)
        half_range = .5*(self.upper-self.lower)
        relative = (q-centre)/half_range
        outside = np.maximum(0., np.abs(relative)-.8)
        residual = .001*np.sign(relative)*(outside/.2)**2
        derivative = .001*2.*outside/(.2**2*half_range)
        return residual, np.diag(derivative)

    @staticmethod
    def _bounded_step(a, b, lo, hi):
        free = hi-lo > 1e-12
        step = .5*(lo+hi)
        if free.any():
            result = lsq_linear(a[:, free], b-a[:, ~free] @ step[~free],
                                bounds=(lo[free], hi[free]), method='bvls', tol=1e-10, max_iter=40)
            if not result.success:
                return None
            step[free] = result.x
        return step if np.isfinite(step).all() else None

    def servo_step(self, desired, seed, lower_step, upper_step, rotation_priority=False, wrist_pivot=False,
                   posture_reference=None, previous_step=None, orientation_control=True):
        """Bounded six-joint IK for position-only or full-pose control.

        Full pose uses pose-first selection with soft posture costs. Free
        translation disables angular rows and secondary posture preferences.
        Neither mode prescribes J4/J5 directions or jumps elbow branches.
        Three bounded Gauss-Newton relinearizations at most.
        """
        seed = checked_vector(seed, 6)
        desired = np.asarray(desired, dtype=float)
        if desired.shape != (4, 4) or not np.isfinite(desired).all():
            raise ValueError('IK 目标必须是有限的 4×4 位姿矩阵')
        lo = np.maximum(checked_vector(lower_step, 6), self.lower-seed)
        hi = np.minimum(checked_vector(upper_step, 6), self.upper-seed)
        if np.any(lo > hi+1e-12):
            return IKResult(seed.copy(), False, 0., 0., 0)
        reference = seed if posture_reference is None or not orientation_control else checked_vector(posture_reference, 6)
        reference = np.clip(reference, self.lower, self.upper)
        previous = np.zeros(6) if previous_step is None else checked_vector(previous_step, 6)
        previous = np.clip(previous, lo, hi)
        rotation_weight = (.22 if rotation_priority else .8) if orientation_control else 0.
        weight = np.r_[np.ones(3), np.full(3, rotation_weight)]
        initial_error, initial_j = self._servo_task(desired, seed, wrist_pivot)
        initial_task = float(np.dot(weight*initial_error, weight*initial_error))
        _, singular_values, vt = np.linalg.svd(weight[:, None]*initial_j, full_matrices=False)
        # Selective damping suppresses poorly observable combinations (such
        # as opposing wrist rotations), without damping all other motion alike.
        weak_damping = .025*(1.-np.minimum(1., singular_values/.04)**2)
        damping = weak_damping[:, None]*vt
        span = self.upper-self.lower
        scale = np.median(span)/span
        movement = .006*np.diag(scale)
        continuity = .008*np.diag(scale)
        posture = .004*np.diag(1./span)
        diagnostics = dict(solver='whole_arm_pose_first_bounded_gn',
            task='full_pose' if orientation_control else 'position_only',
            orientation_control=bool(orientation_control),
            secondary_preferences_enabled=bool(orientation_control),
            sigma_min=float(singular_values[-1]), damping_max=float(np.max(weak_damping)),
            condition_number=(float(singular_values[0]/singular_values[-1]) if singular_values[-1] > 1e-12 else None),
            task_cost_before=initial_task, posture_reference_rad=reference.tolist())
        if initial_task < 1e-16 and np.linalg.norm(previous) < 1e-8 and np.all(lo <= 0.) and np.all(hi >= 0.):
            diagnostics.update(task_cost_after=initial_task, secondary_applied=False, refinements=0)
            return IKResult(seed.copy(), True, float(np.linalg.norm(initial_error[:3])),
                            float(np.linalg.norm(initial_error[3:])), 0, diagnostics)

        score_cache = {}

        def scores(step):
            key = step.tobytes()
            if key in score_cache:
                return score_cache[key]
            error, _ = self._servo_task(desired, seed+step, wrist_pivot, jacobian=False)
            weighted = weight*error
            task = float(np.dot(weighted, weighted))
            primary = task
            for value in (movement @ step, continuity @ (step-previous), damping @ step):
                primary += float(np.dot(value, value))
            posture_error = posture @ (seed+step-reference)
            limit_error, _ = self._limit_preference(seed+step)
            # Free translation must not acquire a hidden wrist-centering
            # objective. Only minimum/continuous joint motion remains.
            total = primary+(float(np.dot(posture_error, posture_error)+np.dot(limit_error, limit_error))
                             if orientation_control else 0.)
            score_cache[key] = (task, primary, total, error)
            return score_cache[key]

        iterate = np.clip(np.zeros(6), lo, hi)
        candidates = [iterate.copy()]
        primaries = []
        refinements = 0
        for _ in range(3):
            error, j = self._servo_task(desired, seed+iterate, wrist_pivot)
            a = np.vstack([weight[:, None]*j, movement, continuity, damping])
            b = np.r_[weight*(error+j @ iterate), np.zeros(6), continuity @ previous, np.zeros(6)]
            primary = self._bounded_step(a, b, lo, hi)
            if primary is None:
                break
            refinements += 1
            primaries.append(primary)
            candidates.append(primary)
            limit_error, limit_j = self._limit_preference(seed+iterate)
            secondary = (self._bounded_step(np.vstack([a, posture, limit_j]),
                np.r_[b, posture @ (reference-seed), limit_j @ iterate-limit_error], lo, hi)
                if orientation_control else None)
            local = [primary]
            if secondary is not None:
                # The box of position/velocity/acceleration bounds is convex;
                # these blends remain inside all the original step bounds.
                local += [primary+fraction*(secondary-primary) for fraction in (1., .5, .25, .125)]
                candidates.extend(local[1:])
            primary_task = scores(primary)[0]
            progress = max(0., initial_task-primary_task)
            quality = min(primary_task+.02*initial_task, initial_task-.9*progress)+1e-12
            eligible = [step for step in local if scores(step)[0] <= quality]
            chosen = min(eligible or [primary], key=lambda step: scores(step)[2])
            if np.linalg.norm(chosen-iterate) < 1e-7:
                iterate = chosen
                break
            iterate = chosen
        if not primaries:
            diagnostics.update(secondary_applied=False, refinements=refinements, rejected='bounded_solver')
            return IKResult(seed.copy(), False, float(np.linalg.norm(initial_error[:3])),
                            float(np.linalg.norm(initial_error[3:])), refinements, diagnostics)
        primary = min(primaries, key=lambda step: scores(step)[1])
        primary_task = scores(primary)[0]
        progress = max(0., initial_task-primary_task)
        # A secondary preference must keep at least 90% of this tick's task
        # progress AND stay within a 2% initial-task cost allowance. Neither
        # wrist comfort nor joint-centering may replace the requested pose.
        quality = min(primary_task+.02*initial_task, initial_task-.9*progress)+1e-12
        eligible = [step for step in candidates if scores(step)[0] <= quality and
                    scores(step)[0] <= initial_task+1e-12]
        if not eligible:
            diagnostics.update(task_cost_after=initial_task, secondary_applied=False,
                               refinements=refinements, rejected='no_pose_progress')
            return IKResult(seed.copy(), False, float(np.linalg.norm(initial_error[:3])),
                            float(np.linalg.norm(initial_error[3:])), refinements, diagnostics)
        step = min(eligible, key=lambda item: scores(item)[2])
        task, _, _, residual = scores(step)
        before_limit, _ = self._limit_preference(seed)
        after_limit, _ = self._limit_preference(seed+step)
        diagnostics.update(task_cost_after=task, primary_task_cost=primary_task,
            secondary_applied=bool(np.linalg.norm(step-primary) > 1e-7), refinements=refinements,
            joint_step_norm_rad=float(np.linalg.norm(step)),
            posture_cost_before=float(np.linalg.norm(posture @ (seed-reference))**2),
            posture_cost_after=float(np.linalg.norm(posture @ (seed+step-reference))**2),
            limit_cost_before=float(np.dot(before_limit, before_limit)),
            limit_cost_after=float(np.dot(after_limit, after_limit)))
        if np.linalg.norm(step) < 1e-10 and initial_task > 1e-12:
            diagnostics['rejected'] = 'blocked_pose_task'
            return IKResult(seed.copy(), False, float(np.linalg.norm(residual[:3])),
                            float(np.linalg.norm(residual[3:])), refinements, diagnostics)
        return IKResult(seed+step, True, float(np.linalg.norm(residual[:3])),
                        float(np.linalg.norm(residual[3:])), refinements, diagnostics)

    def ik(self, desired, seed, iterations=24):
        desired = np.asarray(desired, dtype=float)
        if (desired.shape != (4, 4) or not np.isfinite(desired).all() or
                not np.allclose(desired[3], [0, 0, 0, 1]) or
                not np.allclose(desired[:3, :3].T @ desired[:3, :3], np.eye(3), atol=1e-6) or
                np.linalg.det(desired[:3, :3]) < 0.999):
            raise ValueError('IK 目标不是有效刚体变换')
        seed = checked_vector(seed, 6)
        q = np.clip(seed, self.lower, self.upper)
        # Local continuation only: no alternate elbow branch or large global search.
        lo, hi = np.maximum(self.lower, seed-0.20), np.minimum(self.upper, seed+0.20)
        pos = rot = float('inf')
        for i in range(iterations):
            t, points, axes = self.chain(q)
            e = np.r_[desired[:3, 3]-t[:3, 3],
                      Rotation.from_matrix(desired[:3, :3] @ t[:3, :3].T).as_rotvec()]
            pos, rot = float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))
            if pos <= 1e-5 and rot <= 1e-4:
                return IKResult(q, True, pos, rot, i)
            j = np.column_stack([np.r_[np.cross(a, t[:3, 3]-p), a] for p, a in zip(points, axes)])
            # Balance translation (m) with rotation (rad); damping bounds singularities.
            w = np.array([1, 1, 1, .15, .15, .15])
            jw, ew = w[:, None]*j, w*e
            dq = jw.T @ np.linalg.solve(jw @ jw.T + 0.002**2*np.eye(6), ew)
            q_next = np.clip(q + np.clip(dq, -.08, .08), lo, hi)
            if np.max(np.abs(q_next-q)) < 1e-10:
                break
            q = q_next
        # Failure must never release a partially converged candidate to hardware.
        return IKResult(seed.copy(), False, pos, rot, i+1)
