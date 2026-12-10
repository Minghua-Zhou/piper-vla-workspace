"""Feedback-bounded joint-space moves for home and random initialization."""
import json
import math
import os
import random
import time

import numpy as np

from piper_dualsense.core import NAMES
from piper_dualsense.homing import ZeroPoseCheck
from piper_dualsense.host import HostRos, endpoint
from piper_dualsense.lease import Lease, packet

from .watchdog import ACK, HEARTBEAT, NAME


def random_target(initial, limits, seed):
    from .kinematics import PiperKinematics

    model = PiperKinematics(limits)
    rng = random.Random(seed)
    start = np.array([initial[n] for n in NAMES[:6]])
    for _ in range(100):
        goal = {n: rng.uniform(.75 * limits[n][0], .75 * limits[n][1]) for n in NAMES}
        end = np.array([goal[n] for n in NAMES[:6]])
        steps = int(np.ceil(np.max(np.abs(end - start)) / math.radians(2))) + 1
        # Reject paths that take a model joint centre or tool below base_link.
        # This sampled plane check does not model the scene or full link shapes.
        for q in np.linspace(start, end, max(2, steps)):
            tool, centres, _ = model.chain(q)
            if min(tool[2, 3], *(point[2] for point in centres)) < -1e-6:
                break
        else:
            return goal
    raise RuntimeError('未找到通过基座平面检查的初始路径，未发送运动目标')


class ZeroPath:
    """Straight joint-space path with one progress variable for all six axes."""

    def __init__(self, initial, speed_deg_s, limits, goal=None):
        self.initial = np.array([np.clip(initial[n], *limits[n]) for n in NAMES], dtype=float)
        self.goal = np.array([goal[n] for n in NAMES]) if goal is not None else np.r_[np.zeros(6), self.initial[6]]
        delta = self.goal - self.initial
        self.speed = math.radians(speed_deg_s)
        # Common progress limits all joints and caps opening speed at 5 mm/s.
        self.distance = max(float(np.max(np.abs(delta[:6]))), abs(delta[6]) * self.speed / .005)
        self.direction = delta / self.distance if self.distance else np.zeros(7)
        self.accel = math.radians(min(150., 5.*speed_deg_s))
        self.progress = self.velocity = 0.
        self.target = self.initial.copy()
        self.limits = limits

    @property
    def complete(self):
        return self.progress >= self.distance

    def step(self, measured, dt):
        if not math.isfinite(dt) or not 0 < dt <= .1:
            raise RuntimeError('动作控制循环超过 0.1 秒或时间间隔无效，停止')
        remaining = max(0., self.distance-self.progress)
        wanted = min(self.speed, math.sqrt(2*self.accel*remaining))
        velocity = self.velocity+float(np.clip(wanted-self.velocity, -self.accel*dt, self.accel*dt))
        cap = self.distance
        # One joint lagging limits the common path progress. Commands can lead
        # fresh feedback by at most 1 degree on every axis, never run open-loop.
        for i, name in enumerate(NAMES):
            direction = self.direction[i]
            if abs(direction) > 1e-12:
                observed = (measured[name]-self.initial[i])/direction
                lead = .002 if name == 'gripper' else math.radians(1.)
                cap = min(cap, observed+lead/abs(direction))
        increment = max(0., min(velocity*dt, remaining, cap-self.progress))
        self.progress = min(self.distance, self.progress+increment)
        self.velocity = increment/dt
        self.target[:] = self.initial+self.direction*self.progress
        if self.complete:
            self.target[:] = self.goal  # Exact boundary values, without round-off outside a hard limit.
        return {n: float(np.clip(self.target[i], *self.limits[n])) for i, n in enumerate(NAMES)}


def run(args, log):
    from std_msgs.msg import String

    host = None
    heartbeat = None
    engaged = gate_attempted = succeeded = False
    seq = 0
    action = args.command
    init = action == 'init'
    lease = Lease(args.session or action + '_preview')
    try:
        host = HostRos('piper_joycon_' + action, command=args.execute)
        if args.execute:
            heartbeat = host.node.create_publisher(String, HEARTBEAT, host.qos)
            host.node.create_subscription(String, ACK,
                lambda msg: lease.accept(msg.data, time.monotonic()), host.qos)
        before = host.wait_ready(enabled=args.execute, stationary=True, require_target_reached=not init)
        seed = None
        if init:
            seed = args.seed if args.seed is not None else random.SystemRandom().getrandbits(32)
        goal = random_target(before, host.limits, seed) if init else None
        path = ZeroPath(before, args.speed_deg_s, host.limits, goal)
        target = dict(zip(NAMES, path.goal))
        plan = dict(execute=args.execute, before=before, target_rad_or_m=target,
                    delta_deg={n: math.degrees(target[n]-before[n]) for n in NAMES[:6]},
                    speed_deg_s=args.speed_deg_s, acceleration_deg_s2=math.degrees(path.accel),
                    timeout_s=args.timeout, gripper='random_width' if init else 'hold_current_width',
                    command_topic='/control/joint_states')
        if init:
            plan['seed'] = seed
        log.write(action + '_plan', **plan)
        if args.execute:
            joints = ' '.join(f'{math.degrees(target[name]):.1f}' for name in NAMES[:6])
            print(f'关节目标（度） {joints}   夹爪 {target["gripper"] * 1000:.1f} mm', flush=True)
        else:
            print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
            seed_arg = f' --seed {seed}' if init else ''
            print(f'仅预览。执行：joycon {action} --execute{seed_arg}', flush=True)
            return 0

        def pump(timeout=.001, require_lease=True):
            nonlocal seq
            if os.getppid() != args.supervisor_pid:
                raise RuntimeError('动作 supervisor 已退出')
            for _ in range(12):
                host.spin()
            host.spin(timeout)
            if require_lease and (not lease.fresh(time.monotonic()) or lease.payload.get('healthy') is not True):
                raise RuntimeError('动作独立看门狗响应失效或已触发停止')
            seq += 1
            heartbeat.publish(String(data=packet(args.session, seq, engaged=engaged)))

        def graph_problem():
            problems = host.graph_issues()
            infos = host.node.get_publishers_info_by_topic(ACK)
            if len(infos) != 1 or endpoint(infos[0]) != '/'+NAME:
                problems.append('动作看门狗响应源缺失或重复')
            return '; '.join(problems)

        def gate(value):
            # Service wait also sends heartbeats; never leave the moving lease
            # stale during a blocking control-enable handshake.
            client = host.clients['/control_enable']
            deadline = time.monotonic()+2.
            while not client.service_is_ready():
                pump(.01)
                if time.monotonic() >= deadline:
                    raise RuntimeError('/control_enable 服务不可用')
            future = client.call_async(host.SetBool.Request(data=value))
            while not future.done():
                pump(.01)
                if time.monotonic() >= deadline:
                    future.cancel()
                    raise RuntimeError('/control_enable 响应超时；结果未知')
            result = future.result()
            if result is None or not result.success:
                raise RuntimeError('/control_enable 失败：'+str(getattr(result, 'message', '无响应')))

        deadline = time.monotonic()+5.
        while not lease.fresh(time.monotonic()):
            pump(.01, require_lease=False)
            if time.monotonic() >= deadline:
                raise RuntimeError('动作独立看门狗未就绪；未发送运动目标')
        if lease.payload.get('healthy') is not True:
            raise RuntimeError('动作独立看门狗已触发停止')
        problem = graph_problem() or host.health_problem(True)
        if problem:
            raise RuntimeError('动作前预检失败：'+problem)
        # Re-read after discovery; use the latest stationary pose and gripper.
        latest = host.measured()
        if any(abs(latest[n]-before[n]) > (0.0005 if n == 'gripper' else math.radians(.05)) for n in NAMES):
            raise RuntimeError('动作预检期间位置变化；未发送运动目标')
        path = ZeroPath(latest, args.speed_deg_s, host.limits, goal)
        engaged = True
        pump()
        gate_attempted = True
        gate(True)
        problem = graph_problem() or host.health_problem(True)
        if problem:
            raise RuntimeError('动作打开控制门后预检失败：'+problem)
        print(f'开始 {action}，关节速度上限 {args.speed_deg_s:g}°/s。Ctrl+C 中止。', flush=True)
        log.write(action + '_start', before=latest, target_rad_or_m=target)
        deadline = time.monotonic()+args.timeout
        last = time.monotonic()
        next_tick = last+.02
        last_graph = 0.
        check = ZeroPoseCheck(tolerance_deg=.25, settle_s=.5)
        final_sent = False
        while time.monotonic() < deadline:
            delay = next_tick-time.monotonic()
            if delay > 0:
                time.sleep(delay)
            pump()
            now = time.monotonic()
            dt, last = now-last, now
            next_tick = now+.02
            problem = host.health_problem(True)
            if now-last_graph >= .2:
                problem = problem or graph_problem()
                last_graph = now
            if problem:
                raise RuntimeError('动作反馈/诊断异常：'+problem)
            measured = host.measured()
            values = np.array([measured[n] for n in NAMES])
            if np.max(np.abs(path.target[:6]-values[:6])) > math.radians(3.) or abs(path.target[6]-values[6]) > .01:
                raise RuntimeError('动作目标与反馈偏差过大，停止')
            command = path.step(measured, dt)
            published = not final_sent
            if published:
                host.publish(command, force=1.)
                final_sent = path.complete
            log.write(action + '_tick', measured=measured, target=command, published=published,
                      progress=path.progress/path.distance if path.distance else 1., dt_s=dt)
            motion = host.store.diagnostics.get('arm', {}).get('arm')
            stationary = motion is not None and motion.values.get('motion_status') == '0'
            residual = {n: measured[n] - path.goal[i] for i, n in enumerate(NAMES)}
            if init:
                stationary = stationary and abs(residual['gripper']) <= .001
            if path.complete and check.update(residual, host.store.joint.stamp_ns, now, stationary):
                gate(False)
                succeeded = True
                log.write(action + '_reached', measured=measured,
                          max_joint_error_deg=max(abs(math.degrees(residual[n])) for n in NAMES[:6]),
                          tolerance_deg=.25, stable_s=.5)
                print(f'{action} 到位已由反馈确认，控制门已关闭。', flush=True)
                return 0
        raise RuntimeError(f'{action} {args.timeout:g} 秒内未确认完成；已停止，不自动重发')
    except BaseException as exc:
        log.write(action + '_failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if host is not None:
            try:
                if args.execute and gate_attempted and not succeeded:
                    host.best_effort_stop()
                    host.drain(.1)
                if heartbeat is not None:
                    seq += 1
                    heartbeat.publish(String(data=packet(args.session, seq, engaged=False)))
                    host.drain(.1)
            finally:
                host.close()
