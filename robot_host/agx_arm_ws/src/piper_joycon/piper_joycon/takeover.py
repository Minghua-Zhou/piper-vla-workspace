"""Stationary, current-position CAN handover after a completed teach session."""
import json
import time

from piper_dualsense.core import NAMES


def prepare_can_control(host, force_n, log, arm_watchdog):
    """Request CAN mode once, from fresh feedback, before joystick unlocking.

    Only startup accepts standby/ended-teach mode; enabled motors, fault-free
    diagnostics, unique control sources, limits and stationarity still apply.
    Never call exit_teach_mode: that driver callback sends zero-pose targets.
    """
    host.wait_ready(enabled=True, stationary=True, allow_mode_transition=True, require_target_reached=False)
    arm = host.store.fresh_diagnostic('arm', 'arm', time.monotonic(), host.ros_ns()).values
    mode = json.loads(arm['ctrl_mode'])
    teach = json.loads(arm['teach_status'])
    if mode == 1:
        return host.wait_ready(enabled=True, stationary=True, require_target_reached=False)
    if mode not in (0, 2) or teach not in (0, 2, 6):
        raise RuntimeError('尚未结束示教，不能接管；请结束示教并让机械臂停稳')

    print('检测到待机/已结束示教状态；按当前实测位置请求 CAN 控制，等待模式确认……', flush=True)
    log.write('can_takeover_begin', execute=True, ctrl_mode=mode, teach_status=teach)
    # The caller checks a healthy, unique watchdog and arms its lease BEFORE
    # changing the gate. It pumps heartbeats during all blocking ROS waits.
    arm_watchdog()
    host.call('/control_enable', False, timeout=2.)
    # Recheck after closing the gate. Active teaching or continuing motion is
    # never overridden just because the earlier diagnostic said it had ended.
    host.wait_ready(enabled=True, stationary=True, allow_mode_transition=True, require_target_reached=False)
    problem = host.health_problem(True, allow_mode_transition=True)
    graph = host.graph_issues()
    if problem or graph:
        raise RuntimeError('CAN 接管前状态变化：'+'; '.join(filter(None, [problem, *graph])))
    host.measured()
    host.call('/control_enable', True, timeout=2.)
    problem = host.health_problem(True, allow_mode_transition=True)
    if problem or host.graph_issues():
        raise RuntimeError('打开接管控制门后状态变化；未发送目标：'+(problem or 'ROS 控制源变化'))
    # Refresh the snapshot after the service response, not from program start
    # or an old teleop target. All seven positions must be present.
    current = host.measured()
    target = {name: max(host.limits[name][0], min(host.limits[name][1], current[name]))
              for name in NAMES}
    host.publish(target, force_n)
    log.write('can_takeover_hold', execute=True, measured=current, target=target,
              command_topic='/control/joint_states', retries=0)
    # Strict CAN-only checks are reinstated here, including enabled gripper
    # and fresh stationary feedback. A service reply is not mode confirmation.
    host.wait_ready(enabled=True, stationary=True)
    host.call('/control_enable', False, timeout=2.)
    measured = host.wait_ready(enabled=True, stationary=True)
    log.write('can_takeover_confirmed', execute=True, snapshot=host.snapshot(),
              control_gate='closed_until_plus_unlock')
    print('已确认 CAN 模式并保持当前姿态；按 + 解锁后使用 Joy-Con。', flush=True)
    return measured


def switch_mode(execute, *, show_status=True):
    from std_srvs.srv import Trigger
    from piper_dualsense.host import HostRos

    host = HostRos('piper_joycon_mode', command=False)
    try:
        host.observe()
        arm = host.store.fresh_diagnostic('arm', 'arm', time.monotonic(), host.ros_ns()).values
        if show_status:
            print(' '.join(f'{key}={arm.get(key)}' for key in
                           ('ctrl_mode', 'teach_status', 'arm_status', 'motion_status')), flush=True)
        if not execute:
            return 0
        issues = host.graph_issues()
        if issues:
            raise RuntimeError('; '.join(issues))
        client = host.node.create_client(Trigger, '/switch_can_mode')
        if not client.wait_for_service(timeout_sec=2.):
            raise RuntimeError('驱动未提供 /switch_can_mode；请重新启动更新后的 piperstart 驱动')
        future = client.call_async(Trigger.Request())
        deadline = time.monotonic() + 6.
        while not future.done() and time.monotonic() < deadline:
            host.spin(.02)
        if not future.done():
            raise RuntimeError('模式服务响应超时，结果未知，请用 joycon mode 查看反馈')
        result = future.result()
        if not result.success:
            raise RuntimeError(result.message)
        if show_status:
            print(result.message, flush=True)
        return 0
    finally:
        host.close()
