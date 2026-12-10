"""D405 settings and publisher discovery for paired color/depth recording."""
from pathlib import Path
import time

from .common import STREAMS

EXPOSURE_US = 30_000
GAIN = 48


def local_wrist_drivers(proc=Path('/proc')):
    """Find the host's standalone /piper/wrist drivers even during DDS or USB reconnect."""
    matches = []
    for process in proc.glob('[0-9]*'):
        try:
            argv = (process / 'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if (argv[0].rsplit(b'/', 1)[-1] == b'realsense2_camera_node'
                and b'__ns:=/piper' in argv
                and (b'__node:=wrist' in argv or b'__name:=wrist' in argv)):
            matches.append(int(process.name))
    return sorted(matches)


def apply_wrist_settings(profile):
    import rclpy
    from rcl_interfaces.msg import ParameterType
    from rclpy.parameter import Parameter, parameter_value_to_python
    from rclpy.parameter_client import AsyncParameterClient
    from rclpy.qos import ReliabilityPolicy

    rclpy.init()
    node = rclpy.create_node('piper_wrist_capture_settings')
    try:
        client = AsyncParameterClient(node, '/piper/wrist')
        if not client.wait_for_services(timeout_sec=5):
            raise RuntimeError('D405 parameter services unavailable on /piper/wrist')

        def response(future):
            rclpy.spin_until_future_complete(node, future, timeout_sec=5)
            if not future.done() or future.result() is None:
                raise RuntimeError('D405 parameter service timed out')
            return future.result()

        desired = {
            'enable_depth': True,
            'depth_module.enable_auto_exposure': False,
            'depth_module.exposure': EXPOSURE_US,
            'depth_module.gain': GAIN,
        }

        def read(key):
            # ROS parameter services can be visible while librealsense is reconnecting.
            deadline = time.monotonic() + 10
            while True:
                values = response(client.get_parameters([key])).values
                if len(values) == 1 and values[0].type != ParameterType.PARAMETER_NOT_SET:
                    return parameter_value_to_python(values[0])
                if time.monotonic() >= deadline:
                    raise RuntimeError(f'D405 腕部相机参数 {key} 尚不可读；请检查腕部驱动日志及 USB 连接')
                rclpy.spin_once(node, timeout_sec=.2)

        actual_profile = read('depth_module.color_profile')
        if str(actual_profile).replace(',', 'x').replace(' ', '') != profile:
            raise RuntimeError(
                f'D405 profile {actual_profile}, expected {profile}; restart piper wrist'
            )
        for key, expected in desired.items():
            actual = read(key)
            if actual != expected:
                result = response(
                    client.set_parameters([Parameter(key, value=type(actual)(expected))])
                ).results
                if len(result) != 1:
                    raise RuntimeError(f'D405 设置 {key} 时未返回确认；请检查腕部驱动日志及 USB 连接')
                if not result[0].successful or read(key) != expected:
                    raise RuntimeError(f'D405 rejected {key}={expected}: {result[0].reason}')
        # A reused driver can have different QoS from our launch. RealSense
        # applies its string parameters on stream creation; inspect live endpoints.
        topics = [STREAMS['wrist_rgb'], STREAMS['depth']]
        deadline = time.monotonic() + 10
        while True:
            offers = {t: [e.qos_profile.reliability.name for e in
                          node.get_publishers_info_by_topic(t)] for t in topics}
            if all(values == [ReliabilityPolicy.RELIABLE.name] for values in offers.values()):
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(f'D405 图像发布端需要每路一个 RELIABLE 发布者。当前 {offers}。'
                                   '请结束旧腕部相机进程，用 piper wrist 启动新版配置后再录制。')
            rclpy.spin_once(node, timeout_sec=.1)
        return dict(desired, color_profile=actual_profile, image_publisher_qos=offers)
    finally:
        node.destroy_node()
        rclpy.shutdown()
