"""Check a saved hand-eye transform with a fixed chessboard and eight new TCP poses."""

from datetime import datetime
from itertools import combinations
import json
from pathlib import Path
import sys

from geometry_msgs.msg import PoseStamped
from message_filters import ApproximateTimeSynchronizer, Subscriber
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from rclpy.task import Future
from scipy.spatial.transform import Rotation

from .common import stamp_ns, write_json


CHECK_POSE_COUNT = 8


def capture_pairs(tcp_topic, board_topic):
    rclpy.init(args=[])
    node = rclpy.create_node('piper_handeye_check')
    try:
        board_sub = Subscriber(node, PoseStamped, board_topic, qos_profile=qos_profile_sensor_data)
        tcp_sub = Subscriber(node, PoseStamped, tcp_topic, qos_profile=qos_profile_sensor_data)
        sync = ApproximateTimeSynchronizer([board_sub, tcp_sub], queue_size=200, slop=0.05)
        capture = None
        requested_at = 0

        def receive(board, tcp):
            if capture is not None and not capture.done() and min(stamp_ns(board), stamp_ns(tcp)) >= requested_at:
                capture.set_result((board, tcp))

        sync.registerCallback(receive)
        pairs = []
        for pose_number in range(1, CHECK_POSE_COUNT + 1):
            while True:
                input(f'第 {pose_number}/{CHECK_POSE_COUNT} 组。摆好新姿态，停稳且整块棋盘入镜后按回车。')
                capture = Future()
                requested_at = node.get_clock().now().nanoseconds
                rclpy.spin_until_future_complete(node, capture, timeout_sec=10.0)
                if capture.done():
                    pairs.append(capture.result())
                    print('[ok] 可以移动。', flush=True)
                    break
                print('没有收到时间相差 50 ms 以内的棋盘和 TCP 位姿。调整后可重试本组。', flush=True)
        return pairs
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def pose_components(msg):
    position, orientation = msg.pose.position, msg.pose.orientation
    translation = np.array([position.x, position.y, position.z])
    quaternion = np.array([orientation.x, orientation.y, orientation.z, orientation.w])
    if not np.isfinite(translation).all() or not np.isfinite(quaternion).all():
        raise ValueError('收到的棋盘或 TCP 位姿包含无效数值')
    return translation, Rotation.from_quat(quaternion)


def max_rotation_gap_deg(rotations):
    return float(np.rad2deg(max((a.inv() * b).magnitude() for a, b in combinations(rotations, 2))))


def main(calibration_file, tcp_topic, board_topic):
    calibration_path = Path(calibration_file)
    calibration = json.loads(calibration_path.read_text())
    camera_offset = np.asarray(calibration['position'], dtype=float)
    camera_quaternion = np.asarray(calibration['orientation'], dtype=float)
    if camera_offset.shape != (3,) or camera_quaternion.shape != (4,):
        raise ValueError('外参文件需要一个三维位置和一个四元数')
    if not np.isfinite(camera_offset).all() or not np.isfinite(camera_quaternion).all():
        raise ValueError('外参文件包含无效数值')
    camera_rotation = Rotation.from_quat(camera_quaternion)

    print(f'验收外参 {calibration_path.name}。请固定棋盘，验收期间只移动机械臂。')
    print(f'采 {CHECK_POSE_COUNT} 个未参与标定的姿态，改变观察距离、横向位置和前后左右倾角。')
    pairs = capture_pairs(tcp_topic, board_topic)
    samples, positions, orientations, tcp_rotations = [], [], [], []
    for board, tcp in pairs:
        if board.header.frame_id != 'wrist_color_optical_frame':
            raise ValueError(f'棋盘位姿坐标系与外参不一致 {board.header.frame_id!r}')

        tcp_position, tcp_rotation = pose_components(tcp)
        board_position, board_rotation = pose_components(board)
        board_in_tcp = camera_offset + camera_rotation.apply(board_position)
        position = tcp_position + tcp_rotation.apply(board_in_tcp)
        orientation = tcp_rotation * camera_rotation * board_rotation
        positions.append(position)
        orientations.append(orientation)
        tcp_rotations.append(tcp_rotation)
        samples.append({
            'board_position_in_base_mm': (1000 * position).tolist(),
            'board_orientation_in_base_xyzw': orientation.as_quat().tolist(),
            'tcp_orientation_in_base_xyzw': tcp_rotation.as_quat().tolist(),
            'pose_time_gap_ms': abs(stamp_ns(board) - stamp_ns(tcp)) / 1e6,
        })

    position_gap = float(1000 * max(np.linalg.norm(a - b) for a, b in combinations(positions, 2)))
    orientation_gap = max_rotation_gap_deg(orientations)
    tcp_rotation_gap = max_rotation_gap_deg(tcp_rotations)
    report_path = calibration_path.with_name(f'{calibration_path.stem}_check_{datetime.now():%Y%m%d_%H%M%S_%f}.json')
    write_json(report_path, {
        'calibration_file': calibration_path.name,
        'max_board_position_gap_mm': position_gap,
        'max_board_orientation_gap_deg': orientation_gap,
        'max_tcp_orientation_gap_deg': tcp_rotation_gap,
        'samples': samples,
    })
    print(f'棋盘原点在基座下最大相差 {position_gap:.2f} mm，朝向最大相差 {orientation_gap:.2f}°。')
    print(f'TCP 最大姿态变化 {tcp_rotation_gap:.1f}°。')
    print(f'验收记录 {report_path}')


if __name__ == '__main__':
    try:
        main(*sys.argv[1:])
    except (EOFError, ExternalShutdownException, KeyboardInterrupt):
        sys.exit(130)
    except (KeyError, OSError, ValueError) as exc:
        sys.exit(str(exc))
