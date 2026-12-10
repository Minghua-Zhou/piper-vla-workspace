"""Estimate the fixed C960 optical frame in Piper base coordinates."""

from datetime import datetime
import json
import os
from pathlib import Path
import select
import sys
import time

import cv2
from cv_bridge import CvBridge, CvBridgeError
from message_filters import Subscriber, TimeSynchronizer
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from rclpy.task import Future
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image

from .chessboard_pose import PATTERN_SIZE, camera_model, detect_chessboard, object_points
from .common import CAMERA_INFO, STREAMS, write_json


def board_in_base(report):
    samples = report['samples']
    positions = np.asarray([sample['board_position_in_base_mm'] for sample in samples], dtype=float)
    orientations = np.asarray([sample['board_orientation_in_base_xyzw'] for sample in samples], dtype=float)
    if (not samples or positions.shape != (len(samples), 3) or orientations.shape != (len(samples), 4)
            or not np.isfinite(positions).all() or not np.isfinite(orientations).all()):
        raise ValueError('腕部复测记录中缺少有效的棋盘位姿')
    return positions.mean(axis=0) * 0.001, Rotation.from_quat(orientations).mean()


def show_c960_preview(window, pixels, detection, status):
    if detection is not None:
        cv2.drawChessboardCorners(pixels, PATTERN_SIZE, detection.corners, True)
    color = (0, 220, 0) if detection is not None else (0, 170, 255)
    cv2.rectangle(pixels, (0, 0), (pixels.shape[1], 58), (0, 0, 0), cv2.FILLED)
    cv2.putText(pixels, status, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.64, color, 1, cv2.LINE_AA)
    cv2.putText(pixels, 'Enter: capture   Esc: close', (12, 46), cv2.FONT_HERSHEY_SIMPLEX,
                0.56, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imshow(window, pixels)


def observe_c960_board(square_size, preview=False):
    points = object_points(square_size)
    bridge = CvBridge()
    received = Future()
    waiting_problem = '未收到新的 C960 图像和配对的 CameraInfo。请确认 C960 正在出图。'
    problem = waiting_problem
    window = 'C960 extrinsics'
    deadline = None
    stdin_open = True

    def observe(image, info):
        nonlocal problem
        if not preview and deadline is None:
            return
        pixels = detection = None
        try:
            if preview:
                pixels = bridge.imgmsg_to_cv2(image, desired_encoding='bgr8').copy()
                gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
            else:
                gray = bridge.imgmsg_to_cv2(image, desired_encoding='mono8')
            matrix, distortion = camera_model(image, info)
            detection = detect_chessboard(gray, points, matrix, distortion)
        except (CvBridgeError, cv2.error, ValueError) as exc:
            problem = f'C960 图像或内参无效。请检查 --camera 是否已加载对应分辨率的内参。({exc})'
            status = 'C960 image or CameraInfo invalid'
        else:
            if detection is None:
                problem = 'C960 没检测到完整棋盘。请让整块棋盘清晰入镜。'
                status = 'Chessboard not found (11 x 8 inner corners)'
            else:
                status = f'Pose ready  {detection.rms_px:.2f} px RMS'
        if pixels is not None:
            show_c960_preview(window, pixels, detection, status)
        if detection is not None and deadline is not None:
            received.set_result((image, detection))

    rclpy.init(args=[])
    node = rclpy.create_node('piper_c960_extrinsics')
    try:
        image_sub = Subscriber(node, Image, STREAMS['global_rgb'], qos_profile=qos_profile_sensor_data)
        info_sub = Subscriber(node, CameraInfo, CAMERA_INFO['global_rgb'], qos_profile=qos_profile_sensor_data)
        sync = TimeSynchronizer([image_sub, info_sub], queue_size=10)
        sync.registerCallback(observe)
        if preview:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_NORMAL)
            cv2.resizeWindow(window, 960, 540)
            show_c960_preview(window, np.zeros((540, 960, 3), dtype=np.uint8),
                              None, 'Waiting for C960 image and CameraInfo')

        while not received.done():
            rclpy.spin_once(node, timeout_sec=0.04)
            if received.done():
                break
            key = cv2.waitKey(1) if preview else -1
            if preview and (key == 27 or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1):
                raise KeyboardInterrupt
            capture_requested = key in (10, 13)
            if stdin_open and select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                stdin_open = bool(line)
                capture_requested = capture_requested or (stdin_open and not line.strip())
            if capture_requested:
                problem = waiting_problem
                deadline = time.monotonic() + 12.0
                print('已收到回车，正在从 C960 取帧并检测棋盘。', flush=True)
            if deadline is not None and time.monotonic() >= deadline:
                if not preview and not stdin_open:
                    raise RuntimeError(problem)
                print(f'{problem} 调整后可再按回车。', flush=True)
                deadline = None
            if not preview and not stdin_open and deadline is None:
                raise EOFError
        return received.result()
    finally:
        if preview:
            cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.try_shutdown()


def main(wrist_result_dir, c960_result_dir, square_size):
    square_size = float(square_size)
    if not np.isfinite(square_size) or square_size <= 0:
        raise ValueError('棋盘方格边长必须是正数，单位为米')

    reports = Path(wrist_result_dir).glob('*_check_*.json')
    report_path = max(reports, key=lambda path: path.stat().st_mtime_ns, default=None)
    if report_path is None:
        raise FileNotFoundError('没有找到腕部复测记录。请把棋盘固定后运行 bash ~/pan1/piper_handeye.sh --check。')
    report = json.loads(report_path.read_text())
    board_position, board_rotation = board_in_base(report)
    print(f'使用棋盘基座参考 {report_path.name}')
    print('棋盘原点 (mm)', np.round(1000 * board_position, 2))
    preview = sys.stdin.isatty() and any(os.environ.get(name) for name in ('DISPLAY', 'WAYLAND_DISPLAY', 'QT_QPA_PLATFORM'))
    capture_location = '预览窗口或本终端' if preview else '本终端'
    print(f'确认棋盘和这次复测时的位置与朝向一致，且 C960 看清整块棋盘后，在{capture_location}按回车采样。',
          flush=True)
    image, detection = observe_c960_board(square_size, preview=preview)
    camera_from_board = Rotation.from_rotvec(detection.rotation_vector.ravel())
    base_from_camera = board_rotation * camera_from_board.inv()
    camera_position = board_position - base_from_camera.apply(detection.translation_vector.ravel())

    path = Path(c960_result_dir) / f'{datetime.now():%Y-%m-%d_%H-%M-%S_%f}_c960_extrinsics.json'
    write_json(path, {
        'transform': 'C960 optical frame to Piper base',
        'camera_frame': image.header.frame_id,
        'image_size': [image.width, image.height],
        'position': camera_position.tolist(),
        'position_unit': 'm',
        'orientation_xyzw': base_from_camera.as_quat().tolist(),
        'board_reference_report': str(report_path.resolve()),
        'board_origin_in_base_m': board_position.tolist(),
        'board_orientation_in_base_xyzw': board_rotation.as_quat().tolist(),
        'board_reference_max_position_gap_mm': report['max_board_position_gap_mm'],
        'board_reference_max_orientation_gap_deg': report['max_board_orientation_gap_deg'],
        'c960_board_reprojection_rms_px': detection.rms_px,
    })
    print(f'C960 棋盘重投影 RMS {detection.rms_px:.2f} px')
    print(f'已保存 C960 光学坐标系到 Piper 基座的外参 {path.resolve()}')


if __name__ == '__main__':
    try:
        main(*sys.argv[1:])
    except (EOFError, ExternalShutdownException, KeyboardInterrupt):
        sys.exit(130)
    except (cv2.error, KeyError, OSError, RuntimeError, ValueError) as exc:
        sys.exit(str(exc))
