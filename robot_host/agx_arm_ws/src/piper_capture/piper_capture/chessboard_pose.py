"""Estimate the table-mounted chessboard pose in the D405 color optical frame."""

from dataclasses import dataclass
import math

import cv2
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PoseStamped
from message_filters import Subscriber, TimeSynchronizer
import numpy as np
from rcl_interfaces.msg import ParameterDescriptor
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image

from .common import CAMERA_INFO, STREAMS


PATTERN_SIZE = (11, 8)


@dataclass(frozen=True)
class Detection:
    corners: np.ndarray
    rotation_vector: np.ndarray
    translation_vector: np.ndarray
    rms_px: float


def object_points(square_size_m):
    """Return the metric coordinates of the inner corners in row-major order."""
    columns, rows = PATTERN_SIZE
    points = np.zeros((rows * columns, 3), dtype=np.float64)
    points[:, :2] = np.mgrid[:columns, :rows].T.reshape(-1, 2) * square_size_m
    return points


def camera_model(image, info):
    if not image.header.frame_id or image.header.frame_id != info.header.frame_id:
        raise ValueError('Image and CameraInfo must identify the same optical frame')
    if (image.width, image.height) != (info.width, info.height):
        raise ValueError('Image size does not match CameraInfo')

    matrix = np.asarray(info.k, dtype=np.float64).reshape(3, 3)
    distortion = np.asarray(info.d, dtype=np.float64)
    if not np.isfinite(matrix).all() or min(matrix[0, 0], matrix[1, 1]) <= 0.0:
        raise ValueError('CameraInfo has no valid focal lengths')
    if info.distortion_model != 'plumb_bob' or distortion.size != 5:
        raise ValueError('The raw color stream requires plumb_bob CameraInfo with 5 coefficients')
    if not np.isfinite(distortion).all():
        raise ValueError('CameraInfo has non-finite distortion coefficients')
    return matrix, distortion


def find_chessboard_corners(gray):
    found, corners, cells = cv2.findChessboardCornersSBWithMeta(
        gray, PATTERN_SIZE, cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    if found:
        # A 180-degree reversal changes the first interior cell's color for this board.
        end_colors = (cells[0, 0], cells[-2, -2])
        if end_colors == (1, 2):
            return corners
        if end_colors == (2, 1):
            return corners[::-1].copy()

    # The sector-based search can miss this board even when the full grid is visible.
    found, corners = cv2.findChessboardCorners(
        gray, PATTERN_SIZE, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    if not found:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.001)
    corners = cv2.cornerSubPix(gray, corners, (3, 3), (-1, -1), criteria)

    # Recover the same origin as above from the colors of adjacent interior cells.
    columns, rows = PATTERN_SIZE
    grid = corners.reshape(rows, columns, 2)
    centers = (grid[:-1, :-1] + grid[1:, :-1] + grid[:-1, 1:] + grid[1:, 1:]) * 0.25
    x, y = np.rint(centers).astype(np.intp).transpose(2, 0, 1)
    levels = gray[y, x].astype(np.float32)
    contrasts = np.diff(levels, axis=1)
    contrasts[1::2] *= -1
    contrasts[:, 1::2] *= -1
    contrast = np.median(contrasts)
    if abs(contrast) < 8:
        return None
    return corners if contrast > 0 else corners[::-1].copy()


def detect_chessboard(gray, points, matrix, distortion):
    corners = find_chessboard_corners(gray)
    if corners is None:
        return None

    solved, rotation_vector, translation_vector = cv2.solvePnP(
        points, corners, matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not solved or not np.isfinite(rotation_vector).all() or not np.isfinite(translation_vector).all():
        return None

    rotation, _ = cv2.Rodrigues(rotation_vector)
    if np.any(points @ rotation[2] + translation_vector[2, 0] <= 0.0):
        return None

    projected, _ = cv2.projectPoints(points, rotation_vector, translation_vector, matrix, distortion)
    residuals = (projected - corners).reshape(-1, 2)
    rms_px = float(np.sqrt(np.mean(np.sum(residuals ** 2, axis=1))))
    if not math.isfinite(rms_px):
        return None
    return Detection(corners, rotation_vector, translation_vector, rms_px)


class ChessboardPoseNode(Node):
    def __init__(self):
        super().__init__('chessboard_pose')
        descriptor = ParameterDescriptor(read_only=True)
        square_size_m = self.declare_parameter('square_size_m', 0.010, descriptor).value
        self.max_rms_px = self.declare_parameter('max_reprojection_error_px', 1.0, descriptor).value
        if not math.isfinite(square_size_m) or square_size_m <= 0.0:
            raise ValueError('square_size_m must be finite and greater than zero')
        if not math.isfinite(self.max_rms_px) or self.max_rms_px <= 0.0:
            raise ValueError('max_reprojection_error_px must be finite and greater than zero')

        self.points = object_points(square_size_m)
        self.axis_length = 3 * square_size_m
        self.bridge = CvBridge()
        self.pose_publisher = self.create_publisher(PoseStamped, '~/pose', 1)
        self.preview_publisher = self.create_publisher(Image, '~/image', 1)
        image_sub = Subscriber(self, Image, STREAMS['wrist_rgb'], qos_profile=qos_profile_sensor_data)
        info_sub = Subscriber(self, CameraInfo, CAMERA_INFO['wrist_rgb'], qos_profile=qos_profile_sensor_data)
        self.synchronizer = TimeSynchronizer([image_sub, info_sub], queue_size=10)
        self.synchronizer.registerCallback(self.on_image)
        self.get_logger().info(
            f'Waiting for matching D405 images and CameraInfo ({square_size_m * 1000:g} mm squares)'
        )

    def on_image(self, image, info):
        try:
            matrix, distortion = camera_model(image, info)
            color_image = self.bridge.imgmsg_to_cv2(image, desired_encoding='bgr8')
            gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
            detection = detect_chessboard(gray, self.points, matrix, distortion)
        except (CvBridgeError, cv2.error, ValueError) as exc:
            self.get_logger().warning(f'Skipping camera frame: {exc}', throttle_duration_sec=5.0)
            return

        accepted = detection is not None and detection.rms_px <= self.max_rms_px
        if accepted:
            pose = PoseStamped()
            pose.header = image.header
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = map(
                float, detection.translation_vector.ravel()
            )
            quaternion = Rotation.from_rotvec(detection.rotation_vector.ravel()).as_quat()
            pose.pose.orientation.x, pose.pose.orientation.y, pose.pose.orientation.z, pose.pose.orientation.w = map(
                float, quaternion
            )
            self.pose_publisher.publish(pose)
            status = f'Pose ready  {detection.rms_px:.2f} px RMS'
        elif detection is not None:
            status = f'Pose rejected  {detection.rms_px:.2f} px RMS'
        else:
            status = 'Chessboard not found  (11 x 8 inner corners)'
        self.get_logger().info(status, throttle_duration_sec=5.0)

        if self.preview_publisher.get_subscription_count():
            preview = color_image.copy()
            if detection is not None:
                cv2.drawChessboardCorners(preview, PATTERN_SIZE, detection.corners, True)
            if accepted:
                cv2.drawFrameAxes(
                    preview, matrix, distortion,
                    detection.rotation_vector, detection.translation_vector, self.axis_length,
                )
            color = (0, 200, 0) if accepted else (0, 165, 255)
            cv2.rectangle(preview, (0, 0), (image.width, 28), (0, 0, 0), cv2.FILLED)
            cv2.putText(preview, status, (9, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            preview_msg = self.bridge.cv2_to_imgmsg(preview, encoding='bgr8', header=image.header)
            self.preview_publisher.publish(preview_msg)


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ChessboardPoseNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
