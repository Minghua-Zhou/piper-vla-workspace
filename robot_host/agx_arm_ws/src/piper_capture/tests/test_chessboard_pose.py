import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Header

from piper_capture.chessboard_pose import PATTERN_SIZE, camera_model, detect_chessboard, object_points


WIDTH, HEIGHT = 640, 480
SQUARE_M = 0.010
K = np.array([[392.0, 0.0, 321.5], [0.0, 391.3, 233.2], [0.0, 0.0, 1.0]])
D = np.array([-0.052, 0.054, 0.00086, -0.00047, -0.018])
FRAME = 'wrist_color_optical_frame'


def render_chessboard(rotation_vector, translation, k=K, distortion=D):
    """Project the 12 x 9 squares with a surrounding light background."""
    supersample = 3
    image = np.full((HEIGHT * supersample, WIDTH * supersample), 242, dtype=np.uint8)
    columns, rows = PATTERN_SIZE
    board_grid = np.zeros((rows + 2, columns + 2, 3), dtype=np.float64)
    board_grid[:, :, 0] = np.arange(-1, columns + 1) * SQUARE_M
    board_grid[:, :, 1] = np.arange(-1, rows + 1)[:, None] * SQUARE_M
    projected, _ = cv2.projectPoints(board_grid.reshape(-1, 3), rotation_vector, translation, k, distortion)
    grid = np.round(projected.reshape(rows + 2, columns + 2, 2) * supersample).astype(np.int32)
    for row in range(rows + 1):
        for column in range(row % 2, columns + 1, 2):
            cell = np.array([
                grid[row, column],
                grid[row, column + 1],
                grid[row + 1, column + 1],
                grid[row + 1, column],
            ])
            cv2.fillConvexPoly(image, cell, 28)
    return cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)


@pytest.mark.parametrize('roll_in_image', [0, 90, 180, 270])
@pytest.mark.parametrize('force_classic', [False, True])
def test_rotated_board_uses_the_same_physical_origin(roll_in_image, force_classic, monkeypatch):
    if force_classic:
        monkeypatch.setattr(cv2, 'findChessboardCornersSBWithMeta', lambda *_: (False, None, None))
    rotation = Rotation.from_euler('xyz', [18, -22, roll_in_image], degrees=True)
    translation = np.array([0.008, -0.006, 0.26]) - rotation.apply([0.05, 0.035, 0.0])
    image = render_chessboard(rotation.as_rotvec(), translation)

    detection = detect_chessboard(image, object_points(SQUARE_M), K, D)

    assert detection is not None
    assert detection.rms_px < 0.5
    assert np.linalg.norm(detection.translation_vector.ravel() - translation) < 0.002
    measured_rotation = Rotation.from_rotvec(detection.rotation_vector.ravel())
    assert (rotation.inv() * measured_rotation).magnitude() < np.deg2rad(1.0)


def test_blank_frame_has_no_board_pose():
    image = np.full((HEIGHT, WIDTH), 180, dtype=np.uint8)
    assert detect_chessboard(image, object_points(SQUARE_M), K, D) is None


def test_camera_model_uses_raw_k_and_all_five_distortion_parameters():
    image = Image(width=WIDTH, height=HEIGHT, header=Header(frame_id=FRAME))
    info = CameraInfo(
        width=WIDTH, height=HEIGHT, header=Header(frame_id=FRAME),
        k=K.ravel().tolist(), d=D.tolist(), distortion_model='plumb_bob',
    )

    measured_k, measured_d = camera_model(image, info)
    np.testing.assert_array_equal(measured_k, K)
    np.testing.assert_array_equal(measured_d, D)

    info.header.frame_id = 'wrist_depth_optical_frame'
    with pytest.raises(ValueError, match='same optical frame'):
        camera_model(image, info)
    info.header.frame_id = FRAME
    info.width *= 2
    with pytest.raises(ValueError, match='Image size'):
        camera_model(image, info)
    info.width = WIDTH
    info.k = [0.0] * 9
    with pytest.raises(ValueError, match='focal lengths'):
        camera_model(image, info)
