"""Two local RGB windows subscribing to the existing ROS image topics only."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

from .common import STREAMS, enhance_wrist_rgb, stamp_ns, write_json

CAMERAS = (('wrist_rgb', 'PiPER - Wrist D405 RGB'), ('global_rgb', 'PiPER - Overview C960 RGB'))


def require_display():
    if not (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        raise RuntimeError('双相机预览需要本机图形桌面 DISPLAY/WAYLAND_DISPLAY；未发送回零命令')


def window_type():
    # Import Qt lazily, so recording/export and lifecycle tests do not need a GUI.
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QImage, QPixmap
    from PyQt5.QtWidgets import QLabel, QMainWindow, QVBoxLayout, QWidget
    from cv_bridge import CvBridge

    class CameraWindow(QMainWindow):
        def __init__(self, title):
            super().__init__()
            self.setWindowTitle(title)
            self.resize(640, 520)
            self.bridge = CvBridge()
            self.picture = QLabel('Waiting for RGB image…')
            self.picture.setAlignment(Qt.AlignCenter)
            self.picture.setMinimumSize(160, 120)
            self.picture.setStyleSheet('background: #16191d; color: #ffffff;')
            self.status = QLabel('Waiting')
            self.status.setWordWrap(True)
            self.status.setMinimumHeight(45)
            widget = QWidget()
            layout = QVBoxLayout(widget)
            layout.addWidget(self.picture, 1)
            layout.addWidget(self.status)
            self.setCentralWidget(widget)
            self.pixmap = None
            self.rendered_stamp = None
            self.on_close = lambda: None

        def show_message(self, message, key=None):
            rgb = self.bridge.imgmsg_to_cv2(message, desired_encoding='rgb8')
            if key == 'wrist_rgb':
                rgb = enhance_wrist_rgb(rgb)
            h, w, _ = rgb.shape
            # QImage owns a copy; the ROS message can be released immediately.
            qimage = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy()
            self.pixmap = QPixmap.fromImage(qimage)
            self.rendered_stamp = stamp_ns(message)
            self.fit_image()

        def fit_image(self):
            if self.pixmap is not None:
                self.picture.setPixmap(self.pixmap.scaled(self.picture.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

        def resizeEvent(self, event):
            super().resizeEvent(event)
            self.fit_image()

        def closeEvent(self, event):
            self.on_close()
            super().closeEvent(event)

    return CameraWindow


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--status-file', type=Path, required=True)
    parser.add_argument('--phase-file', type=Path, required=True)
    args = parser.parse_args(argv)
    require_display()
    from PyQt5.QtCore import QTimer
    from PyQt5.QtWidgets import QApplication
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import Image

    app = QApplication.instance() or QApplication([sys.argv[0]])
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('piper_capture_camera_preview_' + str(os.getpid()))
    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE)
    Window = window_type()
    windows, latest, received, counts = {}, {}, {}, {}
    phase, error = 'Preparing cameras', None
    exit_code = [0]
    stop = [False]

    def close():
        stop[0] = True
        app.quit()

    def receive(key, message):
        latest[key] = message
        received[key] = time.monotonic()
        counts[key] = counts.get(key, 0) + 1

    for i, (key, title) in enumerate(CAMERAS):
        window = Window(title)
        window.on_close = close
        screen = app.primaryScreen().availableGeometry()
        width = min(800, max(300, (screen.width() - 60) // 2))
        window.resize(width, min(620, max(300, screen.height() - 100)))
        window.move(screen.x() + 20 + i * (width + 15), screen.y() + 40)
        window.show()
        windows[key] = window
        node.create_subscription(Image, STREAMS[key], lambda msg, k=key: receive(k, msg), qos)

    last_status = [0.0]

    def refresh():
        nonlocal phase, error
        if stop[0]:
            return
        try:
            if not rclpy.ok():
                raise RuntimeError('ROS context closed')
            for _ in range(4):
                rclpy.spin_once(node, timeout_sec=0)
            try:
                phase = json.loads(args.phase_file.read_text()).get('phase', phase)
            except (FileNotFoundError, ValueError):
                pass
            now = time.monotonic()
            for key, window in windows.items():
                message = latest.pop(key, None)
                if message is not None:
                    window.show_message(message, key)
                age = now - received[key] if key in received else None
                text = 'Waiting for RGB' if age is None else f'Received {age:.2f}s ago | header: {window.rendered_stamp}'
                window.status.setText(f'{phase}\n{STREAMS[key]} | {text}')
                window.status.setStyleSheet('color: #b00020;' if age is None or age > 1 else 'color: #146b32;')
            if now - last_status[0] >= .2:
                write_json(args.status_file, {'status': 'ready' if all(k in received for k in windows) else 'waiting',
                    'updated_monotonic': now, 'phase': phase, 'streams': {
                        k: {'topic': STREAMS[k], 'received_monotonic': received.get(k),
                            'header_stamp_ns': w.rendered_stamp, 'frames': counts.get(k, 0)} for k, w in windows.items()}})
                last_status[0] = now
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
            exit_code[0] = 2
            print('Camera preview error: ' + error, file=sys.stderr, flush=True)
            close()

    timer = QTimer()
    timer.timeout.connect(refresh)
    timer.start(33)
    signal.signal(signal.SIGINT, lambda *unused: close())
    signal.signal(signal.SIGTERM, lambda *unused: close())
    try:
        app.exec_()
    finally:
        timer.stop()
        stop[0] = True
        write_json(args.status_file, {'status': 'closed', 'error': error, 'updated_monotonic': time.monotonic()})
        for window in windows.values():
            window.close()
        node.destroy_node()
        rclpy.try_shutdown()
    return exit_code[0]


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2)
