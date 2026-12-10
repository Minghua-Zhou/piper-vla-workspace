"""Stop the C960 ROS node, select a stationary tabletop target, and calibrate focus."""
from pathlib import Path
import re
from statistics import median
import subprocess
import time

import cv2
import yaml


def main():
    path = Path(__file__).resolve().parents[1] / 'config/c960.yaml'
    original = path.read_text()
    params = yaml.safe_load(original)['/piper/global/c960']['ros__parameters']
    device = params['video_device']
    ctl = ['v4l2-ctl', '-d', device]

    def set_ctrl(control, value):
        subprocess.run(ctl + ['--set-ctrl', f'{control}={value}'], check=True)

    camera = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not camera.isOpened():
        raise SystemExit('请先退出 record 和 C960 节点，并检查 C960 连接。')
    try:
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, params['image_width'])
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, params['image_height'])
        camera.set(cv2.CAP_PROP_FPS, params['framerate'])
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        def frame():
            ok, image = camera.read()
            if not ok:
                raise RuntimeError('C960 无图像，请检查是否被其他进程占用')
            return image

        set_ctrl('auto_exposure', 1)
        set_ctrl('exposure_time_absolute', params['exposure'])
        set_ctrl('sharpness', params['sharpness'])
        def score(position):
            set_ctrl('focus_absolute', position)
            end = time.monotonic() + .6
            while time.monotonic() < end:
                frame()  # Drain frames while the lens settles.
            scores = []
            for _ in range(5):
                roi = frame()[y:y+h, x:x+w]
                gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                scores.append(cv2.Laplacian(gray, cv2.CV_32F).var())
            return median(scores)

        saved = False
        set_ctrl('focus_automatic_continuous', 0)
        try:
            set_ctrl('focus_absolute', 400)
            for _ in range(20):
                image = frame()
            print('框选静止的方块、容器或其他目标，框内包含物体边缘。按 Enter 开始，按 c 取消。', flush=True)
            x, y, w, h = cv2.selectROI('C960 focus target', image)
            cv2.destroyAllWindows()
            if not w or not h:
                return
            print('正在测试焦点 352–448，请保持物体静止。', flush=True)
            best = max(range(352, 449, 4), key=score)
            set_ctrl('focus_absolute', best)
            updated = re.sub(r'(?m)^(    autofocus: ).*$', r'\g<1>false', original)
            updated = re.sub(r'(?m)^(    focus: ).*$', rf'\g<1>{best}', updated)
            path.write_text(updated)
            saved = True
            print(f'已将所选物体的焦点 {best} 写入 {path}')
        finally:
            if not saved:
                set_ctrl('focus_automatic_continuous', int(params['autofocus']))
                if not params['autofocus']:
                    set_ctrl('focus_absolute', params['focus'])
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
