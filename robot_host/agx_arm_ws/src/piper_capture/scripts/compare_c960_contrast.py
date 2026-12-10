"""Photograph C960 contrast levels or the complete image-settings grid."""
import argparse
from datetime import datetime
from itertools import product
from math import prod
from pathlib import Path
import subprocess
import time

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.qos import qos_profile_sensor_data
from rclpy.wait_for_message import wait_for_message
from sensor_msgs.msg import Image
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid', action='store_true', help='拍摄五个参数的全部组合')
    args = parser.parse_args()
    config = Path(__file__).resolve().parents[1] / 'config/c960.yaml'
    device = yaml.safe_load(config.read_text())['/piper/global/c960']['ros__parameters']['video_device']
    if not Path(device).exists():
        raise SystemExit(f'无法访问 C960 视频设备 {device}')
    ctl = ['v4l2-ctl', '-d', device]

    def read_controls(names):
        output = subprocess.check_output(ctl + ['--get-ctrl=' + ','.join(names)], text=True)
        values = {}
        for line in output.splitlines():
            name, value = line.strip().split(':', 1)
            values[name] = int(value.split()[0])
        return values

    def set_controls(settings):
        assignments = ','.join(f'{name}={value}' for name, value in settings.items())
        subprocess.run(ctl + ['--set-ctrl=' + assignments], check=True)

    levels = {'contrast': (20, 35, 45, 57, 60, 70, 85)}
    if args.grid:
        if read_controls(['auto_exposure'])['auto_exposure'] != 1:
            raise SystemExit('组合拍摄需要手动曝光。请先用 piper_c960_calibrate.sh --camera 启动相机。')
        levels = {
            'exposure_time_absolute': (30, 40, 60),
            'gamma': (165, 214, 245),
            'contrast': (35, 60, 80),
            'sharpness': (32, 50, 64),
            'saturation': (60, 80, 100),
        }
    original = read_controls(levels)
    if not args.grid:
        levels['contrast'] = sorted({*levels['contrast'], original['contrast']})
    prefix = 'grid' if args.grid else 'contrast'
    directory = Path.home() / 'pan1/c960_test' / (prefix + datetime.now().strftime('_%Y%m%d_%H%M%S'))
    bridge = CvBridge()
    rclpy.init()
    node = rclpy.create_node('c960_contrast_photos')
    try:
        def next_frame():
            ok, msg = wait_for_message(Image, node, '/piper/global/image_raw',
                                       qos_profile=qos_profile_sensor_data, time_to_wait=5)
            if not ok:
                raise SystemExit('没有收到全局图像。请先启动 C960 相机节点。')
            return bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

        next_frame()
        directory.mkdir(parents=True)
        print(directory, flush=True)
        try:
            total = prod(len(values) for values in levels.values())
            for i, values in enumerate(product(*levels.values()), start=1):
                settings = dict(zip(levels, values))
                set_controls(settings)
                time.sleep(0.6)
                actual = read_controls(levels)
                if actual != settings:
                    raise SystemExit(f'C960 读回 {actual}，预期 {settings}')
                if args.grid:
                    exposure, gamma, contrast, sharpness, saturation = values
                    filename = (f'{i:03d}_exp{exposure}_gamma{gamma}_contrast{contrast}'
                                f'_sharp{sharpness}_sat{saturation}.png')
                else:
                    filename = f'contrast_{values[0]:03d}.png'
                path = directory / filename
                if not cv2.imwrite(str(path), next_frame()):
                    raise OSError(f'写入失败 {path}')
                print(f'[{i}/{total}] {path.name}', flush=True)
        finally:
            set_controls(original)
            print(f'已恢复拍摄前的设置 {original}', flush=True)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
