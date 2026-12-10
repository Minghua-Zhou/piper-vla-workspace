from glob import glob
from setuptools import find_packages, setup

setup(name='piper_capture', version='0.1.0', packages=find_packages(),
      data_files=[('share/ament_index/resource_index/packages', ['resource/piper_capture']),
                  ('share/piper_capture', ['package.xml'] + glob('*.md') + glob('*.html')),
                  ('share/piper_capture/launch', glob('launch/*.py')),
                  ('share/piper_capture/config/c960-bin', ['config/c960-bin/v4l2-ctl']),
                  ('share/piper_capture/config', glob('config/*.yaml'))],
      install_requires=['setuptools'],
      entry_points={'console_scripts': [
          'piper_capture=piper_capture.cli:main',
          'chessboard_pose=piper_capture.chessboard_pose:main',
      ]})
