from glob import glob
from setuptools import find_packages, setup

setup(
    name='piper_dualsense', version='0.2.0', packages=find_packages(exclude=['tests']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/piper_dualsense']),
        ('share/piper_dualsense', ['package.xml']),
        ('share/piper_dualsense/config', glob('config/*.json')),
    ],
    install_requires=['setuptools'], zip_safe=True,
    maintainer='minghuaz', maintainer_email='zzzmh63@gmail.com',
    description='DualSense joint teleoperation with feedback checks for PiPER',
    license='Apache-2.0',
    entry_points={'console_scripts': ['teleop=piper_dualsense.cli:main']},
)
