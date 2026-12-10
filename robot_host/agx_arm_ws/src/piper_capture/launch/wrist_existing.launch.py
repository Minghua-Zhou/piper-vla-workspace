"""Launch the D405 with the site camera profile and reliable RGB/depth publishers."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import OpaqueFunction
from launch.launch_description_sources import load_python_launch_file_as_module

from piper_capture.wrist_settings import EXPOSURE_US, GAIN


def generate_launch_description():
    driver_path = Path(get_package_share_directory('realsense2_camera')) / 'launch' / 'rs_launch.py'
    driver = load_python_launch_file_as_module(driver_path)
    defaults = {
        'camera_namespace': 'piper', 'camera_name': 'wrist', 'serial_no': '_261122272483',
        'enable_color': 'true', 'enable_depth': 'true', 'initial_reset': 'true',
        'depth_module.color_format': 'RGB8', 'depth_module.color_profile': '640x480x30',
        'depth_module.depth_profile': '640x480x30', 'depth_module.enable_auto_exposure': 'false',
        'depth_module.exposure': str(EXPOSURE_US), 'depth_module.gain': str(GAIN),
    }
    arguments = [dict(arg, default=defaults.get(arg['name'], arg['default']))
                 for arg in driver.configurable_parameters]
    params = driver.set_configurable_parameters(arguments)
    # RealSense registers these as node parameters, outside its launch argument list.
    params.update(color_qos='DEFAULT', depth_qos='DEFAULT')
    return LaunchDescription(driver.declare_configurable_parameters(arguments) + [
        OpaqueFunction(function=driver.launch_setup, kwargs={'params': params}),
    ])
