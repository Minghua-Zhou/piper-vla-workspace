import os
import subprocess
from piper_capture.c960_settings import apply_controls, config_path, parameters
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def start(context):
    params = parameters()
    params.update(image_width=int(LaunchConfiguration('width').perform(context)),
                  image_height=int(LaunchConfiguration('height').perform(context)),
                  framerate=float(LaunchConfiguration('fps').perform(context)))
    stable = params['video_device']
    device, aliases, actual = apply_controls(params)
    params['video_device'] = device
    subprocess.run(['/usr/bin/v4l2-ctl', '--device', device, '--set-ctrl',
                    'hue=0,gamma=214,power_line_frequency=1,backlight_compensation=1,zoom_absolute=0'],
                   check=True)
    print(f'C960 locked controls {actual}', flush=True)
    shim = str(config_path().parent / 'c960-bin')
    calibration = LaunchConfiguration('camera_info_url').perform(context)
    if calibration:
        params['camera_info_url'] = calibration
    print('C960 identity: ' + stable + ' -> ' + params['video_device'])
    return [Node(package='usb_cam', executable='usb_cam_node_exe', name='c960',
                 namespace='/piper/global', output='screen', parameters=[params],
                 additional_env={**aliases, 'PATH': shim + os.pathsep + os.environ['PATH']})]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument('camera_info_url', default_value=''),
                              DeclareLaunchArgument('width', default_value='640'),
                              DeclareLaunchArgument('height', default_value='480'),
                              DeclareLaunchArgument('fps', default_value='30'),
                              OpaqueFunction(function=start)])
