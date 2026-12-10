"""Configure the selected C960 by its persistent device path and available UVC controls."""
from pathlib import Path
import re
import subprocess

import yaml
from ament_index_python.packages import get_package_share_directory


def config_path():
    return Path(get_package_share_directory('piper_capture')) / 'config/c960.yaml'


def parameters():
    return yaml.safe_load(config_path().read_text())['/piper/global/c960']['ros__parameters']


def apply_controls(params):
    device = str(Path(params['video_device']).resolve(strict=True))
    command = ['/usr/bin/v4l2-ctl', '--device', device]
    listed = subprocess.check_output(command + ['--list-ctrls'], text=True)
    controls = set(re.findall(r'^\s*(\w+)\s+0x[0-9a-fA-F]+', listed, re.M))
    aliases = {}

    def resolve(old, current):
        name = next((k for k in (current, old) if k in controls), None)
        if name is None:
            raise RuntimeError(f'C960 does not expose {current} or {old} on {device}')
        aliases['PIPER_C960_' + old] = name
        return name

    def read(names):
        reply = subprocess.check_output(command + ['--get-ctrl=' + ','.join(names)], text=True)
        return {key: int(value) for key, value in re.findall(r'(\w+):\s*(-?\d+)', reply)}

    modes, values = {}, {}
    for auto, old, current, manual, old_value, current_value, enabled in (
        ('autoexposure', 'exposure_auto', 'auto_exposure', 'exposure',
         'exposure_absolute', 'exposure_time_absolute', 3),
        ('auto_white_balance', 'white_balance_temperature_auto', 'white_balance_automatic',
         'white_balance', 'white_balance_temperature', 'white_balance_temperature', 1),
        ('autofocus', 'focus_auto', 'focus_automatic_continuous', 'focus',
         'focus_absolute', 'focus_absolute', 1),
    ):
        mode = resolve(old, current)
        modes[mode] = enabled if params[auto] else int(auto == 'autoexposure')
        setting = resolve(old_value, current_value)
        if not params[auto] and params[manual] != -1:
            values[setting] = params[manual]

    if 'exposure_dynamic_framerate' in controls:
        modes['exposure_dynamic_framerate'] = 0
    # Some manual values remain inactive until the mode change completes.
    for group in (modes, values):
        if group:
            previous = read(group)
            for name, value in group.items():
                if previous.get(name) != value:
                    subprocess.run(command + ['--set-ctrl', f'{name}={value}'], check=True)
    expected = modes | values
    actual = read(expected)
    if actual != expected:
        raise RuntimeError(f'C960 control readback {actual}, expected {expected}')
    return device, aliases, actual
