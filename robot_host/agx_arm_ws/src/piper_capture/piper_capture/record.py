"""ROS graph snapshots and a rosbag2 subprocess. No command publishers/services."""
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import uuid

from .common import DATA_ROOT, STREAMS, data_path, write_json

REGEX = r'^(/feedback/.*|/control/.*|/piper/(global|wrist)/.*|/tf|/tf_static|/clock|/parameter_events)$'
EXCLUDE = r'(/compressed(/|$)|/compressedDepth(/|$)|/theora(/|$)|/points$)'


def graph_snapshot(wait=2):
    import rclpy
    rclpy.init()
    node = rclpy.create_node('piper_capture_inspect_' + uuid.uuid4().hex[:8])
    try:
        end = time.monotonic() + wait
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
        topics = {}
        for name, types in node.get_topic_names_and_types():
            if re.match(REGEX, name) and not re.search(EXCLUDE, name):
                topics[name] = {'types': types, 'publishers': [
                    {'node': e.node_namespace.rstrip('/') + '/' + e.node_name,
                     'reliability': str(e.qos_profile.reliability),
                     'durability': str(e.qos_profile.durability)}
                    for e in node.get_publishers_info_by_topic(name)]}
        return topics
    finally:
        node.destroy_node()
        rclpy.shutdown()


def record(args):
    if not args.task.strip():
        raise ValueError('--task must not be blank')
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        raise ValueError('--seconds must be positive; omit for Ctrl-C recording')
    episode_id = args.episode_id or dt.datetime.now().strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:6]
    if not re.fullmatch(r'[\w.-]+', episode_id) or episode_id in ('.', '..'):
        raise ValueError('episode-id must be a directory name')
    root = data_path(getattr(args, 'data_root', DATA_ROOT))
    episode = root / episode_id
    episode.mkdir(parents=True, exist_ok=False)
    print('EPISODE=' + str(episode), flush=True)
    topics = graph_snapshot()
    missing = [t for k, t in STREAMS.items() if k != 'aligned_depth' and not topics.get(t, {}).get('publishers')]
    meta = {'schema_version': 1, 'episode_id': episode_id, 'task': args.task,
            'status': 'preflight', 'topics_at_start': topics, 'missing_publishers': missing,
            'data_root': str(root), 'record_time_base': 'rosbag2 receive timestamp, ROS system clock (no --use-sim-time)',
            'control_policy': 'passive recording only; no publishers or service clients',
            'global_device_by_id': '/dev/v4l/by-id/usb-EMEET_EMEET_SmartCam_C960_4K_A260920000500725-video-index0',
            'global_device_resolved': os.path.realpath('/dev/v4l/by-id/usb-EMEET_EMEET_SmartCam_C960_4K_A260920000500725-video-index0')}
    write_json(episode / 'episode.json', meta)
    if missing and not args.allow_missing:
        meta['status'] = 'preflight_failed'
        write_json(episode / 'episode.json', meta)
        raise RuntimeError('Missing publishers (use --allow-missing for observation debugging): ' + ', '.join(missing))
    # Read-only parameter snapshots include use_sim_time, camera profiles and depth driver version.
    for node, name in [('/piper/wrist', 'wrist'), ('/piper/global/c960', 'global'),
                       ('/agx_arm_ctrl_single_node', 'arm')]:
        result = subprocess.run(['ros2', 'param', 'dump', node], capture_output=True, text=True, timeout=20)
        (episode / f'{name}_parameters.yaml').write_text(result.stdout + '\n# stderr: ' + result.stderr.replace('\n', '\n# '))
    # This exact installed wrapper was verified to scale outgoing Z16 to millimetres.
    version = subprocess.run(['dpkg-query', '-W', '-f=${Version}', 'ros-jazzy-realsense2-camera'],
                             capture_output=True, text=True).stdout.strip()
    meta['realsense_ros_package_version'] = version
    if version.startswith('4.58.4-'):
        meta['depth_scale'] = {'meters_per_unit': 0.001, 'status': 'confirmed_wrapper_output',
            'applies_to': ['16UC1'],
            'source': 'https://github.com/realsenseai/realsense-ros/blob/4.58.4/realsense2_camera/src/base_realsense_node.cpp',
            'reason': 'fix_depth_scale() converts sensor units to meter_to_mm=0.001 before publishing; ROS values are preserved'}
    else:
        meta['depth_scale'] = {'meters_per_unit': None, 'status': 'unconfirmed_version; supply exporter --depth-scale-m'}
    cmd = ['ros2', 'bag', 'record', '-s', 'mcap', '--storage-preset-profile', 'zstd_fast',
           '-o', str(episode / 'bag'), '--regex', REGEX, '--exclude-regex', EXCLUDE,
           '--include-unpublished-topics', '--polling-interval', '100',
           '--max-cache-size', '268435456', '--disable-keyboard-controls',
           '--node-name', 'piper_recorder_' + uuid.uuid4().hex[:6]]
    meta.update(status='recording', start_time_ns=time.time_ns(),
                start_utc=dt.datetime.now(dt.timezone.utc).isoformat(), recorder_command=cmd)
    write_json(episode / 'episode.json', meta)
    interrupted = False
    with (episode / 'recorder.log').open('w') as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            print('Recording; Ctrl-C to finish. Log: ' + str(episode / 'recorder.log'), flush=True)
            deadline = time.monotonic() + args.seconds if args.seconds else float('inf')
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.1)
        except KeyboardInterrupt:
            interrupted = True
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGINT)
            try:
                rc = proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                rc = proc.wait(timeout=10)
            meta.update(end_time_ns=time.time_ns(), end_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                        recorder_return_code=rc, stopped_by='Ctrl-C' if interrupted else 'duration/process',
                        status='complete' if rc == 0 and (episode / 'bag/metadata.yaml').exists() else 'recorder_failed')
            write_json(episode / 'episode.json', meta)
    print('Saved ' + str(episode), flush=True)
    if meta['status'] != 'complete':
        raise RuntimeError('Recorder failed; inspect ' + str(episode / 'recorder.log'))
    from .export import inspect_bag
    report = inspect_bag(episode)
    print(json.dumps(report['message_counts'], indent=2))
    return episode
