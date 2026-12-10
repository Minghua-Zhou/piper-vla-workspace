"""Passive ROS subscriber + bounded storage worker; no robot publishers/services."""
from collections import deque
from functools import partial
import json
import math
import os
from pathlib import Path
import queue
import signal
import shutil
import subprocess
import threading
import time
import uuid

from .common import data_path, write_json
from .camera_timing import SECOND_NS, global_rate_window, rate_failure_text
from .compact_sync import Synchronizer, TOPICS, COMMAND_TOPICS, INFO_TOPICS
from .streaming_dataset import CompactDataset, ParquetJournal
from .episode_control import send_episode  # Preserve the existing import entry.


def sync_options(args):
    return {key: getattr(args, key) for key in ('fps', 'max_dt_ms', 'max_action_age_ms',
        'max_gap_ms', 'time_base', 'max_clock_offset_ms', 'depth_scale_m')}


def resolve_depth_scale(args, metadata=None):
    if args.depth_scale_m is not None:
        return {'metres_per_unit': args.depth_scale_m, 'source': 'explicit --depth-scale-m'}
    if metadata is not None:
        scale = metadata.get('depth_scale', {})
        if scale.get('meters_per_unit') and (scale.get('status') == 'confirmed_wrapper_output' or metadata.get('synthetic')):
            args.depth_scale_m = float(scale['meters_per_unit'])
            return scale
    else:
        result = subprocess.run(['dpkg-query', '-W', '-f=${Version}', 'ros-jazzy-realsense2-camera'],
                                capture_output=True, text=True, timeout=5)
        if result.stdout.strip().startswith('4.58.4-'):
            args.depth_scale_m = .001
            return {'metres_per_unit': .001, 'source': 'verified RealSense ROS 4.58.4 fix_depth_scale() output, millimetres',
                    'package_version': result.stdout.strip()}
    raise ValueError('Depth scale is unconfirmed; supply verified --depth-scale-m, never guess or rescale pixels')


class StorageWorker:
    def __init__(self, args, session_id):
        self.store = CompactDataset(args.dataset, args.repo_id, args.format, args.fps,
            args.crf, args.video_preset, args.codec, synthetic=getattr(args, 'synthetic', False),
            config=sync_options(args) | {'live': True})
        # Opening an existing LeRobot collection can scan every historical
        # episode. Finish this before subscribing or accepting live frames.
        started = time.monotonic()
        print('正在准备采集写入器：' + str(self.store.root), flush=True)
        try:
            self.store.prepare_writer()
            self.journal = ParquetJournal(self.store.bundle / 'provenance/sessions' / session_id / 'events.parquet')
        except Exception:
            self.store.close()
            raise
        print(f'写入器准备完成，耗时 {time.monotonic() - started:.2f} 秒', flush=True)
        # A single FIFO preserves frame / cut ordering. Separate admission
        # budgets prevent journal batches and cuts from consuming RGB slots.
        self.queue = queue.Queue()
        self.frame_limit = args.writer_queue
        self.control_limit = self.frame_limit + 16
        self.slots = {True: threading.BoundedSemaphore(self.frame_limit),
                      False: threading.BoundedSemaphore(self.control_limit)}
        self.frame_depth = self.peak_frames = 0
        self.depth_lock = threading.Lock()
        self.segment_open = False  # producer-side, includes queued frames
        self.failed = None
        self.state = 'waiting'
        self.saved = []
        self.thread = threading.Thread(target=self.run, name='piper_storage', daemon=False)
        self.thread.start()

    def put(self, kind, value=None, *, draining=False):
        is_frame = kind == 'frame'
        closing = kind in ('finish', 'discard')
        while True:
            if self.failed:
                raise RuntimeError(self.failed)
            if closing and not self.segment_open:
                return  # Every rejection remains counted by the synchronizer.
            if self.slots[is_frame].acquire(timeout=.2 if draining else 0):
                break
            if not draining:
                budget = f'{self.frame_limit} frames' if is_frame else f'{self.control_limit} metadata items'
                raise RuntimeError(f'writer_queue_overflow: {budget} waiting; incoming={kind}, writer={self.state}')
        if is_frame:
            with self.depth_lock:
                self.frame_depth += 1
                self.peak_frames = max(self.peak_frames, self.frame_depth)
            self.segment_open = True
        elif closing:
            self.segment_open = False
        self.queue.put_nowait((kind, value))

    def run(self):
        try:
            while True:
                kind, value = self.queue.get()
                if kind == 'frame':
                    with self.depth_lock:
                        self.frame_depth -= 1
                self.slots[kind == 'frame'].release()
                try:
                    if kind == 'frame':
                        self.state = 'recording'
                        self.store.add(value)
                    elif kind in ('finish', 'discard'):
                        self.state = 'saving'
                        result = self.store.finish(discard=kind == 'discard', **value)
                        if result:
                            self.saved.append(result)
                            print('EPISODE_RESULT=' + json.dumps(result, ensure_ascii=False), flush=True)
                        self.state = 'waiting'
                    elif kind == 'events':
                        for row in value:
                            self.journal.add(row)
                    elif kind == 'shutdown':
                        result = self.store.finish(discard=True, reason='unfinished_at_exit')
                        if result:
                            print(f"会话退出，当前示范未 stop，已丢弃 {result['discarded']} 帧。", flush=True)
                        break
                finally:
                    self.queue.task_done()
        except BaseException as exc:
            self.failed = f'{type(exc).__name__}: {exc}'
            self.state = 'failed'
        finally:
            try:
                try:
                    self.journal.close()
                finally:
                    self.store.close()
            except Exception as exc:
                self.failed = self.failed or f'{type(exc).__name__}: {exc}'
                self.state = 'failed'

    def close(self):
        if not self.failed:
            self.put('shutdown', draining=True)
        self.thread.join()
        if self.failed:
            raise RuntimeError(self.failed)


def record_compact(args):
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
    from sensor_msgs.msg import Image, JointState, CameraInfo
    from geometry_msgs.msg import PoseStamped
    from tf2_msgs.msg import TFMessage

    joycon = getattr(args, 'joycon_session', False)
    scale_source = resolve_depth_scale(args)
    sync = Synchronizer(**sync_options(args), live=True)
    sync.calibration['depth_scale_verification'] = scale_source
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        raise ValueError('--seconds must be positive')
    session_id = 'capture_' + uuid.uuid4().hex
    worker = StorageWorker(args, session_id)
    bundle = worker.store.bundle
    status_path = data_path(args.status_file) if args.status_file else bundle / 'capture_status.json'
    control_path = bundle / '.control' / session_id
    control_path.mkdir(parents=True)
    stopping = threading.Event()
    unlocked = False
    problem = None
    outcome = None
    reply_on_exit = None
    active = False
    task, request_id = args.task, ''
    event_batch = []
    error = None
    ready = False
    rclpy.init()
    node = rclpy.create_node('piper_compact_recorder_' + uuid.uuid4().hex[:8])
    qos = QoSProfile(depth=8, reliability=ReliabilityPolicy.BEST_EFFORT)
    image_qos = QoSProfile(depth=16, reliability=ReliabilityPolicy.RELIABLE)
    reliable = QoSProfile(depth=64, reliability=ReliabilityPolicy.RELIABLE)
    static_qos = QoSProfile(depth=4, reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.TRANSIENT_LOCAL)
    streams = ('global_rgb', 'wrist_rgb', 'depth', 'state', 'ee_pose')

    def joycon_state(msg):
        nonlocal unlocked, problem
        unlocked = msg.data.split(':', 1)[0] in ('READY', 'ACTIVE')
        if not unlocked:
            sync.buffers['arm_command'].clear()
            sync.buffers['gripper_command'].clear()
            if active and not problem:
                problem = 'Joy-Con locked or faulted; discard this demo'
                print(problem, flush=True)

    if joycon:
        from std_msgs.msg import String
        node.create_subscription(String, '/piper/joycon/state', joycon_state, qos)

    # Measure unique delivered C960 frames, independently of the 15 Hz sampler.
    global_arrivals = deque(maxlen=256)
    global_header = 0
    def global_recent_hz(now_ns):
        return sum(sample[0] > now_ns - 2 * SECOND_NS for sample in global_arrivals) / 2

    def callback(topic, msg, transport=None):
        nonlocal global_header
        arrival = time.time_ns()
        if topic == TOPICS['global_rgb']:
            header = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
            if header > global_header:
                seq = transport.get('publication_sequence_number') if transport else None
                global_arrivals.append((arrival, header, seq))
            elif header < global_header:
                global_arrivals.clear()
            global_header = header
        row = sync.feed(topic, msg, arrival, transport=transport)
        if row is not None:
            event_batch.append(row)

    def sample_until(end_ns, draining=False):
        nonlocal problem
        for packet, reason in sync.drain(end_ns, task, request_id):
            if reason:
                problem = reason
                break
            worker.put('frame', packet, draining=draining)

    def status(state=None):
        fresh = all(sync.buffers[key] and time.time_ns() - sync.buffers[key][-1]['receive_ns'] <= 1_000_000_000
                    for key in streams)
        result = dict(status=state or ('recording' if active else worker.state),
            ready=bool(ready and fresh), active=active, episode_problem=problem, outcome=outcome, task=task, request_id=request_id,
            control_directory=str(control_path), dataset=str(bundle), pid=os.getpid(),
            supports_episode_label=True, storage_state=worker.state, queue_size=worker.queue.qsize(),
            global_unique_hz_2s=global_recent_hz(time.time_ns()),
            writer_frame_limit=worker.frame_limit, peak_queued_frames=worker.peak_frames,
            saved_episodes=len(worker.store.manifest['episodes']),
            error=worker.failed or error, updated_ns=time.time_ns())
        write_json(status_path, result)
        if status_path != bundle / 'capture_status.json':
            write_json(bundle / 'capture_status.json', result)
        return result

    for key in streams:
        topic = TOPICS[key]
        cls = Image if key in ('global_rgb', 'wrist_rgb', 'depth') else JointState if key == 'state' else PoseStamped
        if joycon and args.format == 'v3.0' and cls is Image:
            # rclpy supplies MessageInfo only when two positional arguments are required.
            def receive_image(msg, info, *, image_topic=topic):
                callback(image_topic, msg, transport=info)
            node.create_subscription(cls, topic, receive_image, image_qos)
        else:
            node.create_subscription(cls, topic, partial(callback, topic), qos)
    for topic in COMMAND_TOPICS:
        node.create_subscription(JointState, topic, lambda msg, t=topic: callback(t, msg), reliable)
    for topic in INFO_TOPICS:
        node.create_subscription(CameraInfo, topic, lambda msg, t=topic: callback(t, msg), qos)
    node.create_subscription(TFMessage, '/tf_static', lambda msg: callback('/tf_static', msg), static_qos)
    # SIGINT only requests cleanup; it cannot interrupt an official save halfway.
    previous_signals = {}
    for signum in (signal.SIGINT, signal.SIGTERM):
        previous_signals[signum] = signal.signal(signum, lambda *_: stopping.set())
    started = time.monotonic()
    last_status = started
    next_request_poll = started
    evidence_end_ns = None
    executor = rclpy.get_global_executor()
    executor.add_node(node)
    try:
        status('starting')
        while rclpy.ok() and not stopping.is_set():
            if worker.failed:
                raise RuntimeError(worker.failed)
            executor.spin_once(timeout_sec=.005)
            warmed = ('depth' in sync.calibration['cameras'] and
                      all(sync.stats[key]['messages'] >= 3 and sync.buffers[key] for key in streams))
            now_ns = time.time_ns()
            has_action = all(sync.buffers[k] for k in ('arm_command', 'gripper_command'))
            if not ready and warmed:
                ready = True
                status()
                print('COMPACT_READY=' + str(bundle), flush=True)
            if args.auto_start and not joycon and not request_id and ready and has_action:
                active, request_id = True, uuid.uuid4().hex
                sync.origin = now_ns
            if active and not problem:
                stale = [key for key in streams if now_ns - sync.buffers[key][-1]['receive_ns'] > 1_000_000_000]
                if stale:
                    problem = 'sensor_silence:' + ','.join(stale)
                else:
                    # Compare acquisition stamps on a common grid even with USB transport delay.
                    watermark = min(now_ns, *(sync.buffers[k][-1]['matched_ns'] for k in streams))
                    sample_until(watermark)
                if problem:
                    print('Episode cannot be saved; use discard: ' + problem, flush=True)
            request_files = ()
            now = time.monotonic()
            if now >= next_request_poll:
                request_files = sorted(control_path.glob('request_*.json'))
                next_request_poll = now + .02
            for file in request_files:
                reply = control_path.parent / file.name.replace('request_', 'reply_', 1)
                try:
                    request = json.loads(file.read_text())
                    command = request['command']
                    if command == 'start':
                        if active or not warmed or not has_action or (joycon and not unlocked):
                            raise ValueError('Wait for fresh observations, unlock (+) and hold target before start')
                        if any(now_ns - sync.buffers[k][-1]['receive_ns'] > 1_000_000_000 for k in streams):
                            raise ValueError('Camera or feedback offline')
                        task = request.get('task') or args.task
                        if joycon and args.format == 'v3.0':
                            from .common import canonical_task
                            task = canonical_task(task)
                            if not global_arrivals or now_ns - global_arrivals[-1][0] > sync.dt:
                                raise ValueError('C960 当前图像过旧，请等全局图像恢复后开始')
                            end = global_arrivals[-1][0]
                            gate = global_rate_window(list(global_arrivals), end - 2 * SECOND_NS, end)
                            if not gate['passed']:
                                raise ValueError('最近 2 秒：' + rate_failure_text(gate))
                        if not task.strip():
                            raise ValueError('Episode requires --task')
                        sync.reset_sampling()
                        sync.origin = now_ns
                        sync.counts.clear()
                        problem = None
                        active, request_id = True, uuid.uuid4().hex
                    elif command in ('stop', 'discard'):
                        if not active:
                            raise ValueError('No active episode')
                        finish_options = {'reason': 'operator_' + command}
                        if command == 'stop':
                            result_text = request.get('result', 'success')
                            if not isinstance(result_text, str) or not result_text.strip():
                                raise ValueError('stop 的结果需要填写非空文字')
                            finish_options['result'] = result_text.strip()
                            if 'label' in request:
                                label = request['label']
                                if not isinstance(label, str) or not label.strip():
                                    raise ValueError('stop 的标注需要填写非空文字')
                                finish_options['label'] = label.strip()
                            if joycon and args.format == 'v3.0' and args.status_file:
                                finish_options['quality_session'] = str(status_path.parent)
                            if problem or not worker.segment_open:
                                raise ValueError((problem or 'No frames yet') + '; use discard')
                            # Include the last partial transport interval before operator stop.
                            sample_until(now_ns, draining=True)
                            if problem:
                                raise ValueError(problem + '; use discard')
                            if sync.counts['valid_frames'] < 2:
                                raise ValueError('Only one frame so far; continue or discard')
                        worker.put('discard' if command == 'discard' else 'finish', finish_options, draining=True)
                        active = False
                        print('EPISODE_COUNTS=' + json.dumps(sync.counts), flush=True)
                        if joycon:
                            outcome = command
                            reply_on_exit = reply
                            if command == 'stop' and args.format == 'v3.0':
                                last_tick = sync.origin + round((sync.tick_index - 1) * SECOND_NS / sync.fps)
                                evidence_end_ns = last_tick + round(SECOND_NS / sync.fps)
                            stopping.set()
                    elif command != 'status':
                        raise ValueError('Unknown episode command')
                    result = dict(ok=True, **status())
                except (ValueError, RuntimeError) as exc:
                    result = dict(ok=False, error=str(exc))
                file.unlink()
                if reply != reply_on_exit:
                    write_json(reply, result)
            if len(event_batch) >= 256:
                worker.put('events', list(event_batch))
                event_batch.clear()
            now = time.monotonic()
            if now - last_status >= .5:
                status()
                last_status = now
            if args.seconds and now - started >= args.seconds:
                break
        # Collect the right-hand bracket after the final tick, without generating
        # additional training rows or waiting indefinitely for a disconnected camera.
        if evidence_end_ns is not None:
            deadline = time.monotonic() + .2
            while (rclpy.ok() and time.monotonic() < deadline and
                   global_arrivals and global_arrivals[-1][0] < evidence_end_ns):
                executor.spin_once(timeout_sec=.005)
    except BaseException as exc:
        error = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        active = False
        stopping.set()
        executor.remove_node(node)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        try:
            if event_batch and not worker.failed:
                # Queue drains independently; this is after subscriptions stop.
                worker.put('events', event_batch, draining=True)
            worker.close()
        finally:
            write_json(bundle / 'provenance/sessions' / session_id / 'sync_report.json', sync.report())
            final = status('failed' if error or worker.failed or (joycon and outcome is None) else 'complete')
            if reply_on_exit:
                write_json(reply_on_exit, dict(ok=final['status'] == 'complete', **final))
            if control_path.is_dir():
                shutil.rmtree(control_path)  # This session's exclusive UUID directory only.
            for signum, handler in previous_signals.items():
                signal.signal(signum, handler)


def import_bag(args):
    """Stream an existing bag directly into the official writer; source unchanged."""
    from .export import iter_messages
    episode = data_path(args.episode)
    metadata = json.loads((episode / 'episode.json').read_text())
    if metadata.get('status') != 'complete':
        raise ValueError('Only a cleanly completed bag can be imported')
    args.synthetic = bool(metadata.get('synthetic', False))
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0):
        raise ValueError('--seconds must be positive')
    if not math.isfinite(args.start_offset) or args.start_offset < 0:
        raise ValueError('--start-offset must be finite and non-negative')
    task = args.task or metadata.get('task', '')
    if not task.strip():
        raise ValueError('Task text is missing')
    scale_source = resolve_depth_scale(args, metadata)
    sync = Synchronizer(**sync_options(args))
    sync.calibration['depth_scale_verification'] = scale_source
    session_id = 'import_' + uuid.uuid4().hex
    store = CompactDataset(args.dataset, args.repo_id, args.format, args.fps,
        args.crf, args.video_preset, args.codec, args.synthetic, sync_options(args))
    for previous in (store.bundle / 'provenance/sessions').glob('*/sync_report.json'):
        old = json.loads(previous.read_text())
        if (old.get('source') == str(episode) and old.get('start_offset_s', 0) == args.start_offset
                and old.get('scope_seconds') == args.seconds and old.get('counts', {}).get('valid_frames', 0)):
            store.close()
            raise ValueError('This source time window was already imported; refusing duplicate RGB episodes. Use a separate dataset for a revised export.')
    journal = ParquetJournal(store.bundle / 'provenance/sessions' / session_id / 'events.parquet')
    first_receive = None
    last_receive = 0
    try:
        for _, topic, received, msg, _ in iter_messages(episode):
            if first_receive is None:
                first_receive = received
            relative_s = (received - first_receive) / 1e9
            if relative_s < args.start_offset:
                if msg is not None and (topic in INFO_TOPICS or topic == '/tf_static'):
                    sync.feed(topic, msg, received)
                continue
            if args.seconds and relative_s > args.start_offset + args.seconds:
                break
            last_receive = received
            if msg is not None:
                before = len(sync.boundaries)
                row = sync.feed(topic, msg, received)
                if row:
                    journal.add(row)
                if len(sync.boundaries) != before:
                    store.finish(reason=sync.boundaries[-1]['reason'])
            for packet, reason in sync.drain(sync.watermark(received), task, session_id):
                if reason:
                    store.finish(reason=reason)
                else:
                    store.add(packet)
        for packet, reason in sync.drain(sync.watermark(last_receive), task, session_id):
            store.finish(reason=reason) if reason else store.add(packet)
        store.finish(reason='source_end')
    finally:
        journal.close()
        store.close()
        report = sync.report() | dict(source=str(episode), synthetic=args.synthetic,
            scope_seconds=args.seconds, start_offset_s=args.start_offset, last_receive_ns=last_receive)
        write_json(store.bundle / 'provenance/sessions' / session_id / 'sync_report.json', report)
    print(json.dumps(dict(dataset=str(store.bundle), episodes=len(store.manifest['episodes']),
        frames=sum(ep['frames'] for ep in store.manifest['episodes']), report=report), ensure_ascii=False, indent=2))
    if not store.manifest['episodes']:
        raise ValueError('No valid training episode was produced; inspect provenance sync_report.json; feedback was not substituted for action')
