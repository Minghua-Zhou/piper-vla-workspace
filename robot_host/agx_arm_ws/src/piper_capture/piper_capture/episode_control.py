"""Recorder control over local files; standard library only, no ROS/video stack."""
import json
import os
from pathlib import Path
import time
import uuid

from .common import data_path, write_json


def send_episode(args):
    request = dict(command=args.operation, task=getattr(args, 'task', None))
    if request['task'] is not None and args.operation != 'start':
        raise ValueError('--task 用于 start 指定任务；stop 的示范标注请用 --label')
    label = getattr(args, 'label', None)
    if label is not None:
        if args.operation != 'stop' or not label.strip():
            raise ValueError('--label 仅用于 stop，且需要填写非空文字')
        request['label'] = label.strip()
    result_text = getattr(args, 'result', None)
    if result_text is not None:
        if args.operation != 'stop' or not result_text.strip():
            raise ValueError('--result 仅用于 stop，且需要填写非空文字')
        request['result'] = result_text.strip()
    bundle = data_path(args.dataset)
    manifest = json.loads((bundle / 'capture_status.json').read_text())
    path = Path(manifest['control_directory'])
    if manifest['status'] in ('complete', 'failed') or not path.is_dir():
        raise ValueError('Recorder is not running/ready; start the recording service first')
    if label is not None and not manifest.get('supports_episode_label'):
        raise ValueError('当前录制进程是旧版。此次 stop 尚未提交；新版 joyrecord 会话支持 --label。')
    token = uuid.uuid4().hex
    write_json(path / ('request_' + token + '.json'), request)
    reply = path.parent / ('reply_' + token + '.json')
    while not reply.is_file() and path.is_dir():
        # Saving a v3 shard can outlast the refresh interval.
        os.kill(manifest["pid"], 0)
        time.sleep(.02)
    if not reply.is_file():
        raise RuntimeError('Recorder did not answer; inspect capture_status.json')
    result = json.loads(reply.read_text())
    reply.unlink()
    brief = getattr(args, 'brief', False)
    if not brief:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result.get('ok'):
        raise ValueError(result.get('error', 'Episode operation failed'))
    if brief:
        if args.operation == 'start':
            print('正在录制  ' + result.get('task', ''))
        elif args.operation == 'stop':
            print(f'示范已保存，集合共 {result["saved_episodes"]} 条。')
        elif args.operation == 'discard':
            print('本条示范已丢弃。')
        else:
            state = '录制中' if result.get('active') else ('等待开始' if result.get('ready') else '准备中')
            print(f'{state}，已保存 {result["saved_episodes"]} 条。')
            if result.get('episode_problem'):
                print(result['episode_problem'])
    return result
