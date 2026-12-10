"""Inspect PiPER locks and optionally stop one verified idle compact recorder."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import time


PAN1 = Path(__file__).resolve().parent
CONTROL_LOCK = PAN1 / "piper_dualsense_logs/.control.lock"


def lock_state(path):
    try:
        with path.open("rb") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return "被占用"
            return "空闲"
    except FileNotFoundError:
        return "文件不存在"


def read_json(path):
    return json.loads(path.read_text())


def verify_holder(pid, dataset):
    proc = Path("/proc") / str(pid)
    argv = os.fsdecode((proc / "cmdline").read_bytes()).split("\0")
    if not any(argv[i:i+3] == ["-m", "piper_capture.cli", "compact-record"]
               for i in range(len(argv))):
        raise ValueError("PID 与 compact 采集器命令不符")
    if "--dataset" not in argv or argv[argv.index("--dataset") + 1] != str(dataset):
        raise ValueError("采集器命令行与集合路径不符")
    lock = dataset / ".writer.lock"
    for fd in (proc / "fd").iterdir():
        try:
            if fd.samefile(lock):
                info = (proc / "fdinfo" / fd.name).read_text().splitlines()
                if any(line.startswith("lock:") and {"FLOCK", "WRITE"} <= set(line.split())
                       for line in info):
                    return
        except FileNotFoundError:
            continue
    raise ValueError("无法证实该 PID 持有这个集合的写入锁")


def release_idle(dataset, pid):
    # Pin process identity across the checks and signal, even if its PID is reused.
    pidfd = os.pidfd_open(pid)
    try:
        verify_holder(pid, dataset)
        status = read_json(dataset / "capture_status.json")
        manifest = read_json(dataset / "manifest.json")
        age = (time.time_ns() - status["updated_ns"]) / 1e9
        if (status["pid"] != pid or not 0 <= age < 5 or status["status"] != "waiting"
                or status["active"] is not False or status["storage_state"] != "waiting"
                or status["queue_size"] != 0 or status.get("error")):
            raise ValueError("采集器未确认空闲，或心跳已过期")
        control_dir = Path(status["control_directory"])
        if (not control_dir.is_dir() or any(control_dir.glob("request_*.json"))
                or manifest["status"] != "ready" or manifest.get("pending")
                or any((dataset / ".pending").glob("*"))):
            raise ValueError("会话目录、待处理命令或未提交数据需要检查")
        if lock_state(CONTROL_LOCK) != "空闲":
            raise ValueError("机械臂控制锁未确认空闲，请先在原终端正常结束会话")
        signal.pidfd_send_signal(pidfd, signal.SIGINT)
    finally:
        os.close(pidfd)
    print(f"已通知空闲采集器 {pid} 正常退出。", flush=True)
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if lock_state(dataset / ".writer.lock") == "空闲":
            print("已验证数据集写入锁释放。")
            return
        time.sleep(0.25)
    raise ValueError("30 秒内未观察到写入锁释放，请查看采集日志")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path,
                        default=os.getenv("JOYCON_DATASET", PAN1 / "piper_data/datasets/piper_vla_v2_test"))
    parser.add_argument("--release-idle", action="store_true", help="核验后释放空闲采集器")
    args = parser.parse_args()
    dataset = args.dataset.expanduser().resolve()
    writer = lock_state(dataset / ".writer.lock")
    print(f"集合 {dataset}\n写入锁 {writer}\n控制锁 {lock_state(CONTROL_LOCK)}")
    status_file = dataset / "capture_status.json"
    if status_file.exists():
        s = read_json(status_file)
        age = (time.time_ns() - s["updated_ns"]) / 1e9
        print(f"最近状态 PID={s['pid']}  status={s['status']}  active={s['active']}  "
              f"storage={s['storage_state']}  queue={s['queue_size']}  心跳距今={age:.1f} 秒")
        if s.get("episode_problem") or s.get("error"):
            print("采集异常", s.get("episode_problem") or s.get("error"))
    manifest = dataset / "manifest.json"
    if manifest.exists():
        m = read_json(manifest)
        print(f"集合状态 {m['status']}  已提交 {len(m['episodes'])} 条")
    if args.release_idle and writer == "被占用":
        if not status_file.exists():
            raise ValueError("缺少采集状态文件，无法确认持锁进程")
        release_idle(dataset, s["pid"])


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"检查未完成：{exc}")
