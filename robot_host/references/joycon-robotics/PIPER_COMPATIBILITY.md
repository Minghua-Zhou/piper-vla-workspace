# 本机适配说明

保存了固定提交 `3e37ebfdf1db88fe4ecaa7018ae9c8c49efcde0e` 的全部 Python 包源码与安装元数据/说明/许可证；哈希见 `UPSTREAM_SNAPSHOT.json`。不是完整 git clone，未下载上游内核/DKMS 子树或媒体。

源码中的 `constants._match_p0/_match_p1` 只接受 `9c:54:` / `98:b6:` 及更窄的地址前缀；`joyconrobotics.py` 和 `joycon.py` 会据此拒绝其他蓝牙地址。其多 HID 读线程和异常后继续复用旧位姿的方式，也没有直接作为 PiPER 输入安全依据。

因此保留原始源码用于追溯，PiPER 适配使用独立的 `piper_joycon/hid_input.py`，读取内核 Nintendo 驱动提供的右 Joy-Con 0x30 数据，使用静止零偏、真实报告新鲜度和相对姿态。没有修改原来的地址限制，没有运行上游 make install/DKMS 脚本。
