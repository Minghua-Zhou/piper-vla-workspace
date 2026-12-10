# 本机 PiPER 适配入口

此目录是上游提交 `dd9797518609c3d3336734581fac6ee0d7ffdc1b` 的核心源码快照，来源及每个 Git blob 哈希见 `UPSTREAM_SNAPSHOT.json`。它不是完整 git clone：当前 shell 无 GitHub DNS，已经通过已连接 GitHub 接口下载全部 35 个非 Learning_Model 的文本源码/文档/模型描述；B601 二进制网格、媒体和未使用的训练子项目没有下载。

PiPER 实现在 [piper_joycon](../../agx_arm_ws/src/piper_joycon/README.md)。完整手册在 [工作区手册](../../joycon_ws/docs/PiPER机器人宿主机工程说明.html#teleop)。默认 PiPER 入口不依赖此快照中的 B601 SDK 或模型网格。

不要把 examples/0 的电机写零、examples/4–6 的使能/回中流程套到 PiPER 上。本次没有运行这些入口。PiPER 用现有官方 ROS 驱动、自己的 URDF 和完整七维关节目标；相机/动作记录继续由 piper_capture 实现。

为网络正常的本机终端预备了 `agx_arm_ws/src/piper_joycon/scripts/download_upstream.sh`：在独立的 `pan1/upstream_full/` 下下载两个固定提交的完整 Git 仓库，不覆盖这些经过核验的快照，不安装/执行上游硬件代码。适配运行无需这一步。
