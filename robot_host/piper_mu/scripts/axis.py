import sys
import time
import numpy as np
import mujoco
import mujoco.viewer

# 修改为你的场景路径
model_path = "/home/minghuaz/pan1/mujoco_menagerie/agilex_piper/myscene.xml"
file_path = "axis_trajectory.npz"

mode = sys.argv[1]

model = mujoco.MjModel.from_xml_path(model_path)
data = mujoco.MjData(model)

# 初始化到 Home
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
mujoco.mj_forward(model, data)

# 保存初始状态
initial_qpos = data.qpos.copy()
initial_qvel = data.qvel.copy()
home_ctrl = data.ctrl.copy()

dt = model.opt.timestep

if mode == "record":

    # 六个关节增加0.2rad，夹爪增加0.025m
    deltas = [0.2] * 6 + [0.025]

    commands = []

    # 七个控制器依次运动
    for axis in range(7):

        # 每个控制器运动3秒
        for k in range(round(3.0 / dt)):

            t = k * dt

            # 0~1秒：正向运动
            # 1~1.5秒：保持
            # 1.5~2.5秒：返回
            # 2.5~3秒：保持Home
            if t < 1:
                alpha = t
            elif t < 1.5:
                alpha = 1.0
            elif t < 2.5:
                alpha = 2.5 - t
            else:
                alpha = 0.0

            target = home_ctrl.copy()

            target[axis] += deltas[axis] * alpha

            # 限制在执行器允许范围内
            target[axis] = np.clip(
                target[axis],
                *model.actuator_ctrlrange[axis]
            )

            commands.append(target)

    commands = np.array(commands)

elif mode == "replay":

    saved = np.load(file_path)

    commands = saved["commands"]

    # 恢复录制时的初始状态
    data.qpos[:] = saved["initial_qpos"]
    data.qvel[:] = saved["initial_qvel"]

    mujoco.mj_forward(model, data)

else:
    raise ValueError("模式只能是 record 或 replay")


# 记录实际关节状态
qpos_history = []

with mujoco.viewer.launch_passive(model, data) as viewer:

    for i, target in enumerate(commands):

        if not viewer.is_running():
            break

        data.ctrl[:] = target

        mujoco.mj_step(model, data)

        qpos_history.append(data.qpos.copy())

        # 每10步更新一次窗口
        if i % 10 == 0:
            viewer.sync()
            time.sleep(dt * 10)

        # 每个控制器运动到最大目标后输出一次
        segment_steps = round(3.0 / dt)

        if i % segment_steps == round(1.5 / dt) - 1:

            axis = i // segment_steps

            joint_id = model.actuator_trnid[axis, 0]
            qpos_id = model.jnt_qposadr[joint_id]

            print(
                f"控制器 {axis}: "
                f"目标={data.ctrl[axis]:.4f}, "
                f"实际={data.qpos[qpos_id]:.4f}, "
                f"初始={initial_qpos[qpos_id]:.4f}"
            )


qpos_history = np.array(qpos_history)

if mode == "record":

    np.savez(
        file_path,
        commands=commands[:len(qpos_history)],
        qpos=qpos_history,
        initial_qpos=initial_qpos,
        initial_qvel=initial_qvel,
        timestep=dt
    )

    print("动作序列已保存：", file_path)

else:

    # 比较录制和回放的实际状态
    reference = saved["qpos"][:len(qpos_history)]

    error = np.max(np.abs(qpos_history - reference))

    print("回放最大位置误差：", error)