import mujoco
import mujoco.viewer
import time
import numpy as np

model_path = "/home/minghuaz/pan1/mujoco_menagerie/agilex_piper/scene.xml"

model = mujoco.MjModel.from_xml_path(model_path)
data = mujoco.MjData(model)

# 初始化
home_id = mujoco.mj_name2id(
    model, mujoco.mjtObj.mjOBJ_KEY, "home"
)
mujoco.mj_resetDataKeyframe(model, data, home_id)

home_ctrl = data.ctrl.copy()

print("初始关节位置:", data.qpos[:6])
print("初始控制目标:", data.ctrl)

with mujoco.viewer.launch_passive(model, data) as viewer:

    last_print = -1

    while viewer.is_running() and data.time < 12:

        start = time.time()
        t = data.time

        # 0~2秒：保持初始姿态
        # 2~6秒：关节2逐渐旋转0.8rad
        # 6~10秒：关节2返回初始位置

        target = home_ctrl.copy()

        if 2 <= t < 6:
            target[1] += 0.8 * (t - 2) / 4

        elif 6 <= t < 10:
            target[1] += 0.8 * (10 - t) / 4

        data.ctrl[:] = target

        mujoco.mj_step(model, data)
        viewer.sync()

        # 每秒打印一次实际位置
        second = int(data.time)

        if second != last_print:
            print(
                f"时间: {data.time:.2f} | "
                f"目标: {data.ctrl[1]:.3f} | "
                f"实际: {data.qpos[1]:.3f}"
            )
            last_print = second

        time.sleep(max(
            0,
            model.opt.timestep - (time.time() - start)
        ))