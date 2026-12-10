import mujoco
import mujoco.viewer

# 填写你的 MuJoCo 模型 XML 文件路径
model_path = "/home/minghuaz/pan1/mujoco_menagerie/agilex_piper/scene.xml"

# 加载模型
model = mujoco.MjModel.from_xml_path(model_path)
data = mujoco.MjData(model)

# 打开 MuJoCo 仿真窗口
mujoco.viewer.launch(model, data)
