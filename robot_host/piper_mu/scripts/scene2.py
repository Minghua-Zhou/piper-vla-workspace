import mujoco
import mujoco.viewer

model_path = "/home/minghuaz/pan1/mujoco_menagerie/agilex_piper/myscene.xml"

model = mujoco.MjModel.from_xml_path(model_path)
data = mujoco.MjData(model)

home_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_KEY,
    "home"
)

mujoco.mj_resetDataKeyframe(model, data, home_id)

mujoco.viewer.launch(model, data)