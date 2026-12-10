import mujoco
from PIL import Image
import os

model_path="/home/minghuaz/pan1/mujoco_menagerie/agilex_piper/myscene.xml"
model=mujoco.MjModel.from_xml_path(model_path)
data=mujoco.MjData(model)

home_id=mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_KEY,
    "home"
)

mujoco.mj_resetDataKeyframe(model,data,home_id)

os.makedirs("images/external", exist_ok=True)
os.makedirs("images/wrist", exist_ok=True)

renderer=mujoco.Renderer(model,height=480,width=640)

for i in range(30):
    for _ in range(100):
        mujoco.mj_step(model,data)

    renderer.update_scene(data,camera="external_camera")
    image=renderer.render()
    Image.fromarray(image).save(f"images/external/{i:04d}.png")

    renderer.update_scene(data, camera="wrist_camera")
    image = renderer.render()
    Image.fromarray(image).save(f"images/wrist/{i:04d}.png")

renderer.close()