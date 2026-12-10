# Locally reused upstream packages

`usb_cam/opt/ros/jazzy` contains binaries initially extracted with `dpkg-deb -x` from official Ubuntu ROS Jazzy packages:

- ros-jazzy-usb-cam 0.8.1-1noble.20260912.190806
- ros-jazzy-camera-info-manager 5.1.8-1noble.20260912.163210
- ros-jazzy-camera-calibration-parsers 5.1.8-1noble.20260911.143607

Original .deb archives are in `debs/`. Source `../src/piper_capture/scripts/env.sh` after `ros2env` to load this prefix. The local libusb_cam.so was subsequently rebuilt with the integer-microsecond timestamp correction in include/usb_cam/utils.hpp.

`realsense_base_node_4.58.4.cpp` is the exact upstream tag used to check outgoing ROS depth scaling (`fix_depth_scale`, metres to millimetres). Installed wrapper package is 4.58.4-1noble.20260920.235447. This copy is for audit, not compiled or used to change the camera driver.

`lerobot-0cf864870cf29f4738d3ade893e6fd13fbd7cdb5/` and tar archive contain the upstream revision pinned by this host's OpenPI checkout. CODEBASE_VERSION is v2.1. The CPU data checking venv installs it without robotics hardware backends; exported images are embedded losslessly in parquet.

`mjpeg.hpp` is an upstream usb_cam 0.8.1 source copy used to diagnose the C960 decoder input pixel format. The separate timestamp correction is in utils.hpp.

Upstreams: https://github.com/ros-drivers/usb_cam , https://github.com/realsenseai/realsense-ros , https://github.com/huggingface/lerobot

`lerobot-v3-33cad37054c2b594ceba57463e8f11ee374fa93c/` contains an unmodified subset of the official source files needed by LeRobotDataset v3.0, at the exact revision listed by the upstream v3 documentation. `SOURCE_MANIFEST.json` records paths and SHA-256 hashes. Retrieved via the connected GitHub read tools because this session's terminal cannot resolve network hosts. The full upstream pyproject and Apache license are included; this is a dataset-only CPU environment, not the complete robotics/training distribution.

`../src/piper_capture/scripts/setup_dataset_env.sh` creates `.venv-lerobot-v3` without downloading packages and adds the upstream source path plus the existing `.venv-openpi` CPU dependency directory. The two LeRobot module trees stay separate. PyAV 19 compatibility is handled explicitly in piper_capture.lerobot_compat, leaving these upstream files untouched.

`lerobot-quantiles-v0.4.4/` contains the official quantile augmentation routine, statistics implementation, license and source manifest. The offline PiPER postprocessor loads these functions after the new raw capture has closed.
