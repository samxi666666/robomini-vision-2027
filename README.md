# ROBOMINI 2027 机甲杯 · 视觉算法 0.4.0

本目录为算法工程根目录。默认路径为 YOLO11n ONNX → 原图 ROI → 传统 CV。相机入口显示灯态，相机和视频入口均不发送控制消息。比赛四阶段验证只在 robomini_sim 中运行。

## 阅读与复查

提交包根目录的 PDF 说明方法、验证范围和限制。evidence/simple 与 evidence/complex 各保留一场独立仿真的标注原片、事件日志、四阶段快照及逐阶段核验结果。进入本目录后用 Python 3.12 执行下列命令。Windows 可直接使用虚拟环境中的 python.exe。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
python -m unittest discover -s tests -v
python tools/verify_delivery.py ../evidence
python tools/replay_samples.py --headless
python tools/compare_lights.py --output runs/comparison
```

单独克隆算法仓库时，日志和视频在提交包 evidence 目录中，复查时按实际位置传入。replay_samples.py 按两场各四张无标注图生成低帧率样片，重新执行检测，保存 preview.mp4 和 observations.csv。重新运行时请用 --out 指定新的空目录。去掉 --headless 可打开显示窗口。compare_lights.py 用独立生成的对照图测试两种 ROI 处理，默认复现 releases/comparison.json。额外训练依赖见 requirements-yolo.txt，推理不需要 PyTorch。

## DCXW100 无畸变模组

```bash
python -m energy_aim.app --source 0 --color blue
python -m energy_aim.app --source 0 --output runs/camera.mp4 --log runs/camera.csv
```

首次运行需系统相机权限。设备序号可换为 1 等，按 Q 或 Esc 结束。程序主动请求 1280×720，并按实际读回图像核对分辨率。驱动只给出其他尺寸时默认报错，--allow-native-size 可保留原尺寸进行预览。输入可改为本地视频。为避免误覆盖，输出文件须为新路径。录像使用设备报告帧率或 30 fps 编码，处理时间见 CSV。可用 --classic-roi 仅运行旧版裁剪后处理。

配置 config/dcxw100.json 使用用户指定的无畸变输出，不再二次重映射。像素规格无法确定 fx、fy、cx、cy。参数未实测时保持为空，相机窗口只显示灯态。tools/calibrate.py 可独立记录棋盘格标定结果。config/demo.json 仅为早期合成回放参数。仿真从 CameraInfo 读取对应图像的 K 和 D，独立于实物模组。

## 仿真复现

在 Ubuntu 24.04、ROS 2 Jazzy、Gazebo Harmonic、ros_gz_bridge、colcon、CMake、C++17、python3-opencv、python3-numpy 和 gz-sim8 开发文件齐备的环境中使用新终端。下列命令以算法目录为工作目录。建议使用没有空格的路径。ROS 使用系统 Python 和系统 OpenCV。推理依赖隔离安装，避免覆盖 ROS 的 NumPy。

```bash
git clone https://github.com/tianze-dev/robomini_sim.git ../robomini_sim
git -C ../robomini_sim checkout --detach 7cb65610682e4e8ed74bf958864138d2b225c704
/usr/bin/python3 -m pip install --target runtime_onnx --no-deps onnxruntime==1.23.2 flatbuffers packaging protobuf
bash tools/build_ros.sh ../robomini_sim
bash tools/assess.sh ../robomini_sim both
```

已有对应仓库时可直接传入其目录。场景参数可填 simple、complex 或 both，默认按原版、压力场景顺序运行。每场使用单独 ROS 域、Gazebo 分区、会话目录和进程组。默认蓝方，无 GUI。模式为 fixed、random_fixed、small、big。原版世界和自建压力世界严格分开。脚本核对模型及上游 10 个文件的 SHA-256，校验失败会停止。裁判状态用于阶段切换和日志审计，图像识别不使用裁判目标信息。仿真时钟不等于现实耗时。

默认 Fast DDS 在本机共享内存余量充足时使用 config/fastdds_local.xml，每个参与者 32 MiB。已有自定义配置、其他 RMW 或可用共享内存不足 256 MiB 时保留系统设置。设置 ROBOMINI_SHM=off 可关闭自动选用。该配置面向单机仿真。运行结果写入 runs/<scene>_<time>_<id>/，包含 status.json、verification.json、各进程日志和会话子目录。子目录下 events.jsonl 的 video_index 自 0 起，对应 annotated.mp4 的解码帧。若中断或校验失败，保留该会话用于排查。

## 实现索引

- energy_aim/onnx_detector.py 负责输入缩放、补边、类别核验与候选框还原。
- energy_aim/hybrid_detector.py、detector.py 与 roi_recovery.py 负责裁剪、灯条分组、退化区域补查和去重。
- energy_aim/partial_detection.py 将三灯证据单列为 PARTIAL_PENDING。几何质量分和 YOLO 置信度分别计算。
- energy_aim/ros_node.py 与 sim_controller.py 对接仿真消息、记录识别及位姿结果。
- tools/check_evidence.py 仅核查单会话事件。tools/verify_delivery.py 同时核对两场完整日志、视频与状态快照。
- tests/data/field_overview.png 与场景基础文件来自 robomini_sim，许可见 tests/data/robomini_sim.LICENSE。原项目训练权重、早期报告和历史资料可查 Git 提交 0aa7019。
