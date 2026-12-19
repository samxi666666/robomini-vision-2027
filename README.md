# ROBOMINI 2027 · 能量机关视觉算法

YOLO11n 提取候选区域，传统视觉在原始分辨率上识别灯态。提供 720P 相机预览、录像与 Gazebo 仿真复现代码。

## 评审快速入口

| 内容 | 位置 |
| --- | --- |
| 灯效识别 | [候选框推理](energy_aim/onnx_detector.py) · [ROI 检测](energy_aim/hybrid_detector.py) |
| 相机 | [标定参数](config/dcxw100.json) · [实拍采集](record_20s.py) |
| 仿真 | [位姿解算](energy_aim/simulation_geometry.py) · [测试入口](tools/assess.sh) |
| 版本 | [参考项目](REFERENCES.md) · [模型说明](models/说明.txt) |

在仓库根目录使用 Python 3.12 运行自检。实际相机预览可选，设备编号按本机调整。

```bash
python -m pip install -r requirements.lock.txt
python -m unittest discover -s tests -v
python -m energy_aim.app --source 0 --engine opencv
```

## 公开版和提交包

公开分支为 `main`。公开历史保留 12 条开发提交的先后关系，模型元数据和训练日志中的个人目录已匿名化，相关提交编号和文件摘要随之变化。公开标签带有 `-public` 后缀。原始离线分支为 `release/offline-camera`，提交号为 `2afb16e`。实拍录像和评审材料仅随参赛包提供。

ONNX 文件只在描述字段中的训练目录处变化，模型结构和数值参数保持一致。对 16 帧混合样片与 23 帧仿真录像抽样进行 CPU 对照，两版 ONNX Runtime 输出逐元素一致。此对照只验证导出模型的一致性。

持有提交包时，可在公开仓库运行以下命令，将参数改为解压后的材料目录。建议以 LF 换行符克隆，方便逐字节核对。

```bash
python tools/compare_delivery.py ../ROBOMINI_2027
python tools/verify_live.py ../ROBOMINI_2027
```

历史仿真日志记录的是当时的模型文件摘要。复核原始计分证据和回归测试时，请在提交包的 `algorithm` 目录执行下文命令，保留该目录中的原始模型与校验配置。

## 提交包复查（2026 年 12 月 18 日）

本次交付分支为 `release/offline-camera`。算法沿用 `v0.6.0`。提交包根目录含技术报告、02 视觉与仿真展示、03 连续相机录像。单独克隆仓库只得到代码、模型、配置与测试数据。原始实拍、仿真证据与统计表保留在提交包内。

使用 Python 3.12 并安装 requirements.lock.txt 中的依赖后，在 algorithm 目录或同级克隆目录运行以下命令。

```bash
python -B -X utf8 tools/verify_live.py ..
python -B -X utf8 windows_review.py --self-test
```

第一条核验 03 视频、采集时间、帧索引和文件摘要。第二条核验样片推理、材料清单及三场仿真存档。它们均不打开相机。若克隆到其他位置，第一条命令中的两个点可替换为解压后的 ROBOMINI_2027 路径，第二条需在原包的 algorithm 目录执行。

03 视频使用随附的 record_20s.py 采集。Windows 设备编号 0，DirectShow，1280×720，共 198 次观测，平均约 9.9 次/秒，编码 30 帧/秒。写入时按时间保留前一画面，共编码 598 帧。采集时未启用灯效识别，CSV 灯态三列留空。该记录只展示实时取流与显示，无法用于估算实物识别率或 YOLO 推理速度。

如需复现采集，在代码目录运行 `python -B -X utf8 record_20s.py`，按 R 录制约 20 秒，Esc 取消。该脚本也可以从原便携工具目录启动。若要观察灯态，运行 `python -m energy_aim.app --source 0 --engine opencv`。现场编号可能变化。原 Windows 便携运行环境另行分发，提交材料不包含运行时。

## Windows 便携版补充（2026 年 12 月 18 日）

release/windows-review 增加 windows_review.py 及本节，保留 v0.6.0 算法和模型。使用完整便携工具时双击最外层 START.cmd，菜单 2 回放 16 帧，1 选择相机（R 开始、Q 保存、Esc 放弃），3 对照已有三场证据，4 回看指定录像并在本地构建 ZIP。打包前需由操作者确认机位和本队仓库地址。只录画面，无声音。相机状态识别用 OpenCV DNN CPU，直接处理原始 720p 帧。

对提交材料进行独立复查时，在 algorithm 目录使用 Python 3.12 和 requirements.lock.txt 指定的 NumPy、OpenCV，执行 `python -B -X utf8 windows_review.py --self-test`。需要保留同级 evidence、checks 和上层校验清单。单独克隆仓库时不带录像，仍可从本目录运行 `python -m energy_aim.app --source 0 --engine opencv`。下文的 preview.py 和目录内 start.cmd 是原开发环境的预览入口，操作键与便携版有区别。

## 本版变更

已装入 720P 标定配置和冻结 ONNX。默认每帧只运行一次 YOLO，先判断是否需要对候选检测图进行降噪或曝光补偿。灯效分组始终在输入图像的原始分辨率进行。退化图增加四方向色差复核，三灯观测保留部分状态，不用合成的灯点补齐。新功能仅用于图像识别和记录。相机和视频预览不发送控制消息。

- app 和仿真帧日志增加 proposal_view（raw、gain、denoise）、sector_candidates（新增候选）、vetoed_pairs（否决两灯次数）。候选数在最终去重前计算。
- 采用依据和原文链接见 REFERENCES.md。公开版旧标签为 v0.5.0-public。构造 HybridDetector 时 sector_check=False 可重现上一版检测路径。--classic-roi 关闭两层退化补查，供更早的基线对照。
- 评估只读取合成图像。状态正确且中心偏差不超过参考半径的 40% 才算一一匹配。三灯不算完整命中。固定模型和置信度，前后版本输入相同的图像，若预处理有变化，分别运行同一模型。

## 阅读与复查

提交包根目录的 PDF 说明方法、验证范围和限制。evidence/simple 与 evidence/complex 各保留一场独立仿真的标注原片、事件日志、四阶段快照及逐阶段核验结果。进入本目录后用 Python 3.12 执行下列命令。Windows 可直接使用虚拟环境中的 python.exe。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
python -m unittest discover -s tests -v
python tools/verify_delivery.py ../evidence
python tools/replay_samples.py --headless
python tools/check_benchmark.py ../checks
python tools/benchmark_perception.py runs/regression
python tools/benchmark_perception.py runs/holdout --seed 871293
```

单独克隆算法仓库时，日志和视频在提交包 evidence 目录中，复查时按实际位置传入。replay_samples.py 按两场各四张无标注图生成低帧率样片，重新执行检测，保存 preview.mp4 和 observations.csv。重新运行时请用 --out 指定新的空目录。去掉 --headless 可打开显示窗口。benchmark_perception.py 输出每帧计数和前后对照图，输出目录须不存在。文件名中 0 为上一版，1 为新版。两批各 300 张，后一批更换种子并沿用同一生成器，不能代表实景准确率。compare_lights.py 保留更早的对照，可复现 releases/comparison.json。额外训练依赖见 requirements-yolo.txt，推理不需要 PyTorch。

## DCXW100 无畸变模组

```bash
python -m energy_aim.app --source 0 --color blue
python -m energy_aim.app --source 0 --output runs/camera.mp4 --log runs/camera.csv
```

提交包提供 Python 入口。Windows 使用 Python 3.12，执行 py -3.12 -m venv .venv，在命令提示符执行 .venv\Scripts\activate.bat，再运行上方 pip 安装命令。双击 start.cmd 可使用本目录的虚拟环境启动预览菜单。也可直接运行下列命令。

```bash
python preview.py
python tools/audit_camera.py --check
python -m energy_aim.app --source ../evidence/camera/sample.mp4 --engine opencv
```

菜单 1 选择相机编号和队伍颜色。关闭占用相机的软件，授予相机权限，遮挡外接镜头确认设备。画面显示 LIVE、尺寸、平均处理帧率和各类灯态数量。按 Q 或 Esc 正常结束并保存 recordings 下的 preview.mp4 和 frames.csv。菜单 2 回放八张棋盘照片和八张仿真样帧，标记 REPLAY。未对 Windows 真机帧率或实物灯效做现场验收。默认 ONNX Runtime 与便携入口 OpenCV DNN 共用同一份 ONNX 和前后处理。

相机请求 1280×720 并核对读回尺寸。--allow-native-size 只供预览其他分辨率。--output 和 --log 要使用新路径。实时录像依据采样时刻对齐固定编码时钟（上限 30 fps），不足处保持前一幅画面。CSV 每行对应一次处理，video_index 为 -1 表示同一编码时隙未重复写画面。显示的处理帧率与编码帧率不同。

config/dcxw100.json 已导入 20261216_214833_055640 批次的复算结果。原始 50 张，按每张重投影误差的中位数加三倍稳健标准差单次剔除第 18、19、20 张，47 张拟合 RMS 0.786 px。连续五折留出 RMS 由 1.294 变为 1.291 px。实拍棋盘格估计边长 22.75 mm，画面右侧覆盖偏少。releases/dcxw100 保存原参数、50 组角点、照片摘要和误差明细。audit_camera.py 可基于角点复算，有原始会话目录时加 --photos 路径可额外复核照片。复算不覆盖配置。

标配保留原画面。仅对相同模组、焦距与采集模式的未校正画面选用 --undistort，文件须另带 --camera-video。切勿把标定套在混合样片、已校正流或其他设备上。RAW K 表示分辨率与配置相符，不核验设备身份。仿真始终从 CameraInfo 读取 K 和 D。实物预览不接入仿真控制。

本次复测包的 evidence 包括 2026 年 12 月 17 日 v0.6.0 两场独立 Gazebo 会话及 12 月 16 日实拍样本。复测使用 v0.6.0 标签下的原始算法。release/vision-0.6.0-retest 在该标签上仅更新本说明。两场的完整计分、模式确认和录像核验见 checks/verification.json，运行环境见 checks/复测说明.txt。参数筛选见 checks/tuning，额外随机布局和独立复查入口见 checks/extra。自建 Nightmare 81 是已知布局的视觉压力测试。相机样图为棋盘照片。若需重建样片，使用 python tools/make_preview.py ../evidence new_sample.mp4。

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
