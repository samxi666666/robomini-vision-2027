# ROBOMINI 2027 算法中期考核实现与联调包

按用户提供的 V1.0 规则与中期考核标准制作。已取得用户指定的仿真仓库 [tianze-dev/robomini_sim](https://github.com/tianze-dev/robomini_sim)，固定版本 `7cb65610682e4e8ed74bf958864138d2b225c704`。

**2026年12月3日已在 Ubuntu 24.04 ARM64 + ROS 2 Jazzy + Gazebo 8.15 原生环境完成蓝方四模式验收：每模式5个不同靶有效激活，比赛命中积分900、罚分0。** 原版裁判与模型哈希一致，结果由日志、状态快照和原生录屏支持，最终中期评分仍由赛委评审。该早期传统CV基线结果见 `原生仿真验收报告.pdf` 和 `验收记录/`，启动命令见 `官方仿真运行步骤_第二版.txt`。首版9页PDF保留为接入前的基础算法讲解，其早期“未拿到仿真”状态以本README为准。

## 当前版本：YOLO → ROI → 传统 CV（0.3.2）

**2026年12月5日，已使用同一代码与冻结ONNX权重，分别完成原版简单场景和nightmare seed81极复杂场景的蓝方完整四阶段。每模式同一轮内5个不同有效靶；每套场景20发、900比赛积分、罚分0。** 900分是比赛积分，最终70分制中期评分由赛委评审。

最新报告：`YOLO_ROI_双场景改进版验收报告.pdf`。核验摘要见 `验收记录/YOLO双场景改进版/`；完整事件、录屏、世界和测试脚本见另附 `YOLO_ROI_改进版/` 目录。源码、权重、场景和原裁判文件的哈希分别核对，四模式没有拼接失败轮次。

nightmare81新增155个静态视觉体、7个假四灯盘、10根前景杆与5个局部点光；该布局已用于排障，本轮属于指定压力场景回归。原目标模型、裁判及仿真内3秒换靶规则保持原样；外部900秒只是慢速虚拟机的墙钟等待上限。未覆盖任意强光/遮挡、红方及实机的全部情况。

处理顺序为专用YOLO11n完整靶框 → 原图ROI每边外扩20% → 传统CV灯点与状态 → 恢复全图坐标 → 几何定位、运动预测与弹道补偿。YOLO无框不静默回退全图；几何confidence不冒充概率。默认`cv`保留早期基线，通过下面的入口显式使用新流程：

```sh
python -m pip install -r requirements.txt -r requirements-onnx.txt
bash tools/run_yolo_camera.sh 0 --color blue
bash tools/run_yolo_sim.sh "$SIM" aim blue fixed
```

Ubuntu ROS系统优先复用已隔离的`runtime_onnx/`，不要用Mac锁文件覆盖系统NumPy/OpenCV。当前虚拟机已部署0.3.2和真实专用权重，详细命令见另附《改进版复现与实机衔接说明.txt》。相机入口只做显示；Pico通信和真实打靶尚未验收。

改进包括：

- 四灯使用PnP；三灯只用三个真实像素点及源仿真平面/尺寸约束恢复位置，需连续6帧、至少0.15秒，不虚构第四点、不称完整PnP。
- 几何拒绝或目标丢失可触发视觉重新搜索；已激活两灯只维持运动历史，不授权对该靶瞄准或发射。
- 不合理角跳变帧被拒绝，当帧不能预测/开火；保留此前有效历史。持续缺测仍从最后有效时刻计算，达到原上限后重建。
- 有界反馈包络内插值四元数，保留nearest、原始两端和时间配对诊断；无传感器源时间戳的固定延迟仍须实测。

Mac 182项测试全部通过；Ubuntu 182项中180通过、2项可选历史素材测试跳过。原生证据独立核对两场景各同一会话四阶段完成。极复杂视频完整解码580帧，frame日志579条，多出的1帧不参与事件核验；简单视频和日志均379帧。录像固定30fps编码，不代表墙钟实时帧率。

首版YOLO的seed81固定靶2/5失败、旧版大机关4/5失败均保留为历史，不代表本版结果；首版训练及严苛离线图像指标见另附`YOLO_ROI_严苛场景/`，不把它们冒充当前闭环指标。模型未重训，conf=.25、640输入与ROI边界未因复验放宽。

## 官方环境接入（第二版）

运行平台是 Ubuntu 24.04 + ROS 2 Jazzy + Gazebo Harmonic。Mac 上优先使用用户已有的 Ubuntu 24.04 UTM 虚拟机。Python/OpenCV的普通演练仍可在Mac运行。

Ubuntu 中安装依赖、确认官方示例可用后：

```sh
bash tools/build_ros.sh /绝对路径/robomini_sim
bash tools/run_official.sh /绝对路径/robomini_sim sim blue
```

第二个Ubuntu终端先跟踪、不发射：

```sh
bash tools/run_official.sh /绝对路径/robomini_sim aim blue fixed
```

核实图像、反馈、角度和几何后，可用 `fire` 替换 `aim` 启动仿真开火。`fire` 仅向仿真ROS接口输出，无实车驱动。`rune_mode`由参数显式指定，裁判话题只记录证据，不驱动识别或瞄准。仿真模式和算法模式必须一致。

每次运行生成独立会话目录，保存图像标注视频与 `events.jsonl`。优先 `auto_advance:=false` 分阶段录证；`check_evidence.py` 只作辅助核对，不是官方认证。

## 先看评分

- 灯效识别标注、实时相机、位姿与所需转角各 10 分，共 30 分。
- 官方仿真每完成一个阶段 10 分，共 40 分。B 为 41–50 分，A 为 51–70 分。
- 按整项 10 分计，前三项加两个官方阶段为 50 分；加三个阶段为 60 分。最终分数由赛委评审。
- 全队还须机械、电控、视觉中至少两个方向 B 级及以上。
- 截止时间：2026-12-20 23:59，由组长统一在赛事网站提交。

## 1. 安装（Python 3.12）

在本文件所在目录打开终端，先确认 `python3.12 --version`。Windows 用 `py -3.12` 替换 `python3.12`。

```sh
python3.12 -m venv .venv
```

macOS / Linux：

```sh
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell（不必更改执行策略）：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

以下命令的 `python` 在 Windows 下替换为 `.\.venv\Scripts\python.exe`。本次验证环境为 Python 3.12、NumPy 2.3.5、OpenCV 4.14.0，可用 `requirements.lock.txt` 复现依赖版本。

## 2. 先运行本地演练

```sh
python -m unittest discover -s tests -v
python tools/rehearsal.py --out runs/rehearsal --seeds 7 --video
```

输出四模式 `mp4`、原始画面 `_raw.mp4`、预览图和 `results.json`。画面始终标记为自建演练。控制端从渲染图像识别灯效，解算目标位置并预测，环境另行检查命中。

这里的灯条中心距、相机内参、25 mm 点命中容差、150 ms 固定延迟、理想云台和正视平面均为**演练假设**。350 mm 轨迹半径来自规则。演练没有真实乒乓球阻力、散布、云台动态和官方判定逻辑，不能当官方仿真成绩。

验证普通视频输入与输出：

```sh
python -m energy_aim.app --source runs/rehearsal/small_seed7_raw.mp4 --config config/demo.json --headless --log runs/app.csv --output runs/app_demo.mp4
```

## 3. 完成真实相机考核项

```sh
python -m energy_aim.app --source 0 --color blue
```

红方改成 `--color red`。按 q 退出。若打开失败，检查系统相机权限和相机编号（可试 1），以及相机是否被其他程序占用。`--source` 也接受视频路径。相机实时显示必须自己连接设备录制，现有合成视频不算这一项的证据。

只运行这条命令时处于识别模式，画面显示 `DETECTION ONLY`，不输出未标定的距离/转角。英文标注 `PENDING` 为待激活，`ACTIVATED` 为已激活。全灭靶无法仅由有色灯条检测定位。

## 4. 接入可靠内参与外参后运行位姿与转角

仿真直接使用配套 CameraInfo 的 K，D 为零。实物若有厂家提供的、匹配当前分辨率和输出模式的可靠 `fx/fy/cx/cy`，也可直接接入，不强制拍棋盘格。无畸变仍需要 K 和相机到云台的外参；详见 `无畸变相机接入说明.txt`。

仅在缺少可靠内参、需要自行标定时，采集至少 10 张同分辨率、不同位置和倾斜角度的清晰棋盘照片，覆盖画面边缘。下面的 9×6 指**内角点**，0.020 m 是示例方格边长，必须改成你的实测值。

```sh
python tools/calibrate.py --images 'calibration/*.jpg' --cols 9 --rows 6 --square-m 0.020 --output config/camera_calibration.json
```

标定工具输出只含相机内参与畸变。用可靠参数建立 `config/measured.json`，还需要补齐：

- `arm_radius_m`：靶中心到灯条中心的距离，米。只有四条等距且垂直时使用这个模型；不是圆盘半径。
- `R_base_camera`：相机坐标到云台基座坐标的 3×3 旋转矩阵。
- `t_base_camera_m`：相机原点在基座中的位置，米。

`config/demo.json` 可查看字段格式；它是合成参数，程序禁止将它用于真实相机。不要仅把 `demonstration_only` 改成 false。

```sh
python -m energy_aim.app --source 0 --color blue --config config/measured.json --yaw 0 --pitch 0 --log runs/camera_pose.csv --output runs/camera_pose.mp4
```

`--yaw/--pitch` 必须替换为当前角度反馈。此 CLI 中它们是固定输入，仅适合静态展示和手动核对，不是会随云台运动更新的反馈接口。相机随云台运动时，必须在控制循环中用实时关节反馈更新 R、t；固定 CLI 不能直接承担动态云台闭环。

`geometry.estimate_pose` 支持四个自定义实测共面点 `object_points_m`。不对称布局还必须保证每个物点和图像点真实对应，不能仅依赖当前按图像角度排序的自动编号。对称十字的完整靶面方向存在 90°歧义，缺少独特标记时不能宣称完整绝对朝向已唯一解出。

## 5. 文件与职责

| 文件 | 用途 |
|---|---|
| energy_aim/detector.py | 红蓝 HSV、断开灯条几何组合、状态标注 |
| energy_aim/geometry.py | 共面 IPPE、重投影检验、相机到基座坐标变换、视线转角 |
| energy_aim/motion.py | 模 72°连续相位、小机关预测、大机关积分模型拟合 |
| energy_aim/app.py | 相机/视频读取、显示、CSV、视频录制；只显示建议，不驱动设备 |
| energy_aim/ros_node.py | 真实仿真接口：订阅图像/内参/云台反馈，发送绝对关节目标；裁判数据仅取证 |
| energy_aim/sim_controller.py | 视觉目标跟踪、运动补偿、到位/时效/稳定性发射闸门 |
| energy_aim/simulation_geometry.py | 该commit的相机/枪口几何、光线与靶平面交点、重力弹道迭代 |
| tools/calibrate.py | 真实棋盘标定 |
| tools/rehearsal.py | 图像驱动的四模式自建演练 |
| 官方仿真接入说明.txt | 收到官方包后的接口对照及接入步骤 |
| 提交清单与录屏脚本.txt | 应准备的真实证据与 Git 提交步骤 |
| 本地验证记录.json | 本次实际执行的结果，不是官方成绩 |

## 6. 算法使用边界

检测器假设靶面接近正视、灯条分离且轮廓明显。HSV 与几何阈值需要实拍视频调参。`confidence` 是几何匹配分数，不是统计概率。最多保留 80 根候选灯条以限制杂乱画面开销。

PnP 默认要求四个灯条中心呈等距十字，采用全部正深度且重投影 RMS 最小的解（默认上限 3 px，是工程阈值）。平面姿态可能多解；真实工程应增加时序一致性。对称朝向有固有歧义。

云台基座约定 x 向前、y 向左、z 向上；相机 x 向右、y 向下、z 向前。yaw 左转为正，pitch 上仰为正。几何输出是视线角，还需枪口偏置、零位、云台动态与真实弹道补偿。

`PhaseTracker` 输入必须是经过平面标定/矫正的机关平面角度，不能直接拿透视图像的 `atan2(v-cv,u-cu)` 当真实转角。目标换位的 72°整数倍跳变只从运动拟合中移除，最终预测锚定当前目标。

默认观测间隔不超过 0.25 s，真实转动相邻小于 36°；门控包含角测量噪声余量，丢帧/不合理跳变仍会重置。小机关至少 8 点且覆盖 0.3 s；大机关至少 30 点且覆盖 1.5 s，短窗还必须通过留出数据和预测稳定性验证，最多外推 0.35 s；达到 3.5 s 的长窗最多外推 1 s。拟合不可信返回 None。当前待激活靶丢失时，可从已激活两灯维持机关运动观测，但不准对已激活靶瞄准发射。切换阶段应 reset，亮灯目标改变后重新确认，禁止沿用旧目标发射计划。

## 7. 提交前还需补充什么

原生编译、相机与枪口几何核对、Gazebo渲染识别和蓝方四模式闭环均已完成并保留证据。队名、作者、真实远程Git仓库地址及赛事网站最终提交仍需队伍完成。真实相机/实车、红方原生四阶段及长期稳定性没有由本次蓝方测试覆盖。**自建演练、几何投影和数值测试与原生Gazebo证据分别保留，最终申报以实际展示与赛委要求为准。**

本项目由 Codex 辅助编写。队员应理解、调参、验证并按赛事关于外部代码/AI工具的要求如实说明；所提供材料未列出专门AI条款。
