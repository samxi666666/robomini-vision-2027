# ROBOMINI 2027 算法中期考核实现与联调包

按用户提供的 V1.0 规则与中期考核标准制作。**此包是可运行基线和本地演练，尚未连接官方仿真，不能直接声明考核通过。**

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

## 4. 标定后运行位姿与转角

采集至少 10 张同分辨率、不同位置和倾斜角度的清晰棋盘照片，覆盖画面边缘。下面的 9×6 指**内角点**，0.020 m 是示例方格边长，必须改成你的实测值。

```sh
python tools/calibrate.py --images 'calibration/*.jpg' --cols 9 --rows 6 --square-m 0.020 --output config/camera_calibration.json
```

输出只含相机内参与畸变。用它建立 `config/measured.json`，还需要补齐：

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

默认观测间隔不超过 0.25 s，真实转动相邻小于 36°；丢帧/不合理跳变会重置。小机关至少 8 点且覆盖 0.3 s；大机关至少 30 点且覆盖 3.5 s。拟合不可信则返回 None。预测时域上限 1 s。切换阶段应 reset，亮灯目标改变后重新确认，禁止沿用旧目标发射计划。

## 7. 当前还缺什么

官方仿真包及接口、真实相机及标定、灯条中心尺寸与有效靶区、云台反馈和响应延迟、实测弹道、正式录屏、真实远程 Git 仓库地址。拿到官方仿真后按接入说明完成联调，取得官方通过证据，再填写实际完成项。**不要把本包里的自建演练视频当作官方四阶段证据。**

本项目由 Codex 辅助编写。队员应理解、调参、验证并按赛事关于外部代码/AI工具的要求如实说明；所提供材料未列出专门AI条款。
