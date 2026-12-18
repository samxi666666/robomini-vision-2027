"""Windows offline preview, recording, audit and hand-off. No ROS or network I/O."""

import csv
import hashlib
import json
import os
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from urllib.parse import urlsplit

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
ROOT = SRC.parent
HOME = ROOT.parent
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
from energy_aim.app import open_source, verify_size
from energy_aim.camera_profile import portable_detector

SIZE = (1280, 720)
RECS = Path("recordings")
OUT = Path("submit")
SAMPLE = ROOT / "evidence/camera/sample.mp4"
WINDOW = "ROBOMINI  |  Camera review"
cv2.setNumThreads(3)


def stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def detector(color="blue"):
    args = SimpleNamespace(
        detector="yolo-roi",
        yolo_classes="rune_plate",
        yolo_weights=SRC / "models/rune_plate_harsh_v1.onnx",
        yolo_conf=0.25,
        yolo_imgsz=640,
        yolo_device="cpu",
        color=color,
        roi_padding=0.2,
        classic_roi=False,
    )
    return portable_detector(args)


def paint(frame, model, title, t, fps):
    verify_size(frame, SIZE)
    dets = model.detect(frame)
    counts = [
        sum(d.state == k for d in dets)
        for k in ("pending", "activated", "partial_pending")
    ]
    view = model.annotate(frame, dets)
    rows = [
        f"{title}   1280 x 720    {fps:.1f} fps    {t:05.1f}s    {model.color.upper()}",
        f"PENDING {counts[0]}     ACTIVATED {counts[1]}     PARTIAL {counts[2]}     ROI {len(model.last_rois)}",
    ]
    if counts[0] > 1:
        rows[1] += "     MULTIPLE CANDIDATES"
    cv2.rectangle(view, (0, 0), (1279, 67), (44, 33, 18), -1)
    for i, row in enumerate(rows):
        cv2.putText(
            view,
            row,
            (13, 25 + 30 * i),
            0,
            0.64,
            (167, 240, 113) if i == 0 else (253, 249, 237),
            1,
            cv2.LINE_AA,
        )
    return view, counts


def decode(p):
    cap = cv2.VideoCapture(os.path.relpath(p))
    n = 0
    try:
        if not cap.isOpened():
            raise ValueError("录像无法打开，请检查编解码器和文件完整性。")
        fps = cap.get(cv2.CAP_PROP_FPS)
        while True:
            ok, im = cap.read()
            if not ok:
                break
            verify_size(im, SIZE)
            n += 1
        if not n or not 0 < fps <= 240:
            raise ValueError("录像没有可用画面。")
        return n, fps
    finally:
        cap.release()


class Recording:
    def __init__(self, index, backend, color, fps):
        self.folder = RECS / stamp()
        self.folder.mkdir(parents=True)
        self.video = self.folder / "live.mp4"
        self.log = self.folder / "frames.csv"
        self.fps = max(1.0, min(30.0, fps)) if 0 < fps < 500 else 30.0
        self.writer = cv2.VideoWriter(
            str(self.video), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, SIZE
        )
        if not self.writer.isOpened():
            self.writer.release()
            raise RuntimeError(
                "不能创建 MP4。请检查剩余空间或将解压目录移到本地可写文件夹。"
            )
        self.meta = {
            "source": "live_camera",
            "camera_index": index,
            "backend": backend,
            "color": color,
            "width": 1280,
            "height": 720,
            "start_local": datetime.now().astimezone().isoformat(),
        }
        self.last = None
        self.slot = -1
        self.observed = 0
        self.file = self.log.open("x", encoding="utf-8", newline="")
        self.csv = csv.writer(self.file)
        self.csv.writerow(
            [
                "observation",
                "elapsed_s",
                "video_index",
                "pending",
                "activated",
                "partial_pending",
            ]
        )

    def add(self, view, t, counts):
        slot = round(self.fps * t)
        if self.slot >= 0 and slot - self.slot > max(30, self.fps * 5):
            raise RuntimeError("相机画面长时间中断。请重新连接并录制。")
        encoded = -1
        if slot > self.slot:
            for _ in range(self.slot + 1, slot):
                self.writer.write(self.last if self.last is not None else view)
            self.writer.write(view)
            self.last = view.copy()
            self.slot = slot
            encoded = slot
        self.csv.writerow([self.observed, round(t, 5), encoded, *counts])
        self.observed += 1
        self.file.flush()

    def close(self, save):
        self.writer.release()
        self.file.close()
        if not save:
            print("本次未确认保存，不会列入打包选项。临时文件留在", self.folder)
            return
        n, fps = decode(self.video)
        if n != self.slot + 1 or self.observed < 2:
            raise RuntimeError("录像校验未通过，请重新录制。")
        self.meta.update(
            encoded_frames=n,
            encoded_fps=fps,
            seconds=round(n / fps, 3),
            observations=self.observed,
            video_sha256=digest(self.video),
            csv_sha256=digest(self.log),
        )
        (self.folder / "session.json").write_text(
            json.dumps(self.meta, indent=2), encoding="utf-8"
        )
        print(f"已核验 {n} 帧，约 {n / fps:.1f} 秒。保存位置 {self.folder.resolve()}")
        if n / fps < 10:
            print("录像较短，建议检查是否充分展示实时变化。考核文件未规定最短时长。")


def window():
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 960, 540)


def camera(index, color):
    model = detector(color)
    cap, first = open_source(index, True, SIZE, False)
    rec = None
    save = False
    try:
        backend = cap.getBackendName()
        print(f"相机编号 {index}，后端 {backend}。请遮挡外接镜头确认机位。")
        print("点击预览窗口，按 R 开始录制，Q 保存退出，Esc 放弃本次。")
        window()
        t0 = start = time.monotonic()
        seen = 0
        while True:
            ok, frame = (True, first) if not seen else cap.read()
            if not ok or frame is None:
                raise RuntimeError("相机读帧失败。")
            now = time.monotonic()
            dt = now - t0
            fps = seen / dt if dt > 0.01 else 0.0
            label = (
                "LIVE   R: record   Q: back" if rec is None else "LIVE   REC   Q: save"
            )
            elapsed = dt if rec is None else now - start
            view, counts = paint(frame, model, label, elapsed, fps)
            if rec is not None:
                rec.add(view, elapsed, counts)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(1) & 255
            seen += 1
            if key in (ord("r"), ord("R")) and rec is None:
                rec = Recording(index, backend, color, cap.get(cv2.CAP_PROP_FPS))
                start = time.monotonic()
                print("正在录制，按 Q 保存。")
            if key in (ord("q"), ord("Q")):
                save = True
                break
            if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if rec is not None:
            rec.close(save)


def replay(show=True):
    model = detector()
    cap = cv2.VideoCapture(os.path.relpath(SAMPLE))
    count = 0
    detections = 0
    try:
        if show:
            window()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            view, states = paint(frame, model, "REPLAY   Q: back", float(count), 1.0)
            detections += sum(states)
            count += 1
            if show:
                cv2.imshow(WINDOW, view)
                if (
                    cv2.waitKey(950) & 255 in (ord("Q"), ord("q"), 27)
                    or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
                ):
                    return
        if count != 16:
            raise ValueError(f"混合样片只解码到 {count} 帧，请完整解压后重试。")
        if not detections:
            raise ValueError("样片未检出任何灯态。")
        print(
            f"16 帧样片解码及 YOLO 推理通过，累计检出 {detections} 个灯态。未访问相机。"
        )
    finally:
        cap.release()
        if show:
            cv2.destroyAllWindows()


def entries():
    files = {}
    for line in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        sha, name = line.split("  ", 1)
        p = ROOT / name
        if (
            not p.resolve().is_relative_to(ROOT)
            or ".." in PurePosixPath(name).parts
            or not p.is_file()
            or name in files
            or digest(p) != sha
        ):
            raise ValueError("材料完整性检查失败，请重新解压。文件 " + name)
        files[name] = p
    return files


def audit():
    files = entries()
    print(f"{len(files)} 个材料文件通过 SHA-256 校验。")
    sys.path.insert(0, str(SRC / "tools"))
    from verify_delivery import check_scene, verify

    result = verify(Path(os.path.relpath(ROOT / "evidence")))
    spec = json.loads((SRC / "config/simulator_files.json").read_text(encoding="utf-8"))
    extra = check_scene(Path(os.path.relpath(ROOT / "checks/extra")), "complex", spec)
    recorded = json.loads(
        (ROOT / "checks/extra/verified.json").read_text(encoding="utf-8")
    )
    expected = json.loads(
        (ROOT / "checks/verification.json").read_text(encoding="utf-8")
    )
    world = ROOT / "checks/extra/training_world_20261217.sdf"
    if digest(world) != recorded["world_sha256"] or world.name not in (
        world.parent / "complex/gazebo.log"
    ).read_text(encoding="utf-8"):
        raise ValueError("新布局的场地与日志不一致。")
    if result != expected or extra != recorded["result"]:
        raise ValueError("复测记录不一致")
    for label, s in [
        ("上游原版", result["scenes"]["simple"]),
        ("自建 81", result["scenes"]["complex"]),
        ("自建 20261217", extra),
    ]:
        score = s["score"]
        print(
            label,
            "录像帧数",
            s["verified_frames"],
            "积分",
            score["total"],
            "罚分",
            score["penalty"],
            "各阶段激活",
            score["mode_hits"],
        )
    print("本次为已有录像及事件核验。重新运行 Gazebo 请用 Ubuntu。")


def repository(text):
    url = text.strip().rstrip("/")
    if not text.strip():
        return ""
    if not url:
        raise ValueError("请输入有效地址。")
    u = urlsplit(url)
    if u.port is not None and u.port < 1:
        raise ValueError("仓库端口错误。")
    parts = [s for s in u.path.split("/") if s]
    if (
        u.scheme != "https"
        or not u.hostname
        or u.username is not None
        or u.password is not None
        or u.query
        or u.fragment
        or len(parts) < 2
        or any(x in (".", "..") for x in parts)
        or any(ord(c) < 33 or c.isspace() or c in '\\<>"' for c in url)
    ):
        raise ValueError(
            "请输入队伍仓库的 HTTPS 地址，不要包含密码、令牌、分支页或查询参数。"
        )
    if u.hostname.lower().removeprefix("www.") == "github.com" and (
        [s.lower().removesuffix(".git") for s in parts[:2]]
        == ["tianze-dev", "robomini_sim"]
    ):
        raise ValueError("这是仿真环境地址，请填写本队代码仓库。")
    if u.hostname.lower() in ("github.com", "gitee.com") and len(parts) != 2:
        raise ValueError("请复制仓库首页的地址。")
    return url


def assemble(folder, url):
    url = repository(url)
    folder = folder.resolve()
    if folder.parent != RECS.resolve():
        raise ValueError("请选择由本程序保存的录像。")
    meta = json.loads((folder / "session.json").read_text(encoding="utf-8"))
    video = folder / "live.mp4"
    log = folder / "frames.csv"
    if (
        meta["source"] != "live_camera"
        or (meta["width"], meta["height"]) != SIZE
        or digest(video) != meta["video_sha256"]
        or digest(log) != meta["csv_sha256"]
    ):
        raise ValueError("录像或记录已发生改动，请使用完整原件。")
    n, fps = decode(video)
    with log.open(encoding="utf-8", newline="") as stream:
        count = sum(1 for _ in csv.DictReader(stream))
    if (
        count != meta["observations"]
        or count < 2
        or n != meta["encoded_frames"]
        or abs(fps - meta["encoded_fps"]) > 0.01
    ):
        raise ValueError("录像或逐帧记录不一致。")
    files = entries()
    index = files.pop("00_材料索引.txt").read_text(encoding="utf-8")
    repo = files.pop("仓库地址.txt").read_text(encoding="utf-8")
    label = "队伍代码仓库  " + url if url else "待确认仓库地址。当前只附离线 Git 仓库。"
    index = index.replace("未附连续实机录像。", "另见本次补录的 03 视频。")
    index += f"""
Windows 补充材料　{meta["start_local"]}
03_DCXW100_实时相机.mp4    操作者确认机位，1280×720，约 {n / fps:.1f} 秒，{count} 次采集观测。
checks/live/               采集日志及录像摘要。按实时时钟写入，编码时可能保留上一帧。
12 月 17 日原报告和历史记录中的实拍说明只描述当日素材。补录内容单列，未用于仿真计分。
{label}
"""
    if url:
        repo = repo.replace("未提供团队远程仓库网址。", "队伍仓库地址见本页开头。")
    updates = {
        "00_材料索引.txt": index.encode("utf-8-sig"),
        "仓库地址.txt": (label + "\n\n" + repo).encode("utf-8-sig"),
    }
    files.update(
        {
            "03_DCXW100_实时相机.mp4": video,
            "checks/live/frames.csv": log,
            "checks/live/session.json": folder / "session.json",
        }
    )
    OUT.mkdir(exist_ok=True)
    kind = "算法提交包" if url else "草稿_待确认仓库地址"
    target = OUT / f"ROBOMINI_{kind}_{stamp()}.zip"
    temp = target.with_suffix(".part")
    prefix = "ROBOMINI_2027/"
    hashes = {}
    try:
        with zipfile.ZipFile(
            temp, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=5
        ) as z:
            for name, p in sorted(files.items()):
                method = (
                    zipfile.ZIP_STORED
                    if p.suffix.lower() in {".mp4", ".jpg", ".png", ".pdf", ".bundle"}
                    else zipfile.ZIP_DEFLATED
                )
                z.write(p, prefix + name, compress_type=method)
                hashes[name] = digest(p)
            for name, data in updates.items():
                z.writestr(prefix + name, data)
                hashes[name] = hashlib.sha256(data).hexdigest()
            z.writestr(
                prefix + "SHA256SUMS.txt",
                "".join(f"{h}  {k}\n" for k, h in sorted(hashes.items())),
            )
        with zipfile.ZipFile(temp) as z:
            for name, h in hashes.items():
                with z.open(prefix + name) as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != h:
                        raise ValueError("压缩后校验失败 " + name)
        temp.rename(target)
    finally:
        temp.unlink(missing_ok=True)
    return target.resolve()


def choose_recording():
    sessions = []
    for p in sorted(RECS.glob("*/session.json"), reverse=True):
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
            print(
                f"{len(sessions) + 1}   {p.parent.name}   相机 {m['camera_index']}   {m['color']}   {m['seconds']} 秒"
            )
            sessions.append(p.parent)
        except (ValueError, KeyError, OSError):
            print("跳过损坏的记录", p)
    if not sessions:
        print("暂时没有保存的实时录像。请先用菜单 1 录制。")
        return
    answer = input("录像序号（回车返回）> ").strip()
    if not answer:
        return
    if not answer.isdecimal() or not 1 <= int(answer) <= len(sessions):
        raise ValueError("无效的录像序号。")
    folder = sessions[int(answer) - 1]
    if hasattr(os, "startfile"):
        try:
            os.startfile(str((folder / "live.mp4").resolve()))
        except OSError:
            print("请手动查看", folder.resolve())
    if (
        input("请回看。确认是 DCXW100 的连续实拍且画面适合提交？输入 Y 继续 > ")
        .strip()
        .lower()
        != "y"
    ):
        return
    url = repository(input("本队 Git 仓库 HTTPS 地址（留空只生成草稿）> "))
    if url:
        print(url)
        if (
            input("请确认此仓库包含提交版本，且评委有权读取。输入 Y 继续 > ")
            .strip()
            .lower()
            != "y"
        ):
            return
    print("正在核对录像、材料和压缩包，请稍候……")
    path = assemble(folder, url)
    print("已生成", path)
    if not url:
        print("草稿仍缺本队仓库链接。补齐后再用选项 4 打包。")
    if hasattr(os, "startfile"):
        os.startfile(str(path.parent))


def main():
    os.chdir(HOME)
    if sys.argv[1:] == ["--self-test"]:
        replay(False)
        audit()
        return
    while True:
        print(
            "\n机甲杯 2027   |   算法组   |   Windows 离线工具\n"
            "  1  外接相机实时识别与录像     2  无相机样片自检\n"
            "  3  核验三场仿真录像与记录     4  回看录像并生成提交包\n"
            "  5  播放已有展示视频           6  打开算法报告\n"
            "  0  退出"
        )
        opt = input("请输入选项并回车 > ").strip()
        try:
            if opt == "0":
                return
            if opt == "1":
                s = (
                    input("相机序号（回车选 1，若机位不对请改试 0 或 2）> ").strip()
                    or "1"
                )
                if not s.isdecimal() or int(s) > 99:
                    raise ValueError("相机编号应为 0 至 99 的整数。")
                color = input("目标灯色（回车选蓝，R 选红）> ").strip().lower()
                if color not in ("", "b", "r"):
                    raise ValueError("请输入 B 或 R。")
                camera(int(s), "red" if color == "r" else "blue")
            elif opt == "2":
                replay()
            elif opt == "3":
                print("检查中，需完整读取三场录像……")
                audit()
            elif opt == "4":
                choose_recording()
            elif opt in ("5", "6"):
                path = next(ROOT.glob("02_*.mp4" if opt == "5" else "01_*.pdf"))
                if hasattr(os, "startfile"):
                    os.startfile(str(path))
                else:
                    print(path)
            else:
                print("请输入菜单中的数字。")
        except (
            OSError,
            ValueError,
            KeyError,
            RuntimeError,
            cv2.error,
            zipfile.BadZipFile,
            StopIteration,
        ) as exc:
            print("操作未完成。", exc)
            if opt == "1":
                print(
                    "请检查 Windows 相机权限、USB 连接和 720p 模式，关闭占用相机的软件后重试。"
                )


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\n已退出。")
