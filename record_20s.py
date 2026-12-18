"""Standalone camera-only demonstration using the existing loss-checked recorder."""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "ROBOMINI_2027" / "algorithm"))
import windows_review as review
import cv2

WINDOW = "LIVE CAMERA   |   R: start 20 s   |   Esc: cancel"
LENGTH = 20.0


def run():
    print("按已成功的设置打开相机 0，优先使用 DSHOW，1280×720。")
    cap, frame = review.open_source(0, True, review.SIZE, False)
    rec = None
    save = False
    try:
        api = cap.getBackendName()
        print("当前接口", api, "。请确认机位，避免画面出现私人信息。")
        print("点击预览窗口，按 R 开始。移动纸张或手，约 20 秒后自动保存。Esc 取消。")
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 960, 540)
        started = None
        while True:
            review.verify_size(frame, review.SIZE)
            now = time.monotonic()
            if rec is None:
                title = (
                    f"LIVE     CAM 0 / {api}     1280 x 720      Press R to record 20 s"
                )
            else:
                if started is None:
                    started = now
                t = now - started
                if t >= LENGTH:
                    if rec.observed < 2 or t - last > 1.0:
                        raise RuntimeError("录制中断，请重新录制。")
                    save = True
                    break
                last = t
                title = f"LIVE    REC    CAM 0 / {api}   1280 x 720    {t:05.2f} / 20 s    frame {rec.observed + 1}"
            cv2.rectangle(frame, (0, 0), (1279, 50), (37, 29, 19), -1)
            cv2.putText(
                frame,
                title,
                (16, 33),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.77,
                (158, 245, 193),
                2,
                cv2.LINE_AA,
            )
            if rec is not None:
                cv2.line(
                    frame, (0, 49), (round(t / LENGTH * 1279), 49), (70, 220, 190), 3
                )
                rec.add(frame, t, ("", "", ""))
            cv2.imshow(WINDOW, frame)
            key = cv2.waitKey(1) & 255
            if (
                key in (27, ord("q"), ord("Q"))
                or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
            ):
                print("已取消。")
                break
            if key in (ord("r"), ord("R")) and rec is None:
                rec = review.Recording(0, api, "camera_only", cap.get(cv2.CAP_PROP_FPS))
                rec.meta.update(
                    launcher="record_20s.py",
                    detection_enabled=False,
                    counts="blank = not evaluated",
                )
                print("录制中，无需再按键。")
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("读帧中断，请确认旧程序和 Windows 相机已经退出。")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        if rec is not None:
            rec.close(save)
    if save:
        print("已保存。打开原 START.cmd，选 4，按时间选择新录的约 20 秒视频。")
        if hasattr(os, "startfile"):
            os.startfile(str((rec.folder / "live.mp4").resolve()))


if __name__ == "__main__":
    try:
        run()
    except (OSError, RuntimeError, ValueError, cv2.error) as err:
        print("本次操作未完成。", err)
        print("确认其他软件已释放 0 号相机，且模组仍支持 1280×720。")
        sys.exit(1)
