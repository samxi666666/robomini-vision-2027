"""Interactive Windows entry point. Also supports a normal Python installation."""
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))   # CPython's embedded _pth configuration omits the script directory.
from energy_aim import app


def run(args):
    previous=sys.argv
    try:
        sys.argv=['energy_aim.app','--engine','opencv',*args]
        app.main()
    finally:
        sys.argv=previous


def main():
    import cv2
    cv2.setNumThreads(3)
    os.chdir(ROOT)
    print('ROBOMINI    |    DCXW100    |    YOLO + ROI + CV    |    0.6.0')
    print('关闭系统“相机”等占用镜头的程序。实机模式会在本地保存带标注录像与帧日志。')
    print('按 Q 或 Esc 结束。录像只用于记录本次画面，请避开个人信息。')
    while True:
        key=input('\n1  实机显示并录像    2  离线样片回放    3  打开记录目录    Q  退出\n输入选项并回车 > ').strip().lower()
        try:
            if key=='q':
                return
            if key=='1':
                index=input('输入相机编号，回车默认 0。内置镜头可换成 1 或 2 > ').strip() or '0'
                if not index.isascii() or not index.isdigit() or len(index)>2:
                    print('相机编号应为 0 到 99 的整数。')
                    continue
                color='red' if input('默认蓝方。红方输入 R，蓝方直接回车 > ').strip().lower()=='r' else 'blue'
                folder=Path('recordings')/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                print('请遮挡外接镜头检查画面。按 Q 完成。输出目录',folder)
                run(['--source',index,'--color',color,'--output',str(folder/'preview.mp4'),
                     '--log',str(folder/'frames.csv')])
            elif key=='2':
                v=Path('sample.mp4')
                if not v.exists():
                    v=Path('../evidence/camera/sample.mp4')
                if not v.exists():
                    print('没有找到配套样片，请在完整提交包或 Windows 演示包中打开。')
                    continue
                print('以下为样片回放，前半段是实拍棋盘格，后半段是仿真样帧。')
                run(['--source',str(v)])
            elif key=='3':
                folder=ROOT/'recordings'
                if folder.exists() and hasattr(os,'startfile'):
                    os.startfile(str(folder))
                else:
                    print('记录位置',folder)
            else:
                print('请使用 1、2、3 或 Q。')
        except (RuntimeError,ValueError,OSError,cv2.error,SystemExit) as exc:
            print('未正常完成。请核对相机编号、桌面应用权限、720P 模式和文件写入权限。',exc)


if __name__=='__main__':
    try:
        main()
    except (KeyboardInterrupt,EOFError):
        pass
