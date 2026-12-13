"""Exercise the display path with saved, unannotated simulation frames."""
import argparse
from pathlib import Path
import subprocess
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path,default=ROOT.parent/'evidence')
    parser.add_argument('--out',type=Path,default=ROOT/'runs'/'camera_replay')
    parser.add_argument('--headless',action='store_true')
    args=parser.parse_args()
    files=[]
    for scene in ('simple','complex'):
        for mode in ('fixed','random_fixed','small','big'):
            paths=list((args.evidence/scene).glob(mode+'_*.png'))
            if len(paths)!=1:
                parser.error(f'{scene}/{mode} requires one unmarked sample')
            files.append(paths[0])
    args.out.mkdir(parents=True,exist_ok=True)
    if any(args.out.iterdir()):
        parser.error('Choose a new or empty output directory.')
    video=args.out/'samples.mp4'
    writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),1,(1280,720))
    if not writer.isOpened():
        raise RuntimeError('mp4v writer unavailable')
    try:
        for p in files:
            frame=cv2.imread(str(p))
            if frame is None or frame.shape[:2]!=(720,1280):
                raise ValueError('Unexpected image: '+str(p))
            writer.write(frame)
    finally:
        writer.release()
    options=['--headless'] if args.headless else []
    subprocess.run([sys.executable,'-m','energy_aim.app','--source',str(video.resolve()),
                    '--output',str((args.out/'preview.mp4').resolve()),
                    '--log',str((args.out/'observations.csv').resolve()),*options],cwd=ROOT,check=True)


if __name__ == '__main__':
    main()
