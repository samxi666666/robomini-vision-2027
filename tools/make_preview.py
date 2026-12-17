"""Encode exactly eight real calibration photos, then eight raw simulation frames."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def build(root,output):
    if output.exists():
        raise FileExistsError(output)
    meta=json.loads((ROOT/'releases/dcxw100/corners.json').read_text())
    digests={r['name']:r['sha256'] for r in meta}
    photos=sorted((root/'camera').glob('view_*.png'))
    if len(photos)!=8:
        raise ValueError('Expected the eight sample photos')
    files=list(photos)
    for scene in ['simple','complex']:
        for mode in ['fixed','random_fixed','small','big']:
            p,=(root/scene).glob(mode+'_*.png')
            files.append(p)
    writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),1,(1280,720))
    try:
        if not writer.isOpened():
            raise RuntimeError('Cannot write sample video')
        for p in files:
            raw=p.read_bytes()
            if p in photos and hashlib.sha256(raw).hexdigest()!=digests[p.name]:
                raise ValueError('Different capture: '+str(p))
            im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            if im is None or im.shape!=(720,1280,3):
                raise ValueError('Invalid size: '+str(p))
            writer.write(im)
            print(p.relative_to(root))
    finally:
        writer.release()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('evidence',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    build(args.evidence,args.output)
