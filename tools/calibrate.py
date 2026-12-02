"""Calibrate from real chessboard photos; square size is in meters."""
import argparse
import glob
import json
from pathlib import Path
import cv2
import numpy as np

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--images', required=True, help='quoted glob, e.g. calibration/*.jpg')
    ap.add_argument('--cols', type=int, required=True, help='internal corner columns')
    ap.add_argument('--rows', type=int, required=True, help='internal corner rows')
    ap.add_argument('--square-m', type=float, required=True)
    ap.add_argument('--output', default='config/camera_calibration.json')
    args = ap.parse_args()
    if min(args.rows,args.cols) < 3 or args.square_m <= 0:
        ap.error('Use at least 3x3 internal corners and a positive measured square size.')
    obj = np.zeros((args.rows*args.cols,3), np.float32)
    obj[:,:2] = np.mgrid[0:args.cols,0:args.rows].T.reshape(-1,2)*args.square_m
    objects, images, filenames = [], [], []
    size = None
    for f in sorted(glob.glob(args.images)):
        img = cv2.imread(f)
        if img is None:
            continue
        gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        current = (gray.shape[1],gray.shape[0])
        if size is not None and current != size:
            raise ValueError('All calibration photos must have identical resolution.')
        size = current
        ok, corners = cv2.findChessboardCornersSB(gray,(args.cols,args.rows))
        if ok:
            objects.append(obj.copy()); images.append(corners); filenames.append(f)
    if len(objects) < 10:
        raise SystemExit(f'Only {len(objects)} usable views. Capture >=10 varied, sharp views across the whole image.')
    rms,K,dist,rvecs,tvecs = cv2.calibrateCamera(objects,images,size,None,None)
    per_view=[]
    for o,i,r,t in zip(objects,images,rvecs,tvecs):
        projected,_=cv2.projectPoints(o,r,t,K,dist)
        per_view.append(float(np.sqrt(np.mean(np.sum((projected-i)**2,axis=2)))))
    data=dict(image_size=list(size),K=K.tolist(),dist=dist.ravel().tolist(),
              calibration_rms_px=rms,per_view_rms_px=per_view,source_images=filenames,
              demonstration_only=False,
              next_step='Add measured object_points_m, R_base_camera and t_base_camera_m before app pose use.')
    p=Path(args.output);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(data,indent=2))
    print(f'Saved {p}; RMS {rms:.4f}px from {len(objects)} views. Extrinsics/target geometry still required.')

if __name__=='__main__': main()
