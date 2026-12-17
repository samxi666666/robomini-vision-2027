"""Reproduce DCXW100 intrinsics using paired, contiguous five-fold evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'releases' / 'dcxw100'
SIZE = (1280, 720)
BOARD = (9, 6)


def project_error(obj, points, k, d):
    ok, r, t = cv2.solvePnP(obj, points, k, d)
    if not ok:
        raise ValueError('checkerboard pose failed')
    residual = cv2.projectPoints(obj, r, t, k, d)[0].reshape(-1, 2) - points
    return float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))


def fit(obj, images, ids):
    rms, k, d, _, _ = cv2.calibrateCamera(
        [obj]*len(ids), [images[i] for i in ids], SIZE, None, None,
        flags=cv2.CALIB_USE_LU)
    if not np.isfinite(rms) or not np.isfinite(k).all() or not np.isfinite(d).all():
        raise ValueError('Nonfinite parameters')
    return rms, k, d


def select(obj, images, ids):
    full = fit(obj, images, ids)
    e = np.array([project_error(obj, images[i], *full[1:]) for i in ids])
    med = np.median(e)
    cutoff = float(med + 3*1.4826*np.median(abs(e-med)))
    kept = [i for i, value in zip(ids, e) if value <= cutoff]
    if len(kept) < 10:
        raise ValueError('Insufficient remaining views')
    return full, fit(obj, images, kept), kept, cutoff


def stats(values):
    return dict(median_px=float(np.median(values)),mean_px=float(np.mean(values)),
                rms_px=float(np.sqrt(np.mean(np.square(values)))))


def audit(photo_dir=None):
    raw = json.loads((DATA/'original.json').read_text())
    rows = json.loads((DATA/'corners.json').read_text())
    if (raw['image_size'] != list(SIZE) or raw['inner_corners'] != list(BOARD)
            or len(rows) != 50 or [r['name'] for r in rows] != raw['source_images']
            or len({r['sha256'] for r in rows}) != 50):
        raise ValueError('Unexpected session structure')
    obj = np.zeros((54,3), np.float32)
    obj[:,:2] = np.mgrid[:9,:6].T.reshape(-1,2)*np.array(raw['square_size_mm'])/1000
    images = [np.asarray(row['xy'],np.float32) for row in rows]
    if np.shape(images) != (50,54,2) or not np.isfinite(images).all():
        raise ValueError('Invalid measured points')
    if photo_dir:
        for row, points in zip(rows,images):
            blob = (photo_dir/row['name']).read_bytes()
            if hashlib.sha256(blob).hexdigest() != row['sha256']:
                raise ValueError('Image mismatch '+row['name'])
            image = cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_COLOR)
            if image is None or image.shape[1::-1] != SIZE:
                raise ValueError(row['name'])
            ok, xy = cv2.findChessboardCornersSB(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),BOARD)
            if not ok or min(np.abs(xy[:,0]-p).max() for p in (points,points[::-1])) > .1:
                raise ValueError('Check OpenCV version or corner extraction: '+row['name'])
    ids = list(range(len(rows)))
    full, robust, kept, cutoff = select(obj,images,ids)
    folds, errors = [], []
    for group in np.array_split(ids,5):
        train = [i for i in ids if i not in group]
        a,b,keep,threshold = select(obj, images, train)
        scores = [[project_error(obj, images[i], *model[1:]) for model in (a,b)] for i in group]
        errors.extend(scores)
        folds.append(dict(test=[rows[i]['name'] for i in group],
                          excluded_train=[rows[i]['name'] for i in train if i not in keep],
                          cutoff_px=threshold, full_and_filtered_px=scores))
    held = np.array(errors)
    rms,k,d = robust
    profile = dict(model='DCXW100', nominal_megapixels=1, image_size=list(SIZE),
                   K=k.tolist(), dist=d.ravel().tolist(), calibration_status='measured_filtered',
                   calibration_rms_px=float(rms), used_views=len(kept), total_views=len(rows),
                   session='20261216_214833_055640', square_size_mm=raw['square_size_mm'],
                   square_size_source=raw['square_size_source'], inner_corners=list(BOARD),
                   distortion_model='opencv_k1_k2_p1_p2_k3', remap_by_default=False,
                   note='Estimated on the delivered 720p stream. Do not apply two corrections.')
    result = dict(opencv=cv2.__version__, numpy=np.__version__, corner_source='OpenCV 4.12.0 findChessboardCornersSB',
                  full_refit_rms_px=float(full[0]), original_rms_px=raw['calibration_rms_px'],
                  threshold_px=cutoff, excluded=[r['name'] for i,r in enumerate(rows) if i not in kept],
                  profile=profile, held_out_full=stats(held[:,0]), held_out_filtered=stats(held[:,1]),
                  folds=folds, corner_min=np.min(images,axis=(0,1)).tolist(),
                  corner_max=np.max(images,axis=(0,1)).tolist(),
                  views=[dict(name=r['name'],included=i in kept,
                         original_rms_px=raw['per_view_rms_px'][i],
                         filtered_model_rms_px=project_error(obj,images[i],k,d))
                         for i,r in enumerate(rows)])
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--photos',type=Path,help='Optional original PNG directory for pixel-level verification')
    parser.add_argument('--check',action='store_true',help='Compare the fit against installed calibration')
    opts=parser.parse_args()
    cv2.setNumThreads(3)
    result=audit(opts.photos)
    if opts.check:
        config=json.loads((ROOT/'config/dcxw100.json').read_text())
        for field,eps in [('K',.1),('dist',.001),('calibration_rms_px',.002)]:
            np.testing.assert_allclose(result['profile'][field],config[field],rtol=0,atol=eps)
        if config['used_views'] != result['profile']['used_views']:
            raise ValueError('View selection mismatch')
    print(json.dumps(result,indent=2,allow_nan=False))
