"""Select the verified CV baseline or an explicitly configured YOLO ROI front end."""
from pathlib import Path
from .detector import Detector


def create_detector(backend="cv", color="blue", *, weights=None,
                    classes="rune_plate", conf=.25, imgsz=640, device="cpu", padding=.2, adaptive_roi=True):
    if backend == "cv":
        if weights:
            raise ValueError("Set --detector yolo-roi when providing YOLO weights")
        return Detector(color)
    if backend != "yolo-roi":
        raise ValueError("detector backend must be cv or yolo-roi")
    if not weights:
        raise ValueError("YOLO ROI mode requires local, task-trained --yolo-weights")
    names = tuple(x.strip() for x in classes.split(",") if x.strip()) if isinstance(classes, str) else tuple(classes)
    if not names:
        raise ValueError("At least one target class name is required")
    from .hybrid_detector import HybridDetector, UltralyticsProposals
    if Path(weights).suffix.lower() == '.onnx':
        from .onnx_detector import OnnxProposals
        provider = OnnxProposals(weights, classes=names, conf=conf, imgsz=imgsz, device=device or None)
    else:
        provider = UltralyticsProposals(weights, classes=names, conf=conf, imgsz=imgsz, device=device or None)
    return HybridDetector(color=color, proposal_provider=provider, padding=padding, classes=names, adaptive_roi=adaptive_roi)


def add_detector_arguments(parser):
    parser.add_argument("--detector", choices=["cv", "yolo-roi"], default="cv")
    parser.add_argument("--yolo-weights", help="existing local weights trained for rune_plate; no automatic download")
    parser.add_argument("--yolo-classes", default="rune_plate", help="comma-separated allowed model class names")
    parser.add_argument("--yolo-conf", type=float, default=.25)
    parser.add_argument("--yolo-imgsz", type=int, default=640)
    parser.add_argument("--yolo-device", default="cpu", help="Ultralytics device, e.g. cpu or mps")
    parser.add_argument("--classic-roi", action="store_true", help="Use the 0.3.2 ROI pass only")
    parser.add_argument("--roi-padding", type=float, default=.2, help="fraction added on each ROI side")


def detector_from_arguments(args):
    return create_detector(args.detector, args.color, weights=args.yolo_weights,
                           classes=args.yolo_classes, conf=args.yolo_conf, imgsz=args.yolo_imgsz,
                           device=args.yolo_device, padding=args.roi_padding, adaptive_roi=not getattr(args, "classic_roi", False))
