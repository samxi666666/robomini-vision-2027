"""Compare the public model and code with the submitted copy without logging local paths."""
import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path("models/rune_plate_harsh_v1.onnx")
SUBMITTED_SHA = "e9a0a2fc93162bbc4cea3a8a2973329d653bb4cbcf7500c0491390d08bbb80f9"
PUBLIC_SHA = "594d8603adaa81660b41d33ed32b2b282f5c86406cb52277f12e8022bbe68921"


def check(submission):
    original = submission / "algorithm"
    data = (original / MODEL).read_bytes()
    public = (ROOT / MODEL).read_bytes()
    for blob, expected in [(data, SUBMITTED_SHA), (public, PUBLIC_SHA)]:
        if hashlib.sha256(blob).hexdigest() != expected:
            raise ValueError("Unexpected ONNX file")
    # Preserve all graph bytes, changing only the local training directory
    # within the exporter's human-readable description.
    marker = b"Ultralytics YOLO11n model trained on "
    start = data.index(marker) + len(marker)
    end = data.index(b"/work/harsh_mixed_dataset/dataset.yaml", start)
    if not (len(data) == len(public) and data[:start] == public[:start]
            and data[end:] == public[end:] and public[start:end].startswith(b"/workspace/")):
        raise ValueError("Model differs outside the description path")
    for folder in ["energy_aim", "config", "scenes", "tools", "tests"]:
        for path in (original / folder).rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            relative = path.relative_to(original)
            expected = path.read_bytes()
            if relative.as_posix() in ("energy_aim/camera_profile.py", "config/simulator_files.json"):
                expected = expected.replace(SUBMITTED_SHA.encode(), PUBLIC_SHA.encode())
            if expected != (ROOT / relative).read_bytes():
                raise ValueError(f"Different source file: {relative}")
    print("Match: model graph, inference, simulation, configuration, scenes, tools and tests.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path, help="Extracted ROBOMINI_2027 folder")
    check(parser.parse_args().submission)
