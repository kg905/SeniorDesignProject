"""Bundle only a genuinely trained AND evaluated export; never manufacture model files."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def build(model, output, root=None):
    root = Path(root or Path(__file__).resolve().parents[2])
    model, output = Path(model), Path(output)
    if output.exists():
        raise FileExistsError("Use a new handoff ZIP")
    report = json.loads((model / "test.json").read_text())
    if not report.get("n_images") or not report.get("model_sha256"):
        raise ValueError("Need a trained classifier and its checksum-bound evaluation report")
    fusion = (model / "fusion.json").exists()
    weights = model / ("posture_fusion.pt" if fusion else "posture.joblib")
    if hashlib.sha256(weights.read_bytes()).hexdigest() != report["model_sha256"]:
        raise ValueError("Evaluation/model checksum mismatch")
    files = {}
    files["models/posture_fusion.pt" if fusion else "models/posture_model.joblib"] = weights
    files["models/test.json"] = model / "test.json"
    if (model / "training_feature_percentiles.json").exists():
        files["models/training_feature_percentiles.json"] = model / "training_feature_percentiles.json"
    from nestwatch.assets import classifier_assets
    import joblib
    artifact = json.loads((model / "fusion.json").read_text()) if fusion else joblib.load(weights)
    if fusion:
        if artifact.get("model_sha256") != report["model_sha256"]:
            raise ValueError("Fusion configuration/model mismatch")
        if hashlib.sha256((model / "fusion.json").read_bytes()).hexdigest() != report.get("config_sha256"):
            raise ValueError("Fusion configuration/evaluation checksum mismatch")
        files["models/fusion.json"] = model / "fusion.json"
        files["FUSION.md"] = root / "docs/FUSION_GEOMETRY_V2.md"
        files["requirements-hybrid.txt"] = root / "training/requirements-hybrid.txt"
    for name, expected in classifier_assets(artifact).items():
        path = root / "models" / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("MediaPipe asset checksum mismatch")
        files[f"models/{name}"] = path
        receipt = path.with_name(path.name + ".source.json")
        if receipt.exists():
            files[f"models/{receipt.name}"] = receipt
    adapter = artifact.get("vision_adapter")
    if adapter is not None:
        from nestwatch.hybrid_vision import validate_adapter
        validate_adapter(adapter)
        path = root / "models" / adapter["yolo_name"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != adapter["yolo_sha256"]:
            raise ValueError("YOLO asset checksum mismatch")
        files[f"models/{path.name}"] = path
        files["requirements-hybrid.txt"] = root / "training/requirements-hybrid.txt"
        files["HYBRID.md"] = root / "past-models/workflows/HYBRID_ALTERNATIVE.md"
        for name in ("YOLO_ATTRIBUTION.md", "YOLO_LICENSE.txt"):
            if (root / "models" / name).exists():
                files[f"models/{name}"] = root / "models" / name
    for name in ("validation.json", "classifier_search.json"):
        if (model / name).exists():
            files[f"models/{name}"] = model / name
    for name in ("monitor_pi5.py", "test_model.py", "alarm_receiver.py", "requirements-pi5.txt", "nestwatch-camera.service", "nestwatch-alarm.service"):
        files[name] = root / "deploy/single-model" / name
    files["README.md"] = root / "docs/PI5_HANDOFF.md"
    files["PROTOCOL.md"] = root / "docs/ALARM_PROTOCOL.md"
    files["reference/SIDS_Pi5_Team_Handoff.pdf"] = root / "docs/reference/SIDS_Pi5_Team_Handoff.pdf"
    # Include the shared predictor/feature code, not notebooks or raw images.
    runtime_modules = ("__init__.py", "camera.py", "alarm_runtime.py", "policy.py", "transport.py",
                       "tcp_alarm.py", "display.py", "showcase.py", "metrics_model.py",
                       "learning.py", "features.py", "vision.py", "hybrid_vision.py", "data.py", "assets.py",
                       "geometry_display.py", "frame_roi.py", "capture.py", "annotate_torso.py", "torso_pose.py")
    if fusion:
        runtime_modules += ("fusion.py", "fusion_model.py")
    for name in runtime_modules:
        path = root / "src/nestwatch" / name
        files[f"src/nestwatch/{path.name}"] = path
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, name)
        archive.writestr("SHA256SUMS.json", json.dumps({name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()}, indent=2))
    return str(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(build(args.model, args.output))
