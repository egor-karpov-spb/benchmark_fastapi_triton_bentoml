import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import torch
from torchvision.models import ResNet18_Weights, resnet18

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
CACHE = ARTIFACTS / "cache"
MODEL = ARTIFACTS / "model" / "resnet18.onnx"
CORPUS = ARTIFACTS / "corpus"
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
WEIGHTS_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
OPSET = 17


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_manifest(path, manifest):
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def download(url, path):
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with urlopen(url, timeout=45) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_source():
    weights_path = CACHE / Path(WEIGHTS.url).name
    download(WEIGHTS.url, weights_path)
    fingerprint = sha256(weights_path)
    if fingerprint != WEIGHTS_SHA256:
        raise ValueError(f"Unexpected checkpoint SHA-256: {fingerprint}")
    model = resnet18()
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True))
    return model.eval(), fingerprint
