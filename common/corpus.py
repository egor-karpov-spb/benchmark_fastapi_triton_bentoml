import hashlib
import json
from pathlib import Path

import numpy as np


def load_reference(path, expected_sha):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha:
            raise ValueError(f"Checksum mismatch for {path}")
    return np.load(path, allow_pickle=False)


def load_corpus(directory=Path("/corpus")):
    report = json.loads((directory / "correctness.json").read_text(encoding="utf-8"))
    if not report["passed"]:
        raise ValueError("The saved direct ONNX Runtime correctness check failed")
    tensors = load_reference(directory / "inputs.npy", report["inputs_sha256"])
    reference = load_reference(directory / "reference_logits.npy", report["logits_sha256"])
    count = len(report["image_ids"])
    if (
        not count or tensors.shape != (count, 3, 224, 224) or reference.shape != (count, 1000)
        or tensors.dtype != np.float32 or reference.dtype != np.float32
    ):
        raise ValueError("Prepared corpus and reference shapes must match the manifest")
    return report, tensors, reference
