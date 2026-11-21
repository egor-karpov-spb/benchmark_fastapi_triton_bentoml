import argparse
import hashlib
import json
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np

CORPUS = Path("/corpus")
TRITON_MODEL = "/v2/models/resnet18"


def encode_json(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode()


def read_json(url, payload=None):
    if payload is None:
        request = Request(url)
    else:
        request = Request(url, payload, {"Content-Type": "application/json"})
    with urlopen(request, timeout=10) as response:
        raw = response.read()
        return json.loads(raw) if raw else None


def wait_ready(url):
    deadline = time.monotonic() + 60
    last_error = None
    while time.monotonic() < deadline:
        try:
            with urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError) as error:
            last_error = error
        time.sleep(1)
    raise RuntimeError(f"Readiness deadline exceeded at {url}") from last_error


def load_reference(path, expected_sha):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha:
            raise ValueError(f"Checksum mismatch for {path}")
    return np.load(path, allow_pickle=False)


def encode_inference(service, tensor):
    if tensor.shape != (1, 3, 224, 224):
        raise ValueError("The HTTP client sends exactly one image per request")
    if service != "triton":
        return encode_json({"input": tensor.tolist()})

    return encode_json({
        "inputs": [
            {"name": "input", "shape": list(tensor.shape), "datatype": "FP32", "data": tensor.ravel().tolist()}
        ],
        "outputs": [{"name": "logits"}],
    })


def infer(url, service, payload):
    if service != "triton":
        return np.asarray(read_json(f"{url}/infer", payload), dtype=np.float32)

    response = read_json(f"{url}{TRITON_MODEL}/infer", payload)
    output, = response["outputs"]
    if output["name"] != "logits" or output["datatype"] != "FP32":
        raise ValueError(f"Unexpected Triton output {output['name']} ({output['datatype']})")
    return np.asarray(output["data"], dtype=np.float32).reshape(output["shape"])


def triton_counts(url):
    stats = read_json(f"{url}{TRITON_MODEL}/stats")["model_stats"]
    record, = stats
    return int(record["inference_count"]), int(record["execution_count"])


def load_corpus():
    report = json.loads((CORPUS / "correctness.json").read_text(encoding="utf-8"))
    if not report["passed"]:
        raise ValueError("The saved direct ONNX Runtime correctness check failed")
    tensors = load_reference(CORPUS / "inputs.npy", report["inputs_sha256"])
    reference = load_reference(CORPUS / "reference_logits.npy", report["logits_sha256"])
    return report, tensors, reference


def compare_logits(actual, expected, report, label):
    if actual.shape != (1, 1000) or not np.isfinite(actual).all():
        raise ValueError(f"{label} returned invalid logits with shape {actual.shape}")
    difference = float(np.max(np.abs(actual - expected)))
    if not np.allclose(actual, expected, rtol=report["rtol"], atol=report["atol"]):
        raise ValueError(f"{label} disagrees with the reference (max absolute error {difference})")
    return difference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("service", choices=("fastapi", "triton", "bentoml"))
    service = parser.parse_args().service
    url = f"http://{service}:8000"
    readiness = f"{TRITON_MODEL}/ready" if service == "triton" else "/readyz"
    wait_ready(url + readiness)
    report, tensors, reference = load_corpus()

    config = None
    if service == "triton":
        config = read_json(f"{url}{TRITON_MODEL}/config")
        groups = config["instance_group"]
        if len(groups) != 1 or groups[0]["kind"] != "KIND_CPU" or groups[0]["count"] != 1:
            raise ValueError("Expected one Triton CPU instance")
        if config.get("max_batch_size", 0) != 0 or "dynamic_batching" in config:
            raise ValueError("Unexpected Triton batch configuration")
        counts = triton_counts(url)

    discrepancies = []
    for index in (0, 1, 0):
        actual = infer(url, service, encode_inference(service, tensors[index : index + 1]))
        discrepancies.append(compare_logits(actual, reference[index : index + 1], report, service))

    result = {
        "service": service,
        "ready": True,
        "requests": 3,
        "input_ids": [report["image_ids"][index] for index in (0, 1, 0)],
        "logits_shape": [1, 1000],
        "max_abs_error": max(discrepancies),
        "model_sha256_expected": report["model_sha256"],
    }
    if config is not None:
        after = triton_counts(url)
        count_delta = [end - start for start, end in zip(counts, after)]
        if count_delta != [3, 3]:
            raise ValueError(f"Expected three separate Triton executions, got {count_delta}")
        result["triton"] = {"config": config, "count_delta": count_delta, "server": read_json(f"{url}/v2")}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
