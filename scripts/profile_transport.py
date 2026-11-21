"""Short pilot timings for Python JSON processing and ORT compute."""

import json
import time
from pathlib import Path

import numpy as np

from common.ort_model import ResNet18


def distribution(samples):
    return {"calls": len(samples), "p50_ms": float(np.median(samples)),
            "p95_ms": float(np.percentile(samples, 95))}


def milliseconds(start):
    return (time.perf_counter_ns() - start) / 1_000_000


def main():
    inputs = np.load("/corpus/inputs.npy", allow_pickle=False)
    expected = np.load("/corpus/reference_logits.npy", allow_pickle=False)
    reference = json.loads(Path("/corpus/correctness.json").read_text(encoding="utf-8"))
    model = ResNet18()
    options = model.session.get_session_options()
    batches = {}
    for size in (1, 4, 8):
        for i in range(8):
            model.predict(inputs[i:i + size], size)
        samples = []
        for i in range(24):
            start = time.perf_counter_ns()
            result = model.predict(inputs[i:i + size], size)
            samples.append(milliseconds(start))
            if not np.allclose(result, expected[i:i + size], rtol=reference["rtol"], atol=reference["atol"]):
                raise ValueError("Direct profile disagrees with the prepared references")
        batches[str(size)] = distribution(samples)

    encoded = [json.dumps({"input": x[None].tolist()}, separators=(",", ":")).encode() for x in inputs[:24]]
    decode = []
    for body, expected_tensor in zip(encoded, inputs):
        start = time.perf_counter_ns()
        tensor = np.asarray(json.loads(body)["input"], dtype=np.float32)
        decode.append(milliseconds(start))
        if not np.array_equal(tensor[0], expected_tensor):
            raise ValueError("JSON changed the input tensor")
    print(json.dumps({
        "intra_op_threads": options.intra_op_num_threads,
        "direct_batches": batches,
        "json_decode_to_fp32": distribution(decode),
        "request_body_bytes": {"min": min(map(len, encoded)), "max": max(map(len, encoded))},
    }))


if __name__ == "__main__":
    main()
