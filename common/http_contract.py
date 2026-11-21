import json

import numpy as np

from common.configurations import TRITON_MODEL


def encode_json(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode()


def inference_path(backend):
    return f"{TRITON_MODEL}/infer" if backend == "triton" else "/infer"


def readiness_path(backend):
    return f"{TRITON_MODEL}/ready" if backend == "triton" else "/readyz"


def encode_inference(backend, tensor):
    if tensor.shape != (1, 3, 224, 224) or tensor.dtype != np.float32:
        raise ValueError("The HTTP client sends exactly one FP32 image per request")
    if backend != "triton":
        return encode_json({"input": tensor.tolist()})
    return encode_json({
        "inputs": [
            {"name": "input", "shape": list(tensor.shape), "datatype": "FP32", "data": tensor.ravel().tolist()}
        ],
        "outputs": [{"name": "logits"}],
    })


def decode_logits(backend, response):
    if backend == "triton":
        output, = response["outputs"]
        if output["name"] != "logits" or output["datatype"] != "FP32":
            raise ValueError("Unexpected Triton output name or datatype")
        logits = np.asarray(output["data"], dtype=np.float32).reshape(output["shape"])
    else:
        logits = np.asarray(response, dtype=np.float32)
    if logits.shape != (1, 1000) or not np.isfinite(logits).all():
        raise ValueError("Expected finite logits of shape [1, 1000]")
    return logits
