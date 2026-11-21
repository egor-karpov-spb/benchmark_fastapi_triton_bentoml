import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from urllib.error import HTTPError

import numpy as np

from smoke import (
    TRITON_MODEL,
    compare_logits,
    encode_inference,
    encode_json,
    infer,
    load_corpus,
    read_json,
    wait_ready,
)

CONFIGURATIONS = {
    "fastapi_no_batch": ("fastapi", "fastapi", 1),
    "triton_no_batch": ("triton", "triton", 1),
    "bentoml_no_batch": ("bentoml", "bentoml", 1),
    "triton_batch": ("triton-batch", "triton", 4),
    "bentoml_batch": ("bentoml-batch", "bentoml", 4),
}
WAVE_SIZES = (1, 2, 3, 2) + (4,) * 14


def execution_counts(url, backend):
    if backend == "triton":
        stats, = read_json(f"{url}{TRITON_MODEL}/stats")["model_stats"]
        return Counter({
            int(item["batch_size"]): int(item["compute_infer"]["count"])
            for item in stats["batch_stats"]
        })
    return Counter({
        int(size): int(count)
        for size, count in read_json(f"{url}/execution_counts", b"{}").items()
    })


def verify_wave(pool, url, backend, payloads, reference, report, start, size):
    before = execution_counts(url, backend)
    barrier = Barrier(size)

    def send(index):
        barrier.wait(timeout=10)
        label = f"{backend}, input {report['image_ids'][index]}"
        try:
            actual = infer(url, backend, payloads[index])
        except HTTPError as error:
            raise RuntimeError(f"{label} returned HTTP {error.code} in a group of {size}") from error
        return compare_logits(actual, reference[index : index + 1], report, label)

    errors = list(pool.map(send, range(start, start + size)))
    after = execution_counts(url, backend)
    if any(after[key] < count for key, count in before.items()):
        raise ValueError("The execution counters reset during a request group")
    observed = after - before
    if sum(batch * count for batch, count in observed.items()) != size:
        raise ValueError(f"Expected execution counters to cover {size} images, got {observed}")
    return {"requests": size, "execution_batches": dict(observed), "max_abs_error": max(errors)}


def verify_single_image_limit(url):
    two_images = np.zeros((2, 3, 224, 224), dtype=np.float32)
    try:
        read_json(f"{url}/infer", encode_json({"input": two_images.tolist()}))
    except HTTPError as error:
        if error.code in (400, 422):
            return error.code
        raise
    raise ValueError("The Python HTTP endpoint accepted a client-side batch")


def verify_triton_config(url, max_batch_size):
    config = read_json(f"{url}{TRITON_MODEL}/config")
    expected_size = max_batch_size if max_batch_size > 1 else 0
    groups = config["instance_group"]
    if len(groups) != 1 or groups[0]["kind"] != "KIND_CPU" or groups[0]["count"] != 1:
        raise ValueError("Expected one Triton CPU instance")
    if config["max_batch_size"] != expected_size or ("dynamic_batching" in config) != (expected_size > 0):
        raise ValueError("Unexpected Triton batching configuration")
    return config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("configuration", choices=CONFIGURATIONS)
    configuration = parser.parse_args().configuration
    service, backend, max_batch_size = CONFIGURATIONS[configuration]
    url = f"http://{service}:8000"
    wait_ready(url + (f"{TRITON_MODEL}/ready" if backend == "triton" else "/readyz"))
    triton_config = verify_triton_config(url, max_batch_size) if backend == "triton" else None
    report, tensors, reference = load_corpus()
    if len(tensors) != sum(WAVE_SIZES):
        raise ValueError("The request groups must cover the entire prepared corpus once")
    within_tolerance = np.isclose(
        reference[:, None, :], reference[None, :, :], rtol=report["rtol"], atol=report["atol"]
    ).all(axis=2)
    if np.count_nonzero(within_tolerance) != len(reference):
        raise ValueError("Some reference outputs are too similar to detect swapped responses")

    payloads = [encode_inference(backend, tensor[None]) for tensor in tensors]
    waves = []
    start = 0
    histogram = Counter()
    with ThreadPoolExecutor(max_workers=max(WAVE_SIZES)) as pool:
        for size in WAVE_SIZES:
            wave = verify_wave(pool, url, backend, payloads, reference, report, start, size)
            waves.append(wave)
            histogram.update(wave["execution_batches"])
            start += size

    if waves[0]["execution_batches"] != {1: 1} or max(histogram) > max_batch_size:
        raise ValueError(f"Observed invalid execution batch sizes: {histogram}")
    if max_batch_size > 1 and not any(1 < size < max_batch_size for size in histogram):
        raise ValueError(f"No partial multi-image execution observed: {histogram}")

    rejection = verify_single_image_limit(url) if backend != "triton" else None
    result = {
        "configuration": configuration,
        "service": service,
        "ready": True,
        "requests": len(tensors),
        "image_ids": report["image_ids"],
        "model_sha256": report["model_sha256"],
        "max_abs_error": max(wave["max_abs_error"] for wave in waves),
        "isolated_single_completed": True,
        "execution_batches": dict(sorted(histogram.items())),
        "waves": waves,
    }
    if triton_config is not None:
        result["triton_config"] = triton_config
    else:
        result["multi_image_rejected_status"] = rejection
    print(json.dumps(result))


if __name__ == "__main__":
    main()
