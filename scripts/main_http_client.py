"""Run the frozen HTTP load generator with the main-series warmup procedure."""

import asyncio
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import httpcore
import httpx
import numpy as np

from benchmark.artifacts import read_json, write_json, write_jsonl
from benchmark.client import (SECOND, framework_snapshot, make_schedule, preflight, run_window,
                              sample_client, verify_triton_layout)
from benchmark.summary import latency_stats
from benchmark.telemetry import sample_resources
from common.configurations import CONFIGURATIONS
from common.corpus import load_corpus
from common.http_contract import encode_inference, inference_path


def warmup_window(rows, start_s, width_s):
    start, end = start_s * SECOND, (start_s + width_s) * SECOND
    successes = [row for row in rows if row["outcome"] == "success" and start <= row["finished_ns"] < end]
    return {"success_rps": len(successes) / width_s,
            "p95_ms": latency_stats([row["finished_ns"] - row["started_ns"] for row in successes])["p95_ms"]}


def drifted(previous, current):
    for name in ("success_rps", "p95_ms"):
        before, after = previous[name], current[name]
        if before is None or after is None:
            if before != after:
                return True
        elif abs(after - before) > 0.20 * before:
            return True
    return False


async def warmup(client, url, backend, payloads, reference, corpus, settings, timing, directory):
    started = time.monotonic()
    outcomes = Counter()
    windows = []
    step = timing["warmup_step_s"]
    duration = timing["warmup_min_s"]
    total = 0
    while True:
        schedule = make_schedule(settings["rate"], duration, len(payloads), settings["seed"] + total,
                                 settings["validation_fraction"])
        records = await run_window(client, url, backend, schedule, payloads, reference, corpus,
                                   settings | {"duration_s": duration}, time.monotonic_ns())
        outcomes.update(row["outcome"] for row in records)
        if any(row["outcome"] in ("prediction_mismatch", "invalid_response", "oversized_response") for row in records):
            write_jsonl(directory / "warmup_failure.jsonl", records)
            raise ValueError("Warmup produced an incorrect inference response")
        for start in range(0, duration, step):
            windows.append({"start_s": total + start, **warmup_window(records, start, step)})
        total += duration
        drifting = drifted(windows[-2], windows[-1])
        if not drifting or total >= timing["warmup_max_s"]:
            break
        duration = step

    metadata = {"offered_duration_s": total, "elapsed_s": time.monotonic() - started,
                "windows": windows, "outcomes": dict(outcomes),
                "persistent_drift": drifting}
    write_json(directory / "warmup.json", metadata)
    # No outstanding client tasks remain. Allow server work from a client timeout to drain.
    await asyncio.sleep(timing["drain_min_s"])
    return metadata


async def run(directory):
    manifest = read_json(directory / "manifest.json")
    settings, timing = manifest["settings"], manifest["timing"]
    service, backend, _ = CONFIGURATIONS[manifest["configuration"]]
    base = f"http://{service}:8000"
    url = base + inference_path(backend)
    corpus, tensors, reference = load_corpus()
    if (corpus["model_sha256"], corpus["inputs_sha256"], corpus["logits_sha256"]) != (
        manifest["model_sha256"], manifest["inputs_sha256"], manifest["reference_sha256"]
    ):
        raise ValueError("Prepared corpus does not match the main-series manifest")

    payloads = [encode_inference(backend, tensor[None]) for tensor in tensors]
    schedule = make_schedule(settings["rate"], settings["duration_s"], len(payloads), settings["seed"],
                             settings["validation_fraction"])
    write_jsonl(directory / "arrivals.jsonl", (
        {"request_id": index, "scheduled_ns": offset, "corpus_id": corpus["image_ids"][item],
         "validation_sampled": sampled}
        for index, (offset, item, sampled) in enumerate(schedule)
    ))
    cap = settings["in_flight"]
    limits = httpx.Limits(max_connections=cap, max_keepalive_connections=cap,
                          keepalive_expiry=settings["pool_keepalive_expiry_s"])
    async with httpx.AsyncClient(http1=True, http2=False, trust_env=False, timeout=None, limits=limits,
                                 headers={"Accept-Encoding": "identity", "Content-Type": "application/json"}) as client:
        await preflight(client, base, backend, payloads[0], reference[:1], corpus)
        if backend == "triton":
            write_json(directory / "effective_triton_config.json",
                       await verify_triton_layout(client, base, manifest["runtime"]))
        print(f"Ready and numerically verified: {url}", flush=True)
        warmed = await warmup(client, url, backend, payloads, reference, corpus, settings, timing, directory)
        before = await framework_snapshot(client, base, backend)
        samples = [sample_resources()]
        origin = time.monotonic_ns() + 50_000_000
        wall_start = (time.time_ns() + origin - time.monotonic_ns()) / SECOND
        write_json(directory / "measurement.json", {
            "origin_monotonic_ns": origin, "start_utc": datetime.fromtimestamp(wall_start, UTC).isoformat(),
            "duration_ns": round(settings["duration_s"] * SECOND), "target_url": url,
            "boot_id": samples[0].get("boot_id"), "warmup_outcomes": warmed["outcomes"],
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                         "httpx": httpx.__version__, "httpcore": httpcore.__version__},
            "inputs_sha256": corpus["inputs_sha256"], "reference_sha256": corpus["logits_sha256"],
            "transport": {"http": "1.1", "encoding": "JSON", "pool_connections": cap,
                          "keepalive_connections": cap, "keepalive_expiry_s": settings["pool_keepalive_expiry_s"],
                          "body_bytes_by_corpus_id": dict(zip(corpus["image_ids"], map(len, payloads)))},
        })
        print(f"Warmup {warmed['offered_duration_s']}s. Submitting {len(schedule)} measured arrivals.", flush=True)
        monitor = asyncio.create_task(sample_client(samples))
        try:
            rows = await run_window(client, url, backend, schedule, payloads, reference, corpus, settings, origin)
            write_jsonl(directory / "requests.jsonl", rows)
            await asyncio.sleep(timing["drain_min_s"])
            after = await framework_snapshot(client, base, backend)
            samples.append(sample_resources())
        finally:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)
            write_jsonl(directory / "resources_client.jsonl", samples)
        write_json(directory / "framework_counters.json", {"before": before, "after": after})


if __name__ == "__main__":
    asyncio.run(run(Path(sys.argv[1])))
