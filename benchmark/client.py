import argparse
import asyncio
import json
import math
import random
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import httpcore
import httpx
import numpy as np

from benchmark.artifacts import read_json, write_json, write_jsonl
from benchmark.telemetry import sample_resources
from common.configurations import CONFIGURATIONS, TRITON_MODEL
from common.corpus import load_corpus
from common.http_contract import decode_logits, encode_inference, inference_path, readiness_path

SECOND = 1_000_000_000
MAX_RESPONSE_BYTES = 1024**2


def make_schedule(rate, duration, corpus_size, seed, validation_fraction):
    duration_ns = round(duration * SECOND)
    arrivals = [
        round(index * SECOND / rate)
        for index in range(math.ceil(rate * duration))
        if round(index * SECOND / rate) < duration_ns
    ]
    order = list(range(corpus_size))
    random.Random(seed).shuffle(order)
    samples = min(len(arrivals), max(1, math.ceil(len(arrivals) * validation_fraction)))
    checked = set(random.Random(seed ^ 0x5915).sample(range(len(arrivals)), samples))
    return [
        (offset, order[index % corpus_size], index in checked)
        for index, offset in enumerate(arrivals)
    ]


async def issue(client, url, backend, payload, expected, tolerance, row, origin_ns, deadline):
    start = time.monotonic_ns()
    row["started_ns"] = start - origin_ns
    row["deadline_ns"] = row["started_ns"] + round(deadline * SECOND)
    row["request_body_bytes"] = len(payload)
    response_body = bytearray()

    async def trace(event, _):
        if event == "http11.send_request_headers.started":
            row["headers_started_ns"] = time.monotonic_ns() - origin_ns
        elif event == "http11.send_request_body.complete":
            row["request_body_complete"] = True
        elif event == "connection.connect_tcp.started":
            row["connection_open_attempted"] = True

    try:
        async with asyncio.timeout(deadline):
            async with client.stream("POST", url, content=payload, extensions={"trace": trace}) as response:
                row["http_status"] = response.status_code
                async for chunk in response.aiter_raw():
                    row["response_body_bytes"] += len(chunk)
                    if row["response_body_bytes"] > MAX_RESPONSE_BYTES:
                        row["outcome"] = "oversized_response"
                        return
                    response_body.extend(chunk)
                row["finished_ns"] = time.monotonic_ns() - origin_ns
    except TimeoutError:
        if row["finished_ns"] is None:
            row["outcome"] = "timeout"
            return
    except httpx.RequestError as error:
        row.update(outcome="connection_error", error=type(error).__name__)
        return
    except Exception as error:
        row.update(outcome="generator_error", error=f"{type(error).__name__}: {error}"[:200])
        return
    finally:
        if row["finished_ns"] is None:
            row["finished_ns"] = time.monotonic_ns() - origin_ns

    if row["finished_ns"] > row["deadline_ns"]:
        row["outcome"] = "timeout"
    elif not 200 <= row["http_status"] < 300:
        row["outcome"] = "http_error"
    else:
        try:
            logits = decode_logits(backend, json.loads(response_body))
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            row.update(outcome="invalid_response", error=str(error)[:200])
            return
        row["outcome"] = "success"
        if row["validation_sampled"]:
            passed = bool(np.allclose(logits, expected, rtol=tolerance["rtol"], atol=tolerance["atol"]))
            row["validation"] = {"passed": passed, "max_abs_error": float(np.max(np.abs(logits - expected)))}
            if not passed:
                row["outcome"] = "prediction_mismatch"


async def run_window(client, url, backend, schedule, payloads, references, report, settings, origin_ns):
    records = [None] * len(schedule)
    pending = set()
    end = origin_ns + round(settings["duration_s"] * SECOND)
    interval_ns = SECOND / settings["rate"]

    async def dispatch(row, corpus_index, target):
        if time.monotonic_ns() - target >= interval_ns or time.monotonic_ns() >= end:
            row.update(outcome="scheduler_miss", finished_ns=time.monotonic_ns() - origin_ns)
            return
        await issue(
            client, url, backend, payloads[corpus_index], references[corpus_index : corpus_index + 1],
            report, row, origin_ns, settings["deadline_s"],
        )

    for request_id, (scheduled_ns, corpus_index, validate) in enumerate(schedule):
        target = origin_ns + scheduled_ns
        delay = target - time.monotonic_ns()
        if delay > 0:
            await asyncio.sleep(delay / SECOND)
        row = {
            "request_id": request_id,
            "corpus_id": report["image_ids"][corpus_index],
            "scheduled_ns": scheduled_ns,
            "started_ns": None,
            "finished_ns": None,
            "headers_started_ns": None,
            "deadline_ns": None,
            "http_status": None,
            "request_body_bytes": 0,
            "response_body_bytes": 0,
            "request_body_complete": False,
            "connection_open_attempted": False,
            "validation_sampled": validate,
            "validation": None,
        }
        records[request_id] = row
        now = time.monotonic_ns()
        if now - target >= interval_ns or now >= end:
            row.update(outcome="scheduler_miss", finished_ns=now - origin_ns)
        elif len(pending) >= settings["in_flight"]:
            row.update(outcome="client_cap", finished_ns=now - origin_ns)
        else:
            task = asyncio.create_task(dispatch(row, corpus_index, target))
            pending.add(task)
            task.add_done_callback(pending.discard)
    if pending:
        await asyncio.gather(*pending)
    await asyncio.sleep(max(0, (end - time.monotonic_ns()) / SECOND))
    return records


async def preflight(client, base_url, backend, payload, reference, report):
    deadline = time.monotonic() + 120
    while True:
        try:
            async with asyncio.timeout(2):
                ready = await client.get(base_url + readiness_path(backend))
            if ready.status_code == 200:
                break
        except (TimeoutError, httpx.RequestError):
            pass
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Readiness deadline exceeded at {base_url}")
        await asyncio.sleep(1)
    async with asyncio.timeout(10):
        result = await client.post(base_url + inference_path(backend), content=payload)
        result.raise_for_status()
    logits = decode_logits(backend, result.json())
    if not np.allclose(logits, reference, rtol=report["rtol"], atol=report["atol"]):
        raise ValueError("Preflight inference disagrees with the reference")


async def verify_triton_layout(client, base_url, runtime):
    async with asyncio.timeout(5):
        response = await client.get(base_url + TRITON_MODEL + "/config")
        response.raise_for_status()
    config = response.json()
    group, = config["instance_group"]
    batches = runtime["max_batch_size"]
    if (
        group["kind"] != "KIND_CPU" or group["count"] != runtime["replicas"]
        or int(config["parameters"]["intra_op_thread_count"]["string_value"]) != runtime["intra_op_threads"]
        or config["max_batch_size"] != (batches if batches > 1 else 0)
        or ("dynamic_batching" in config) != (batches > 1)
    ):
        raise ValueError("Triton loaded a different CPU layout or batching mode")
    if batches > 1 and int(config["dynamic_batching"]["max_queue_delay_microseconds"]) != runtime["batch_latency"]:
        raise ValueError("Triton loaded a different batching queue delay")
    return config


async def framework_snapshot(client, base_url, backend):
    try:
        async with asyncio.timeout(2):
            if backend == "triton":
                response = await client.get(base_url + TRITON_MODEL + "/stats")
            else:
                response = await client.post(base_url + "/execution_counts", content=b"{}")
            response.raise_for_status()
        return {"data": response.json()}
    except (TimeoutError, httpx.HTTPError, ValueError) as error:
        return {"error": type(error).__name__}


async def sample_client(samples):
    next_sample = time.monotonic()
    while True:
        samples.append(sample_resources())
        next_sample += 1
        await asyncio.sleep(max(0, next_sample - time.monotonic()))


async def run(directory):
    manifest = read_json(directory / "manifest.json")
    settings = manifest["settings"]
    service, backend, _ = CONFIGURATIONS[manifest["configuration"]]
    base_url = "http://127.0.0.1:8000" if manifest["expect_unavailable"] else f"http://{service}:8000"
    url = base_url + inference_path(backend)
    report, tensors, references = load_corpus()
    if report["model_sha256"] != manifest["model_sha256"]:
        raise ValueError("Prepared references do not match the selected model")
    payloads = [encode_inference(backend, tensor[None]) for tensor in tensors]
    print(f"Prepared {len(payloads)} payloads for {manifest['configuration']}", flush=True)
    schedule = make_schedule(
        settings["rate"], settings["duration_s"], len(tensors), settings["seed"], settings["validation_fraction"],
    )
    write_jsonl(directory / "arrivals.jsonl", (
        {"request_id": index, "scheduled_ns": offset, "corpus_id": report["image_ids"][item],
         "validation_sampled": sampled}
        for index, (offset, item, sampled) in enumerate(schedule)
    ))
    limits = httpx.Limits(
        max_connections=settings["in_flight"], max_keepalive_connections=settings["in_flight"], keepalive_expiry=30,
    )
    async with httpx.AsyncClient(
        http1=True, http2=False, trust_env=False, timeout=None, limits=limits,
        headers={"Accept-Encoding": "identity", "Content-Type": "application/json"},
    ) as client:
        if not manifest["expect_unavailable"]:
            await preflight(client, base_url, backend, payloads[0], references[:1], report)
            if backend == "triton":
                write_json(directory / "effective_triton_config.json", await verify_triton_layout(
                    client, base_url, manifest["runtime"],
                ))
        warmup_outcomes = {}
        if settings["warmup_s"]:
            warmup_settings = settings | {"duration_s": settings["warmup_s"]}
            warmup = make_schedule(
                settings["rate"], settings["warmup_s"], len(tensors), settings["seed"], settings["validation_fraction"],
            )
            warmup_records = await run_window(
                client, url, backend, warmup, payloads, references, report, warmup_settings, time.monotonic_ns(),
            )
            warmup_outcomes = dict(Counter(row["outcome"] for row in warmup_records))

        before = await framework_snapshot(client, base_url, backend)
        samples = [sample_resources()]
        origin_ns = time.monotonic_ns() + 50_000_000
        wall_start_ns = time.time_ns() + origin_ns - time.monotonic_ns()
        write_json(directory / "measurement.json", {
            "origin_monotonic_ns": origin_ns,
            "start_utc": datetime.fromtimestamp(wall_start_ns / SECOND, UTC).isoformat(),
            "duration_ns": round(settings["duration_s"] * SECOND),
            "target_url": url,
            "boot_id": samples[0].get("boot_id"),
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                         "httpx": httpx.__version__, "httpcore": httpcore.__version__},
            "warmup_outcomes": warmup_outcomes,
            "transport": {"http": "1.1", "encoding": "JSON", "pool_connections": settings["in_flight"],
                          "keepalive_connections": settings["in_flight"], "keepalive_expiry_s": 30,
                          "body_bytes_by_corpus_id": dict(zip(report["image_ids"], map(len, payloads)))},
            "inputs_sha256": report["inputs_sha256"],
            "reference_sha256": report["logits_sha256"],
        })
        monitor = asyncio.create_task(sample_client(samples))
        try:
            print(f"Submitting {len(schedule)} scheduled arrivals at {settings['rate']} requests/s", flush=True)
            records = await run_window(client, url, backend, schedule, payloads, references, report, settings, origin_ns)
            print(f"Recorded {len(records)} terminal outcomes", flush=True)
            write_jsonl(directory / "requests.jsonl", records)
            await asyncio.sleep(max(1.1, settings["deadline_s"]))
            after = await framework_snapshot(client, base_url, backend)
            samples.append(sample_resources())
        finally:
            monitor.cancel()
            await asyncio.gather(monitor, return_exceptions=True)
            write_jsonl(directory / "resources_client.jsonl", samples)
        write_json(directory / "framework_counters.json", {"before": before, "after": after})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_path", type=Path)
    asyncio.run(run(parser.parse_args().run_path))
