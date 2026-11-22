import csv
from collections import Counter
from json import JSONDecodeError
from statistics import quantiles

from benchmark.artifacts import read_json, read_jsonl, write_json, write_jsonl

SECOND = 1_000_000_000


def latency_stats(values):
    if not values:
        return {"p50_ms": None, "p95_ms": None}
    cuts = quantiles(values, n=100, method="inclusive") if len(values) > 1 else values * 99
    return {"p50_ms": cuts[49] / 1_000_000, "p95_ms": cuts[94] / 1_000_000}


def resource_metrics(rows, measurement, expected_cpu, expected_memory):
    origin = measurement["origin_monotonic_ns"]
    end = origin + measurement["duration_ns"]
    duration = (end - origin) / SECOND
    errors = []
    good = [row for row in rows if "error" not in row]
    if len(good) < 2 or good[0]["monotonic_ns"] > origin or good[-1]["monotonic_ns"] < end:
        return None, ["missing measurement boundary samples"]
    cpu_seconds = 0
    peak_cpu = 0
    weighted_memory = 0
    peak_memory = 0
    for left, right in zip(good, good[1:]):
        a, b = left["monotonic_ns"], right["monotonic_ns"]
        overlap = min(b, end) - max(a, origin)
        if overlap <= 0:
            continue
        if b - a > 2.5 * SECOND:
            errors.append("sampling gap exceeded 2.5 seconds")
        for sample in (left, right):
            if sample["boot_id"] != measurement["boot_id"]:
                errors.append("container clocks do not share the client boot ID")
            quota, period = sample["cpu_max"].split()
            if quota == "max" or int(quota) / int(period) != expected_cpu:
                errors.append("CPU quota mismatch")
            if sample["memory_max"] != str(expected_memory):
                errors.append("memory limit mismatch")
        used = right["cpu_stat"]["usage_usec"] - left["cpu_stat"]["usage_usec"]
        if used < 0:
            errors.append("CPU counter reset")
        cores = used * 1000 / (b - a)
        cpu_seconds += cores * overlap / SECOND
        peak_cpu = max(peak_cpu, cores)
        # Memory is sampled, rather than interpolated as a cumulative counter.
        weighted_memory += left["memory_current_bytes"] * overlap / SECOND
        peak_memory = max(peak_memory, left["memory_current_bytes"], right["memory_current_bytes"])
    return {
        "accounting": {"cpu_percent": "100% of assigned quota", "memory": "cgroup v2 memory.current"},
        "cpu_seconds": cpu_seconds,
        "mean_cpu_percent_of_quota": 100 * cpu_seconds / (duration * expected_cpu),
        "peak_cpu_percent_of_quota": 100 * peak_cpu / expected_cpu,
        "mean_memory_bytes": weighted_memory / duration,
        "peak_memory_bytes": peak_memory,
    }, sorted(set(errors))


def pending_curve(rows, duration_ns):
    events = Counter({0: 0, duration_ns: 0})
    for row in rows:
        if row["started_ns"] is not None and row["started_ns"] < duration_ns:
            events[row["started_ns"]] += 1
            if row["finished_ns"] <= duration_ns:
                events[row["finished_ns"]] -= 1
    pending = 0
    curve = []
    for offset, change in sorted(events.items()):
        pending += change
        curve.append({"offset_ns": offset, "pending": pending})
    return curve


def pending_median(curve, start, end):
    weights = Counter()
    for left, right in zip(curve, curve[1:]):
        overlap = min(end, right["offset_ns"]) - max(start, left["offset_ns"])
        if overlap > 0:
            weights[left["pending"]] += overlap
    counted = 0
    for pending, weight in sorted(weights.items()):
        counted += weight
        if counted >= (end - start) / 2:
            return pending
    return 0


def ten_second_windows(arrivals, rows, curve, end):
    width = 10 * SECOND
    windows = [
        {"start_ns": start, "end_ns": min(end, start + width),
         "scheduled": 0, "submitted": 0, "successful_completions": 0, "peak_pending": 0}
        for start in range(0, end, width)
    ]
    for arrival in arrivals:
        windows[arrival["scheduled_ns"] // width]["scheduled"] += 1
    for row in rows:
        if row["started_ns"] is not None and row["started_ns"] < end:
            windows[row["started_ns"] // width]["submitted"] += 1
        if row["outcome"] == "success" and row["finished_ns"] < end:
            windows[row["finished_ns"] // width]["successful_completions"] += 1
    for sample, following in zip(curve, curve[1:]):
        for index in range(sample["offset_ns"] // width, (following["offset_ns"] - 1) // width + 1):
            windows[index]["peak_pending"] = max(windows[index]["peak_pending"], sample["pending"])
    return windows


def execution_histogram(snapshot):
    data = snapshot["data"]
    if "model_stats" in data:
        model, = data["model_stats"]
        return {str(item["batch_size"]): int(item["compute_infer"]["count"]) for item in model["batch_stats"]}
    return {str(size): int(count) for size, count in data.items()}


def reconcile(arrivals, rows):
    expected = {row["request_id"]: (row["scheduled_ns"], row["corpus_id"]) for row in arrivals}
    observed = {row["request_id"]: (row["scheduled_ns"], row["corpus_id"]) for row in rows}
    complete = len(rows) == len(arrivals) == len(expected) and expected == observed
    issues = [] if complete else ["terminal records do not match the scheduled arrival cohort"]
    inconsistent = 0
    for row in rows:
        if row["outcome"] == "success":
            if (
                row["started_ns"] is None or row["deadline_ns"] is None
                or row["finished_ns"] > row["deadline_ns"] or row["http_status"] is None
                or not 200 <= row["http_status"] < 300
                or (row["validation_sampled"] and not (row["validation"] or {}).get("passed"))
            ):
                inconsistent += 1
        if row["outcome"] in ("client_cap", "scheduler_miss") and row["started_ns"] is not None:
            inconsistent += 1
    if inconsistent:
        issues.append(f"terminal outcomes inconsistent with recorded timings or validation: {inconsistent}")
    return complete, len(expected.keys() - observed.keys()), issues


def make_summary(directory, output_directory=None):
    # Offline analysis may regenerate derived files outside the immutable run.
    output_directory = directory if output_directory is None else output_directory
    manifest = read_json(directory / "manifest.json")
    settings = manifest["settings"]
    runner = read_json(directory / "runner_status.json")
    reasons = list(runner["errors"])
    summary = {
        "run_id": manifest["run_id"],
        "configuration": manifest["configuration"],
        "service_oom_killed": bool((runner["service_exit"] or {}).get("OOMKilled")),
    }
    if not (directory / "measurement.json").is_file():
        summary["validity"] = {"passed": False, "reasons": reasons + ["measurement did not start"]}
        summary["slo"] = {"passed": False, "reasons": ["measurement did not start"]}
        write_json(output_directory / "summary.json", summary)
        return summary
    measurement = read_json(directory / "measurement.json")
    try:
        arrivals = read_jsonl(directory / "arrivals.jsonl")
        rows = read_jsonl(directory / "requests.jsonl")
    except (OSError, JSONDecodeError):
        summary["validity"] = {"passed": False, "reasons": reasons + ["run records are unreadable or incomplete"]}
        summary["slo"] = {"passed": False, "reasons": ["terminal records could not be read"]}
        write_json(output_directory / "summary.json", summary)
        return summary
    outcomes = Counter(row["outcome"] for row in rows)
    duration_ns = measurement["duration_ns"]
    duration = duration_ns / SECOND
    complete, missing, issues = reconcile(arrivals, rows)
    reasons.extend(issues)

    started = [row for row in rows if row["started_ns"] is not None and row["started_ns"] < duration_ns]
    success = [row for row in rows if row["outcome"] == "success"]
    completed = [row for row in success if row["finished_ns"] < duration_ns]
    lag = latency_stats([row["started_ns"] - row["scheduled_ns"] for row in started])
    latency = latency_stats([row["finished_ns"] - row["started_ns"] for row in success])
    submitted_rate = len(started) / duration
    rate = settings["rate"]
    if len(started) < 0.99 * len(arrivals) or abs(submitted_rate / rate - 1) > 0.01 + 1e-12:
        reasons.append("submission differs from the intended rate or misses over 1% of arrivals")
    if lag["p95_ms"] is not None and lag["p95_ms"] > max(2, 100 / rate):
        reasons.append("p95 dispatch lag exceeded its validity threshold")
    for failure in ("client_cap", "generator_error", "prediction_mismatch",
                    "invalid_response", "oversized_response"):
        if outcomes[failure]:
            reasons.append(f"{failure}: {outcomes[failure]}")

    telemetry = {}
    for role, cpus, memory in (("service", 4, 4 * 1024**3), ("client", settings.get("client_cpus", 2), 1024**3)):
        metrics, errors = resource_metrics(
            read_jsonl(directory / f"resources_{role}.jsonl"), measurement, cpus, memory,
        )
        reasons.extend(f"{role}: {error}" for error in errors)
        telemetry[role] = metrics
    if telemetry["service"] is not None:
        telemetry["service"]["cpu_seconds_per_successful_completion"] = (
            telemetry["service"]["cpu_seconds"] / len(completed) if completed else None
        )
    if telemetry["client"] is not None:
        client = telemetry["client"]
        if client["mean_cpu_percent_of_quota"] >= 90 or client["peak_memory_bytes"] >= 0.9 * 1024**3:
            reasons.append("client reached the provisional CPU or memory headroom threshold")

    curve = pending_curve(rows, duration_ns)
    write_jsonl(output_directory / "pending.jsonl", curve)
    first = pending_median(curve, 0, duration_ns // 3)
    last = pending_median(curve, 2 * duration_ns // 3, duration_ns)
    tolerated = max(2, 0.05 * rate * settings["latency_target_ms"] / 1000)
    failure_fraction = (len(rows) - len(success)) / len(arrivals) if arrivals and complete else None
    slo_reasons = []
    if latency["p95_ms"] is None or latency["p95_ms"] > settings["latency_target_ms"]:
        slo_reasons.append("no successful latency samples or p95 above target")
    if failure_fraction is None or failure_fraction > settings["max_failure_fraction"]:
        slo_reasons.append("failure fraction unknown or above target")

    counters_path = directory / "framework_counters.json"
    histogram = None
    if counters_path.is_file():
        counters = read_json(counters_path)
        if all("data" in counters[point] for point in ("before", "after")):
            before, after = (execution_histogram(counters[point]) for point in ("before", "after"))
            if all(after.get(key, 0) >= value for key, value in before.items()):
                histogram = dict(Counter(after) - Counter(before))
            else:
                reasons.append("framework counters reset during measurement")

    summary.update({
        "scheduled": len(arrivals),
        "submitted": len(started),
        "terminal_records": len(rows),
        "missing_terminal_records": missing,
        "outcomes": dict(outcomes),
        "http_status_counts": dict(Counter(str(row["http_status"]) for row in rows if row["http_status"] is not None)),
        "offered_rps": len(arrivals) / duration,
        "submitted_rps": submitted_rate,
        "completion_throughput_rps": len(completed) / duration,
        "cohort_success_rps": len(success) / duration,
        "failure_fraction": failure_fraction,
        "request_latency": latency,
        "scheduled_latency": latency_stats([row["finished_ns"] - row["scheduled_ns"] for row in success]),
        "dispatch_lag": lag,
        "before_headers": latency_stats([
            row["headers_started_ns"] - row["started_ns"]
            for row in started if row["headers_started_ns"] is not None
        ]),
        "connection_open_attempts": sum(row["connection_open_attempted"] for row in started),
        "validation_checks": sum(row["validation"] is not None for row in rows),
        "resources": telemetry,
        "execution_batches": histogram,
        "queue": {"first_third_client_median": first, "last_third_client_median": last,
                  "tolerated_increase": tolerated, "client_pending_check_passed": last - first <= tolerated,
                  "server_backlog_verified": False},
        "windows_10s": ten_second_windows(arrivals, rows, curve, duration_ns),
        "validity": {"passed": not reasons, "reasons": reasons},
        "slo": {"passed": not slo_reasons, "criteria": ["p95 latency", "failure fraction"], "reasons": slo_reasons},
    })
    write_json(output_directory / "summary.json", summary)
    return summary


def write_table(path, summary):
    columns = {
        "run_id": summary["run_id"],
        "configuration": summary["configuration"],
        "scheduled": summary.get("scheduled"),
        "submitted": summary.get("submitted"),
        "terminal_records": summary.get("terminal_records"),
        "success": summary.get("outcomes", {}).get("success", 0),
        "timeout": summary.get("outcomes", {}).get("timeout", 0),
        "http_error": summary.get("outcomes", {}).get("http_error", 0),
        "connection_error": summary.get("outcomes", {}).get("connection_error", 0),
        "failure_fraction": summary.get("failure_fraction"),
        "offered_rps": summary.get("offered_rps"),
        "submitted_rps": summary.get("submitted_rps"),
        "completion_throughput_rps": summary.get("completion_throughput_rps"),
        "cohort_success_rps": summary.get("cohort_success_rps"),
        "p95_ms": summary.get("request_latency", {}).get("p95_ms"),
        "dispatch_p95_ms": summary.get("dispatch_lag", {}).get("p95_ms"),
        "valid": summary["validity"]["passed"],
        "slo_pass": summary["slo"]["passed"],
    }
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerow(columns)
