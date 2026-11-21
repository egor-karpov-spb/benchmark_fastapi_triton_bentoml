"""Run and resume the bounded, sequential Stage 7 Compose pilot."""

import argparse
import itertools
import math
import os
import random
import subprocess
from pathlib import Path

from benchmark.artifacts import read_json, write_json
from benchmark.layouts import LAYOUTS, describe_layout
from scripts.run_probe import ROOT, docker_path, run

RESULTS = ROOT / "results/pilot"
SEED = 2026
UNBATCHED = {
    "fastapi_no_batch": (12, 24),
    "triton_no_batch": (24, 36),
    "bentoml_no_batch": (24, 36),
}


def candidate(layout, size=None, latency=None):
    return {"layout": layout, "batch_size": size, "batch_latency": latency}


def persist(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Saved pilot settings or evidence differ: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, value)


def existing_runs(experiment):
    for path in sorted(RESULTS.glob("*/manifest.json")):
        manifest = read_json(path)
        if manifest["experiment_id"] == experiment and (path.parent / "summary.json").exists():
            yield manifest, read_json(path.parent / "summary.json")


def eligible(summary):
    return (
        summary["validity"]["passed"] and summary["slo"]["passed"]
        and summary["queue"]["client_pending_check_passed"]
    )


def run_grid(args, configuration, phase, rates, candidates, warmup=15, duration=30):
    experiment = f"{args.session}-{configuration}-{phase}"
    plans = RESULTS / "plans"
    plan_path = plans / f"{experiment}.plan.json"
    trials = [{"rate": rate, "candidate": settings} for rate, settings in itertools.product(rates, candidates)]
    random.Random(f"{SEED}:{experiment}").shuffle(trials)
    plan = {"seed": SEED, "client_cpus": args.client_cpus, "warmup": warmup,
            "duration": duration, "trials": trials}
    persist(plan_path, plan)
    saved = list(existing_runs(experiment))
    results = []
    for trial in trials:
        settings = trial["candidate"]
        rate = trial["rate"]
        runtime = describe_layout(configuration, settings["layout"], settings["batch_size"], settings["batch_latency"])
        attempts = [summary for manifest, summary in saved
                    if manifest["runtime"] == runtime and manifest["settings"]["rate"] == rate]
        while len(attempts) < 2 and not any(item["validity"]["passed"] for item in attempts):
            _, summary, _ = run(argparse.Namespace(
                configuration=configuration, rate=rate, duration=duration, warmup=warmup,
                deadline=2, in_flight=max(256, math.ceil(1.2 * rate * 2)), seed=SEED,
                repetition=len(attempts) + 1, experiment_id=experiment, kind="pilot", latency_target=200,
                client_cpus=args.client_cpus, expect_unavailable=False, docker=args.docker, **settings,
            ))
            attempts.append(summary)
        result = next((item for item in attempts if item["validity"]["passed"]), attempts[-1])
        results.append({**trial, "run_ids": [item["run_id"] for item in attempts], "summary": result})
    return results


def ranking(row):
    settings, summary = row["candidate"], row["summary"]
    return (
        -row["rate"], summary["request_latency"]["p95_ms"],
        summary["resources"]["service"]["mean_memory_bytes"], LAYOUTS[settings["layout"]][0],
    )


def batch_observed(row):
    histogram = row["summary"].get("execution_batches") or {}
    return any(int(size) > 1 and count > 0 for size, count in histogram.items())


def choose(rows, require_batching):
    passing = [row for row in rows if eligible(row["summary"])]
    if require_batching:
        demonstrated = [row["candidate"] for row in rows
                        if row["summary"]["validity"]["passed"] and batch_observed(row)]
        passing = [row for row in passing if row["candidate"] in demonstrated]
    return min(passing, key=ranking) if passing else None


def rate_grid(anchor):
    return [max(2, round(anchor * 0.5)), max(3, round(anchor)), max(4, math.ceil(anchor * 1.25))]


def tune(args, configuration, rates, candidates, require_batching=False):
    initial = run_grid(args, configuration, "initial", rates, candidates)
    best = choose(initial, require_batching)
    revised = []
    if best is None:
        revised_rates = sorted({max(2, round(rates[0] * factor)) for factor in (0.40, 0.65, 0.85)})
        if len(revised_rates) < 3:
            revised_rates = [2, 3, 4]
        revised = run_grid(args, configuration, "revision", revised_rates, candidates)
    elif best["rate"] == max(rates) or not any(
        row["candidate"] == best["candidate"] and row["rate"] > best["rate"]
        and row["summary"]["validity"]["passed"] and not eligible(row["summary"])
        for row in initial
    ):
        revised_rates = [max(2, round(max(rates) * factor)) for factor in (0.75, 1.15, 1.45)]
        revised = run_grid(args, configuration, "revision", revised_rates, candidates)
    rows = initial + revised
    best = choose(rows, require_batching)
    if best is None:
        raise RuntimeError(f"No valid passing settings for {configuration}. All attempts were preserved.")
    upper = sorted({row["rate"] for row in rows if row["candidate"] == best["candidate"]
                    and row["rate"] > best["rate"] and row["summary"]["validity"]["passed"]
                    and not eligible(row["summary"])})
    selection = {"configuration": configuration, "selected": best, "first_higher_valid_failure": next(iter(upper), None),
                 "observed_batches": [r["summary"]["run_id"] for r in rows if r["candidate"] == best["candidate"]
                                      and r["summary"]["validity"]["passed"] and batch_observed(r)],
                 "initial": initial, "revision": revised}
    persist(RESULTS / "plans" / f"{args.session}-{configuration}.selection.json", selection)
    print(f"Selected {configuration} {best['candidate']} at {best['rate']} rps. "
          f"First higher valid failure was {selection['first_higher_valid_failure']}.", flush=True)
    return selection


def select_modes(args):
    chosen = {}
    for configuration, (lower, upper) in UNBATCHED.items():
        chosen[configuration] = tune(args, configuration, rate_grid((lower + upper) / 2),
                                     [candidate(layout) for layout in LAYOUTS])
    for framework in ("triton", "bentoml"):
        baseline = chosen[f"{framework}_no_batch"]["selected"]
        layout = baseline["candidate"]["layout"]
        if framework == "triton":
            latencies = [1000, 5000]
        else:
            threads = LAYOUTS[layout][1]
            profile = read_json(RESULTS / f"transport_t{threads}.json")
            lower = min(160, max(80, 10 * math.ceil(1.2 * profile["direct_batches"]["4"]["p95_ms"] / 10)))
            latencies = [lower, 180]
        configuration = f"{framework}_batch"
        chosen[configuration] = tune(args, configuration, rate_grid(baseline["rate"]),
                                     [candidate(layout, size, latency)
                                      for size, latency in itertools.product((4, 8), latencies)], True)
    return chosen


def check_common_rates(args, chosen):
    largest = max(item["selected"]["rate"] for item in chosen.values())
    initial_rates = [max(2, round(largest * factor)) for factor in (0.10, 0.25, 0.50, 0.75, 1.00, 1.25)]
    phase = "common-cpu3" if args.retry_common_with_3_cpus else "common"
    if args.common_upper is None:
        rates = initial_rates
    else:
        if not 2 <= args.common_upper < initial_rates[-1]:
            raise ValueError("Use a strictly lower upper rate only for a common-rate retry")
        phase = f"{phase}-{args.common_upper}"
        rates = [max(2, round(rate * args.common_upper / initial_rates[-1])) for rate in initial_rates]
    if args.common_round > 1:
        phase = f"{phase}-round{args.common_round}"
    if len(set(rates)) != 6:
        raise RuntimeError(f"Common grid needs six distinct rates: {rates}")
    checks = {}
    for configuration, selection in chosen.items():
        checks[configuration] = run_grid(args, configuration, phase, [rates[0], rates[-1]],
                                         [selection["selected"]["candidate"]])
        # A failed endpoint rules out this grid for every configuration.
        if any(not row["summary"]["validity"]["passed"] for row in checks[configuration]):
            break
    persist(RESULTS / "plans" / f"{args.session}-{phase}.json",
            {"rates": rates, "initial_rates": initial_rates, "largest_passing_pilot_rate": largest, "checks": checks})
    if any(not row["summary"]["validity"]["passed"] for rows in checks.values() for row in rows):
        raise RuntimeError("Common-rate validity check failed. Inspect preserved attempts before freezing.")
    if any(not eligible(next(row["summary"] for row in rows if row["rate"] == rates[0])) for rows in checks.values()):
        raise RuntimeError("The light common rate is not viable across the selected modes.")
    if all(eligible(next(row["summary"] for row in rows if row["rate"] == rates[-1])) for rows in checks.values()):
        raise RuntimeError("The upper common rate does not show overload for any selected mode.")
    print(f"Validated common rates: {rates}", flush=True)


def main(args):
    docker = docker_path(args.docker)
    env = os.environ | {"PATH": str(docker.parent) + os.pathsep + os.environ["PATH"]}
    running = subprocess.check_output(
        [str(docker), "compose", "--profile", "*", "ps", "--status", "running", "--services"],
        cwd=ROOT, env=env, text=True, encoding="utf-8",
    ).strip()
    if running:
        raise RuntimeError(f"Wait for the existing benchmark containers to exit: {running}")
    if args.retry_common_with_3_cpus:
        args.client_cpus = 3
        chosen = {name: read_json(RESULTS / "plans" / f"{args.session}-{name}.selection.json")
                  for name in (*UNBATCHED, "triton_batch", "bentoml_batch")}
    else:
        chosen = select_modes(args)
    check_common_rates(args, chosen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default="stage07-layout-v1")
    parser.add_argument("--client-cpus", type=int, choices=(2, 3), default=2)
    parser.add_argument("--retry-common-with-3-cpus", action="store_true",
                        help="Repeat the common-rate checks with a larger shared client quota and existing selections")
    parser.add_argument("--common-upper", type=int,
                        help="Scale the common grid to a lower maximum after a documented client-limited check")
    parser.add_argument("--common-round", type=int, default=1,
                        help="Preserve a completed failed common-rate round and start a separate round")
    parser.add_argument("--docker", type=Path)
    args = parser.parse_args()
    if args.common_upper is not None and not args.retry_common_with_3_cpus:
        parser.error("--common-upper requires --retry-common-with-3-cpus")
    if args.common_round < 1 or (args.common_round > 1 and not args.retry_common_with_3_cpus):
        parser.error("a later common round requires --retry-common-with-3-cpus")
    main(args)
