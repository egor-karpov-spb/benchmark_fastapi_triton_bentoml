# Results and discussion: ResNet-18 CPU HTTP serving

Experiment: `resnet18-cpu-json-v1`. Main measurements: November 21–22, 2026 (Moscow time).

## Reproduction and provenance

From the repository root, with the existing Python environment:

```powershell
.venv/Scripts/python.exe -m scripts.analyze_results
.venv/Scripts/python.exe -m scripts.plot_results
.venv/Scripts/python.exe -m scripts.write_results_report
```

Analysis dependency: `requirements/analysis.txt`. The analysis does not start Docker or generate new traffic.
`analyze_results` reads immutable request records, arrival schedules, cgroup telemetry, manifests and framework snapshots; it reuses the recorded metric definitions in `benchmark.summary` with a separate temporary output directory. All 90 reconstructed summaries match the originals (numeric tolerance: relative 1e-12, absolute 1e-9), and all pending curves match byte for byte. Eleven source files per run were hashed before and after analysis; none changed. All 18 rate/repetition blocks have identical arrival files across configurations. The frozen SHA-256 is `45362502a94289c681800b5e237809ce93decaecf71ee68c45fb1ccc9b0e1862`.

All 237,000 scheduled arrivals have terminal records. All 90 runs pass measurement validity. There are 87 latency/error SLO passes and 87 client-pending check passes. The remaining three runs are preserved FastAPI overload outcomes at 41 requests/s, containing all 3,878 timeouts. No observations were removed as outliers.

See [audit](audit.json), [recomputed summaries and manifests](recomputed_runs.json), [individual runs](per_run.csv), [grouped metrics](summary.csv), [capacity evidence](capacity.csv), [individual batch histograms](batches_per_run.csv), and [batching effects by repetition](batching_effect_per_repeat.csv).

## Conditions and selected configurations

The host is an AMD Ryzen 7 6800H with 16 logical CPUs and 15.19 GiB visible memory, running Windows Home build 26300.9974. Docker Desktop/WSL2 exposes 8 logical CPUs and approximately 8 GiB RAM. Every service is limited to 4 logical CPU equivalents and 4 GiB; the load generator has a separate quota of 3 CPUs and 1 GiB. Quotas do not establish exclusive physical cores or eliminate host competition.

One FP32 ResNet-18 ONNX artifact (opset 17) and 64 prepared EuroSAT inputs are shared. HTTP/1.1 JSON over the Compose bridge carries one image per request and all 1,000 output logits. Offline preprocessing and request serialization are outside timing; server parsing, conversion, queuing, inference and response serialization are included. Ground-truth accuracy is not evaluated.

Recorded versions: FastAPI 0.163.1, BentoML 1.4.40, Triton 25.10-py3, Python ONNX Runtime 1.23.1. Exact images, runtime settings and hashes are in the frozen manifest at `configs/frozen/resnet18-cpu-json-v1.json`.

| Configuration | Layout | Replicas | Intra-op threads | Configured max batch | Batching control |
| --- | --- | --- | --- | --- | --- |
| FastAPI | p4_t1 | 4 | 1 | 1 | disabled |
| Triton, unbatched | p2_t2 | 2 | 2 | 1 | disabled |
| BentoML, unbatched | p2_t2 | 2 | 2 | 1 | disabled |
| Triton, batching enabled | p2_t2 | 2 | 2 | 4 | max_queue_delay_microseconds=5000 |
| BentoML, batching enabled | p2_t2 | 2 | 2 | 8 | max_latency_ms=180 |

Every layout uses inter-op 1, sequential execution, full graph optimization and the CPU provider. The two frameworks retain identical topology/runtime between their own batching-on/off modes. Triton queue delay is expressed in microseconds; BentoML dispatcher latency is in milliseconds and has different semantics.

The constant-rate open-loop grid is 4, 8, 17, 24, 33 and 41 requests/s, with three repetitions. Measurement windows are 250 s at 4, 125 s at 8, and 120 s otherwise. The total client deadline is 2 s. Acceptance requires successful-request p95 ≤ 200 ms, failed scheduled arrivals ≤ 1%, valid generator timing, and no continuing queue accumulation. Server backlog is not directly verified; rate conclusions below describe short-run SLO compliance using client pending as a proxy.

## Latency, throughput and resources

At 41 offered requests/s, the median of the three per-run metrics is:

| Configuration | p95 ms | Completions/s inside window | Cohort successes/s | Failures % | Mean CPU % of quota | Mean memory MiB |
| --- | --- | --- | --- | --- | --- | --- |
| FastAPI | 1851.68 | 29.67 | 29.76 | 27.42 | 99.30 | 1003.3 |
| Triton, unbatched | 41.74 | 40.99 | 41.00 | 0.00 | 72.37 | 289.3 |
| BentoML, unbatched | 51.29 | 40.99 | 41.00 | 0.00 | 69.59 | 512.1 |
| Triton, batching enabled | 42.08 | 40.99 | 41.00 | 0.00 | 72.66 | 268.3 |
| BentoML, batching enabled | 65.61 | 40.98 | 41.00 | 0.00 | 65.71 | 498.8 |

Triton unbatched has the lowest median p95 at every tested rate. At low load (4 requests/s), p95 is 30.77 ms for unbatched Triton, 36.33 ms for unbatched BentoML and 82.84 ms for FastAPI. At 41 requests/s, both Triton modes and both BentoML modes complete the entire scheduled cohort with no failures; their p95 values remain below 66 ms. Their similar successful throughputs are constrained by the offered workload and do not establish equal maximum capacities.

FastAPI passes at all tested rates through 33 requests/s. At 41 requests/s its median CPU reaches 99.30% of quota, memory rises, pending work accumulates and timeouts appear. These observations support resource saturation in this configured path. They do not isolate JSON parsing, Python scheduling, ORT, worker distribution or another component as the sole cause. Cross-framework comparison includes the selected layout difference (FastAPI p4_t1, the others p2_t2), transport envelopes and implementation/runtime build differences.

Completion throughput counts only successful responses received inside the measurement window. Cohort success rate additionally includes successful responses during drainage. For FastAPI at 41, the medians are 29.67 and 29.76 requests/s respectively. They are reported separately to avoid presenting drained completions as in-window service throughput.

CPU is time-integrated cgroup `usage_usec`, normalized so 100% is the entire assigned 4-CPU quota. Memory is time-weighted `memory.current`, not process RSS. Peaks are sampled, not absolute instantaneous maxima. A short sampled CPU interval can exceed the nominal quota; those observed values are retained. CPU cost per in-window successful completion and all sampled peaks are in `per_run.csv`.

![HTTP latency](latency.png)

![Completion throughput and failure fraction](throughput_errors.png)

![Service resources](resources.png)

## Observed batching and its effect

Framework counter deltas span the snapshot immediately before measurement through the snapshot after client drainage. They exclude completed warmup, include any late server work before the final snapshot, and describe model executions rather than HTTP success. Triton uses native model batch statistics; FastAPI and BentoML use the shared model-call instrumentation. Consequently, execution counts should not be interpreted as successful client responses during the timed window.

| Mode | Rate /s | Configured max | Observed max | Images/execution | Multi-image executions % | Images in multi-image executions % | Histogram: size → executions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BentoML, batching enabled | 4 | 8 | 1 | 1.000000 | 0.00000 | 0.00000 | {"1": 3000} |
| BentoML, batching enabled | 8 | 8 | 1 | 1.000000 | 0.00000 | 0.00000 | {"1": 3000} |
| BentoML, batching enabled | 17 | 8 | 1 | 1.000000 | 0.00000 | 0.00000 | {"1": 6120} |
| BentoML, batching enabled | 24 | 8 | 2 | 1.000232 | 0.02315 | 0.04630 | {"1": 8636, "2": 2} |
| BentoML, batching enabled | 33 | 8 | 1 | 1.000000 | 0.00000 | 0.00000 | {"1": 11880} |
| BentoML, batching enabled | 41 | 8 | 2 | 1.000407 | 0.04067 | 0.08130 | {"1": 14748, "2": 6} |
| Triton, batching enabled | 4 | 4 | 1 | 1.000000 | 0.00000 | 0.00000 | {"1": 3000} |
| Triton, batching enabled | 8 | 4 | 1 | 1.000000 | 0.00000 | 0.00000 | {"1": 3000} |
| Triton, batching enabled | 17 | 4 | 1 | 1.000000 | 0.00000 | 0.00000 | {"1": 6120} |
| Triton, batching enabled | 24 | 4 | 1 | 1.000000 | 0.00000 | 0.00000 | {"1": 8640} |
| Triton, batching enabled | 33 | 4 | 1 | 1.000000 | 0.00000 | 0.00000 | {"1": 11880} |
| Triton, batching enabled | 41 | 4 | 1 | 1.000000 | 0.00000 | 0.00000 | {"1": 14760} |

Across all main loads, Triton batching enabled has 47,400 size-one executions and no multi-image execution. BentoML batching enabled has 47,392 executions for 47,400 images: 47,384 size-one executions and eight size-two executions. Configured caps of 4 and 8 were never reached. All three unbatched implementations have size-one executions exclusively.

Mean batch size is execution weighted: total images / total executions. The percentage of multi-image executions counts executions; the image-weighted percentage counts images handled by such executions. The histogram table pools counts across the three repeats at each rate, while `batches_per_run.csv` retains the individual runs. This pooled counter statistic is distinct from a median of per-run latency metrics.

Within-framework p95 comparisons (difference of median per-run metrics):

| Framework | Rate /s | Unbatched p95 ms | Batching-enabled p95 ms | Difference ms | Relative change |
| --- | --- | --- | --- | --- | --- |
| triton | 4 | 30.77 | 36.17 | +5.40 | +17.55% |
| triton | 8 | 31.15 | 36.40 | +5.25 | +16.86% |
| triton | 17 | 31.34 | 36.14 | +4.80 | +15.33% |
| triton | 24 | 31.87 | 36.50 | +4.63 | +14.53% |
| triton | 33 | 33.14 | 46.36 | +13.23 | +39.91% |
| triton | 41 | 41.74 | 42.08 | +0.34 | +0.81% |
| bentoml | 4 | 36.33 | 36.80 | +0.47 | +1.30% |
| bentoml | 8 | 36.15 | 36.82 | +0.68 | +1.87% |
| bentoml | 17 | 36.55 | 37.20 | +0.65 | +1.77% |
| bentoml | 24 | 36.96 | 37.79 | +0.83 | +2.24% |
| bentoml | 33 | 39.39 | 40.29 | +0.90 | +2.27% |
| bentoml | 41 | 51.29 | 65.61 | +14.32 | +27.91% |

At 41 requests/s, enabling batching changes Triton p95 from 41.74 to 42.08 ms (+0.34 ms, +0.81%) and BentoML p95 from 51.29 to 65.61 ms (+14.32 ms, +27.91%). Neither mode extends the tested passing rate beyond its unbatched baseline. Paired per-repetition values and throughput/error changes are retained in `batching_effect_per_repeat.csv`; the tiny Triton difference should not be treated as a strong statistically established regression.

The main matrix establishes no batching throughput gain in this tested workload. Since almost every execution remains size one, it does not measure the performance of sustained large batches. Enabled batching may add scheduling/waiting costs without producing groups, but the measurements do not isolate an exact cost decomposition or prove the reason batching rarely occurs. Higher pilot-load observations are not mixed into the main comparison. No additional high-rate series was run because the pilot rejected those common endpoints for generator timing.

![Observed batch behavior](batching.png)

## Passing rates and queue evidence

| Configuration | Highest tested passing rate /s | Next tested failing rate /s | Interpretation |
| --- | --- | --- | --- |
| FastAPI | 33.0 | 41.0 | tested pass/fail bracket |
| Triton, unbatched | 41.0 | not reached | lower bound only |
| BentoML, unbatched | 41.0 | not reached | lower bound only |
| Triton, batching enabled | 41.0 | not reached | lower bound only |
| BentoML, batching enabled | 41.0 | not reached | lower bound only |

FastAPI has an observed pass at 33 and failure at 41 requests/s, rather than an exactly located capacity boundary. The four other modes pass at the top of the grid, giving a lower bound of 41 requests/s on short-run SLO compliance. No server-level queue measurements or long soak tests establish indefinite sustainability.

For every run, the first/final-third client pending medians, the frozen tolerance and the per-10-second peak-pending trajectories are retained in `recomputed_runs.json`. All 87 SLO-passing runs also pass the frozen pending check. At 41 requests/s, each of the four other modes has a first/final pending median of 2 → 2 in every repeat, while the three FastAPI runs show growth:

| Cell | Repeat | Run ID | p95 ms | Failures % | In-window completions/s | Pending first → last third |
| --- | --- | --- | --- | --- | --- | --- |
| 28 | 1 | attempt-01-71d97b7eea | 1871.14 | 41.12 | 24.14 | 25 → 82 |
| 56 | 2 | attempt-01-9573a9fa04 | 1851.68 | 10.28 | 36.62 | 5 → 70 |
| 89 | 3 | attempt-01-6f8da3bd86 | 1842.96 | 27.42 | 29.67 | 9 → 79 |

The corresponding FastAPI counter deltas each report 4,920 model calls, even though only 2,897, 4,414 and 3,571 client operations respectively succeeded. A timeout is not a server-computation cancellation guarantee; counter snapshots taken after drainage can include work that was unsuccessful or late from the client's perspective. The histograms are not used to erase the measured timeouts or certify server backlog stability.

![Pending request trajectories](pending.png)

## Repetition variability

All figures show the median of three per-run metrics with a minimum–maximum band, except the explicitly pooled batch histograms and the individual pending trajectories. The percentiles are never described as percentiles of a pooled request population.

| Configuration | Rate /s | Median p95 ms | p95 min–max ms | Failure min–max % | SLO passes |
| --- | --- | --- | --- | --- | --- |
| FastAPI | 4 | 82.84 | 80.91–84.71 | 0.00–0.00 | 3/3 |
| FastAPI | 8 | 81.44 | 80.96–82.12 | 0.00–0.00 | 3/3 |
| FastAPI | 17 | 115.32 | 84.84–115.41 | 0.00–0.00 | 3/3 |
| FastAPI | 24 | 89.05 | 88.39–137.95 | 0.00–0.00 | 3/3 |
| FastAPI | 33 | 144.49 | 112.19–146.46 | 0.00–0.00 | 3/3 |
| FastAPI | 41 | 1851.68 | 1842.96–1871.14 | 10.28–41.12 | 0/3 |
| Triton, unbatched | 4 | 30.77 | 30.64–30.82 | 0.00–0.00 | 3/3 |
| Triton, unbatched | 8 | 31.15 | 30.78–31.15 | 0.00–0.00 | 3/3 |
| Triton, unbatched | 17 | 31.34 | 31.04–31.39 | 0.00–0.00 | 3/3 |
| Triton, unbatched | 24 | 31.87 | 31.61–32.03 | 0.00–0.00 | 3/3 |
| Triton, unbatched | 33 | 33.14 | 33.08–33.26 | 0.00–0.00 | 3/3 |
| Triton, unbatched | 41 | 41.74 | 41.36–41.93 | 0.00–0.00 | 3/3 |
| BentoML, unbatched | 4 | 36.33 | 36.13–36.81 | 0.00–0.00 | 3/3 |
| BentoML, unbatched | 8 | 36.15 | 35.74–36.51 | 0.00–0.00 | 3/3 |
| BentoML, unbatched | 17 | 36.55 | 36.54–36.74 | 0.00–0.00 | 3/3 |
| BentoML, unbatched | 24 | 36.96 | 36.48–37.12 | 0.00–0.00 | 3/3 |
| BentoML, unbatched | 33 | 39.39 | 39.02–39.52 | 0.00–0.00 | 3/3 |
| BentoML, unbatched | 41 | 51.29 | 50.28–51.92 | 0.00–0.00 | 3/3 |
| Triton, batching enabled | 4 | 36.17 | 36.12–36.79 | 0.00–0.00 | 3/3 |
| Triton, batching enabled | 8 | 36.40 | 36.18–36.57 | 0.00–0.00 | 3/3 |
| Triton, batching enabled | 17 | 36.14 | 35.85–36.39 | 0.00–0.00 | 3/3 |
| Triton, batching enabled | 24 | 36.50 | 36.48–36.60 | 0.00–0.00 | 3/3 |
| Triton, batching enabled | 33 | 46.36 | 46.12–46.42 | 0.00–0.00 | 3/3 |
| Triton, batching enabled | 41 | 42.08 | 41.93–43.42 | 0.00–0.00 | 3/3 |
| BentoML, batching enabled | 4 | 36.80 | 36.79–36.99 | 0.00–0.00 | 3/3 |
| BentoML, batching enabled | 8 | 36.82 | 36.82–37.18 | 0.00–0.00 | 3/3 |
| BentoML, batching enabled | 17 | 37.20 | 37.03–37.50 | 0.00–0.00 | 3/3 |
| BentoML, batching enabled | 24 | 37.79 | 37.23–38.20 | 0.00–0.00 | 3/3 |
| BentoML, batching enabled | 33 | 40.29 | 40.24–40.51 | 0.00–0.00 | 3/3 |
| BentoML, batching enabled | 41 | 65.61 | 53.61–67.31 | 0.00–0.00 | 3/3 |

FastAPI at 41 requests/s has failure fractions ranging from 10.28% to 41.12%, yet all three runs consistently fail and accumulate pending work. Below overload, its p95 at 17 and 24 requests/s is not monotonically ordered; the three-run ranges are retained above. Three repeats do not establish a smooth response curve or a precise cause for this variation. No thermal sensors or controlled frequency traces are available for causal attribution.

BentoML batching enabled at 41 requests/s has p95 53.61–67.31 ms, whereas its unbatched counterpart has p95 50.28–51.92 ms. Unbatched Triton at 41 spans 41.36–41.93 ms; batching enabled spans 41.93–43.42 ms. These ranges describe this sample, not population confidence intervals.

## Direct inference reference

The nine direct trials were also recalculated from 9,000 saved call durations and matched their saved summaries. All recorded maximum absolute output deviations are zero. See `direct_audit.json` and `direct.csv`.

| ORT intra-op threads | Median p50 ms | Median p95 ms | Sequential images/s |
| --- | --- | --- | --- |
| 1 | 30.706 | 32.635 | 32.382 |
| 2 | 16.140 | 17.380 | 61.437 |
| 4 | 9.484 | 16.141 | 87.476 |

This reference measures one sequential session and inference-call time only, under the same service quota. It is not a sixth HTTP implementation. The 1-thread p95 of 32.635 ms and 2-thread p95 of 17.380 ms contextualize the selected layouts, but subtracting them from independent HTTP p95 values does not give exact framework or transport overhead. Concurrent sessions can change model runtime.

## Practical setup and limitations

The implemented FastAPI path defines a request schema, lifecycle initialization, worker-local model and inference route. BentoML uses its service/worker API and native batch dispatcher; the shared model instrumentation verifies actual batches. Triton requires a model repository, explicit CPU instances, backend options, batching configuration and native inference protocol adapter. All require common orchestration, correctness checks and resource limits. Setup effort was not timed; this implementation evidence does not support a numerical productivity ranking.

Findings apply to one FP32 model, this CPU/laptop, Windows/WSL2 containers, the selected versions/layouts, JSON transport and a constant-rate deterministic input schedule. Native runtime builds can differ despite nominal release matching. Three repetitions, finite 120–250 s measurements and a coarse rate grid limit precision. Randomized ordering, AC power and recovery reduce some environmental variation, but host isolation, CPU frequency and thermals are not fully controlled. Real server queue state is unavailable. Rare observed batches leave large-batch behavior untested. Binary transport, burst arrivals, other models and GPUs require separate experiments.

The evidence supports a lower-latency configured Triton path, a passing BentoML path, and FastAPI overload at 41 requests/s in this setup. It does not establish a universal framework ranking, an exact maximum capacity for the other modes, or a general absence of CPU batching benefits.
