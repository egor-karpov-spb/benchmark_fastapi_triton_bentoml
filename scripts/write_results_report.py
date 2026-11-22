"""Generate the English results/discussion from audited metrics and figures."""
from collections import defaultdict
from statistics import median

from scripts.analyze_results import OUT, ROOT, read, table

NAMES = {'fastapi_no_batch': 'FastAPI', 'triton_no_batch': 'Triton, unbatched',
         'bentoml_no_batch': 'BentoML, unbatched', 'triton_batch': 'Triton, batching enabled',
         'bentoml_batch': 'BentoML, batching enabled'}


def md_table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |'] +
                     ['| '+' | '.join(map(str, row))+' |' for row in rows])


def main():
    import csv
    frozen = read(ROOT/'configs/frozen/resnet18-cpu-json-v1.json')
    records = read(OUT/'recomputed_runs.json')
    summary = {(r['configuration'], r['rate_rps']):r for r in read(OUT/'summary.json')}
    grouped = defaultdict(list)
    for record in records:
        grouped[(record['manifest']['configuration'], record['summary']['offered_rps'])].append(record)
    batches = read(OUT/'batches.json')
    capacity = list(csv.DictReader((OUT/'capacity.csv').open(encoding='utf-8-sig')))
    direct = list(csv.DictReader((OUT/'direct.csv').open(encoding='utf-8-sig')))
    at41 = []
    for config, name in NAMES.items():
        row = summary[(config, 41)]
        at41.append([name, f"{row['p95_ms']:.2f}", f"{row['success_rps']:.2f}",
                     f"{row['cohort_success_rps']:.2f}", f"{row['failure_percent']:.2f}",
                     f"{row['cpu_percent']:.2f}", f"{row['memory_mib']:.1f}"])
    effects = []
    for framework in ('triton','bentoml'):
        base_mode, batch_mode = frozen['modes'][framework+'_no_batch'], frozen['modes'][framework+'_batch']
        for key in ('layout','replicas','intra_op_threads','inter_op_threads','execution_mode','graph_optimization','spin_wait','provider'):
            if base_mode[key] != batch_mode[key]:
                raise ValueError(f'Batching comparison topology mismatch: {framework}/{key}')
        for rate in frozen['rates']:
            for repetition in (1,2,3):
                a = next(r['summary'] for r in grouped[(framework+'_no_batch',rate)] if r['manifest']['repetition']==repetition)
                b = next(r['summary'] for r in grouped[(framework+'_batch',rate)] if r['manifest']['repetition']==repetition)
                effects.append(dict(framework=framework, rate_rps=rate, repetition=repetition,
                                    unbatched_p95_ms=a['request_latency']['p95_ms'],
                                    batched_p95_ms=b['request_latency']['p95_ms'],
                                    p95_change_ms=b['request_latency']['p95_ms']-a['request_latency']['p95_ms'],
                                    p95_change_percent=100*(b['request_latency']['p95_ms']/a['request_latency']['p95_ms']-1),
                                    completion_change_rps=b['completion_throughput_rps']-a['completion_throughput_rps'],
                                    failure_change_percentage_points=100*(b['failure_fraction']-a['failure_fraction'])))
    table('batching_effect_per_repeat.csv', effects)
    effect_rows = []
    for framework in ('triton','bentoml'):
        for rate in frozen['rates']:
            a,b = summary[(framework+'_no_batch',rate)],summary[(framework+'_batch',rate)]
            effect_rows.append([framework, rate, f"{a['p95_ms']:.2f}", f"{b['p95_ms']:.2f}",
                                f"{b['p95_ms']-a['p95_ms']:+.2f}", f"{100*(b['p95_ms']/a['p95_ms']-1):+.2f}%"])
    batch_rows = [[NAMES[r['configuration']],f"{r['rate_rps']:.0f}",r['configured_max'],r['observed_max'],
                   f"{r['mean_batch']:.6f}",f"{r['multi_execution_percent']:.5f}",f"{r['multi_image_percent']:.5f}",r['histogram']]
                  for r in batches if r['configuration'] in ('triton_batch','bentoml_batch')]
    variability = []
    for config,name in NAMES.items():
        for rate in frozen['rates']:
            r = summary[(config,rate)]
            variability.append([name,rate,f"{r['p95_ms']:.2f}",f"{r['p95_ms_min']:.2f}–{r['p95_ms_max']:.2f}",
                                f"{r['failure_percent_min']:.2f}–{r['failure_percent_max']:.2f}",f"{r['slo_passes']}/3"])
    overload = []
    for record in sorted(grouped[('fastapi_no_batch',41)],key=lambda r:r['manifest']['repetition']):
        s,m=record['summary'],record['manifest']
        overload.append([m['cell'],m['repetition'],m['run_id'],f"{s['request_latency']['p95_ms']:.2f}",
                         f"{100*s['failure_fraction']:.2f}",f"{s['completion_throughput_rps']:.2f}",
                         f"{s['queue']['first_third_client_median']} → {s['queue']['last_third_client_median']}"])
    configs = [[NAMES[c], v['layout'], v['replicas'], v['intra_op_threads'],v['max_batch_size'],
                f"{v['batch_latency_option']}={v['batch_latency']}" if v['batch_latency_option'] else 'disabled'] for c,v in frozen['modes'].items()]
    totals = {config:sum(r['executions'] for r in batches if r['configuration']==config) for config in ('triton_batch','bentoml_batch')}
    report = f'''# Results and discussion: ResNet-18 CPU HTTP serving

Experiment: `resnet18-cpu-json-v1`. Main measurements: November 21–22, 2026 (Moscow time).

## Reproduction and provenance

From the repository root, with the existing Python environment:

```powershell
.venv/Scripts/python.exe -m scripts.analyze_results
.venv/Scripts/python.exe -m scripts.plot_results
.venv/Scripts/python.exe -m scripts.write_results_report
```

Analysis dependency: `requirements/analysis.txt`. The analysis does not start Docker or generate new traffic.
`analyze_results` reads immutable request records, arrival schedules, cgroup telemetry, manifests and framework snapshots; it reuses the recorded metric definitions in `benchmark.summary` with a separate temporary output directory. All 90 reconstructed summaries match the originals (numeric tolerance: relative 1e-12, absolute 1e-9), and all pending curves match byte for byte. Eleven source files per run were hashed before and after analysis; none changed. All 18 rate/repetition blocks have identical arrival files across configurations. The frozen SHA-256 is `{read(OUT/'audit.json')['frozen_sha256']}`.

All 237,000 scheduled arrivals have terminal records. All 90 runs pass measurement validity. There are 87 latency/error SLO passes and 87 client-pending check passes. The remaining three runs are preserved FastAPI overload outcomes at 41 requests/s, containing all 3,878 timeouts. No observations were removed as outliers.

See [audit](audit.json), [recomputed summaries and manifests](recomputed_runs.json), [individual runs](per_run.csv), [grouped metrics](summary.csv), [capacity evidence](capacity.csv), [individual batch histograms](batches_per_run.csv), and [batching effects by repetition](batching_effect_per_repeat.csv).

## Conditions and selected configurations

The host is an AMD Ryzen 7 6800H with 16 logical CPUs and 15.19 GiB visible memory, running Windows Home build 26300.9974. Docker Desktop/WSL2 exposes 8 logical CPUs and approximately 8 GiB RAM. Every service is limited to 4 logical CPU equivalents and 4 GiB; the load generator has a separate quota of 3 CPUs and 1 GiB. Quotas do not establish exclusive physical cores or eliminate host competition.

One FP32 ResNet-18 ONNX artifact (opset 17) and 64 prepared EuroSAT inputs are shared. HTTP/1.1 JSON over the Compose bridge carries one image per request and all 1,000 output logits. Offline preprocessing and request serialization are outside timing; server parsing, conversion, queuing, inference and response serialization are included. Ground-truth accuracy is not evaluated.

Recorded versions: FastAPI {frozen['versions']['fastapi']}, BentoML {frozen['versions']['bentoml']}, Triton {frozen['versions']['triton_release']}, Python ONNX Runtime {frozen['versions']['onnxruntime']}. Exact images, runtime settings and hashes are in the frozen manifest at `configs/frozen/resnet18-cpu-json-v1.json`.

{md_table(['Configuration','Layout','Replicas','Intra-op threads','Configured max batch','Batching control'],configs)}

Every layout uses inter-op 1, sequential execution, full graph optimization and the CPU provider. The two frameworks retain identical topology/runtime between their own batching-on/off modes. Triton queue delay is expressed in microseconds; BentoML dispatcher latency is in milliseconds and has different semantics.

The constant-rate open-loop grid is 4, 8, 17, 24, 33 and 41 requests/s, with three repetitions. Measurement windows are 250 s at 4, 125 s at 8, and 120 s otherwise. The total client deadline is 2 s. Acceptance requires successful-request p95 ≤ 200 ms, failed scheduled arrivals ≤ 1%, valid generator timing, and no continuing queue accumulation. Server backlog is not directly verified; rate conclusions below describe short-run SLO compliance using client pending as a proxy.

## Latency, throughput and resources

At 41 offered requests/s, the median of the three per-run metrics is:

{md_table(['Configuration','p95 ms','Completions/s inside window','Cohort successes/s','Failures %','Mean CPU % of quota','Mean memory MiB'],at41)}

Triton unbatched has the lowest median p95 at every tested rate. At low load (4 requests/s), p95 is 30.77 ms for unbatched Triton, 36.33 ms for unbatched BentoML and 82.84 ms for FastAPI. At 41 requests/s, both Triton modes and both BentoML modes complete the entire scheduled cohort with no failures; their p95 values remain below 66 ms. Their similar successful throughputs are constrained by the offered workload and do not establish equal maximum capacities.

FastAPI passes at all tested rates through 33 requests/s. At 41 requests/s its median CPU reaches 99.30% of quota, memory rises, pending work accumulates and timeouts appear. These observations support resource saturation in this configured path. They do not isolate JSON parsing, Python scheduling, ORT, worker distribution or another component as the sole cause. Cross-framework comparison includes the selected layout difference (FastAPI p4_t1, the others p2_t2), transport envelopes and implementation/runtime build differences.

Completion throughput counts only successful responses received inside the measurement window. Cohort success rate additionally includes successful responses during drainage. For FastAPI at 41, the medians are 29.67 and 29.76 requests/s respectively. They are reported separately to avoid presenting drained completions as in-window service throughput.

CPU is time-integrated cgroup `usage_usec`, normalized so 100% is the entire assigned 4-CPU quota. Memory is time-weighted `memory.current`, not process RSS. Peaks are sampled, not absolute instantaneous maxima. A short sampled CPU interval can exceed the nominal quota; those observed values are retained. CPU cost per in-window successful completion and all sampled peaks are in `per_run.csv`.

![HTTP latency](latency.png)

![Completion throughput and failure fraction](throughput_errors.png)

![Service resources](resources.png)

## Observed batching and its effect

Framework counter deltas span the snapshot immediately before measurement through the snapshot after client drainage. They exclude completed warmup, include any late server work before the final snapshot, and describe model executions rather than HTTP success. Triton uses native model batch statistics; FastAPI and BentoML use the shared model-call instrumentation. Consequently, execution counts should not be interpreted as successful client responses during the timed window.

{md_table(['Mode','Rate /s','Configured max','Observed max','Images/execution','Multi-image executions %','Images in multi-image executions %','Histogram: size → executions'],batch_rows)}

Across all main loads, Triton batching enabled has {totals['triton_batch']:,} size-one executions and no multi-image execution. BentoML batching enabled has {totals['bentoml_batch']:,} executions for 47,400 images: 47,384 size-one executions and eight size-two executions. Configured caps of 4 and 8 were never reached. All three unbatched implementations have size-one executions exclusively.

Mean batch size is execution weighted: total images / total executions. The percentage of multi-image executions counts executions; the image-weighted percentage counts images handled by such executions. The histogram table pools counts across the three repeats at each rate, while `batches_per_run.csv` retains the individual runs. This pooled counter statistic is distinct from a median of per-run latency metrics.

Within-framework p95 comparisons (difference of median per-run metrics):

{md_table(['Framework','Rate /s','Unbatched p95 ms','Batching-enabled p95 ms','Difference ms','Relative change'],effect_rows)}

At 41 requests/s, enabling batching changes Triton p95 from 41.74 to 42.08 ms (+0.34 ms, +0.81%) and BentoML p95 from 51.29 to 65.61 ms (+14.32 ms, +27.91%). Neither mode extends the tested passing rate beyond its unbatched baseline. Paired per-repetition values and throughput/error changes are retained in `batching_effect_per_repeat.csv`; the tiny Triton difference should not be treated as a strong statistically established regression.

The main matrix establishes no batching throughput gain in this tested workload. Since almost every execution remains size one, it does not measure the performance of sustained large batches. Enabled batching may add scheduling/waiting costs without producing groups, but the measurements do not isolate an exact cost decomposition or prove the reason batching rarely occurs. Higher pilot-load observations are not mixed into the main comparison. No additional high-rate series was run because the pilot rejected those common endpoints for generator timing.

![Observed batch behavior](batching.png)

## Passing rates and queue evidence

{md_table(['Configuration','Highest tested passing rate /s','Next tested failing rate /s','Interpretation'],[[NAMES[r['configuration']],r['highest_tested_passing_rps'],r['next_tested_failing_rps'] or 'not reached',r['bound']] for r in capacity])}

FastAPI has an observed pass at 33 and failure at 41 requests/s, rather than an exactly located capacity boundary. The four other modes pass at the top of the grid, giving a lower bound of 41 requests/s on short-run SLO compliance. No server-level queue measurements or long soak tests establish indefinite sustainability.

For every run, the first/final-third client pending medians, the frozen tolerance and the per-10-second peak-pending trajectories are retained in `recomputed_runs.json`. All 87 SLO-passing runs also pass the frozen pending check. At 41 requests/s, each of the four other modes has a first/final pending median of 2 → 2 in every repeat, while the three FastAPI runs show growth:

{md_table(['Cell','Repeat','Run ID','p95 ms','Failures %','In-window completions/s','Pending first → last third'],overload)}

The corresponding FastAPI counter deltas each report 4,920 model calls, even though only 2,897, 4,414 and 3,571 client operations respectively succeeded. A timeout is not a server-computation cancellation guarantee; counter snapshots taken after drainage can include work that was unsuccessful or late from the client's perspective. The histograms are not used to erase the measured timeouts or certify server backlog stability.

![Pending request trajectories](pending.png)

## Repetition variability

All figures show the median of three per-run metrics with a minimum–maximum band, except the explicitly pooled batch histograms and the individual pending trajectories. The percentiles are never described as percentiles of a pooled request population.

{md_table(['Configuration','Rate /s','Median p95 ms','p95 min–max ms','Failure min–max %','SLO passes'],variability)}

FastAPI at 41 requests/s has failure fractions ranging from 10.28% to 41.12%, yet all three runs consistently fail and accumulate pending work. Below overload, its p95 at 17 and 24 requests/s is not monotonically ordered; the three-run ranges are retained above. Three repeats do not establish a smooth response curve or a precise cause for this variation. No thermal sensors or controlled frequency traces are available for causal attribution.

BentoML batching enabled at 41 requests/s has p95 53.61–67.31 ms, whereas its unbatched counterpart has p95 50.28–51.92 ms. Unbatched Triton at 41 spans 41.36–41.93 ms; batching enabled spans 41.93–43.42 ms. These ranges describe this sample, not population confidence intervals.

## Direct inference reference

The nine direct trials were also recalculated from 9,000 saved call durations and matched their saved summaries. All recorded maximum absolute output deviations are zero. See `direct_audit.json` and `direct.csv`.

{md_table(['ORT intra-op threads','Median p50 ms','Median p95 ms','Sequential images/s'],[[r['threads'],f"{float(r['p50_ms']):.3f}",f"{float(r['p95_ms']):.3f}",f"{float(r['images_per_second']):.3f}"] for r in direct])}

This reference measures one sequential session and inference-call time only, under the same service quota. It is not a sixth HTTP implementation. The 1-thread p95 of 32.635 ms and 2-thread p95 of 17.380 ms contextualize the selected layouts, but subtracting them from independent HTTP p95 values does not give exact framework or transport overhead. Concurrent sessions can change model runtime.

## Practical setup and limitations

The implemented FastAPI path defines a request schema, lifecycle initialization, worker-local model and inference route. BentoML uses its service/worker API and native batch dispatcher; the shared model instrumentation verifies actual batches. Triton requires a model repository, explicit CPU instances, backend options, batching configuration and native inference protocol adapter. All require common orchestration, correctness checks and resource limits. Setup effort was not timed; this implementation evidence does not support a numerical productivity ranking.

Findings apply to one FP32 model, this CPU/laptop, Windows/WSL2 containers, the selected versions/layouts, JSON transport and a constant-rate deterministic input schedule. Native runtime builds can differ despite nominal release matching. Three repetitions, finite 120–250 s measurements and a coarse rate grid limit precision. Randomized ordering, AC power and recovery reduce some environmental variation, but host isolation, CPU frequency and thermals are not fully controlled. Real server queue state is unavailable. Rare observed batches leave large-batch behavior untested. Binary transport, burst arrivals, other models and GPUs require separate experiments.

The evidence supports a lower-latency configured Triton path, a passing BentoML path, and FastAPI overload at 41 requests/s in this setup. It does not establish a universal framework ranking, an exact maximum capacity for the other modes, or a general absence of CPU batching benefits.
'''
    (OUT/'RESULTS.md').write_text(report, encoding='utf-8')
    print(f'Written {OUT / "RESULTS.md"}')


if __name__ == '__main__':
    main()
