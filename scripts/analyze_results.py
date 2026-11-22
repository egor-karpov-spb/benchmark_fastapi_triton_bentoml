"""Recompute the frozen main campaign, preserving every original run file.

Run from the repository root: python -m scripts.analyze_results
"""
import csv
import hashlib
import json
import math
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from benchmark.summary import make_summary, latency_stats, SECOND

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'results/main/resnet18-cpu-json-v1'
OUT = ROOT / 'results/analysis/resnet18-cpu-json-v1'
INPUTS = ('manifest.json', 'measurement.json', 'runner_status.json', 'arrivals.jsonl',
          'requests.jsonl', 'resources_service.jsonl', 'resources_client.jsonl',
          'framework_counters.json', 'summary.json', 'pending.jsonl', 'disposition.json')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def table(name, rows):
    with (OUT/name).open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def differences(left, right, location=''):
    if isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            return [location + ': keys differ']
        return [issue for key in left for issue in differences(left[key], right[key], location+'.'+key)]
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return [location + ': length differs']
        return [issue for i, (a, b) in enumerate(zip(left, right)) for issue in differences(a, b, f'{location}[{i}]')]
    equal = math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-9) if type(left) in (float, int) and type(right) in (float, int) else left == right
    return [] if equal else [f'{location}: {left!r} != {right!r}']


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frozen_path = ROOT/'configs/frozen/resnet18-cpu-json-v1.json'
    frozen = read(frozen_path)
    frozen_hash = sha(frozen_path)
    expected_hash = frozen_path.with_suffix('.sha256').read_text().split()[0]
    if frozen_hash != expected_hash:
        raise ValueError('Frozen manifest checksum mismatch')
    records, audit, per_run, batches = [], [], [], []
    failures = []
    paths = sorted(SOURCE.glob('[0-9][0-9][0-9]/attempt-*'))
    if len(paths) != len(frozen['order']):
        raise ValueError(f'Expected 90 attempts, found {len(paths)}; inspect missing cells/retries')
    for index, path in enumerate(paths, 1):
        try:
            hashes = {name: sha(path/name) for name in INPUTS}
            manifest = read(path/'manifest.json')
            cell = frozen['order'][index-1]
            expected = dict(cell, cell=index)
            actual = {key: (manifest['settings'][key] if key in ('rate', 'seed', 'duration_s') else manifest[key]) for key in expected}
            if actual != expected or manifest['runtime'] != frozen['modes'][cell['configuration']]:
                raise ValueError('Run differs from the frozen order/runtime')
            if manifest['frozen_manifest_sha256'] != frozen_hash:
                raise ValueError('Run frozen manifest hash mismatch')
            for field, checksum_key in [('model_sha256','artifacts/model/resnet18.onnx'),
                                        ('inputs_sha256','artifacts/corpus/inputs.npy'),
                                        ('reference_sha256','artifacts/corpus/reference_logits.npy')]:
                if manifest[field] != frozen['checksums'][checksum_key]:
                    raise ValueError(f'Run artifact hash mismatch: {field}')
            for key, value in frozen['rules']['workload'].items():
                if key != 'arrival' and manifest['settings'][key] != value:
                    raise ValueError(f'Run workload differs from frozen manifest: {key}')
            if manifest['settings']['client_cpus'] != frozen['resources']['client_cpu']:
                raise ValueError('Client CPU setting differs from frozen manifest')
            if (manifest['settings']['latency_target_ms'], manifest['settings']['max_failure_fraction']) != (frozen['rules']['slo']['p95_success_ms'], frozen['rules']['slo']['max_failure_fraction']):
                raise ValueError('Run SLO settings differ from frozen manifest')
            with tempfile.TemporaryDirectory(prefix='recompute-', dir=OUT) as temp:
                summary = make_summary(path, Path(temp))
                issues = differences(read(path/'summary.json'), summary)
                pending_equal = sha(path/'pending.jsonl') == sha(Path(temp)/'pending.jsonl')
            if issues or not pending_equal:
                raise ValueError(f'Saved/recomputed mismatch: {issues}; pending identical: {pending_equal}')
            if not summary['validity']['passed'] or read(path/'disposition.json')['outcome'] != 'measured':
                raise ValueError(f'Invalid run: {summary["validity"]}')
            unchanged = hashes == {name: sha(path/name) for name in INPUTS}
            if not unchanged:
                raise ValueError('Input changed during analysis')
            measurement = read(path/'measurement.json')
            if measurement['duration_ns'] != round(cell['duration_s'] * 1e9):
                raise ValueError('Incorrect measured duration')
            row = dict(cell=index, run_id=manifest['run_id'], configuration=manifest['configuration'],
                       repetition=manifest['repetition'], rate_rps=summary['offered_rps'],
                       duration_s=cell['duration_s'], scheduled=summary['scheduled'],
                       successful=summary['outcomes'].get('success', 0),
                       timeouts=summary['outcomes'].get('timeout', 0),
                       p50_ms=summary['request_latency']['p50_ms'], p95_ms=summary['request_latency']['p95_ms'],
                       completion_rps=summary['completion_throughput_rps'],
                       cohort_success_rps=summary['cohort_success_rps'], failure_percent=100*summary['failure_fraction'],
                       cpu_percent=summary['resources']['service']['mean_cpu_percent_of_quota'],
                       peak_cpu_percent=summary['resources']['service']['peak_cpu_percent_of_quota'],
                       cpu_seconds_per_completion=summary['resources']['service']['cpu_seconds_per_successful_completion'],
                       memory_mib=summary['resources']['service']['mean_memory_bytes']/2**20,
                       peak_memory_mib=summary['resources']['service']['peak_memory_bytes']/2**20,
                       dispatch_p95_ms=summary['dispatch_lag']['p95_ms'],
                       pending_first=summary['queue']['first_third_client_median'],
                       pending_last=summary['queue']['last_third_client_median'],
                       pending_check=summary['queue']['client_pending_check_passed'],
                       server_backlog_verified=summary['queue']['server_backlog_verified'],
                       valid=summary['validity']['passed'], slo_passed=summary['slo']['passed'])
            per_run.append(row)
            counts = {int(size): count for size, count in summary['execution_batches'].items()}
            executions = sum(counts.values())
            images = sum(size*count for size, count in counts.items())
            if not executions or any(size > manifest['runtime']['max_batch_size'] for size in counts):
                raise ValueError('Missing/invalid execution histogram')
            if manifest['configuration'].endswith('_no_batch'):
                if set(counts) != {1}:
                    raise ValueError('Unexpected batching in unbatched mode')
            batches.append(dict(cell=index, run_id=manifest['run_id'], configuration=manifest['configuration'],
                                repetition=manifest['repetition'], rate_rps=summary['offered_rps'],
                                configured_max=manifest['runtime']['max_batch_size'], executions=executions,
                                images=images, successful_requests=row['successful'],
                                mean_batch=images/executions, observed_max=max(counts),
                                multi_execution_percent=100*sum(n for size,n in counts.items() if size>1)/executions,
                                multi_image_percent=100*sum(size*n for size,n in counts.items() if size>1)/images,
                                histogram=json.dumps(counts, sort_keys=True)))
            records.append(dict(source=path.relative_to(ROOT).as_posix(), manifest=manifest, summary=summary))
            audit.append(dict(cell=index, source=path.relative_to(ROOT).as_posix(), sha256=hashes,
                              saved_summary_matches=True, pending_matches=True, source_unchanged=True))
        except Exception as exc:
            failures.append(dict(cell=index, source=str(path), error=str(exc)))
    save('audit.json', dict(frozen_sha256=frozen_hash, checked_runs=len(audit), failures=failures,
                            analysis_sha256=sha(Path(__file__)),
                            metric_code_sha256=sha(ROOT/'benchmark/summary.py'), sources=audit))
    if failures:
        raise ValueError(f'{len(failures)} analysis failures; see {OUT / "audit.json"}')
    schedules = defaultdict(set)
    for record, source_audit in zip(records, audit):
        manifest = record['manifest']
        schedules[(manifest['settings']['rate'], manifest['repetition'])].add(source_audit['sha256']['arrivals.jsonl'])
    if any(len(values) != 1 for values in schedules.values()):
        raise ValueError('Arrival schedules differ across configurations in a rate/repetition block')
    save('recomputed_runs.json', records)
    table('per_run.csv', per_run)
    table('batches_per_run.csv', batches)
    grouped = defaultdict(list)
    for row in per_run:
        grouped[(row['configuration'], row['rate_rps'])].append(row)
    if len(grouped) != 30 or any(len(v) != 3 for v in grouped.values()):
        raise ValueError('Missing repetitions')
    capacity = []
    for config in frozen['modes']:
        passing = [rate for (name, rate), runs in grouped.items() if name == config and all(r['valid'] and r['slo_passed'] and r['pending_check'] for r in runs)]
        highest = max(passing) if passing else None
        failing = [rate for (name, rate), runs in grouped.items() if name == config and (highest is None or rate > highest) and not all(r['valid'] and r['slo_passed'] and r['pending_check'] for r in runs)]
        capacity.append(dict(configuration=config, highest_tested_passing_rps=highest,
                             next_tested_failing_rps=min(failing) if failing else None,
                             interpretation='short-run SLO compliance; client pending proxy; server backlog unverified',
                             bound='tested pass/fail bracket' if failing else 'lower bound only',
                             passing_run_ids=';'.join(r['run_id'] for r in grouped.get((config,highest), [])),
                             failing_run_ids=';'.join(r['run_id'] for r in grouped.get((config,min(failing)), [])) if failing else ''))
    table('capacity.csv', capacity)
    batch_groups = defaultdict(Counter)
    for row in batches:
        batch_groups[(row['configuration'], row['rate_rps'])].update({int(k):v for k,v in json.loads(row['histogram']).items()})
    pooled = []
    for (config, rate), histogram in sorted(batch_groups.items()):
        executions = sum(histogram.values())
        images = sum(k*v for k,v in histogram.items())
        pooled.append(dict(configuration=config, rate_rps=rate,
                           configured_max=frozen['modes'][config]['max_batch_size'],
                           executions=executions, images=images, mean_batch=images/executions,
                           observed_max=max(histogram),
                           multi_execution_percent=100*sum(v for k,v in histogram.items() if k>1)/executions,
                           multi_image_percent=100*sum(k*v for k,v in histogram.items() if k>1)/images,
                           histogram=json.dumps(dict(sorted(histogram.items())))))
    table('batches.csv', pooled)
    save('batches.json', pooled)
    direct_root = ROOT/'results/direct/20261121T155455Z-80b5f874cf'
    direct, direct_audit = [], []
    for threads in (1, 2, 4):
        trials = []
        for repetition in (1, 2, 3):
            path = direct_root/f't{threads}-r{repetition}'
            calls_path = path/'calls.jsonl'
            digest = sha(calls_path)
            calls = [json.loads(line) for line in calls_path.read_text(encoding='utf-8').splitlines()]
            if len(calls) != 1000 or any(r['max_abs_error'] != 0 or r['duration_ns'] <= 0 for r in calls):
                raise ValueError(f'Invalid direct trial: {path}')
            durations = [r['duration_ns'] for r in calls]
            trial = dict(trial=path.name, calls=len(calls), **latency_stats(durations),
                         images_per_second=SECOND*len(calls)/sum(durations), max_abs_error=0.0)
            if differences(read(path/'summary.json'), trial) or sha(calls_path) != digest:
                raise ValueError(f'Direct summary mismatch/input changed: {path}')
            trials.append(trial)
            direct_audit.append(dict(source=calls_path.relative_to(ROOT).as_posix(), sha256=digest, matches=True))
        direct.append(dict(threads=threads, **{key:median(t[key] for t in trials) for key in ('p50_ms','p95_ms','images_per_second')}))
    table('direct.csv', direct)
    save('direct_audit.json', direct_audit)
    print(json.dumps(dict(checked_runs=len(audit), scheduled=sum(r['scheduled'] for r in per_run),
                          slo_passes=sum(r['slo_passed'] for r in per_run),
                          pending_passes=sum(r['pending_check'] for r in per_run),
                          timeouts=sum(r['timeouts'] for r in per_run),
                          batch_image_count_mismatches=[r['cell'] for r in batches if r['images'] != r['successful_requests']]), indent=2))


if __name__ == '__main__':
    main()
