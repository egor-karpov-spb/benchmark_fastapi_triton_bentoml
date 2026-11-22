# ResNet-18 CPU serving: FastAPI, Triton and BentoML

A measured comparison of five configured HTTP serving paths on one laptop, using the same FP32 ONNX ResNet-18 model, prepared inputs and service resource budget. The experiment measures the complete HTTP/JSON path, including server parsing and scheduling. It does not measure classification accuracy or establish a universal framework ranking.

## Results

The main series contains **90 valid runs and 237,000 scheduled requests**: five configurations × six rates × three repetitions. The target is successful-request p95 ≤ 200 ms and failures ≤ 1%.

At the highest common rate, 41 requests/s, medians of the three per-run metrics are:

| Configuration | p95, ms | In-window successful responses/s | Failures | Mean CPU, % of quota | Mean memory, MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Triton, unbatched | 41.74 | 40.99 | 0% | 72.37 | 289.3 |
| Triton, batching enabled | 42.08 | 40.99 | 0% | 72.66 | 268.3 |
| BentoML, unbatched | 51.29 | 40.99 | 0% | 69.59 | 512.1 |
| BentoML, batching enabled | 65.61 | 40.98 | 0% | 65.71 | 498.8 |
| FastAPI, unbatched | 1851.68 | 29.67 | 27.42% | 99.30 | 1003.3 |

FastAPI passes at 33 requests/s and fails at 41 in all repetitions, with increasing client pending work. The other four configurations pass at 41; their capacity limit was not located. Server backlog was not directly measured, so these are short-run SLO results using client pending as a stability proxy.

Native batching was enabled, but actual batches were almost always size one: Triton formed no multi-image batch in the main series; BentoML formed eight pairs across 47,400 images. These results do not establish large-batch performance.

![HTTP latency](results/analysis/resnet18-cpu-json-v1/latency.png)

Read the [results and discussion](results/analysis/resnet18-cpu-json-v1/RESULTS.md), [all individual runs](results/analysis/resnet18-cpu-json-v1/per_run.csv), [CPU/RAM figure](results/analysis/resnet18-cpu-json-v1/resources.png), and [batching figure](results/analysis/resnet18-cpu-json-v1/batching.png). The figures show medians and ranges of independent runs, rather than pooled percentiles.

## Measured environment

| Item | Recorded setup |
| --- | --- |
| Host | AMD Ryzen 7 6800H, 16 logical CPUs, 15.19 GiB visible RAM |
| OS | Windows Home, build 26300.9974 |
| Containers | Docker Desktop 4.99.0, Engine 29.9.3, Compose 5.7.0, WSL 3.0.5 |
| WSL budget | 8 logical CPUs, 8 GiB configured RAM |
| Service budget | 4 logical CPU equivalents and 4 GiB per tested implementation |
| Load generator | Separate 3-CPU, 1-GiB container in the frozen series |
| Runtime | ONNX Runtime 1.23.1, CPUExecutionProvider; native builds may differ |
| Servers | FastAPI 0.163.1 / Uvicorn 0.54.0; BentoML 1.4.40; Triton release 25.10-py3 |
| Inputs | 64 fixed EuroSAT images preprocessed offline; `[1,3,224,224]` FP32 per request |
| Transport | HTTP/1.1 JSON over the Compose bridge, persistent connections |
| Workload | Constant-rate open loop; 4, 8, 17, 24, 33, 41 requests/s; 2 s total timeout |
| Measurement | 250 s at 4/s, 125 s at 8/s, 120 s otherwise; three repetitions |

CPU at 100% means the full four-CPU quota, not one CPU. Memory is cgroup v2 `memory.current`, not process RSS. FastAPI uses four workers with one ORT thread each; both other frameworks use two replicas with two ORT threads each. Triton batching cap is 4 with a 5,000 µs queue delay; BentoML cap is 8 with a 180 ms dispatcher latency control. These controls have different semantics.

Exact image IDs/digests, versions, layout settings, input hashes, order and acceptance rules are preserved in the [frozen manifest](configs/frozen/resnet18-cpu-json-v1.json) and its [SHA-256](configs/frozen/resnet18-cpu-json-v1.sha256).

## Prerequisites and setup

Commands below use PowerShell from the repository root. Python 3.12 and Git are required. All inference and HTTP load generation run in Linux containers; Python preparation/analysis runs on the host.

For an unconfigured Windows machine:

1. Save open work. In an administrator PowerShell, run `wsl --install --no-distribution`; restart manually if Windows requests it. See the [Microsoft WSL command reference](https://learn.microsoft.com/en-us/windows/wsl/basic-commands).
2. Install and start Docker Desktop using the [official Windows instructions](https://docs.docker.com/desktop/setup/install/windows-install/). Use its [WSL2 Linux backend](https://docs.docker.com/desktop/features/wsl/). A separate Ubuntu Docker Engine is not needed for this workflow.
3. Verify `wsl --version`, `docker version`, `docker compose version`, and `docker run --rm hello-world`. `docker version` must show a reachable server. This project does not reinstall or change the host during reproduction.
4. Ensure Docker has at least the recorded 8-CPU/8-GiB allocation before attempting the frozen checks. Keep the laptop on AC power and awake for measurement. Changed hardware, versions or limits require separately labelled results.

For local analysis, create the host environment:

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements/analysis.txt
```

Raw evidence is stored separately from Git. A source-only checkout contains the generated figures, tables and audit, but cannot reconstruct request-level metrics until the local evidence archive is restored. See [artifact storage and restore instructions](docs/ARTIFACTS.md).

## Regenerate the recorded analysis

With the raw main/direct folders restored in the documented paths:

```powershell
.venv/Scripts/python.exe -m scripts.analyze_results
.venv/Scripts/python.exe -m scripts.plot_results
.venv/Scripts/python.exe -m scripts.write_results_report
```

Outputs go to `results/analysis/resnet18-cpu-json-v1/`. The audit checks all 90 runs against frozen provenance and recalculates metrics from request timestamps and cgroup records. Original files are never overwritten. It also verifies nine direct-reference trials from 9,000 inference calls. Missing, invalid or changed inputs cause an explicit error. Completion throughput excludes responses received after the arrival window; cohort success rate includes successful drained responses and is reported separately.

## Short local reproduction check

With Docker running, no other benchmark container active, prepared model/corpus restored, and the recorded images cached:

```powershell
.venv/Scripts/python.exe -m scripts.reproduce_smoke
```

This command clones the local Git repository into a fresh `.local/reproduction/<UTC timestamp>/checkout`, checks out the measured main-series revision `2161644db24fe332f4c0c0faf2f5263b07138ebe`, and copies the prepared model/corpus. It verifies the frozen setup and runs one **diagnostic** FastAPI trial at 4 requests/s, with at least 30 s warmup and 15 s measurement. Expected result: 60/60 successes, valid timing/telemetry, matching raw-recomputed summary and verified recovery. Results and command logs are saved under `results/reproduction/<timestamp>/`. Allow about two minutes, including startup and recovery.

The check uses fresh containers and a clean measured-source checkout, reusing the host Python, Docker installation, images and prepared data. It is not a clean operating-system reinstall or a replacement for the 90-run series. See [the executed reproduction report](docs/REPRODUCTION.md).

The frozen validator intentionally rejects changed benchmark source or different image IDs. The current analysis/documentation revision adds files under paths covered by that check. Therefore run strict frozen serving commands in the measured-source checkout; do not disable validation to make the current tree pass. The helper above performs this separation automatically.

## Preparation and service checks from source

These steps were executed during development; they are not repeated by the short cached reproduction check. In a fresh working copy, install preparation dependencies and run:

```powershell
.venv/Scripts/python.exe -m pip install -r requirements/preparation.txt
.venv/Scripts/python.exe scripts/prepare_model.py
.venv/Scripts/python.exe scripts/prepare_inputs.py
.venv/Scripts/python.exe scripts/verify_correctness.py
```

Outputs: `artifacts/model/resnet18.onnx` and metadata; `artifacts/corpus/inputs.npy`, `inputs.json`, `reference_logits.npy`, `correctness.json`. The scripts download fixed pretrained weights and a SHA-256-checked EuroSAT archive, preprocess the 64 selected images, and compare PyTorch/ONNX and batches 1/2/4/8. Dataset provenance and terms are recorded in `inputs.json`. Cached downloads stay in `artifacts/cache/`; source images and weights are not added to Git. Repeated preparation was checked to produce the same hashes on the recorded environment; other exporter/runtime builds are not assumed byte-identical.

For a new service build, first create the result mount and then build all local images and pull the pinned Triton image:

```powershell
New-Item -ItemType Directory -Force results
docker compose --profile checks --profile measurement build fastapi bentoml smoke loadgen
docker compose pull triton
```

Builds can receive different image IDs even from the same source. Rebuilt images do not automatically satisfy the original frozen manifest. To reproduce the exact frozen environment locally, retain the original cached image IDs; to run a new study, preserve the old experiment and establish separately versioned provenance.

Check one service at a time, stopping it before starting the next. For example:

```powershell
docker compose up -d --no-build --pull never fastapi
docker compose --profile checks run --rm --no-deps smoke fastapi
docker compose stop fastapi
```

Repeat with `triton` and `bentoml` in both arguments. The smoke checks verify readiness and three finite `[1,1000]` responses against the reference. For all 64 inputs and concurrent association/partial-batch checks, run the following against each corresponding service:

```powershell
docker compose --profile batching up -d --no-build --pull never triton-batch
docker compose --profile checks run --rm --no-deps --entrypoint python smoke scripts/check_configurations.py triton_batch
docker compose stop triton-batch
```

Mappings: `fastapi_no_batch` → `fastapi`; `triton_no_batch` → `triton`; `bentoml_no_batch` → `bentoml`; `triton_batch` → `triton-batch`; `bentoml_batch` → `bentoml-batch`. Base Compose settings are initial correctness defaults; the pilot/main runners apply overrides for the selected layouts and final batch cap. Do not treat a bare `docker compose up` as the frozen benchmark configuration.

## Pilot, freeze, direct reference and main series

The pilot and main series already completed. They do not need to be rerun to read or regenerate these results. The recorded sequence was:

1. `python -m scripts.run_pilot` performs/resumes the bounded layout/batching search and preserves all failed/invalid trials in `results/pilot/`.
2. After generator-limited common endpoints were retained, `python -m scripts.run_pilot --retry-common-with-3-cpus --common-upper 41` validated the final common grid. Selection reports and common-endpoint plans are in `results/pilot/plans/`.
3. `python -m scripts.freeze_experiment write --common-phase common-cpu3-41` created the immutable manifest. The writer refuses to overwrite the existing manifest. This is an archival command, not an instruction to replace the frozen results.
4. In the clean measured-source checkout, `python -m scripts.freeze_experiment check` validates source, hashes, effective environment and exact image IDs; `python -m scripts.run_direct_reference` performs three repetitions at 1/2/4 ORT threads and saves them separately under `results/direct/`.
5. `python -m scripts.run_preflight` runs a short frozen Triton-batching HTTP check. `python -m scripts.run_main_series --smoke --name readme-smoke` checks one short main-runner cell.
6. `python -m scripts.run_main_series` starts/resumes the named original main campaign. Run the same command again to resume after a resolved interruption; completed measurements and valid overload failures are retained. The runner checks campaign provenance, refuses conflicting settings, preserves attempts, and allows a linked retry only for eligible invalid runs. Inspect `disposition.json`, `runner_status.json` and logs before resuming. The completed original series takes approximately five hours and should not be restarted just for validation.
7. Return to the current analysis checkout and run the three analysis commands above. Do not mix smoke/pilot/main versions or change raw inputs to obtain a passing result.

The runner scripts accept `--docker` with an explicit `docker.exe` path when the CLI is not discoverable. Main-runner `--name` selects a separate campaign directory but does not create a new frozen specification. The analysis entry points currently target the recorded experiment and direct-run IDs; separately versioned studies require corresponding analysis paths rather than silently replacing these inputs.

## Local preservation and troubleshooting

After committing reviewed local source changes, create a complete local evidence archive:

```powershell
.venv/Scripts/python.exe -m scripts.package_artifacts
```

It includes tracked code/docs/figures, Git history, prepared model/corpus, pilot selections and raw outcomes, direct calls, raw main records, logs and reproduction evidence. Every member is verified against a SHA-256 inventory; the archive and checksum stay under `.local/final/`. **This command does not upload or publish anything.** Docker images are excluded; exact reuse requires the cached images, and rebuilding them may create different IDs.

Common observed diagnostics:

- Docker pipe permission errors indicate CLI/daemon access, rather than a benchmark failure. Verify `docker version` in a terminal with Docker Desktop access before running measurements.
- `Benchmark source differs from the measured Git revision` is expected in the current analysis tree. Use the isolated measured-source path above.
- A missing model/corpus bind means preparation or archive restoration is incomplete; `create_host_path: false` prevents a missing file becoming a directory.
- A missing image or image-ID mismatch is not fixed by `--pull never`; obtain the recorded cache or treat a rebuilt environment as a separate experiment.
- Existing benchmark containers must finish/stop before another measurement. The harness runs one service at a time and stops its own service after drainage.
- High-rate generator-invalid attempts remain pilot evidence and are not estimates of service capacity. Successful-request p95 must always be read with failure fraction and validity.

The local [artifact guide](docs/ARTIFACTS.md) and [reproduction report](docs/REPRODUCTION.md) state what was retained, checked, reused and left unmeasured. Publication is deferred.
