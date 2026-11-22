# Executed local reproduction check

Date: November 22, 2026. Nothing was pushed or uploaded. This check preserves the original 90-run campaign.

## Frozen serving path

Executed from the project root:

```powershell
.venv/Scripts/python.exe -m scripts.reproduce_smoke
```

The helper created `.local/reproduction/20261122T071450Z/checkout` by cloning the local repository without hard links and checking out `2161644db24fe332f4c0c0faf2f5263b07138ebe`. It copied the prepared model/corpus and then executed these commands inside that clean source checkout, using the existing host Python interpreter:

```powershell
python -m scripts.freeze_experiment check
python -m scripts.run_main_series --smoke --name readme-smoke
```

Both returned exit code zero. The frozen checksum remained `45362502a94289c681800b5e237809ce93decaecf71ee68c45fb1ccc9b0e1862`. The validator checked original source, image IDs, host/container environment and input hashes. The trial used the frozen FastAPI `p4_t1` layout, a 4-CPU/4-GiB service budget and a separate 3-CPU/1-GiB client.

| Check | Observed result |
| --- | --- |
| Offered workload | 4 requests/s, 15 s measured, following warmup |
| Measured arrivals / successes | 60 / 60 |
| Successful-request p95 | 85.8568 ms |
| Dispatch-lag p95 | 1.4844 ms |
| Validity / latency-error SLO | pass / pass |
| Raw-request recomputation | matches saved summary |
| Service startup and exit | fresh container, exit code 0, no OOM |
| Recovery | passed; 15 s |

Command logs, `report.json` and a complete copy of the diagnostic attempt are retained at `results/reproduction/20261122T071450Z/` and included by the local packaging script. The clean checkout stays under `.local/` and is excluded from Git and the evidence archive. No other benchmark container remains running after the check.

This validates the current short-check helper against the original frozen serving source. Docker Desktop/WSL, the prepared model/corpus, host Python installation and exact cached Docker images were reused. It does not claim a fresh OS installation, a rebuild of byte-identical images, another five-hour main measurement, or a new test on different hardware.

## Analysis dependency isolation

Created a fresh `.local/analysis-venv` with `python -m venv`, then installed only the eleven packages pinned in `requirements/analysis.txt`. The initial direct PyPI attempt encountered a TLS EOF; cached wheels plus a subsequent successful download supplied a local wheel directory. The actual installation was offline:

```powershell
.local/analysis-venv/Scripts/python.exe -m pip install --no-index --find-links .local/wheels -r requirements/analysis.txt
.local/analysis-venv/Scripts/python.exe -m pip check
.local/analysis-venv/Scripts/python.exe -m scripts.analyze_results
.local/analysis-venv/Scripts/python.exe -m scripts.plot_results
.local/analysis-venv/Scripts/python.exe -m scripts.write_results_report
```

All commands returned zero. `pip check` reported no broken requirements. The raw audit again verified 90 runs / 237,000 arrivals, 87 SLO passes, 87 pending-proxy passes, 3,878 timeouts, and all nine direct trials. All five figures and the report regenerated with the independent environment. No inference runtime, PyTorch or serving framework package was required in the analysis environment.

The current source checkout deliberately fails strict frozen serving validation because analysis/documentation changes exist under the validator's protected paths. The isolated measured revision avoids relaxing this provenance safeguard. The analysis itself runs from the current source revision.

## Artifact and source checks

The packaging script requires a clean committed source tree, validates the original main files against the per-run SHA-256 audit, creates a full Git bundle, and checks every ZIP member against its inventory after compression. Archive location, final revision, member count, size and SHA-256 are emitted by the executed packaging command and recorded beside the archive under `.local/final/`.

The final source review checks local Markdown links, Python compilation, Git whitespace, accidental large tracked artifacts and common credential signatures. Raw data and prepared binary inputs are stored in the local evidence archive; they are not staged in Git. Final remote publication and public rendering checks remain intentionally deferred.
