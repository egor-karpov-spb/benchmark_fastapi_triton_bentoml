# Artifact inventory and local preservation

No final material has been uploaded by this workflow. Source, generated figures and tables are tracked locally; original measurements and prepared binary inputs remain outside Git. Run `python -m scripts.package_artifacts` after the final local commit to create a self-contained evidence ZIP under `.local/final/`.

| Location | Contents | Storage |
| --- | --- | --- |
| `configs/frozen/` | Exact environment, images, hashes, layouts, rules and trial order | Git and archive |
| `services/`, `common/`, `benchmark/`, `scripts/`, `requirements/` | Implemented source and pinned dependencies | Git and archive |
| `results/analysis/resnet18-cpu-json-v1/` | Report, five figures, per-run/grouped metrics, source hashes, batch histograms, capacity evidence, direct audit | Git and archive |
| `results/main/resnet18-cpu-json-v1/` | Campaign snapshot, all 90 original attempts, request/arrival/resource JSONL, counters, manifests and logs | Local raw files and archive |
| `results/direct/` | Nine trials, 9,000 call times, metadata and logs | Local raw files and archive |
| `results/pilot/` | All candidates, selection plans, transport profiles and failed/invalid endpoints | Local raw files and archive |
| `results/probe/` | Harness diagnostics and frozen preflight evidence | Local raw files and archive |
| `results/reproduction/` | Fresh-checkout reproduction logs and complete diagnostic attempt | Local raw files and archive |
| `artifacts/model/`, `artifacts/corpus/`, `artifacts/checks/` | Prepared model/tensors, references, acquisition/preprocessing manifests and correctness reports | Local files and archive |
| `source.bundle` (inside archive) | Full local Git history including measured revisions | Archive |

The archive excludes `.venv`, `.local` scratch checkouts, original image/download caches, Docker images, credentials, and local planning/environment notes. No external retrieval URL is claimed because publication is deferred. Anyone with only the Git source can inspect the generated results but needs this archive (or the original local raw folders) to rerun request-level analysis.

## Verify and restore

The packaging command prints the actual archive path, size, source revision and SHA-256. Beside the ZIP it saves `.sha256` and `.manifest.json` files. The JSON inventory records every member's relative path, byte count and SHA-256. Packaging checks the original main files against the analysis audit, verifies Git-bundle integrity, tests ZIP CRCs and hashes every member after compression.

Before restoration, in PowerShell:

1. Assign the actual saved archive path to `$artifactZip` and compare `(Get-FileHash -LiteralPath $artifactZip -Algorithm SHA256).Hash` with the sibling `.sha256` file.
2. Use `Expand-Archive -LiteralPath $artifactZip -DestinationPath .local/restored-evidence` in an empty destination. Preserve existing original folders rather than extracting over them.
3. To recover Git history, run `git clone .local/restored-evidence/source.bundle .local/restored-project`. This is a local clone and does not contact GitHub.
4. Copy the restored `artifacts/model`, `artifacts/corpus`, `artifacts/checks`, and raw `results/main`, `results/direct`, `results/pilot`, `results/probe`, `results/reproduction` directories into their matching locations under `.local/restored-project`. Source code and generated report/figures are already in the Git clone.
5. Create the Python environment there using `requirements/analysis.txt`, then run the analysis commands in the README. The frozen serving check also needs the original Docker image IDs and the recorded host environment; those images are not in this ZIP.

The original model export and input acquisition can also be rerun with the pinned preparation dependencies and fixed checksums. That regenerates model/input artifacts, not the historical request timings. Historical measurements must come from preserved evidence; rerunning a benchmark produces a new measurement series.
