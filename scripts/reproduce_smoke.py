"""Check frozen serving in a fresh local checkout, reusing model/data and images.

No remote is contacted and no main-campaign measurements are changed.
"""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from benchmark.summary import make_summary
from scripts.analyze_results import differences

ROOT = Path(__file__).resolve().parents[1]
MEASURED_REVISION = '2161644db24fe332f4c0c0faf2f5263b07138ebe'


def main():
    session = datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')
    checkout = ROOT/'.local/reproduction'/session/'checkout'
    evidence = ROOT/'results/reproduction'/session
    checkout.parent.mkdir(parents=True, exist_ok=False)
    evidence.mkdir(parents=True, exist_ok=False)
    report = dict(session=session, measured_revision=MEASURED_REVISION,
                  checkout=checkout.relative_to(ROOT).as_posix(),
                  reused=['host Python interpreter', 'prepared model and corpus', 'pinned local Docker images',
                          'existing Docker Desktop/WSL installation'],
                  fresh=['Git checkout', 'service container', 'load-generator container', 'measurement files'],
                  commands=[], passed=False)

    def run(label, command, cwd):
        print(f'Running {label}', flush=True)
        with (evidence/f'{label}.log').open('w', encoding='utf-8') as log:
            result = subprocess.run(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
        report['commands'].append(dict(label=label, argv=command, exit_code=result.returncode))
        if result.returncode:
            raise RuntimeError(f'{label} failed; see {evidence / (label+".log")}')

    try:
        run('clone', ['git','clone','--no-hardlinks','--no-checkout',str(ROOT),str(checkout)], ROOT)
        run('checkout', ['git','checkout','--detach',MEASURED_REVISION], checkout)
        for relative in ('artifacts/model','artifacts/corpus'):
            shutil.copytree(ROOT/relative, checkout/relative)
        (checkout/'results').mkdir(exist_ok=True)
        run('frozen-check', [sys.executable,'-m','scripts.freeze_experiment','check'], checkout)
        run('main-smoke', [sys.executable,'-m','scripts.run_main_series','--smoke','--name','readme-smoke'], checkout)
        attempts = list((checkout/'results/main/readme-smoke').glob('001/attempt-*'))
        if len(attempts) != 1:
            raise ValueError('Expected one isolated diagnostic attempt')
        path, = attempts
        with tempfile.TemporaryDirectory(dir=evidence) as temp:
            summary = make_summary(path, Path(temp))
        saved = json.loads((path/'summary.json').read_text(encoding='utf-8'))
        if differences(saved,summary) or not summary['validity']['passed'] or not summary['slo']['passed']:
            raise ValueError('Diagnostic summary mismatch or failed validity/SLO')
        if summary['scheduled'] != 60 or summary['outcomes'] != {'success':60}:
            raise ValueError('Expected 60/60 successful measured requests')
        recovery = json.loads((path/'recovery.json').read_text(encoding='utf-8'))
        if not recovery['passed'] or recovery['elapsed_s'] < 15:
            raise ValueError('Recovery check failed')
        shutil.copytree(path, evidence/'trial')
        report.update(passed=True, summary=summary, recovery=recovery,
                      frozen_sha256=hashlib.sha256((checkout/'configs/frozen/resnet18-cpu-json-v1.json').read_bytes()).hexdigest(),
                      smoke_run_id=path.name, raw_summary_recomputed=True)
    finally:
        (evidence/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(f'Verified reproduction: {evidence / "report.json"}', flush=True)


if __name__ == '__main__':
    main()
