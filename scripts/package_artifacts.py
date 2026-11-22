"""Create and fully verify a local evidence archive; nothing is uploaded."""
import hashlib
import json
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOTS = ('artifacts/model', 'artifacts/corpus', 'artifacts/checks',
              'results/main/resnet18-cpu-json-v1', 'results/direct', 'results/pilot',
              'results/probe', 'results/reproduction')


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def main():
    # Refuse to describe uncommitted files as the archived revision.
    if subprocess.check_output(['git','status','--porcelain'],cwd=ROOT):
        raise ValueError('Commit the reviewed source changes before packaging')
    revision = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    tracked = subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
    files = {ROOT/name for name in tracked if name}
    for relative in DATA_ROOTS:
        directory = ROOT/relative
        if not directory.is_dir():
            raise FileNotFoundError(f'Required evidence is absent: {directory}')
        files.update(path for path in directory.rglob('*') if path.is_file())
    names = {path.relative_to(ROOT).as_posix():path for path in files}
    required = ['configs/frozen/resnet18-cpu-json-v1.json', 'results/analysis/resnet18-cpu-json-v1/RESULTS.md',
                'results/main/resnet18-cpu-json-v1/campaign.json',
                'results/pilot/plans/stage07-layout-v1-common-cpu3-41.json']
    if any(name not in names for name in required):
        raise ValueError('Required final artifact is missing')
    audit = json.loads((ROOT/'results/analysis/resnet18-cpu-json-v1/audit.json').read_text())
    if audit['failures'] or audit['checked_runs'] != 90:
        raise ValueError('The main-data audit did not pass')
    for source in audit['sources']:
        for filename, expected in source['sha256'].items():
            if sha(ROOT/source['source']/filename) != expected:
                raise ValueError(f'Audited evidence changed: {source["source"]}/{filename}')
    output = ROOT/'.local/final'
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')
    archive = output/f'resnet18-cpu-json-v1-{stamp}.zip'
    inventory = []
    print(f'Packaging {len(names)} files plus Git history', flush=True)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        bundle = Path(temp)/'source.bundle'
        subprocess.run(['git','bundle','create',str(bundle),'--all'],cwd=ROOT,check=True)
        subprocess.run(['git','bundle','verify',str(bundle)],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
        with ZipFile(archive,'x',compression=ZIP_DEFLATED,compresslevel=6) as zipfile:
            for name,path in sorted(names.items()):
                inventory.append(dict(path=name,bytes=path.stat().st_size,sha256=sha(path)))
                zipfile.write(path,name)
            inventory.append(dict(path='source.bundle',bytes=bundle.stat().st_size,sha256=sha(bundle)))
            zipfile.write(bundle,'source.bundle')
            manifest = dict(revision=revision,experiment='resnet18-cpu-json-v1',created_utc=stamp,
                            storage='local only; not uploaded',
                            excluded=['download caches and original images','virtual environments','Docker images',
                                      'local planning/account/environment notes','.local scratch checkouts'],files=inventory)
            zipfile.writestr('manifest.json',json.dumps(manifest,indent=2)+'\n')
    print('Verifying every archived file against SHA-256 inventory', flush=True)
    with ZipFile(archive) as zipfile:
        if zipfile.testzip() is not None:
            raise ValueError('Archive CRC check failed')
        for entry in inventory:
            with zipfile.open(entry['path']) as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest() != entry['sha256']:
                    raise ValueError(f'Archive digest mismatch: {entry["path"]}')
    digest = sha(archive)
    archive.with_suffix('.sha256').write_text(f'{digest}  {archive.name}\n',encoding='ascii')
    archive.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,sha256=digest,
                          files=len(inventory),revision=revision,verified=True),indent=2),flush=True)


if __name__ == '__main__':
    main()
