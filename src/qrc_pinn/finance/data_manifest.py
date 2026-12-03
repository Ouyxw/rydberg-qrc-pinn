"""Strict JSON, file hashes and environment provenance for reproducible runs."""
import hashlib
from importlib import metadata
import json
import platform
from pathlib import Path
import subprocess
import sys


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(text)
    temp.replace(path)


def provenance():
    root = Path(__file__).resolve().parents[3]
    def git(*args):
        try:
            return subprocess.check_output(['git', '-C', str(root), *args], text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    versions = {}
    for name in ('numpy', 'scipy', 'torch', 'deepxde', 'pandas', 'pyarrow', 'psutil'):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    source_paths = [root / 'pyproject.toml', root / 'uv.lock']
    for directory in ('src/qrc_pinn', 'experiments', 'scripts'):
        source_paths.extend(sorted((root / directory).rglob('*.py')))
    source_hashes = {str(p.relative_to(root)): digest(p) for p in source_paths if p.is_file()}
    return {'python': sys.version, 'platform': platform.platform(),
            'packages': versions, 'git_commit': git('rev-parse', 'HEAD'),
            'git_status': git('status', '--short'), 'command': sys.argv,
            'source_sha256': source_hashes}


def refresh_manifest(directory):
    directory = Path(directory)
    files = {str(p.relative_to(directory)): digest(p)
             for p in sorted(directory.rglob('*'))
             if p.is_file() and p.name != 'manifest.json' and not p.name.endswith('.tmp')}
    save_json(directory / 'manifest.json', {'algorithm': 'sha256', 'files': files})
    return files


def verify_manifest(directory):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    for name, expected in manifest['files'].items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or digest(path) != expected:
            raise ValueError(f'Manifest mismatch: {name}')
    return manifest
