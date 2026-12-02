"""M-1 evidence collection and resource-bounded subprocess execution.

The supervisor uses only the standard library, so it can supervise dependency
installation before the project environment exists. JSON files are valid YAML
for the config/manifest envelopes. Calibration never asserts formal acceptance.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
GIB = 1024**3


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def query(command, cwd=None):
    try:
        p = subprocess.run(command, cwd=cwd, text=True, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, timeout=15)
        return {'command': command, 'returncode': p.returncode,
                'stdout': p.stdout, 'stderr': p.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'command': command, 'returncode': None, 'error': str(exc)}


def memory_available():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    return None


def process_tree_pids(root_pid):
    parents = {}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            fields = path.read_text().rsplit(')', 1)[1].split()
            parents[int(path.parent.name)] = int(fields[1])
        except (OSError, ValueError, IndexError):
            continue
    members = {root_pid}
    while True:
        children = {pid for pid, parent in parents.items() if parent in members}
        expanded = members | children
        if expanded == members:
            return members
        members = expanded


def group_rss(root_pid):
    """Sum descendant RSS, including descendants that create a new session."""
    total = 0
    for pid in process_tree_pids(root_pid):
        try:
            total += int(Path(f'/proc/{pid}/statm').read_text().split()[1]) * os.sysconf('SC_PAGE_SIZE')
        except (OSError, ValueError, IndexError):
            continue
    return total


def gpu_memory():
    result = query(['nvidia-smi', '--query-gpu=memory.used,memory.total',
                    '--format=csv,noheader,nounits'])
    if result.get('returncode') != 0:
        return None
    try:
        return [tuple(int(v.strip()) * 1024**2 for v in line.split(','))
                for line in result['stdout'].strip().splitlines()]
    except ValueError:
        return None


def stop_group(proc):
    # Only descendants/session created by this supervisor, never unrelated processes.
    descendants = process_tree_pids(proc.pid) - {proc.pid}
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            continue
        # Also clear descendants left behind after the leader exits.
        if sig == signal.SIGTERM:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            break
    for pid in descendants:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.wait()


def environment():
    return {
        'captured_at': datetime.now(timezone.utc).isoformat(),
        'platform': platform.platform(), 'python_supervisor': sys.version,
        'executable': sys.executable, 'cpu_count': os.cpu_count(),
        'affinity': sorted(os.sched_getaffinity(0)),
        'cpuinfo': Path('/proc/cpuinfo').read_text(),
        'meminfo': Path('/proc/meminfo').read_text(),
        'cgroup_memory_max': (Path('/sys/fs/cgroup/memory.max').read_text().strip()
                              if Path('/sys/fs/cgroup/memory.max').exists() else None),
        'commands': [query(c) for c in [
            ['uname', '-a'], ['uv', '--version'], ['julia', '--version'],
            ['nvidia-smi'], ['git', 'rev-parse', 'HEAD'],
            ['git', 'status', '--short'], ['df', '-B1', str(ROOT)]]],
        'upstream': {key: query(['git', '-C', '/home/oyxw/Sagittarius', *cmd])
                     for key, cmd in {'commit': ['rev-parse', 'HEAD'],
                                      'remote': ['remote', '-v'],
                                      'status': ['status', '--short']}.items()},
    }


def initialize(run_dir, phase='calibration', budget_parent=None):
    run_dir = Path(run_dir).resolve()
    if run_dir.exists():
        raise ValueError(f'Refusing to overwrite existing run: {run_dir}')
    run_dir.mkdir(parents=True)
    (run_dir / 'logs').mkdir()
    config = ROOT / 'configs/m_minus1.yaml'
    (run_dir / 'config.yaml').write_bytes(config.read_bytes())
    save_json(run_dir / 'environment.json', environment())
    prior = 0.
    if budget_parent:
        parent = Path(budget_parent).resolve()
        previous = json.loads((parent / 'metrics.json').read_text())
        prior = previous.get('prior_command_wall_time_s', 0.) + sum(
            row['wall_time_s'] for row in previous['commands'])
        save_json(run_dir / 'budget_parent.json', {
            'run_dir': str(parent), 'metrics_sha256': digest(parent / 'metrics.json'),
            'prior_command_wall_time_s': prior})
    save_json(run_dir / 'metrics.json', {'phase': phase,
              'prior_command_wall_time_s': prior, 'commands': []})
    refresh_manifest(run_dir)


def refresh_manifest(run_dir):
    run_dir = Path(run_dir)
    files = {str(p.relative_to(run_dir)): digest(p)
             for p in sorted(run_dir.rglob('*')) if p.is_file()
             and p.name != 'manifest.yaml' and not p.name.endswith('.tmp')}
    save_json(run_dir / 'manifest.yaml', {
        'schema': 'm-minus1-evidence/v1', 'run_id': run_dir.name,
        'updated_at': datetime.now(timezone.utc).isoformat(),
        'config_sha256': digest(run_dir / 'config.yaml'), 'files': files})


def supervise(run_dir, label, command, timeout, cwd=None, *,
              total_budget_seconds=7200, deadline_epoch=None, julia_project=None,
              extra_source_files=()):
    run_dir = Path(run_dir).resolve()
    metrics_path = run_dir / 'metrics.json'
    metrics = json.loads(metrics_path.read_text())
    if any(item['label'] == label for item in metrics['commands']):
        raise ValueError(f'Duplicate label: {label}')
    used = sum(row['wall_time_s'] for row in metrics['commands'])
    remaining = total_budget_seconds - metrics.get('prior_command_wall_time_s', 0.) - used
    if deadline_epoch is not None:
        remaining = min(remaining, deadline_epoch - time.time())
    if remaining <= 0:
        raise RuntimeError('Command budget exhausted (cumulative limit or absolute deadline)')
    timeout = min(timeout, remaining)
    available = memory_available()
    baseline = gpu_memory()
    if available is not None and available < 3 * GIB:
        raise RuntimeError('Insufficient available RAM before launch')
    if baseline and any(u / t >= .8 or t - u < 2 * GIB for u, t in baseline):
        raise RuntimeError('GPU memory safety threshold exceeded before launch')
    log = run_dir / 'logs' / f'{label}.log'
    source_files = [ROOT / 'pyproject.toml', ROOT / 'uv.lock',
                    ROOT / 'configs/m_minus1.yaml', Path(__file__),
                    ROOT / 'experiments/m_minus1_runtime.py',
                    ROOT / 'src/qrc_pinn/benchmark/prerequisite_cases.py']
    source_files.extend(Path(p) for p in extra_source_files)
    sources = {}
    for path in source_files:
        if path.exists():
            relative = path.relative_to(ROOT)
            snapshot = run_dir / 'source_snapshots' / label / relative
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            snapshot.write_bytes(path.read_bytes())
            sources[str(relative)] = digest(path)
    row = {'label': label, 'command': command, 'cwd': str(cwd or ROOT),
           'source_sha256': sources,
           'started_at': datetime.now(timezone.utc).isoformat(),
           'timeout_seconds': timeout, 'gpu_baseline_bytes': baseline,
           'measurement': {'tool': '/proc descendant RSS + nvidia-smi device total',
                           'interval_seconds': 1,
                           'limitations': 'RSS sums shared pages; GPU includes other workloads; sampled peaks'},
           'status': 'running'}
    env = os.environ.copy()
    env.update({'JULIA_NUM_THREADS': '2', 'JULIA_NUM_PRECOMPILE_TASKS': '2',
                'OPENBLAS_NUM_THREADS': '2', 'OMP_NUM_THREADS': '2',
                'MPLBACKEND': 'Agg', 'PYTHON_JULIACALL_HANDLE_SIGNALS': 'yes'})
    # Prevent inherited JuliaCall settings from selecting a global project.
    for name in ('PYTHON_JULIACALL_PROJECT', 'PYTHON_JULIACALL_EXE',
                 'PYTHON_JULIACALL_BINDIR', 'PYTHON_JULIAPKG_PROJECT'):
        env.pop(name, None)
    env['PYTHON_JULIAPKG_PROJECT'] = str(
        julia_project or ROOT / 'artifacts/environments/m_minus1/julia')
    env['PYTHON_JULIAPKG_EXE'] = str(Path.home() / '.juliaup/bin/julia')
    start = time.monotonic()
    peak = 0
    gpu_peak = None
    reason = None
    with log.open('w') as stream:
        stream.write(json.dumps({'command': command, 'environment_overrides': {
            k: env[k] for k in ('JULIA_NUM_THREADS', 'JULIA_NUM_PRECOMPILE_TASKS',
                               'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                               'PYTHON_JULIAPKG_PROJECT', 'PYTHON_JULIAPKG_EXE',
                               'PYTHON_JULIACALL_HANDLE_SIGNALS')}}) + '\n')
        stream.flush()
        proc = subprocess.Popen(command, cwd=cwd or ROOT, env=env,
                                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while proc.poll() is None:
                peak = max(peak, group_rss(proc.pid))
                available = memory_available()
                gpu = gpu_memory()
                if gpu:
                    gpu_peak = max(gpu_peak or 0, max(u for u, _ in gpu))
                if time.monotonic() - start >= timeout:
                    reason = 'timeout'
                elif peak >= 8 * GIB:
                    reason = 'process_tree_rss_limit'
                elif available is not None and available < 3 * GIB:
                    reason = 'system_available_memory_limit'
                elif gpu and any(u / t >= .8 or t - u < 2 * GIB for u, t in gpu):
                    reason = 'gpu_memory_limit'
                if reason:
                    stop_group(proc)
                    break
                time.sleep(1)
        except BaseException:
            reason = 'supervisor_interrupted'
            stop_group(proc)
            raise
        finally:
            stop_group(proc)
            row.update({'returncode': proc.poll(), 'wall_time_s': time.monotonic() - start,
                        'cpu_peak_rss_bytes': peak, 'gpu_device_peak_bytes': gpu_peak,
                        'status': reason or ('success' if proc.returncode == 0 else 'failed'),
                        'log': str(log.relative_to(run_dir))})
            metrics['commands'].append(row)
            save_json(metrics_path, metrics)
            refresh_manifest(run_dir)
    print(json.dumps(row, indent=2))
    return 0 if row['status'] == 'success' else 1


def reference_populations(n, omega, delta, c6, spacing, times):
    """Independent dense hbar=1 reference, atom i is bit i (small n only)."""
    import numpy as np
    if not 1 <= n <= 2:
        raise ValueError('Dense reference limited to 1/2 atoms')
    size = 2**n
    h = np.zeros((size, size), dtype=np.float64)
    occupied = np.array([[(state >> i) & 1 for i in range(n)] for state in range(size)])
    for state in range(size):
        h[state, state] = -sum(delta[i] * occupied[state, i] for i in range(n))
        for i in range(n):
            h[state ^ (1 << i), state] += omega[i] / 2
            for j in range(i + 1, n):
                h[state, state] += c6 / (spacing * (j - i))**6 * occupied[state, i] * occupied[state, j]
    eigenvalues, vectors = np.linalg.eigh(h)
    psi = (vectors @ (np.exp(-1j * np.outer(eigenvalues, times)) * vectors[0, :, None])).T
    return abs(psi)**2 @ occupied


def calibration(output):
    import importlib.metadata
    import numpy as np
    import yaml
    from sagittarius import Atom, Register, Simulation, PulseSequence, SolverConfig, version_info
    import juliapkg

    output = Path(output)
    config = yaml.safe_load((output.parent / 'config.yaml').read_text())
    physics = config['physics']
    times = np.linspace(0, physics['duration'], physics['output_count'])
    rows = []
    result = {'phase': 'calibration', 'acceptance': 'not_evaluated', 'rows': rows,
              'versions': {p: importlib.metadata.version(p) for p in
                           ['numpy', 'scipy', 'juliacall', 'juliapkg', 'sagittarius-py']},
              'python': sys.version, 'version_info': version_info()}
    save_json(output, result)
    try:
        for case in config['calibration']['cases']:
            n = 2 if case == 'interacting' else 1
            omega = physics['omega'][:n] if n == 2 else [2 * np.pi]
            delta = physics['delta'][:n] if n == 2 else [0.0 if case == 'resonant' else 1.7]
            c6 = physics['C6'] if n == 2 else 0.0
            reference = reference_populations(n, omega, delta, c6, physics['spacing'], times)
            if n == 1:
                frequency = np.hypot(omega[0], delta[0])
                analytic = (omega[0] / frequency)**2 * np.sin(frequency * times / 2)**2
                analytic_discrepancy = float(np.max(abs(reference[:, 0] - analytic)))
            else:
                analytic_discrepancy = None
            for tolerance in config['calibration']['tolerances']:
                cfg = SolverConfig(method='Tsit5', reltol=tolerance, abstol=tolerance,
                                   saveat=times.tolist())
                reg = Register([Atom(i * physics['spacing'], 0., 0.) for i in range(n)], C6=c6)
                sim = Simulation(reg, PulseSequence(omega=omega, delta=delta), cfg)
                psi0 = np.zeros(2**n, dtype=np.complex128)
                psi0[0] = 1
                start = time.monotonic()
                trajectory = sim.run(psi0, 0., physics['duration'],
                                     observables={f'pop_{i}': i for i in range(n)})
                measured = np.array([trajectory.data[f'pop_{i}'] for i in range(n)]).T
                actual_times = np.asarray(trajectory.data['t'])
                if measured.shape != reference.shape or not np.allclose(actual_times, times, atol=1e-12, rtol=0):
                    raise RuntimeError('Unexpected output shape or time grid')
                if not np.isfinite(measured).all():
                    raise RuntimeError('Nonfinite population')
                artifact = output.parent / 'results' / output.stem / f'{case}-{tolerance:g}.json'
                artifact.parent.mkdir(parents=True, exist_ok=True)
                trajectory.save(str(artifact))
                row = {'case': case, 'n_atoms': n, 'omega': omega, 'delta': delta, 'C6': c6,
                       'method': 'Tsit5', 'atol': tolerance, 'rtol': tolerance,
                       'wall_time_s': time.monotonic() - start,
                       'timing_scope': 'sim.run incl first-use compilation where applicable',
                       'population_max_abs_error': float(np.max(abs(measured - reference))),
                       'population_min': float(measured.min()), 'population_max': float(measured.max()),
                       'analytic_reference_discrepancy': analytic_discrepancy,
                       'norm_max_abs_error': None,
                       'norm_note': 'Public result retains observables/readout, not state trajectory; not measured',
                       'times': actual_times.tolist(), 'reference': reference.tolist(),
                       'measured': measured.tolist(), 'artifact': str(artifact.relative_to(output.parent)),
                       'manifest': trajectory.manifest, 'diagnostics': trajectory.diagnostics}
                rows.append(row)
                result['julia_project'] = juliapkg.project()
                result['julia_executable'] = juliapkg.executable()
                save_json(output, result)
        result['status'] = 'completed_calibration'
    except Exception:
        result.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        save_json(output, result)


def runtime_snapshot(run_dir):
    """Retain the effective Python/Julia environment without backend initialization."""
    import importlib.metadata
    import shutil
    import sagittarius
    run_dir = Path(run_dir).resolve()
    package = Path(sagittarius.__file__).parent
    info = environment()
    info['installed_python_packages'] = {
        dist.metadata['Name']: dist.version for dist in importlib.metadata.distributions()
    }
    info['sagittarius_package_path'] = str(package)
    info['sagittarius_backend_path'] = str(package / 'julia/Sagittarius.jl')
    info['source_authority_note'] = (
        'Use uv.lock VCS commit/direct_url.json, not version_info.build.source; '
        'upstream git discovery can identify the enclosing research repository.')
    paths = [ROOT / 'uv.lock', ROOT / 'pyproject.toml',
             ROOT / 'configs/m_minus1.yaml',
             ROOT / 'artifacts/environments/m_minus1/julia/Project.toml',
             ROOT / 'artifacts/environments/m_minus1/julia/Manifest.toml']
    info['reproducibility_files'] = {}
    for path in paths:
        if path.exists():
            target = run_dir / 'environment_files' / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            info['reproducibility_files'][str(path.relative_to(ROOT))] = digest(path)
    dist = importlib.metadata.distribution('sagittarius-py')
    info['sagittarius_direct_url'] = json.loads(dist.read_text('direct_url.json') or '{}')
    info['backend_source_hashes'] = {
        str(p.relative_to(package)): digest(p)
        for p in sorted((package / 'julia/Sagittarius.jl/src').rglob('*.jl'))
    }
    save_json(run_dir / 'environment_effective.json', info)
    refresh_manifest(run_dir)


def summarize(run_dir, csv_path):
    """Export command-level resources and calibration errors without mixing scopes."""
    import csv
    run_dir = Path(run_dir)
    commands = json.loads((run_dir / 'metrics.json').read_text())['commands']
    calibration_data = json.loads((run_dir / 'calibration_effective.json').read_text())
    fields = ['run_id', 'phase', 'row_type', 'case_id', 'config_hash', 'n_atoms',
              'hilbert_space', 'hilbert_dimension', 'backend_requested', 'backend_actual',
              'solver', 'dtype', 'atol', 'rtol', 'dt', 'repeat_index', 'timing_scope',
              'wall_time_s', 'cpu_peak_rss_bytes', 'gpu_peak_memory_bytes',
              'population_max_abs_error', 'norm_max_abs_error', 'status',
              'failure_reason', 'artifacts_ref']
    rows = []
    base = {'run_id': run_dir.name, 'phase': 'calibration',
            'config_hash': digest(run_dir / 'config.yaml')}
    for command in commands:
        rows.append({**base, 'row_type': 'command', 'case_id': command['label'],
                     'timing_scope': 'whole subprocess incl monitoring/cleanup',
                     'wall_time_s': command['wall_time_s'],
                     'cpu_peak_rss_bytes': command['cpu_peak_rss_bytes'],
                     'gpu_peak_memory_bytes': command['gpu_device_peak_bytes'],
                     'status': command['status'],
                     'failure_reason': '' if command['status'] == 'success' else str(command['returncode']),
                     'artifacts_ref': str(run_dir / command['log'])})
    for item in calibration_data['rows']:
        actual = 'CPU' if item['diagnostics']['simulation']['use_gpu'] is False else 'unknown'
        rows.append({**base, 'row_type': 'physics_calibration', 'case_id': item['case'],
                     'n_atoms': item['n_atoms'], 'hilbert_space': 'full',
                     'hilbert_dimension': 2**item['n_atoms'],
                     'backend_requested': 'CPU', 'backend_actual': actual,
                     'solver': item['method'], 'dtype': 'complex128',
                     'atol': item['atol'], 'rtol': item['rtol'],
                     'timing_scope': item['timing_scope'], 'wall_time_s': item['wall_time_s'],
                     'population_max_abs_error': item['population_max_abs_error'],
                     'status': 'calibrated_not_accepted',
                     'artifacts_ref': str(run_dir / item['artifact'])})
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    save_json(run_dir / 'summary.json', {
        'command_wall_time_s': sum(c['wall_time_s'] for c in commands),
        'command_count': len(commands), 'calibration_count': len(calibration_data['rows']),
        'phase_status': 'awaiting_human_confirmation_of_acceptance_thresholds',
        'csv': str(csv_path), 'csv_sha256': digest(csv_path),
        'notes': ['Command success means exit code 0, not doctor available or M-1 acceptance.',
                  'GPU memory is whole-device occupancy including other workloads.',
                  'Per-case peak memory is not measured; shared process peaks are command rows.',
                  'Norm drift has not yet been measured in dedicated calibration.']})
    refresh_manifest(run_dir)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    init = sub.add_parser('init')
    init.add_argument('--run-dir', required=True)
    init.add_argument('--phase', choices=['calibration', 'formal'], default='calibration')
    init.add_argument('--budget-parent')
    run = sub.add_parser('command')
    run.add_argument('--run-dir', required=True)
    run.add_argument('--label', required=True)
    run.add_argument('--timeout', type=float, required=True)
    run.add_argument('--cwd')
    run.add_argument('command', nargs=argparse.REMAINDER)
    snapshot = sub.add_parser('snapshot')
    snapshot.add_argument('--run-dir', required=True)
    formal_summary = sub.add_parser('summarize-formal')
    formal_summary.add_argument('--run-dir', required=True)
    formal_summary.add_argument('--csv', required=True)
    summary = sub.add_parser('summarize')
    summary.add_argument('--run-dir', required=True)
    summary.add_argument('--csv', required=True)
    rebuild = sub.add_parser('rebuild-suite')
    rebuild.add_argument('--run-dir', required=True)
    verify = sub.add_parser('verify-rebuild')
    verify.add_argument('--run-dir', required=True)
    suite = sub.add_parser('formal-suite')
    suite.add_argument('--run-dir', required=True)
    case = sub.add_parser('case')
    case.add_argument('--spec', required=True)
    worker = sub.add_parser('calibrate')
    worker.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    if args.action == 'init':
        initialize(args.run_dir, args.phase, args.budget_parent)
    elif args.action == 'command':
        command = args.command[1:] if args.command[:1] == ['--'] else args.command
        if not command:
            parser.error('command required after --')
        return supervise(args.run_dir, args.label, command, args.timeout, args.cwd)
    elif args.action == 'rebuild-suite':
        from .prerequisite_cases import rebuild_suite
        return 0 if rebuild_suite(args.run_dir) else 1
    elif args.action == 'verify-rebuild':
        from .prerequisite_cases import verify_rebuild
        verify_rebuild(args.run_dir)
    elif args.action == 'formal-suite':
        from .prerequisite_cases import formal_suite
        formal_suite(args.run_dir)
    elif args.action == 'case':
        from .prerequisite_cases import execute_case
        execute_case(args.spec)
    elif args.action == 'snapshot':
        runtime_snapshot(args.run_dir)
    elif args.action == 'summarize-formal':
        from .prerequisite_cases import summarize_formal
        summarize_formal(args.run_dir, args.csv)
    elif args.action == 'summarize':
        summarize(args.run_dir, args.csv)
    else:
        calibration(args.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
