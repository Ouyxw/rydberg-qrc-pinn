"""Approved 12-hour Sagittarius 1.0.12 reduced-space follow-up.

Full/reduced truncation bias, projected-model numerical error, and MCWF
sampling error are deliberately separate measurements.
"""
from __future__ import annotations
import argparse
import csv
from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

from .prerequisite_verification import (ROOT, save_json, digest, environment,
                                       supervise, refresh_manifest)

CONFIG = ROOT / 'configs/m_minus1_v1_0_12_scaling.yaml'
ENTRY = ROOT / 'experiments/m_minus1_v1_0_12_scaling.py'
ENV = ROOT / 'artifacts/environments/m_minus1_v1_0_12'


def load_config(run):
    import yaml
    return yaml.safe_load((Path(run) / 'config.yaml').read_text())


def deadline(config):
    return datetime.fromisoformat(config['campaign']['deadline']).timestamp() - config['campaign']['reserve_seconds']


def init_run(run):
    run = Path(run).resolve()
    run.mkdir(parents=True, exist_ok=False)
    (run / 'logs').mkdir()
    shutil.copy2(CONFIG, run / 'config.yaml')
    save_json(run / 'metrics.json', {'phase': 'v1.0.12-followup', 'commands': [],
                                    'prior_command_wall_time_s': 0})
    save_json(run / 'environment.json', environment())
    save_json(run / 'suite.json', {'status': 'initialized', 'items': []})
    refresh_manifest(run)


def run_command(run, label, command, timeout):
    c = load_config(run)
    return supervise(run, label, [str(x) for x in command], timeout,
                     total_budget_seconds=c['campaign']['total_command_seconds'],
                     deadline_epoch=deadline(c), julia_project=ENV / 'julia',
                     extra_source_files=[CONFIG, ENTRY, Path(__file__)])


def setup(run, retry=False):
    c = load_config(run)
    ENV.mkdir(parents=True, exist_ok=retry)
    py = ENV / '.venv/bin/python'
    commands = [
        ('setup_venv', ['uv', 'venv', '--python', '3.12', ENV / '.venv']),
        ('setup_install', ['uv', 'pip', 'install', '--python', py,
         f"sagittarius-py @ git+{c['upstream']['url']}@{c['upstream']['commit']}#subdirectory=sagittarius_py",
         'numpy==2.5.5', 'scipy==1.18.1', 'PyYAML>=6', 'pulp>=3.3.0,<4', 'pytest']),
        ('setup_cuda', [ENV / '.venv/bin/sagittarius', 'backend', 'install', 'cuda', '--initialize-backend']),
        ('environment_effective', [py, ENTRY, 'worker', '--run-dir', run, '--kind', 'environment']),
    ]
    for label, cmd in commands:
        prior = json.loads((run / 'metrics.json').read_text())['commands']
        attempts = [r for r in prior if r['label'] == label or r['label'].startswith(label + '_retry')]
        if retry and any(r['status'] == 'success' for r in attempts):
            continue
        if attempts:
            if not retry:
                raise RuntimeError(f'Existing attempt: {label}; explicit setup-retry required')
            label += f'_retry{len(attempts)}'
        if run_command(run, label, cmd, c['campaign']['setup_timeout']):
            raise RuntimeError(f'Setup failed: {label}; inspect log; no automatic retry')
    (run / 'environment_files').mkdir(exist_ok=True)
    for name in ('Project.toml', 'Manifest.toml'):
        shutil.copy2(ENV / 'julia' / name, run / 'environment_files' / name)
    run_command(run, 'python_freeze', ['uv', 'pip', 'freeze', '--python', py], 60)
    refresh_manifest(run)


def environment_worker(run):
    from sagittarius import doctor
    from sagittarius.runtime import get_julia
    dist = importlib.metadata.distribution('sagittarius-py')
    direct = json.loads(dist.read_text('direct_url.json'))
    c = load_config(run)
    assert dist.version == '1.0.12', dist.version
    assert direct['vcs_info']['commit_id'] == c['upstream']['commit'], direct
    jl, _ = get_julia()
    # Match upstream CLI's representation of Julia proxy objects; numerical
    # arrays and acceptance checks elsewhere remain strict JSON, not strings.
    cuda = json.loads(json.dumps(doctor(backend='CUDA', initialize_backend=True), default=str))
    save_json(run / 'environment_effective.json', {
        'version': dist.version, 'direct_url': direct,
        'python': sys.version, 'julia_version': str(jl.seval('string(VERSION)')),
        'julia_project': str(jl.seval('Base.active_project()')), 'cuda_doctor': cuda,
        'packages': {d.metadata['Name']: d.version for d in importlib.metadata.distributions()},
    })
    # Subsequent raw-state CUDA cases, not doctor flags alone, establish execution.


def projected_reference(n, radius, p, times):
    """Independent bit construction and spectral evolution, bounded to N<=8.

    Unlike upstream helper this reference is compared to actual SDK output.
    It is a reference to P*H*P, NOT to the untruncated physical evolution.
    """
    import numpy as np
    if not 1 <= n <= 8:
        raise ValueError('Projected dense reference restricted to 1..8 atoms')
    basis = [s for s in range(1 << n) if all(
        not ((s >> i) & 1 and (s >> j) & 1)
        for i in range(n) for j in range(i + 1, n)
        if (j - i) * p['spacing'] < radius)]
    index = {s: k for k, s in enumerate(basis)}
    h = np.zeros((len(basis), len(basis)), dtype=np.complex128)
    occ = np.array([[(s >> i) & 1 for i in range(n)] for s in basis])
    for k, s in enumerate(basis):
        h[k, k] = -sum(p['delta'][i] * occ[k, i] for i in range(n)) + sum(
            p['C6'] / ((j-i)*p['spacing'])**6 * occ[k, i]*occ[k, j]
            for i in range(n) for j in range(i+1, n))
        for i in range(n):
            target = index.get(s ^ (1 << i))
            if target is not None:
                h[target, k] = p['omega'][i] / 2
    energies, vectors = np.linalg.eigh(h)
    psi0 = np.zeros(len(basis), dtype=complex)
    psi0[index[0]] = 1
    states = (vectors @ (np.exp(-1j * np.outer(energies, times)) * (vectors.conj().T @ psi0)[:, None])).T
    return basis, abs(states)**2 @ occ


def validate_projected(run, n):
    import numpy as np
    from sagittarius import Register, PulseSequence, dense_vs_reduced_validation
    from .prerequisite_cases import parameters, max_difference
    c = load_config(run)
    p = parameters(c, 'chain', n)
    radius = c['campaign']['radius']
    times = np.linspace(0, p['duration'], p['output_count'])
    upstream = dense_vs_reduced_validation(
        Register.chain(n, spacing=p['spacing'], C6=p['C6']),
        PulseSequence(omega=p['omega'], delta=p['delta']),
        blockade_radius=radius, duration=p['duration'])
    basis, reference = projected_reference(n, radius, p, times)
    reduced = json.loads((run / 'cases' / f'cpu_reduced_{n}.json').read_text())
    full = json.loads((run / 'cases' / f'cpu_full_{n}.json').read_text())
    assert reduced['status'] == full['status'] == 'passed'
    error = max_difference(reference, reduced['runs'][0]['populations'])
    bias = max_difference(full['runs'][0]['populations'], reduced['runs'][0]['populations'])
    passed = bool(upstream['ok'] and basis == upstream['basis'] and
                  len(basis) == reduced['runs'][0]['hilbert_dimension'] and
                  error <= c['formal']['thresholds']['independent_reference_abs'])
    save_json(run / 'validation' / f'projected_{n}.json', {
        'passed': passed, 'upstream_helper': upstream,
        'sdk_projected_reference_abs': error,
        'full_reduced_physical_bias_abs': bias,
        'bias_below_old_recommendation_threshold': bias <= c['formal']['thresholds']['reduced_recommendation_abs'],
        'reference_populations': reference.tolist(),
        'scope': 'Projected-model correctness; physical truncation bias is separate, not an acceptance failure.',
    })
    assert passed, 'Projected model validation failed'


def mcwf_worker(run, n):
    import numpy as np
    from sagittarius import Register, PulseSequence, Simulation, SolverConfig, open_system_sanity_checks
    from .prerequisite_cases import check_populations, parameters
    c = load_config(run)
    p = parameters(c, 'chain', n)
    mc = c['campaign']['mcwf']
    times = np.linspace(0, p['duration'], p['output_count'])
    cfg = SolverConfig(method='Tsit5', abstol=1e-9, reltol=1e-9,
                       blockade_radius=c['campaign']['radius'], saveat=times.tolist(),
                       use_mc=True, use_gpu=False, **mc)
    reg = Register.chain(n, spacing=p['spacing'], C6=p['C6'])
    sequence = PulseSequence(omega=p['omega'], delta=p['delta'])
    sim = Simulation(reg, sequence, cfg)
    dim = sim.validate()
    psi0 = np.zeros(dim, dtype=complex)
    psi0[0] = 1
    obs = {f'pop_{i}': i for i in range(n)}
    start = time.monotonic()
    result = sim.run(psi0, 0., p['duration'], observables=obs)
    elapsed = time.monotonic() - start
    values = np.array([result.data[name] for name in obs]).T
    assert values.shape == (len(times), n)
    assert np.allclose(result.data['t'], times, atol=1e-12, rtol=0)
    check_populations(values, c['formal']['thresholds']['population_slack'])
    target = run / 'results' / f'mcwf_{n}.json'
    target.parent.mkdir(exist_ok=True)
    result.save(str(target))
    # SDK default criteria frozen in config; this is a sanity screen, not convergence.
    sanity = open_system_sanity_checks(reg, sequence, config=cfg, psi0=psi0,
             t_end=p['duration'], observables=obs, n_trajectories=mc['n_trajectories'],
             **c['campaign']['mcwf_sanity'])
    save_json(run / 'validation' / f'mcwf_{n}.json', {
        'passed': bool(sanity['ok']), 'sdk_wall_time_s': elapsed,
        'n_atoms': n, 'basis_size': dim, 'settings': mc, 'sanity': sanity,
        'scope': 'Single seed, 100 trajectories; not stochastic convergence or performance stability.',
    })
    assert sanity['ok'], sanity


def planned_cases():
    """Small correctness gates, then high-N priorities, then optional work."""
    tasks = [('case', n, 'full', backend) for n in (1, 2) for backend in ('CPU', 'CUDA')]
    for n in (4, 8):
        for mode in ('full', 'reduced'):
            for backend in ('CPU', 'CUDA'):
                tasks.append(('case', n, mode, backend))
        tasks.append(('projected', n, None, None))
    for n in (16, 20, 12):
        modes = ('reduced',) if n >= 16 else ('full', 'reduced')
        for mode in modes:
            for backend in ('CPU', 'CUDA'):
                tasks.append(('case', n, mode, backend))
    for n in (4, 8):
        tasks.append(('mcwf', n, None, None))
    return tasks


def label_for(task):
    kind, n, mode, backend = task
    return f'{backend.lower()}_{mode}_{n}' if kind == 'case' else f'{kind}_{n}'


def suite(run):
    if json.loads((run / 'suite.json').read_text())['status'] != 'initialized':
        raise ValueError('Refusing suite reentry; preserve existing evidence and use a new approved run')
    c = load_config(run)
    py = ENV / '.venv/bin/python'
    plan = planned_cases()
    state = {'status': 'running', 'items': [], 'plan': [label_for(t) for t in plan]}
    save_json(run / 'suite.json', state)
    paused = None
    for task in plan:
        kind, n, mode, backend = task
        label = label_for(task)
        if paused or time.time() >= deadline(c):
            state['items'].append({'label': label, 'status': 'not_run', 'reason': paused or 'overall_deadline'})
            save_json(run / 'suite.json', state)
            continue
        timeout = c['campaign'].get(f'timeout_{n}', c['campaign']['timeout_small'])
        cmd = [py, ENTRY, 'worker', '--run-dir', run, '--kind', kind, '--n', str(n)]
        if kind == 'case':
            spec = {'label': label, 'case': 'chain', 'n_atoms': n, 'backend': backend,
                    'blockade_radius': c['campaign']['radius'] if mode == 'reduced' else 0.,
                    'check_norm': n <= 8, 'warm_repeats': 0,
                    'independent_reference': n <= 2}
            if backend == 'CUDA':
                reference = run / 'cases' / f'cpu_{mode}_{n}.json'
                if reference.exists() and json.loads(reference.read_text())['status'] == 'passed':
                    spec.update(reference_case=f'cpu_{mode}_{n}', comparison='cpu_cuda_abs')
            spec_path = run / 'specs' / f'{label}.json'
            save_json(spec_path, spec)
            cmd += ['--spec', spec_path]
        try:
            rc = run_command(run, label, cmd, timeout)
            metric = json.loads((run / 'metrics.json').read_text())['commands'][-1]
            state['items'].append({'label': label, 'status': metric['status']})
            if rc and (metric['status'] != 'timeout' or n <= 8):
                paused = f'Gate/failure requires inspection: {label} ({metric["status"]})'
        except Exception:
            paused = traceback.format_exc()
            state['items'].append({'label': label, 'status': 'not_started', 'reason': paused})
        save_json(run / 'suite.json', state)
        summarize(run)
    state['status'] = 'paused' if paused else 'finished'
    state['pause_reason'] = paused
    save_json(run / 'suite.json', state)
    summarize(run)
    refresh_manifest(run)


def summarize(run):
    metrics = json.loads((run / 'metrics.json').read_text())
    rows = []
    for m in metrics['commands']:
        row = {k: m.get(k) for k in ('label', 'status', 'wall_time_s', 'cpu_peak_rss_bytes', 'gpu_device_peak_bytes', 'timeout_seconds')}
        case = run / 'cases' / f'{m["label"]}.json'
        if case.exists():
            data = json.loads(case.read_text())
            row['case_status'] = data['status']
            row.update(n_atoms=data['spec']['n_atoms'], backend=data['spec']['backend'],
                       basis_mode='reduced' if data['spec']['blockade_radius'] else 'full',
                       evolution='Schrodinger')
            row['checks'] = json.dumps(data['checks'], sort_keys=True)
            if data['runs']:
                row['sdk_wall_time_s'] = data['runs'][0]['wall_time_s']
                row['basis_size'] = data['runs'][0]['hilbert_dimension']
        validation = run / 'validation' / f'{m["label"]}.json'
        if validation.exists():
            data = json.loads(validation.read_text())
            row['case_status'] = 'passed' if data['passed'] else 'failed'
            if m['label'].startswith('mcwf_'):
                row.update(n_atoms=data['n_atoms'], backend='CPU', basis_mode='reduced',
                           evolution='MCWF', sdk_wall_time_s=data['sdk_wall_time_s'],
                           basis_size=data['basis_size'], checks=json.dumps(data['sanity'], sort_keys=True))
            else:
                row['checks'] = json.dumps({k: v for k, v in data.items()
                    if k not in ('reference_populations', 'upstream_helper')}, sort_keys=True)
        rows.append(row)
    fields = ['label', 'status', 'case_status', 'n_atoms', 'backend', 'basis_mode', 'evolution',
              'wall_time_s', 'sdk_wall_time_s', 'basis_size',
              'cpu_peak_rss_bytes', 'gpu_device_peak_bytes', 'timeout_seconds', 'checks']
    with (run / 'scaling.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    save_json(run / 'summary.json', {'commands': rows, 'command_wall_time_s': sum(r['wall_time_s'] for r in rows),
                                    'suite': json.loads((run / 'suite.json').read_text())})


def audit(run):
    """Backend-free artifact audit; does not rerun or replace the observations."""
    c = load_config(run)
    rows = []
    for path in sorted((run / 'results').rglob('*.json')):
        d = json.loads(path.read_text())
        m = d['manifest']
        s, sim = m['solver'], d['diagnostics']['simulation']
        n = m['register']['atom_count']
        radius = s['blockade_radius']
        assert radius in (0., c['campaign']['radius'])
        assert n < 16 or (radius > 0 and not s['use_mc'])
        # Number of independent sets of a nearest-neighbor chain = F_(N+2).
        a, b = 1, 2
        for _ in range(n):
            a, b = b, a+b
        expected_size = a if radius > 0 else 2**n
        assert m['initial_state']['basis_size'] == sim['basis_size'] == expected_size
        assert s['effective_method'] == 'Tsit5' and s['effective_adaptive'] is True
        assert s['reltol'] == s['abstol'] == 1e-9
        assert len(s['effective_saveat']) == 21 and s['effective_saveat'] == s['saveat']
        assert s['use_gpu'] == sim['use_gpu']
        if s['use_mc']:
            assert n in (4, 8) and not s['use_gpu']
            assert s['gamma'] == c['campaign']['mcwf']['gamma'] and s['gamma_phi'] == 0
            assert m['random']['effective_seed'] == 42 and m['random']['n_trajectories'] == 100
        else:
            assert s['gamma'] == s['gamma_phi'] == 0
        rows.append({'artifact': str(path.relative_to(run)), 'sha256': digest(path),
                     'n_atoms': n, 'basis_size': expected_size, 'passed': True})
    if not rows:
        raise ValueError('No result artifacts to audit')
    biases = {}
    for n in (4, 8, 12):
        paths = [run / 'cases' / f'cpu_{mode}_{n}.json' for mode in ('full', 'reduced')]
        if all(p.exists() for p in paths):
            cases = [json.loads(p.read_text()) for p in paths]
            if all(d['status'] == 'passed' for d in cases):
                from .prerequisite_cases import max_difference
                biases[str(n)] = max_difference(*(d['runs'][0]['populations'] for d in cases))
    save_json(run / 'artifact_audit.json', {'passed': True, 'artifacts': rows,
              'full_reduced_physical_bias_abs': biases,
              'scope': 'Persisted effective configuration/basis audit, not additional numerical solves'})
    refresh_manifest(run)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['init', 'setup', 'setup-retry', 'suite', 'worker', 'summarize', 'audit', 'all'])
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--kind', choices=['case', 'projected', 'mcwf', 'environment'])
    parser.add_argument('--n', type=int)
    parser.add_argument('--spec', type=Path)
    args = parser.parse_args(argv)
    run = args.run_dir.resolve()
    if args.action in ('init', 'all'):
        init_run(run)
    if args.action in ('setup', 'all'):
        setup(run)
    if args.action == 'setup-retry':
        setup(run, retry=True)
    if args.action in ('suite', 'all'):
        suite(run)
    if args.action == 'summarize':
        summarize(run)
    if args.action == 'audit':
        audit(run)
    if args.action == 'worker':
        if args.kind == 'environment':
            environment_worker(run)
        elif args.kind == 'case':
            from .prerequisite_cases import execute_case
            execute_case(args.spec)
        elif args.kind == 'projected':
            validate_projected(run, args.n)
        elif args.kind == 'mcwf':
            mcwf_worker(run, args.n)
    return 0
