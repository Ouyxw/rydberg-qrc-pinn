"""Dedicated M-1 formal cases; no PINN training and no high-N dense matrices."""
from __future__ import annotations

import json
from pathlib import Path
import time
import traceback

from .prerequisite_verification import digest, reference_populations, save_json


def check_populations(values, slack):
    import numpy as np
    values = np.asarray(values)
    if not np.isfinite(values).all():
        raise AssertionError('Nonfinite population')
    if values.min() < -slack or values.max() > 1 + slack:
        raise AssertionError(f'Population outside physical range: {values.min()}, {values.max()}')


def max_difference(a, b):
    import numpy as np
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise AssertionError('Incompatible or nonfinite comparison arrays')
    return float(np.max(abs(a - b)))


def parameters(config, case, n):
    import numpy as np
    if case in ('resonant', 'detuned', 'interacting'):
        p = config['physics'].copy()
        if case == 'interacting':
            p.update(omega=[2., 1.3], delta=[.4, -.7], C6=3.)
        else:
            p.update(omega=[2 * np.pi], delta=[0. if case == 'resonant' else 1.7], C6=0.)
    else:
        p = config['formal']['blockade_case' if case == 'blockade' else 'standard_chain'].copy()
        p['omega'] = [p['omega']] * n
        p['delta'] = [p['delta']] * n
    return {k: p[k] for k in ('spacing', 'C6', 'omega', 'delta', 'duration', 'output_count')}


def execute_case(spec_path):
    """A fresh process runs one case, retaining progress even on failed acceptance."""
    import numpy as np
    import yaml
    from sagittarius import Atom, Register, Simulation, PulseSequence, SolverConfig
    from sagittarius.runtime import get_julia

    spec_path = Path(spec_path).resolve()
    spec = json.loads(spec_path.read_text())
    run_dir = spec_path.parent.parent
    config = yaml.safe_load((run_dir / 'config.yaml').read_text())
    if config['phase'] != 'formal' or not config['formal']['enabled']:
        raise ValueError('Formal acceptance has not been enabled')
    thresholds = config['formal']['thresholds']
    output = run_dir / 'cases' / f"{spec['label']}.json"
    if output.exists():
        raise ValueError(f'Refusing to overwrite case: {output}')
    n = spec['n_atoms']
    p = parameters(config, spec['case'], n)
    times = np.linspace(0, p['duration'], p['output_count'])
    result = {'spec': spec, 'spec_sha256': digest(spec_path),
              'config_sha256': digest(run_dir / 'config.yaml'), 'parameters': p,
              'status': 'running', 'runs': [], 'checks': {},
              'timing_note': 'SDK run includes diagnostics/build/observation/transfer; not pure integration'}
    save_json(output, result)
    try:
        init_start = time.monotonic()
        jl, _ = get_julia()
        gpu = spec['backend'] == 'CUDA'
        if gpu:
            jl.seval('using CUDA; CUDA.synchronize()')
        result['backend_initialization_s'] = time.monotonic() - init_start
        result['julia_project'] = str(jl.seval('Base.active_project()'))
        result['julia_version'] = str(jl.seval('string(VERSION)'))
        radius = spec.get('blockade_radius', 0.)

        def build(method, atol, rtol):
            start = time.monotonic()
            reg = Register([Atom(i * p['spacing'], 0., 0.) for i in range(n)], C6=p['C6'])
            cfg = SolverConfig(method=method, abstol=atol, reltol=rtol,
                               use_gpu=gpu, gpu_backend='CUDA', blockade_radius=radius,
                               saveat=times.tolist())
            sim = Simulation(reg, PulseSequence(omega=p['omega'], delta=p['delta']), cfg)
            size = sim.validate()
            psi0 = np.zeros(size, dtype=np.complex128)
            psi0[0] = 1.
            return sim, psi0, time.monotonic() - start

        def run_observables(method, atol, rtol, kind, repeat):
            sim, psi0, build_s = build(method, atol, rtol)
            if gpu:
                jl.CUDA.synchronize()
            start = time.monotonic()
            trajectory = sim.run(psi0, 0., p['duration'],
                                 observables={f'pop_{i}': i for i in range(n)})
            if gpu:
                jl.CUDA.synchronize()
            wall = time.monotonic() - start
            measured = np.array([trajectory.data[f'pop_{i}'] for i in range(n)]).T
            actual_times = np.asarray(trajectory.data['t'])
            if measured.shape != (len(times), n) or not np.allclose(actual_times, times, atol=1e-12, rtol=0):
                raise AssertionError('Output shape or time-grid mismatch')
            check_populations(measured, thresholds['population_slack'])
            effective = trajectory.diagnostics['simulation']
            assert effective['effective_method'] == method, effective
            assert effective['effective_adaptive'] is True, effective
            assert effective['use_gpu'] is gpu, effective
            artifact = run_dir / 'results' / spec['label'] / f'{kind}-{repeat}.json'
            artifact.parent.mkdir(parents=True, exist_ok=True)
            trajectory.save(str(artifact))
            row = {'kind': kind, 'repeat_index': repeat, 'wall_time_s': wall,
                   'problem_setup_s': build_s, 'method': method, 'atol': atol, 'rtol': rtol,
                   'backend_requested': spec['backend'],
                   'backend_actual': 'CUDA' if effective['use_gpu'] else 'CPU',
                   'hilbert_dimension': len(psi0), 'times': actual_times.tolist(),
                   'populations': measured.tolist(), 'population_min': float(measured.min()),
                   'population_max': float(measured.max()),
                   'artifact': str(artifact.relative_to(run_dir))}
            result['runs'].append(row)
            save_json(output, result)
            return measured

        cfg = config['formal']['solver']
        baseline = run_observables(cfg['method'], cfg['atol'], cfg['rtol'], 'cold', 0)
        for repeat in range(spec.get('warm_repeats', 0)):
            measured = run_observables(cfg['method'], cfg['atol'], cfg['rtol'], 'warm', repeat)
            error = max_difference(measured, baseline)
            result['checks'][f'warm_repeat_{repeat}_abs'] = error
            assert error <= thresholds['process_repeat_abs'], error

        if spec.get('independent_reference'):
            reference = reference_populations(n, p['omega'], p['delta'], p['C6'], p['spacing'], times)
            error = max_difference(baseline, reference)
            result['checks']['independent_reference_abs'] = error
            assert error <= thresholds['independent_reference_abs'], error

        if spec.get('tight_reference'):
            ref = config['formal']['reference_solver']
            reference = run_observables(ref['method'], ref['atol'], ref['rtol'], 'tight_reference', 0)
            error = max_difference(baseline, reference)
            result['checks']['solver_comparison_abs'] = error
            assert error <= thresholds['solver_comparison_abs'], error

        if spec.get('reference_case'):
            other = json.loads((run_dir / 'cases' / f"{spec['reference_case']}.json").read_text())
            if other['status'] != 'passed':
                raise AssertionError('Comparison reference did not pass')
            # Check the physical task and output grid, not only the array shape.
            assert other['parameters'] == p, 'Reference physical parameters differ'
            assert other['runs'][0]['times'] == times.tolist(), 'Reference time grid differs'
            error = max_difference(baseline, other['runs'][0]['populations'])
            key = spec['comparison']
            result['checks'][key] = error
            if key == 'reduced_bias_abs':
                result['reduced_recommended'] = error <= thresholds['reduced_recommendation_abs']
            else:
                assert error <= thresholds[key], error

        if spec.get('check_norm'):
            sim, psi0, _ = build(cfg['method'], cfg['atol'], cfg['rtol'])
            if gpu:
                jl.CUDA.synchronize()
            start = time.monotonic()
            raw = sim.run(psi0, 0., p['duration'], observables=None)
            if gpu:
                jl.CUDA.synchronize()
            get_norms = jl.seval('''sol -> (
                [sum(abs2, u) for u in sol.u], collect(sol.t),
                string(typeof(first(sol.u))), string(sol.retcode),
                SciMLBase.successful_retcode(sol))''')
            norms, raw_times, state_type, retcode, successful = get_norms(raw)
            norms = np.asarray(list(norms), dtype=float)
            if not bool(successful):
                raise AssertionError(f'Raw solve returned {retcode}')
            raw_times = np.asarray(list(raw_times), dtype=float)
            if not np.allclose(raw_times, times, atol=1e-12, rtol=0):
                raise AssertionError('Raw-state time grid mismatch')
            if not np.isfinite(norms).all():
                raise AssertionError('Nonfinite state norm')
            error = float(np.max(abs(norms - 1.)))
            result['checks']['norm_squared_abs'] = error
            result['raw_state_check'] = {'norm_squared': norms.tolist(), 'retcode': str(retcode),
                                         'state_type': str(state_type),
                                         'wall_time_s': time.monotonic() - start}
            assert error <= thresholds['norm_squared_abs'], error
            if gpu:
                assert 'CuArray' in str(state_type), state_type
                result['cuda_state_verified'] = True
        result['status'] = 'passed'
    except Exception:
        result.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        save_json(output, result)


def verify_rebuild(run_dir):
    """Executed by the second Python environment against its separate Julia project."""
    import importlib.metadata
    import sys
    from sagittarius.runtime import get_julia
    from .prerequisite_verification import ROOT
    run_dir = Path(run_dir).resolve()
    setup = json.loads((run_dir / 'rebuild_setup.json').read_text())
    jl, _ = get_julia()
    active = str(jl.seval('Base.active_project()'))
    packages = {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}
    original = json.loads((run_dir / 'environment_effective.json').read_text())
    for name, version in original['installed_python_packages'].items():
        assert packages.get(name) == version, (name, version, packages.get(name))
    expected_project = str(ROOT / 'artifacts/environments/m_minus1/rebuild/julia/Project.toml')
    assert active == expected_project, (active, expected_project)
    for name, expected in setup['julia_file_hashes'].items():
        assert digest(Path(expected_project).parent / name) == expected, name
    save_json(run_dir / 'rebuild_verified.json', {
        'status': 'passed', 'python_executable': sys.executable,
        'julia_project': active, 'installed_python_packages': packages,
        'julia_file_hashes': setup['julia_file_hashes'],
        'cache_note': 'Shared download/Julia depot caches; separate Python and Julia projects.'})


def rebuild_suite(run_dir):
    import shutil
    from .prerequisite_verification import ROOT, refresh_manifest, supervise
    run_dir = Path(run_dir).resolve()
    target = ROOT / 'artifacts/environments/m_minus1/rebuild/julia'
    target.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in ('Project.toml', 'Manifest.toml'):
        source = run_dir / 'environment_files/artifacts/environments/m_minus1/julia' / name
        shutil.copyfile(source, target / name)
        hashes[name] = digest(source)
    save_json(run_dir / 'rebuild_setup.json', {'julia_file_hashes': hashes})
    julia = str(Path.home() / '.juliaup/bin/julia')
    if supervise(run_dir, 'rebuild_julia_instantiate', [julia, '--startup-file=no',
                  f'--project={target}', '-e', 'using Pkg; Pkg.instantiate()'], 1800):
        return False
    # Derive the runtime bindir using the installed shim, not its parent directory.
    from .prerequisite_verification import query
    probe = query([julia, '--startup-file=no', '-e', 'print(Sys.BINDIR)'])
    save_json(run_dir / 'rebuild_julia_bindir.json', probe)
    if probe.get('returncode') != 0:
        return False
    bindir = probe['stdout'].strip()
    prefix = ['env', f'PYTHON_JULIAPKG_PROJECT={target}',
              f'PYTHON_JULIACALL_PROJECT={target}', f'PYTHON_JULIACALL_EXE={julia}',
              f'PYTHON_JULIACALL_BINDIR={bindir}',
              str(ROOT / 'artifacts/environments/m_minus1/rebuild/.venv/bin/python'),
              str(ROOT / 'experiments/m_minus1_runtime.py')]
    if supervise(run_dir, 'rebuild_verify_environment',
                  prefix + ['verify-rebuild', '--run-dir', str(run_dir)], 600):
        return False
    for label, case, n, reference in [
        ('rebuild_resonant', 'resonant', 1, 'cpu_resonant'),
        ('rebuild_chain_8', 'chain', 8, 'cpu_chain_8')]:
        spec_path = run_dir / 'specs' / f'{label}.json'
        save_json(spec_path, {'label': label, 'case': case, 'n_atoms': n, 'backend': 'CPU',
                             'reference_case': reference, 'comparison': 'process_repeat_abs',
                             'check_norm': True, 'independent_reference': n == 1})
        if supervise(run_dir, label, prefix + ['case', '--spec', str(spec_path)], 600):
            return False
    refresh_manifest(run_dir)
    return True


def summarize_formal(run_dir, csv_path):
    """Consolidate actual evidence; timeout takes precedence over partial worker output."""
    import csv
    import statistics
    import yaml
    from .prerequisite_verification import ROOT, refresh_manifest
    run_dir = Path(run_dir).resolve()
    config = yaml.safe_load((run_dir / 'config.yaml').read_text())
    metrics = json.loads((run_dir / 'metrics.json').read_text())
    commands = {row['label']: row for row in metrics['commands']}
    csv_path = Path(csv_path)
    archive = run_dir / 'prior_solver_benchmark.csv'
    if not archive.exists() and csv_path.exists():
        archive.write_bytes(csv_path.read_bytes())
    rows = list(csv.DictReader(archive.open())) if archive.exists() else []
    rows = [row for row in rows if row['run_id'] != run_dir.name]
    fields = list(rows[0]) if rows else [
        'run_id', 'phase', 'row_type', 'case_id', 'config_hash', 'n_atoms',
        'hilbert_space', 'hilbert_dimension', 'backend_requested', 'backend_actual',
        'solver', 'dtype', 'atol', 'rtol', 'dt', 'repeat_index', 'timing_scope',
        'wall_time_s', 'cpu_peak_rss_bytes', 'gpu_peak_memory_bytes',
        'population_max_abs_error', 'norm_max_abs_error', 'status', 'failure_reason', 'artifacts_ref']
    base = {'run_id': run_dir.name, 'phase': 'formal',
            'config_hash': digest(run_dir / 'config.yaml')}
    cases = {}
    for label, command in commands.items():
        rows.append({**base, 'row_type': 'command', 'case_id': label,
                     'timing_scope': 'whole subprocess incl monitoring/cleanup',
                     'wall_time_s': command['wall_time_s'],
                     'cpu_peak_rss_bytes': command['cpu_peak_rss_bytes'],
                     'gpu_peak_memory_bytes': command['gpu_device_peak_bytes'],
                     'status': command['status'], 'failure_reason': '' if command['status'] == 'success' else str(command['returncode']),
                     'artifacts_ref': str(run_dir.relative_to(ROOT) / command['log'])})
    for path in sorted((run_dir / 'cases').glob('*.json')):
        item = json.loads(path.read_text())
        spec = item['spec']
        label = spec['label']
        command_status = commands.get(label, {}).get('status')
        status = item['status'] if command_status == 'success' else command_status or 'unknown'
        warm = [r['wall_time_s'] for r in item['runs'] if r['kind'] == 'warm']
        cases[label] = {'status': status, 'n_atoms': spec['n_atoms'], 'backend': spec['backend'],
                        'checks': item['checks'], 'reduced_recommended': item.get('reduced_recommended'),
                        'norm_state_type': item.get('raw_state_check', {}).get('state_type'),
                        'warm_count': len(warm),
                        'warm_median_s': statistics.median(warm) if warm else None,
                        'warm_stdev_s': statistics.stdev(warm) if len(warm) > 1 else None,
                        'evidence': str(path.relative_to(run_dir))}
        for record in item['runs']:
            rows.append({**base, 'row_type': 'physics_formal',
                         'case_id': f"{label}:{record['kind']}", 'n_atoms': spec['n_atoms'],
                         'hilbert_space': 'reduced' if spec.get('blockade_radius', 0) else 'full',
                         'hilbert_dimension': record['hilbert_dimension'],
                         'backend_requested': spec['backend'], 'backend_actual': record['backend_actual'],
                         'solver': record['method'], 'dtype': 'complex128',
                         'atol': record['atol'], 'rtol': record['rtol'],
                         'repeat_index': record['repeat_index'], 'timing_scope': item['timing_note'],
                         'wall_time_s': record['wall_time_s'],
                         'population_max_abs_error': item['checks'].get('independent_reference_abs') if record['kind'] == 'cold' else None,
                         'norm_max_abs_error': None,
                         'status': status, 'artifacts_ref': str(run_dir.relative_to(ROOT) / record['artifact'])})
        rows.append({**base, 'row_type': 'case_outcome', 'case_id': label,
                     'n_atoms': spec['n_atoms'], 'backend_requested': spec['backend'],
                     'norm_max_abs_error': item['checks'].get('norm_squared_abs'),
                     'status': status, 'failure_reason': command_status if status != 'passed' else '',
                     'artifacts_ref': str(path.relative_to(ROOT))})
    suite = json.loads((run_dir / 'suite.json').read_text())
    for label, item in suite['cases'].items():
        if label not in cases:
            cases[label] = item
            rows.append({**base, 'row_type': 'case_outcome', 'case_id': label,
                         'status': item['status'], 'failure_reason': item.get('reason', ''),
                         'artifacts_ref': str(run_dir.relative_to(ROOT) / 'suite.json')})
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    total = metrics.get('prior_command_wall_time_s', 0) + sum(r['wall_time_s'] for r in commands.values())
    import xml.etree.ElementTree as ET
    upstream = {}
    xml_path = run_dir / 'upstream-tests-final.xml'
    unexpected = ['upstream test evidence missing']
    if xml_path.exists():
        tree = ET.parse(xml_path)
        failures = []
        unexpected = []
        for test in tree.iter('testcase'):
            failure = test.find('failure')
            error = test.find('error')
            if failure is not None or error is not None:
                detail = ''.join(test.itertext())
                known = (test.attrib.get('name') == 'test_packaging_readme_and_license_match_repository_root'
                         and 'NOTICE' in detail and 'FileNotFoundError' in detail)
                failures.append({'name': test.attrib.get('name'), 'accepted_notice_issue': known})
                if not known:
                    unexpected.append(test.attrib.get('name'))
        upstream = {'failures': failures, 'unexpected_failures': unexpected}
    core_labels = ['cpu_resonant', 'cpu_detuned', 'cpu_interacting', 'cpu_chain_4',
                   'cpu_chain_8', 'cpu_chain_8_repeat', 'rebuild_resonant', 'rebuild_chain_8']
    rebuild_path = run_dir / 'rebuild_verified.json'
    rebuilt = rebuild_path.exists() and json.loads(rebuild_path.read_text()).get('status') == 'passed'
    core_pass = rebuilt and all(cases.get(k, {}).get('status') == 'passed' for k in core_labels)
    verdict = 'passed_with_limits' if core_pass and not unexpected else 'blocked'
    summary = {'config_sha256': digest(run_dir / 'config.yaml'),
               'm_minus1_verdict': verdict, 'upstream_tests': upstream,
               'command_wall_time_s_including_calibration': total,
               'cases': cases, 'thresholds': config['formal']['thresholds'],
               'csv_sha256': digest(csv_path),
               'interpretation': 'Performance is SDK-level; no quantum advantage or M4 PDE closure claim.'}
    save_json(run_dir / 'formal_summary.json', summary)
    refresh_manifest(run_dir)


def formal_suite(run_dir):
    """Sequential and resumable orchestration; each physics case has a 600 s cap."""
    import sys
    import yaml
    from .prerequisite_verification import ROOT, refresh_manifest, supervise
    run_dir = Path(run_dir).resolve()
    config = yaml.safe_load((run_dir / 'config.yaml').read_text())
    if config['phase'] != 'formal' or not config['formal']['enabled']:
        raise ValueError('Formal configuration required')
    status_path = run_dir / 'suite.json'
    suite = json.loads(status_path.read_text()) if status_path.exists() else {
        'phase': 'formal', 'config_sha256': digest(run_dir / 'config.yaml'), 'cases': {}}
    assert suite['config_sha256'] == digest(run_dir / 'config.yaml'), 'Frozen config changed'

    def run(label, case, n, backend='CPU', **extra):
        if label in suite['cases']:
            return suite['cases'][label]['status'] == 'passed'
        spec = {'label': label, 'case': case, 'n_atoms': n, 'backend': backend, **extra}
        spec_path = run_dir / 'specs' / f'{label}.json'
        save_json(spec_path, spec)
        command = [sys.executable, str(ROOT / 'experiments/m_minus1_runtime.py'),
                   'case', '--spec', str(spec_path)]
        try:
            rc = supervise(run_dir, label, command, config['limits']['simulation_timeout_seconds'])
            case_path = run_dir / 'cases' / f'{label}.json'
            data = json.loads(case_path.read_text()) if case_path.exists() else {}
            status = 'passed' if rc == 0 and data.get('status') == 'passed' else 'failed'
            suite['cases'][label] = {'status': status, 'case': spec,
                                    'evidence': str(case_path.relative_to(run_dir))}
        except RuntimeError as exc:
            suite['cases'][label] = {'status': 'not_executed', 'case': spec, 'reason': str(exc)}
        save_json(status_path, suite)
        refresh_manifest(run_dir)
        return suite['cases'][label]['status'] == 'passed'

    def skip(label, reason):
        if label not in suite['cases']:
            suite['cases'][label] = {'status': 'not_executed', 'reason': reason}
            save_json(status_path, suite)

    small_ok = True
    for case, n in [('resonant', 1), ('detuned', 1), ('interacting', 2)]:
        if not run(f'cpu_{case}', case, n, independent_reference=True, check_norm=True):
            small_ok = False
            break
    cpu_ok = small_ok
    for n in (4, 8):
        label = f'cpu_chain_{n}'
        if cpu_ok:
            cpu_ok = run(label, 'chain', n, check_norm=True, tight_reference=True,
                         warm_repeats=config['formal']['warm_repeats'])
        else:
            skip(label, 'Earlier CPU correctness gate failed')
    if cpu_ok:
        cpu_ok = run('cpu_chain_8_repeat', 'chain', 8, check_norm=True,
                     reference_case='cpu_chain_8', comparison='process_repeat_abs')
    else:
        skip('cpu_chain_8_repeat', 'CPU chain gate failed')

    cuda_ok = cpu_ok
    for case, n, reference in [('resonant', 1, 'cpu_resonant'), ('detuned', 1, 'cpu_detuned'),
                                ('interacting', 2, 'cpu_interacting'),
                                ('chain', 4, 'cpu_chain_4'), ('chain', 8, 'cpu_chain_8')]:
        label = f'cuda_{case}_{n}'
        if cuda_ok:
            cuda_ok = run(label, case, n, backend='CUDA', check_norm=True,
                          reference_case=reference, comparison='cpu_cuda_abs',
                          warm_repeats=config['formal']['warm_repeats'] if n in (4, 8) else 0)
        else:
            skip(label, 'CPU prerequisite or earlier CUDA parity gate failed')

    if cpu_ok:
        full_ok = run('cpu_blockade_full', 'blockade', 4, check_norm=True)
        if full_ok:
            run('cpu_blockade_reduced', 'blockade', 4, check_norm=True,
                blockade_radius=1.1, reference_case='cpu_blockade_full', comparison='reduced_bias_abs')
        else:
            skip('cpu_blockade_reduced', 'Full-space reference failed')

    # Each backend has its own increasing-N ladder; never skip a failed lower N.
    for backend, ready in [('CPU', cpu_ok), ('CUDA', cuda_ok)]:
        for n in (12, 16, 20):
            label = f'{backend.lower()}_scale_{n}'
            if ready:
                extra = {}
                if backend == 'CUDA' and suite['cases'].get(f'cpu_scale_{n}', {}).get('status') == 'passed':
                    extra = {'reference_case': f'cpu_scale_{n}', 'comparison': 'cpu_cuda_abs'}
                ready = run(label, 'chain', n, backend=backend, **extra)
            else:
                skip(label, f'Earlier {backend} gate failed or resource limit reached')
    suite['status'] = 'completed_with_recorded_results'
    save_json(status_path, suite)
    refresh_manifest(run_dir)
