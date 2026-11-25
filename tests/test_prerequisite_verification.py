"""Backend-free checks for the M-1 supervisor and independent reference."""
import json
import sys

import numpy as np
import pytest
import yaml

from qrc_pinn.benchmark import prerequisite_verification as pv


def test_single_atom_reference_matches_analytic():
    times = np.linspace(0, 1, 21)
    for delta in (0., 1.7):
        omega = 2 * np.pi
        frequency = np.hypot(omega, delta)
        expected = (omega / frequency)**2 * np.sin(frequency * times / 2)**2
        actual = pv.reference_populations(1, [omega], [delta], 0., 1., times)
        np.testing.assert_allclose(actual[:, 0], expected, atol=2e-15, rtol=0)


def test_reference_atom_order_and_no_interaction_factorization():
    times = np.linspace(0, 1, 21)
    actual = pv.reference_populations(2, [2., 0.], [0., 0.], 0., 1., times)
    np.testing.assert_allclose(actual[:, 0], np.sin(times)**2, atol=2e-15)
    np.testing.assert_allclose(actual[:, 1], 0, atol=2e-15)


def test_reference_interaction_is_not_ignored():
    times = np.linspace(0, 1, 21)
    args = (2, [2., 1.3], [.4, -.7])
    full = pv.reference_populations(*args, 3., 1., times)
    free = pv.reference_populations(*args, 0., 1., times)
    assert np.max(abs(full - free)) > 0.01
    assert np.isfinite(full).all()
    assert full.min() >= 0 and full.max() <= 1


def test_dense_reference_refuses_large_systems():
    with pytest.raises(ValueError, match='limited'):
        pv.reference_populations(20, [], [], 0., 1., [0.])


def test_formal_config_preserves_confirmed_thresholds_and_budget():
    config = yaml.safe_load((pv.ROOT / 'configs/m_minus1.yaml').read_text())
    assert config['phase'] == 'formal'
    assert config['calibration']['acceptance_thresholds'] is None
    assert config['formal']['enabled'] is True
    assert config['formal']['thresholds'] == {
        'independent_reference_abs': 1e-7, 'norm_squared_abs': 1e-7,
        'population_slack': 1e-7, 'solver_comparison_abs': 1e-6,
        'cpu_cuda_abs': 1e-6, 'process_repeat_abs': 1e-10,
        'reduced_recommendation_abs': 1e-3,
    }
    assert config['limits']['process_tree_rss_bytes'] == 8 * pv.GIB
    assert config['limits']['min_available_memory_bytes'] == 3 * pv.GIB
    assert config['limits']['total_command_seconds'] == 7200


def make_run(tmp_path):
    run = tmp_path / 'run'
    (run / 'logs').mkdir(parents=True)
    (run / 'config.yaml').write_text('phase: calibration\n')
    pv.save_json(run / 'metrics.json', {'phase': 'calibration', 'commands': []})
    return run


def test_manifest_hashes_and_json_round_trip(tmp_path):
    run = make_run(tmp_path)
    pv.save_json(run / 'data.json', {'a': None, 'b': '核验'})
    pv.refresh_manifest(run)
    manifest = json.loads((run / 'manifest.yaml').read_text())
    assert manifest['files']['data.json'] == pv.digest(run / 'data.json')
    assert 'manifest.yaml' not in manifest['files']
    with pytest.raises(ValueError):
        pv.save_json(run / 'bad.json', {'a': float('nan')})


def test_success_and_duplicate_label(tmp_path, monkeypatch):
    run = make_run(tmp_path)
    monkeypatch.setattr(pv, 'gpu_memory', lambda: None)
    monkeypatch.setattr(pv, 'memory_available', lambda: 10 * pv.GIB)
    assert pv.supervise(run, 'ok', [sys.executable, '-c', 'print(42)'], 5) == 0
    row = json.loads((run / 'metrics.json').read_text())['commands'][0]
    assert row['status'] == 'success' and row['returncode'] == 0
    assert row['gpu_device_peak_bytes'] is None
    with pytest.raises(ValueError, match='Duplicate'):
        pv.supervise(run, 'ok', [sys.executable, '-c', 'pass'], 5)


def test_timeout_is_recorded_and_child_is_reaped(tmp_path, monkeypatch):
    run = make_run(tmp_path)
    monkeypatch.setattr(pv, 'gpu_memory', lambda: None)
    monkeypatch.setattr(pv, 'memory_available', lambda: 10 * pv.GIB)
    assert pv.supervise(run, 'timeout', [sys.executable, '-c', 'import time; time.sleep(30)'], .1) == 1
    row = json.loads((run / 'metrics.json').read_text())['commands'][0]
    assert row['status'] == 'timeout' and row['returncode'] is not None


def test_failure_exit_code_is_not_success(tmp_path, monkeypatch):
    run = make_run(tmp_path)
    monkeypatch.setattr(pv, 'gpu_memory', lambda: None)
    monkeypatch.setattr(pv, 'memory_available', lambda: 10 * pv.GIB)
    assert pv.supervise(run, 'fail', [sys.executable, '-c', 'raise SystemExit(7)'], 5) == 1
    row = json.loads((run / 'metrics.json').read_text())['commands'][0]
    assert row['status'] == 'failed' and row['returncode'] == 7


def test_process_tree_includes_descendant_in_another_session(monkeypatch):
    # Exercise real /proc ancestry while keeping the child lifetime bounded.
    import subprocess
    import time
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(10)'],
                             start_new_session=True)
    try:
        time.sleep(.05)
        assert child.pid in pv.process_tree_pids(__import__('os').getpid())
    finally:
        child.kill()
        child.wait()


def test_budget_carries_over_from_calibration(tmp_path):
    run = make_run(tmp_path)
    pv.save_json(run / 'metrics.json', {
        'phase': 'formal', 'prior_command_wall_time_s': 7200., 'commands': []})
    with pytest.raises(RuntimeError, match='budget exhausted'):
        pv.supervise(run, 'over_budget', [sys.executable, '-c', 'pass'], 5)


def test_prelaunch_safety_stops_before_command(tmp_path, monkeypatch):
    run = make_run(tmp_path)
    monkeypatch.setattr(pv, 'gpu_memory', lambda: None)
    monkeypatch.setattr(pv, 'memory_available', lambda: 2 * pv.GIB)
    with pytest.raises(RuntimeError, match='RAM'):
        pv.supervise(run, 'unsafe', [sys.executable, '-c', 'pass'], 5)
