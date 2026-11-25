"""Backend-free tests for formal M-1 case validation."""
import json
import csv

import numpy as np
import pytest
import yaml

from qrc_pinn.benchmark.prerequisite_cases import check_populations, max_difference, parameters
from qrc_pinn.benchmark.prerequisite_verification import ROOT


def test_population_checks_do_not_accept_nan_or_unphysical_values():
    check_populations([[0., 1. + 1e-8]], 1e-7)
    for values in ([[np.nan]], [[np.inf]], [[-1e-3]], [[1.001]]):
        with pytest.raises(AssertionError):
            check_populations(values, 1e-7)


def test_comparison_rejects_mismatched_or_nonfinite_arrays():
    assert max_difference([[0., 1.]], [[0., .9]]) == pytest.approx(.1)
    for a, b in [([[0.]], [[0., 0.]]), ([[np.nan]], [[0.]])]:
        with pytest.raises(AssertionError):
            max_difference(a, b)


def test_scaling_keeps_physical_task_fixed():
    config = yaml.safe_load((ROOT / 'configs/m_minus1.yaml').read_text())
    for n in (4, 8, 12, 16, 20):
        p = parameters(config, 'chain', n)
        assert p['omega'] == [2.] * n
        assert p['delta'] == [.4] * n
        assert p['C6'] == 3. and p['duration'] == 1.
        assert p['spacing'] == 1. and p['output_count'] == 21


def test_summary_preserves_timeout_and_is_idempotent(tmp_path, monkeypatch):
    from qrc_pinn.benchmark import prerequisite_verification as pv
    from qrc_pinn.benchmark.prerequisite_cases import summarize_formal
    source_config = (ROOT / 'configs/m_minus1.yaml').read_text()
    monkeypatch.setattr(pv, 'ROOT', tmp_path)
    run = tmp_path / 'runs/formal'
    run.mkdir(parents=True)
    (run / 'config.yaml').write_text(source_config)
    pv.save_json(run / 'metrics.json', {'commands': [{
        'label': 'cuda_scale_16', 'status': 'timeout', 'wall_time_s': 605.,
        'returncode': -9, 'cpu_peak_rss_bytes': 100, 'gpu_device_peak_bytes': 200,
        'log': 'logs/cuda_scale_16.log'}]})
    pv.save_json(run / 'cases/cuda_scale_16.json', {
        'spec': {'label': 'cuda_scale_16', 'n_atoms': 16, 'backend': 'CUDA'},
        'status': 'running', 'runs': [], 'checks': {}})
    pv.save_json(run / 'suite.json', {'cases': {
        'cuda_scale_16': {'status': 'failed'},
        'cuda_scale_20': {'status': 'not_executed', 'reason': 'Earlier gate failed'}}})
    output = tmp_path / 'table.csv'
    summarize_formal(run, output)
    initial = output.read_text()
    summarize_formal(run, output)
    assert output.read_text() == initial
    summary = json.loads((run / 'formal_summary.json').read_text())
    assert summary['cases']['cuda_scale_16']['status'] == 'timeout'
    assert summary['cases']['cuda_scale_20']['status'] == 'not_executed'
    records = list(csv.DictReader(output.open()))
    assert not any(r['row_type'] == 'physics_formal' for r in records)


def test_blockade_case_is_not_the_scaling_task():
    config = yaml.safe_load((ROOT / 'configs/m_minus1.yaml').read_text())
    p = parameters(config, 'blockade', 4)
    assert p['C6'] == 100. and p['duration'] == .5
    assert p['omega'] == [1.] * 4 and p['delta'] == [.3] * 4
