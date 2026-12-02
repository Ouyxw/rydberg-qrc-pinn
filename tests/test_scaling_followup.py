"""Backend-free regression for approved follow-up boundaries."""
import json
import sys
import time

import numpy as np
import pytest
import yaml

from qrc_pinn.benchmark import prerequisite_verification as pv
from qrc_pinn.benchmark import scaling_followup as sf


def test_matrix_excludes_high_full_and_mcwf_and_prioritizes_high_reduced():
    plan = sf.planned_cases()
    high = [t for t in plan if t[1] >= 16]
    assert high == [('case', n, 'reduced', b) for n in (16, 20) for b in ('CPU', 'CUDA')]
    assert max(plan.index(t) for t in high) < min(i for i, t in enumerate(plan) if t[1] == 12)
    assert [t[1] for t in plan if t[0] == 'mcwf'] == [4, 8]
    assert len({sf.label_for(t) for t in plan}) == len(plan)


def test_budget_and_thresholds_frozen():
    c = yaml.safe_load(sf.CONFIG.read_text())
    assert c['campaign']['total_command_seconds'] == 43200
    assert c['campaign']['timeout_16'] == 6000
    assert c['campaign']['timeout_20'] == 12000
    assert c['campaign']['radius'] == 1.1
    assert c['formal']['solver']['atol'] == 1e-9
    assert c['campaign']['mcwf']['n_trajectories'] == 100


def test_projected_reference_analytic_and_guard():
    p = {'spacing': 1., 'C6': 0., 'omega': [2., 0.], 'delta': [0., 0.]}
    t = np.linspace(0, 1, 21)
    basis, pop = sf.projected_reference(2, 1.1, p, t)
    assert basis == [0, 1, 2]
    np.testing.assert_allclose(pop[:, 0], np.sin(t)**2, atol=2e-15)
    np.testing.assert_allclose(pop[:, 1], 0, atol=2e-15)
    with pytest.raises(ValueError):
        sf.projected_reference(16, 1.1, p, t)


def test_audit_rejects_empty_evidence(tmp_path):
    (tmp_path / 'config.yaml').write_bytes(sf.CONFIG.read_bytes())
    with pytest.raises(ValueError, match='No result'):
        sf.audit(tmp_path)


def test_suite_reentry_preserves_evidence(tmp_path):
    pv.save_json(tmp_path / 'suite.json', {'status': 'finished', 'items': ['retained']})
    with pytest.raises(ValueError, match='reentry'):
        sf.suite(tmp_path)
    assert json.loads((tmp_path / 'suite.json').read_text())['items'] == ['retained']


def test_summary_includes_mcwf_timing_and_sanity(tmp_path):
    pv.save_json(tmp_path / 'metrics.json', {'commands': [
        {'label': 'mcwf_4', 'status': 'success', 'wall_time_s': 20}]})
    pv.save_json(tmp_path / 'suite.json', {'status': 'finished'})
    pv.save_json(tmp_path / 'validation/mcwf_4.json', {
        'passed': True, 'n_atoms': 4, 'sdk_wall_time_s': 6, 'basis_size': 8,
        'sanity': {'ok': True}})
    sf.summarize(tmp_path)
    row = json.loads((tmp_path / 'summary.json').read_text())['commands'][0]
    assert row['evolution'] == 'MCWF' and row['sdk_wall_time_s'] == 6
    assert row['wall_time_s'] == 20 and row['case_status'] == 'passed'


def test_deadline_prevents_launch(tmp_path):
    pv.save_json(tmp_path / 'metrics.json', {'commands': []})
    with pytest.raises(RuntimeError, match='budget exhausted'):
        pv.supervise(tmp_path, 'late', [sys.executable, '-c', 'pass'], 6000,
                     total_budget_seconds=43200, deadline_epoch=time.time()-1)


def test_isolated_project_and_deadline_clamp(tmp_path, monkeypatch):
    (tmp_path / 'logs').mkdir()
    (tmp_path / 'config.yaml').write_text('{}')
    pv.save_json(tmp_path / 'metrics.json', {'commands': [], 'prior_command_wall_time_s': 7201})
    monkeypatch.setattr(pv, 'gpu_memory', lambda: None)
    monkeypatch.setattr(pv, 'memory_available', lambda: 10*pv.GIB)
    project = tmp_path / 'isolated_julia'
    assert pv.supervise(tmp_path, 'ok', [sys.executable, '-c',
        f'import os; assert os.environ["PYTHON_JULIAPKG_PROJECT"] == {str(project)!r}'],
        6000, total_budget_seconds=43200, deadline_epoch=time.time()+10,
        julia_project=project) == 0
    row = json.loads((tmp_path / 'metrics.json').read_text())['commands'][0]
    assert 0 < row['timeout_seconds'] <= 10
