"""Small end-to-end tests are NOT scientific training/acceptance evidence."""
import json
import subprocess

import numpy as np
import pytest
import yaml

pytest.importorskip('torch')
pytest.importorskip('pyarrow')
from qrc_pinn.benchmark import m0_baseline as m0
from qrc_pinn.benchmark.metrics import error_metrics, magnitude_summary
from qrc_pinn.benchmark.report import summarize_runs
from qrc_pinn.finance.data_manifest import save_json


def test_smoke_run_and_separate_checkpoint_evaluation(tmp_path, m0_config):
    config_path = tmp_path / 'config.yaml'
    config_path.write_text(yaml.safe_dump(m0_config))
    run = tmp_path / 'run'
    summary = m0.run_experiment(config_path, run)
    assert summary['completed_seeds'] == [0]
    assert summary['numerical_target_status'] == 'not_assessed_smoke'
    assert summary['statistics']['grid']['price_relative_l2']['std_ddof1'] is None
    seed_run = run / 'seed_0'
    metrics = json.loads((seed_run / 'metrics.json').read_text())
    assert metrics['status'] == 'completed'
    assert metrics['reload_max_abs'] == 0
    assert metrics['evaluation']['grid']['full']['gamma']['n'] == 34  # one kink masked
    assert metrics['evaluation']['grid']['full']['residual']['n'] == 20
    assert metrics['training']['parameter_updated']
    assert metrics['provenance']['source_sha256']
    assert all((seed_run / name).exists() for name in
               ('model.pt', 'history.jsonl', 'report.md', 'predictions_grid.parquet', 'manifest.json'))
    again = m0.evaluate_checkpoint(seed_run, run / 'data', tmp_path / 'reevaluated')
    assert again['evaluation'] == metrics['evaluation']
    (seed_run / 'model.pt').write_bytes(b'corrupt checkpoint')
    with pytest.raises(ValueError, match='Manifest mismatch'):
        m0.evaluate_checkpoint(seed_run, run / 'data', tmp_path / 'corrupt_evaluation')
    with pytest.raises(FileExistsError):
        m0.run_experiment(config_path, run)


def test_formal_template_requires_prespecified_thresholds():
    with pytest.raises(ValueError, match='price_rule'):
        m0.load_config(m0.ROOT / 'configs/m0_baseline.yaml')


def test_timeout_record_is_not_discarded(tmp_path, m0_config, m0_dataset, monkeypatch):
    path = tmp_path / 'config.yaml'
    path.write_text(yaml.safe_dump(m0_config))
    original = subprocess.run
    def fail_worker(command, **kwargs):
        if '_worker' in command:
            raise subprocess.TimeoutExpired(command, 180)
        return original(command, **kwargs)
    monkeypatch.setattr(m0.subprocess, 'run', fail_worker)
    summary = m0.run_experiment(path, tmp_path / 'timeout', m0_dataset.path)
    assert summary['completed_seeds'] == []
    assert summary['failed_runs'][0]['status'] == 'timed_out'


def test_metrics_masking_and_absolute_residuals():
    metrics = error_metrics([1, 2], [1, np.nan], [True, False])
    assert metrics['n'] == 1 and metrics['rmse'] == 0
    assert magnitude_summary([-3., 3.])['mean_abs'] == 3
    assert error_metrics([0], [0])['relative_l2'] is None
    assert error_metrics([1], [1], [False])['n'] == 0
    with pytest.raises(ValueError, match='Non-finite'):
        error_metrics([1], [np.nan])


def test_summary_missing_failed_duplicates_and_mixed_protocols(tmp_path):
    # Synthetic fixtures exercise bookkeeping only, not experimental outcomes.
    a = {'purpose': 'formal', 'seed': 0, 'status': 'failed', 'error': 'fixture',
         'acceptance': {}, 'dataset_manifest_sha256': 'fixture-data',
         'protocol_sha256': 'fixture-protocol', 'implementation_sha256': 'fixture-code'}
    first, second = tmp_path / 'first', tmp_path / 'second'
    save_json(first / 'metrics.json', a)
    result = summarize_runs([first], tmp_path / 'summary', [0, 1, 2, 3, 4])
    assert result['missing_seeds'] == [1, 2, 3, 4]
    assert result['failed_runs'][0]['seed'] == 0
    assert result['numerical_target_status'] == 'incomplete'
    save_json(second / 'metrics.json', a)
    with pytest.raises(ValueError, match='Duplicate seeds'):
        summarize_runs([first, second], tmp_path / 'duplicate', [0, 1])
    a['seed'], a['purpose'] = 1, 'smoke'
    save_json(second / 'metrics.json', a)
    with pytest.raises(ValueError, match='purpose'):
        summarize_runs([first, second], tmp_path / 'mixed', [0, 1])


def test_numeric_targets_require_five_completed_formal_runs(tmp_path):
    # Pure synthetic bookkeeping fixtures; NOT results of a model experiment.
    expected = [0, 1, 2, 3, 4]
    directories = []
    for seed in expected:
        metrics = {'purpose': 'formal', 'seed': seed, 'status': 'completed',
            'dataset_manifest_sha256': 'fixture-data', 'protocol_sha256': 'fixture-protocol',
            'implementation_sha256': 'fixture-code',
            'acceptance': {'price_relative_l2': .01, 'price_rule': 'every_seed',
                           'delta_rmse_max': .02, 'smooth_gamma_rmse_max': .003},
            'evaluation': {name: {
                'full': {'price': {'relative_l2': .005}, 'delta': {'rmse': .01}},
                'smooth_gamma': {'gamma': {'rmse': .001}}} for name in ('grid', 'sobol')}}
        directory = tmp_path / f'fixture_{seed}'
        save_json(directory / 'metrics.json', metrics)
        directories.append(directory)
    partial = summarize_runs(directories[:1], tmp_path / 'partial', expected)
    assert partial['numerical_target_status'] == 'incomplete'
    full = summarize_runs(directories, tmp_path / 'complete', expected)
    assert full['numerical_target_status'] == 'numerical_targets_passed'
    assert full['scientific_acceptance'] == 'not_automatically_certified'
    assert full['statistics']['grid']['delta_rmse']['std_ddof1'] == pytest.approx(0.)


def test_preparation_failures_are_recorded(tmp_path, m0_config, m0_dataset):
    config = dict(m0_config)
    config['sampling'] = {**m0_config['sampling'], 'n_collocation': 16}
    path = tmp_path / 'mismatched.yaml'
    path.write_text(yaml.safe_dump(config))
    output = tmp_path / 'bad_preparation'
    with pytest.raises(ValueError, match='sampling differs'):
        m0.run_experiment(path, output, m0_dataset.path)
    record = json.loads((output / 'preparation.json').read_text())
    assert record['status'] == 'failed'
    assert record['resources'][0]['status'] == 'failed'
