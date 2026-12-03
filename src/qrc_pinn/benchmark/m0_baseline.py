"""M0 orchestration: frozen data, bounded worker processes and honest reports."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import yaml

from qrc_pinn.finance.black_scholes import BSParameters, payoff, upper_boundary
from qrc_pinn.finance.data_manifest import digest, provenance, refresh_manifest, save_json, verify_manifest
from qrc_pinn.finance.datasets import coordinates, load_dataset
from qrc_pinn.finance.synthetic_generator import generate_dataset
from .metrics import error_metrics, evaluate_fields
from .profiler import StageProfiler
from .report import summarize_runs, write_run_report

ROOT = Path(__file__).resolve().parents[3]


def load_config(path):
    config = yaml.safe_load(Path(path).read_text())
    if not isinstance(config, dict) or config.get('purpose') not in ('smoke', 'formal'):
        raise ValueError('Configuration must declare purpose: smoke or formal')
    BSParameters(**config['finance'])
    model, t, e = (config[k] for k in ('model', 'training', 'evaluation'))
    if model['dtype'] not in ('float64', 'float32'):
        raise ValueError('Unsupported dtype')
    if not model['hidden_layers'] or any(isinstance(n, bool) or not isinstance(n, int) or n <= 0 for n in model['hidden_layers']):
        raise ValueError('Invalid hidden layers')
    for k in ('adam_steps', 'lbfgs_max_iter', 'lbfgs_max_eval', 'lbfgs_history_size', 'threads'):
        if isinstance(t[k], bool) or not isinstance(t[k], int) or t[k] < 1:
            raise ValueError(f'{k} must be a positive integer')
    for k in ('adam_lr', 'timeout_seconds', 'lbfgs_tolerance_grad', 'lbfgs_tolerance_change'):
        if not np.isfinite(t[k]) or t[k] <= 0:
            raise ValueError(f'{k} must be positive and finite')
    if set(t['weights']) != {'pde', 'initial', 'boundary'} or any(not np.isfinite(v) or v <= 0 for v in t['weights'].values()):
        raise ValueError('Invalid physical loss weights')
    if not t['seeds'] or len(set(t['seeds'])) != len(t['seeds']) or any(not isinstance(s, int) or s < 0 for s in t['seeds']):
        raise ValueError('Training seeds must be unique nonnegative integers')
    if not isinstance(e['batch_size'], int) or e['batch_size'] < 1:
        raise ValueError('Invalid evaluation batch size')
    for k in ('price_slack', 'delta_slack', 'gamma_slack'):
        if not np.isfinite(e[k]) or e[k] < 0:
            raise ValueError('Diagnostic tolerances must be nonnegative')
    p = BSParameters(**config['finance'])
    lo, hi = e['near_strike']
    smooth = e['smooth_gamma']
    if not (0 <= lo < hi <= p.s_max and 0 < e['near_expiry'] <= p.T):
        raise ValueError('Invalid near-strike/expiry evaluation window')
    if not (0 <= smooth['s_min'] < smooth['s_max'] <= p.s_max and 0 < smooth['tau_min'] <= p.T):
        raise ValueError('Invalid smooth-Gamma evaluation window')
    a = config['acceptance']
    if config['purpose'] == 'formal':
        if a.get('price_rule') not in ('every_seed', 'mean'):
            raise ValueError('Before formal runs, set acceptance.price_rule: every_seed or mean')
        for k in ('price_relative_l2', 'delta_rmse_max', 'smooth_gamma_rmse_max'):
            if a.get(k) is None or not np.isfinite(a[k]) or a[k] <= 0:
                raise ValueError(f'Before formal runs, confirm positive acceptance.{k}')
    return config


def protocol_digest(config):
    protocol = json.loads(json.dumps(config))
    # Seed is the deliberate repeated-trial difference; everything else is fixed.
    protocol['training'].pop('seeds')
    return hashlib.sha256(json.dumps(protocol, sort_keys=True, allow_nan=False).encode()).hexdigest()


def base_record(config, bundle, seed):
    implementation = provenance()
    implementation_id = hashlib.sha256(json.dumps(
        {k: implementation[k] for k in ('source_sha256', 'packages')}, sort_keys=True).encode()).hexdigest()
    return {'schema_version': 1, 'purpose': config['purpose'], 'seed': seed,
            'implementation_sha256': implementation_id,
            'status': 'pending', 'acceptance': config['acceptance'],
            'dataset_path': str(bundle.path),
            'dataset_manifest_sha256': digest(bundle.path / 'manifest.json'),
            'protocol_sha256': protocol_digest(config),
            'scientific_acceptance': 'not_assessed_smoke' if config['purpose'] == 'smoke' else 'requires_full_review'}


def _condition_evaluation(net, bundle, evaluation, run_dir):
    from qrc_pinn.classical.mlp_pinn import predict_fields
    import pandas as pd
    rows = []
    # Independent edge and expiry coordinates from the locked grid, not D0.
    grid = bundle.tables['reference_grid']
    p = bundle.params
    masks = {'expiry': grid.tau == 0, 'lower': grid.s == 0, 'upper': grid.s == p.s_max}
    for name, mask in masks.items():
        f = grid.loc[mask].copy()
        fields = predict_fields(net, coordinates(f), p, evaluation['batch_size'])
        target = (payoff(f.s.to_numpy()) if name == 'expiry' else
                  np.zeros(len(f)) if name == 'lower' else upper_boundary(f.tau.to_numpy(), p))
        row = {'condition': name, 'target_error_u': error_metrics(fields['u'], target),
               'analytic_error_u': error_metrics(fields['u'], f.u.to_numpy())}
        if name == 'upper':
            row['truncation_target_vs_analytic_u'] = error_metrics(target, f.u.to_numpy())
        f['pred_u'] = fields['u']
        f['condition_target_u'] = target
        f['condition_type'] = name
        rows.append((row, f))
    pd.concat([f for _, f in rows], ignore_index=True).to_parquet(run_dir / 'conditions.parquet', index=False)
    return {row['condition']: row for row, _ in rows}


def evaluate_model(net, bundle, evaluation, run_dir):
    from qrc_pinn.classical.mlp_pinn import predict_fields
    metrics = {}
    for name in ('grid', 'sobol'):
        frame = bundle.tables['reference_' + name]
        pred = predict_fields(net, coordinates(frame), bundle.params, evaluation['batch_size'])
        metrics[name] = evaluate_fields(frame, pred, bundle.params, evaluation)
        detail = frame.copy()
        for key, value in pred.items():
            detail['pred_' + key] = value
        detail['pred_price'] = bundle.params.K * pred['u']
        detail['residual_valid'] = (detail.s > 0) & (detail.s < bundle.params.s_max) & (detail.tau > 0)
        detail.to_parquet(run_dir / f'predictions_{name}.parquet', index=False)
    metrics['conditions'] = _condition_evaluation(net, bundle, evaluation, run_dir)
    return metrics


def run_worker(config_path, dataset_path, run_dir, seed):
    """Called inside a dedicated process; parent imposes the wall-time limit."""
    import torch
    from qrc_pinn.classical.mlp_pinn import (build_model, input_derivatives, load_model,
                                            save_model, train)
    started = time.perf_counter()
    run_dir = Path(run_dir)
    config = load_config(config_path)
    bundle = load_dataset(dataset_path)
    if bundle.params != BSParameters(**config['finance']) or bundle.metadata['purpose'] != config['purpose']:
        raise ValueError('Dataset/config problem or purpose mismatch')
    record = base_record(config, bundle, seed)
    record['provenance'] = provenance()
    profiler = StageProfiler(config['model']['device'])
    try:
        with profiler.stage('model_initialization'):
            net = build_model(config['model'], seed, config['training']['threads'])
            record['parameter_count'] = sum(p.numel() for p in net.parameters())
        with profiler.stage('training'):
            result = train(net, bundle, config['training'], run_dir / 'history.jsonl')
            record['training'] = {k: v for k, v in result.items() if k != 'optimizer'}
        if not result['parameter_updated'] or result['adam_evaluations'] < 1 or result['lbfgs_closure_evaluations'] < 1:
            raise RuntimeError('Optimizer stages did not execute or parameters did not update')
        with profiler.stage('checkpoint_save_reload'):
            save_model(run_dir / 'model.pt', net, config['model'], bundle.params, seed, result)
            restored, _ = load_model(run_dir / 'model.pt')
            parameter = next(net.parameters())
            check = torch.as_tensor([[1., .5], [.7, .2]], dtype=parameter.dtype, device=parameter.device)
            with torch.no_grad():
                before, after = net(check), restored(check)
            tolerance = 1e-10 if config['model']['dtype'] == 'float64' else 1e-6
            torch.testing.assert_close(before, after, atol=tolerance, rtol=tolerance)
            record['reload_max_abs'] = float((before - after).abs().max())
            net = restored
        # Separate single-query measurements; include first-call overhead, no speed claim.
        with profiler.stage('single_price_inference'):
            with torch.no_grad():
                net(check[:1])
        with profiler.stage('single_greeks_inference'):
            input_derivatives(net, check[:1])
        with profiler.stage('independent_evaluation'):
            record['evaluation'] = evaluate_model(net, bundle, config['evaluation'], run_dir)
        record['status'] = 'completed'
    except Exception as exc:
        record['status'] = 'failed'
        record['error'] = f'{type(exc).__name__}: {exc}'
        (run_dir / 'traceback.txt').write_text(traceback.format_exc())
    finally:
        record['resources'] = profiler.records
        record['worker_seconds'] = time.perf_counter() - started
        save_json(run_dir / 'metrics.json', record)
        write_run_report(run_dir, record)
        refresh_manifest(run_dir)
    return record['status'] == 'completed'


def run_experiment(config_path, output, dataset_path=None, seeds=None):
    config = load_config(config_path)
    seeds = config['training']['seeds'] if seeds is None else seeds
    if not seeds or len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds):
        raise ValueError('Requested seeds must be unique and nonnegative')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    config_file = output / 'config.yaml'
    config_file.write_text(yaml.safe_dump(config, sort_keys=False))
    prep = StageProfiler()
    try:
        with prep.stage('data_generation' if dataset_path is None else 'data_loading_verification'):
            bundle = (generate_dataset(output / 'data', config['finance'], config['sampling'], config['purpose'])
                      if dataset_path is None else load_dataset(dataset_path))
            if bundle.params != BSParameters(**config['finance']) or bundle.metadata['purpose'] != config['purpose']:
                raise ValueError('Dataset/config problem or purpose mismatch')
            if bundle.metadata['sampling'] != config['sampling']:
                raise ValueError('Frozen dataset sampling differs from configuration')
    except Exception as exc:
        save_json(output / 'preparation.json', {'status': 'failed', 'resources': prep.records,
                  'error': f'{type(exc).__name__}: {exc}', 'provenance': provenance()})
        (output / 'preparation_traceback.txt').write_text(traceback.format_exc())
        refresh_manifest(output)
        raise
    save_json(output / 'preparation.json', {'resources': prep.records, 'provenance': provenance(),
              'dataset_path': str(bundle.path), 'dataset_manifest_sha256': digest(bundle.path / 'manifest.json')})
    runs = []
    for seed in seeds:
        run_dir = output / f'seed_{seed}'
        run_dir.mkdir()
        record = base_record(config, bundle, seed)
        save_json(run_dir / 'metrics.json', record)
        command = [sys.executable, str(ROOT / 'experiments/m0_mlp_baseline.py'), '_worker',
                   '--config', str(config_file), '--data', str(bundle.path),
                   '--output', str(run_dir), '--seed', str(seed)]
        started = time.perf_counter()
        with (run_dir / 'worker.log').open('w') as log:
            try:
                process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                         timeout=config['training']['timeout_seconds'], check=False)
                record = json.loads((run_dir / 'metrics.json').read_text())
                if process.returncode != 0 and record['status'] != 'failed':
                    record.update(status='failed', error=f'Worker exit code {process.returncode}')
                elif process.returncode == 0 and record['status'] != 'completed':
                    record.update(status='failed', error='Worker exited without a completed record')
                record['returncode'] = process.returncode
            except subprocess.TimeoutExpired:
                record = json.loads((run_dir / 'metrics.json').read_text())
                record.update(status='timed_out', error='Worker exceeded configured wall-time limit', returncode=None)
            except OSError as exc:
                record.update(status='failed', error=f'Worker launch failed: {exc}', returncode=None)
        record['subprocess_wall_seconds'] = time.perf_counter() - started
        save_json(run_dir / 'metrics.json', record)
        write_run_report(run_dir, record)
        refresh_manifest(run_dir)
        runs.append(run_dir)
    summary = summarize_runs(runs, output, seeds)
    refresh_manifest(output)
    return summary


def evaluate_checkpoint(run_dir, dataset_path, output):
    """Re-evaluate only on the exact frozen test data and saved protocol."""
    from qrc_pinn.classical.mlp_pinn import load_model
    run_dir, output = Path(run_dir).resolve(), Path(output).resolve()
    config_path = run_dir.parent / 'config.yaml'
    config = load_config(config_path)
    verify_manifest(run_dir)
    old = json.loads((run_dir / 'metrics.json').read_text())
    bundle = load_dataset(dataset_path)
    if digest(bundle.path / 'manifest.json') != old['dataset_manifest_sha256']:
        raise ValueError('Evaluation dataset differs from training run frozen data')
    if protocol_digest(config) != old['protocol_sha256']:
        raise ValueError('Saved protocol was modified')
    net, checkpoint = load_model(run_dir / 'model.pt')
    if checkpoint['finance'] != asdict(bundle.params):
        raise ValueError('Checkpoint finance parameters differ from data')
    output.mkdir(parents=True, exist_ok=False)
    profiler = StageProfiler(config['model']['device'])
    record = base_record(config, bundle, old['seed'])
    record.update(status='completed', source_run=str(run_dir), provenance=provenance())
    with profiler.stage('independent_evaluation'):
        record['evaluation'] = evaluate_model(net, bundle, config['evaluation'], output)
    record['resources'] = profiler.records
    save_json(output / 'metrics.json', record)
    write_run_report(output, record)
    refresh_manifest(output)
    return record
