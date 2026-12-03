"""M0 reports distinguish smoke success, numerical targets and acceptance."""
import json
from pathlib import Path

import numpy as np

from qrc_pinn.finance.data_manifest import save_json


def write_run_report(directory, metrics):
    p = Path(directory)
    lines = ['# M0 run report', '', f"Purpose: **{metrics['purpose']}**",
             f"Seed: {metrics['seed']}", f"Execution status: {metrics['status']}", '',
             '**Smoke runs validate the pipeline, not accuracy or M0 acceptance.**', '',
             'Metrics use physical price/Delta/Gamma; residual uses dimensionless u.',
             'NaN reference Greeks at the expiry kink are explicitly masked.', '']
    if metrics.get('error'):
        lines += ['## Failure', '', metrics['error'], '']
    for name, data in metrics.get('evaluation', {}).items():
        if name == 'conditions':
            lines += ['## Condition errors / upper-boundary truncation', '',
                      '```json', json.dumps(data, indent=2, allow_nan=False), '```', '']
            continue
        lines += [f'## Independent {name} test', '',
                  '| Region | N price | Price rel L2 | Delta RMSE | Gamma RMSE |',
                  '| --- | ---: | ---: | ---: | ---: |']
        for region in ('full', 'near_strike', 'near_expiry', 'smooth_gamma'):
            r = data[region]
            lines.append(f"| {region} | {r['price']['n']} | {r['price']['relative_l2']} | "
                         f"{r['delta']['rmse']} | {r['gamma']['rmse']} |")
        lines += ['', 'Residual/violations and per-point predictions: see `metrics.json` and Parquet files.', '']
    lines += ['## Evidence and limits', '',
              '- Configuration, dependency/code provenance, dataset manifest hash and optimizer history are saved.',
              '- Resource records label RSS as sampled, not an exact allocator peak.',
              '- No market validity, parameter extrapolation or quantum advantage is established.',
              '- Full M0 acceptance also requires mathematical tests, agreed tolerances and repeated formal runs.', '']
    (p / 'report.md').write_text('\n'.join(lines))


def summarize_runs(run_dirs, output, expected_seeds):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if not expected_seeds or len(set(expected_seeds)) != len(expected_seeds):
        raise ValueError('Expected seeds must be nonempty and unique')
    records = []
    for directory in run_dirs:
        directory = Path(directory)
        record = json.loads((directory / 'metrics.json').read_text())
        records.append(record)
    if not records:
        raise ValueError('No run records')
    seeds = [r['seed'] for r in records]
    if len(set(seeds)) != len(seeds):
        raise ValueError('Duplicate seeds cannot count as independent trials')
    if not set(seeds) <= set(expected_seeds):
        raise ValueError('Unexpected seeds in summary')
    # A seed comparison must refer to the same data and experimental protocol.
    for key in ('purpose', 'dataset_manifest_sha256', 'protocol_sha256', 'implementation_sha256'):
        if len({r.get(key) for r in records}) != 1 or records[0].get(key) is None:
            raise ValueError(f'Cannot aggregate inconsistent/missing {key}')
    completed = [r for r in records if r['status'] == 'completed']
    stats = {}
    for test in ('grid', 'sobol'):
        stats[test] = {}
        for key, region, variable, field in (
            ('price_relative_l2', 'full', 'price', 'relative_l2'),
            ('delta_rmse', 'full', 'delta', 'rmse'),
            ('smooth_gamma_rmse', 'smooth_gamma', 'gamma', 'rmse')):
            values = [r['evaluation'][test][region][variable][field] for r in completed]
            values = [v for v in values if v is not None]
            stats[test][key] = {'n': len(values),
                'mean': float(np.mean(values)) if values else None,
                'std_ddof1': float(np.std(values, ddof=1)) if len(values) > 1 else None,
                'values': values}
    acceptance = records[0]['acceptance']
    target_status = 'not_assessed_smoke' if records[0]['purpose'] == 'smoke' else 'incomplete'
    if records[0]['purpose'] == 'formal' and len(completed) == len(expected_seeds) and len(completed) >= 5:
        if (acceptance.get('price_rule') not in ('every_seed', 'mean') or
                any(acceptance.get(k) is None for k in
                    ('price_relative_l2', 'delta_rmse_max', 'smooth_gamma_rmse_max'))):
            target_status = 'pending_thresholds'
        else:
            passed = True
            for test in stats.values():
                price = test['price_relative_l2']
                price_ok = (all(v <= acceptance['price_relative_l2'] for v in price['values'])
                            if acceptance['price_rule'] == 'every_seed'
                            else price['mean'] <= acceptance['price_relative_l2'])
                passed &= price['n'] == len(completed) and price_ok
                for key, limit in (('delta_rmse', 'delta_rmse_max'),
                                   ('smooth_gamma_rmse', 'smooth_gamma_rmse_max')):
                    passed &= test[key]['n'] == len(completed) and all(v <= acceptance[limit] for v in test[key]['values'])
            target_status = 'numerical_targets_passed' if passed else 'numerical_targets_not_met'
    summary = {'purpose': records[0]['purpose'], 'expected_seeds': expected_seeds,
               'completed_seeds': [r['seed'] for r in completed],
               'missing_seeds': sorted(set(expected_seeds) - set(seeds)),
               'failed_runs': [{'seed': r['seed'], 'status': r['status'], 'error': r.get('error')}
                               for r in records if r['status'] != 'completed'],
               'statistics': stats, 'numerical_target_status': target_status,
               'scientific_acceptance': 'not_automatically_certified',
               'dataset_manifest_sha256': records[0]['dataset_manifest_sha256'],
               'protocol_sha256': records[0]['protocol_sha256'],
               'implementation_sha256': records[0]['implementation_sha256'], 'acceptance': acceptance}
    save_json(output / 'summary.json', summary)
    (output / 'summary.md').write_text(
        '# M0 summary\n\n'
        f"Purpose: **{summary['purpose']}**\n\n"
        f"Completed seeds: {summary['completed_seeds']}\n\n"
        f"Missing seeds: {summary['missing_seeds']}\n\n"
        f"Failed runs: {summary['failed_runs']}\n\n"
        f"Numerical target status: **{target_status}**\n\n"
        'Sample standard deviations use ddof=1; a single seed has no estimated standard deviation.\n\n'
        'Numerical target checks do not certify all M0 requirements. See `summary.json` for statistics.\n')
    return summary
