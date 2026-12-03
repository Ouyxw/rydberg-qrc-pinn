"""Deterministic Sobol D0 and independent analytic D1 generation."""
from dataclasses import asdict
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

from .black_scholes import BSParameters, payoff, reference, upper_boundary
from .data_manifest import provenance, refresh_manifest, save_json
from .datasets import DatasetBundle, coordinate_set, validate_tables


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return value


def generate_dataset(directory, finance, sampling, purpose):
    """Freeze tests first; reject training collisions, never drop test points.

    The full grid includes endpoints. Training corners are excluded. Half of
    initial points are sampled in [0.9,1.1], the rest throughout the spatial
    domain. Scrambled Sobol streams use distinct explicit seeds.
    """
    started = time.perf_counter()
    params = BSParameters(**finance)
    if purpose not in ('smoke', 'formal'):
        raise ValueError('purpose must be smoke or formal')
    for name in ('n_collocation', 'n_initial', 'n_boundary_each', 'n_test_sobol'):
        _positive_int(sampling[name], name)
    ns, nt = sampling['grid_shape']
    if _positive_int(ns, 'grid s') < 2 or _positive_int(nt, 'grid tau') < 2:
        raise ValueError('Test grid needs at least two points per axis')
    train_seed, test_seed = sampling['train_seed'], sampling['test_seed']
    if train_seed == test_seed:
        raise ValueError('Training and testing seeds must differ')
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    tables = {}

    def frame(name, x, seed, split):
        f = pd.DataFrame(x, columns=['s', 'tau'])
        f['split'] = split
        f['sample_id'] = [f'{name}:{j:08d}' for j in range(len(f))]
        f['seed'] = seed
        return f

    s, tau = np.meshgrid(np.linspace(0, params.s_max, ns),
                         np.linspace(0, params.T, nt), indexing='ij')
    grid = frame('grid', np.column_stack((s.ravel(), tau.ravel())), test_seed, 'test')
    grid['grid_s_index'] = np.repeat(np.arange(ns), nt)
    grid['grid_tau_index'] = np.tile(np.arange(nt), ns)
    tables['test_grid'] = grid
    used = coordinate_set(grid)
    rejected = {}

    def sample(name, n, seed, transform):
        engine = qmc.Sobol(d=2, scramble=True, seed=seed)
        result = []
        attempts = 0
        # Draw power-of-two blocks to retain balanced Sobol sampling whenever
        # rejection is unnecessary. Rejections and seeds are persisted.
        block = 2 ** int(np.ceil(np.log2(max(n, 2))))
        while len(result) < n:
            for row in transform(engine.random(block)):
                key = tuple(row)
                attempts += 1
                if key in used:
                    continue
                used.add(key)
                result.append(row)
                if len(result) == n:
                    break
            if attempts > max(1000, n * 100):
                raise RuntimeError('Could not generate disjoint coordinates')
        rejected[name] = attempts - n
        return np.asarray(result)

    sobol = sample('test_sobol', sampling['n_test_sobol'], test_seed,
                   lambda a: a * [params.s_max, params.T])
    tables['test_sobol'] = frame('sobol', sobol, test_seed, 'test')
    for suffix in ('grid', 'sobol'):
        f = tables['test_' + suffix].copy()
        ref = reference(f.s.to_numpy() * params.K, f.tau.to_numpy(), params)
        for key, value in ref.items():
            f[key] = value
        tables['reference_' + suffix] = f

    # Streams for the three constraint classes derive from a separate SeedSequence.
    seeds = [int(v) for v in np.random.SeedSequence(train_seed).generate_state(4)]
    x = sample('collocation', sampling['n_collocation'], seeds[0],
               lambda a: (a * (1 - 2e-12) + 1e-12) * [params.s_max, params.T])
    tables['collocation'] = frame('collocation', x, seeds[0], 'train')
    n = sampling['n_initial']
    near = n // 2
    xi = sample('initial_uniform', n - near, seeds[1],
                lambda a: np.column_stack((a[:, 0] * params.s_max, np.zeros(len(a)))))
    if near:
        xn = sample('initial_near_strike', near, seeds[2],
                    lambda a: np.column_stack((.9 + .2 * a[:, 0], np.zeros(len(a)))))
        xi = np.vstack((xi, xn))
    initial = frame('initial', xi, train_seed, 'train')
    initial['target_u'] = payoff(initial.s)
    initial['condition_type'] = 'expiry'
    initial['seed'] = [seeds[1]] * (n - near) + [seeds[2]] * near
    tables['initial'] = initial
    edges = []
    for j, edge in enumerate((0., params.s_max)):
        seed = seeds[3] + j
        x = sample(f'boundary_{j}', sampling['n_boundary_each'], seed,
                   lambda a: np.column_stack((np.full(len(a), edge),
                                              (a[:, 1] * (1 - 2e-12) + 1e-12) * params.T)))
        f = frame(f'boundary_{j}', x, seed, 'train')
        f['target_u'] = 0. if edge == 0 else upper_boundary(f.tau, params)
        f['condition_type'] = 'lower' if edge == 0 else 'upper'
        edges.append(f)
    tables['boundary'] = pd.concat(edges, ignore_index=True)
    validate_tables(tables, params)
    for name, f in tables.items():
        f.to_parquet(directory / f'{name}.parquet', index=False)
    metadata = {
        'schema_version': 1, 'purpose': purpose, 'finance': asdict(params),
        'sampling': sampling, 'counts': {k: len(v) for k, v in tables.items()},
        'coordinate_rejections': rejected, 'units': {'s': 'dimensionless', 'u': 'dimensionless',
            'tau': 'year', 'price': 'same currency as K', 'delta': 'dimensionless',
            'gamma': 'inverse price unit'},
        'policy': {'grid_endpoints': True, 'train_test_disjoint': True,
                   'initial_near_strike_fraction': .5, 'initial_near_strike_window': [.9, 1.1],
                   'internal_price_labels': False, 'reference_role': 'evaluation_only',
                   'expiry_kink_greeks': 'NaN with validity mask',
                   'generator': 'scipy.stats.qmc.Sobol(scramble=True)'},
        'provenance': provenance(), 'generation_seconds': time.perf_counter() - started,
    }
    save_json(directory / 'metadata.json', metadata)
    refresh_manifest(directory)
    return DatasetBundle(directory, tables, metadata)
