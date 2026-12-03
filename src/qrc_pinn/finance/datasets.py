"""Frozen D0/D1 tables. Test coordinates never enter the training tensors."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .black_scholes import BSParameters, payoff, upper_boundary
from .data_manifest import verify_manifest

TABLES = ('collocation', 'initial', 'boundary', 'test_grid', 'test_sobol',
          'reference_grid', 'reference_sobol')


def coordinates(frame):
    return frame[['s', 'tau']].to_numpy(dtype=np.float64, copy=True)


def coordinate_set(frame):
    return set(map(tuple, coordinates(frame)))


def validate_tables(tables, params):
    """Validate numeric domains, targets, one-to-one joins and leakage."""
    all_ids = []
    for name in TABLES:
        f = tables[name]
        if f.empty or not {'s', 'tau', 'split', 'sample_id', 'seed'} <= set(f):
            raise ValueError(f'Empty or incomplete table: {name}')
        x = coordinates(f)
        if not np.isfinite(x).all() or np.any(x < 0):
            raise ValueError(f'Invalid coordinates: {name}')
        if np.any(x[:, 0] > params.s_max) or np.any(x[:, 1] > params.T):
            raise ValueError(f'Coordinates outside domain: {name}')
        if len(coordinate_set(f)) != len(f) or not f.sample_id.is_unique:
            raise ValueError(f'Duplicate coordinates or IDs: {name}')
        expected_split = 'train' if name in TABLES[:3] else 'test'
        if not (f.split == expected_split).all():
            raise ValueError(f'Invalid split: {name}')
        if not name.startswith('reference_'):
            all_ids.extend(f.sample_id)
    if len(all_ids) != len(set(all_ids)):
        raise ValueError('Duplicate IDs across coordinate tables')
    c, i, b = (tables[k] for k in TABLES[:3])
    if {'target_u', 'price', 'u', 'delta', 'gamma'} & set(c):
        raise ValueError('Internal collocation must not contain reference labels')
    if not ((c.s > 0) & (c.s < params.s_max) & (c.tau > 0)).all():
        raise ValueError('Collocation must exclude expiry and spatial boundaries')
    if not (i.tau == 0).all() or not np.allclose(i.target_u, payoff(i.s), atol=0, rtol=0):
        raise ValueError('Invalid initial condition')
    if not i.condition_type.eq('expiry').all():
        raise ValueError('Invalid initial condition_type')
    if not b.s.isin([0., params.s_max]).all() or not (b.tau > 0).all():
        raise ValueError('Invalid spatial boundary')
    if (b.s == 0).sum() != (b.s == params.s_max).sum():
        raise ValueError('Pooled boundary loss requires equal edge counts')
    expected = np.where(b.s == 0, 0., upper_boundary(b.tau, params))
    if not np.allclose(b.target_u, expected, atol=0, rtol=0):
        raise ValueError('Invalid boundary target')
    if not np.array_equal(b.condition_type, np.where(b.s == 0, 'lower', 'upper')):
        raise ValueError('Invalid boundary condition_type')
    train_sets = [coordinate_set(f) for f in (c, i, b)]
    if any(train_sets[a] & train_sets[d] for a, d in ((0, 1), (0, 2), (1, 2))):
        raise ValueError('Training condition tables overlap')
    train = set.union(*train_sets)
    test = set()
    for name in ('grid', 'sobol'):
        f, ref = tables['test_' + name], tables['reference_' + name]
        coords = coordinate_set(f)
        if coords & train or coords & test:
            raise ValueError('Train/test or test/test coordinate overlap')
        test |= coords
        if not np.array_equal(f.sample_id, ref.sample_id) or not np.array_equal(coordinates(f), coordinates(ref)):
            raise ValueError('D1 IDs or coordinates do not match test input')
        if not np.isfinite(ref[['price', 'u']].to_numpy()).all():
            raise ValueError('Invalid reference price')
        for greek in ('delta', 'gamma'):
            valid = ref[greek + '_valid'].to_numpy(dtype=bool)
            expected_valid = ~((ref.s.to_numpy() == 1) & (ref.tau.to_numpy() == 0))
            if not np.array_equal(valid, expected_valid):
                raise ValueError('Invalid Greek validity mask: only expiry kink may be excluded')
            values = ref[greek].to_numpy()
            if not np.isfinite(values[valid]).all() or not np.isnan(values[~valid]).all():
                raise ValueError('Invalid Greek validity mask')


@dataclass
class DatasetBundle:
    path: Path
    tables: dict
    metadata: dict

    @property
    def params(self):
        return BSParameters(**self.metadata['finance'])


def load_dataset(path):
    path = Path(path).resolve()
    manifest = verify_manifest(path)
    required_files = {'metadata.json', *(name + '.parquet' for name in TABLES)}
    if not required_files <= manifest['files'].keys():
        raise ValueError('Dataset manifest must cover every required data file')
    meta = json.loads((path / 'metadata.json').read_text())
    tables = {name: pd.read_parquet(path / f'{name}.parquet') for name in TABLES}
    validate_tables(tables, BSParameters(**meta['finance']))
    return DatasetBundle(path, tables, meta)
