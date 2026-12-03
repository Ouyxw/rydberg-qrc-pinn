"""D0/D1 persistence, strict validity masks and manifest integrity."""
from copy import deepcopy

import numpy as np
import pytest

pytest.importorskip('pyarrow')
from qrc_pinn.finance.data_manifest import save_json, verify_manifest
from qrc_pinn.finance.datasets import load_dataset, validate_tables
from qrc_pinn.finance.synthetic_generator import generate_dataset


def test_generate_load_and_no_internal_labels(m0_dataset):
    loaded = load_dataset(m0_dataset.path)
    assert len(loaded.tables['test_grid']) == 35
    assert len(loaded.tables['boundary']) == 8
    assert 'target_u' not in loaded.tables['collocation']
    r = loaded.tables['reference_grid']
    kink = (r.s == 1.) & (r.tau == 0)
    assert kink.sum() == 1
    assert r.loc[kink, 'delta'].isna().all()
    assert not r.loc[kink, 'delta_valid'].any()
    assert loaded.metadata['policy']['reference_role'] == 'evaluation_only'
    verify_manifest(loaded.path)


def test_sampling_is_reproducible_but_metadata_is_not_a_fake_dataset_count(tmp_path, m0_config, m0_dataset):
    other = generate_dataset(tmp_path / 'other', m0_config['finance'], m0_config['sampling'], 'smoke')
    for name in m0_dataset.tables:
        np.testing.assert_array_equal(other.tables[name][['s', 'tau']], m0_dataset.tables[name][['s', 'tau']])
    assert m0_dataset.metadata['counts']['collocation'] == 8


def test_manifest_detects_tampering(m0_dataset):
    (m0_dataset.path / 'metadata.json').write_text('{}')
    with pytest.raises(ValueError, match='Manifest mismatch'):
        load_dataset(m0_dataset.path)


def test_reference_join_and_masks_checked(m0_dataset):
    tables = deepcopy(m0_dataset.tables)
    tables['reference_grid'].loc[0, 'sample_id'] = 'wrong'
    with pytest.raises(ValueError, match='D1 IDs'):
        validate_tables(tables, m0_dataset.params)
    tables = deepcopy(m0_dataset.tables)
    r = tables['reference_grid']
    r.loc[(r.s == 1) & (r.tau == 0), 'delta_valid'] = True
    with pytest.raises(ValueError, match='validity mask'):
        validate_tables(tables, m0_dataset.params)


def test_strict_json_and_no_overwrite(tmp_path, m0_config, m0_dataset):
    with pytest.raises(ValueError):
        save_json(tmp_path / 'bad.json', {'bad': float('nan')})
    with pytest.raises(FileExistsError):
        generate_dataset(m0_dataset.path, m0_config['finance'], m0_config['sampling'], 'smoke')
