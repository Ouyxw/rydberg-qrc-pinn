"""Different seeds are not sufficient: explicitly reject coordinate overlap."""
from copy import deepcopy

import pytest

pytest.importorskip('pyarrow')
from qrc_pinn.finance.datasets import coordinate_set, validate_tables


def test_training_test_coordinates_disjoint(m0_dataset):
    t = m0_dataset.tables
    train = set.union(*(coordinate_set(t[k]) for k in ('collocation', 'initial', 'boundary')))
    for name in ('test_grid', 'test_sobol'):
        assert not train & coordinate_set(t[name])


def test_leakage_rejected_even_with_different_seed(m0_dataset):
    t = deepcopy(m0_dataset.tables)
    # This test point is a valid interior point, but now appears in training.
    t['collocation'].loc[0, ['s', 'tau']] = t['test_sobol'].loc[0, ['s', 'tau']].to_numpy()
    with pytest.raises(ValueError, match='coordinate overlap'):
        validate_tables(t, m0_dataset.params)


def test_internal_labels_rejected(m0_dataset):
    t = deepcopy(m0_dataset.tables)
    t['collocation']['target_u'] = 1.
    with pytest.raises(ValueError, match='reference labels'):
        validate_tables(t, m0_dataset.params)
