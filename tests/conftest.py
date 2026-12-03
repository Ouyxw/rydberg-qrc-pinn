"""M0 fixtures use tiny, explicitly non-scientific test datasets."""
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def m0_config():
    pytest.importorskip('torch')
    pytest.importorskip('pyarrow')
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / 'configs/m0_smoke.yaml').read_text())
    config['model']['hidden_layers'] = [4, 4]
    config['training']['adam_steps'] = 1
    config['training']['lbfgs_max_iter'] = 1
    config['sampling'].update(n_collocation=8, n_initial=8, n_boundary_each=4,
                              grid_shape=[7, 5], n_test_sobol=8)
    return config


@pytest.fixture
def m0_dataset(tmp_path, m0_config):
    from qrc_pinn.finance.synthetic_generator import generate_dataset
    return generate_dataset(tmp_path / 'data', m0_config['finance'], m0_config['sampling'], 'smoke')
