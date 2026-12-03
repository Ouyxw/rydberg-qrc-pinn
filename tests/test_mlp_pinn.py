"""Forward AD, parameter gradients, D0-only training and checkpoint roundtrip."""
from importlib.util import find_spec

import numpy as np
import pytest

if find_spec('deepxde') is None:
    pytest.skip('M0 optional dependencies are not installed', allow_module_level=True)
torch = pytest.importorskip('torch')
from qrc_pinn.classical.mlp_pinn import (build_model, configure_backend, input_derivatives,
                                        load_model, physical_loss, predict_fields, save_model,
                                        train, training_tensors)


def test_forward_first_and_second_derivatives_on_polynomial():
    configure_backend()
    x = torch.tensor([[.2, .3], [1.1, .6]], dtype=torch.float64)
    def function(x):
        s, t = x[:, :1], x[:, 1:]
        return s**3 + 2*s*t + t**2
    u, us, ut, uss = input_derivatives(function, x)
    s, t = x[:, :1], x[:, 1:]
    for actual, expected in ((u, s**3 + 2*s*t + t**2), (us, 3*s**2 + 2*t),
                             (ut, 2*s + 2*t), (uss, 6*s)):
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-8)


def test_network_all_parameters_trainable_and_physical_loss_backprop(m0_config, m0_dataset):
    net = build_model(m0_config['model'], 0)
    assert all(p.requires_grad for p in net.parameters())
    tensors = training_tensors(m0_dataset, net)
    total, parts = physical_loss(net, tensors, m0_dataset.params, m0_config['training']['weights'])
    total.backward()
    assert set(parts) == {'pde', 'initial', 'boundary'}
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_training_does_not_read_d1_or_test_coordinates(m0_config, m0_dataset):
    class AllowD0Only(dict):
        def __getitem__(self, key):
            if key not in ('collocation', 'initial', 'boundary'):
                raise AssertionError('Training accessed evaluation data')
            return super().__getitem__(key)
    m0_dataset.tables = AllowD0Only(m0_dataset.tables)
    net = build_model(m0_config['model'], 0)
    tensors = training_tensors(m0_dataset, net)
    physical_loss(net, tensors, m0_dataset.params, m0_config['training']['weights'])


def test_optimizers_and_save_load(tmp_path, m0_config, m0_dataset):
    net = build_model(m0_config['model'], 0)
    result = train(net, m0_dataset, m0_config['training'], tmp_path / 'history.jsonl')
    assert result['adam_evaluations'] == 1
    assert result['lbfgs_closure_evaluations'] >= 1
    assert result['parameter_updated']
    path = tmp_path / 'model.pt'
    save_model(path, net, m0_config['model'], m0_dataset.params, 0, result)
    restored, _ = load_model(path)
    x = np.array([[1., .5], [.8, .2]])
    before = predict_fields(net, x, m0_dataset.params, 1)
    after = predict_fields(restored, x, m0_dataset.params, 2)
    for key in before:
        np.testing.assert_allclose(before[key], after[key], atol=1e-10, rtol=1e-8)


def test_fixed_initialization_seed_is_reproducible(m0_config):
    a = build_model(m0_config['model'], 12)
    b = build_model(m0_config['model'], 12)
    c = build_model(m0_config['model'], 13)
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))
    assert any(not torch.equal(x, y) for x, y in zip(a.parameters(), c.parameters()))
