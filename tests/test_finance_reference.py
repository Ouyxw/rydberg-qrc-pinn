"""Independent values, special limits and remaining-time sign checks."""
import numpy as np
import pytest

from qrc_pinn.finance.black_scholes import (BSParameters, payoff, pde_residual,
                                           recover_units, reference, upper_boundary)


def test_known_at_money_reference_and_scalar_inputs():
    result = reference(100., 1., BSParameters(K=100))
    assert result['price'] == pytest.approx(10.450583572185565, abs=1e-10)
    assert result['delta'] == pytest.approx(.6368306511756191, abs=1e-10)
    assert result['gamma'] == pytest.approx(.018762017345846895, abs=1e-10)


def test_limits_and_expiry_kink_are_not_silently_zeroed():
    result = reference([0, 0, 40, 50, 60], [1, 0, 0, 0, 0])
    np.testing.assert_array_equal(result['price'], [0, 0, 0, 0, 10])
    np.testing.assert_allclose(result['delta'][[0, 1, 2, 4]], [0, 0, 0, 1])
    assert np.isnan(result['delta'][3]) and np.isnan(result['gamma'][3])
    assert not result['delta_valid'][3] and not result['gamma_valid'][3]
    assert np.all(result['gamma'][[0, 1, 2, 4]] == 0)


def test_broadcasting_and_deep_moneyness():
    result = reference(np.array([1e-12, 50, 1e5])[:, None], np.array([.001, 1.])[None, :])
    assert result['price'].shape == (3, 2)
    assert np.isfinite(result['price']).all()
    assert (result['price'] >= -1e-12).all()


def test_remaining_time_pde_sign_using_independent_time_difference():
    p = BSParameters()
    S, tau, h = np.array([30., 50., 90.]), .6, 1e-5
    result = reference(S, tau, p)
    time_derivative = (reference(S, tau + h, p)['price'] - reference(S, tau - h, p)['price']) / (2 * h)
    residual = pde_residual(S, result['price'], time_derivative, result['delta'], result['gamma'], p)
    np.testing.assert_allclose(residual, 0, atol=1e-8)
    assert np.max(abs(pde_residual(S, result['price'], -time_derivative, result['delta'], result['gamma'], p))) > .1


def test_scale_recovery_and_boundary_truncation():
    p = BSParameters()
    v, delta, gamma = recover_units(np.array([.2]), np.array([.6]), np.array([1.]), p)
    np.testing.assert_allclose([v[0], delta[0], gamma[0]], [10, .6, .02])
    np.testing.assert_allclose(payoff([.8, 1., 1.2]), [0, 0, .2], atol=1e-10, rtol=1e-8)
    assert upper_boundary(0, p) == 2
    exact = reference(150, 1., p)['u']
    # The finite upper-boundary target is asymptotic, not an exact value.
    assert exact > upper_boundary(1., p)


@pytest.mark.parametrize('S,tau', [(-1, 1), (1, -1), (np.nan, 1), (1, np.inf)])
def test_invalid_coordinates(S, tau):
    with pytest.raises(ValueError):
        reference(S, tau)


@pytest.mark.parametrize('params', [{'K': 0}, {'sigma': 0}, {'T': -1}, {'s_max': 1}, {'r': np.inf}])
def test_invalid_parameters(params):
    with pytest.raises(ValueError):
        BSParameters(**params)
