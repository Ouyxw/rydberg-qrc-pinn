"""tau is measured in years; u is not a currency price."""
import numpy as np

from qrc_pinn.finance.black_scholes import BSParameters, reference


def test_price_homogeneity_and_greek_units():
    base = reference([40, 50, 70], .5, BSParameters(K=50))
    scaled = reference([80, 100, 140], .5, BSParameters(K=100))
    np.testing.assert_allclose(scaled['price'], 2 * base['price'], atol=1e-10, rtol=1e-8)
    np.testing.assert_allclose(scaled['u'], base['u'], atol=1e-10, rtol=1e-8)
    np.testing.assert_allclose(scaled['delta'], base['delta'], atol=1e-10, rtol=1e-8)
    np.testing.assert_allclose(scaled['gamma'], base['gamma'] / 2, atol=1e-10, rtol=1e-8)


def test_remaining_time_in_years_not_calendar_days():
    # The API accepts annualized parameters and years; callers convert days.
    years = 182.5 / 365
    result = reference(50., years)
    expected = reference(50., .5)
    assert result['price'] == expected['price']
    assert result['price'] != reference(50., 182.5)['price']
