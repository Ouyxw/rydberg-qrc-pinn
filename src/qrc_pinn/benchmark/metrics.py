"""Physical-unit price/Greek metrics, absolute residuals and violations."""
import numpy as np


def error_metrics(prediction, target, mask=None):
    prediction, target = np.asarray(prediction), np.asarray(target)
    if prediction.shape != target.shape:
        raise ValueError('Prediction and target shapes must match')
    if mask is None:
        mask = np.ones(target.shape, dtype=bool)
    mask = np.asarray(mask, bool)
    pred, truth = prediction[mask], target[mask]
    if not np.isfinite(pred).all() or not np.isfinite(truth).all():
        raise ValueError('Non-finite values inside metric validity mask')
    if not len(truth):
        return {'n': 0, 'rmse': None, 'mae': None, 'max_abs': None, 'relative_l2': None}
    error = pred - truth
    norm = np.linalg.norm(truth)
    return {'n': len(truth), 'rmse': float(np.sqrt(np.mean(error**2))),
            'mae': float(np.mean(abs(error))), 'max_abs': float(np.max(abs(error))),
            'relative_l2': float(np.linalg.norm(error) / norm) if norm > 0 else None}


def magnitude_summary(values):
    values = np.abs(np.asarray(values))
    if not np.isfinite(values).all():
        raise ValueError('Non-finite residual')
    return {'n': len(values), 'mean_abs': float(values.mean()) if len(values) else None,
            'p95_abs': float(np.quantile(values, .95)) if len(values) else None,
            'max_abs': float(values.max()) if len(values) else None}


def violations(values, lower, upper, slack, mask=None):
    a = np.asarray(values)
    if mask is not None:
        a = a[np.asarray(mask, bool)]
    if slack < 0 or not np.isfinite(slack):
        raise ValueError('Violation slack must be finite and nonnegative')
    amount = np.maximum(np.maximum(lower - a, a - upper), 0.)
    return {'n': len(a), 'slack': slack,
            'fraction': float(np.mean(amount > slack)) if len(a) else None,
            'max_magnitude': float(amount.max()) if len(a) else None}


def evaluate_fields(frame, pred, params, config):
    s, tau = frame.s.to_numpy(), frame.tau.to_numpy()
    smooth = config['smooth_gamma']
    regions = {
        'full': np.ones(len(frame), dtype=bool),
        'near_strike': (s >= config['near_strike'][0]) & (s <= config['near_strike'][1]),
        'near_expiry': tau <= config['near_expiry'],
        'smooth_gamma': (tau >= smooth['tau_min']) & (s >= smooth['s_min']) & (s <= smooth['s_max']),
    }
    result = {}
    for name, mask in regions.items():
        price = error_metrics(params.K * pred['u'], frame.price.to_numpy(), mask)
        price['rmse_over_K'] = price['rmse'] / params.K if price['rmse'] is not None else None
        result[name] = {
            'price': price,
            'delta': error_metrics(pred['delta'], frame.delta.to_numpy(), mask & frame.delta_valid.to_numpy(bool)),
            'gamma': error_metrics(pred['gamma'], frame.gamma.to_numpy(), mask & frame.gamma_valid.to_numpy(bool)),
            # PDE is not evaluated as a classical equation at tau=0 or spatial edges.
            'residual': magnitude_summary(pred['residual'][mask & (tau > 0) & (s > 0) & (s < params.s_max)]),
        }
    result['financial_consistency'] = {
        'price_nonnegative': violations(params.K * pred['u'], 0, np.inf, config['price_slack']),
        'delta_0_1': violations(pred['delta'], 0, 1, config['delta_slack'], frame.delta_valid),
        'gamma_nonnegative': violations(pred['gamma'], 0, np.inf, config['gamma_slack'], frame.gamma_valid),
    }
    return result
