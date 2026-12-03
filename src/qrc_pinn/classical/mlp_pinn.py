"""DeepXDE FNN + forward input AD, with PyTorch Adam/L-BFGS training.

The explicit loop keeps frozen D0 tables separate from D1, and records every
optimizer closure without exposing test references to training or stopping.
"""
import os
from pathlib import Path
import time

import numpy as np
import torch

from qrc_pinn.finance.black_scholes import pde_residual
from qrc_pinn.finance.datasets import coordinates


def configure_backend(dtype='float64', threads=1):
    if os.environ.get('DDE_BACKEND', 'pytorch') != 'pytorch':
        raise ValueError('M0 requires DDE_BACKEND=pytorch')
    os.environ['DDE_BACKEND'] = 'pytorch'
    import deepxde as dde
    if dde.backend.backend_name != 'pytorch':
        raise ValueError('DeepXDE was already initialized with a non-PyTorch backend')
    if dtype not in ('float64', 'float32'):
        raise ValueError('dtype must be float64 or float32')
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    dde.config.set_default_float(dtype)
    dde.config.set_default_autodiff('forward')
    return dde


def build_model(config, seed, threads=1):
    dde = configure_backend(config['dtype'], threads)
    dde.config.set_random_seed(seed)
    hidden = config['hidden_layers']
    if not hidden or any(not isinstance(n, int) or n <= 0 for n in hidden):
        raise ValueError('hidden_layers must contain positive widths')
    device = torch.device(config['device'])
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; no silent device fallback')
    net = dde.nn.FNN([2, *hidden, 1], 'tanh', 'Glorot normal')
    return net.to(device=device, dtype=getattr(torch, config['dtype']))


def input_derivatives(net, x):
    """Return u, u_s, u_tau, u_ss, retaining parameter-backprop graphs.

    DeepXDE 1.15.1 forward mode delegates to torch.func.jvp. Cache clearing is
    essential across optimizer closures and independent evaluation batches.
    Batch coupling layers (e.g. BatchNorm) are deliberately not used.
    """
    import deepxde as dde
    dde.config.autodiff = 'forward'
    try:
        u = net(x)
        pair = (u, net)
        u_s = dde.grad.jacobian(pair, x, i=0, j=0)[0]
        u_tau = dde.grad.jacobian(pair, x, i=0, j=1)[0]
        u_ss = dde.grad.hessian(pair, x, component=0, i=0, j=0)[0]
        return u, u_s, u_tau, u_ss
    finally:
        dde.grad.clear()


def training_tensors(bundle, net):
    """Allowlist D0 fields only. No reference/test table is accessed here."""
    parameter = next(net.parameters())
    def tensor(a):
        return torch.tensor(a, dtype=parameter.dtype, device=parameter.device)
    result = {}
    for name in ('collocation', 'initial', 'boundary'):
        frame = bundle.tables[name]
        result[name] = tensor(coordinates(frame))
        if name != 'collocation':
            result[name + '_target'] = tensor(frame.target_u.to_numpy()[:, None])
    return result


def physical_loss(net, tensors, params, weights):
    x = tensors['collocation']
    u, us, ut, uss = input_derivatives(net, x)
    residual = pde_residual(x[:, :1], u, ut, us, uss, params)
    losses = {
        'pde': residual.square().mean(),
        'initial': (net(tensors['initial']) - tensors['initial_target']).square().mean(),
        # Both edges have equal counts; pooled mean gives equal edge weights.
        'boundary': (net(tensors['boundary']) - tensors['boundary_target']).square().mean(),
    }
    total = sum(weights[k] * value for k, value in losses.items())
    if not torch.isfinite(total):
        raise FloatingPointError('Non-finite physical loss')
    return total, losses


def train(net, bundle, config, history_path):
    """Fixed-budget optimization; no analytic labels or test-driven early stop."""
    import json
    tensors = training_tensors(bundle, net)
    history_path = Path(history_path)
    initial_params = [p.detach().clone() for p in net.parameters()]
    started = time.perf_counter()
    evaluations = 0
    weights = config['weights']
    if set(weights) != {'pde', 'initial', 'boundary'} or any(v <= 0 for v in weights.values()):
        raise ValueError('All three physical loss weights must be positive')
    optimizer = torch.optim.Adam(net.parameters(), lr=config['adam_lr'])
    net.train()
    with history_path.open('w', buffering=1) as stream:
        def loss_and_backward(stage):
            nonlocal evaluations
            optimizer.zero_grad(set_to_none=True)
            total, parts = physical_loss(net, tensors, bundle.params, weights)
            total.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in net.parameters()):
                raise FloatingPointError('Non-finite parameter gradient')
            evaluations += 1
            row = {'stage': stage, 'evaluation': evaluations,
                   'elapsed_seconds': time.perf_counter() - started,
                   'total': total.item(), **{k: v.item() for k, v in parts.items()}}
            stream.write(json.dumps(row, allow_nan=False) + '\n')
            return total

        for _ in range(config['adam_steps']):
            loss_and_backward('adam')
            optimizer.step()
        adam_evals = evaluations
        optimizer = torch.optim.LBFGS(
            net.parameters(), lr=1., max_iter=config['lbfgs_max_iter'],
            max_eval=config['lbfgs_max_eval'], history_size=config['lbfgs_history_size'],
            tolerance_grad=config['lbfgs_tolerance_grad'],
            tolerance_change=config['lbfgs_tolerance_change'], line_search_fn='strong_wolfe')
        optimizer.step(lambda: loss_and_backward('lbfgs'))
    if any(not torch.isfinite(p).all() for p in net.parameters()):
        raise FloatingPointError('Non-finite trained parameters')
    changed = any(not torch.equal(a, b) for a, b in zip(initial_params, net.parameters()))
    first_state = optimizer.state[next(iter(net.parameters()))]
    return {'termination': 'configured_budget_or_optimizer_tolerance',
            'adam_steps': config['adam_steps'], 'adam_evaluations': adam_evals,
            'lbfgs_iterations': first_state.get('n_iter', 0),
            'lbfgs_closure_evaluations': evaluations - adam_evals,
            'parameter_updated': changed, 'optimizer': optimizer}


def save_model(path, net, model_config, params, seed, training_result):
    from dataclasses import asdict
    torch.save({'schema_version': 1, 'model_config': model_config, 'finance': asdict(params),
                'seed': seed, 'state_dict': net.state_dict(),
                'optimizer_state': training_result['optimizer'].state_dict()}, path)


def load_model(path, device=None):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    config = dict(checkpoint['model_config'])
    if device is not None:
        config['device'] = device
    net = build_model(config, checkpoint['seed'])
    net.load_state_dict(checkpoint['state_dict'])
    net.eval()
    return net, checkpoint


def predict_fields(net, x, params, batch_size=1024):
    parameter = next(net.parameters())
    outputs = []
    net.eval()
    for start in range(0, len(x), batch_size):
        batch = torch.tensor(x[start:start + batch_size], dtype=parameter.dtype,
                                device=parameter.device)
        u, us, ut, uss = input_derivatives(net, batch)
        residual = pde_residual(batch[:, :1], u, ut, us, uss, params)
        outputs.append(torch.cat((u, us, uss / params.K, residual), dim=1).detach().cpu().numpy())
    result = np.concatenate(outputs)
    if not np.isfinite(result).all():
        raise FloatingPointError('Non-finite prediction or input derivative')
    return dict(zip(('u', 'delta', 'gamma', 'residual'), result.T))
