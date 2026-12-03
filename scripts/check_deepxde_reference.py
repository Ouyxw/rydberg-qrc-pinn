"""Bounded smoke adaptation of the pinned official DeepXDE call example.

This checks the upstream example, NOT M0 accuracy. It keeps the upstream
physical coordinates and default reverse AD; the actual M0 implementation
uses dimensionless coordinates and forward AD. No plots or full runs.
"""
import argparse
import hashlib
import os
from pathlib import Path
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
URL = 'https://raw.githubusercontent.com/lululxvi/deepxde/v1.15.1/examples/pinn_forward/black_scholes_call.py'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--source', help='Cached black_scholes_call.py instead of downloading')
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.source:
        source = Path(args.source).read_text()
    else:
        with urllib.request.urlopen(URL, timeout=20) as response:
            source = response.read().decode()
    (output / 'upstream_black_scholes_call.py').write_text(source)
    os.environ['DDE_BACKEND'] = 'pytorch'
    import deepxde as dde
    import numpy as np
    import torch
    from qrc_pinn.finance.black_scholes import reference
    from qrc_pinn.finance.data_manifest import provenance, refresh_manifest, save_json
    torch.set_num_threads(1)
    dde.config.set_default_float('float64')
    dde.config.set_default_autodiff('reverse')
    dde.config.set_random_seed(0)
    adapted = source.split('# Training')[0]
    changes = {'num_domain=2047': 'num_domain=31', 'num_boundary=63': 'num_boundary=16',
               'num_initial=127': 'num_initial=16', 'num_test=2047': 'num_test=32'}
    for old, new in changes.items():
        if adapted.count(old) != 1:
            raise ValueError(f'Upstream example changed: {old}')
        adapted = adapted.replace(old, new)
    (output / 'adapted_setup.py').write_text(adapted)
    namespace = {}
    started = time.perf_counter()
    exec(compile(adapted, str(output / 'adapted_setup.py'), 'exec'), namespace)
    model = namespace['model']
    model.compile('adam', lr=1e-3)
    model.train(iterations=5, display_every=5)
    x = np.array([[30., .2], [50., .5], [90., 1.]])
    y = model.predict(x)
    residual = model.predict(x, operator=namespace['pde'])
    analytic = namespace['black_scholes_call'](x[:, 0], x[:, 1])
    np.testing.assert_allclose(analytic, reference(x[:, 0], x[:, 1])['price'], atol=1e-10, rtol=1e-8)
    assert np.isfinite(y).all() and np.isfinite(residual).all()
    save_json(output / 'result.json', {
        'status': 'smoke_completed_not_accuracy_acceptance', 'url': URL,
        'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
        'modifications': {**changes, 'training': 'Adam 5 steps; no upstream L-BFGS or plots'},
        'upstream_ad': 'reverse (unchanged default); M0 uses forward',
        'wall_seconds': time.perf_counter() - started, 'provenance': provenance()})
    refresh_manifest(output)


if __name__ == '__main__':
    main()
