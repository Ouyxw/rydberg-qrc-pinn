"""Generate and freeze M0 D0/D1 tables without training."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def main():
    from qrc_pinn.benchmark.m0_baseline import load_config
    from qrc_pinn.finance.synthetic_generator import generate_dataset
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True, help='New dataset directory')
    args = parser.parse_args()
    config = load_config(args.config)
    bundle = generate_dataset(args.output, config['finance'], config['sampling'], config['purpose'])
    print(f'Frozen {bundle.metadata["purpose"]} dataset: {bundle.path}')
    print(bundle.metadata['counts'])


if __name__ == '__main__':
    main()
