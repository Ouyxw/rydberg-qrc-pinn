"""M0 CLI: bounded runs, checkpoint evaluation and repeated-seed summaries."""
import argparse
from pathlib import Path
import sys

# Also works directly from a checkout before editable installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def main():
    from qrc_pinn.benchmark.m0_baseline import (evaluate_checkpoint, run_experiment,
                                                run_worker)
    from qrc_pinn.benchmark.report import summarize_runs
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('run', help='Generate/load data and train+evaluate requested seeds')
    run.add_argument('--config', required=True)
    run.add_argument('--output', required=True, help='New directory; never overwrite a prior run')
    run.add_argument('--data', help='Previously frozen dataset directory')
    run.add_argument('--seeds', type=int, nargs='+', help='Override which initialization seeds to execute')
    evaluate = commands.add_parser('evaluate', help='Load checkpoint and evaluate the same frozen test data')
    evaluate.add_argument('--run', required=True, help='A seed_N directory from run')
    evaluate.add_argument('--data', required=True)
    evaluate.add_argument('--output', required=True)
    summary = commands.add_parser('summarize', help='Summarize runs from the same frozen dataset/protocol')
    summary.add_argument('--runs', required=True, nargs='+', help='Explicit seed_N directories')
    summary.add_argument('--output', required=True)
    summary.add_argument('--expected-seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    worker = commands.add_parser('_worker', help=argparse.SUPPRESS)
    for name in ('config', 'data', 'output'):
        worker.add_argument('--' + name, required=True)
    worker.add_argument('--seed', required=True, type=int)
    args = parser.parse_args()
    if args.command == 'run':
        result = run_experiment(args.config, args.output, args.data, args.seeds)
        print(f"Completed seeds: {result['completed_seeds']}; failures: {result['failed_runs']}")
        return 0 if not result['failed_runs'] and not result['missing_seeds'] else 1
    if args.command == 'evaluate':
        evaluate_checkpoint(args.run, args.data, args.output)
        return 0
    if args.command == 'summarize':
        result = summarize_runs(args.runs, args.output, args.expected_seeds)
        print(result['numerical_target_status'])
        return 0
    return 0 if run_worker(args.config, args.data, args.output, args.seed) else 1


if __name__ == '__main__':
    raise SystemExit(main())
