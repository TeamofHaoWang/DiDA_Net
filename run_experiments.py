"""Train and evaluate DiDA-Net on C-MAPSS, N-CMAPSS, and XJTU-SY."""

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parent
SUBSETS = {
    'CMAPSS': ('FD001', 'FD002', 'FD003', 'FD004'),
    'N_CMAPSS': ('DS01', 'DS03', 'DS05', 'DS07'),
    'XJTU': ('35', '37', '40'),
}
SUBSET_OPTIONS = {
    'CMAPSS': 'Data_id_CMAPSS',
    'N_CMAPSS': 'Data_id_N_CMAPSS',
    'XJTU': 'Data_id_XJTU',
}
DEFAULT_TRAINING_CONFIG = {
    'model_name': 'DiDA_Net_V2',
    'input_length': 50,
    'patch_size': 5,
    'd_model': 64,
    'dmm_blocks': 2,
    'batch_size': 32,
    'optimizer': 'Adam',
    'loss_type': 'MAE',
    'train_epochs': 100,
    'early_stop_patience': 5,
    'Classify': True,
    'class_loss_weight': 1.0,
    'class_loss_decay_epochs': 40,
    'stage_metric': 'KL',
    'stage_window': 40,
    'kl_stride': 5,
    's': 1,
    'split_seed': 42,
    'sampling': 50,
    'normalization_CMAPSS': 'minmax',
    'MAXLIFE_CMAPSS': 120,
    'rate': 0.8,
    'xjtu_n_fea': 40,
    'cycle_scale': 100.0,
    'd_ff': 128,
    'is_minmax': True,
    'dropout': 0.1,
    'learning_rate_patience': 10,
    'learning_rate_factor': 0.3,
    'save_test': True,
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=SUBSETS, default='CMAPSS')
    parser.add_argument('--subsets', nargs='+')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data',
                        help='Directory containing the existing dataset folders')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'experiment_runs')
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    parser.add_argument('--learning-rates', type=float, nargs='+', default=[1e-3, 1e-4, 1e-5])
    parser.add_argument('--epochs', type=int, default=DEFAULT_TRAINING_CONFIG['train_epochs'])
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--cpu-threads', type=int)
    parser.add_argument('--dry-run', action='store_true', help='Print the plan without reading data')
    args = parser.parse_args()
    args.subsets = args.subsets or list(SUBSETS[args.dataset])
    if any(subset not in SUBSETS[args.dataset] for subset in args.subsets):
        parser.error(f'{args.dataset} main-table subsets are {", ".join(SUBSETS[args.dataset])}')
    for option in ('subsets', 'seeds', 'learning_rates'):
        values = getattr(args, option)
        if len(values) != len(set(values)):
            parser.error(f'{option} must be unique')
    if any(not math.isfinite(rate) or rate <= 0 for rate in args.learning_rates):
        parser.error('learning rates must be finite and positive')
    if args.epochs < 1 or (args.cpu_threads is not None and args.cpu_threads < 1):
        parser.error('epochs and CPU threads must be positive')
    return args


def main():
    args = parse_args()
    config = {
        **DEFAULT_TRAINING_CONFIG,
        'dataset_name': args.dataset,
        'data_path': str(args.data_root.resolve() / args.dataset),
        'train_epochs': args.epochs,
        'validation': 0.1 if args.dataset == 'XJTU' else 0.2,
    }
    if args.dataset == 'CMAPSS':
        config['sampling'] = 1
    elif args.dataset == 'N_CMAPSS':
        config['ncmapss_condition_column'] = 'Fc'
    plan = {
        'training': config,
        'subsets': args.subsets,
        'seeds': args.seeds,
        'learning_rates': args.learning_rates,
        'selection': 'lowest mean best validation MAE across seeds, per subset',
        'training_runs': len(args.subsets) * len(args.learning_rates) * len(args.seeds),
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return

    import matplotlib
    import torch

    matplotlib.use('Agg')
    from experiment import DiDAExperiment

    if args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)
    config['use_gpu'] = not args.cpu and torch.cuda.is_available()
    root = args.output_root.resolve() / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    root.mkdir(parents=True)
    if args.dataset == 'N_CMAPSS':
        config['ncmapss_cache_root'] = str(root / 'ncmapss_windows')
    elif args.dataset == 'XJTU':
        config['xjtu_cache_root'] = str(args.output_root.resolve() / 'xjtu_features')
    (root / 'plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    with (root / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['subset', 'learning_rate', 'n_seeds', 'rmse_mean', 'rmse_std',
                         'score_mean', 'score_std'])
        for subset in args.subsets:
            print(f'Training {args.dataset} {subset}', flush=True)
            summary = run_subset(DiDAExperiment, args, config, root / subset, subset)
            writer.writerow([subset, *summary])
            stream.flush()
    print(f'Results: {root}', flush=True)


def run_subset(experiment, args, config, directory, subset):
    base = {**config, SUBSET_OPTIONS[args.dataset]: subset}
    candidates = {}
    regenerate_windows = args.dataset == 'N_CMAPSS'
    for rate in args.learning_rates:
        validation_losses = {}
        for seed in args.seeds:
            output = directory / f'lr_{rate:g}' / f'seed_{seed}'
            run = argparse.Namespace(**base, seed=seed, learning_rate=rate, D1_lr=rate,
                                     train=True, resume=False, output_dir=str(output),
                                     change_len=regenerate_windows)
            loss = float(experiment(run).fit())
            if not math.isfinite(loss):
                raise RuntimeError(f'Invalid validation MAE in {output}: {loss}')
            validation_losses[seed] = loss
            regenerate_windows = False
        candidates[rate] = validation_losses

    selected = min(candidates, key=lambda rate: mean(candidates[rate].values()))
    selection = {'validation_mae': candidates, 'selected_learning_rate': selected}
    (directory / 'selection.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')
    metrics = []
    for seed in args.seeds:
        output = directory / f'lr_{selected:g}' / f'seed_{seed}'
        run = argparse.Namespace(**base, seed=seed, learning_rate=selected, D1_lr=selected,
                                 train=False, resume=True, output_dir=str(output / 'test'),
                                 checkpoint=str(output / 'best_checkpoint.pth'), change_len=False)
        rmse, score = experiment(run).evaluate()
        metrics.append({'seed': seed, 'rmse': rmse, 'score': score})
    (directory / 'test_metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    rmse = [result['rmse'] for result in metrics]
    scores = [result['score'] for result in metrics]
    return (selected, len(metrics), mean(rmse), stdev(rmse) if len(rmse) > 1 else None,
            mean(scores), stdev(scores) if len(scores) > 1 else None)


if __name__ == '__main__':
    main()
