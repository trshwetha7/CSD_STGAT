"""
Optuna Hyperparameter Search — CSD-STGAT Speed Regression
Electrode: 64  |  Task: 3 (speed regression)
Author: Krushna Thakkar, CMU ECE

Search space matches original alter_arg_34/base_alt from exp_utils.py
API updated for PyTorch Lightning 2.x

Usage:
    python3 optuna_speed_regression.py \
        --EEG_elec 64 --num_electrodes 64 --task 3 \
        --dataset_dir_name full_training_mixed_dataset_EEG_elec_64 \
        --test_dataset full_training_mixed_dataset_EEG_elec_64 \
        --val_dataset full_training_mixed_dataset_EEG_elec_64 \
        --epochs 76 --gpus 1 --n_trials 15
"""

import os, sys, argparse
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
import optuna
from optuna.samplers import TPESampler

sys.path.insert(0, '/workspace')
os.environ['PYTHONPATH'] = '/pip-packages:/workspace'

from modules.parse_args import parse_main
from modules.utils import get_loaders
from modules.nets.swaroop_sep_nets import end2end_single_task_v2


def get_optuna_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--n_trials',    type=int, default=15)
    parser.add_argument('--storage_dir', type=str, default='checkpoints/optuna')
    optuna_args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining
    return optuna_args


def alter_args(trial, args):
    """Matches original alter_arg_34 / base_alt search space exactly."""
    args.learning_rate   = trial.suggest_float('learning_rate',   1e-5, 1e-3, log=True)
    args.weight_decay    = trial.suggest_float('weight_decay',    5e-4, 1e-2, log=True)
    args.heads           = trial.suggest_int('heads',             2, 36, step=2)
    args.nhid            = trial.suggest_int('nhid',              16, 256, step=16)
    args.stgat_blocks    = trial.suggest_int('stgat_blocks',      2, 8)
    args.timeblock_layer = trial.suggest_int('timeblock_layer',   2, 8)
    args.mlp_layers      = trial.suggest_int('mlp_layers',        1, 4)
    args.n_neighb        = trial.suggest_int('n_neighb',
                                             args.EEG_elec // 10,
                                             args.EEG_elec // 2)
    args.log_path = (
        'checkpoints/optuna/elec{}_task{}_trial{}_'
        'heads{}_nhid{}_lr{:.6f}_wtdc{:.6f}_stgat{}_tb{}'.format(
            args.EEG_elec, args.task, trial.number,
            args.heads, args.nhid,
            args.learning_rate, args.weight_decay,
            args.stgat_blocks, args.timeblock_layer))
    args.checkpoint_path_save = args.log_path + '/checkpoint'
    return args


def objective(trial, base_args, datasets, base_DGL_g):
    args = argparse.Namespace(**vars(base_args))
    args = alter_args(trial, args)

    print(f"\n{'='*60}")
    print(f"Trial {trial.number}")
    print(f"  lr={args.learning_rate:.6f}  wd={args.weight_decay:.6f}")
    print(f"  heads={args.heads}  nhid={args.nhid}  n_neighb={args.n_neighb}")
    print(f"  stgat_blocks={args.stgat_blocks}  timeblock={args.timeblock_layer}  mlp={args.mlp_layers}")
    print(f"{'='*60}\n")

    try:
        # Rebuild graph with new n_neighb
        g_params = datasets[0].g_params
        g_params['n_neighb'] = args.n_neighb
        datasets[0].adj = datasets[0].create_adj(g_params)
        DGL_g = datasets[0].get_dgl_graph()
        DGL_g = DGL_g.to('cuda' if args.gpus > 0 else 'cpu')

        train_loader, _, val_loader = get_loaders(args, datasets)

        model = end2end_single_task_v2(
            g=DGL_g, args=args,
            train_loader=train_loader, val_loader=val_loader)

        os.makedirs(args.checkpoint_path_save, exist_ok=True)

        trainer = pl.Trainer(
            default_root_dir=args.log_path,
            max_epochs=args.epochs,
            devices=args.gpus,
            accelerator='gpu' if args.gpus > 0 else 'cpu',
            strategy='ddp_find_unused_parameters_true',
            callbacks=[
                EarlyStopping(monitor='val_metric', patience=args.decay_patience,
                              mode='min', verbose=True),
                ModelCheckpoint(dirpath=args.checkpoint_path_save,
                                filename='best_{val_metric:.4f}',
                                monitor='val_metric', save_top_k=1, mode='min')
            ],
            enable_progress_bar=True,
            log_every_n_steps=10,
        )

        trainer.fit(model)

        best_val = trainer.callback_metrics.get('val_metric', torch.tensor(999.0))
        result = float(best_val.item() if torch.is_tensor(best_val) else best_val)
        print(f"\nTrial {trial.number} — best val_metric: {result:.4f}\n")
        return result

    except Exception as e:
        print(f"Trial {trial.number} FAILED: {e}")
        raise optuna.exceptions.TrialPruned()


def main():
    optuna_args = get_optuna_args()

    print("Loading datasets (shared across all trials)...")
    datasets, args, DGL_g = parse_main()
    print(f"Dataset: {len(datasets[0].episode_lst)} episodes, EEG_elec={args.EEG_elec}")

    study_name = f'speed_reg_elec{args.EEG_elec}_task{args.task}'
    os.makedirs(optuna_args.storage_dir, exist_ok=True)
    storage = f'sqlite:///{optuna_args.storage_dir}/{study_name}.db'

    print(f"\nStudy:   {study_name}")
    print(f"Storage: {storage}")
    print(f"Trials:  {optuna_args.n_trials}\n")

    study = optuna.create_study(
        direction='minimize', study_name=study_name,
        storage=storage, sampler=TPESampler(seed=555),
        load_if_exists=True)

    study.optimize(
        lambda trial: objective(trial, args, datasets, DGL_g),
        n_trials=optuna_args.n_trials,
        catch=(RuntimeError,))

    print("\n" + "="*60)
    print("OPTUNA SEARCH COMPLETE")
    print("="*60)
    print(f"Best trial:      #{study.best_trial.number}")
    print(f"Best val_metric: {study.best_trial.value:.4f}")
    print("\nBest hyperparameters:")
    for k, v in study.best_trial.params.items():
        print(f"  {k:20s}: {v}")

    print("\nAll trials sorted by val_metric:")
    df = study.trials_dataframe()
    cols = ['number', 'value'] + [c for c in df.columns if c.startswith('params_')]
    print(df[cols].sort_values('value').to_string())


if __name__ == '__main__':
    main()
