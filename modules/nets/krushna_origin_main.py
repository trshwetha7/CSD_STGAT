# krushna_origin_main.py
# The training entry point. Loads dataset, builds loaders, creates the model, runs training, tests best checkpoint, and prints final metrics. You call this from the SLURM script.
"""
Training entry point for Task 5: CSD Origin Regression (alphax, alphay).
Clean standalone file — mirrors swaroop_main.py but only for origin regression.

Usage:
    python3 origin_main.py \
        --dataset_dir_name full_training_mixed_dataset_EEG_elec_20 \
        --EEG_elec 20 \
        --num_electrodes 20 \
        --epochs 150 \
        --batch_size 32
"""

import os
import torch
import numpy as np
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

from modules.nets.origin_sep_nets import OriginRegressionModel
from modules.parse_args import parse_main
from modules.utils import get_loaders


def main():
    # ── Parse args + build datasets + DGL graph ───────────────────────────────
    # parse_main() handles all dataset loading, graph construction, and
    # arg parsing — same as swaroop_main.py. Task flag is passed via --task 5.
    datasets, args, DGL_g = parse_main()

    print(args)
    print(f"Train size: {len(datasets[0])}  |  elec={args.num_electrodes}")

    train_loader, test_loader, val_loader = get_loaders(args, datasets)
    print(f"Batches — train:{len(train_loader)}  test:{len(test_loader)}  val:{len(val_loader)}")

    # Move DGL graph to GPU if available
    if args.gpus > 0:
        DGL_g = DGL_g.to(torch.device('cuda', 0))
        print("DGL graph moved to GPU.")

    # ── Model ─────────────────────────────────────────────────────────────────
    model = OriginRegressionModel(
        g=DGL_g,
        args=args,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
    )
    print("Model created.")

    # ── Callbacks ─────────────────────────────────────────────────────────────
    checkpoint_dir = os.path.join(args.checkpoint_path_save, '{epoch_val_loss:.3f}')
    checkpointing = ModelCheckpoint(
        dirpath=checkpoint_dir,
        verbose=True,
        save_top_k=1,           # save best model only
        monitor='val_loss',
        mode='min',
    )

    early_stopping = EarlyStopping(
        monitor='val_loss',
        mode='min',
        patience=args.decay_patience,   # use decay_patience for consistency with Task 3
    )

    # ── Trainer ───────────────────────────────────────────────────────────────
    trainer = pl.Trainer(
        default_root_dir=args.log_path,
        fast_dev_run=args.fast_dev_run,
        devices=args.gpus,
        accelerator='gpu' if args.gpus > 0 else 'cpu',
        num_nodes=args.nodes,
        min_epochs=5,
        max_epochs=args.epochs,
        strategy='ddp_find_unused_parameters_true' if args.gpus > 1 else 'auto',
        callbacks=[checkpointing, early_stopping],
    )

    # ── Train ─────────────────────────────────────────────────────────────────
    print("Starting origin regression training ─────────────────────────────")
    trainer.fit(model)

    # ── Test with best checkpoint ─────────────────────────────────────────────
    if len(checkpointing.best_k_models) == 1:
        path = list(checkpointing.best_k_models.keys())[0]
        print(f"Loading best checkpoint: {path}")
        trainer.test(ckpt_path=path)
    else:
        trainer.test(model)

    # ── Final metrics ─────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  ORIGIN REGRESSION — TEST RESULTS")
    print("="*60)

    if model.test_labels_pred:
        preds = torch.cat(model.test_labels_pred, dim=0)   # (N, 2)
        trues = torch.cat(model.test_labels_true, dim=0)   # (N, 2)

        # Per-axis errors
        ax_err = torch.abs(preds[:, 0] - trues[:, 0])
        ay_err = torch.abs(preds[:, 1] - trues[:, 1])

        # Euclidean distance error
        euclidean_err = torch.sqrt(((preds - trues) ** 2).sum(dim=1))

        # Normalized Euclidean Error
        target_mag = torch.sqrt((trues ** 2).sum(dim=1)).clamp(min=1e-6)
        ne = euclidean_err / target_mag

        print(f"  alphax  MAE : {ax_err.mean():.4f} ± {ax_err.std():.4f} deg")
        print(f"  alphay  MAE : {ay_err.mean():.4f} ± {ay_err.std():.4f} deg")
        print(f"  Euclidean   : {euclidean_err.mean():.4f} ± {euclidean_err.std():.4f} deg")
        print(f"  NE%%         : {ne.mean()*100:.2f}%% ± {ne.std()*100:.2f}%%")
        print("="*60 + "\n")

        # Save predictions for analysis
        save_path = os.path.join(args.checkpoint_path_save, 'origin_predictions.pt')
        torch.save({'preds': preds, 'trues': trues}, save_path)
        print(f"  Predictions saved → {save_path}")


if __name__ == '__main__':
    main()