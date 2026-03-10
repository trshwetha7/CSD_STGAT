# attention_supervised_main.py
"""
Training entry point for attention-supervised CSD origin regression.
Mirrors origin_main.py but uses AttentionSupervisedModel.

Key hyperparameters:
    --lambda_attn   weight for attention supervision loss (default 0.5)
    --attn_temp     softmax temperature for target attention (default 15.0)
                    lower = more peaked (stricter supervision)
                    higher = softer (gentler guidance)
"""

import os
import torch
import numpy as np
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

from modules.nets.attention_supervised_nets import AttentionSupervisedModel
from modules.parse_args import parse_main
from modules.utils import get_loaders


def main():
    datasets, args, DGL_g = parse_main()

    print(args)
    print(f"Train size: {len(datasets[0])}  |  elec={args.num_electrodes}")
    print(f"lambda_attn={getattr(args, 'lambda_attn', 0.5)}  attn_temp={getattr(args, 'attn_temp', 15.0)}")

    train_loader, test_loader, val_loader = get_loaders(args, datasets)

    if args.gpus > 0:
        DGL_g = DGL_g.to(torch.device('cuda', 0))

    model = AttentionSupervisedModel(
        g=DGL_g,
        args=args,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
    )

    checkpoint_dir = os.path.join(args.checkpoint_path_save, '{epoch_val_loss:.3f}')
    checkpointing = ModelCheckpoint(
        dirpath=checkpoint_dir,
        verbose=True,
        save_top_k=1,
        monitor='val_loss',
        mode='min',
    )
    early_stopping = EarlyStopping(
        monitor='val_loss',
        mode='min',
        patience=args.decay_patience,
    )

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

    print("Starting attention-supervised training ──────────────────────────")
    trainer.fit(model)

    if len(checkpointing.best_k_models) == 1:
        path = list(checkpointing.best_k_models.keys())[0]
        trainer.test(ckpt_path=path)
    else:
        trainer.test(model)

    # ── Final metrics ─────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("  ATTENTION-SUPERVISED REGRESSION — TEST RESULTS")
    print("="*60)

    if model.test_labels_pred:
        preds = torch.cat(model.test_labels_pred, dim=0)
        trues = torch.cat(model.test_labels_true, dim=0)

        ax_err = torch.abs(preds[:, 0] - trues[:, 0])
        ay_err = torch.abs(preds[:, 1] - trues[:, 1])
        euclidean_err = torch.sqrt(((preds - trues) ** 2).sum(dim=1))
        target_mag = torch.sqrt((trues ** 2).sum(dim=1)).clamp(min=1e-6)
        ne = euclidean_err / target_mag

        print(f"  alphax  MAE : {ax_err.mean():.4f} ± {ax_err.std():.4f} deg")
        print(f"  alphay  MAE : {ay_err.mean():.4f} ± {ay_err.std():.4f} deg")
        print(f"  Euclidean   : {euclidean_err.mean():.4f} ± {euclidean_err.std():.4f} deg")
        print(f"  NE%%         : {ne.mean()*100:.2f}%% ± {ne.std()*100:.2f}%%")
        print("="*60)

        save_path = os.path.join(args.checkpoint_path_save, 'attn_supervised_predictions.pt')
        torch.save({'preds': preds, 'trues': trues}, save_path)
        print(f"  Predictions saved → {save_path}")

        # ── Comparison with direct regression baseline ─────────────────────
        baseline_path = "checkpoints/origin_regression/elec_20/origin_predictions.pt"
        if os.path.exists(baseline_path):
            baseline = torch.load(baseline_path)
            b_preds = baseline['preds']
            b_trues = baseline['trues']
            b_eucl  = torch.sqrt(((b_preds - b_trues)**2).sum(dim=1))
            b_mag   = torch.sqrt((b_trues**2).sum(dim=1)).clamp(min=1e-6)
            b_ne    = (b_eucl / b_mag).mean() * 100

            print(f"\n  COMPARISON (elec_20):")
            print(f"  Direct Regression NE%%      : {b_ne:.2f}%%")
            print(f"  Attn-Supervised NE%%        : {ne.mean()*100:.2f}%%")
            delta = ne.mean()*100 - b_ne
            print(f"  Delta                      : {delta:+.2f}%% ({'worse' if delta > 0 else 'better'})")
            print("="*60)


if __name__ == '__main__':
    main()