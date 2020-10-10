import optuna
import pytorch_lightning as pl
from modules.nets.sep_nets import end2end_single_task
from modules.parse_args import parse_main
from modules.utils import get_loaders
from modules.exp_utils import alter_arg_01, alter_arg_2, alter_arg_34
from pytorch_lightning.callbacks import ModelCheckpoint
from optuna.integration import PyTorchLightningPruningCallback
import os
import numpy as np
import torch

datasets, args, DGL_g = parse_main()

if args.task <= 1:
    alter_args = alter_arg_01
elif args.task == 2:
    alter_args = alter_arg_2
else:
    alter_args = alter_arg_34

def objective(trial, args):
    # Get the hparams suggested by optuna
    args = alter_args(trial, args)

    # Create a new adj
    g_params = datasets[0].g_params
    g_params['n_neighb'] = args.n_neighb
    datasets[0].adj = datasets[0].create_adj(g_params)
    DGL_g = datasets[0].get_dgl_graph()

    # Create the new dataset
    train_loader, test_loader, val_loader = get_loaders(args, datasets)
    model = end2end_single_task(
                        DGL_g,
                        args,
                        train_loader,
                        val_loader,
                        test_loader
                        )

    # Define checkpointing callback function
    checkpointing = ModelCheckpoint(filepath=os.path.join(args.checkpoint_path, '{epoch_val_loss:.3f}'),
                                    verbose=True,
                                    save_top_k=1) # Only store best model

    # Define trainer
    trainer = pl.Trainer(default_root_dir=args.log_path,
                        fast_dev_run=args.fast_dev_run,
                        gpus=args.gpus,
                        num_nodes=args.nodes,
                        min_epochs=5,
                        max_epochs=args.epochs,
                        distributed_backend='ddp' if args.gpus>0 else None,
                        checkpoint_callback=checkpointing,
                        early_stop_callback=PyTorchLightningPruningCallback(
                                                    trial,
                                                    monitor='epoch_val_loss'))

    # Train and test
    trainer.fit(model)

    # Find the minimum epoch validation loss
    all_val_res = model.val_losses
    for i in range(len(all_val_res)):
        all_val_res[i] = torch.tensor(all_val_res[i]).mean()

    # Test
    path = list(checkpointing.best_k_models.keys())[0]
    print('Loading best checkpoint from '+path+'.')
    trainer.test(ckpt_path=path)
    return torch.min(torch.tensor(all_val_res))

# If a study already exists, load that one
study_name = 'study_task{}_elec{}'.format(args.task, args.EEG_elec)
if not os.path.exists('studies/{}.db'.format(study_name)):
    study = optuna.create_study(
            direction='minimize', 
            study_name=study_name,
            storage='sqlite:///studies/{}.db'.format(study_name)
        )
else:
    study = optuna.load_study(
        study_name=study_name,
        storage='sqlite:///studies/{}.db'.format(study_name)
    )
study.optimize(lambda trial: objective(trial, args), n_trials=50)
