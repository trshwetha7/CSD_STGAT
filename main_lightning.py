import pytorch_lightning as pl
from modules.nets.sep_nets import end2end_single_task
from modules.parse_args import parse_main
from modules.utils import get_loaders
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
import os
import numpy as np

datasets, args, DGL_g = parse_main()
train_loader, test_loader, val_loader = get_loaders(args, datasets)

if not args.test_only:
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
                                    save_top_k=1)

    # Define trainer
    trainer = pl.Trainer(auto_scale_batch_size='power' if args.auto_find_batch_size else False,
                        default_root_dir=args.log_path,
                        fast_dev_run=args.fast_dev_run,
                        gpus=args.gpus,
                        num_nodes=args.nodes,
                        min_epochs=5,
                        max_epochs=args.epochs,
                        distributed_backend='ddp' if args.gpus>0 else None,
                        checkpoint_callback=checkpointing)

    # Train
    trainer.fit(model)

    # Find the checkpoint with lowest val loss and test
    if len(checkpointing.best_k_models)==1:
        path = list(checkpointing.best_k_models.keys())[0]
        print('Loading best checkpoint from '+path+'.')
        trainer.test(ckpt_path=path)
    elif len(checkpointing.best_k_models)==0:
        trainer.test(model)
    else:
        exit(1)

else:
    # Dummy trainer
    trainer = pl.Trainer(checkpoint_callback=False,
                        logger=False,
                        gpus=args.gpus,
                        num_nodes=args.nodes,
                        distributed_backend='ddp' if args.gpus>0 else None)

    path = args.checkpoint_path
    model = end2end_single_task.load_from_checkpoint(path, g=DGL_g, test_loader=test_loader)

    print('Loading checkpoint from '+path+'.')
    trainer.test(model=model)

# To test:
# python main_lightning.py --task 0 \
#         --dataset_dir_name full_training_mixed_dataset_EEG_elec_20 \
#         --test_dataset generic_perf_mixed_dataset_EEG_elec_20  \
#         --val_dataset generic_val_mixed_dataset_EEG_elec_20  \
#         --EEG_elec 20   \
#         --checkpoint_path runs/elec20_task0_trial17_layer3_hid136_lr0.0001_netpna_extMS_resnet_wtdc0.0015_neigh2/checkpoint/epoch_val_loss=0.187.ckpt  \
#         --test_only