import pytorch_lightning as pl
from modules.nets.sep_nets import end2end_single_task
from modules.parse_args import parse_main
from modules.utils import get_loaders
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
import os
import numpy as np

datasets, args, DGL_g, weight_balancing = parse_main()
train_loader, test_loader, val_loader = get_loaders(args, datasets)

model = end2end_single_task(
                    DGL_g,
                    args,
                    weight_balancing,
                    train_loader,
                    val_loader,
                    test_loader
                    )

# Define callback functions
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

# Train and test
trainer.fit(model)

# Find the checkpoint with lowest loss
if len(checkpointing.best_k_models)==1:
    path = list(checkpointing.best_k_models.keys())[0]
    print('Loading best checkpoint from '+path+'.')
    trainer.test(ckpt_path=path)
elif len(checkpointing.best_k_models)==0:
    trainer.test(model)
else:
    exit(1)
