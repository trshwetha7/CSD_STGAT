import pytorch_lightning as pl
from modules.nets.sep_nets import end2end_single_task
from modules.parse_args import parse_main
from modules.utils import get_loaders
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint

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
early_stopping = EarlyStopping(monitor='val_loss', patience=5)
checkpoint_trail = '/{epoch:02d}-{val_loss:.2f}'
checkpointing = ModelCheckpoint(monitor='val_loss',
                                filepath=args.checkpoint_path+checkpoint_trail)

# Define trainer
trainer = pl.Trainer(auto_scale_batch_size='power' if args.auto_find_batch_size else False,
                     default_root_dir=args.log_path,
                     fast_dev_run=args.fast_dev_run,
                     gpus=args.gpus,
                     num_nodes=args.nodes,
                     max_epochs=args.epochs,
                     min_epochs=10,
                     distributed_backend='ddp' if args.gpus>0 else None,
                     callbacks=[early_stopping],
                     checkpoint_callback=checkpointing)

# Train and test
trainer.fit(model)
trainer.test(model)
