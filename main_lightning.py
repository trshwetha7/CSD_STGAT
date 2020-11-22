import pytorch_lightning as pl
from modules.nets.sep_nets import end2end_single_task
from modules.parse_args import parse_main
from modules.utils import get_loaders
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
import os
from sklearn.metrics import cohen_kappa_score, confusion_matrix
import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix

datasets, args, DGL_g = parse_main()
train_loader, test_loader, val_loader = get_loaders(args, datasets)

if not args.test_only:
    if args.resume_training:
        model = end2end_single_task.load_from_checkpoint(args.checkpoint_path_load, 
                    g=DGL_g,
                    args2=args,
                    temporal_label_only=False,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    test_loader=test_loader)
        if args.net == 'pna':
            model.update_avg_d(DGL_g)
        if args.temporal_label_only:
            model.add_aggregation_layer()
    else:
        model = end2end_single_task(
                g=DGL_g,
                args=args,
                train_loader=train_loader,
                val_loader=val_loader,
                test_loader=test_loader
                )

    # Define checkpointing callback function
    checkpointing = ModelCheckpoint(filepath=os.path.join(args.checkpoint_path_save, '{epoch_val_loss:.3f}'),
                                    verbose=True,
                                    save_top_k=1)

    # Define trainer
    trainer = pl.Trainer(default_root_dir=args.log_path,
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

    path = args.checkpoint_path_load
    model = end2end_single_task.load_from_checkpoint(path, g=DGL_g, test_loader=test_loader)
    print('Loading checkpoint from '+path+'.')

    if args.net == 'pna' and args.update_avg_d:
        model.update_avg_d(DGL_g)

    trainer.test(model=model)

    if args.task <= 1:
        # Measure performance on test
        preds = []
        true = []
        for item in model.test_labels_pred:
            preds.append(item.flatten().tolist())
        for item in model.test_labels_true:
            true.append(item.flatten().tolist())
        preds = np.array(preds).flatten()
        true = np.array(true).flatten()
        print('Cohen Kappa score is: \n', cohen_kappa_score(preds, true))
        print('standard error is: \n', preds.std()/(preds.shape[0]*preds.shape[1]))
        conf_mtx = confusion_matrix(true, preds)
        print('Confusion matrix: \n', conf_mtx)
        print('False positive: \n', conf_mtx[0,1]/(conf_mtx[0,0]+conf_mtx[0,1]))
    else:
        pass
