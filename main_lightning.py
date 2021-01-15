import pytorch_lightning as pl
from modules.nets.sep_nets import end2end_single_task
from modules.parse_args import parse_main
from modules.utils import get_loaders, standard_error_kappa
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
import os
from sklearn.metrics import cohen_kappa_score, confusion_matrix
import numpy as np
import torch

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

        pred_torch = torch.tensor(preds).transpose(0, -1)
        true_torch = torch.tensor(true).transpose(0, -1)

        # The actual predictions (Nodewise)
        pred_torch = pred_torch.reshape(args.EEG_elec, -1)
        true_torch = true_torch.reshape(args.EEG_elec, -1)

        # Individual elec temporal result
        individual_time_pred_labels = torch.zeros(pred_torch.shape[0], pred_torch.shape[1]-1)
        individual_time_true_labels = torch.zeros(pred_torch.shape[0], pred_torch.shape[1]-1)
        for time_ind in range(pred_torch.shape[1]-1):
            for elec_id in range(pred_torch.shape[0]):
                if pred_torch[elec_id, time_ind] and pred_torch[elec_id, time_ind]:
                    individual_time_pred_labels[elec_id, time_ind] = 1
                if true_torch[elec_id, time_ind] and true_torch[elec_id, time_ind]:
                    individual_time_true_labels[elec_id, time_ind] = 1

        time_preds = np.array(individual_time_pred_labels).flatten()
        time_true = np.array(individual_time_true_labels).flatten()
        print('Individual Temporal Cohen Kappa score is: \n', cohen_kappa_score(time_preds, time_true))
        conf_mtx = confusion_matrix(time_true, time_preds)
        print('Individual Temporal Kappa standard error is: \n', standard_error_kappa(conf_mtx))
        print('Individual Temporal Confusion matrix: \n', conf_mtx)
        print('Individual Temporal False positive: \n', conf_mtx[0,1]/(conf_mtx[0,0]+conf_mtx[0,1]))

        # Whole Cap temporal result
        elec_threshold = 3
        time_pred_labels = torch.zeros((pred_torch.shape[-1],))
        time_true_labels = torch.zeros((pred_torch.shape[-1],))
        for time_ind in range(pred_torch.shape[1]-1):
            elec_count_true = 0
            elec_count_pred = 0
            for elec_id in range(pred_torch.shape[0]):
                if pred_torch[elec_id, time_ind] and pred_torch[elec_id, time_ind]:
                    elec_count_pred += 1
                if true_torch[elec_id, time_ind] and true_torch[elec_id, time_ind]:
                    elec_count_true += 1
            if elec_count_true >= elec_threshold: time_true_labels[time_ind] = 1
            if elec_count_pred >= elec_threshold: time_pred_labels[time_ind] = 1

        transition_start = [0]
        transision_end = []
        for time_ind in range(len(time_true_labels)-1):
            if time_true_labels[time_ind] and not time_true_labels[time_ind+1]:
                transision_end.append(time_ind)
            if not time_true_labels[time_ind] and time_true_labels[time_ind+1]:
                transition_start.append(time_ind+1)

        agree = time_pred_labels == time_true_labels
        chunks_indicator = torch.zeros((len(transition_start),))
        for chunk_id in range(len(transition_start)):
            chunks_indicator[chunk_id] = 1 in agree[transition_start[chunk_id]:transision_end[chunk_id]+1]
        print('Chunks hit indicator: ', chunks_indicator)
        print('Chunks hit score: ', chunks_indicator.mean())

        time_preds = np.array(time_pred_labels).flatten()
        time_true = np.array(time_true_labels).flatten()
        print('Temporal Cohen Kappa score is: \n', cohen_kappa_score(time_preds, time_true))
        conf_mtx = confusion_matrix(time_true, time_preds)
        print('Temporal Kappa standard error is: \n', standard_error_kappa(conf_mtx))
        print('Temporal Confusion matrix: \n', conf_mtx)
        print('Temporal False positive: \n', conf_mtx[0,1]/(conf_mtx[0,0]+conf_mtx[0,1]))

        preds = np.array(preds).flatten()
        true = np.array(true).flatten()
        print('Cohen Kappa score is: \n', cohen_kappa_score(preds, true))
        conf_mtx = confusion_matrix(true, preds)
        print('Kappa standard error is: \n', standard_error_kappa(conf_mtx))
        print('Confusion matrix: \n', conf_mtx)
        print('False positive: \n', conf_mtx[0,1]/(conf_mtx[0,0]+conf_mtx[0,1]))


        # These are the temporal labels you can use
        time_pred_labels
        time_true_labels
        # The actual predictions (Nodewise)
        pred_torch
        true_torch
        
        
    else:
        pass
