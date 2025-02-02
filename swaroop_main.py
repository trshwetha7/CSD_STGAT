import pytorch_lightning as pl
from modules.nets.swaroop_sep_nets import end2end_single_task_v2
from modules.parse_args import parse_main
from modules.utils import get_loaders, standard_error_kappa
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
import os
from sklearn.metrics import cohen_kappa_score, confusion_matrix
import numpy as np
import torch
import time
from modules.utils import get_support
from scipy.io import savemat


def main():
    datasets, args, DGL_g = parse_main()
    print(args)
    print('train_dataset', len(datasets[0]))
    train_loader, test_loader, val_loader = get_loaders(args, datasets)
    print(len(train_loader), len(test_loader), len(val_loader))
    # Define model
    if not args.test_only:  # If "test_only" is specified, will only load the checkpoints and test (and val if available).
        if args.resume_training:    # args.resume_training = True   # Training task - resumed
            model = end2end_single_task_v2.load_from_checkpoint(args.checkpoint_path_load,                         
                        g=DGL_g,
                        args2=args,                                                            
                        temporal_label_only=False,
                        train_loader=train_loader,
                        val_loader=val_loader,
                        test_loader=test_loader)


            if args.net == 'pna':          
                model.update_avg_d(DGL_g)   # If specified, will update the avg_d field in pna nets.
            if args.temporal_label_only:    
                model.add_aggregation_layer()
        else:   # args.resume_training = False  # Training task
            model = end2end_single_task_v2(
                    g=DGL_g,
                    args=args,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    test_loader=test_loader
                    )
            print("model created")
        # Define checkpointing callback function
        # checkpointing = ModelCheckpoint(filepath=os.path.join(args.checkpoint_path_save, '{epoch_val_loss:.3f}'),
        #                                 verbose=True,
        #                                 save_top_k=1)   # the best k=1 models according to the quantity monitored will be saved
        #                                                 # every_n_epochs = None (default value): save a checkpoint at the end of every epoch

        checkpointing = ModelCheckpoint(
            dirpath=args.checkpoint_path_save,
            filename='{epoch_val_loss:.3f}',
            verbose=True,
            save_top_k=1,
            monitor="val_loss",
            mode="min"        # the best k=1 models according to the quantity monitored will be saved
        )                     # every_n_epochs = None (default value): save a checkpoint at the end of every epoch

        # # Define trainer
        # trainer = pl.Trainer(default_root_dir=args.log_path,    # The path to store the tensorboardx log.
        #                     fast_dev_run=args.fast_dev_run,     # set True: runs 1 train, val, test batch and program ends. https://pytorch-lightning.readthedocs.io/en/stable/common/debugging.html
        #                     gpus=args.gpus,
        #                     num_nodes=args.nodes,               
        #                     min_epochs=5,
        #                     max_epochs=args.epochs,             
        #                     distributed_backend='ddp' if args.gpus > 0 else None,  
        #                     checkpoint_callback=checkpointing,
        #                     callbacks=[EarlyStopping(monitor="val_loss", mode="min", patience=5)],  
        #                     weights_summary='top')   # shorten epochs
        # Define trainer
        trainer = pl.Trainer(
            default_root_dir=args.log_path,  # The path to store the tensorboardx log.
            fast_dev_run=args.fast_dev_run,  # Set True: runs 1 train, val, test batch and program ends.
            gpus=args.gpus,
            num_nodes=args.nodes,
            min_epochs=5,
            max_epochs=args.epochs,
            strategy='ddp' if args.gpus > 0 else None,  # Replace 'distributed_backend' with 'strategy'
            callbacks=[EarlyStopping(monitor="val_loss", mode="min", patience=5), checkpointing]
            # weights_summary='top'
        )

        
        print("Straing training -----------------")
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

    else:   # the user specify test_only in this condition (=returns True in args.test_only)    # Test task
        # Dummy trainer
        trainer = pl.Trainer(callbacks=[],    
                            logger=False,
                            gpus=args.gpus,
                            num_nodes=args.nodes,
                            strategy='ddp' if args.gpus>0 else None) 

        path = args.checkpoint_path_load
        model = end2end_single_task_v2.load_from_checkpoint(path, g=DGL_g, test_loader=test_loader)
        print('Loading checkpoint from '+path+'.')


        if args.net == 'pna' and args.update_avg_d:
            model.update_avg_d(DGL_g)

        # Reshape test data to (EEG_elec, -1)
        test_data = []
        for batch in test_loader:
            test_data.append(batch[0].squeeze().tolist())

        test_data = torch.tensor(test_data)
        test_data = torch.tensor(test_data).transpose(0, 1)
        test_data = test_data.reshape(args.EEG_elec, -1)
        print('Reshaped test_data', test_data, test_data.shape)
        ## "Test data" (for saving/ visualization)
        test_data_np = test_data.detach().cpu().numpy()




        # Average inference time calculation  (arg.predction & batch_size=1)
        if args.prediction and args.task <= 1:
            print('Calculating average inference time ...')
            threshold_pos = 0.75
            inference = []
            for batch in test_loader:
                model.eval()
                t0 = time.time()
                output = model(batch[0])
                output = torch.gt(output[:, 1] - output[:, 0], threshold_pos - 0.5)
                estimate = time.time() - t0
                inference.append(estimate)
            print('Average inference time', sum(inference) / len(inference))

        if args.prediction and args.task >= 3:
            inference = []
            for batch in test_loader:
                t0 = time.time()
                model.eval()
                output = model(batch[0])
                support = get_support(args)
                output = (output * support.repeat(output.shape[0], 1)).sum(dim=1, keepdim=True)
                estimate = time.time() - t0
                inference.append(estimate)
            print('Average inference time', sum(inference) / len(inference))

        trainer.test(model=model)

        # TODO: if args.task == 2 (origin prediction)

        if args.task == 3:
            preds = []
            true = []
            for item in model.test_labels_pred:
                preds.append(item.flatten().tolist())
            
            for item in model.test_labels_true:
                true.append(item.flatten().tolist())

            pred_torch = torch.tensor(preds).transpose(0, -1)
            true_torch = torch.tensor(true).transpose(0, -1)

            # task 3 is a regression task
            mse = torch.nn.MSELoss()
            loss = torch.sqrt(mse(pred_torch, true_torch))
            print('rmse:', loss.item())
            print('----------------------------')
            print(true_torch.shape)
            print("labels", true_torch)
            
            print('----------------------------')
            print(pred_torch.shape)
            print("preds", pred_torch)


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


            #### Individual Electrode temporal result
            individual_time_pred_labels = torch.zeros(pred_torch.shape[0], pred_torch.shape[1]-1)   # pred_torch.shape[0] = dimension of args.EEG_elec
            individual_time_true_labels = torch.zeros(pred_torch.shape[0], pred_torch.shape[1]-1)   
            for time_ind in range(pred_torch.shape[1]-1):      
                for elec_id in range(pred_torch.shape[0]):
                    if pred_torch[elec_id, time_ind] and pred_torch[elec_id, time_ind]:     
                        individual_time_pred_labels[elec_id, time_ind] = 1
                    if true_torch[elec_id, time_ind] and true_torch[elec_id, time_ind]:
                        individual_time_true_labels[elec_id, time_ind] = 1


            ## "STGAT output binary predictions" (for saving/ visualization)
            individual_time_pred_labels_np = individual_time_pred_labels.detach().cpu().numpy()
            individual_time_true_labels_np = individual_time_true_labels.detach().cpu().numpy()


            ## Calculate Spatial-Temporal Metrics
            time_preds = np.array(individual_time_pred_labels).flatten()
            time_true = np.array(individual_time_true_labels).flatten()
            print('Calculating Spatial-Temporal metrics...')
            print('Spatial-Temporal Cohen Kappa score is: \n', cohen_kappa_score(time_preds, time_true))
            conf_mtx = confusion_matrix(time_true, time_preds)
            print('Spatial-Temporal Kappa standard error is: \n', standard_error_kappa(conf_mtx))
            print('Spatial-Temporal Confusion matrix: \n', conf_mtx)
            print('Spatial-Temporal False positive: \n', conf_mtx[0,1]/(conf_mtx[0,0]+conf_mtx[0,1]))
            print('\n')


            #### Whole Cap temporal result  
            ### Stitching Process
            ## 1. Prune at each electrode with a overlapping sliding window of 10 mins (for prediction)
            time_pred_labels = torch.zeros((args.EEG_elec, pred_torch.shape[-1]-1))     
            time_true_labels = torch.zeros((args.EEG_elec, true_torch.shape[-1]-1))     # pred_torch.shape[-1] = dimension for time feature
            for elec_id in range(pred_torch.shape[0]):
                # slide with overlapping 10min window
                for time_ind in range(pred_torch.shape[1] - 1):
                    # prune for pred
                    if pred_torch[elec_id, time_ind] and pred_torch[elec_id, time_ind+1]:
                        time_pred_labels[elec_id, time_ind] = 1
                    # don't prune for true
                    if true_torch[elec_id, time_ind] and true_torch[elec_id, time_ind]:
                        time_true_labels[elec_id, time_ind] = 1
            # print('time_pred_labels: ', time_pred_labels, time_pred_labels.shape)  # time_pred_labels.shape = (EEG_elec, time step)
            # print('time_true_labels: ', time_true_labels, time_true_labels.shape)  # time_true_labels.shape = (EEG_elec, time step)


            ## "Post-stitching label" (for saving/ visualization)
            time_pred_labels_np = time_pred_labels.detach().cpu().numpy()
            time_true_labels_np = time_true_labels.detach().cpu().numpy()


            ## Calculate Spatial-Temporal Metrics (after stitching across time, at each electrode) (Note: this metric is not used in the STGAT paper)
            time_preds = np.array(time_pred_labels).flatten()
            time_true = np.array(time_true_labels).flatten()   # if comment this line, then post-stitching TN -electrode (2022/10/19)
            print('Calculating Spatial-Temporal metrics (after stitching across time, at each electrode)...')
            print('Temporal Cohen Kappa score is: \n', cohen_kappa_score(time_preds, time_true))
            conf_mtx = confusion_matrix(time_true, time_preds)
            print('Temporal Kappa standard error is: \n', standard_error_kappa(conf_mtx))
            print('Temporal Confusion matrix: \n', conf_mtx)
            print('Temporal False positive: \n', conf_mtx[0,1]/(conf_mtx[0,0]+conf_mtx[0,1]))
            print('\n')


            ## 2. Get the union at each timestep across all eletrodes to obtain the Global Temporal Label (new stitching method: uncomment different lines for different width ranges)
            elec_threshold = 1
            global_temporal_pred_labels = torch.zeros((time_pred_labels.shape[-1],))
            global_temporal_true_labels = torch.zeros((time_true_labels.shape[-1],))
            #global_temporal_pred_labels = torch.zeros((individual_time_pred_labels.shape[-1],))   # use this for CSD width < 3.5cm (directly take global union on predictions)
            #global_temporal_true_labels = torch.zeros((individual_time_true_labels.shape[-1],))   # use this for CSD width < 3.5cm (directly take global union on predictions)
            for time_ind in range(time_pred_labels.shape[-1]):
            #for time_ind in range(individual_time_pred_labels.shape[-1]):          # use this for CSD width < 3.5cm (directly take global union on predictions)
                elec_count_pred = 0
                elec_count_true = 0
                for elec_id in range(pred_torch.shape[0]):
                    if time_pred_labels[elec_id, time_ind] and time_pred_labels[elec_id, time_ind]:
                    #if individual_time_pred_labels[elec_id, time_ind] and individual_time_pred_labels[elec_id, time_ind]:   # use this for CSD width < 3.5cm (directly take global union on predictions)
                        elec_count_pred += 1
                    if time_true_labels[elec_id, time_ind] and time_true_labels[elec_id, time_ind]:
                    #if individual_time_true_labels[elec_id, time_ind] and individual_time_true_labels[elec_id, time_ind]:   # use this for CSD width < 3.5cm (directly take global union on predictions)
                        elec_count_true += 1
                if elec_count_pred >= elec_threshold: global_temporal_pred_labels[time_ind] = 1
                if elec_count_true >= elec_threshold: global_temporal_true_labels[time_ind] = 1
            global_temporal_pred_labels_np = global_temporal_pred_labels.detach().cpu().numpy()


            ## 2.1 Prune the Global Temporal prediction labels at each time step -> "post-stitching temporal label"
            global_temporal_pred_pruned_labels = torch.zeros(len(global_temporal_pred_labels))
            for time_ind in range(len(global_temporal_pred_labels) - 1):
                if global_temporal_pred_labels[time_ind] and global_temporal_pred_labels[time_ind + 1]:
                    global_temporal_pred_pruned_labels[time_ind] = 1

            ## "Post-stitching temporal label" (for saving/ visualization)
            global_temporal_pred_pruned_labels_np = global_temporal_pred_pruned_labels.detach().cpu().numpy()
            global_temporal_true_labels_np = global_temporal_true_labels.detach().cpu().numpy()

            vis_labels = {
                'test_data': test_data_np,
                'st_pred': individual_time_pred_labels_np,
                'st_true': individual_time_true_labels_np,
                'time_pred': time_pred_labels_np,
                'time_true': time_true_labels_np,
                'global_pred': global_temporal_pred_labels_np,
                'global_pred_pruned': global_temporal_pred_pruned_labels_np,
                'global_true': global_temporal_true_labels_np
            }
            #savemat("time_pred_task0_elec20_fp_02_v2.mat", vis_labels)


            ### Temporal Metrics (sliding window technique)
            ## FPR (FP/ (TN+FP)) -> the corresponding time interval (i.e., [T0-5min, T1+5min]) slides through ground truth
            FP = 0
            TN = 0
            global_temporal_pred_pruned_labels_pad = torch.nn.functional.pad(global_temporal_pred_pruned_labels, (1,1), 'constant', 0)
            global_temporal_true_labels_pad = torch.nn.functional.pad(global_temporal_true_labels, (1,1), 'constant', 0)
            for time_ind in range(1, len(global_temporal_pred_pruned_labels_pad)-1):
                # FP: pred = 1 & corresponding interval in GT has no SD
                if global_temporal_pred_pruned_labels_pad[time_ind]==1 and (global_temporal_true_labels_pad[time_ind - 1]==0 and global_temporal_true_labels_pad[time_ind]==0 and global_temporal_true_labels_pad[time_ind + 1]==0):
                    FP += 1
                # TN: pred = 0 & corresponding interval in GT has no SD
                if global_temporal_pred_pruned_labels_pad[time_ind]==0 and (global_temporal_true_labels_pad[time_ind - 1]==0 and global_temporal_true_labels_pad[time_ind]==0 and global_temporal_true_labels_pad[time_ind + 1]==0):
                    TN += 1
            ## TPR (TP/ (TP+FN)) -> the corresponding time interval (i.e., [T0-5min, T1+5min]) slides through prediction
            TP = 0
            FN = 0
            for time_ind in range(1, len(global_temporal_pred_pruned_labels_pad)-1):
                # TP: GT = 1 & corresponding interval in prediction has at least one SD
                if global_temporal_true_labels_pad[time_ind] == 1 and (global_temporal_pred_pruned_labels_pad[time_ind - 1] == 1 or global_temporal_pred_pruned_labels_pad[time_ind] == 1 or global_temporal_pred_pruned_labels_pad[time_ind + 1] == 1):
                    TP += 1
                # FN: GT = 1 & corresponding interval in prediction has no SD
                if global_temporal_true_labels_pad[time_ind] == 1 and (global_temporal_pred_pruned_labels_pad[time_ind - 1] == 0 and global_temporal_pred_pruned_labels_pad[time_ind] == 0 and global_temporal_pred_pruned_labels_pad[time_ind + 1] == 0):
                    FN += 1
            print('Calculating Temporal metrics (with sliding window technique)...')
            print('Temporal False positive rate: \n', (FP / (TN + FP)))
            print('Temporal True positive rate: \n', (TP / (TP + FN)))
            print('\n')



            preds = np.array(preds).flatten()
            true = np.array(true).flatten()
            print('Calculating Original Data metrics...')
            print('Cohen Kappa score is: \n', cohen_kappa_score(preds, true))
            conf_mtx = confusion_matrix(true, preds)
            print('Kappa standard error is: \n', standard_error_kappa(conf_mtx))
            print('Confusion matrix: \n', conf_mtx)
            print('False positive: \n', conf_mtx[0,1]/(conf_mtx[0,0]+conf_mtx[0,1]))
            print('\n')

            # These are the temporal labels you can use
            time_pred_labels
            time_true_labels
            # The actual predictions (Nodewise)
            pred_torch
            true_torch


        else:


            pass


if __name__ == '__main__':
    main()
