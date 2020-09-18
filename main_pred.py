import torch
import numpy as np
import random
import argparse
from torch.utils.data import DataLoader
from torch.optim import Adam
import torch.nn.functional as F
import signal
from tensorboardX import SummaryWriter

import os
import shutil
from modules.utils import print_progress_bar, train_model, test_model, val_model, k_fold, load_sensor_loc, save_checkpoint, load_checkpoint
from modules.parse_args import parse_main
import time

from modules.nets.end2end import end2end_model_mk2
from modules.nets.sep_nets import end2end_single_task

os.nice(20)

"""
Parse input and load the dataset
"""
datasets, arg_dict = parse_main()
args = arg_dict['args']
classes = arg_dict['classes']
DGL_g = arg_dict['DGL_g']

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

log_path = args.log_path
if not os.path.exists(log_path):
    # Keep writing into existing logs
    os.makedirs(log_path)
writer = SummaryWriter(log_path)  # Writer for logging tensorboard
if args.task <= 1:
    writer_all = SummaryWriter('runs/all') 
else:
    writer_all = SummaryWriter('runs/all_est') 

net_struct = {
    'task': args.task,
    'lr': args.lr,
    'pred_layers': args.pred_layers,
    'pred_hiddens': args.pred_hiddens,
    'est_layers': args.est_layers,
    'est_hiddens': args.est_hiddens,
    'step_feat': args.step_feat,
    'subsampling': args.subsampling,
    'graph_type': args.graph_type,
    'g_param': args.n_neighb if args.graph_type == 'knn' else args.g_threshold,
    'graph_net_type': args.net,
    'extractor_type': args.extractor_type + (args.resnet_type if args.extractor_type=='resnet' else ''),
    'graph_denoising': not args.no_denoise,
    'neighb_sampling': args.use_neighb_sampling,
    'nodes': args.EEG_elec,
    'diff_feat': args.append_diff_feat
}

if args.task > 1:
    if args.loss_type == 'mse':
        l = 1
    elif 'nll' in args.loss_type and 'mse' in args.loss_type:
        l = 2
        net_struct['mse_lambda'] = args.mse_lambda
    elif args.loss_type == 'nll':
        l = 3
    net_struct['loss_type'] = l
if args.task > 3:
    if args.readout_type == 'GlobalAttention':
        l = 1
    elif args.readout_type == 'set2set':
        l = 2
    elif args.readout_type == 'min_max_mean_std':
        l = 3
    net_struct['pooling'] = args.readout_type

print("start running net with config {}".format(net_struct))
write_config_file = log_path + '/configs/config_' + args.net + "_"  + time.strftime('%Hh%Mm%Ss_on_%b_%d_%Y')
if not os.path.exists(log_path + '/configs'):
    os.makedirs(log_path + '/configs')
with open(write_config_file + '.txt', 'w') as f:
    f.write("""Model: {}\n\nparams={}\n\n\n""".format(args.net, net_struct))

train_dataset = datasets[0]
if not args.train_only:
    test_dataset = datasets[1]
    val_dataset = datasets[2]

sensor_locs = load_sensor_loc(args)
sensor_locs = sensor_locs.to(device).float()
if not args.test_only:
    train_dataset.modify_pred_dataset(args)
if not args.train_only:
    test_dataset.modify_pred_dataset(args)
    val_dataset.modify_pred_dataset(args)

if args.task == -1:
    model = end2end_model_mk2(
                            DGL_g,
                            arg_dict['in_feat'],
                            args.resnet_type,
                            args,
                            args.dropout
                            )
else:
    model = end2end_single_task(
                            DGL_g,
                            arg_dict['in_feat'],
                            args.resnet_type,
                            args,
                            args.dropout
                            )
    model.to(device)
model.reset_parameters()

if not args.test_only:
    optim = Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay)

if torch.cuda.device_count() > 1:
    model = torch.nn.DataParallel(model)

model.float()
weight_balancing = arg_dict['weight_balancing'].to(device)
train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

if not args.train_only:
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

if args.resume_training:
    epoch_num = load_checkpoint(model, optim, None, net_struct, args)
else:
    epoch_num = 0

if not args.train_only:
    min_val, res_D = np.inf, None

for epoch in range(epoch_num, epoch_num + args.epochs):
    if args.test_only:
        success_check = load_checkpoint(model, None, epoch, net_struct, args)
        if success_check < 0: break # Run out of epochs
        test_res = test_model(test_loader, None, epoch, writer, model, args, weight_balancing, sensor_locs, device)
        val_res = val_model(test_loader, None, epoch,  writer, model, args, weight_balancing, sensor_locs, device)
    else:
        # Learning rate decay
        if epoch != 0 and epoch % args.lr_decay_step_size == 0:
                for param_group in optim.param_groups:
                    param_group['lr'] = args.lr_decay_factor * param_group['lr']

        train_res = train_model(train_loader, optim, epoch, writer, model, args, weight_balancing, sensor_locs, device)
        if not args.train_only:
            test_res = test_model(test_loader, optim, epoch, writer, model, args, weight_balancing, sensor_locs, device)
            val_res = val_model(test_loader, optim, epoch, writer, model, args, weight_balancing, sensor_locs, device)
            if val_res['loss'] <= min_val:
                min_val = val_res['loss']
                res_D = test_res
        if not args.no_save:    
            # Save checkpoints each epoch
            save_checkpoint(model, optim, epoch, net_struct, args)
writer_all.add_hparams(
    net_struct,
    res_D
)
writer_all.close()
writer.close()
