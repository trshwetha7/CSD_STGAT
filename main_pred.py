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
from modules.utils import print_progress_bar, train_model, test_model, val_model, k_fold, load_sensor_loc, save_checkpoint
from modules.parse_args import parse_main
import time

from modules.nets.end2end import end2end_model_mk2

os.nice(20)

"""
Parse input and load the dataset
"""
datasets, arg_dict = parse_main()
args = arg_dict['args']
classes = arg_dict['classes']
DGL_g = arg_dict['DGL_g']

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

log_path = args.log_path + args.net + "_" + time.strftime('%Hh%Mm%Ss_on_%b_%d_%Y')
if os.path.exists(log_path):
    # Delete existing logs in the same directory
    shutil.rmtree(log_path)
os.makedirs(log_path)
writer = SummaryWriter(log_path)  # Writer for logging tensorboard

net_struct = {
    'step_feat': args.step_feat,
    'subsampling': args.subsampling,
    'graph_type': args.graph_type,
    'g_param': args.n_neighb if args.graph_type == 'knn' else args.g_threshold,
    'graph_net_type': args.net,
    'extractor_type': args.extractor_type + (args.resnet_type if args.extractor_type=='resnet' else args.filter_num),
    'graph_denoising': not args.no_denoise,
    'neighb_sampling': args.use_neighb_sampling,
    'pooling': args.readout_type,
    'loss_type': args.loss_type,
    'nodes': args.EEG_elec,
    'end_to_end': args.end_to_end,
    'sep_training': args.sep_training,
    'diff_feat': args.append_diff_feat
}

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
sensor_locs = train_dataset.modify_pred_dataset(args, sensor_locs)
sensor_locs = sensor_locs.to(device).float()
if not args.train_only:
    _ = test_dataset.modify_pred_dataset(args, sensor_locs)
    _ = val_dataset.modify_pred_dataset(args, sensor_locs)

model = end2end_model_mk2(
                        DGL_g,
                        arg_dict['in_feat'],
                        args.resnet_type,
                        args,
                        args.dropout
                        )

optim = Adam(
    model.parameters(),
    lr=args.lr,
    weight_decay=args.weight_decay)

if torch.cuda.device_count() > 1:
    model = torch.nn.DataParallel(model)

model.to(device)
model.float()
weight_balancing = arg_dict['weight_balancing'].to(device)
train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
if not args.train_only:
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

for epoch in range(args.epochs):
    train_res = train_model(train_loader, optim, epoch, args.epochs, writer, model, args, weight_balancing, sensor_locs, device)
    if not args.train_only:
        test_res = test_model(test_loader, optim, epoch, args.epochs, writer, model, args, weight_balancing, sensor_locs, device)
        val_res = val_model(test_loader, optim, epoch, args.epochs, writer, model, args, weight_balancing, sensor_locs, device)

    # Save checkpoints each epoch
    save_checkpoint(model, optim, epoch, net_struct, args)

    if epoch % 1 == 0:
        try:
            from modules.mailgun.mailgun import send
            subject = 'Result for Model: {}, {} sensors, {} layers, {} hidden, {} joint_layer, {} classes'.format(
                args.net, args.EEG_elec, args.layers, args.hiddens, args.joint_in_layer, classes)
            body = """Model: {} fold: {}, epoch: {} \n\n train_metric: {}, test_metric: {}\n\n\n\nnet_params={}\n\n log_path:{}""" \
                .format(args.net, fold, epoch, train_res, test_res, net_struct, log_path)
            send(subject, body)
        except:
            pass
