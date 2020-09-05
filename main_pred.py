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
from modules.utils import print_progress_bar, train_model, test_model, k_fold, load_sensor_loc
from modules.parse_args import parse_main
import time

from modules.nets.graph_network import graph_network
from modules.nets.end2end import end2end_model, end2end_model_mk2
from get_dataset import DatasetCSD

os.nice(20)

"""
Parse input and load the dataset
"""
dataset, arg_dict = parse_main()
args = arg_dict['args']
classes = arg_dict['classes']
g = arg_dict['g']
DGL_g = arg_dict['DGL_g']
N = arg_dict['node_num_per_graph']
sequence_len = arg_dict['sequence_len']

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
weight_balancing = arg_dict['weight_balancing'].to(device)

log_path = args.log_path + args.net + "_" + time.strftime('%Hh%Mm%Ss_on_%b_%d_%Y')
if os.path.exists(log_path):
    # Delete existing logs in the same directory
    shutil.rmtree(log_path)
os.makedirs(log_path)
writer = SummaryWriter(log_path)  # Writer for logging tensorboard

# Info flow model has been removed, please refer back to previous commits
if args.net in ['GCN', 'GAT', 'GraphSage', 'TAGCN'] or args.end_to_end:
    step_feat = args.step_feat

    # TODO: For now, only loads one specific sensor loc file. Fix to accomadate different choices
    sensor_locs = load_sensor_loc(args)

    if args.end_to_end:
        net_struct = {
            'resnet_type': args.resnet_type,
            'graph_denoising': args.no_denoise,
            'neighb_sampling': args.use_neighb_sampling,
            'pooling': args.readout_type,
            'loss_type': args.loss_type,
            'nodes': args.EEG_elec,
            'end_to_end': args.end_to_end,
            'sep_training': args.sep_training,
            'diff_feat': args.append_diff_feat
        }
    else:
        net_struct = {'hiddens': args.hiddens,
                    'embed_size': args.embedding_size,  # vector embedding for categorical label
                    'layers': args.layers,
                    'heads': args.heads,
                    'residual': args.use_residual,
                    'attn_dropout': args.attn_dropout,
                    'negative_slope': args.negative_slope,
                    'activation': args.activation,
                    'joint_est': not args.no_joint_estimate,
                    'k': args.k,
                    'joint_in_layer': args.joint_in_layer,
                    'joint_est_net': args.joint_est_net,
                    'joint_est_quantized': args.joint_est_quantized,
                    'EEG_elec': args.EEG_elec,
                    'readout_type': args.readout_type,
                    'est_net_hiddens': args.est_net_hiddens,
                    'est_net_layers': args.est_net_layers,
                    'exp_archi': args.exp_archi,
                    'ensemble': args.ensemble,
                    'end_to_end': args.end_to_end
                    }

    print("start running net with config {}".format(net_struct))
    write_config_file = log_path + '/configs/config_' + args.net + "_"  + time.strftime('%Hh%Mm%Ss_on_%b_%d_%Y')
    if not os.path.exists(log_path + '/configs'):
        os.makedirs(log_path + '/configs')
    with open(write_config_file + '.txt', 'w') as f:
        f.write("""Model: {}\n\nparams={}\n\n\n""".format(args.net, net_struct))

    sensor_locs = dataset.modify_pred_dataset(args, sensor_locs)
    sensor_locs = sensor_locs.to(device).float()

    # Create an ensemble of NNs
    model = []
    optim = []
    for i in range(args.ensemble):
        if args.end_to_end == 1:
            model_single = end2end_model(
                                DGL_g,
                                arg_dict['in_feat'],
                                args.resnet_type,
                                4,
                                args
                                )
        elif args.end_to_end == 2:
            model_single = end2end_model_mk2(
                                DGL_g,
                                arg_dict['in_feat'],
                                args.resnet_type,
                                args,
                                args.dropout
                                )
        else:
            model_single = graph_network(args.classes,
                                DGL_g,
                                args.aggregation,
                                sensor_locs,
                                net_struct,
                                args)

        optim_single = Adam(
            model_single.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay)

        model_single.to(device)
        model_single.float()

        model.append(model_single)
        optim.append(optim_single)

    # Split the dataset into train, test, validation
    for fold, (train_idx, test_idx,
            val_idx) in enumerate(zip(*k_fold(dataset, args.folds))):

        for model_single in model:
            model_single.reset_parameters()

        # TODO: Report accuracy for each fold independently
        if fold != 0:
            break # skip cross validation for paramter search
        train_dataset = dataset.split(train_idx)
        train_dataset.sensor_locs = sensor_locs
        test_dataset = dataset.split(test_idx)
        test_dataset.sensor_locs = sensor_locs
        val_dataset = dataset.split(val_idx)
        val_dataset.sensor_locs = sensor_locs

        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

        try:
            for epoch in range(args.epochs):
                train_res = train_model(train_loader, optim, epoch, args.epochs, writer, model, args, weight_balancing, device)
                test_res = test_model(test_loader, optim, epoch, args.epochs, writer, model, args, weight_balancing, device)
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

        except KeyboardInterrupt:
            print("\n---------\nEnded early because of interrupt. Do you want to keep the log file? y/n")
            signal.alarm(3000) # 30s of timeout
            try:
                input_str = raw_input()
                signal.alarm(0)
            except:
                input_str = 'y'
            if input_str == 'n':
                shutil.rmtree(log_path)
            exit(1)
