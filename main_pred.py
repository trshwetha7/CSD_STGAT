import torch
import numpy as np
import random
import argparse
from torch.utils.data import DataLoader
from torch.optim import Adam
import torch.nn.functional as F
from tensorboardX import SummaryWriter
from scipy.io import loadmat
import os
import shutil
from modules.utils import print_progress_bar, train_model, test_model, k_fold
from modules.parse_args import parse_main
import time

from modules.nets.graph_network import graph_network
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
if args.net in ['GCN', 'GAT', 'GraphSage', 'TAGCN']:
    step_feat = args.step_feat
    
    if args.EEG_elec == 256:
        sensor_locs = loadmat('./Data/matlab_data_generation/sensor_locs-256.mat')['sensor_locs']
    elif args.EEG_elec == 20:
        sensor_locs = loadmat('./Data/matlab_data_generation/sensor_locs-20.mat')['sensor_locs']

    net_struct = {'hiddens': args.hiddens,
                  'embed_size': args.embedding_size,  # vector embedding for categorical label
                  'layers': args.layers,
                  'heads': args.heads,
                  'residual': args.use_residual,
                  'attn_dropout': args.attn_dropout,
                  'negative_slope': args.negative_slope,
                  'activation': args.activation,
                  'joint_est': args.joint_estimate,
                  'k': args.k,
                  'joint_in_layer': args.joint_in_layer,
                  'joint_est_net': args.joint_est_net,
                  'joint_est_quantized': args.joint_est_quantized,
                  'EEG_elec': args.EEG_elec,
                  'readout_type': args.readout_type,
                  'est_net_hiddens': args.est_net_hiddens,
                  'est_net_layers': args.est_net_layers
                  }

    print("start running net with config {}".format(net_struct))
    write_config_file = log_path + '/configs/config_' + args.net + "_"  + time.strftime('%Hh%Mm%Ss_on_%b_%d_%Y')
    if not os.path.exists(log_path + '/configs'):
        os.makedirs(log_path + '/configs')
    with open(write_config_file + '.txt', 'w') as f:
        f.write("""Model: {}\n\nparams={}\n\n\n""".format(args.net, net_struct))

    model = graph_network(args.classes,
                              DGL_g,
                              args.aggregation,
                              sensor_locs,
                              net_struct,
                              args.step_feat,
                              args.dropout,
                              args.conditional,
                              args.net)

    optim = Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay)

    model.to(device)
    model.float()

    dataset.modify_pred_dataset(args)
    # Create the prediction dataset
    
    if args.train_for_single_ep:
        # If train and test the net only on a single episode
        for ep in range(len(dataset)):
            print('-------\nEpisode ' + str(ep))
            print_progress_bar(0,
                           args.epochs,
                           prefix='Training:\t',
                           suffix='Complete',
                           length=50)

            for epoch in range(args.epochs):
                # TODO: Write a method in dataset object to create the required dataset
                train_loader = None
                test_loader = None
                train_model(train_loader, optim, epoch, args.epochs, writer, model, args, weight_balancing, device, ep=ep)
                test_model(test_loader, optim, epoch, args.epochs, writer, model, args, weight_balancing, device, ep=ep)

    else:
        # Split the dataset into train, test, validation
        for fold, (train_idx, test_idx,
               val_idx) in enumerate(zip(*k_fold(dataset, args.folds))):

            # TODO: Report accuracy for each fold independently
            if fold != 0:
                break # skip cross validation for paramter search
            train_dataset = dataset.split(train_idx)
            test_dataset = dataset.split(test_idx)
            val_dataset = dataset.split(val_idx)

            train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
            test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
            val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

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