import torch
import numpy as np
import random
import argparse
from torch.utils.data import DataLoader
from torch.optim import Adam
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score
from tensorboardX import SummaryWriter
from scipy.io import loadmat
import os
import shutil
from modules.utils import print_progress_bar
from modules.parse_args import parse_main

from modules.nets.info_flow import info_flow, M0_simplex, M1_simplex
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

if os.path.exists(args.log_path):
    # Delete existing logs in the same directory
    shutil.rmtree(args.log_path)
os.makedirs(args.log_path)
writer = SummaryWriter(args.log_path)  # Writer for logging tensorboard

# Info flow model has been removed, please refer back to previous commits
if args.net in ['GCN', 'GAT', 'GraphSage', 'TAGCN']:
    step_feat = args.step_feat
    
    if args.EEG_elec == 256:
        sensor_locs = loadmat('./Data/matlab_data_generation/sensor_locs-256.mat')['sensor_locs']
    elif args.EEG_elec == 20:
        sensor_locs = loadmat('./Data/matlab_data_generation/sensor_locs-20.mat')['sensor_locs']

    net_struct = {'hiddens': args.hiddens,
                  'embed_size': args.embedding_size,
                  'layers': args.layers,
                  'heads': args.heads,
                  'residual': args.use_residual,
                  'attn_dropout': args.attn_dropout,
                  'negative_slope': args.negative_slope,
                  'activation': args.activation,
                  'joint_est': args.joint_estimate,
                  'k': args.k
                  }

    model = graph_network(args.classes,
                              DGL_g,
                              args.aggregation,
                              sensor_locs,
                              net_struct,
                              args.step_feat,
                              args.dropout,
                              args.conditional)

    optim = Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay)

    model.to(device)
    model.float()

    if args.train_for_single_ep:
        # If train and test the net only on a single episode
        for ep in range(len(dataset)):
            print('-------\nEpisode ' + str(ep))
            y_true = dataset[ep]['y']
            y_true = y_true.to(device)
            print_progress_bar(0,
                           args.epochs,
                           prefix='Training:\t',
                           suffix='Complete',
                           length=50)

            for epoch in range(args.epochs):
                print_progress_bar(epoch,
                           args.epochs,
                           prefix='Training:\t',
                           suffix='Complete',
                           length=50)
                optim.zero_grad()

                model.train()
                # Use the first sequence_len - pred_len steps to train
                if args.joint_estimate:
                    y_pred, y_est = model(y_true[:, :sequence_len - args.pred_len])
                else:
                    y_pred = model(y_true[:, :sequence_len - args.pred_len])
                    # Output shape: [340, T - step_feat, classes]

                y_pred = torch.transpose(y_pred, 1, 2)
                y_curr = y_true[:, step_feat:sequence_len - args.pred_len]

                pred_loss = F.nll_loss(
                                y_pred,
                                y_curr,
                                weight=weight_balancing
                                )
                y_pred = torch.argmax(y_pred, dim=1)
                pred_metric = cohen_kappa_score(
                                    torch.flatten(y_pred).cpu().numpy(),
                                    torch.flatten(y_curr).cpu().numpy()
                                    )
                false_negative = torch.logical_and(y_pred==0, y_curr!=0).float().sum().detach()
                false_positive = torch.logical_and(y_pred!=0, y_curr==0).float().sum().detach()
                tot = y_pred.numel()

                if args.joint_estimate:
                    est_loss = 0
                    loss = est_loss + pred_loss
                else:
                    loss = pred_loss

                loss.backward()
                optim.step()

                writer.add_scalar('train/pred_loss_ep'+str(ep), pred_loss, epoch)
                writer.add_scalar('train/pred_metric_ep'+str(ep), pred_metric, epoch)
                writer.add_scalar('train/false_neg_ep'+str(ep), false_negative/tot, epoch)
                writer.add_scalar('train/false_pos_ep'+str(ep), false_positive/tot, epoch)

                # Test time
                model.eval()
                with torch.no_grad():
                    y_pred = model(y_true[:, sequence_len - args.pred_len:])
                y_curr = y_true[:, sequence_len - args.pred_len + step_feat:]

                pred_loss = F.nll_loss(
                                torch.transpose(y_pred, 1, 2),
                                y_curr,
                                weight=weight_balancing
                                )
                y_pred = torch.argmax(y_pred, dim=2)

                pred_metric = cohen_kappa_score(
                                    torch.flatten(y_pred).cpu().numpy(),
                                    torch.flatten(y_curr).cpu().numpy()
                                    )
                false_negative = torch.logical_and(y_pred==0, y_curr!=0).float().sum().detach()
                false_positive = torch.logical_and(y_pred!=0, y_curr==0).float().sum().detach()
                tot = y_pred.numel()

                writer.add_scalar('test/pred_loss_ep'+str(ep), pred_loss, epoch)
                writer.add_scalar('test/pred_metric_ep'+str(ep), pred_metric, epoch)
                writer.add_scalar('test/false_neg_ep'+str(ep), false_negative/tot, epoch)
                writer.add_scalar('test/false_pos_ep'+str(ep), false_positive/tot, epoch)

    else:
        # If train and test the net on all available episodes
        raise NotImplementedError
