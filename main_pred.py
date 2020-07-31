import torch
import numpy as np
import random
import argparse
from torch.utils.data import DataLoader
from torch.optim import Adam
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score
from tensorboardX import SummaryWriter
import os
import shutil
from modules.utils import print_progress_bar
from parse_args import parse

from modules.nets.info_flow import info_flow, M0_simplex, M1_simplex
from modules.nets.graph_network import graph_network
from get_dataset import DatasetCSD

parser = argparse.ArgumentParser()
os.nice(20)

"""
Parse input and load the dataset
"""
dataset, arg_dict = parse()
args = arg_dict['args']
classes = arg_dict['classes']
g = arg_dict['g']
DGL_g = arg_dict['DGL_g']
N = arg_dict['node_num_per_graph']
sequence_len = arg_dict['sequence_len']
weight_balancing = arg_dict['weight_balancing']

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

if os.path.exists(args.log_path):
    # Delete existing logs in the same directory
    shutil.rmtree(args.log_path)
os.makedirs(args.log_path)
writer = SummaryWriter(args.log_path)  # Writer for logging tensorboard

# Info flow model has been removed, please refer back to previous commits
if args.net in ['GCN', 'GAT', 'GraphSage', 'TAGCN']:
    step_feat = args.step_feat
    sensor_locs = np.genfromtxt('./Data/plotting/sensor_locs.csvl', delimiter=',')

    net_struct = {'hiddens': args.hidden_size,
                  'embed_size': args.embedding_size,
                  'layers': args.layers,
                  'heads': args.heads,
                  'residual': args.use_residual,
                  'attn_dropout': args.attn_dropout,
                  'negative_slope': args.negative_slope,
                  'activation': args.activation,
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

            for epoch in range(args.epochs):
                optim.zero_grad()

                model.train()
                # Use the first sequence_len - pred_len steps to train
                y_pred = model(y_true[:, :sequence_len - args.pred_len])
                # Output shape: [340, T - step_feat, classes]

                y_pred = torch.transpose(y_pred, 1, 2)
                y_curr = y_true[:, step_feat:sequence_len - args.pred_len]

                loss = F.nll_loss(
                                y_pred,
                                y_curr,
                                weight=weight_balancing
                                )
                y_pred = torch.argmax(y_pred, dim=1)
                metric = cohen_kappa_score(
                                    torch.flatten(y_pred).cpu().numpy(),
                                    torch.flatten(y_curr).cpu().numpy()
                                    )
                loss.backward()
                optim.step()

                writer.add_scalar('train/loss_ep'+str(ep), loss, epoch)
                writer.add_scalar('train/metric_ep'+str(ep), metric, epoch)

                model.eval()
                with torch.no_grad():
                    y_pred = model(y_true[:, sequence_len - args.pred_len:])
                y_curr = y_true[:, sequence_len - args.pred_len + step_feat:]

                loss = F.nll_loss(
                                torch.transpose(y_pred, 1, 2),
                                y_curr,
                                weight=weight_balancing
                                )
                y_pred = torch.argmax(y_pred, dim=2)

                metric = cohen_kappa_score(
                                    torch.flatten(y_pred).cpu().numpy(),
                                    torch.flatten(y_curr).cpu().numpy()
                                    )

                writer.add_scalar('test/loss_ep'+str(ep), loss, epoch)
                writer.add_scalar('test/metric_ep'+str(ep), metric, epoch)

    else:
        # If train and test the net on all available episodes
        raise NotImplementedError
