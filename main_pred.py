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

from modules.nets.info_flow import info_flow, M0_simplex, M1_simplex
from modules.nets.graph_network import graph_network
from get_dataset import DatasetCSD

parser = argparse.ArgumentParser()
os.nice(20)

"""
Parameters for the problem.
"""
parser.add_argument('--seed', type=int, default=555)
parser.add_argument('--log_path', type=str, default='preds/default')
parser.add_argument('--epochs', type=int, default=500)  # Cap
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--lr', type=float, default=0.001)
parser.add_argument('--lr_decay_factor', type=float, default=0.5)
parser.add_argument('--lr_decay_step_size', type=int, default=35)
parser.add_argument('--weight_decay', type=float, default=0.0005)
parser.add_argument('--dataset_size', type=int, default=1)
parser.add_argument('--classes', type=int, default=4)  # 2,3,4
parser.add_argument('--pred_len', type=int, default=200)
parser.add_argument('--net', type=str, default='info_flow')
parser.add_argument('--fit_steps', type=int, default=400)
parser.add_argument('--conditional', action='store_true')
parser.add_argument('--no_weight_balancing', action='store_true')
parser.add_argument('--train_for_single_ep', action='store_true')

# Shared hyperparameters
parser.add_argument('--embedding_size', type=int, default=10)
parser.add_argument('--hidden_size', type=int, default=512)
parser.add_argument('--layers', type=int, default=3)
parser.add_argument('--dropout', type=float, default=0.5)
parser.add_argument('--step_feat', type=int, default=100)
parser.add_argument('--activation', type=str, default='relu')

# Hyperparameters for graph sage
parser.add_argument('--aggregation', type=str, default='mean')
# One of gcn, mean, pool or lstm.

# Hyperparameters for GAT
parser.add_argument('--heads', type=int, default=6)
parser.add_argument('--negative_slope', type=float, default=0.005)
parser.add_argument('--use_residual', action='store_true')
parser.add_argument('--attn_dropout', type=float, default=0.3)

# Hyperparameters for TAGCN
parser.add_argument('--k', type=int, default=2)

# Graph formation parameters
parser.add_argument('--graph_type', type=str, default='thresholded_gaussian')
parser.add_argument('--g_threshold', type=float, default=30)
parser.add_argument('--normalize', type=str, default='None')
parser.add_argument('--hessian_param', type=float, default=None)
parser.add_argument('--self_loop', action='store_true')
args = parser.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

"""
Reproducibility
"""
seed = 0
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
random.seed(seed)
torch.manual_seed(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

N = 340
invalid_tail = 80
sequence_len = 749 - invalid_tail

g_params = {
    'type': args.graph_type,
    'normalize': args.normalize,
    'threshold': args.g_threshold,
    'self_loop': args.self_loop,
    'hessian_param': args.hessian_param
}

"""
Dataset processing.
"""
if args.dataset_size == -1:
    episodes = []
else:
    episodes = list(range(args.dataset_size))

dataset = DatasetCSD(episode_lst=episodes,
                     invalid_tail=invalid_tail,
                     max_episodes=10,
                     g_params=g_params)
DGL_g = dataset.get_dgl_graph()
g = dataset.get_adj()
# If don't want to unload all 150 episodes, specify 'max_episodes = 50'
# for dataset init call

if os.path.exists(args.log_path):
    # Delete existing logs in the same directory
    shutil.rmtree(args.log_path)
os.makedirs(args.log_path)
writer = SummaryWriter(args.log_path)  # Writer for logging tensorboard

if not args.no_weight_balancing:
    weight_balancing = dataset.weight_balance()
else:
    weight_balancing = torch.tensor([1.0] * classes)
weight_balancing = weight_balancing.to(device)

if args.net == 'info_flow':
    assert classes == 2

    device = 'cpu'
    model = info_flow(g, M0_simplex, M1_simplex, N)
    optim = Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay)

    model.to(device)
    model.float()

    for episode_id in range(len(dataset)):
        episode = dataset[episode_id]
        print('-------\nEpisode ' + str(episode_id))

        if not args.conditional:
            y_total = episode['y']
        else:
            raise NotImplementedError('Not implemented!')

        model.reset_parameters()

        # Fitting
        loss, metrics = model.fit(y_total[:, 0:sequence_len - args.pred_len],
                                  optim,
                                  device,
                                  args.epochs,
                                  writer,
                                  'episode' + str(episode_id),
                                  args.fit_steps)
        metrics = np.asarray(metrics).mean()
        print(
            'Fitting finished; Fitting last epoch loss: {:.5f}; avg metric: {:.3%}.'.format(
                loss,
                metric))

        # Testing
        y = y_total[:, sequence_len - args.pred_len:]
        labels = model.forward(args.pred_len, device)
        loss = F.nll_loss(torch.log(labels), y, weight=weight_balancing)
        metric = cohen_kappa_score(
            y.flatten().cpu().numpy(),
            torch.argmax(
                labels,
                dim=1).flatten().cpu().detach().numpy())
        print(
            'Testing finished; Test loss: {:.5f}; avg metric: {:.5%}.'.format(
                loss,
                metric))


elif args.net in ['GCN', 'GAT', 'GraphSage', 'TAGCN']:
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
