import torch
import numpy as np
import random
import argparse
from torch.utils.data import DataLoader
from torch.optim import Adam
import torch.nn.functional as F
from sklearn.metrics import f1_score
from tensorboardX import SummaryWriter
import os
import shutil

from modules.nets.info_flow import info_flow, M0_simplex, M1_simplex
from get_dataset import DatasetCSD

from modules.render_CSD import CSD_visualizer

parser = argparse.ArgumentParser()
os.nice(20)

"""
Parameters for the problem.
"""
parser.add_argument('--seed', type=int, default=555)
parser.add_argument('--log_path', type=str, default='preds/default')
parser.add_argument('--epochs', type=int, default=100)  # Cap
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--lr', type=float, default=0.001)
parser.add_argument('--lr_decay_factor', type=float, default=0.5)
parser.add_argument('--lr_decay_step_size', type=int, default=35)
parser.add_argument('--weight_decay', type=float, default=0.0005)
# Tuning parameter for graph denoising
parser.add_argument('--alpha', type=float, default=1.0)
parser.add_argument('--dataset_size', type=int, default=-1)
# Remember to restore shuffle before whenever you need graph structure
parser.add_argument('--classes', type=int, default=2)  # 2,3,4
parser.add_argument('--transform', type=str, default='standard,normal')
parser.add_argument('--pred_len', type=int, default=100)
parser.add_argument('--net', type=str, default='info_flow')
parser.add_argument('--fit_steps', type=int, default=400)
parser.add_argument('--conditional', action='store_true')

# Graph formation parameters
parser.add_argument('--graph_type', type=str, default='thresholded_gaussian')
parser.add_argument('--g_threshold', type=float, default=30)
parser.add_argument('--normalize', type=str, default='norm_lap')
parser.add_argument('--hessian_param', type=float, default=None)
parser.add_argument('--self_loop', action='store_true')
args = parser.parse_args()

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
                     alpha=args.alpha, invalid_tail=invalid_tail,
                     transform=args.transform, max_episodes=1,
                     g_params=g_params)
DGL_g = dataset.get_dgl_graph(args.batch_size)
g = dataset.get_adj()
# If don't want to unload all 150 episodes, specify 'max_episodes = 50'
# for dataset init call

classes = 4
if args.classes != 4:
    classes = args.classes
    dataset.shrink_class(args.classes)

# dataset.summarize()
if args.net == 'info_flow':
    assert classes == 2

    #device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = 'cpu'
    model = info_flow(g, M0_simplex, M1_simplex, N)
    optim = Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay)

    if os.path.exists(args.log_path):
        # Delete existing logs in the same directory
        shutil.rmtree(args.log_path)
    os.makedirs(args.log_path)
    # os.mkdir(args.log_path)
    writer = SummaryWriter(args.log_path)  # Writer for logging tensorboard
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
        loss, F1 = model.fit(y_total[:, 0:sequence_len - args.pred_len],
                             optim,
                             device,
                             args.epochs,
                             writer,
                             'episode' + str(episode_id),
                             args.fit_steps)
        F1 = np.asarray(F1).mean()
        print(
            'Fitting finished; Fitting last epoch loss: {:.5f}; avg F1: {:.3%}.'.format(
                loss,
                F1))

        # Testing
        y = y_total[:, sequence_len - args.pred_len:]
        labels = model.forward(args.pred_len, device)
        loss = F.nll_loss(torch.log(labels), y)
        F1 = f1_score(
            y.flatten().cpu().numpy(),
            torch.argmax(
                labels,
                dim=1).flatten().cpu().detach().numpy())
        print(
            'Testing finished; Test loss: {:.5f}; avg F1: {:.5%}.'.format(
                loss,
                F1))
