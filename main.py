""" binary classification for a sensor at a fixed time
label 0: no CSD wavefront; label 1: has CSD wavefront
author: Chris Liu, Lavender Jiang
"""

import torch
import numpy as np
import random
import argparse

from train_eval import cross_validation_with_val_set, paddings
from get_dataset import DatasetCSD
from modules.resnet import ResNet, BasicBlock, Bottleneck
from modules.linear import MLP_class
from modules.lstm import LSTM_class
from modules.inception import Inception_class

from render_CSD import VisualizerCSD
import os
os.nice(20)


parser = argparse.ArgumentParser()

"""
Parameters for the problem.
"""
parser.add_argument('--seed', type=int, default=555)
parser.add_argument('--log_path', type=str, default='runs/default')
parser.add_argument('--no_shuffle_steps', action='store_false')
parser.add_argument('--dft', action='store_true')

parser.add_argument('--window_len', type=int, default=100)
parser.add_argument('--folds', type=int, default=4)  # note: folds >= 3
parser.add_argument('--epochs', type=int, default=100)  # Cap
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--lr', type=float, default=0.00025)
parser.add_argument('--lr_decay_factor', type=float, default=0.5)
parser.add_argument('--lr_decay_step_size', type=int, default=35)
parser.add_argument('--weight_decay', type=float, default=0.0005)
parser.add_argument('--no_denoise', action='store_false')
# Skipping every n samples every time step
parser.add_argument('--downsample', type=int, default=0)
# Tuning parameter for graph denoising
parser.add_argument('--alpha', type=float, default=1.0)
# Can be right, left, valid_right, valid_left, valid_mid
parser.add_argument('--padding', type=str, default='valid_mid')
parser.add_argument('--label_smoothing', type=float, default=0.1)
parser.add_argument('--dataset_size', type=int, default=3)
parser.add_argument('--no_weight_balancing', action='store_false')
parser.add_argument('--no_v_shuffle', action='store_true')
# Remember to restore shuffle before whenever you need graph structure
parser.add_argument('--classes', type=int, default=2)  # 2,3,4

parser.add_argument('--transform', type=str, default='standard,normal')
parser.add_argument('--append_diff_feat', action='store_true')
parser.add_argument('--save_model', type=str, default='trained_model/model.pt')
parser.add_argument('--net', type=str, default='RES')

# ResNet hyperparameters
parser.add_argument('--resnet_block', type=str, default='basic')  # Or bottleneck
parser.add_argument('--resnet_structure', type=str, default='1,1,1')
# Comma delimited list, 4>length>0
parser.add_argument('--resnet_filter_len', type=int, default=3)  # has to be odd
parser.add_argument('--resnet_inplanes', type=int, default=16)

# InceptionTime hyperparameters
parser.add_argument('--inception_kernel_size', type=str, default='5,9,13')   # Comma delimited list, length=3

# Shared hyperparameters
parser.add_argument('--layers', type=int, default=4)
parser.add_argument('--hiddens', type=int, default=512)
parser.add_argument('--heads', type=int, default=4)
parser.add_argument('--negative_slope', type=float, default=0.01)
parser.add_argument('--dropout', type=float, default=0.5)
parser.add_argument('--kernel_num_1', type=int, default=100)
parser.add_argument('--kernel_num_2', type=int, default=160)
parser.add_argument('--residual', action='store_true')
parser.add_argument('--lstm_bidirectional', action='store_true')

# Neighborhood sampling hyperparameters
parser.add_argument('--use_neighb_sampling', action='store_true')
parser.add_argument('--top_eig', type=int, default=0)
parser.add_argument('--neighb_size', type=int, default=2)
parser.add_argument('--no_neighb_GFT', action='store_true')
parser.add_argument('--neighb_aggre', type=str, default='mean')
args = parser.parse_args()


struc_lst = [int(item) for item in args.resnet_structure.split(',')]
ker_lst = [int(item) for item in args.inception_kernel_size.split(',')]
# Parse the structure list for resnet and inception

node_num_per_graph = 340
invalid_tail = 80
sequence_len = 749 - invalid_tail

"""
Reproducibility
"""
seed = args.seed
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
random.seed(seed)
torch.manual_seed(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

padding_dict = {
    'valid_mid': paddings.valid_mid,
    'valid_left': paddings.valid_left,
    'valid_right': paddings.valid_right,
    'left': paddings.left,
    'right': paddings.right
}
padding = padding_dict[args.padding]

"""
Load and preprocess dataset
"""
if args.dataset_size == -1:
    episodes = []
else:
    episodes = list(range(args.dataset_size))

dataset = DatasetCSD(episode_lst=episodes,
                     alpha=args.alpha, downsample=args.downsample,
                     invalid_tail=invalid_tail, transform=args.transform)

# If don't want to unload all 150 episodes, specify 'max_episodes = 50' for dataset init call
in_feat = 1
classes = 4
mult = 1

# If complex features are involved, the real and imaginary parts are treated
# as separate features
if not args.no_denoise:
    dataset.denoise()
if args.append_diff_feat:
    dataset.append_diff_feat()
    in_feat = 3
if not args.no_v_shuffle:
    dataset.vertical_shuffle()
if args.use_neighb_sampling:
    assert args.no_v_shuffle

# dataset.summarize()

if args.classes != 4:
    classes = args.classes
    dataset.shrink_class(args.classes)
if args.dft:
    mult = 2
if args.use_neighb_sampling:
    if not args.no_neighb_GFT:
        mult = 2
    if args.top_eig:
        mult = mult * args.top_eig

if not args.no_weight_balancing:
    weight_balancing = dataset.weight_balance()
else:
    weight_balancing = torch.tensor([1.0] * classes)

DGL_g = dataset.get_dgl_graph()
g = dataset.get_adj()
V = VisualizerCSD()

"""
Model definitions
"""
if args.net == 'MLP':
    model = MLP_class(mult * in_feat * args.window_len,
                      args.hiddens, args.layers, classes, dropout=0.5)
elif args.net == 'RES':
    assert args.window_len == 200
    assert args.resnet_filter_len % 2 == 1
    if args.resnet_block == 'basic':
        B = BasicBlock
    else:
        B = Bottleneck
    model = ResNet(B, struc_lst, classes, mult * in_feat,
                   args.dropout, args.resnet_filter_len, args.resnet_inplanes)
elif args.net == 'LSTM':
    model = LSTM_class(mult * in_feat, args.hiddens, args.layers, args.dropout,
                       args.lstm_bidirectional, classes)
elif args.net == 'Inception':
    assert args.window_len == 160
    assert len(ker_lst) == 3
    model = Inception_class(mult * in_feat, classes, ker_lst)
else:
    raise NotImplementedError('Network not implemented!')

num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print('------------\nStarting model {}; \nNumber of Params: {}; \n------------'.format(model, num_params))

params = {'dataset': dataset,
          'folds': args.folds,
          'epochs': args.epochs,
          'batch_size': args.batch_size,
          'lr': args.lr,
          'lr_decay_factor': args.lr_decay_factor,
          'lr_decay_step_size': args.lr_decay_step_size,
          'node_num_per_graph': node_num_per_graph,
          'sequence_len': sequence_len,
          'window_len': args.window_len,
          'padding': padding,
          'weight_decay': args.weight_decay,
          'shuffle_steps': not args.no_shuffle_steps,
          'path': args.log_path,
          'weight_balancing': weight_balancing,
          'dft': args.dft,
          'label_smoothing': args.label_smoothing,
          'use_neighb_sampling': args.use_neighb_sampling,
          'top_eig': args.top_eig,
          'aggre': args.neighb_aggre,
          'neighb_size': args.neighb_size,
          'neighb_GFT': not args.no_neighb_GFT}

cross_validation_with_val_set(model, params)

# Save the trained model
if not os.path.isdir('trained_model'):
    os.mkdir('trained_model')
torch.save(model, args.save_model)
