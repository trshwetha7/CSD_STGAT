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
from modules.nets.resnet import make_resnet
from modules.nets.linear import MLP_class
from modules.nets.lstm import LSTM_class
from modules.nets.inception import Inception_class

import os
os.nice(20)


parser = argparse.ArgumentParser()

"""
Parameters for the problem.
"""
parser.add_argument('--seed', type=int, default=555)
parser.add_argument('--log_path', type=str, default='runs/default')
parser.add_argument('--visualize', action='store_true')  # true with flag; false without flag
parser.add_argument('--viz_path', type=str, default='visualizations/default')
parser.add_argument('--no_shuffle_steps', action='store_false')
parser.add_argument('--window_len', type=int, default=100)
parser.add_argument('--folds', type=int, default=4)  # note: folds >= 3
parser.add_argument('--epochs', type=int, default=300)  # Cap
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--lr', type=float, default=0.00025)
parser.add_argument('--lr_decay_factor', type=float, default=0.5)
parser.add_argument('--lr_decay_step_size', type=int, default=35)
parser.add_argument('--weight_decay', type=float, default=0.0005)
# Skipping every n samples every time step
parser.add_argument('--downsample', type=int, default=0)
# Can be right, left, valid_right, valid_left, valid_mid
parser.add_argument('--padding', type=str, default='valid_mid')
parser.add_argument('--label_smoothing', type=float, default=0.1)
parser.add_argument('--dataset_size', type=int, default=3)
parser.add_argument('--no_weight_balancing', action='store_false')
parser.add_argument('--no_v_shuffle', action='store_true')
parser.add_argument('--classes', type=int, default=2)  # 2,3,4
parser.add_argument('--save_model', type=str, default='trained_model/model.pt')
parser.add_argument('--net', type=str, default='RES')
parser.add_argument('--parallel', action='store_true')

# Graph formation parameters
parser.add_argument('--graph_type', type=str, default='thresholded_gaussian')
parser.add_argument('--g_threshold', type=float, default=30)
parser.add_argument('--normalize', type=str, default='norm_lap')
parser.add_argument('--hessian_param', type=float, default=None)
parser.add_argument('--self_loop', action='store_true')

# ResNet hyperparameters
parser.add_argument('--resnet_block', type=str, default='basic')  # Or bottleneck
parser.add_argument('--resnet_structure', type=str, default='1,1,1')
# Comma delimited list, 4>length>0
parser.add_argument('--resnet_filter_len', type=int, default=3)  # has to be odd
parser.add_argument('--resnet_inplanes', type=int, default=16)

# InceptionTime hyperparameters
parser.add_argument('--inception_kernel_size', type=str, default='3,7,11')   # Comma delimited list, length=3
parser.add_argument('--residual', action='store_true')

# LSTM hyperparameters
parser.add_argument('--lstm_bidirectional', action='store_true')

# Shared hyperparameters
parser.add_argument('--layers', type=int, default=4)
parser.add_argument('--hiddens', type=int, default=512)
parser.add_argument('--dropout', type=float, default=0.5)

# Pre-processing options
parser.add_argument('--dft', action='store_true')
parser.add_argument('--no_denoise', action='store_false')
# Tuning parameter for graph denoising
parser.add_argument('--alpha', type=float, default=1.0)
parser.add_argument('--transform', type=str, default='standard,normal')
parser.add_argument('--append_diff_feat', action='store_true')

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

g_params = {
    'type': args.graph_type,
    'normalize': args.normalize,
    'threshold': args.g_threshold,
    'self_loop': args.self_loop,
    'hessian_param': args.hessian_param
}

dataset = DatasetCSD(episode_lst=episodes,
                     alpha=args.alpha, downsample=args.downsample,
                     invalid_tail=invalid_tail, transform=args.transform,
                     g_params=g_params)
# If don't want to unload all 150 episodes, specify 'max_episodes = 50' for dataset init call

in_feat, classes, mult, weight_balancing, DGL_g, g, V = dataset.process_arguments(args)

"""
Model definitions
"""
if args.net == 'MLP':
    model = MLP_class(mult * in_feat * args.window_len,
                      args.hiddens, args.layers, classes, dropout=0.5)

elif args.net == 'RES':
    assert args.window_len == 200
    assert args.resnet_filter_len % 2 == 1
    model = make_resnet(args.resnet_block, struc_lst, classes, mult * in_feat,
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
          'viz_path': args.viz_path,
          'visualize': args.visualize,
          'use_neighb_sampling': args.use_neighb_sampling,
          'top_eig': args.top_eig,
          'aggre': args.neighb_aggre,
          'neighb_size': args.neighb_size,
          'neighb_GFT': not args.no_neighb_GFT,
          'parallel': args.parallel}

cross_validation_with_val_set(model, params)

# Save the trained model
if not os.path.isdir('trained_model'):
    os.mkdir('trained_model')
torch.save(model, args.save_model)
