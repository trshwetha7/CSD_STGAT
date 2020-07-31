""" binary classification for a sensor at a fixed time
label 0: no CSD wavefront; label 1: has CSD wavefront
author: Chris Liu, Lavender Jiang
"""

import torch
import numpy as np
import random
from modules.parse_args import parse

from train_eval import cross_validation_with_val_set, paddings
from get_dataset import DatasetCSD
from modules.nets.resnet import make_resnet
from modules.nets.linear import MLP_class
from modules.nets.lstm import LSTM_class
from modules.nets.inception import Inception_class

import os
os.nice(20)

"""
Parse input and load the dataset
"""
dataset, arg_dict = parse()

"""
Model definitions
"""
args = arg_dict['args']
mult = arg_dict['mult']
in_feat = arg_dict['in_feat']
classes = arg_dict['classes']

if args.net == 'MLP':
    model = MLP_class(mult * in_feat * args.window_len,
                      args.hiddens, args.layers, classes, dropout=0.5)

elif args.net == 'RES':
    assert args.window_len == 200
    assert args.resnet_filter_len % 2 == 1
    model = make_resnet(args.resnet_block, arg_dict['struc_lst'], classes, mult * in_feat,
                   args.dropout, args.resnet_filter_len, args.resnet_inplanes)

elif args.net == 'LSTM':
    model = LSTM_class(mult * in_feat, args.hiddens, args.layers, args.dropout,
                       args.lstm_bidirectional, classes)

elif args.net == 'Inception':
    assert args.window_len == 160
    ker_lst = arg_dict['ker_lst']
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
          'node_num_per_graph': arg_dict['node_num_per_graph'],
          'sequence_len': arg_dict['sequence_len'],
          'window_len': args.window_len,
          'padding': arg_dict['padding'],
          'weight_decay': args.weight_decay,
          'shuffle_steps': not args.no_shuffle_steps,
          'path': args.log_path,
          'weight_balancing': arg_dict['weight_balancing'],
          'dft': args.dft,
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
