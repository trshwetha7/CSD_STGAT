import torch
import numpy as np
import random

from train_eval import cross_validation_with_val_set
from get_dataset import get_dataset
from modules.linear import MLP_class, MLP_reg

"""
Reproducibility.
"""
seed = 1
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)  
np.random.seed(seed)
random.seed(seed)  
torch.manual_seed(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

N = 340
T = 749
window_len = 50
folds = 3
epochs = 1000
batch_size = 2
lr = 0.01
lr_decay_factor = 0.5
lr_decay_step_size = 50
node_num_per_graph = N
sequence_len = T 
padding = 'valid-left' #Can be right, left, valid-right, valid-left
y_type = 'regression' #Can be regression or classification
weight_decay = 0.0005

"""
For classification problem, the model needs to take as input a tensor
of size [batch, window_len, 1], and outputs a tensor [batch, 2].
For regression problem, the model needs to take as input a tensor
of size [batch, window_len, 1], and outputs a tensor [batch, 1].
"""
layers = 2
hiddens = 128

#model = MLP_class( window_len, hiddens, layers, 2, dropout=0.5 )
model = MLP_reg( window_len, hiddens, layers, 1, dropout=0.5 )

dataset, adj = get_dataset(range(5))
cross_validation_with_val_set( dataset, model, folds, epochs, batch_size,
                                lr, lr_decay_factor, lr_decay_step_size, node_num_per_graph,
                                sequence_len, window_len, y_type,padding, weight_decay)
