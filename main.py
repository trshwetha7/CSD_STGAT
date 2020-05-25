import torch
import numpy as np
import random

from train_eval import cross_validation_with_val_set
from get_dataset import CSD_dataset
from modules.linear import MLP_class, MLP_reg, MLP_pred

"""
Reproducibility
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

"""
Parameters for the problem.
Note: Pred_len is the length to predict. Beware that using any valid padding type
will reduce length of window_len from it.
"""
N = 340
T = 749
window_len = 50
folds = 6
epochs = 1000
batch_size = 1
lr = 0.01
lr_decay_factor = 0.5
lr_decay_step_size = 50
weight_decay = 0.0005

DEBUG = False
node_num_per_graph = N
sequence_len = T 
padding = 'valid-left' #Can be right, left, valid-right, valid-left
y_type = 'classification' #Can be regression or classification
pred = False 
pred_len = 60

path = '/afs/ece.cmu.edu/usr/xujinl/CSD/Data/ready_data/' #Will search for data in this path
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

"""
Classification models: 
input size [batch, window_len, 1] -> output size [batch, 2].
Regression models: 
input size [batch, window_len, 1] -> output size [batch, 1].
"""
layers = 2
hiddens = 128

dataset = CSD_dataset( path, [] ).read()

model = MLP_class( window_len, hiddens, layers, 2, dropout=0.5 )
#model = MLP_reg( window_len, hiddens, layers, 1, dropout=0.5 )

num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print('----\nStarting model {}; \nNumber of Params: {}; Hidden: {}; Layers: {}\n----'.format(model,num_params,hiddens,layers))

if not pred:
    """
    If not predicting, can just pass in the model.
    """
    model.to(device).double()
    cross_validation_with_val_set( dataset, model, folds, epochs, batch_size,
                                    lr, lr_decay_factor, lr_decay_step_size, node_num_per_graph,
                                    sequence_len, window_len, y_type, padding, weight_decay)

else:
    """
    If predicting, need to also pass in the predictor model.
    Predictor models:
    input size [batch, window_len, 1] -> output size [batch, pred_len]
    """
    predictor_layers = 2
    predictor_hiddens = 128
    predictor_dropout = 0.5

    predictor_model = MLP_pred( window_len, predictor_hiddens, predictor_layers, pred_len, 0.5 )

    model.to(device).double()
    predictor_model.to(device).double()

    cross_validation_with_val_set( dataset, model, folds, epochs, batch_size,
                                    lr, lr_decay_factor, lr_decay_step_size, node_num_per_graph,
                                    sequence_len, window_len, y_type, padding, weight_decay, pred, pred_len,
                                    predictor_model)