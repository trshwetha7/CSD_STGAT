import torch
import numpy as np
import random

from train_eval import cross_validation_with_val_set, paddings, y_types
from get_dataset import CSD_dataset
from modules.linear import MLP_class, MLP_reg, MLP_pred
from modules.conv1d import conv1d_class,conv1d_reg
from modules.gcn import GCN_class, GCN_reg
from modules.gat import GAT_class, GAT_reg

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
window_len = 200
folds = 6
epochs = 1000
batch_size = 20
lr = 0.001
lr_decay_factor = 0.2
lr_decay_step_size = 50
weight_decay = 0.0005
dropout = 0.5

node_num_per_graph = N
sequence_len = T 
padding = paddings.valid_mid #Can be right, left, valid_right, valid_left, valid_mid
y_type = y_types.classification #Can be regression or classification
pred = False 
pred_len = 60

path = '/afs/ece.cmu.edu/usr/xujinl/CSD/Data/ready_data/' #Will search for data in this path
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


"""
Dataset processing. Can print out the summary of dataset or 
denoise the observations.
"""
dataset = CSD_dataset( path, [] ).read()
#dataset.summarize()
dataset.denoise()
DGL_g = dataset.get_DGL_graph(batch_size)
g = dataset.get_adj()


"""
Classification models: 
input size [batch, window_len, 1] -> output size [batch, 2].
Regression models: 
input size [batch, window_len, 1] -> output size [batch, 1].
"""
layers = 3
hiddens = 128
kernel_num1 = 200
kernel_num2 = 300
head = 3
negative_slope = 0.01
residual = False


"""
Model definitions
"""
#model = conv1d_class( kernel_num1,kernel_num2,window_len, dropout ) #Currently only support 100 length
#model = conv1d_reg( kernel_num1,kernel_num2,window_len, dropout ) 
#model = MLP_class( window_len, hiddens, layers, 2, dropout )
#model = MLP_reg( window_len, hiddens, layers, 1, dropout )
#model = GCN_class( DGL_g, window_len, hiddens, 2, layers, dropout )
#model = GCN_reg( DGL_g, window_len, hiddens, 1, layers, dropout )
model = GAT_class( DGL_g, window_len, hiddens, 2, layers, head, dropout, negative_slope, residual )
#model = GAT_reg( DGL_g, window_len, hiddens, 1, layers, head, dropout, negative_slope, residual )



num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print('------------\nStarting model {}; \nNumber of Params: {}; Hidden: {}; Layers: {}\n------------'.format(model,num_params,hiddens,layers))

if not pred:
    """
    If not predicting, can just pass in the model.
    """
    model.to(device).float()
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

    model.to(device).float()
    predictor_model.to(device).float()

    cross_validation_with_val_set( dataset, model, folds, epochs, batch_size,
                                    lr, lr_decay_factor, lr_decay_step_size, node_num_per_graph,
                                    sequence_len, window_len, y_type, padding, weight_decay, pred, pred_len,
                                    predictor_model)