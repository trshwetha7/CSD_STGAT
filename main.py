import torch
import numpy as np
import random
import argparse

from train_eval import cross_validation_with_val_set, paddings, y_types
from get_dataset import CSD_dataset
from modules.linear import MLP_class, MLP_reg, MLP_pred
from modules.conv1d import conv1d_class,conv1d_reg
from modules.gcn import GCN_class, GCN_reg
from modules.gat import GAT_class, GAT_reg
from modules.resnet import resnet18, resnet34, resnet101, resnet152, resnet50
from modules.lstm import LSTM_class

parser = argparse.ArgumentParser()
"""
Parameters for the problem.
Note: Pred_len is the length to predict. Beware that using any valid padding type
will reduce length of window_len from it.
"""
node_num_per_graph = 340
sequence_len = 749
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--log_path',type=str, default='runs/default')
parser.add_argument('--shuffle_steps', type=bool, default=True)
parser.add_argument('--window_len', type=int, default=200)
parser.add_argument('--folds', type=int, default=4)
parser.add_argument('--epochs', type=int, default=1000) #Cap
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--lr', type=float, default=0.0005)
parser.add_argument('--lr_decay_factor', type=float, default=0.5)
parser.add_argument('--lr_decay_step_size', type=int, default=35)
parser.add_argument('--weight_decay', type=float, default=0.0005)
parser.add_argument('--pred', type=bool, default=False)
parser.add_argument('--pred_len', type=int, default=60)
parser.add_argument('--denoise', type=bool, default=True)
parser.add_argument('--downsample', type=int, default=0) #Skipping every n samples every time step
parser.add_argument('--alpha', type=float, default=1.0) #Tuning parameter for graph denoising
parser.add_argument('--padding', type=str, default='valid_mid') #Can be right, left, valid_right, valid_left, valid_mid

parser.add_argument('--net', type=str, default='MLP')
parser.add_argument('--resnet_id', type=int, default=0)
parser.add_argument('--layers', type=int, default=4)
parser.add_argument('--hiddens', type=int, default=512)
parser.add_argument('--heads', type=int, default=4)
parser.add_argument('--negative_slope', type=float, default=0.01)
parser.add_argument('--dropout', type=float, default=0.5)
parser.add_argument('--kernel_num_1', type=int, default=100)
parser.add_argument('--kernel_num_2', type=int, default=160)
parser.add_argument('--residual', type=bool, default=False)
parser.add_argument('--lstm_bidirectional', type=bool, default=False)

args = parser.parse_args()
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

y_type = y_types.classification #Currently only support this
padding_dict = { 
    'valid_mid': paddings.valid_mid,
    'valid_left': paddings.valid_left,
    'valid_right': paddings.valid_right,
    'left': paddings.left,
    'right': paddings.right
}
padding = padding_dict[args.padding]

path = '/afs/ece.cmu.edu/usr/xujinl/CSD/Data/ready_data/' #Will search for data in this path
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

"""
Dataset processing. 
"""
alpha = 1
high_SNR_set = [0,2,3,4,6,7,8,9,10,11,14,17,18,19,21]
all_set = []

dataset = CSD_dataset( root_path=path, episode_lst=all_set, alpha=alpha, downsample=args.downsample ).read()

if args.denoise:
    dataset.denoise()

dataset.normalize_dataset()
dataset.summarize()

DGL_g = dataset.get_DGL_graph(args.batch_size)
g = dataset.get_adj()

"""
Model definitions
"""
if args.net == 'CONV1D':
    model = conv1d_class( args.kernel_num_1, args.kernel_num_2, args.window_len,  args.dropout ) #Currently only support 300 length
elif args.net == 'MLP':
    model = MLP_class(  args.window_len,  args.hiddens,  args.layers, 2,  args.dropout )
elif args.net == 'GCN':
    model = GCN_class( DGL_g,  args.window_len,  args.hiddens, 2,  args.layers,  args.dropout )
elif args.net == 'GAT':
    model = GAT_class( DGL_g,  args.window_len,  args.hiddens, 2,  args.layers,  args.head,  args.dropout,  args.negative_slope,  args.residual )
elif args.net == 'RES':
    assert args.window_len==200
    resnets = [resnet18, resnet101, resnet152, resnet34, resnet50]
    model = resnets[args.resnet_id](num_classes=2)
elif args.net == 'LSTM':
    model = LSTM_class(1, args.hiddens, args.layers, args.dropout, args.lstm_bidirectional, 2)
else:
    raise NotImplementedError('Network not implemented!')

num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print('------------\nStarting model {}; \nNumber of Params: {}; \n------------'.format(model,num_params))

if not  args.pred:
    """
    If not predicting, can just pass in the model.
    """
    model.to(device).float()
    cross_validation_with_val_set( dataset, model,  args.folds,  args.epochs,  args.batch_size,
                                     args.lr,  args.lr_decay_factor,  args.lr_decay_step_size, node_num_per_graph,
                                    sequence_len,  args.window_len, y_type, padding, args.weight_decay, args.shuffle_steps, args.log_path)
