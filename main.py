import torch
import numpy as np
import random
import argparse

from train_eval import cross_validation_with_val_set, paddings
from get_dataset import CSD_dataset
from modules.resnet import ResNet, BasicBlock, Bottleneck
from modules.linear import MLP_class
from modules.lstm import LSTM_class
from modules.inception import Inception_class

from render_CSD import CSD_visualizer

parser = argparse.ArgumentParser()
"""
Parameters for the problem.
Note: Pred_len is the length to predict. Beware that using any valid padding type
will reduce length of window_len from it.
"""
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--log_path',type=str, default='runs/default')
parser.add_argument('--shuffle_steps', type=bool, default=True)
parser.add_argument('--window_len', type=int, default=200)
parser.add_argument('--folds', type=int, default=4)
parser.add_argument('--epochs', type=int, default=400) #Cap
parser.add_argument('--batch_size', type=int, default=128)
parser.add_argument('--lr', type=float, default=0.00025)
parser.add_argument('--lr_decay_factor', type=float, default=0.5)
parser.add_argument('--lr_decay_step_size', type=int, default=35)
parser.add_argument('--weight_decay', type=float, default=0.0005)
parser.add_argument('--pred', type=bool, default=False)
parser.add_argument('--pred_len', type=int, default=60)
parser.add_argument('--denoise', type=bool, default=True)
parser.add_argument('--downsample', type=int, default=0) #Skipping every n samples every time step
parser.add_argument('--alpha', type=float, default=1.0) #Tuning parameter for graph denoising
parser.add_argument('--padding', type=str, default='valid_mid') #Can be right, left, valid_right, valid_left, valid_mid
parser.add_argument('--label_smoothing',type=float,default=0.1)
parser.add_argument('--dataset_size',type=int,default=-1)
parser.add_argument('--weight_balancing',type=bool,default=True)
parser.add_argument('--v_shuffle',type=bool,default=True)
#V shuffle should only be used when your algorithm does not require graph knowledge
parser.add_argument('--classes',type=int,default=2) #2,3,4
parser.add_argument('--transform',type=str,default='power,standard')
parser.add_argument('--append_diff_feat',type=bool,default=False)

parser.add_argument('--net', type=str, default='RES')
parser.add_argument('--resnet_block', type=str, default='basic') #Or bottleneck
parser.add_argument('--resnet_structure', type=str, default='2') #Comma delimited list, 4>length>0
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

struc_lst = [ int(item) for item in args.resnet_structure.split(',') ]
#Parse the structure list for resnet

node_num_per_graph = 340
sequence_len = 749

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
path = '/afs/ece.cmu.edu/usr/xujinl/CSD/Data/ready_data/' 
#Will search for data in this path

"""
Dataset processing. 
"""
if args.dataset_size==-1:
    episodes = []
else:
    episodes = list(range(args.dataset_size))

dataset = CSD_dataset( root_path=path, episode_lst=episodes, alpha=args.alpha, downsample=args.downsample )
#If don't want to unload all 150 episodes, specify 'max_graphs = 50' for dataset init call
if args.denoise:
    dataset.denoise()
if args.v_shuffle:
    dataset.vertical_shuffle()

in_feat = 1
classes = 4
if args.classes==3:
    dataset.shrink_class_3()
    classes = 3
elif args.classes==2:
    dataset.shrink_class_2()
    classes = 2
if args.append_diff_feat:
    dataset.append_diff_feat()
    in_feat = 3
    
dataset.summarize()

if args.weight_balancing:
    weight_balancing = dataset.weight_balance()
else:
    weight_balancing = torch.tensor([1.0] * classes)

DGL_g = dataset.get_DGL_graph(args.batch_size)
g = dataset.get_adj()
V = CSD_visualizer()

"""
Model definitions
"""
if args.net == 'MLP':
    model = MLP_class(in_feat, args.hiddens, args.layers, classes, dropout=0.5)
elif args.net == 'RES':
    assert args.window_len==200
    if args.resnet_block == 'basic':
        B = BasicBlock
    else:
        B = Bottleneck
    model = ResNet(B, struc_lst, classes, in_feat, args.dropout)
elif args.net == 'LSTM':
    model = LSTM_class(in_feat, args.hiddens, args.layers, args.dropout, args.lstm_bidirectional, classes)
elif args.net == 'Inception':
    model = Inception_class(args.window_len,in_feat, classes )
else:
    raise NotImplementedError('Network not implemented!')

num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print('------------\nStarting model {}; \nNumber of Params: {}; \n------------'.format(model,num_params))

if not  args.pred:
    cross_validation_with_val_set( dataset, model,  args.folds,  args.epochs,  args.batch_size,
                                     args.lr,  args.lr_decay_factor,  args.lr_decay_step_size, node_num_per_graph,
                                    sequence_len,  args.window_len, padding, args.weight_decay, args.shuffle_steps, args.log_path, weight_balancing,
                                    args.label_smoothing)
