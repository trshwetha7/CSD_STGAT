import argparse
import torch
import numpy as np 
import random
from get_dataset import DatasetCSD
from train_eval import paddings

def parse_main():
    parser = argparse.ArgumentParser()
    """
    Parameters for the problem.
    """
    parser.add_argument('--seed', type=int, default=555)
    parser.add_argument('--log_path', type=str, default='runs/')
    parser.add_argument('--visualize', action='store_true')  # true with flag; false without flag
    parser.add_argument('--viz_path', type=str, default='visualizations/default')
    parser.add_argument('--no_shuffle_steps', action='store_false')
    parser.add_argument('--window_len', type=int, default=100)
    parser.add_argument('--folds', type=int, default=4)  # note: folds >= 3
    parser.add_argument('--epochs', type=int, default=500)  # Cap
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.000000025)
    parser.add_argument('--lr_decay_factor', type=float, default=0.5)
    parser.add_argument('--lr_decay_step_size', type=int, default=35)
    parser.add_argument('--weight_decay', type=float, default=0.0005)
    # Can be right, left, valid_right, valid_left, valid_mid
    parser.add_argument('--padding', type=str, default='valid_mid')
    parser.add_argument('--dataset_size', type=int, default=3)
    parser.add_argument('--no_weight_balancing', action='store_false')
    parser.add_argument('--v_shuffle', action='store_true')
    parser.add_argument('--classes', type=int, default=2)  # 2,3,4
    parser.add_argument('--save_model', type=str, default='trained_model/model.pt')
    parser.add_argument('--net', type=str, default='RES')
    parser.add_argument('--parallel', action='store_true')  
    parser.add_argument('--step_feat', type=int, default=200)
    parser.add_argument('--patient', type=int, default=1)
    parser.add_argument('--ensemble', type=int, default=1)
    parser.add_argument('--end_to_end', type=int, default=0)
    parser.add_argument('--sep_training', action='store_true')
    parser.add_argument('--loss_type', type=str, default='nll,mse')

    # Parameter estimation part
    parser.add_argument('--no_joint_estimate', action='store_true')
    parser.add_argument('--joint_est_net', type=str, default='MLP')
    parser.add_argument('--joint_in_layer', type=int, default=3)
    parser.add_argument('--joint_est_quantized', action='store_true')
    parser.add_argument('--normalize_params', action='store_true')
    parser.add_argument('--est_net_hiddens', type=int, default=512)
    parser.add_argument('--est_net_layers', type=int, default=4)
    parser.add_argument('--exp_archi', type=int, default=None)

    # Dataset generation specifics
    parser.add_argument('--dataset_dir_name', type=str, default='Subject_1_elec_256_speed_8.00_width_6.00_noise_perc_0.70')
    parser.add_argument('--EEG_elec', type=int, default=256)

    # Graph formation parameters
    parser.add_argument('--graph_type', type=str, default='thresholded_gaussian')
    parser.add_argument('--g_threshold', type=float, default=30)
    parser.add_argument('--normalize', type=str, default=None)
    parser.add_argument('--hessian_param', type=float, default=None)
    parser.add_argument('--no_self_loop', action='store_true')
    parser.add_argument('--n_neighb', type=int, default=3)

    # ResNet hyperparameters
    parser.add_argument('--resnet_block', type=str, default='basic')  # Or bottleneck
    parser.add_argument('--resnet_structure', type=str, default='1,1,1')
    # Comma delimited list, 4>length>0
    parser.add_argument('--resnet_filter_len', type=int, default=3)  # has to be odd
    parser.add_argument('--resnet_inplanes', type=int, default=16)
    parser.add_argument('--resnet_type', type=str, default='18')

    # InceptionTime hyperparameters
    parser.add_argument('--inception_kernel_size', type=str, default='3,7,11')   # Comma delimited list, length=3
    parser.add_argument('--residual', action='store_true')

    # LSTM hyperparameters
    parser.add_argument('--lstm_bidirectional', action='store_true')

    # Shared hyperparameters
    parser.add_argument('--layers', type=int, default=4)
    parser.add_argument('--hiddens', type=int, default=512)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--heads', type=int, default=6)
    parser.add_argument('--activation', type=str, default='relu')
    parser.add_argument('--embedding_size', type=int, default=10)
    parser.add_argument('--use_embeddings', action='store_true')
    parser.add_argument('--use_residual', action='store_true')
    parser.add_argument('--attn_dropout', type=float, default=0.3)
    parser.add_argument('--negative_slope', type=float, default=0.01)
    parser.add_argument('--k', type=int, default=2)
    parser.add_argument('--aggregation', type=str, default='mean')
    parser.add_argument('--readout_type', type=str, default='mean')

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

    node_num_per_graph = args.EEG_elec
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
        'n_neighb': args.n_neighb,
        'normalize': args.normalize,
        'threshold': args.g_threshold,
        'self_loop': not args.no_self_loop,
        'hessian_param': args.hessian_param
    }

    dataset_params = {
        'dataset_dir':args.dataset_dir_name,
        'EEG_elec':args.EEG_elec
    }

    dataset = DatasetCSD(episode_lst=episodes,
                        dataset_params=dataset_params,
                        alpha=args.alpha,
                        invalid_tail=invalid_tail,
                        transform=args.transform,
                        g_params=g_params)
    # If don't want to unload all 50 episodes, specify 'max_episodes = 20' for dataset init call, e.g.

    in_feat, classes, mult, weight_balancing, DGL_g, g, V = dataset.process_arguments(args)

    args_dict = {
        'args': args,
        'in_feat': in_feat,
        'classes': classes,
        'mult': mult,
        'weight_balancing': weight_balancing,
        'DGL_g': DGL_g,
        'g': g,
        'V': V,
        'struc_lst': struc_lst,
        'ker_lst': ker_lst,
        'padding':padding,
        'node_num_per_graph': node_num_per_graph,
        'sequence_len': sequence_len
    }
    return dataset, args_dict
