import argparse
import torch
import numpy as np 
import random
from get_dataset import DatasetCSD
from modules.utils import k_fold

def parse_main():
    parser = argparse.ArgumentParser()
    """
    Parameters for the problem.
    """
    parser.add_argument('--seed', type=int, default=555)
    parser.add_argument('--log_path', type=str, default='runs/')
    parser.add_argument('--visualize', action='store_true')  # true with flag; false without flag
    parser.add_argument('--viz_path', type=str, default='visualizations/default')
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--folds', type=int, default=4)  # note: folds >= 3
    parser.add_argument('--epochs', type=int, default=500)  # Cap
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=0.000000025)
    parser.add_argument('--lr_decay_factor', type=float, default=0.5)
    parser.add_argument('--lr_decay_step_size', type=int, default=35)
    parser.add_argument('--weight_decay', type=float, default=0.0005)
    parser.add_argument('--dataset_size', type=int, default=3)
    parser.add_argument('--no_weight_balancing', action='store_false')
    parser.add_argument('--classes', type=int, default=2)  # 2,3,4
    parser.add_argument('--save_model', type=str, default='trained_model/model.pt')
    parser.add_argument('--net', type=str, default='pna')
    parser.add_argument('--step_feat', type=int, default=200)
    parser.add_argument('--patient', type=int, default=1)
    # TODO: If -1, then takes the average of all the sensor_locs
    parser.add_argument('--end_to_end', type=int, default=0)
    parser.add_argument('--sep_training', action='store_true')
    parser.add_argument('--loss_type', type=str, default='nll,mse')
    parser.add_argument('--checkpoint_path', type=str, default=None)
    parser.add_argument('--test_dataset', type=str, default=None)
    parser.add_argument('--val_dataset', type=str, default=None)
    parser.add_argument('--extractor', type=str, default='resnet')
    parser.add_argument('--pred_layers', type=int, default=1)
    parser.add_argument('--pred_hiddens', type=int, default=4096)
    parser.add_argument('--est_layers', type=int, default=1)
    parser.add_argument('--est_hiddens', type=int, default=2048)
    parser.add_argument('--train_only', action='store_true')

    # Parameter estimation part
    parser.add_argument('--no_joint_estimate', action='store_true')
    parser.add_argument('--normalize_params', action='store_true')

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
    parser.add_argument('--resnet_type', type=str, default='18')

    # InceptionTime hyperparameters
    parser.add_argument('--filter_num', type=int, default=32)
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

    if (args.test_dataset is None and args.val_dataset is None) or (args.train_only):
        dataset = DatasetCSD(episode_lst=episodes,
                            dataset_params=dataset_params,
                            alpha=args.alpha,
                            invalid_tail=invalid_tail,
                            transform=args.transform,
                            g_params=g_params)
        # If don't want to unload all 50 episodes, specify 'max_episodes = 20' for dataset init call, e.g.
        in_feat, classes, mult, weight_balancing, DGL_g, g, V = dataset.process_arguments(args)
        if not args.train_only:
            train_dataset, test_dataset, val_dataset = k_fold(dataset, args.folds, args.fold)
        
    else:
        train_dataset = DatasetCSD(episode_lst=episodes,
                            dataset_params=dataset_params,
                            alpha=args.alpha,
                            invalid_tail=invalid_tail,
                            transform=args.transform,
                            g_params=g_params)
        # If don't want to unload all 50 episodes, specify 'max_episodes = 20' for dataset init call, e.g.
        in_feat, classes, mult, weight_balancing, DGL_g, g, V = train_dataset.process_arguments(args)

        dataset_params['dataset_dir'] = args.test_dataset
        test_dataset = DatasetCSD(episode_lst=episodes,
                            dataset_params=dataset_params,
                            alpha=args.alpha,
                            invalid_tail=invalid_tail,
                            transform=args.transform,
                            g_params=g_params)
        _, _, _, _, _, _, _ = test_dataset.process_arguments(args)

        dataset_params['dataset_dir'] = args.val_dataset
        val_dataset = DatasetCSD(episode_lst=episodes,
                            dataset_params=dataset_params,
                            alpha=args.alpha,
                            invalid_tail=invalid_tail,
                            transform=args.transform,
                            g_params=g_params)
        _, _, _, _, _, _, _ = val_dataset.process_arguments(args)

    train_dataset.transform_dataset(test_dataset, val_dataset)

    if not args.train_only:
        datasets = (train_dataset, test_dataset, val_dataset)
    else:
        datasets = (train_dataset)

    args_dict = {
        'args': args,
        'in_feat': in_feat,
        'classes': classes,
        'mult': mult,
        'weight_balancing': weight_balancing,
        'DGL_g': DGL_g,
        'g': g,
        'V': V,
        'ker_lst': ker_lst,
        'node_num_per_graph': node_num_per_graph,
        'sequence_len': sequence_len
    }
    return datasets, args_dict
