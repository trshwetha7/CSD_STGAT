import argparse
import torch
import numpy as np 
import random
from get_dataset import DatasetCSD
from modules.utils import k_fold

def parse_main():
    parser = argparse.ArgumentParser()

    """
    General setup of problem
    """
    parser.add_argument('--seed', type=int, default=555)
    # The random see to use, for reproducibility
    parser.add_argument('--log_path', type=str, default='runs/')
    # The path to store the tensorboardx log.
    parser.add_argument('--fold', type=int, default=0)
    # The fold number to use when spliting one training dataset into train, test and val.
    parser.add_argument('--folds', type=int, default=4)  
    # note: folds >= 3
    parser.add_argument('--net', type=str, default='pna')
    # The graph network to use after feature extraction. 
    # Could be one of: gcn, tagcn, gat, pna, graphsage, MLP (Does not use graph).
    parser.add_argument('--step_feat', type=int, default=70)
    # The number of time steps to include as input
    parser.add_argument('--step_ahead', type=int, default=15)
    # The number of time steps to look ahead when generating the prediction ground truth.
    parser.add_argument('--patient', type=int, default=-1)
    # Which patient's headmodel to use. Could be -1, 1, 2, 4, 5. 
    # When=-1, will calculate the average of 1,2,4.
    parser.add_argument('--task', type=int, default=-1)
    # The task to perform, 0-5.
    # 0: Classification; 1: prediction; 2: X origin estimate; 3: Y origin estimate;
    # 4: Speed estimate; 5: Width estimate.
    parser.add_argument('--checkpoint_path', type=str, default=None)
    # The path to store or load checkpoint. 
    parser.add_argument('--train_only', action='store_true')
    # If specified, will not test.
    parser.add_argument('--test_only', action='store_true')
    # If specified, will only load the checkpoints and test (and val if available).
    parser.add_argument('--resume_training', action='store_true')
    # If specified, will load the checkpoint and resume the training process.
    parser.add_argument('--no_save', action='store_true')
    # If specifieed, will not store checkpoints.
    parser.add_argument('--update_avg_d', action='store_true')
    # If specified, will update the avg_d field of pna network.
    parser.add_argument('--original_density', type=int, default=-1)
    # When sharing models between densities, use this to indicate original densities

    """
    General hyper-parameters
    """
    parser.add_argument('--epochs', type=int, default=1) 
    # How many epochs to train for
    parser.add_argument('--batch_size', type=int, default=128)
    # Duh
    parser.add_argument('--lr', type=float, default=0.00025)
    # Learning rate
    parser.add_argument('--lr_decay_step_size', type=float, default=10) 
    # Specify how many steps to decay learning rate
    parser.add_argument('--lr_decay_factor', type=float, default=0.5) 
    # Specify how much to decay learning rate by. Value of 0.5 will decay by half.
    parser.add_argument('--weight_decay', type=float, default=0.0005)
    parser.add_argument('--subsampling', type=int, default=3)
    # The ratio to subsample the raw data when preprocessing.
    parser.add_argument('--overlap_window', action='store_true')
    # Whether windows will be overlapping when creating data from raw data.
    parser.add_argument('--use_sensor_loc_support', action='store_true')
    # If specified, will use the sensor_loc as the support for x,y origin estimate
    parser.add_argument('--support_size', type=int, default=80)
    # Specify the size of the support for aby estimation task

    """
    Dataset generation specifics
    """
    parser.add_argument('--dataset_dir_name', type=str, default='full_training_dataset_EEG_elec_20_Subject_124')
    # The name of the directory that contains the training data in Data/ready_data/.
    # Even if you are not training, still need to include since need to use training
    # data statistics to transform test or val set.
    parser.add_argument('--EEG_elec', type=int, default=20)
    # The electrode numbers in this dataset
    parser.add_argument('--custom_sensor_loc', type=str, default=None)
    # If is not None, will load a custom sensor_loc file.
    parser.add_argument('--test_dataset', type=str, default=None)
    # Directory for test dataset. Similar to training set.
    parser.add_argument('--val_dataset', type=str, default=None)
    # If it's not None, will do cross validation.
    parser.add_argument('--dataset_size', type=int, default=-1)
    # The number of epochs to include in training set. Leave at -1 to load all.
    parser.add_argument('--no_weight_balancing', action='store_false')
    # If specified, will not use weight balancing for classification and prediction.

    """
    Graph formation parameters
    """
    parser.add_argument('--graph_type', type=str, default='knn')
    # One of knn or thresholded_gaussian
    parser.add_argument('--g_threshold', type=float, default=30)
    parser.add_argument('--normalize', type=str, default=None)
    parser.add_argument('--hessian_param', type=float, default=None)
    parser.add_argument('--no_self_loop', action='store_true')
    parser.add_argument('--n_neighb', type=int, default=3)

    """
    ResNet hyperparameters
    """
    parser.add_argument('--resnet_type', type=str, default='34')
    parser.add_argument('--half_size', action='store_true')

    """
    Network structure hyperparameters
    """
    parser.add_argument('--extractor_type', type=str, default='resnet')
    parser.add_argument('--pred_layers', type=int, default=2)
    parser.add_argument('--pred_hiddens', type=int, default=4096)
    parser.add_argument('--est_layers', type=int, default=2)
    parser.add_argument('--est_hiddens', type=int, default=4096)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--readout_type', type=str, default='GlobalAttention')

    """
    Pre-processing options
    """
    parser.add_argument('--transform', type=str, default='normal,standard')
    parser.add_argument('--append_diff_feat', action='store_true')

    args = parser.parse_args()
    invalid_tail = 80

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
        'EEG_elec':args.EEG_elec,
        'subsampling': args.subsampling
    }

    if args.train_only and args.test_only:
        raise ValueError

    if (args.test_dataset is None and args.val_dataset is None) or (args.train_only):
        dataset = DatasetCSD(episode_lst=episodes,
                            dataset_params=dataset_params,
                            invalid_tail=invalid_tail,
                            transform=args.transform,
                            g_params=g_params)
        # If don't want to unload all 50 episodes, specify 'max_episodes = 20' for dataset init call, e.g.
        in_feat, weight_balancing, DGL_g, g = dataset.process_arguments(args)
        if not args.train_only:
            train_dataset, test_dataset, val_dataset = k_fold(dataset, args.folds, args.fold)
        else:
            train_dataset = dataset
            test_dataset = None
            val_dataset = None
        
    else: # If test only, also comes in this branch.
        train_dataset = DatasetCSD(episode_lst=episodes,
                            dataset_params=dataset_params,
                            invalid_tail=invalid_tail,
                            transform=args.transform,
                            g_params=g_params)
        # If don't want to unload all 50 episodes, specify 'max_episodes = 20' for dataset init call, e.g.
        in_feat, weight_balancing, DGL_g, g = train_dataset.process_arguments(args)

        dataset_params['dataset_dir'] = args.test_dataset
        test_dataset = DatasetCSD(episode_lst=episodes,
                            dataset_params=dataset_params,
                            invalid_tail=invalid_tail,
                            transform=args.transform,
                            g_params=g_params)
        _, _, _, _ = test_dataset.process_arguments(args)

        if args.val_dataset is not None:
            dataset_params['dataset_dir'] = args.val_dataset
            val_dataset = DatasetCSD(episode_lst=episodes,
                                dataset_params=dataset_params,
                                invalid_tail=invalid_tail,
                                transform=args.transform,
                                g_params=g_params)
            _, _, _, _ = val_dataset.process_arguments(args)
        else:
            val_dataset = None

    train_dataset.transform_dataset(test_dataset, val_dataset)
    datasets = (train_dataset, test_dataset, val_dataset)

    args_dict = {
        'args': args,
        'in_feat': in_feat,
        'weight_balancing': weight_balancing,
        'DGL_g': DGL_g,
        'g': g
    }
    return datasets, args_dict
