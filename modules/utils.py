import dgl
import scipy
import numpy as np
from sklearn.model_selection import KFold
import torch
import os
import torch.nn.functional as F
from sklearn.metrics import cohen_kappa_score
from mat73 import loadmat as loadmat73
import time
import datetime
from torch.utils.data import DataLoader

def stack_batch_graph(x,adj):
    if isinstance(adj, np.ndarray):
        N = adj.shape[0]
    else:
        N = adj.number_of_nodes()

    assert x.shape[0] % N == 0

    num_graphs = x.shape[0] // N
    graph_lst = [adj] * num_graphs

    if isinstance(adj, np.ndarray):
        batched_adj = scipy.linalg.block_diag(*graph_lst)
    else:
        batched_adj = dgl.batch(graph_lst)

    return batched_adj


def k_fold(dataset, folds, fold):
    skf = KFold(folds, shuffle=True, random_state=12345)

    test_indices, train_indices = [], []
    for _, idx in skf.split(torch.zeros(len(dataset))):
        test_indices.append(torch.from_numpy(idx).to(torch.long))

    val_indices = [test_indices[i - 1] for i in range(folds)]

    for i in range(folds):
        train_mask = torch.ones(len(dataset), dtype=torch.bool)
        train_mask[test_indices[i]] = 0
        train_mask[val_indices[i]] = 0
        train_indices.append(torch.nonzero(train_mask).view(-1))

    train_dataset = dataset.split(train_indices[fold])
    test_dataset = dataset.split(test_indices[fold])
    val_dataset = dataset.split(val_indices[fold])

    return train_dataset, test_dataset, val_dataset

def print_progress_bar(
        iteration,
        total,
        prefix='',
        suffix='',
        decimals=1,
        length=100,
        fill='█',
        print_end="\r"):
    """
    Call in a loop to create terminal progress bar
    Got from https://stackoverflow.com/questions/3173320/text-progress-bar-in-the-console
    @params:
        iteration   - Required  : current iteration (Int)
        total       - Required  : total iterations (Int)
        prefix      - Optional  : prefix string (Str)
        suffix      - Optional  : suffix string (Str)
        decimals    - Optional  : positive number of decimals in percent complete (Int)
        length      - Optional  : character length of bar (Int)
        fill        - Optional  : bar fill character (Str)
        printEnd    - Optional  : end character (e.g. "\r", "\r\n") (Str)
    """
    percent = ("{0:." + str(decimals) + "f}").format(100 *
                                                     (iteration / float(total)))
    filled_length = int(length * iteration // total)
    bar = fill * filled_length + '-' * (length - filled_length)
    print('\r%s |%s| %s%% %s' % (prefix, bar, percent, suffix), end=print_end)
    # Print New Line on Complete
    if iteration == total:
        print()

def get_support(args):
    if args.task == 2 or args.task == 3:
        start = -50
        end = -50
    elif args.task == 4:
        start = 0.0
        end = 7.0
    else:
        start = 0.0
        end = 9.0
    support = torch.linspace(start=start, end=end, steps=args.support_size).unsqueeze(0)
    return support

def get_loaders(args, datasets):
    train_dataset = datasets[0]
    loaders = []
    for dataset_id in range(len(datasets)):
        dataset = datasets[dataset_id]
        if dataset is not None:
            datasets[dataset_id] = dataset.modify_pred_dataset(args)
            loaders.append(DataLoader(dataset, batch_size=args.batch_size, shuffle=(dataset_id == 0)))
        else:
            loaders.append(None)

    return loaders[0], loaders[1], loaders[2]