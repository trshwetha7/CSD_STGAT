import dgl
import scipy
import numpy as np
from sklearn.model_selection import StratifiedKFold
import torch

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


def k_fold(dataset, folds):
    """
    Taken from pytorch geometric
    """
    skf = StratifiedKFold(folds, shuffle=True, random_state=12345)

    test_indices, train_indices = [], []
    for _, idx in skf.split(torch.zeros(len(dataset)), dataset.data.y):
        test_indices.append(torch.from_numpy(idx).to(torch.long))

    val_indices = [test_indices[i - 1] for i in range(folds)]

    for i in range(folds):
        train_mask = torch.ones(len(dataset), dtype=torch.bool)
        train_mask[test_indices[i]] = 0
        train_mask[val_indices[i]] = 0
        train_indices.append(train_mask.nonzero().view(-1))

    return train_indices, test_indices, val_indices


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

def train_model(loader, model, opt, loss_fun, device):
    batches = 0
    loss_batch = 0

    model.train()
    for data in loader:
        data = data.to(device).float()
        x = data['x']
        y_true = data['y']

        opt.zero_grad()
        y_res = model(x)
        loss = loss_fun(y_res, y_true)
        loss.backward()
        opt.step()

        loss_batch += loss.detach().item()
        batches += 1

    loss_batch = loss_batch / batches
    return loss_batch


def eval_model(loader, model, loss_fun, device):
    batches = 0
    loss_batch = 0

    model.eval()
    for data in loader:
        data = data.to(device).float()
        x = data['x']
        y_true = data['y']

        with torch.no_grad():
            y_res = model(x)
        loss = loss_fun(y_res, y_true)

        loss_batch += loss.item()
        batches += 1

    loss_batch = loss_batch / batches
    return loss_batch