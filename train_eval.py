import torch
import torch.nn as nn
from torch import tensor
import numpy as np
import torch.nn.functional as F
import time
from torch.optim import Adam
from sklearn.model_selection import KFold
from sklearn.metrics import cohen_kappa_score
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from modules.utils import print_progress_bar
import enum
import random
import os
import shutil
import pandas as pd


class paddings(enum.Enum):
    right = 0
    left = 1
    # mid = 2
    valid_left = 3
    valid_right = 4
    valid_mid = 5


valid_paddings = [
    paddings.valid_left,
    paddings.valid_right,
    paddings.valid_mid]
pad_paddings = [paddings.left, paddings.right]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def k_fold(dataset, folds):
    skf = KFold(folds, shuffle=True, random_state=12345)

    test_indices, train_indices = [], []
    for _, idx in skf.split(torch.zeros(len(dataset))):
        test_indices.append(torch.from_numpy(idx))

    val_indices = [test_indices[i - 1] for i in range(folds)]

    for i in range(folds):
        train_mask = torch.ones(len(dataset), dtype=torch.bool)
        train_mask[test_indices[i]] = 0
        train_mask[val_indices[i]] = 0
        train_indices.append(train_mask.nonzero().view(-1))

    return train_indices, test_indices, val_indices


def cross_validation_with_val_set(model, params):
    dataset = params['dataset']
    val_losses, test_scores, durations, train_scores, epoch_fin = [], [], [], [], []

    # keep log
    path = params['path']
    if os.path.exists(path):
        shutil.rmtree(path)  # Delete existing logs in the same directory
    os.makedirs(path)
    writer = SummaryWriter(path)  # Writer for logging tensorboard

    if params['use_neighb_sampling']:
        graph_sampler = dataset.fit_neighb_sample(params)

    for fold, (train_idx, test_idx,
               val_idx) in enumerate(zip(*k_fold(dataset, params['folds']))):
        params['fold'] = fold

        train_dataset = dataset.split(train_idx)
        test_dataset = dataset.split(test_idx)
        val_dataset = dataset.split(val_idx)
        train_dataset.transform_dataset(val_dataset, test_dataset)

        # GFT features conversion
        if params['use_neighb_sampling']:
            train_dataset.transform_neighb_sample(graph_sampler, params, device)
            test_dataset.transform_neighb_sample(graph_sampler, params, device)
            val_dataset.transform_neighb_sample(graph_sampler, params, device)

        print_progress_bar(0, params['epochs'] * 3,
                           prefix='\nFold ' + str(fold) + ':\t\t',
                           suffix='Init', length=50)

        model.reset_parameters()
        if params['parallel'] and torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)
        model = model.to(device).float()
        
        optimizer = Adam(model.parameters(), lr=params['lr'], weight_decay=params['weight_decay'])

        train_loader = DataLoader(train_dataset, batch_size=params['batch_size'], shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=params['batch_size'], shuffle=False)
        val_loader = DataLoader(val_dataset, batch_size=params['batch_size'], shuffle=False)
        loaders = {'train': train_loader, 'test': test_loader, 'val': val_loader}

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        t_start = time.perf_counter()

        total_epochs = params['epochs']
        epoch_fin = []
        patience = 100
        epoch_fin.append(-1)
        state_dict_best = None
        best_res = (np.inf, 0)  # Lowest loss, epochs since lowest loss
        for epoch in range(1, params['epochs'] + 1):
            train_metric, test_metric, val_loss = train_test_eval(model, optimizer, loaders,
                                                          epoch_index=epoch-1, params=params, writer=writer)

            val_losses.append(val_loss)
            train_scores.append(train_metric)
            test_scores.append(test_metric)
            if val_losses[-1] < best_res[0]:
                # If perform better than before, log the best loss and keep the state dict.
                state_dict_best = model.state_dict()
                best_res = (val_loss, 0)
            else:
                # If early termination requirement is met, will fill NaN's in the list that contains log for losses.
                if best_res[1] == patience:
                    val_losses[-1 * patience:] = patience * [np.nan]
                    train_scores[-1 * patience:] = patience * [np.nan]
                    test_scores[-1 * patience:] = patience * [np.nan]
                    durations[-1 * patience:] = patience * [np.nan]

                    val_losses += (total_epochs - epoch) * [np.nan]
                    train_scores += (total_epochs - epoch) * [np.nan]
                    test_scores += (total_epochs - epoch) * [np.nan]

                    durations += (total_epochs - epoch) * [np.nan]
                    model.load_state_dict(state_dict_best)
                    epoch_fin[-1] = epoch - patience
                    print('Finished early.')
                    break
                    # Early termination with backtrack if validation loss doesn't improve
                best_res = (best_res[0], best_res[1] + 1)

            if epoch % params['lr_decay_step_size'] == 0:
                for p in optimizer.param_groups:
                    p['lr'] = params['lr_decay_factor'] * p['lr']

        if epoch_fin[-1] == -1:
            if val_losses[-1] > best_res[0]:  # Finish while waiting
                waited = best_res[1]
                val_losses[-1 * waited:] = waited * [np.nan]
                train_scores[-1 * waited:] = waited * [np.nan]
                test_scores[-1 * waited:] = waited * [np.nan]
                durations[-1 * waited:] = waited * [np.nan]
                model.load_state_dict(state_dict_best)
                epoch_fin[-1] = epoch - waited
                print('Finished while waiting.')
            else:
                print('Finished with more potential.')
                epoch_fin[-1] = epoch
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        t_end = time.perf_counter()
        durations.append(t_end - t_start)

    loss, test_acc, duration = tensor(val_losses), tensor(test_scores), tensor(durations)
    loss = loss.view(params['folds'], total_epochs).cpu().numpy()
    test_acc = test_acc.view(params['folds'], total_epochs).cpu().numpy()
    duration = duration.cpu().numpy()

    loss, argmin = np.nanmin(loss, axis=1), np.nanargmin(loss, axis=1)
    test_acc = test_acc[np.arange(params['folds']), argmin]
    loss_mean = np.nanmean(loss)
    test_acc_mean = np.nanmean(test_acc)
    test_acc_std = np.nanstd(test_acc)
    duration_mean = np.nanmean(duration)
    print('Val Loss: {:.4f}, Test metric score: {:.3f} ± {:.3f}, Duration: {:.3f}, Finished at epoch {}'.
          format(loss_mean, test_acc_mean, test_acc_std, duration_mean, np.mean(np.asarray(epoch_fin))))

    return loss_mean, test_acc_mean


def train_test_eval(model, opt, loaders, epoch_index, params, writer):
    """ This function implements the training, testing, and eval of a model.
    Args:
        model: The model to be trained/tested/val-ed. (nn.Module)
        train_loader: The dataloader of training set. (DataLoader)
        test_loader: The dataloader of testing set. (DataLoader)
        val_loader: The dataloader for valiadation set. (DataLoader)
        optimizer: The optimizer for the model. (torch.optim)
        node_num_per_graph: The number of nodes in a graph. (integer)
        sequence_len: The length of a graph. (integer)
        window_len: The length of the sliding window. (integer)
        padding: The type of padding to use. For more details, look up run_windowed_model. (enum)
        pred: Wether using prediction task or not. (bool)
        pred_len: Length of prediction. (integer)
        writer: The tensorboardX summary writer.
        smoothing: Label smoothing parameter

    Returns:
        train_loss: Train loss.
        val_loss: Validation loss.
        test_acc: Test accuracy
    """

    if params['visualize'] and not os.path.isdir(params['viz_path']):
        os.makedirs(params['viz_path'])

    print_progress_bar(
        epoch_index * 3 + 1,
        params['epochs'] * 3,
        prefix='Fold ' + str(params['fold']) + ':\t\t',
        suffix='Training epoch {};'.format(epoch_index),
        length=50)

    train_acc, train_loss, d = train(model, loaders['train'], opt, params)

    if params['visualize']:
        df = pd.DataFrame(d)
        df.to_pickle(params['viz_path']+'/'+str(epoch_index)+'_train_viz.pkl')

    print_progress_bar(
        epoch_index * 3 + 2,
        params['epochs'] * 3,
        prefix='Fold ' + str(params['fold']) + ':\t\t',
        suffix='Testing epoch {}; Train acc: {:.3%}'.format(
            epoch_index,
            train_acc),
        length=50)  # train epoch done

    test_acc, test_loss, d = eval_model(model, loaders['test'], opt, params)

    if params['visualize']:
        df = pd.DataFrame(d)
        df.to_pickle(params['viz_path']+'/'+str(epoch_index)+'_test_viz.pkl')

    print_progress_bar(
        epoch_index * 3 + 3,
        params['epochs'] * 3,
        prefix='Fold ' + str(params['fold']) + ':\t\t',
        suffix='Validating epoch {}; Test acc: {:.3%}'.format(epoch_index, test_acc),
        length=50)  # test epoch done

    val_acc, val_loss, d = eval_model(model, loaders['val'], opt, params)

    if params['visualize']:
        df = pd.DataFrame(d)
        df.to_pickle(params['viz_path']+'/'+str(epoch_index)+'_val_viz.pkl')

    # log progress
    writer.add_scalar('train/fold_' + str(params['fold']) + '/loss', train_loss, epoch_index)
    writer.add_scalar('test/fold_' + str(params['fold']) + '/loss', test_loss, epoch_index)
    writer.add_scalar('validation/fold_' + str(params['fold']) + '/loss', val_loss, epoch_index)

    writer.add_scalar('train/fold_' + str(params['fold']) + '/acc', train_acc, epoch_index)
    writer.add_scalar('test/fold_' + str(params['fold']) + '/acc', test_acc, epoch_index)
    writer.add_scalar('validation/fold_' + str(params['fold']) + '/acc', val_acc, epoch_index)

    return train_acc, test_acc, val_loss


def eval_model(model, loader, opt, params):
    model.eval()
    return run_windowed_model(model, loader, opt, params)


def train(model, loader, opt, params):
    model.train()
    return run_windowed_model(model, loader, opt, params)


def run_windowed_model(model, loader, opt, params):
    """ This function does a single run through the loader.

    Args:
        model: The model to be trained / evaluated.
        loader: The dataloader to be used for training / evaluation.
        opt: The optimizer for the model.
        node_num_per_graph: The number of nodes in a graph. (integer)
        sequence_len: The length of all sequences. (integer)
        window_len: The length of the sliding window. (integer)
        padding: the type of padding to deal with invalid positions. (enum)

    Returns:
        acc: The accuracy of the whole run through dataloader.
        loss: The average loss across all batches.

    1. Will train the model if it's in training mode.
    2. Possible values for paddings argument:
        a. 'right': Pad zeros to the end and align the windowing result to the start of the window.
        b. 'left': Pad zeros to the start and align the windowing result to the end of the window.
        c. 'valid_left': Ignore the results that include invalid positions and align result to the left.
        d. 'valid_right': Ignore the results that include invalid positions and align result to the right.
        e. 'valid_mid': Ignore the results that include invalid positions and align result to the middle.
    """

    weight_balancing = params['weight_balancing'].to(device)
    loss_fun = nn.NLLLoss(weight=weight_balancing)

    if params['padding'] in valid_paddings:
        if params['padding'] is paddings.valid_mid:
            res_len = params['sequence_len'] - params['window_len'] // 2 * 2
        else:
            res_len = params['sequence_len'] - params['window_len']
    else:
        res_len = params['sequence_len']

    batch_num = 0
    total_loss = 0
    y_hat, y_res = [], []

    for data in loader:
        x = data['x']
        x = torch.flatten(x, 0, 1)

        feats = x.shape[2]
        imgs = x.shape[3]

        x = x.to(device).float()
        if params['padding'] is paddings.left:
            x = torch.cat(
                [x, torch.zeros(x.shape[0], params['window_len'] - 1, feats, imgs, device=device)],
                dim=1)
        elif params['padding'] is paddings.right:
            x = torch.cat(
                [torch.zeros(x.shape[0], params['window_len'] - 1, feats, imgs, device=device), x],
                dim=1)

        y = torch.flatten(data['y'], 0, 1).to(device)

        # If valid padding mode, only keep valid positions
        if params['padding'] is paddings.valid_right:
            y = y[:, params['window_len']:]
        elif params['padding'] is paddings.valid_left:
            y = y[:, :-1 * params['window_len']]
        elif params['padding'] is paddings.valid_mid:
            erase = params['window_len'] // 2
            y = y[:, erase:-1 * erase]

        if params['visualize']:
            d = {}
        else:
            d = None

        loss = 0
        all_steps = list(range(res_len))
        if params['shuffle_steps']:
            random.shuffle(all_steps)
        for time_step in all_steps:
            opt.zero_grad()
            y_temp = y[:, time_step]
            x_curr = x[:, time_step:time_step + params['window_len'], :, :]
            # Shape: [node, time steps, features, imagine/real]
            if params['dft']:
                x_curr = x_curr.transpose(1, 2)
                if x_curr.shape[3] == 2:
                    x_curr = torch.fft(x_curr, 1)
                else:
                    x_curr = torch.rfft(x_curr, 1, onesided=True)
                x_curr = x_curr.transpose(1, 2)

            if x_curr.shape[3] == 1:
                x_curr = x_curr.squeeze(3)
            else:
                x_curr = torch.flatten(x_curr, start_dim=2)

            out = model(x_curr)

            # Calculate and add loss
            if model.training:
                loss_temp = loss_fun(out, y_temp)
                loss_temp.backward()
                opt.step()
                loss += loss_temp.detach()
            else:
                with torch.no_grad():
                    loss += loss_fun(out, y_temp).detach()

            # Concatenate the results and real labels
            y_res.append(out.max(1)[1].cpu().numpy())
            y_hat.append(y_temp.cpu().numpy())

            if params['visualize']:
                d[str(time_step)+'true'] = y_hat[-1]
                d[str(time_step)+'pred'] = y_res[-1]

            total_loss += loss
            batch_num += 1

    # Find the accuracy of the model
    y_res = np.concatenate(y_res, axis=0)
    y_hat = np.concatenate(y_hat, axis=0)
    metric = cohen_kappa_score(y_res, y_hat)

    return metric, torch.true_divide(total_loss, batch_num), d
