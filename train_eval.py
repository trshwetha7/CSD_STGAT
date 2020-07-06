""" training-evaluation pipeline
author: Chris Liu, Lavender Jiang
"""
import torch
import torch.nn as nn
from torch import tensor
import numpy as np
import pandas as pd
import torch.nn.functional as F
import time
from torch.optim import Adam
from sklearn.model_selection import KFold
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
from get_dataset import print_progress_bar
import enum
import random
import os
import shutil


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


def create_dir(path):
    if os.path.exists(path):
        shutil.rmtree(path)  # Delete existing logs in the same directory
    os.mkdir(path)


def cross_validation_with_val_set(model, params):
    dataset = params['dataset']
    val_losses, test_scores, durations, train_scores, epoch_fin = [], [], [], [], []

    path = params['path']  # tensorboard log
    create_dir(path)

    visualize = params['visualize']
    if visualize:
        viz_path = params['viz_path']  # visualization log
        create_dir(viz_path)

    writer = SummaryWriter(path)  # Writer for logging tensorboard

    for fold, (train_idx, test_idx,
               val_idx) in enumerate(zip(*k_fold(dataset, params['folds']))):

        print_progress_bar(0, params['epochs'] * 3,
                           prefix='Fold ' + str(fold) + ':\t\t',
                           suffix='Init', length=50)

        train_dataset = dataset.split(train_idx)
        test_dataset = dataset.split(test_idx)
        val_dataset = dataset.split(val_idx)
        train_dataset.transform_dataset(val_dataset, test_dataset)

        model.reset_parameters()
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
        patience = 20
        epoch_fin.append(-1)
        state_dict_best = None
        best_res = (np.inf, 0)  # Lowest loss, epochs since lowest loss
        for epoch in range(1, params['epochs'] + 1):
            train_F1, test_F1, val_loss = train_test_eval(model, optimizer, loaders,
                                                          epoch_index=epoch - 1, params=params, writer=writer)

            val_losses.append(val_loss)
            train_scores.append(train_F1)
            test_scores.append(test_F1)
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
    print('Val Loss: {:.4f}, Test F1 score: {:.3f} ± {:.3f}, Duration: {:.3f}, Finished at epoch {}'.
          format(loss_mean, test_acc_mean, test_acc_std, duration_mean, np.mean(np.asarray(epoch_fin))))

    if visualize:
        run_windowed_model(model, loaders['test'], optimizer, params, visualize=True)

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

    print_progress_bar(
        epoch_index * 3,
        params['epochs'] * 3,
        prefix='Fold ' + str(params['folds']) + ':\t\t',
        suffix='Training epoch {};'.format(epoch_index),
        length=50)

    train_acc, train_loss = train(model, loaders['train'], opt, params)
    train_acc_mean = np.asarray(train_acc).mean()

    print_progress_bar(
        epoch_index * 3 + 1,
        params['epochs'] * 3,
        prefix='Fold ' + str(params['folds']) + ':\t\t',
        suffix='Testing epoch {}; Train acc: {:.3%}'.format(
            epoch_index,
            train_acc_mean),
        length=50)  # train epoch done

    test_acc, test_loss = eval_model(model, loaders['test'], opt, params)
    test_acc_mean = np.asarray(test_acc).mean()

    print_progress_bar(
        epoch_index * 3 + 2,
        params['epochs'] * 3,
        prefix='Fold ' + str(params['folds']) + ':\t\t',
        suffix='Validating epoch {}; Test acc: {:.3%}'.format(epoch_index, test_acc_mean),
        length=50)  # test epoch done

    val_acc, val_loss = eval_model(model, loaders['val'], opt, params)  # val epoch done

    # log progress
    writer.add_scalar('train/fold_' + str(params['folds']) + '/loss', train_loss, epoch_index)
    writer.add_scalar('test/fold_' + str(params['folds']) + '/loss', test_loss, epoch_index)
    writer.add_scalar('validation/fold_' + str(params['folds']) + '/loss', val_loss, epoch_index)

    for i in range(loaders['train'].dataset.classes):
        writer.add_scalar('train/fold_' + str(params['folds']) + '/acc/class' + str(i), train_acc[i], epoch_index)
        writer.add_scalar('test/fold_' + str(params['folds']) + '/acc/class' + str(i), test_acc[i], epoch_index)
        writer.add_scalar('validation/fold_' + str(params['folds']) + '/acc/class' + str(i), val_acc[i], epoch_index)

    val_acc_mean = np.asarray(val_acc).mean()

    writer.add_scalar('train/fold_' + str(params['folds']) + '/acc/average', train_acc_mean, epoch_index)
    writer.add_scalar('test/fold_' + str(params['folds']) + '/acc/average', test_acc_mean, epoch_index)
    writer.add_scalar('validation/fold_' + str(params['folds']) + '/acc/average', val_acc_mean, epoch_index)

    return train_acc_mean, test_acc_mean, val_loss


def eval_model(model, loader, opt, params, visualize=False):
    model.eval()
    return run_windowed_model(model, loader, opt, params, visualize)


def train(model, loader, opt, params, visualize=False):
    model.train()
    return run_windowed_model(model, loader, opt, params, visualize)


def run_windowed_model(model, loader, opt, params, visualize=False):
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

    if visualize:
        d = {}

    batch_num = 0
    total_loss = 0
    total_elems = 0
    total_F1 = [0] * loader.dataset.classes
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
                x_curr = torch.reshape(x_curr,
                                       (x_curr.shape[0], x_curr.shape[1], x_curr.shape[2] * 2))

            out = model(x_curr)
            y_true = y_temp.cpu().numpy()
            y_pred = out.max(1)[1].cpu().numpy()

            if visualize:
                d[str(time_step)+'true'] = y_true
                d[str(time_step)+'pred'] = y_pred

            # Calculate and add loss
            if model.training:
                loss_temp = loss_fun(out, y_temp)
                loss_temp.backward()
                opt.step()
                loss += loss_temp.detach()
            else:
                with torch.no_grad():
                    loss += loss_fun(out, y_temp).detach()

            # Find the accuracy of the model
            F1 = f1_score(y_true, y_pred, average=None)
            # out will have switched its 1 and 2 axis here
            for i in range(len(total_F1)):
                total_F1[i] += F1[i]
            total_elems += 1

        total_loss += loss.detach()
        batch_num += 1
    total_F1 = [item / total_elems for item in total_F1]

    if visualize:
        df = pd.DataFrame(d)
        df.to_pickle(params['viz_path']+'/viz.pkl')

    return total_F1, torch.true_divide(total_loss, batch_num)
