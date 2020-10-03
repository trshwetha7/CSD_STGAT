import dgl
import scipy
import numpy as np
from sklearn.model_selection import KFold
import torch
import os
import torch.nn.functional as F
import warnings
from sklearn.metrics import cohen_kappa_score
from mat73 import loadmat as loadmat73
import time
import datetime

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

def get_width_support(args, device):
    support = torch.linspace(start=0.0, end=7.0, steps=args.support_size, device=device).unsqueeze(0)
    return support

def get_speed_support(args, device):
    support = torch.linspace(start=0.0, end=9.0, steps=args.support_size, device=device).unsqueeze(0)
    return support

def get_origin_support(args, sensor_loc, device):
    if args.use_sensor_loc_support:
        assert args.support_size == sensor_loc.shape[0]
        if args.task == 2:
            origin_support = sensor_loc[:, 0].unsqueeze(0)
        else:
            origin_support = sensor_loc[:, 1].unsqueeze(0)
    else:
        origin_support = torch.linspace(-50, 50, steps=args.support_size, device=device).unsqueeze(0)
    return origin_support

def eval_model(loader, optim, epoch, writer, model, args, weight_balancing, sensor_loc, device, prefix='train'):
    print_progress_bar(0,
                    len(loader),
                    prefix= prefix+' progress:\t',
                    suffix='At epoch {}'.format(epoch),
                    length=50)
    if args.task == 2 or args.task == 3:
        support = get_origin_support(args, sensor_loc, device)
    elif args.task == 4:
        support = get_speed_support(args, device)
    elif args.task == 5:
        support = get_speed_support(args, device)
    if prefix == 'train':
        model.train()
        if args.task > 1:
            support.requires_grad = True
    else:
        model.eval()

    loss_tot = 0
    est_loss_tot = 0
    metric_tot = 0
    correct_tot = 0
    false_negative_tot = 0
    false_positive_tot = 0
    tot_batches = 0
    tot_elem = 0
    metric = []

    start_time = time.time()
    time_left = 9999

    for data in loader:
        index = (tot_batches + epoch) % 5 if args.task==-1 else args.task
        print_progress_bar(tot_batches, 
                len(loader),
                prefix= prefix+' progress:\t',
                suffix='Epoch {}, '.format(epoch)+str(datetime.timedelta(seconds=time_left)),
                length=50)

        x = data['x'].to(device).float()
        if args.task <= 1:
            if args.task == 1:
                y_true = data['prediction'].to(device).long()
            elif args.task == 0:
                y_true = data['y'].to(device).long()
            y_true = torch.flatten(y_true, 0, 1)

        if prefix == 'train':
            res = model(x, tot_batches, epoch)
        else:
            with torch.no_grad():
                res = model(x, tot_batches, epoch)

        if index == 0 or index == 1:
            loss, score, false_negative, false_positive, correct, elem = get_loss_and_metric(res, y_true, weight_balancing)
            loss_tot += loss.detach().item()
            metric_tot += score
            correct_tot += correct
            false_negative_tot += false_negative.detach()
            false_positive_tot += false_positive.detach()
            tot_elem += elem      
            metric.append(score)

        elif index > 1:
            y_est, true_est, loss = get_est_loss(data, args, res, support, device, index)
            est_loss_tot += loss.detach().item()
            est_mse = (y_est-true_est).abs().detach().sum()/y_est.shape[0]
            metric.append(est_mse)
            writer.add_scalar(prefix+'/mse_batch', est_mse, tot_batches)

        if prefix == 'train':
            loss = loss / args.step_feat
            optim.zero_grad()
            loss.backward()
            optim.step()

        tot_batches += 1
        time_batch = time.time() - start_time
        time_left = time_batch * (len(loader) - tot_batches) / tot_batches

    metric = torch.tensor(metric, device=device)

    res = {}
    if args.task == 1 or args.task == 0:
        writer.add_scalar(prefix+'/loss', loss_tot/tot_batches, epoch)
        writer.add_scalar(prefix+'/metric', metric_tot/tot_batches, epoch)
        writer.add_scalar(prefix+'/false_neg', false_negative_tot/tot_elem, epoch)
        writer.add_scalar(prefix+'/false_pos', false_positive_tot/tot_elem, epoch)
        writer.add_scalar(prefix+'/accuracy', correct_tot/tot_elem, epoch)
        res['loss'] = loss_tot/tot_batches
        res['false_neg'] = false_negative_tot/tot_elem
        res['false_pos'] = false_positive_tot/tot_elem

    writer.add_scalar(prefix+'/metric_std', metric.std(), epoch)

    if args.task > 1:
        res['loss'] = est_loss_tot/tot_batches
        writer.add_scalar(prefix+'/est_loss', est_loss_tot/tot_batches, epoch)
        writer.add_scalar(prefix+'/metric_mean', metric.mean(), epoch)

    res['avg_metric'] = metric.mean()
    res['std_metric'] = metric.std()

    return res

def train_model(loader, optim, epoch, writer, model, args, weight_balancing, sensor_loc, device):
    return eval_model(loader, optim, epoch, writer, model, args, weight_balancing, sensor_loc, device, 'train')

def test_model(loader, optim, epoch, writer, model, args, weight_balancing, sensor_loc, device):
    return eval_model(loader, optim, epoch, writer, model, args, weight_balancing, sensor_loc, device, 'test')

def val_model(loader, optim, epoch, writer, model, args, weight_balancing, sensor_loc, device):
    return eval_model(loader, optim, epoch, writer, model, args, weight_balancing, sensor_loc, device, 'val')

def load_sensor_loc(args, device):
    if args.use_sensor_loc_support:
        if args.custom_sensor_loc is None:
            if args.patient == -1:
                temp_x = np.zeros((args.EEG_elec, 1))
                temp_y = np.zeros((args.EEG_elec, 1))
                patient_list = [1, 2, 4]
                for patient_id in patient_list:
                    temp = loadmat73('./Data/matlab_data_generation/sensor_locs_alphax_alphay_{}_{}.mat'.format(patient_id, args.EEG_elec))
                    temp_x += np.expand_dims(temp['Alpha_x'], 1)
                    temp_y += np.expand_dims(temp['Alpha_y'], 1)
                temp_x = temp_x / len(patient_list)
                temp_y = temp_y / len(patient_list)
            else:
                temp = loadmat73('./Data/matlab_data_generation/sensor_locs_alphax_alphay_{}_{}.mat'.format(args.patient, args.EEG_elec))
                temp_x = np.expand_dims(temp['Alpha_x'], 1)
                temp_y = np.expand_dims(temp['Alpha_y'], 1)
            res = torch.tensor(np.concatenate([temp_x, temp_y], axis=1))
        else:
            temp = loadmat73(args.custom_sensor_loc)
            temp_x = np.expand_dims(temp['Alpha_x'], 1)
            temp_y = np.expand_dims(temp['Alpha_y'], 1)
            res = torch.tensor(np.concatenate([temp_x, temp_y], axis=1))
        res = res.to(device).float()
    else:
        res = None
    return res

def convert_classes_back(args, y_est, support, index): 
    """
    Compute a weighted average based on the score
    """
    assert index > 1
    y_est = torch.exp(y_est)
    res = (y_est * support.repeat(y_est.shape[0], 1)).sum(dim=1, keepdim=True)
    return res

def save_checkpoint(model, optim, epoch, net_struct, args):
    if args.checkpoint_path is None:
        lst_temp = net_struct.keys().sort()
        name = './checkpoints/'+';'.join([key+':'+str(net_struct[key]) for key in lst_temp]) 
    else:
        name = args.checkpoint_path

    if not os.path.exists(name):
        os.makedirs(name)
    save_D = {
        'model_state_dict': model.state_dict()
    }
    if optim is not None:
        save_D['optimizer_state_dict'] = optim.state_dict()
    name = name + '/epoch_' + str(epoch)
    torch.save(save_D, name)

def load_checkpoint(model, optim, epoch, net_struct, args, g, device):
    if args.checkpoint_path is None:
        lst_temp = net_struct.keys().sort()
        name = './checkpoints/'+';'.join([key+':'+str(net_struct[key]) for key in lst_temp]) 
    else:
        name = args.checkpoint_path
    if args.resume_training:
        epoch_max = -1
        for item in os.listdir(name):
            if int(item.split('_')[1]) > epoch_max:
                epoch_max = int(item.split('_')[1])
        # If resuming training, return and load where last left off
        temp_D = torch.load(name + '/epoch_' + str(epoch_max))
        model.load_state_dict(temp_D['model_state_dict'])
        optim.load_state_dict(temp_D['optimizer_state_dict'])
        if args.net == 'pna' and args.update_avg_d:
            model.update_avg_d(g, device)
        return epoch_max + 1
    else: 
        try:
            # If testing, load the first epoch.
            temp_D = torch.load(name + '/epoch_' + str(epoch))
            model.load_state_dict(temp_D['model_state_dict'])
            if args.net == 'pna' and args.update_avg_d:
                model.update_avg_d(g, device)
        except:
            return -1 # -1 for missing file
        return 1 # 1 for success

def get_est_loss(data, args, y_est, support, device, index):
    assert index > 1
    loss = 0
    if index == 2:
        true_est = data['alphax'].to(device).float().squeeze(2)
    elif index == 3:
        true_est = data['alphay'].to(device).float().squeeze(2)
    elif index == 4:
        true_est = data['speed'].to(device).float().squeeze(1)
    elif index == 5:
        true_est = data['width'].to(device).float().squeeze(1)

    y_est = convert_classes_back(args, y_est, support, index)
    loss += F.mse_loss(y_est, true_est)
    return y_est, true_est, loss 

def get_loss_and_metric(y_pred, y_true, weight_balancing):
    pred_loss = F.nll_loss(
                        y_pred,
                        y_true,
                        weight=weight_balancing.detach()
                        )
    y_pred = torch.argmax(y_pred, dim=1)
    with warnings.catch_warnings():
        # Ignore the runtime errors caused by 100% correct
        warnings.simplefilter("ignore")
        score = cohen_kappa_score(
                            torch.flatten(y_pred).detach().cpu().numpy(),
                            torch.flatten(y_true).detach().cpu().numpy()
                            )
    if np.isnan(score):
        # Cohen's kappa can't return 1
        score = 1
    
    false_negative = torch.logical_and(y_pred==0, y_true!=0).float().sum().detach()
    false_positive = torch.logical_and(y_pred!=0, y_true==0).float().sum().detach()
    correct = (y_pred==y_true).float().sum().detach()
    elem = y_pred.detach().numel()

    return pred_loss, score, false_negative, false_positive, correct, elem
