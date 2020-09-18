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

def eval_model(loader, optim, epoch, writer, model, args, weight_balancing, sensor_loc, device, prefix='train'):
    print_progress_bar(0,
                    len(loader),
                    prefix= prefix+' progress:\t',
                    suffix='At epoch {}'.format(epoch),
                    length=50)

    if prefix == 'train':
        model.train()
        sensor_loc.requires_grad = True
    else:
        model.eval()

    pred_loss_tot = 0
    class_loss_tot = 0
    est_loss_tot = 0
    pred_metric_tot = 0
    correct_class_tot = 0
    correct_pred_tot = 0
    pred_false_negative_tot = 0
    pred_false_positive_tot = 0
    class_metric_tot = 0
    class_false_negative_tot = 0
    class_false_positive_tot = 0
    tot_batches = 0
    tot_elem_class = 0
    tot_elem_pred = 0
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
        if args.task == -1 or args.task == 1:
            y_pred_true = data['prediction'].to(device).long()
            y_pred_true = torch.flatten(y_pred_true, 0, 1)
        if args.task == -1 or args.task == 0:
            y_class_true = data['y'].to(device).long()
            y_class_true = torch.flatten(y_class_true, 0, 1)

        if prefix == 'train':
            if args.task == -1:
                model.switch_branch( index )
            res = model(x, tot_batches, epoch)
        else:
            with torch.no_grad():
                res = model(x, tot_batches, epoch)

        if index == 0:
            loss, class_score, class_false_negative, class_false_positive, correct, elem = get_loss_and_metric(res, y_class_true, weight_balancing)
            class_loss_tot += loss.detach().item()
            class_metric_tot += class_score
            correct_class_tot += correct
            class_false_negative_tot += class_false_negative.detach()
            class_false_positive_tot += class_false_positive.detach()
            tot_elem_class += elem
            if args.task != -1:
                metric.append(class_score)

        elif index == 1:
            loss, pred_score, pred_false_negative, pred_false_positive, correct, elem = get_loss_and_metric(res, y_pred_true, weight_balancing)
            pred_loss_tot += loss.detach().item()
            pred_metric_tot += pred_score
            correct_pred_tot += correct
            pred_false_negative_tot += pred_false_negative.detach()
            pred_false_positive_tot += pred_false_positive.detach()
            tot_elem_pred += elem            
            if args.task != -1:
                metric.append(pred_score)

        elif index > 1:
            y_est, true_est, loss = get_est_loss(data, args, res, sensor_loc, device, index)
            est_loss_tot += loss.detach().item()
            est_mse = (y_est-true_est).abs().detach().sum()/y_est.shape[0]
            if args.task != -1:
                metric.append(est_mse)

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
    if args.task == 1 or args.task == -1:
        writer.add_scalar(prefix+'/pred_loss', pred_loss_tot/tot_batches, epoch)
        writer.add_scalar(prefix+'/pred_metric', pred_metric_tot/tot_batches, epoch)
        writer.add_scalar(prefix+'/pred_false_neg', pred_false_negative_tot/tot_elem_pred, epoch)
        writer.add_scalar(prefix+'/pred_false_pos', pred_false_positive_tot/tot_elem_pred, epoch)
        writer.add_scalar(prefix+'/accuracy', correct_pred_tot/tot_elem_pred, epoch)
        res['loss'] = pred_loss_tot/tot_batches
        res['false_neg'] = pred_false_negative_tot/tot_elem_pred
        res['false_pos'] = pred_false_positive_tot/tot_elem_pred

    if args.task == 0 or args.task == -1:
        writer.add_scalar(prefix+'/class_loss', class_loss_tot/tot_batches, epoch)
        writer.add_scalar(prefix+'/class_metric', class_metric_tot/tot_batches, epoch)
        writer.add_scalar(prefix+'/class_false_neg', class_false_negative_tot/tot_elem_class, epoch)
        writer.add_scalar(prefix+'/class_false_pos', class_false_positive_tot/tot_elem_class, epoch)
        writer.add_scalar(prefix+'/accuracy', correct_class_tot/tot_elem_class, epoch)
        res['loss'] = class_loss_tot/tot_batches
        res['false_neg'] = class_false_negative_tot/tot_elem_class
        res['false_pos'] = class_false_positive_tot/tot_elem_class

    if args.task != -1:
        writer.add_scalar(prefix+'/metric_std', metric.std(), epoch)

    if args.task > 1 or args.task == -1:
        res['loss'] = est_loss_tot/tot_batches
        writer.add_scalar(prefix+'/est_loss', est_loss_tot/tot_batches, epoch)
        writer.add_scalar(prefix+'/est_avg_loss', metric.mean(), epoch)

    res['avg_metric'] = metric.mean()
    res['std_metric'] = metric.std()

    return res

def train_model(loader, optim, epoch, writer, model, args, weight_balancing, sensor_loc, device):
    return eval_model(loader, optim, epoch, writer, model, args, weight_balancing, sensor_loc, device, 'train')

def test_model(loader, optim, epoch, writer, model, args, weight_balancing, sensor_loc, device):
    return eval_model(loader, optim, epoch, writer, model, args, weight_balancing, sensor_loc, device, 'test')

def val_model(loader, optim, epoch, writer, model, args, weight_balancing, sensor_loc, device):
    return eval_model(loader, optim, epoch, writer, model, args, weight_balancing, sensor_loc, device, 'val')

def load_sensor_loc(args):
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
    return res

def convert_classes_back(y_est, sensor_loc, index): 
    """
    Compute a weighted average based on the score
    """
    assert index > 1
    y_est = torch.exp(y_est)
    if index == 2:
        x = sensor_loc[:,0].unsqueeze(0)
        res = (y_est * x.repeat(y_est.shape[0], 1)).sum(dim=1, keepdim=True)
    elif index == 3:
        y = sensor_loc[:,1].unsqueeze(0)
        res = (y_est * y.repeat(y_est.shape[0], 1)).sum(dim=1, keepdim=True)
    elif index == 4:
        classes_real = torch.arange(start=1.0, end=9.0, step=0.5, device=y_est.device).repeat(y_est.shape[0],1)
        res = (y_est * classes_real).sum(dim=1, keepdim=True)
    elif index == 5:
        classes_real = torch.arange(start=0.05, end=6.55, step=0.05, device=y_est.device).repeat(y_est.shape[0],1)
        res = (y_est * classes_real).sum(dim=1, keepdim=True)
    return res

def save_checkpoint(model, optim, epoch, net_struct, args):
    if args.checkpoint_path is None:
        lst_temp = net_struct.keys().sort()
        name = './checkpoints/'+';'.join([key+':'+str(net_struct[key]) for key in lst_temp]) 
    else:
        name = args.checkpoint_path

    if not os.path.exists(name):
        os.makedirs(name)

    name = name + '/epoch_' + str(epoch)
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optim.state_dict()
    }, name)

def load_checkpoint(model, optim, epoch, net_struct, args):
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
        return epoch_max + 1
    else: 
        try:
            # If testing, load the first epoch.
            temp_D = torch.load(name + '/epoch_' + str(epoch))
            model.load_state_dict(temp_D['model_state_dict'])
        except:
            return -1 # -1 for missing file
        return 1 # 1 for success

def get_est_loss(data, args, y_est, sensor_loc, device, index):
    assert index > 1
    loss = 0
    if index == 2:
        true_x = data['alphax'].to(device).float().squeeze(2)
        diff = abs(sensor_loc[:,0].unsqueeze(0).repeat(y_est.shape[0],1) - true_x.repeat(1, sensor_loc.shape[0]))
        true_est = true_x
        true_classes_est = torch.argmax(diff, dim=1)
    elif index == 3:
        true_y = data['alphay'].to(device).float().squeeze(2)
        diff = abs(sensor_loc[:,1].unsqueeze(0).repeat(y_est.shape[0],1) - true_y.repeat(1, sensor_loc.shape[0]))
        true_est = true_y
        true_classes_est = torch.argmax(diff, dim=1)
    elif index == 4:
        true_speed = data['speed'].to(device).float().squeeze(1)
        classes_speed = torch.floor((true_speed - 1) // 0.5).long()
        true_est = true_speed
        true_classes_est = classes_speed.squeeze(1)
    elif index == 5:
        true_width = data['width'].to(device).float().squeeze(1)
        classes_width = torch.floor((true_width - 0.05)//0.05).long()
        true_est = true_width
        true_classes_est = classes_width.squeeze(1)

    if 'nll' in args.loss_type:
        loss += F.nll_loss(y_est, true_classes_est) 
        y_est = convert_classes_back(y_est, sensor_loc, index)
        if 'mse' in args.loss_type:
            loss = (1-args.mse_lambda) * loss + args.mse_lambda * F.mse_loss(y_est, true_est)
    elif 'mse' in args.loss_type:
        y_est = convert_classes_back(y_est, sensor_loc, index)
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
