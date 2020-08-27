import dgl
import scipy
import numpy as np
from sklearn.model_selection import KFold
import torch
import torch.nn.functional as F
import warnings
from sklearn.metrics import cohen_kappa_score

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
    skf = KFold(folds, shuffle=True, random_state=12345)

    test_indices, train_indices = [], []
    for _, idx in skf.split(torch.zeros(len(dataset))):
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


def train_model(train_loader, optim, epoch, epochs, writer, model, args, weight_balancing, device, ep=-1):
    print_progress_bar(0,
                len(train_loader),
                prefix='Training progress:\t',
                suffix='At epoch {}'.format(epoch),
                length=50)
    model.train()

    pred_loss_tot = 0
    est_loss_tot = 0
    pred_metric_tot = 0
    est_metric_tot = 0
    false_negative_tot = 0
    false_positive_tot = 0
    tot_batches = 0
    tot_elem = 0

    for data in train_loader:
        print_progress_bar(tot_batches,
            len(train_loader),
            prefix='Training progress:\t',
            suffix='At epoch {}'.format(epoch),
            length=50)
        x = data['x'].to(device).long()
        y_true = data['y'].to(device).long()
        y_true = torch.flatten(y_true, 0, 1)

        optim.zero_grad()

        if args.joint_estimate:
            y_pred, y_est = model(x)
        else:
            y_pred = model(x)

        pred_loss = F.nll_loss(
                        y_pred,
                        y_true,
                        weight=weight_balancing
                        )
        y_pred = torch.argmax(y_pred, dim=1)
        with warnings.catch_warnings():
            # Ignore the runtime errors caused by 100% correct
            warnings.simplefilter("ignore")
            score = cohen_kappa_score(
                                torch.flatten(y_pred).cpu().numpy(),
                                torch.flatten(y_true).cpu().numpy()
                                )
        if np.isnan(score):
            # Cohen's kappa can't return 1
            pred_metric_tot += 1
        else:
            pred_metric_tot += score
        false_negative_tot += torch.logical_and(y_pred==0, y_true!=0).float().sum().detach()
        false_positive_tot += torch.logical_and(y_pred!=0, y_true==0).float().sum().detach()
        tot_elem += y_pred.numel()
        tot_batches += 1

        if args.joint_estimate:
            true_width = data['width'].to(device).float().unsqueeze(1)
            true_speed = data['speed'].to(device).float().unsqueeze(1)
            true_x = data['alphax'].to(device).float().unsqueeze(1)
            true_y = data['alphay'].to(device).float().unsqueeze(1)
            true_est = torch.cat([true_width, true_speed, true_x, true_y], dim=1)

            if args.joint_est_quantized:
                raise NotImplementedError
            else:
                # Un-quantized regressive estimation of parameters
                est_loss = F.mse_loss(y_est, true_est)

            writer.add_scalar('train/diff_width_epoch_'+str(epoch), (y_est[:, 0]-true_est[:, 0]).abs().sum()/y_est.shape[0], tot_batches)
            writer.add_scalar('train/diff_speed_epoch_'+str(epoch), (y_est[:, 1]-true_est[:, 1]).abs().sum()/y_est.shape[0], tot_batches)
            writer.add_scalar('train/diff_alphax_epoch_'+str(epoch), (y_est[:, 2]-true_est[:, 2]).abs().sum()/y_est.shape[0], tot_batches)
            writer.add_scalar('train/diff_alphay_epoch_'+str(epoch), (y_est[:, 3]-true_est[:, 3]).abs().sum()/y_est.shape[0], tot_batches)

            loss = est_loss + pred_loss

        else:
            loss = pred_loss

        pred_loss_tot += pred_loss.detach()
        if args.joint_estimate:
            est_loss_tot += est_loss.detach()

        loss.backward()
        optim.step()

    if args.train_for_single_ep: # Legacy
        writer.add_scalar('train/pred_loss_ep'+str(ep), pred_loss_tot/tot_batches, epoch)
        if args.joint_estimate:
            writer.add_scalar('train/est_loss_ep'+str(ep), est_loss_tot/tot_batches, epoch)
            if args.joint_est_quantized:
                writer.add_scalar('train/est_metric_ep'+str(ep), est_metric_tot/tot_batches, epoch)
        writer.add_scalar('train/pred_metric_ep'+str(ep), pred_metric_tot/tot_batches, epoch)
        writer.add_scalar('train/false_neg_ep'+str(ep), false_negative_tot/tot_elem, epoch)
        writer.add_scalar('train/false_pos_ep'+str(ep), false_positive_tot/tot_elem, epoch)

    else:
        writer.add_scalar('train/pred_loss', pred_loss_tot/tot_batches, epoch)
        if args.joint_estimate:
            writer.add_scalar('train/est_loss', est_loss_tot/tot_batches, epoch)
        writer.add_scalar('train/pred_metric', pred_metric_tot/tot_batches, epoch)
        writer.add_scalar('train/false_neg', false_negative_tot/tot_elem, epoch)
        writer.add_scalar('train/false_pos', false_positive_tot/tot_elem, epoch)
    res = {'avg_est_loss': est_loss_tot.item()/tot_batches,
           'avg_pred_metric': pred_metric_tot.item()/tot_batches}
    return res


def test_model(test_loader, optim, epoch, epochs, writer, model, args, weight_balancing, device, ep=-1):
    model.eval()
    print_progress_bar(0,
                len(test_loader),
                prefix='Testing progress:\t',
                suffix='At epoch {}'.format(epoch),
                length=50)

    pred_loss_tot = 0
    est_loss_tot = 0
    pred_metric_tot = 0
    est_metric_tot = 0
    false_negative_tot = 0
    false_positive_tot = 0
    tot_batches = 0
    tot_elem = 0

    for data in test_loader:
        print_progress_bar(tot_batches,
            len(test_loader),
            prefix='Testing progress:\t',
            suffix='At epoch {}'.format(epoch),
            length=50)
        x = data['x'].to(device).long()
        y_true = data['y'].to(device).long()
        y_true = torch.flatten(y_true, 0, 1)

        if args.joint_estimate:
            with torch.no_grad():
                y_pred, y_est = model(x)
        else:
            with torch.no_grad():
                y_pred = model(x)

        pred_loss = F.nll_loss(
                        y_pred,
                        y_true,
                        weight=weight_balancing
                        )
        y_pred = torch.argmax(y_pred, dim=1)
        with warnings.catch_warnings():
            # Ignore the runtime errors caused by 100% correct
            warnings.simplefilter("ignore")
            score = cohen_kappa_score(
                                torch.flatten(y_pred).cpu().numpy(),
                                torch.flatten(y_true).cpu().numpy()
                                )
        if np.isnan(score):
            # Cohen's kappa can't return 1
            pred_metric_tot += 1
        else:
            pred_metric_tot += score
        false_negative_tot += torch.logical_and(y_pred==0, y_true!=0).float().sum()
        false_positive_tot += torch.logical_and(y_pred!=0, y_true==0).float().sum()
        tot_elem += y_pred.numel()
        tot_batches += 1

        if args.joint_estimate:
            # The estimation output will be of size [N (batched),1] for width
            true_width = data['width'].to(device).float().unsqueeze(1)
            true_speed = data['speed'].to(device).float().unsqueeze(1)
            true_x = data['alphax'].to(device).float().unsqueeze(1)
            true_y = data['alphay'].to(device).float().unsqueeze(1)
            true_est = torch.cat([true_width, true_speed, true_x, true_y], dim=1)
            if args.joint_est_quantized:
                raise NotImplementedError
            else:
                # Continuous regressive estimation of parameters
                est_loss = F.mse_loss(y_est, true_est)

                writer.add_scalar('test/diff_width_epoch_'+str(epoch), (y_est[:, 0]-true_est[:, 0]).abs().sum()/y_est.shape[0], tot_batches)
                writer.add_scalar('test/diff_speed_epoch_'+str(epoch), (y_est[:, 1]-true_est[:, 1]).abs().sum()/y_est.shape[0], tot_batches)
                writer.add_scalar('test/diff_alphax_epoch_'+str(epoch), (y_est[:, 2]-true_est[:, 2]).abs().sum()/y_est.shape[0], tot_batches)
                writer.add_scalar('test/diff_alphay_epoch_'+str(epoch), (y_est[:, 3]-true_est[:, 3]).abs().sum()/y_est.shape[0], tot_batches)

            loss = est_loss + pred_loss
        else:
            loss = pred_loss

        pred_loss_tot += pred_loss
        if args.joint_estimate:
            est_loss_tot += est_loss

    if args.train_for_single_ep:
        writer.add_scalar('est/pred_loss_ep'+str(ep), pred_loss_tot/tot_batches, epoch)
        if args.joint_estimate:
            writer.add_scalar('test/est_loss_ep'+str(ep), est_loss_tot/tot_batches, epoch)
            if args.joint_est_quantized:
                writer.add_scalar('test/est_metric_ep'+str(ep), est_metric_tot/tot_batches, epoch)
        writer.add_scalar('test/pred_metric_ep'+str(ep), pred_metric_tot/tot_batches, epoch)
        writer.add_scalar('test/false_neg_ep'+str(ep), false_negative_tot/tot_elem, epoch)
        writer.add_scalar('test/false_pos_ep'+str(ep), false_positive_tot/tot_elem, epoch)

    else:
        writer.add_scalar('test/pred_loss', pred_loss_tot/tot_batches, epoch)
        if args.joint_estimate:
            writer.add_scalar('test/est_loss', est_loss_tot/tot_batches, epoch)
            if args.joint_est_quantized:
                writer.add_scalar('test/est_metric', est_metric_tot/tot_batches, epoch)
        writer.add_scalar('test/pred_metric', pred_metric_tot/tot_batches, epoch)
        writer.add_scalar('test/false_neg', false_negative_tot/tot_elem, epoch)
        writer.add_scalar('test/false_pos', false_positive_tot/tot_elem, epoch)

    res = {'avg_est_loss': est_loss_tot.item() / tot_batches,
           'avg_pred_metric': pred_metric_tot.item() / tot_batches}
    return res
