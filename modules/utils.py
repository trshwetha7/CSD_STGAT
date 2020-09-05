import dgl
import scipy
import numpy as np
from sklearn.model_selection import KFold
import torch
import torch.nn.functional as F
import warnings
from sklearn.metrics import cohen_kappa_score
from mat73 import loadmat as loadmat73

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


def eval_model(loader, optim, epoch, epochs, writer, model, args, weight_balancing, device, training=True):
    num_models = len(model)
    print_progress_bar(0,
                    num_models*len(loader),
                    prefix='Training progress:\t',
                    suffix='At epoch {}'.format(epoch),
                    length=50)

    if training:
        for model_single in model:
            model_single.train()
        prefix = 'train'
    else:
        for model_single in model:
            model_single.eval()
        prefix = 'test'

    if args.end_to_end == 2:
        sensor_loc = loader.dataset.sensor_locs.detach()

    pred_loss_tot = [0] * (num_models+1)
    est_loss_tot = [0] * (num_models+1)
    pred_metric_tot = [0] * (num_models+1)
    false_negative_tot = [0] * (num_models+1)
    false_positive_tot = [0] * (num_models+1)
    tot_batches = 0
    tot_elem = [0] * (num_models+1)

    for data in loader:
        temp_est_true = None
        temp_est_pred = None
        temp_true_y = None
        temp_pred_y = None

        for model_id in range(num_models):
            print_progress_bar(tot_batches, 
                    num_models*len(loader),
                    prefix='Training progress:\t',
                    suffix='At epoch {}'.format(epoch),
                    length=50)

            x = data['x'].to(device).float()#.long()
            y_true = data['y'].to(device).long()
            y_true = torch.flatten(y_true, 0, 1)
            temp_true_y = y_true.detach()
            if not args.no_joint_estimate:
                y_pred, y_est = model[model_id](x, tot_batches, epoch)
                if temp_pred_y is None:
                    temp_pred_y = y_pred.detach()
                    if isinstance(y_est, tuple):
                        temp_est_pred = (
                            y_est[0].detach(),
                            y_est[1].detach(),
                            y_est[2].detach()
                        )
                    else:
                        temp_est_pred = y_est.detach()
                else:
                    temp_pred_y += y_pred.detach()
                    if isinstance(y_est, tuple):
                        temp_est_pred = (
                            temp_est_pred[0] + y_est[0].detach(),
                            temp_est_pred[1] + y_est[1].detach(),
                            temp_est_pred[2] + y_est[2].detach()
                        )
                    else:
                        temp_est_pred += y_est.detach()
            else:
                y_pred = model[model_id](x)
                if temp_pred_y is None:
                    temp_pred_y = y_pred.detach()
                else:
                    temp_pred_y += y_pred.detach()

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
                pred_metric_tot[model_id] += 1
            else:
                pred_metric_tot[model_id] += score
            false_negative_tot[model_id] += torch.logical_and(y_pred==0, y_true!=0).float().sum().detach()
            false_positive_tot[model_id] += torch.logical_and(y_pred!=0, y_true==0).float().sum().detach()
            tot_elem[model_id] += y_pred.detach().numel()

            if not args.no_joint_estimate:
                est_loss = 0
                true_width = data['width'].to(device).float().unsqueeze(1)
                true_speed = data['speed'].to(device).float().unsqueeze(1)
                true_x = data['alphax'].to(device).float().unsqueeze(1)
                true_y = data['alphay'].to(device).float().unsqueeze(1)
                true_est = torch.cat([true_width, true_speed, true_x, true_y], dim=1)
                temp_est_true = true_est.detach()

                if args.end_to_end == 2:
                    # Width is from 0.05cm - 6.4cm, 127 classes
                    classes_width = torch.floor((true_width - 0.05)//0.05).long()
                    # Speed is from 1mm - 8mm, 16 classes
                    classes_speed = torch.floor((true_speed - 1) // 0.5).long()
                    # Origin estimation find closest sensor, 256 or 20 classes
                    pair_xy = torch.cat([true_x, true_y], dim=1)
                    pair_xy = pair_xy.repeat(1, sensor_loc.shape[0]).reshape(-1, 2)
                    num_exes = true_x.shape[0]
                    diff = abs(pair_xy - sensor_loc.repeat(num_exes, 1))
                    classes_origin = torch.argmin( diff.sum(1).reshape(num_exes, -1), dim=1 )

                if 'nll' in args.loss_type:
                    if args.end_to_end == 2:
                        # If quantized, train using nll loss
                        est_loss += F.nll_loss(y_est[0], classes_origin) + \
                            F.nll_loss(y_est[1], classes_speed.squeeze(1)) + \
                                F.nll_loss(y_est[2], classes_width.squeeze(1))
                        y_est = convert_classes_back(y_est, sensor_loc)
                        if 'mse' in args.loss_type:
                            est_loss += F.mse_loss(y_est, true_est)
                    else:
                        raise NotImplementedError
                elif 'mse' in args.loss_type:
                    if args.end_to_end == 2:
                        # Restore to the real
                        y_est = convert_classes_back(y_est, sensor_loc)
                    # Un-quantized, train using mse loss
                    est_loss += F.mse_loss(y_est, true_est)

                writer.add_scalar(prefix+'/diff_width_epoch_'+str(epoch)+"_model_"+str(model_id), (y_est[:, 0]-true_est[:, 0]).abs().detach().sum()/y_est.shape[0], tot_batches)
                writer.add_scalar(prefix+'/diff_speed_epoch_'+str(epoch)+"_model_"+str(model_id), (y_est[:, 1]-true_est[:, 1]).abs().detach().sum()/y_est.shape[0], tot_batches)
                writer.add_scalar(prefix+'/diff_alphax_epoch_'+str(epoch)+"_model_"+str(model_id), (y_est[:, 2]-true_est[:, 2]).abs().detach().sum()/y_est.shape[0], tot_batches)
                writer.add_scalar(prefix+'/diff_alphay_epoch_'+str(epoch)+"_model_"+str(model_id), (y_est[:, 3]-true_est[:, 3]).abs().detach().sum()/y_est.shape[0], tot_batches)

                loss = est_loss + pred_loss
            else:
                loss = pred_loss

            pred_loss_tot[model_id] += pred_loss.detach().item()
            if not args.no_joint_estimate:
                est_loss_tot[model_id] += est_loss.detach().item()

            if training:
                loss = loss / args.step_feat / args.batch_size
                optim[model_id].zero_grad()
                loss.backward()
                optim[model_id].step()
            
            print((y_est[:, 0]-true_est[:, 0]).abs().sum()/y_est.shape[0])
            print((y_est[:, 1]-true_est[:, 1]).abs().sum()/y_est.shape[0])
            print((y_est[:, 2]-true_est[:, 2]).abs().sum()/y_est.shape[0])
            print((y_est[:, 3]-true_est[:, 3]).abs().sum()/y_est.shape[0])
            print(score)

        if args.ensemble > 1:
            # Get ensemble's combined results and metrics
            pred_loss = F.nll_loss(
                                temp_pred_y / num_models,
                                temp_true_y,
                                weight=weight_balancing
                                )
            y_pred = torch.argmax(temp_pred_y, dim=1)

            false_negative_tot[-1] += torch.logical_and(y_pred==0, temp_true_y!=0).float().sum().detach()
            false_positive_tot[-1] += torch.logical_and(y_pred!=0, temp_true_y==0).float().sum().detach()
            tot_elem[-1] += y_pred.numel()

            with warnings.catch_warnings():
                # Ignore the runtime errors caused by 100% correct
                warnings.simplefilter("ignore")
                score = cohen_kappa_score(
                                    torch.flatten(y_pred).cpu().numpy(),
                                    torch.flatten(temp_true_y).cpu().numpy()
                                    )
            if np.isnan(score):
                # Cohen's kappa can't return 1
                pred_metric_tot[-1] += 1
            else:
                pred_metric_tot[-1] += score

            if args.joint_est_quantized:
                raise NotImplementedError
            else:
                est_loss = F.mse_loss(temp_est_pred / num_models, temp_est_true)

            pred_loss_tot[-1] += pred_loss
            if not args.no_joint_estimate:
                est_loss_tot[-1] += est_loss

            y_est = temp_est_pred / num_models
            true_est = temp_est_true

            writer.add_scalar(prefix+'/diff_width_epoch_'+str(epoch)+"_combined", (y_est[:, 0]-true_est[:, 0]).abs().sum()/y_est.shape[0], tot_batches)
            writer.add_scalar(prefix+'/diff_speed_epoch_'+str(epoch)+"_combined", (y_est[:, 1]-true_est[:, 1]).abs().sum()/y_est.shape[0], tot_batches)
            writer.add_scalar(prefix+'/diff_alphax_epoch_'+str(epoch)+"_combined", (y_est[:, 2]-true_est[:, 2]).abs().sum()/y_est.shape[0], tot_batches)
            writer.add_scalar(prefix+'/diff_alphay_epoch_'+str(epoch)+"_combined", (y_est[:, 3]-true_est[:, 3]).abs().sum()/y_est.shape[0], tot_batches)
            tot_batches += 1

    res = {}
    for model_id in range(num_models):
        writer.add_scalar(prefix+'/pred_loss_model_'+str(model_id), pred_loss_tot[model_id]/tot_batches, epoch)
        if not args.no_joint_estimate:
            writer.add_scalar(prefix+'/est_loss_model_'+str(model_id), est_loss_tot[model_id]/tot_batches, epoch)
        writer.add_scalar(prefix+'/pred_metric_model_'+str(model_id), pred_metric_tot[model_id]/tot_batches, epoch)
        writer.add_scalar(prefix+'/false_neg_model_'+str(model_id), false_negative_tot[model_id]/tot_elem[model_id], epoch)
        writer.add_scalar(prefix+'/false_pos_model_'+str(model_id), false_positive_tot[model_id]/tot_elem[model_id], epoch)
        res['avg_est_loss_model_'+str(model_id)] = est_loss_tot[model_id].item()/tot_batches
        res['avg_pred_metric_model_'+str(model_id)] = pred_metric_tot[model_id].item()/tot_batches

    if args.ensemble > 1:
        writer.add_scalar(prefix+'/pred_loss_combined', pred_loss_tot[-1]/tot_batches, epoch)
        if not args.no_joint_estimate:
            writer.add_scalar(prefix+'/est_loss_combined', est_loss_tot[-1]/tot_batches, epoch)
        writer.add_scalar(prefix+'/pred_metric_combined', pred_metric_tot[-1]/tot_batches, epoch)
        writer.add_scalar(prefix+'/false_neg_combined', false_negative_tot[-1]/tot_elem[-1], epoch)
        writer.add_scalar(prefix+'/false_pos_combined', false_positive_tot[-1]/tot_elem[-1], epoch)
        res['avg_est_loss_combined'] = est_loss_tot[-1].item()/tot_batches
        res['avg_pred_metric_combined'] = pred_metric_tot[-1].item()/tot_batches
    return res

def train_model(loader, optim, epoch, epochs, writer, model, args, weight_balancing, device):
    return eval_model(loader, optim, epoch, epochs, writer, model, args, weight_balancing, device, True)

def test_model(loader, optim, epoch, epochs, writer, model, args, weight_balancing, device):
    return eval_model(loader, optim, epoch, epochs, writer, model, args, weight_balancing, device, False)

def load_sensor_loc(args):
    temp = loadmat73('./Data/matlab_data_generation/sensor_locs_alphax_alphay_{}_{}.mat'.format(args.patient, args.EEG_elec))
    temp_x = np.expand_dims(temp['Alpha_x'], 1)
    temp_y = np.expand_dims(temp['Alpha_y'], 1)
    return torch.tensor(np.concatenate([temp_x, temp_y], axis=1))

def convert_classes_back(y_est, sensor_loc): 
    classes_origin = y_est[0].reshape(-1, sensor_loc.shape[0]).argmax(1, keepdim=True)
    classes_speed = y_est[1].argmax(1, keepdim=True)
    classes_width = y_est[2].argmax(1, keepdim=True)

    real_origin = sensor_loc[classes_origin, :].squeeze(1).float()
    real_speed = 1.0 + classes_speed.float() * 0.5
    real_width = 0.05 + classes_width.float() * 0.05

    y_est = torch.cat( [real_width, real_speed, real_origin], dim=1 )
    return y_est