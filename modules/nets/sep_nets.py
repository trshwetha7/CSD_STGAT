from .resnet import resnet18, resnet101, resnet152, resnet34, resnet50
from .MS_resnet import MSResNet
from .inception_time import InceptionTime
from .linear import MLP
from .gat import GAT
from .gcn import GCN
from .pna_net import PNANet
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
import dgl.nn as dn
from ..utils import stack_batch_graph, get_support
import pytorch_lightning as pl
from torch.optim import Adam
import warnings
from sklearn.metrics import cohen_kappa_score
import numpy as np
from argparse import Namespace
import sklearn

class end2end_single_task(pl.LightningModule):
    def __init__(self, g, args, args2=None, temporal_label_only=False, train_loader=None, val_loader=None, test_loader=None):
        super(end2end_single_task, self).__init__()

        if isinstance(args, dict): # When loading the checkpoint
            # Remove model weights from the namespace
            new_D = dict()
            for _, (key, val) in enumerate(args.items()):
                if not torch.is_tensor(val):
                    new_D[key] = val
            args = Namespace(**new_D)
            self.save_hyperparameters(args2)
        else:
            self.save_hyperparameters(args)

        dropout = args.dropout

        self.temporal_label_only = temporal_label_only or args.temporal_label_only
        self.args = args
        self.g = g
        self.task = args.task
        self.extractor, out_size = get_extractor(dropout, args)
        self.lr = args.learning_rate
        self.weight_decay = args.weight_decay
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.val_losses = []
        self.test_labels_true = []
        self.test_labels_pred = []

        if args.task > 1:
            self.support = get_support(args)
        if args.task >= 3:
            self.pool, mult = get_pooling_layer(args, g, dropout)
        elif args.task == 2:
            mult = 1
        if args.task <= 1:
            self.g_layers = get_graph_layers(g, out_size, args.net, args.layers, args.hiddens, args.hiddens, dropout)
            if self.temporal_label_only:
                self.pool, mult = get_pooling_layer(args, g, dropout)
                assert mult == 1
            self.res_MLP = MLP(
                in_feature = args.hiddens,
                hidden_size = args.hiddens,
                num_layers = 2,
                output_size = 2,
                dropout = dropout
            )
        else:
            self.g_layers = get_graph_layers(g, out_size, args.net, args.layers, args.hiddens, args.hiddens, dropout)
            if args.task > 2:
                self.res_MLP = MLP(
                    in_feature = mult * args.hiddens,
                    hidden_size = args.hiddens,
                    num_layers = 2,
                    output_size = args.support_size,
                    dropout = dropout
                )
            else:
                self.res_MLP = MLP(
                    in_feature = mult * args.hiddens,
                    hidden_size = args.hiddens,
                    num_layers = 2,
                    output_size = 1,
                    dropout = dropout
                )

        self.reset_parameters()

    def add_aggregation_layer(self):
        self.pool, mult = get_pooling_layer(self.args, self.g, self.args.dropout)
        assert mult == 1
        # self.pool.reset_parameters()
        self.temporal_label_only = True

    def train_dataloader(self):
        return self.train_loader

    def val_dataloader(self):
        return self.val_loader

    def test_dataloader(self):
        return self.test_loader

    def update_avg_d(self, g):
        avg_d = get_avg_d(g)
        self.g_layers.update_avg_d(avg_d)

    def forward_step(self, batch, val=False, test=False, rep=None):
        """
        Calculates a forward step and it's loss, metric.

        Arguments:
            batch: The inputs and labels, x, y.
        Returns:
            loss: A torch tensor number for the step
            metric: A torch tensor number for the step
            fp: False positive. will only return this when task 0, 1
            fn: False negative. will only return this when task 0, 1
        """
        x, y = batch
        if rep is None:
            y_hat = self(x)
        else:
            self.train()
            y_hat = self(x)
            res = torch.zeros((y_hat.shape[0], y_hat.shape[1], rep), device=x.device)
            res[:,:,0] = y_hat
            for rep_id in range(rep-1):
                res[:,:,rep_id+1] = self(x)
            y_hat = res.mean(dim=-1)

        if len(y.shape)>1:
            y = y.flatten(0, 1)
        y = y.to(self.device)

        if self.task <= 1:
            loss, metric, fn, fp, var, res = get_loss_and_metric(y_hat, y, weight_balancing=self.args.weight_balancing, test=test)
            if test:
                self.test_labels_pred.append(res.detach())
                self.test_labels_true.append(y.detach())
            return (loss, metric, fn, fp, var)
        else:
            self.support = self.support.to(self.device)
            res, loss, metric = get_est_loss_percent(y, self.args, y_hat, self.support, val=val)
            if test:
                self.test_labels_pred.append(res.detach())
                self.test_labels_true.append(y.detach())
            return (loss, metric)

    def freeze_all(self):
        for parameter in self.parameters():
            parameter.requires_grad = False
    def unfreeze_all(self):
        for parameter in self.parameters():
            parameter.requires_grad = True
    @staticmethod
    def freeze(module):
        for parameter in module.parameters():
            parameter.requires_grad = False
    @staticmethod
    def unfreeze(module):
        for parameter in module.parameters():
            parameter.requires_grad = True

    def training_step(self, batch, batch_idx):
        ### Transfer learning logic
        if self.args.transfer:
            if len(self.val_losses) == 0:
                self.freeze_all()
                self.res_MLP.reset_parameters()
                self.unfreeze(self.res_MLP)
                self.unfreeze(self.g_layers)

            elif len(self.val_losses) >= 5 and self.val_losses[-1]-self.val_losses[-2]<1e-4:
                # TODO: Test if this transfer is successful.
                self.unfreeze_all()
        ### Transfer learnig logic

        res = self.forward_step(batch)
        loss = res[0]
        metric = res[1]
        result = pl.TrainResult(minimize=loss)
        shortcut = {
            'on_step': True,
            'logger': True,
            'on_epoch': True,
            'reduce_fx': torch.mean
        }
        result.log('loss', loss, prog_bar=True, **shortcut)
        if self.args.task <=1:
            result.log('train_fn', res[2], **shortcut)
            result.log('train_fp', res[3], **shortcut)
        result.log('train_metric', metric, prog_bar=True, **shortcut)
        return result

    def validation_step(self, batch, batch_idx):
        res = self.forward_step(batch, val=True)
        loss = res[0]
        metric = res[1]
        result = pl.EvalResult(checkpoint_on=loss, early_stop_on=loss)
        # Set validation loss as the early stopping and
        # checkpointing criterion
        shortcut = {
            'on_step': True,
            'logger': True,
            'on_epoch': True,
            'reduce_fx': torch.mean
        }
        result.log('val_loss', loss, **shortcut)
        if self.args.task <=1:
            result.log('val_fn', res[2], **shortcut)
            result.log('val_fp', res[3], **shortcut)
        result.log('val_metric', metric, **shortcut)

        # Log the val_loss in model
        if batch_idx == 0:
            self.val_losses.append([])
        self.val_losses[-1].append(loss.cpu())
        return result

    def test_step(self, batch, batch_idx):
        res = self.forward_step(batch, test=True, rep=None)
        loss = res[0]
        metric = res[1]
        result = pl.EvalResult()
        shortcut = {
            'on_step': True,
            'logger': True,
            'on_epoch': True,
            'reduce_fx': torch.mean,
            'sync_dist': True
        }
        result.log('test_loss', loss, **shortcut)
        if self.args.task <=1:
            result.log('test_fn', res[2], **shortcut)
            result.log('test_fp', res[3], **shortcut)
        result.log('test_metric', metric, **shortcut)
        return result

    def configure_optimizers(self):
        optim = Adam(
            self.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, 
                        factor=0.5, 
                        patience=self.args.decay_patience,
                        threshold=1e-5)
        return {'optimizer':optim,  
                'scheduler':scheduler, 
                'monitor': 'epoch_val_loss'}

    def forward(self, x):
        x = x.flatten(0, 1)
        g = stack_batch_graph(x, self.g)
        g = g.to(self.device)
        raw_feat = self.extractor(x)
        if self.task <= 1:
            h = self.g_layers(g=g, h=raw_feat, e=g.edata['weight'].to(self.device))
            if self.temporal_label_only:
                h = self.pool(g, h)
            res = self.res_MLP(h)
            res = F.log_softmax(res, dim=1)

        elif self.task > 2:
            h = self.g_layers(g=g, h=raw_feat, e=g.edata['weight'].to(self.device))
            h = self.pool(g, h)
            res = self.res_MLP(h)
            res = F.softmax(res, dim=1)
        else:
            h = self.g_layers(g=g, h=raw_feat, e=g.edata['weight'].to(self.device))
            res = self.res_MLP(h)
            res = res.reshape(-1, self.args.EEG_elec)
            res = F.log_softmax(res, dim=1)
        return res

    def reset_parameters(self):
        # self.extractor.reset_parameters()
        self.g_layers.reset_parameters()
        self.res_MLP.reset_parameters()

class pool_max_min_mean_std(object):
    def __init__(self, num_nodes):
        self.num_nodes = num_nodes

    def __call__(self, g, h):
        h_reshaped = h.view(h.shape[0] // self.num_nodes, self.num_nodes, -1)
        h_max = torch.max(h_reshaped, dim=1, keepdim=True)[0]
        h_min = torch.min(h_reshaped, dim=1, keepdim=True)[0]
        h_mean = torch.mean(h_reshaped, dim=1, keepdim=True)
        h_std = torch.std(h_reshaped, dim=1, keepdim=True)
        return torch.cat([h_max, h_min, h_mean, h_std], dim=1)

def get_pooling_layer(args, g, dropout):
    if args.readout_type == 'min_max_mean_std':
            pool = pool_max_min_mean_std(g.number_of_nodes())
            mult = 4
    elif args.readout_type == 'set2set':
        pool = dn.pytorch.glob.Set2Set(
            input_dim = args.hiddens,
            n_iters = g.number_of_nodes(),
            n_layers = 2
        )
        mult = 2
    elif args.readout_type == 'GlobalAttention':
        pool = dn.pytorch.glob.GlobalAttentionPooling(MLP(
            in_feature = args.hiddens,
            hidden_size = args.hiddens,
            num_layers = 2,
            output_size = 1,
            dropout = dropout
        ),
        MLP(
            in_feature = args.hiddens,
            hidden_size = args.hiddens,
            num_layers = 2,
            output_size = args.hiddens,
            dropout = dropout
        ))
        mult = 1
    elif args.readout_type == 'top1':
        pool = dn.pytorch.SortPooling(1)
        mult = 1
    elif args.readout_type == 'mean':
        pool = dn.pytorch.AvgPooling()
        mult = 1
    else:
        raise NotImplementedError
    return pool, mult

def get_extractor(dropout, args):
    if args.extractor_type == 'resnet':
        if args.resnet_type == '18':
            res = resnet18
        elif args.resnet_type == '101':
            res = resnet101
        elif args.resnet_type == '152':
            res = resnet152
        elif args.resnet_type == '34':
            res = resnet34
        elif args.resnet_type == '50':
            res = resnet50
        extractor = res(dropout=dropout, inplanes=64)
        if args.step_feat == 70:
            if int(args.resnet_type) == 50:
                out_size = 6144
            else:
                out_size = 3072
        else:
            raise NotImplementedError
    elif args.extractor_type == 'MS_resnet':
        extractor = MSResNet(1)
        out_size = 768
    elif args.extractor_type == 'inception':
        extractor = InceptionTime()
        out_size = 128
    elif args.extractor_type == 'MLP':
        extractor = MLP(1, 4096, 4, 4096, dropout)
        out_size = 4096
    return extractor, out_size

def get_avg_d(g):
    A = g.adjacency_matrix(transpose=True).to_dense()
    return dict(lin=torch.mean(A),
                exp=torch.mean(torch.exp(torch.div(1, A)) - 1),
                log=torch.mean(torch.log(A + 1)))

def get_graph_layers(g, in_size, layer_type, layers, hidden_size, output_size, dropout):
    if layer_type == 'gcn':
        return GCN(g, in_size, hidden_size, output_size, layers, F.relu, dropout)
    elif layer_type == 'pna':
        avg_d = get_avg_d(g)
        return PNANet(avg_d, in_size, output_size, hidden_size, layers, dropout)
    elif layer_type == 'gat':
        return GAT(g, layers, in_size, hidden_size, output_size, 6, F.elu, 0.5, 0.5, 0.01, True)
    elif layer_type == 'MLP':
        return MLP(in_size, hidden_size, layers, output_size, dropout=dropout)
    else:
        raise NotImplementedError

def get_est_loss(true_est, args, y_est, support, val=False):
    if args.task == 2:
        if args.loss_type == 'mse_nll':
            y_est_real, x_dist, y_dist = convert_origin_to_real(support, y_est, true_est, args)
            class_est_true = torch.argmin(x_dist + y_dist, dim=1)
            loss_nll = F.nll_loss(y_est, class_est_true)
            if not val:
                loss_mse = F.mse_loss(y_est_real, true_est)
                loss = args.alpha * loss_nll + (1-args.alpha) * loss_mse
            else:
                loss = loss_nll
        elif args.loss_type == 'dist':
            pass

    else:
        y_est_real = (y_est * support.repeat(y_est.shape[0], 1)).sum(dim=1, keepdim=True)
        loss = F.mse_loss(y_est_real, true_est)

    metric = F.l1_loss(y_est_real, true_est)
    return y_est, loss, metric

def get_est_loss_percent(true_est, args, y_est, support, val=False):
    assert args.task >= 3
    y_est_real = (y_est * support.repeat(y_est.shape[0], 1)).sum(dim=1, keepdim=True)
    loss = F.mse_loss(y_est_real, true_est)

    metric = F.l1_loss(y_est_real, true_est, reduction='none') / true_est
    metric = metric.mean()
    # Percentage metric
    return y_est, loss, metric

def convert_origin_to_real(support, y_est, true_est, args):
    support_x = support[:, 0].unsqueeze(0).repeat(y_est.shape[0], 1)
    support_y = support[:, 1].unsqueeze(0).repeat(y_est.shape[0], 1)
    y_est_exp = torch.exp(y_est)
    y_est_x_loc = (y_est_exp * support_x).sum(dim=1, keepdim=True)
    y_est_y_loc = (y_est_exp * support_y).sum(dim=1, keepdim=True)
    y_est_real = torch.cat([y_est_x_loc, y_est_y_loc], dim=1)

    x_dist = abs(true_est[:,0].unsqueeze(1).repeat(1, args.EEG_elec) - support_x)
    y_dist = abs(true_est[:,1].unsqueeze(1).repeat(1, args.EEG_elec) - support_y)

    return y_est_real, x_dist, y_dist

def get_loss_and_metric(y_pred, y_true, weight_balancing=False, test=False):
    if not weight_balancing:
        pred_loss = F.nll_loss(y_pred,
                               y_true)
    else:
        pred_loss = F.nll_loss(
                            y_pred,
                            y_true,
                            weight=torch.tensor([0.4,1.6],device=y_pred.device)
                            )
    threshold_pos = 0.5
    y_pred = torch.gt(y_pred[:,1] - y_pred[:,0], threshold_pos - 0.5)
    if test:
        print('\n',sklearn.metrics.confusion_matrix(y_true.cpu().numpy(), y_pred.cpu().numpy()))
    with warnings.catch_warnings():
        # Ignore the runtime errors caused by 100% correct
        warnings.simplefilter("ignore")
        y_true = torch.flatten(y_true)
        y_pred = torch.flatten(y_pred)
        score = torch.tensor(cohen_kappa_score(y_pred.cpu().numpy(), y_true.cpu().numpy()), device=y_pred.device)
    if torch.isnan(score):
        # Cohen's kappa can't return 1
        score.data = torch.tensor(1.0, dtype=float, device=y_pred.device)

    true_negative = torch.logical_and(y_pred==0, y_true==0).float().sum()
    true_positive = torch.logical_and(y_pred==1, y_true==1).float().sum()
    false_negative = torch.logical_and(y_pred==0, y_true!=0).float().sum()
    false_positive = torch.logical_and(y_pred!=0, y_true==0).float().sum()
    var = y_pred.float().std().item()

    return pred_loss, score, false_negative/(false_negative+true_positive), false_positive/(false_positive+true_negative), var, y_pred
