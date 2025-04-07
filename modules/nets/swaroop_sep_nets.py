from .resnet import resnet18, resnet101, resnet152, resnet34, resnet50
from .MS_resnet import MSResNet
from .inception_time import InceptionTime
from .linear import MLP
from .gat import GAT
from .gcn import GCN
from .pna_net import PNANet

from .swrp_stgat import STGAT
# from .stgat import STGAT # ----------> original stgat


from .swrp_stgat import STGAT
# from .stgat import STGAT # ----------> original stgat

import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl

from .speed_classif import SpeedClassif
from .origin_est import OriginEst
# from .width_classif import WidthClassif

import dgl.nn as dn
from ..utils import stack_batch_graph, get_support
import pytorch_lightning as pl
from torch.optim import Adam
import warnings
from sklearn.metrics import cohen_kappa_score
import numpy as np
from argparse import Namespace
import sklearn


class end2end_single_task_v2(pl.LightningModule):
    def __init__(self, g, args, args2=None, temporal_label_only=False, train_loader=None, val_loader=None,
                 test_loader=None):
        super(end2end_single_task_v2, self).__init__()

        print(args)
        
        if isinstance(args, dict):  # When loading the checkpoint    
            new_D = dict()
            for _, (key, val) in enumerate(
                    args.items()):  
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
        # self.extractor, out_size = get_extractor(dropout, args)     # get_extractor extracts the temporal feature. Removed in STGAT
        self.lr = args.learning_rate
        self.weight_decay = args.weight_decay
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.val_losses = []  
        self.test_labels_true = []  
        self.test_labels_pred = []  

        ## Parameters for STGAT
        self.step_feat = args.step_feat
        self.num_electrodes = args.num_electrodes
        self.heads = args.heads
        self.nhid = args.nhid
        self.stgat_blocks = args.stgat_blocks
        self.timeblock_layer = args.timeblock_layer

        self.mlp_layers = args.mlp_layers

        self.mlp_layers = args.mlp_layers

        ## Initilize the model blocks based on task 0-4
        if args.task > 1:
            self.support = get_support(args)
        if args.task >= 3:
            self.pool, mult = get_pooling_layer(args, g, dropout)
        elif args.task == 2:
            # mult = 1
            self.pool, mult = get_pooling_layer(args, g, dropout)

        
        if args.task <= 1:  # 0:Classification 1:Prediction 
            self.stgat = STGAT(g=g, num_nodes=args.num_electrodes * args.batch_size, num_timesteps_input=args.step_feat,
                               nheads=args.heads, nhid=args.nhid, layers=args.stgat_blocks,
                               timeblock_layer=args.timeblock_layer)
            # self.g_layers = get_graph_layers(g, out_size, args.net, args.layers, args.hiddens, args.hiddens, dropout)

            if self.temporal_label_only:  
                self.pool, mult = get_pooling_layer(args, g, dropout)
                assert mult == 1
            self.res_MLP = MLP(  # get MLP
                in_feature=args.nhid,  # in_feature dimension must match with nhid dimension in STGAT(nhid=args.nhid)
                hidden_size=args.nhid,  # modified from args.hidden to args.nhid
                num_layers=2,
                output_size=2,  # Specify the size of the support for aby estimation task
                dropout=dropout
            )


        else:  # 2: X & Y origin estimate; # 3: Speed estimate; 4: Width estimate
            # self.g_layers = get_graph_layers(g, out_size, args.net, args.layers, args.hiddens, args.hiddens, dropout)
            self.stgat = STGAT(g=g, num_nodes=args.num_electrodes * args.batch_size, num_timesteps_input=args.step_feat,
                               nheads=args.heads, nhid=args.nhid, layers=args.stgat_blocks,
                               timeblock_layer=args.timeblock_layer)
            if args.task > 4:
                self.res_MLP = MLP(
                    in_feature=mult * args.nhid,  # modified from args.hidden to args.nhid
                    hidden_size=args.nhid,
                    num_layers=2,
                    output_size=args.support_size,  # Specify the size of the support for aby estimation task
                    dropout=dropout
                )

            elif args.task == 4:
                print('Width Classification task')
                # self.width_classifier = WidthClassif(
                #     in_feats=mult * args.nhid,
                #     hidden_size=args.nhid,
                #     layers=args.mlp_layers,
                #     dropout=dropout
                # )
            elif args.task == 3:
                # classifying the speed into the classes of speed
                print('Speed Classification task')
                self.speed_classifier = SpeedClassif(
                    in_feature=mult * args.nhid,  # modified from args.hidden to args.nhid
                    hidden_size=args.nhid,
                    num_layers=args.mlp_layers,
                    dropout=dropout
                )

            elif args.task == 2:
                self.origin_est = OriginEst(
                    in_feature=mult * args.nhid,
                    output=4,
                    hidden_size=args.nhid,
                    num_layers=1,
                    dropout=0.2
                )

            elif args.task == 2:
                self.origin_est = OriginEst(
                    in_feature=mult * args.nhid,
                    output=4,
                    hidden_size=args.nhid,
                    num_layers=1,
                    dropout=0.2
                )

        self.reset_parameters()  


    def add_aggregation_layer(self):  
        self.pool, mult = get_pooling_layer(self.args, self.g, self.args.dropout)
        assert mult == 1
        # self.pool.reset_parameters()
        self.temporal_label_only = True

    def train_dataloader(self):  # loaders are defined in get_dataset.py which is imported in main_lightning
        return self.train_loader

    def val_dataloader(self):
        return self.val_loader

    def test_dataloader(self):
        return self.test_loader

    def update_avg_d(self, g):  # If specified, will update the avg_d field in pna nets. (only used in pna)
        avg_d = get_avg_d(g)
        self.g_layers.update_avg_d(avg_d)

    def forward_step(self, batch, val=False, test=False, rep=None):
        # used in the following class methods: def training_step, def validation_step, def test_step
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
        threshold_pos = 0.75  # The threshold for CSD positive
        x, y = batch  # x inputs, y labels
        x = x.to(self.device)
        y = y.to(self.device)
        x = x.to(self.device)
        y = y.to(self.device)
        if rep is None:  # for repeating multiple runs of the same model
            y_hat = self(x)  
        else:
            self.train()
            y_hat = self(x)
            res = torch.zeros((y_hat.shape[0], y_hat.shape[1], rep), device=x.device)
            res[:, :, 0] = y_hat
            for rep_id in range(rep - 1):
                res[:, :, rep_id + 1] = self(x)
            y_hat = res.mean(dim=-1)
            self.eval()

        if len(y.shape) > 1 and self.task != 2:  
            y = y.flatten(0, 1)
        y = y.to(self.device)

        if self.task <= 1:  # 0 classification 1 prediction ## <compute loss and metric>
            loss, metric, fn, fp, var, res = get_loss_and_metric(y_hat, y, self.args.weight_balancing, test, threshold_pos)  
            if test:
                self.test_labels_pred.append(res.detach()) 
                self.test_labels_true.append(y.detach())
            return (loss, metric, fn, fp, var)
        elif self.task > 4:
            self.support = self.support.to(self.device)
            res, loss, metric = get_est_loss_percent(y, self.args, y_hat, self.support, val=val)
            if test:
                self.test_labels_pred.append(res.detach())
                self.test_labels_true.append(y.detach())
            return (loss, metric)
        
        # added for task 3
        # elif self.task == 3:
        #     assert self.task == 3
        #     loss = self.rmse_loss(y_hat, y)
        #     total_loss = loss
        #     metric = loss

        #     if test:
        #         self.test_labels_pred.append(y_hat.detach())
        #         self.test_labels_true.append(y.detach())
            
        #     return (total_loss, metric)

        
        elif self.task == 4:
            assert self.task == 4
            y_class = self.width_to_class(y.squeeze())

            # print('y_hat shape:', y_hat.shape)
            # print('y_class shape:', y_class.shape)

            loss = F.cross_entropy(y_hat, y_class)
            _, predicted = torch.max(y_hat, 1)
            metric = (predicted == y_class).float().mean()

            if test:
                self.test_labels_pred.append(predicted.detach())
                self.test_labels_true.append(y_class.detach())
            
            return (loss, metric)

        # elif self.task == 4:
        #     assert self.task == 4
        #     loss = self.rmse_loss(y_hat, y)
        #     total_loss = loss
        #     metric = loss

        #     if test:
        #         self.test_labels_pred.append(y_hat.detach())
        #         self.test_labels_true.append(y.detach())
            
        #     return (total_loss, metric)
        
        elif self.task == 3: # classification of speed
            assert self.task == 3
            y_class = self.speed_to_class(y.squeeze())

            # loss = F.nll_loss(y_hat, y_class)

            # print('y_hat shape:', y_hat.shape)
            # print('y_class shape:', y_class.shape)

            # loss = F.cross_entropy(y_hat, y_class)
            loss = self.focal_loss(y_hat, y_class)
            
            _, predicted = torch.max(y_hat, 1)
            metric = (predicted == y_class).float().mean()

            if test:
                self.test_labels_pred.append(predicted.detach())
                self.test_labels_true.append(y_class.detach())

            return (loss, metric)

        # else:  # for task 2 (not trained, lack data)
        #     assert self.task == 2
        #     self.support = self.support.to(self.device)
        #     res, loss, metric = origin_loss(y, self.args, y_hat, self.support, val=val)
        #     if test:
        #         self.test_labels_pred.append(res.detach())
        #         self.test_labels_true.append(y.detach())
        #     return (loss, metric)
        else:
            assert self.task == 2
            y_class = y.squeeze()

            # print('y_hat shape:', y_hat.shape)
            # print('y_class shape:', y_class.shape)

            # print('y_hat sample:', y_hat[0])
            # print('Unique values:', y_hat.unique())

            # print('y_class sample:', y_class[0])
            # print('Unique values:', y_class.unique())

            # loss = F.nll_loss(y_hat, y_class)
            loss = F.cross_entropy(y_hat, y_class)
            # print('truth:', y_class)
            # print('y_hat:', y_hat)
            _, predicted = torch.max(y_hat, dim=1)
            # print("Predicted:", predicted)
            metric = (predicted == y).float().mean()
            
            if test:
                self.test_labels_pred.append(predicted.detach())
                self.test_labels_pred.append(predicted.detach())
                self.test_labels_true.append(y.detach())
            
            
            return (loss, metric)
        
    def width_to_class(self, width):
        width_bins = torch.tensor([0.5 + 0.5 * i for i in range(13)], device=width.device)
        return torch.argmin(torch.abs(width.unsqueeze(1) - width_bins), dim=1)

    # def origin_to_class(self, origin):
    #     # 20 electrodes
    #     origin_bins = torch.tensor([0 + 1 * i for i in range(20)], device=origin.device)
    #     return torch.argmin(torch.abs(origin.unsqueeze(1) - origin_bins), dim=1)

    # def speed_to_class(self, speed):
    #     speed_bins = torch.tensor([1 + 0.25 * i for i in range(25)], device=speed.device)
    #     return torch.argmin(torch.abs(speed.unsqueeze(1) - speed_bins), dim=1)
    
    def speed_to_class(self, speed):
        speed_bins = torch.tensor([1 + 0.25 * i for i in range(25)], device=speed.device)
        bin_indices = torch.argmin(torch.abs(speed.unsqueeze(1) - speed_bins), dim=1)
        return bin_indices.clamp(0, len(speed_bins) - 1)  # Ensure index is valid
        
    def batch_consistency_loss(self, y_hat):
        return torch.var(y_hat)
    
    def rmse_loss(self, y_hat, y):
        return torch.sqrt(F.mse_loss(y_hat, y))


    def range_aware_loss(self, y_hat, y, min_val=0.5, max_val=9.0, lambda_=0.1):
        mse_loss = F.mse_loss(y_hat, y)
    
        # Smooth penalty function
        lower_penalty = torch.pow(F.relu(min_val - y_hat), 2)
        upper_penalty = torch.pow(F.relu(y_hat - max_val), 2)
        range_penalty = torch.mean(lower_penalty + upper_penalty)

        # Consider log-scale for wide range of speeds
        log_y_hat = torch.log(y_hat)
        log_y = torch.log(y)
        log_mse = F.mse_loss(log_y_hat, log_y)

        return mse_loss + lambda_ * range_penalty + 0.1 * log_mse

    def focal_loss(self, logits, targets, gamma=2, alpha=0.25):
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        p_t = torch.exp(-ce_loss)  # Get probabilities
        loss = (alpha * (1 - p_t) ** gamma * ce_loss).mean()
        return loss

        
    def width_to_class(self, width):
        width_bins = torch.tensor([0.5 + 0.5 * i for i in range(13)], device=width.device)
        return torch.argmin(torch.abs(width.unsqueeze(1) - width_bins), dim=1)

    # def origin_to_class(self, origin):
    #     # 20 electrodes
    #     origin_bins = torch.tensor([0 + 1 * i for i in range(20)], device=origin.device)
    #     return torch.argmin(torch.abs(origin.unsqueeze(1) - origin_bins), dim=1)

    def speed_to_class(self, speed):
        speed_bins = torch.tensor([1 + 0.25 * i for i in range(25)], device=speed.device)
        return torch.argmin(torch.abs(speed.unsqueeze(1) - speed_bins), dim=1)
    
    def batch_consistency_loss(self, y_hat):
        return torch.var(y_hat)
    
    def rmse_loss(self, y_hat, y):
        return torch.sqrt(F.mse_loss(y_hat, y))


    def range_aware_loss(self, y_hat, y, min_val=0.5, max_val=9.0, lambda_=0.1):
        mse_loss = F.mse_loss(y_hat, y)
    
        # Smooth penalty function
        lower_penalty = torch.pow(F.relu(min_val - y_hat), 2)
        upper_penalty = torch.pow(F.relu(y_hat - max_val), 2)
        range_penalty = torch.mean(lower_penalty + upper_penalty)

        # Consider log-scale for wide range of speeds
        log_y_hat = torch.log(y_hat)
        log_y = torch.log(y)
        log_mse = F.mse_loss(log_y_hat, log_y)

        return mse_loss + lambda_ * range_penalty + 0.1 * log_mse



    def freeze_all(self):  # for Transfer learning
        for parameter in self.parameters():
            parameter.requires_grad = False

    def unfreeze_all(self):  # for Transfer learning
        for parameter in self.parameters():
            parameter.requires_grad = True

    @staticmethod
    def freeze(module):  # for Transfer learning
        for parameter in module.parameters():
            parameter.requires_grad = False

    @staticmethod
    def unfreeze(module): # for Transfer learning
        for parameter in module.parameters():
            parameter.requires_grad = True

    # To activate the training loop, override the training_step() method.
    def training_step(self, batch, batch_idx):  # TRAIN LOOP
        '''
        Defines the training step.
        Independent of the forward pass.
        '''    
        # Handle transfer learning case
        if self.args.transfer:
            if len(self.val_losses) == 0:
                self.freeze_all()
                if self.args.task != 3:
                    self.res_MLP.reset_parameters()
                    self.unfreeze(self.res_MLP)
                else:
                    self.speed_regressor.reset_parameters()
                    self.unfreeze(self.speed_regressor)

                self.unfreeze(self.g_layers)

            elif len(self.val_losses) >= 5 and self.val_losses[-1] - self.val_losses[-2] < 1e-4:
                self.unfreeze_all()

        # Forward step and loss calculation
        res = self.forward_step(batch)  # "forward_step" returns (loss, metric, fn, fp, var)
        loss = res[0]
        metric = res[1]

        # Log metrics and loss
        self.log('train_loss', loss, prog_bar=True, on_step=True, on_epoch=True, logger=True)
        self.log('train_metric', metric, prog_bar=True, on_step=True, on_epoch=True, logger=True)

        # Log false negatives and false positives for classification tasks (if applicable)
        if self.args.task <= 1:
            self.log('train_fn', res[2], prog_bar=True, on_step=True, on_epoch=True, logger=True)
            self.log('train_fp', res[3], prog_bar=True, on_step=True, on_epoch=True, logger=True)

        print('train_metric:', metric)

        # Return the loss for backpropagation
        return loss

    # # To activate the training loop, override the training_step() method.
    # def training_step(self, batch, batch_idx):  # TRAIN LOOP
    #     '''
    #     training_step defined the train loop.
    #     It is independent of forward
    #     '''    
    #     if self.args.transfer:
    #         if len(self.val_losses) == 0:
    #             self.freeze_all()
    #             if self.args.task != 3:
    #                 self.res_MLP.reset_parameters()
    #                 self.unfreeze(self.res_MLP)
    #             else:
    #                 self.speed_regressor.reset_parameters()
    #                 self.unfreeze(self.speed_regressor)
            
    #             self.unfreeze(self.g_layers)

    #         elif len(self.val_losses) >= 5 and self.val_losses[-1] - self.val_losses[-2] < 1e-4:
    #             self.unfreeze_all()


    #     res = self.forward_step(batch)  # "forward_step" function return (loss, metric, fn, fp, var)
    #     loss = res[0]
    #     metric = res[1]
    #     result = pl.TrainResult(minimize=loss)
    #     shortcut = {
    #         'on_step': True,  
    #         'logger': True,
    #         'on_epoch': True,
    #         'reduce_fx': torch.mean
    #     }
    #     result.log('loss', loss, prog_bar=True, **shortcut)  
    #     if self.args.task <= 1:
    #         result.log('train_fn', res[2], **shortcut)
    #         result.log('train_fp', res[3], **shortcut)

        
    #     result.log('train_metric', metric, prog_bar=True, **shortcut)
    #     print('train_metric:', metric)
    #     return result

    # def validation_step(self, batch, batch_idx):  # VALIDATION LOOP
    #     res = self.forward_step(batch, val=True)
    #     loss = res[0]
    #     metric = res[1]
    #     result = pl.EvalResult(checkpoint_on=loss, early_stop_on=loss)
    #     # result = pl.EvalResult(checkpoint_on=metric, early_stop_on=metric)
    #     # Set validation loss as the early stopping and
    #     # checkpointing criterion
    #     shortcut = {
    #         'on_step': True,
    #         'logger': True,
    #         'on_epoch': True,
    #         'reduce_fx': torch.mean
    #     }
    #     self.log('val_loss', loss, prog_bar=True, on_step=True, on_epoch=True, logger=True)
    #     # result.log('val_loss', loss, **shortcut)  
    #     if self.args.task <= 1:
    #         result.log('val_fn', res[2], **shortcut)
    #         result.log('val_fp', res[3], **shortcut)
    #     # result.log('val_metric', metric, **shortcut)
    #     self.log('val_metric', metric, prog_bar=True, on_step=True, on_epoch=True, logger=True)
    #     print('val_metric:', metric)

    #     # Log the val_loss in model    
    #     if batch_idx == 0:
    #         self.val_losses.append([])
    #     self.val_losses[-1].append(loss.cpu())
    #     return result

    def validation_step(self, batch, batch_idx):
        res = self.forward_step(batch, val=True)
        loss = res[0]
        metric = res[1]

        # Log metrics
        self.log('val_loss', loss, prog_bar=True, on_step=True, on_epoch=True, logger=True)
        self.log('val_metric', metric, prog_bar=True, on_step=True, on_epoch=True, logger=True)

        # Additional logging for specific tasks
        if self.args.task <= 1:
            self.log('val_fn', res[2], prog_bar=True, on_step=True, on_epoch=True, logger=True)
            self.log('val_fp', res[3], prog_bar=True, on_step=True, on_epoch=True, logger=True)

        # Store validation losses
        if batch_idx == 0:
            self.val_losses.append([])
        self.val_losses[-1].append(loss.cpu())

        return {"val_loss": loss, "val_metric": metric}

    # def test_step(self, batch, batch_idx):  
    #     res = self.forward_step(batch, test=True, rep=None)
    #     loss = res[0]
    #     metric = res[1]
    #     result = pl.EvalResult()
    #     shortcut = {
    #         'on_step': True,
    #         'logger': True,
    #         'on_epoch': True,
    #         'reduce_fx': torch.mean,
    #         'sync_dist': True
    #     }
    #     self.log('test_loss', loss, prog_bar=True, on_step=True, on_epoch=True, logger=True)
    #     # result.log('test_loss', loss, **shortcut)
    #     if self.args.task <= 1:
    #         result.log('test_fn', res[2], **shortcut)
    #         result.log('test_fp', res[3], **shortcut)
    #     self.log('test_metric', metric, prog_bar=True, on_step=True, on_epoch=True, logger=True)
    #     # result.log('test_metric', metric, **shortcut)
    #     print('test_metric:', metric)
    #     return result

    def test_step(self, batch, batch_idx):
        res = self.forward_step(batch, test=True, rep=None)
        loss = res[0]
        metric = res[1]

        # Log metrics
        self.log('test_loss', loss, prog_bar=True, on_step=True, on_epoch=True, logger=True)
        self.log('test_metric', metric, prog_bar=True, on_step=True, on_epoch=True, logger=True)

        # Additional logging for specific tasks
        if self.args.task <= 1:
            self.log('test_fn', res[2], prog_bar=True, on_step=True, on_epoch=True, logger=True)
            self.log('test_fp', res[3], prog_bar=True, on_step=True, on_epoch=True, logger=True)

        return {"test_loss": loss, "test_metric": metric}
    
    def configure_optimizers(self):
        optim = Adam(
            self.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optim,
                                                               factor=0.5,
                                                               patience=self.args.decay_patience,
                                                               threshold=1e-5)
        # return {'optimizer': optim,
        #         'scheduler': scheduler,
        #         'monitor': 'epoch_val_loss'}
        return {
            "optimizer": optim,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",  # Ensure the monitored key matches
            },
        }


    def forward(self, x):
        x = x.flatten(0, 1)  # input x
        g = stack_batch_graph(x, self.g)  # Function to batching graph.
        g = g.to(self.device)

        # raw_feat = self.extractor(x)    # Removed in STGAT (temporal feature extraction)
        if self.task <= 1:  # 0 classification 1 prediction      
            # h = self.g_layers(x)
            h = self.stgat(x)
            if self.temporal_label_only:  
                h = self.pool(g, h)

            res = self.res_MLP(h)  
            res = F.log_softmax(res, dim=1)
        
        elif self.task == 3:  # 3 speed estimation
            h = self.stgat(x)
            h = self.pool(g, h)
            # res = self.speed_regressor(h)
            res = self.speed_classifier(h)

        elif self.task == 4:
            # h = self.g_layers(g=g, h=raw_feat, e=g.edata['weight'].to(self.device))   
            h = self.stgat(x)
            h = self.pool(g, h)
            res = self.width_classifier(h)

        elif self.task == 2:  # for task 2 (lack data)
            h = self.stgat(x)
            h = self.pool(g, h)
            res = self.origin_est(h)

            # res = res.reshape(-1, self.args.EEG_elec)
            # res = F.softmax(res, dim=1)

        return res  

    def reset_parameters(self):  
        # self.extractor.reset_parameters()
        # self.g_layers.reset_parameters()
        if self.task <= 1:
            self.res_MLP.reset_parameters()
        elif self.task == 3:
            # self.speed_regressor.reset_parameters()
            self.speed_classifier.reset_parameters()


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
    if args.readout_type == 'min_max_mean_std':  # args.readout_type: The function to use to aggregate node embeddings.
        pool = pool_max_min_mean_std(g.number_of_nodes())  # the instance "pool" can be called as a function
        mult = 4
    elif args.readout_type == 'set2set':
        pool = dn.pytorch.glob.Set2Set(
            input_dim=args.nhid,  # modified from args.hiddens to args.nhid
            n_iters=g.number_of_nodes(),
            n_layers=2
        )
        mult = 2
    elif args.readout_type == 'GlobalAttention':
        pool = dn.pytorch.glob.GlobalAttentionPooling(MLP(
            in_feature=args.nhid,  # modified from args.hiddens to args.nhid
            hidden_size=args.nhid,  # modified from args.hiddens to args.nhid
            num_layers=2,
            output_size=1,
            dropout=dropout
        ),
            MLP(
                in_feature=args.nhid,
                hidden_size=args.nhid,
                num_layers=2,
                output_size=args.nhid,
                dropout=dropout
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


# not used in STGAT
def get_extractor(dropout, args):  # for temporal feature extraction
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


# not used in STGAT
def get_graph_layers(g, in_size, layer_type, layers, hidden_size, output_size, dropout, EEG_elec, step_feat, batch):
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
    

def origin_loss(true_est, args, y_est, support, val=False):  # loss for task 2
    loss = F.mse_loss(y_est, true_est)
    metric = F.l1_loss(y_est, true_est)

    return y_est, loss, metric
    


def get_est_loss(true_est, args, y_est, support, val=False):   # loss for task 2
    if args.task == 2:
        if args.loss_type == 'mse_nll':
            y_est_real, x_dist, y_dist = convert_origin_to_real(support, y_est, true_est, args)
          

            class_est_true = torch.argmin(x_dist + y_dist, dim=1)
            loss_nll = F.cross_entropy(y_est, class_est_true) # changed from nll to cross_entropy
            if not val:
                loss_mse = F.mse_loss(y_est_real, true_est)
                loss = args.alpha * loss_nll + (1 - args.alpha) * loss_mse
            else:
                loss = loss_nll
        elif args.loss_type == 'dist':
            pass

    else:
        y_est_real = (y_est * support.repeat(y_est.shape[0], 1)).sum(dim=1, keepdim=True)
        loss = F.mse_loss(y_est_real, true_est)

    metric = F.l1_loss(y_est_real, true_est)
    return y_est, loss, metric



def get_est_loss_percent(true_est, args, y_est, support, val=False):  # loss for task 3 4
    assert args.task >= 3
    y_est_real = (y_est * support.repeat(y_est.shape[0], 1)).sum(dim=1, keepdim=True) 


    loss = (F.l1_loss(y_est_real, true_est, reduction='none') / true_est).mean()
    # loss = (F.mse_loss(y_est_real, true_est, reduction='none') / true_est).mean()

    # add smoothness penalty
    smoothness_penalty = torch.mean((y_est_real[:, 1:] - y_est_real[:, :-1]) ** 2)

    # Adjust the weight of the smoothness penalty
    smooth_factor = 0.005 # change value
    total_loss = loss + smooth_factor * smoothness_penalty

    # Metric calculation
    # metric = F.mse_loss(y_est_real, true_est, reduction='none') / true_est
    metric = F.l1_loss(y_est_real, true_est, reduction='none') / true_est
    metric = metric.mean()
    # Percentage metric
    return y_est_real, total_loss, metric


def convert_origin_to_real(support, y_est, true_est, args):  # for get_est_loss
    support_x = support[:, 0].unsqueeze(0).repeat(y_est.shape[0], 1)
    support_y = support[:, 1].unsqueeze(0).repeat(y_est.shape[0], 1)
    y_est_exp = torch.exp(y_est)
    y_est_x_loc = (y_est_exp * support_x).sum(dim=1, keepdim=True)
    y_est_y_loc = (y_est_exp * support_y).sum(dim=1, keepdim=True)
    y_est_real = torch.cat([y_est_x_loc, y_est_y_loc], dim=1)

    x_dist = abs(true_est[:, 0].unsqueeze(1).repeat(1, args.EEG_elec) - support_x)
    y_dist = abs(true_est[:, 1].unsqueeze(1).repeat(1, args.EEG_elec) - support_y)

    return y_est_real, x_dist, y_dist


def get_loss_and_metric(y_pred, y_true, weight_balancing=False, test=False, threshold_pos=0.5):  # loss for task 0 & 1
    if not weight_balancing:  
        pred_loss = F.nll_loss(y_pred, 
                               y_true)
    else:
        pred_loss = F.nll_loss(
            y_pred,
            y_true,
            weight=torch.tensor([0.4, 1.6], device=y_pred.device)
        )
    y_pred = torch.gt(y_pred[:, 1] - y_pred[:, 0], threshold_pos - 0.5)
    y_true = torch.flatten(y_true)
    y_pred = torch.flatten(y_pred)
    with warnings.catch_warnings():
        # Ignore the runtime errors caused by 100% correct
        warnings.simplefilter("ignore")
        score = torch.tensor(cohen_kappa_score(y_pred.cpu().numpy(), y_true.cpu().numpy()), device=y_pred.device)
    if torch.isnan(score):
        # Cohen's kappa can't return 1
        score.data = torch.tensor(1.0, dtype=float, device=y_pred.device)

    true_negative = torch.logical_and(y_pred == 0, y_true == 0).float().sum()
    true_positive = torch.logical_and(y_pred == 1, y_true == 1).float().sum()
    false_negative = torch.logical_and(y_pred == 0, y_true != 0).float().sum()
    false_positive = torch.logical_and(y_pred != 0, y_true == 0).float().sum()
    var = y_pred.float().std().item()

    return pred_loss, score, false_negative / (false_negative + true_positive), false_positive / (
            false_positive + true_negative), var, y_pred
