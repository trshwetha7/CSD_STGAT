from .resnet import resnet18, resnet101, resnet152, resnet34, resnet50
from .inception import InceptionTime
from .linear import MLP_class, MLP
from .gat import GAT
from .gcn import GCN
from .pna_layer import PNANet
from .graphsage import GraphSAGE
from .tagcn import TAGCN
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
from ..utils import stack_batch_graph

class end2end_model_mk2(nn.Module):
    def __init__(self, g, in_feature, resnet_type, args, dropout=0.5):
        super(end2end_model_mk2, self).__init__()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.g = g
        self.extractor, out_size = get_extractor(in_feature, dropout, args)
        self.no_sep_training = args.no_sep_training
        self.no_joint_estimate = args.no_joint_estimate
        self.pool_spd, self.pool_wdt, mult = get_pooling_layer(args, g, dropout)

        # Prediction branch
        self.pred_layers = get_graph_layers(g, out_size, args.net, args.pred_layers, args.pred_hiddens, args.pred_hiddens, dropout, device)
        self.pred_layer_MLP = MLP(
            in_feature = args.pred_hiddens,
            hidden_size = args.pred_hiddens,
            num_layers = 2,
            output_size = 2,
            dropout = dropout
        )

        # Classification branch
        self.class_layers = get_graph_layers(g, out_size, args.net, args.pred_layers, args.pred_hiddens, args.pred_hiddens, dropout, device)
        self.class_layer_MLP = MLP(
            in_feature = args.pred_hiddens,
            hidden_size = args.pred_hiddens,
            num_layers = 2,
            output_size = 2,
            dropout = dropout
        )

        if not args.no_joint_estimate:
            # Origin estimation branch
            self.ori_layers = get_graph_layers(g, out_size, args.net, args.est_layers, args.est_hiddens, args.est_hiddens, dropout, device)
            self.ori_layer_MLP = MLP(
                in_feature = args.est_hiddens,
                hidden_size = 1024,
                num_layers = 3,
                output_size = 1,
                dropout = dropout
            )

            # Speed estimation branch, 1mm-8mm, 16 classes
            self.spd_layers = get_graph_layers(g, out_size, args.net, args.est_layers, args.est_hiddens, args.est_hiddens, dropout, device)
            self.spd_layer_MLP = MLP(
                in_feature = mult * args.est_hiddens,
                hidden_size = 1024,
                num_layers = 2,
                output_size = 16,
                dropout = dropout
            )

            # Width estimation branch, 0.05cm - 6.4cm, 130 classes
            self.wdt_layers = get_graph_layers(g, out_size, args.net, args.est_layers, args.est_hiddens, args.est_hiddens, dropout, device)
            self.wdt_layer_MLP = MLP(
                in_feature = mult * args.est_hiddens,
                hidden_size = 1024,
                num_layers = 2,
                output_size = 130,
                dropout = dropout
            )

    def forward(self, x, batch=0, epoch=0):
        batch = batch + epoch
        x = x.flatten(0, 1).squeeze(3)
        g = stack_batch_graph(x, self.g)
        raw_feat = self.extractor(x)

        if (batch + epoch) % 5 == 0:
            class_h = self.class_layers(g, raw_feat, g.edata['weight'].detach())
            res = self.class_layer_MLP(class_h)
        elif (batch + epoch) % 5 == 1:
            pred_h = self.pred_layers(g, raw_feat, g.edata['weight'].detach())
            res = self.pred_layer_MLP(pred_h)
        elif (batch + epoch) % 5 == 2:
            ori_h = self.ori_layers(g, raw_feat, g.edata['weight'].detach())
            ori_out = self.ori_layer_MLP(ori_h)
            ori_out = ori_out.reshape(-1, self.g.number_of_nodes())
            res = F.log_softmax(ori_out, dim=1)
        elif (batch + epoch) % 5 == 3:
            spd_h = self.spd_layers(g, raw_feat, g.edata['weight'].detach())
            spd_h = self.pool_spd(g, spd_h)
            if len(spd_h.shape) == 3:
                spd_h = spd_h.flatten(1, 2)
            spd_out = self.spd_layer_MLP(spd_h)
            res = F.log_softmax(spd_out, dim=1)
        elif (batch + epoch) % 5 == 4:
            wdt_h = self.wdt_layers(g, raw_feat, g.edata['weight'].detach())
            wdt_h = self.pool_wdt(g, wdt_h)
            if len(wdt_h.shape) == 3:
                wdt_h = wdt_h.flatten(1, 2)
            wdt_out = self.wdt_layer_MLP(wdt_h)
            res = F.log_softmax(wdt_out, dim=1)

        if self.no_sep_training:
            if batch % 5 == 0 or self.no_sep_training:
                class_h = self.class_layers(g, raw_feat, g.edata['weight'].detach())
                class_out = self.class_layer_MLP(class_h)
            else:
                with torch.no_grad():
                    class_h = self.class_layers(g, raw_feat, g.edata['weight'].detach())
                    class_out = self.class_layer_MLP(class_h)
            if batch % 5 == 1 or self.no_sep_training:
                pred_h = self.pred_layers(g, raw_feat, g.edata['weight'].detach())
                pred_out = self.pred_layer_MLP(pred_h)
            else:
                with torch.no_grad():
                    pred_h = self.pred_layers(g, raw_feat, g.edata['weight'].detach())
                    pred_out = self.pred_layer_MLP(pred_h)
            if batch % 5 == 2 or self.no_sep_training:
                ori_h = self.ori_layers(g, raw_feat, g.edata['weight'].detach())
                ori_out = self.ori_layer_MLP(ori_h)
                ori_out = ori_out.reshape(-1, self.g.number_of_nodes())
                ori_out = F.log_softmax(ori_out, dim=1)
            else:
                with torch.no_grad():
                    ori_h = self.ori_layers(g, raw_feat, g.edata['weight'].detach())
                    ori_out = self.ori_layer_MLP(ori_h)
                    ori_out = ori_out.reshape(-1, self.g.number_of_nodes())
                    ori_out = F.log_softmax(ori_out, dim=1)

            if batch % 5 == 3 or self.no_sep_training:
                spd_h = self.spd_layers(g, raw_feat, g.edata['weight'].detach())
                spd_h = self.pool_spd(g, spd_h)
                if len(spd_h.shape) == 3:
                    spd_h = spd_h.flatten(1, 2)
                spd_out = self.spd_layer_MLP(spd_h)
                spd_out = F.log_softmax(spd_out, dim=1)
            else:
                with torch.no_grad():
                    spd_h = self.spd_layers(g, raw_feat, g.edata['weight'].detach())
                    spd_h = self.pool_spd(g, spd_h)
                    if len(spd_h.shape) == 3:
                        spd_h = spd_h.flatten(1, 2)
                    spd_out = self.spd_layer_MLP(spd_h)
                    spd_out = F.log_softmax(spd_out, dim=1)

            if batch % 5 == 4 or self.no_sep_training:
                wdt_h = self.wdt_layers(g, raw_feat, g.edata['weight'].detach())
                wdt_h = self.pool_wdt(g, wdt_h)
                if len(wdt_h.shape) == 3:
                    wdt_h = wdt_h.flatten(1, 2)
                wdt_out = self.wdt_layer_MLP(wdt_h)
                wdt_out = F.log_softmax(wdt_out, dim=1)
            else:
                with torch.no_grad():
                    wdt_h = self.wdt_layers(g, raw_feat, g.edata['weight'].detach())
                    wdt_h = self.pool_wdt(g, wdt_h)

                    wdt_out = self.wdt_layer_MLP(wdt_h)
                    wdt_out = F.log_softmax(wdt_out, dim=1)
            return pred_out, class_out, (ori_out, spd_out, wdt_out)
        return res
    

    def reset_parameters(self):
        self.extractor.reset_parameters()

        self.pred_layers.reset_parameters()
        self.pred_layer_MLP.reset_parameters()

        self.class_layers.reset_parameters()
        self.class_layer_MLP.reset_parameters()

        if not self.no_joint_estimate:
            self.ori_layers.reset_parameters()
            self.ori_layer_MLP.reset_parameters()

            self.spd_layers.reset_parameters()
            self.spd_layer_MLP.reset_parameters()

            self.wdt_layers.reset_parameters()
            self.wdt_layer_MLP.reset_parameters()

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

def freeze_model(model):
    for p in model.parameters():
        p.requires_grad = False

def unfreeze_model(model):
    for p in model.parameters():
        p.requires_grad = True

def get_pooling_layer(args, g, dropout):
    if args.readout_type == 'min_max_mean_std':
            pool_spd = pool_max_min_mean_std(g.number_of_nodes())
            pool_wdt = pool_max_min_mean_std(g.number_of_nodes())
            mult = 4
    elif args.readout_type == 'set2set':
        pool_spd = dgl.nn.pytorch.glob.Set2Set(
            input_dim = args.est_hiddens, 
            n_iters = g.number_of_nodes(),
            n_layers = 2
        )
        pool_wdt = dgl.nn.pytorch.glob.Set2Set(
            input_dim = args.est_hiddens, 
            n_iters = g.number_of_nodes(),
            n_layers = 2
        )
        mult = 2
    elif args.readout_type == 'GlobalAttention':
        pool_spd = dgl.nn.pytorch.glob.GlobalAttentionPooling(MLP(
            in_feature = args.est_hiddens,
            hidden_size = 1024,
            num_layers = 3,
            output_size = 1,
            dropout = dropout
        ))
        pool_wdt = dgl.nn.pytorch.glob.GlobalAttentionPooling(MLP(
            in_feature = args.est_hiddens,
            hidden_size = 1024,
            num_layers = 3,
            output_size = 1,
            dropout = dropout
        ))
        mult = 1
    else:
        raise NotImplementedError
    return pool_spd, pool_wdt, mult

def get_extractor(in_feature, dropout, args):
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
        extractor = res(num_classes=0, in_feat=in_feature, dropout=dropout, inplanes=64, no_MLP=True)
        if args.step_feat == 70:
            out_size = 3072
        else:
            raise NotImplementedError
    elif args.extractor_type == 'inception':
        extractor = InceptionTime(in_channels=in_feature)
        out_size = 512
    elif args.extractor == 'MLP':
        extractor = MLP(in_feature, 4096, 4, 4096, dropout)
        out_size = 4096
    return extractor, out_size
  
def get_avg_d(g, device):
    A = g.adjacency_matrix(transpose=True).to_dense().to(device)
    return dict(lin=torch.mean(A),
                exp=torch.mean(torch.exp(torch.div(1, A)) - 1),
                log=torch.mean(torch.log(A + 1)))

def get_graph_layers(g, in_size, layer_type, layers, hidden_size, output_size, dropout, device):
    if layer_type == 'pna':
        avg_d = get_avg_d(g, device)
        return PNANet(avg_d, in_size, output_size, hidden_size, layers, dropout)
    elif layer_type == 'gcn':
        return GCN(g, in_size, hidden_size, output_size, layers, F.relu, dropout)
    elif layer_type == 'gat':
        return GAT(g, layers, in_size, hidden_size, output_size, 6, F.elu, 0.5, 0.5, 0.01, True)
    elif layer_type == 'graphsage':
        return GraphSAGE(g, in_size, hidden_size, output_size, layers, F.relu, dropout, 'gcn')
    elif layer_type == 'tagcn':
        return TAGCN(g, in_size, hidden_size, output_size, layers, 3, F.relu, dropout)
    elif layer_type == 'MLP':
        return MLP(in_size, hidden_size, layers, output_size, dropout=dropout)
    else:
        raise NotImplementedError