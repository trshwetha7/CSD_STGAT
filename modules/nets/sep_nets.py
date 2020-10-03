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

class end2end_single_task(nn.Module):
    def __init__(self, g, in_feature, resnet_type, args, dropout=0.5):
        super(end2end_single_task, self).__init__()
        self.g = g
        self.task = args.task
        self.extractor, out_size = get_extractor(in_feature, dropout, args)

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        if args.task >= 2:
            self.pool, mult = get_pooling_layer(args, g, dropout)
        if args.task <= 1:
            self.g_layers = get_graph_layers(g, out_size, args.net, args.pred_layers, args.pred_hiddens, args.pred_hiddens, dropout, device)
            self.res_MLP = MLP(
                in_feature = args.pred_hiddens,
                hidden_size = args.pred_hiddens,
                num_layers = 2,
                output_size = 2,
                dropout = dropout
        )
        elif args.task == 2 or args.task == 3:
            # Origin estimation branch
            self.g_layers = get_graph_layers(g, out_size, args.net, args.est_layers, args.est_hiddens, args.est_hiddens, dropout, device)
            self.res_MLP = MLP(
                in_feature = mult * args.est_hiddens,
                hidden_size = 2048,
                num_layers = 3,
                output_size = args.support_size,
                dropout = dropout
            )
        elif args.task == 4:
            # Speed estimation branch, 1mm-8mm
            self.g_layers = get_graph_layers(g, out_size, args.net, args.est_layers, args.est_hiddens, args.est_hiddens, dropout, device)
            self.res_MLP = MLP(
                in_feature = mult * args.est_hiddens,
                hidden_size = 2048,
                num_layers = 2,
                output_size = args.support_size,
                dropout = dropout
            )
        elif args.task == 5:
            # Width estimation branch, 0.05cm - 6.4cm
            self.g_layers = get_graph_layers(g, out_size, args.net, args.est_layers, args.est_hiddens, args.est_hiddens, dropout, device)
            self.res_MLP = MLP(
                in_feature = mult * args.est_hiddens,
                hidden_size = 2048,
                num_layers = 2,
                output_size = args.support_size,
                dropout = dropout
            )

    def forward(self, x, placeholder1, placeholder2):
        x = x.flatten(0, 1).squeeze(3)
        g = stack_batch_graph(x, self.g)
        raw_feat = []
        micro_batch = 50
        for i in range(x.shape[0]//micro_batch+1):
            upper = x.shape[0]
            choose = [upper, (i+1)*50]
            raw_feat.append(self.extractor(x[i*50:min(choose), :, :] ))
        raw_feat = torch.cat(raw_feat, dim=0)
        if self.task <= 1 :
            h = self.g_layers(g=g, h=raw_feat, e=g.edata['weight'].detach())
            res = self.res_MLP(h)
        else:
            h = self.g_layers(g=g, h=raw_feat, e=g.edata['weight'].detach())
            h = self.pool(g, h)
            if len(h.shape) == 3:
                h = h.flatten(1, 2)
            res = self.res_MLP(h)
        return F.log_softmax(res, dim=1)

    def reset_parameters(self):
        self.extractor.reset_parameters()
        self.g_layers.reset_parameters()
        self.res_MLP.reset_parameters()
    
    def update_avg_d(self, g, device):
        avg_d = get_avg_d(g, device)
        self.g_layers.update_avg_d(avg_d)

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
        pool = dgl.nn.pytorch.glob.Set2Set(
            input_dim = args.est_hiddens, 
            n_iters = g.number_of_nodes(),
            n_layers = 2
        )
        mult = 2
    elif args.readout_type == 'GlobalAttention':
        pool = dgl.nn.pytorch.glob.GlobalAttentionPooling(MLP(
            in_feature = args.est_hiddens,
            hidden_size = 1024,
            num_layers = 3,
            output_size = 1,
            dropout = dropout
        ),
        MLP(
            in_feature = args.est_hiddens,
            hidden_size = 4096,
            num_layers = 3,
            output_size = args.est_hiddens,
            dropout = dropout
        ))
        mult = 1
    else:
        raise NotImplementedError
    return pool, mult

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
        extractor = res(num_classes=0, in_feat=in_feature, dropout=dropout, inplanes=64, no_MLP=True, half_size=args.half_size)
        if args.step_feat == 70:
            if args.half_size:
                out_size = 3072
            else:
                out_size = 6144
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