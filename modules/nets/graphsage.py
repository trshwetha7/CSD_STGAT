import torch
import torch.nn as nn
import torch.nn.functional as F
from dgl.nn import SAGEConv
import dgl
from modules.utils import stack_batch_graph
from modules.nets.linear import MLP


class GraphSAGE(nn.Module):
    def __init__(self,
                 g,
                 in_feats,
                 n_hidden,
                 n_classes,
                 n_layers,
                 activation,
                 dropout,
                 aggregator_type):
        super(GraphSAGE, self).__init__()
        self.layers = nn.ModuleList()
        self.g = g

        gcn_default_aggre = 'pool'

        # input layer
        if aggregator_type == 'gcn' and n_hidden != in_feats:
            self.layers.append(SAGEConv(in_feats, n_hidden, gcn_default_aggre, feat_drop=dropout, activation=activation))
        else:
            self.layers.append(SAGEConv(in_feats, n_hidden, aggregator_type, feat_drop=dropout, activation=activation))
        # hidden layers
        for i in range(n_layers - 1):
            self.layers.append(SAGEConv(n_hidden, n_hidden, aggregator_type, feat_drop=dropout, activation=activation))
        # output layer
        if aggregator_type == 'gcn' and n_classes != in_feats:
            self.layers.append(SAGEConv(n_hidden, n_classes, gcn_default_aggre, feat_drop=dropout, activation=None)) # activation None
        else:
            self.layers.append(SAGEConv(n_hidden, n_classes, aggregator_type, feat_drop=dropout, activation=None)) # activation None

    def forward(self, features, keep=-1, return_g=False):
        h = features
        if h.shape[0] != self.g.number_of_nodes():
            g = stack_batch_graph(features, self.g)
        else:
            g = self.g
        for l in range(len(self.layers)):
            h = self.layers[l](g, h)
            if l == keep:
                keep_layer_res = h

        if keep == -1:
            if return_g:
                return h, g
            else:    
                return h
        else: 
            if return_g:
                return h, keep_layer_res, g
            else:
                return h, keep_layer_res

    def reset_parameters(self):
        for layer in self.layers:
            layer.reset_parameters()

class GraphSAGE_est(nn.Module):
    def __init__(self,
                 g,
                 in_feats,
                 n_hidden,
                 est_params_num,
                 n_layers,
                 activation,
                 dropout,
                 aggregator_type,
                 readout_type,
                 k=1):
        super(GraphSAGE_est, self).__init__()
        self.net = GraphSAGE(g, in_feats, n_hidden, n_hidden, n_layers, activation, dropout, aggregator_type)
        if readout_type == 'mean':
            self.readout = dgl.mean_nodes
        elif readout_type == 'max':
            self.readout = dgl.max_nodes
        elif readout_type == 'softmax':
            self.readout = dgl.softmax_nodes
        elif readout_type == 'topk':
            self.readout = dgl.topk_nodes
            self.k = k
        else:
            raise NotImplementedError
        self.out_MLP = MLP(n_hidden, n_hidden, 2, est_params_num, 0.3)

    def forward(self, features):
        h, g = self.net(features, return_g=True)
        g.ndata['h'] = h

        if not hasattr(self, 'k'):
            out = self.readout(g, 'h')
        else:
            out = self.readout(g, 'h', self.k)

        return self.out_MLP(out)

    def reset_parameters(self):
        self.net.reset_parameters()
        self.out_MLP.reset_parameters()

