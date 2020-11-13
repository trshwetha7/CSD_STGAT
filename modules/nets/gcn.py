import torch
import torch.nn as nn
from dgl.nn.pytorch import GraphConv
from ..utils import stack_batch_graph

class GCN(nn.Module):
    def __init__(self,
                 g,
                 in_feats,
                 n_hidden,
                 n_classes,
                 n_layers,
                 activation,
                 dropout):
        super(GCN, self).__init__()
        self.g = g
        self.layers = nn.ModuleList()
        # input layer
        self.layers.append(GraphConv(in_feats, n_hidden, activation=activation))
        self.bns = nn.ModuleList()
        self.bns.append(nn.BatchNorm1d(n_hidden))
        # hidden layers
        for i in range(n_layers - 1):
            self.bns.append(nn.BatchNorm1d(n_hidden))
            self.layers.append(GraphConv(n_hidden, n_hidden, activation=activation))
        # output layer
        self.layers.append(GraphConv(n_hidden, n_classes))
        self.dropout = nn.Dropout(p=dropout)

        for l in self.layers:
            l.weight.data.fill_(1 / n_hidden / dropout)
            l.bias.data.fill_(0)

    def forward(self, h, g,*args, **kwargs):
        g = stack_batch_graph(h, g)
        for i, layer in enumerate(self.layers):
            if i != 0:
                h = self.dropout(h)    
                h = self.bns[i-1](h)
            h = layer(g, h)
        return h

    def reset_parameters(self):
        pass
