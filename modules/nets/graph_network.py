import torch
import torch.nn as nn
import torch.nn.functional as F
from .graphsage import GraphSAGE
from .gat import GAT
from .gcn import GCN
from .tagcn import TAGCN


class graph_network(nn.Module):
    def __init__(self,
                 classes,
                 adj,
                 aggre,
                 sensor_locs,
                 net_struct,
                 step_feat=3,
                 dropout=0.5,
                 conditional=False,
                 net='GraphSage'):
        """ Use previous 'step_feat' steps of labels to predict the next step.
        """
        super().__init__()
        self.in_embedding = nn.Embedding(classes, net_struct['embed_size'])

        if net_struct['activation'] == 'relu':
            activation_func = F.relu
        elif net_struct['activation'] == 'elu':
            activation_func = F.elu
        else:
            raise NotImplementedError

        if net == 'GraphSage':
            self.graph_layers = GraphSAGE(
                                        adj,
                                        net_struct['embed_size'] * step_feat + 3,
                                        net_struct['hiddens'],
                                        classes,
                                        net_struct['layers'],
                                        activation_func,
                                        dropout,
                                        aggre
                                        )
        elif net == 'GAT':
            self.graph_layers = GAT(
                                    adj,
                                    net_struct['layers'],
                                    net_struct['embed_size'] * step_feat + 3,
                                    net_struct['hiddens'],
                                    classes,
                                    net_struct['heads'],
                                    activation_func,
                                    dropout,
                                    net_struct['attn_dropout'],
                                    net_struct['negative_slope'],
                                    net_struct['residual']
                                    )
        elif net == 'GCN':
            self.graph_layers = GCN(
                                    adj,
                                    net_struct['embed_size'] * step_feat + 3,
                                    net_struct['hiddens'],
                                    classes,
                                    net_struct['layers'],
                                    activation_func,
                                    dropout
                                    )
        elif net == 'TAGCN':
            self.graph_layers = TAGCN(
                                    adj,
                                    net_struct['embed_size'] * step_feat + 3,
                                    net_struct['hiddens'],
                                    classes,
                                    net_struct['layers'],
                                    net_struct['k'],
                                    activation_func,
                                    dropout
                                    )
        else:
            raise NotImplementedError

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.sensor_locs = torch.tensor(sensor_locs).to(device).float()
        self.conditional = conditional
        self.step_feat = step_feat

    def reset_parameters(self):
        self.graph_layers.reset_parameters()

    def forward(self, x):
        step_feat = self.step_feat
        # Input size of [340, T], where T > step_feat
        x = self.in_embedding(x)
        # x size: [340, T, embedding_size]
        res = []
        for i in range(x.shape[1] - step_feat):
            if not self.conditional:
                x_temp = torch.flatten(x[:, i:i+step_feat, :], 1, 2)
                feats = torch.cat([x_temp, self.sensor_locs], dim=1)
            else:
                raise NotImplementedError
            new_feat = self.graph_layers(feats).unsqueeze(1)
            res.append(F.log_softmax(new_feat, dim=-1))

        # Output size of [340 * N, T - step_feat, classes]
        return torch.cat(res, dim=1)
