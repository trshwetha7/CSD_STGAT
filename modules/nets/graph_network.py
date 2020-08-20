import torch
import torch.nn as nn
import torch.nn.functional as F
from .graphsage import GraphSAGE
from .gat import GAT
from .gcn import GCN
from .tagcn import TAGCN
from .linear import MLP, MLP_class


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
        self.hiddens = net_struct['hiddens']
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # If need to jointly estimate the params, need to have outpus for:
        # Now only estimating the width parameter.
        # Width: 0.5mm to 64.0mm, increments of 0.5mm. Therefore is 127 classes.
        # Can decide which layer's hidden info to use to estimate params. Input size to MLP: num_hidden * num_heads
        if net_struct['joint_est']:
            assert net in ['GraphSage', 'GAT']
            self.joint_in_layer = net_struct['joint_in_layer']
            self.joint_est = True
            if net_struct['joint_est_net'] == 'MLP':
                if not net_struct['joint_est_quantized']:
                    self.net_est = MLP(net_struct['hiddens'] * net_struct['EEG_elec'],
                                    256,
                                    3,
                                    2,
                                    0.3)
                else:
                    self.net_est = MLP_class(net_struct['hiddens'] * net_struct['EEG_elec'],
                                    256,
                                    3,
                                    127,
                                    0.3
                                    )
                self.net_est.to(device)
            else:
                # TODO: Think of other ways to reduce the parameter numbers
                raise NotImplementedError
        else:
            self.joint_est = False

        self.EEG_elec = net_struct['EEG_elec']
        self.sensor_locs = torch.tensor(sensor_locs).to(device).float()
        self.conditional = conditional
        self.step_feat = step_feat

    def reset_parameters(self):
        self.graph_layers.reset_parameters()
        self.net_est.reset_parameters()

    def forward(self, x):
        # Input size of [elec * N, step_feat]
        x = self.in_embedding(x)
        # x size: [elec * N, step_feat, embedding_size]
        siz = x.shape[0]
        x = torch.flatten(x, 0, 1).squeeze(2)
    
        if not self.conditional:
            x_temp = torch.flatten(x[:, :, :],1,2)
            feats = torch.cat([x_temp, self.sensor_locs.repeat(siz, 1)], dim=1)
        else:
            raise NotImplementedError

        if not self.joint_est:
            new_feat = self.graph_layers(feats)
        else:
            new_feat, est_in = self.graph_layers(feats, self.joint_in_layer)
            # Shape of est_in is [batch x num_nodes, hiddens]
            est_in = torch.reshape(est_in, (x.shape[0]//self.EEG_elec, -1))
            # Reshape to [batch, hiddeesn x num_nodes]

        if self.joint_est:
            # Estimate the parameters
            res_est = self.net_est(est_in)

        if not self.joint_est:
            # Output size of [elec * N, classes]
            return F.log_softmax(new_feat, dim=1)
        else:
            # Output size of [elec * N, classes], [elec * N, 127 classes or 1 number]
            return F.log_softmax(new_feat, dim=1), res_est
