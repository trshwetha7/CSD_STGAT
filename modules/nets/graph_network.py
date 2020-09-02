import torch
import torch.nn as nn
import torch.nn.functional as F
from .graphsage import GraphSAGE
from .gat import GAT
from .gcn import GCN
from .tagcn import TAGCN
from .linear import MLP, MLP_class
import dgl


class graph_network(nn.Module):
    def __init__(self,
                 classes,
                 adj,
                 aggre,
                 sensor_locs,
                 net_struct,
                 args):
        """ Use previous 'step_feat' steps of labels to predict the next step.
        """
        super().__init__()
        self.in_embedding = nn.Embedding(classes, net_struct['embed_size'])

        step_feat = args.step_feat
        dropout = args.dropout
        net = args.net
        exp_architecture = args.exp_archi

        if net_struct['activation'] == 'relu':
            activation_func = F.relu
        elif net_struct['activation'] == 'elu':
            activation_func = F.elu
        else:
            raise NotImplementedError

        if net == 'GraphSage':
            self.graph_layers = GraphSAGE(
                                        adj,
                                        net_struct['embed_size'] * step_feat + 2,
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
                                    net_struct['embed_size'] * step_feat + 2,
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
                                    net_struct['embed_size'] * step_feat + 2,
                                    net_struct['hiddens'],
                                    classes,
                                    net_struct['layers'],
                                    activation_func,
                                    dropout
                                    )
        elif net == 'TAGCN':
            self.graph_layers = TAGCN(
                                    adj,
                                    net_struct['embed_size'] * step_feat + 2,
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
        self.sensor_locs = torch.tensor(sensor_locs).to(device).float()

        if net_struct['joint_est']:

            assert net in ['GraphSage', 'GAT']
            self.joint_in_layer = net_struct['joint_in_layer']
            self.joint_est = True
            self.joint_est_net_type = net_struct['joint_est_net']

            if net_struct['joint_est_net'] == 'MLP':
                if not net_struct['joint_est_quantized']:
                    self.net_est = MLP(net_struct['hiddens'] * net_struct['EEG_elec'],
                                    net_struct['est_net_hiddens'],
                                    net_struct['est_net_layers'],
                                    4,
                                    dropout)
                else:
                    raise NotImplementedError

            elif net_struct['joint_est_net'] == 'GraphSage':
                if not net_struct['joint_est_quantized']:
                    graph_net = GraphSAGE(
                                        adj,
                                        net_struct['hiddens'],
                                        net_struct['est_net_hiddens'],
                                        net_struct['est_net_hiddens'],
                                        net_struct['est_net_layers'],
                                        activation_func,
                                        dropout,
                                        aggre
                                        )
                else:
                    raise NotImplementedError
            self.net_est = graph_est_net(
                                        graph_net,
                                        adj,
                                        net_struct['est_net_hiddens'],
                                        4,
                                        net_struct['readout_type'],
                                        net_struct['k'],
                                        self.sensor_locs,
                                        exp_architecture
                                        )
            self.net_est.to(device)

        else:
            self.joint_est = False

        self.EEG_elec = net_struct['EEG_elec']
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
    
        x_temp = torch.flatten(x[:, :, :],1,2)
        feats = torch.cat([x_temp, self.sensor_locs.repeat(siz, 1)], dim=1)

        if not self.joint_est:
            new_feat = self.graph_layers(feats)
        else:
            new_feat, est_in = self.graph_layers(feats, self.joint_in_layer)
            # Shape of est_in is [batch x num_nodes, hiddens]

            if self.joint_est_net_type == 'MLP':
                est_in = torch.reshape(est_in, (x.shape[0]//self.EEG_elec, -1))
                # Reshape to [batch, hiddens x num_nodes]

        if self.joint_est:
            # Estimate the parameters
            res_est = self.net_est(est_in)

        if not self.joint_est:
            # Output size of [elec * N, classes]
            return F.log_softmax(new_feat, dim=1)
        else:
            # Output size of [elec * N, classes], [elec * N, 127 classes or 1 number]
            return F.log_softmax(new_feat, dim=1), res_est


class graph_est_net(nn.Module):
    def __init__(self,
                 graph_net,
                 g,
                 n_hidden,
                 est_params_num,
                 readout_type,
                 k=1,
                 sensor_locs=None,
                 exp_architecture=None):
        super(graph_est_net, self).__init__()

        self.net = graph_net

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

        self.exp = exp_architecture
        if self.exp is not None:
            if self.exp == 2:
                self.embedding = nn.Embedding(g.number_of_nodes(), 5)
                addition = n_hidden * 10
            elif self.exp == 1:
                addition = g.number_of_nodes() * n_hidden
        else:
            addition = 0

        if readout_type == 'topk':
            self.out_MLP = MLP(n_hidden*self.k+2*g.number_of_nodes()+addition, n_hidden, 3, est_params_num, 0.5)
        else:
            self.out_MLP = MLP(n_hidden+2*g.number_of_nodes()+addition, n_hidden, 3, est_params_num, 0.5)

        self.sensor_locs = torch.flatten(sensor_locs).unsqueeze(0)

    def forward(self, features):
        h, g = self.net(features, return_g=True)
        g.ndata['h'] = h

        if not hasattr(self, 'k'):
            out = self.readout(g, 'h')
        else:
            out = torch.flatten(self.readout(g, 'h', self.k)[0],1)

        if self.exp == 1 or self.exp == 2:
            # Experimental structure of using topk (k=2) index
            out_ind = dgl.topk_nodes(g, 'h', 2)[1]
            if self.exp == 1:
                # TODO: This is impossible due to consumption of memory
                out_ind_one_hot = F.one_hot(out_ind, num_classes=g.number_of_nodes())
                out_ind_one_hot = torch.sum(out_ind_one_hot, dim=1)
                out_ind = torch.flatten(out_ind_one_hot, start_dim=1)
            else:
                out_ind = self.embedding(out_ind)
                out_ind = torch.flatten(out_ind, start_dim=1)
            out = torch.cat([out, out_ind], dim=1)
        elif self.exp is None:
            pass
        else:
            raise NotImplementedError
    
        if self.sensor_locs is not None:
            out = torch.cat([out, self.sensor_locs.repeat(out.shape[0], 1)], dim=1)

        return self.out_MLP(out)

    def reset_parameters(self):
        self.net.reset_parameters()
        self.out_MLP.reset_parameters()

