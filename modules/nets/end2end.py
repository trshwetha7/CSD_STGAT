from .resnet import resnet18, resnet101, resnet152, resnet34, resnet50
from .linear import MLP, MLP_class
from .gat import GAT
from .gcn import GCN
from .pna_layer import PNALayer
from .graphsage import GraphSAGE
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
from ..utils import stack_batch_graph

class end2end_model(nn.Module):
    def __init__(self, g, in_feature, resnet_type, param_est_num, args, dropout=0.5):
        super(end2end_model, self).__init__()

        if resnet_type == '18':
            res = resnet18
        elif resnet_type == '101':
            res = resnet101
        elif resnet_type == '152':
            res = resnet152
        elif resnet_type == '34':
            res = resnet34
        elif resnet_type == '50':
            res = resnet50
        self.extractor = res(num_classes=0, in_feat=in_feature, dropout=dropout, inplanes=64, no_MLP=True)
        # Out: 22528

        activation = F.relu
        self.tunnel_net = GraphSAGE(g, 22528, 4096, 1024, 4, activation, dropout, args.aggregation)

        if args.activation == 'relu':
            activation = F.relu
        elif args.activation == 'elu':
            activation = F.elu
        else:
            raise NotImplementedError

        # Prediction branch
        self.pred_branch_net = GAT(
            g, 
            3,
            1024,
            1024, 
            1024,
            6,
            activation,
            dropout,
            dropout,
            args.negative_slope,
            args.residual 
        )
        self.pred_branch_MLP = MLP_class(
            1024,
            512,
            2,
            2,
            dropout=dropout
        )

        readout_type = args.readout_type
        if readout_type == 'mean':
            self.readout = dgl.mean_nodes
            self.k = 1
        elif readout_type == 'max':
            self.readout = dgl.max_nodes
            self.k = 1
        elif readout_type == 'topk':
            self.readout = dgl.topk_nodes
            self.k = args.k
        else:
            raise NotImplementedError

        # Parameter branches
        self.parameter_branches = nn.ModuleList()
        self.parameter_branches_MLP = nn.ModuleList()
        for i in range(param_est_num):
            self.parameter_branches.append(GAT(
                g, 
                2,
                1024,
                512, 
                512,
                6,
                activation,
                dropout,
                dropout,
                args.negative_slope,
                args.residual 
            ))
            self.parameter_branches_MLP.append(MLP(
                self.k * 512,
                512,
                2,
                1,
                dropout=dropout
            ))

    def forward(self, x):
        x = x.flatten(0, 1).squeeze(3)
        h_raw = self.extractor(x)
        h_graph, g = self.tunnel_net(h_raw, return_g=True)

        pred_h = self.pred_branch_net(h_graph)
        pred = self.pred_branch_MLP(pred_h)

        params = []
        for i in range(len(self.parameter_branches)):
            param_h = self.parameter_branches[i](h_graph)

            g.ndata['h'] = param_h
            if self.k == 1:
                out = self.readout(g, 'h')
            else:
                out = torch.flatten(self.readout(g, 'h', self.k)[0],1)

            param = self.parameter_branches_MLP[i](out)
            params.append(param)    
        
        params = torch.cat(params, dim=1)
        return pred, params

    def reset_parameters(self):
        self.extractor.reset_parameters()
        self.tunnel_net.reset_parameters()
        self.pred_branch_net.reset_parameters()
        self.pred_branch_MLP.reset_parameters()
        for i in range(len(self.parameter_branches)):
            self.parameter_branches[i].reset_parameters()
            self.parameter_branches_MLP[i].reset_parameters()


class end2end_model_mk2(nn.Module):
    def __init__(self, g, in_feature, resnet_type, args, dropout=0.5):
        super(end2end_model_mk2, self).__init__()

        self.g = g

        if resnet_type == '18':
            res = resnet18
        elif resnet_type == '101':
            res = resnet101
        elif resnet_type == '152':
            res = resnet152
        elif resnet_type == '34':
            res = resnet34
        elif resnet_type == '50':
            res = resnet50
        self.extractor = res(num_classes=0, in_feat=in_feature, dropout=dropout, inplanes=64, no_MLP=True)
        # Out: 22528

        avg_d = g.out_degrees().mean()

        # Prediction branch
        self.pred_layer_1 = PNALayer(
            in_dim = 22528, 
            out_dim = 11264,
            aggregators = 'min max mean std',
            scalers = 'identity amplification attenuation',
            avg_d = avg_d,
            dropout = dropout,
            graph_norm = False,
            batch_norm = True,
            towers = 4,
            pretrans_layers = 1,
            posttrans_layers = 1,
            divide_input=False,
            edge_features=True,
            edge_dim=1
             )
        self.pred_layer_2 = PNALayer(
            in_dim = 11264, 
            out_dim = 5632,
            aggregators = 'min max mean std',
            scalers = 'identity amplification attenuation',
            avg_d = avg_d,
            dropout = dropout,
            graph_norm = False,
            batch_norm = True,
            towers = 4,
            pretrans_layers = 1,
            posttrans_layers = 1,
            divide_input = True,
            edge_features=True,
            edge_dim=1
             )
        self.pred_layer_MLP = MLP(
            in_feature = 5632,
            hidden_size = 1024,
            num_layers = 2,
            output_size = 2,
            dropout = dropout
        )

        # Origin estimation branch
        self.ori_layer_1 = PNALayer(
            in_dim = 22528, 
            out_dim = 11264,
            aggregators = 'min max mean std',
            scalers = 'identity amplification attenuation',
            avg_d = avg_d,
            dropout = dropout,
            graph_norm = False,
            batch_norm = True,
            towers = 4,
            pretrans_layers = 1,
            posttrans_layers = 1,
            divide_input=False,
            edge_features=True,
            edge_dim=1
             )
        self.ori_layer_2 = PNALayer(
            in_dim = 11264, 
            out_dim = 5632,
            aggregators = 'min max mean std',
            scalers = 'identity amplification attenuation',
            avg_d = avg_d,
            dropout = dropout,
            graph_norm = False,
            batch_norm = True,
            towers = 4,
            pretrans_layers = 1,
            posttrans_layers = 1,
            divide_input = True,
            edge_features=True,
            edge_dim=1
             )
        self.ori_layer_MLP = MLP(
            in_feature = 5632,
            hidden_size = 1024,
            num_layers = 3,
            output_size = 1,
            dropout = dropout
        )

        # Speed estimation branch, 1mm-8mm, 16 classes
        self.spd_layer_1 = PNALayer(
            in_dim = 22528, 
            out_dim = 11264,
            aggregators = 'min max mean std',
            scalers = 'identity amplification attenuation',
            avg_d = avg_d,
            dropout = dropout,
            graph_norm = False,
            batch_norm = True,
            towers = 4,
            pretrans_layers = 1,
            posttrans_layers = 1,
            divide_input=False,
            edge_features=True,
            edge_dim=1
             )
        self.spd_layer_2 = PNALayer(
            in_dim = 11264, 
            out_dim = 5632,
            aggregators = 'min max mean std',
            scalers = 'identity amplification attenuation',
            avg_d = avg_d,
            dropout = dropout,
            graph_norm = False,
            batch_norm = True,
            towers = 4,
            pretrans_layers = 1,
            posttrans_layers = 1,
            divide_input = True,
            edge_features=True,
            edge_dim=1
             )
        self.spd_layer_MLP = MLP(
            in_feature = 4 * 5632,
            hidden_size = 1024,
            num_layers = 3,
            output_size = 16,
            dropout = dropout
        )

        # Width estimation branch, 0.05cm - 6.4cm, 127 classes
        self.wdt_layer_1 = PNALayer(
            in_dim = 22528, 
            out_dim = 11264,
            aggregators = 'min max mean std',
            scalers = 'identity amplification attenuation',
            avg_d = avg_d,
            dropout = dropout,
            graph_norm = False,
            batch_norm = True,
            towers = 4,
            pretrans_layers = 1,
            posttrans_layers = 1,
            divide_input=False,
            edge_features=True,
            edge_dim=1
             )
        self.wdt_layer_2 = PNALayer(
            in_dim = 11264, 
            out_dim = 5632,
            aggregators = 'min max mean std',
            scalers = 'identity amplification attenuation',
            avg_d = avg_d,
            dropout = dropout,
            graph_norm = False,
            batch_norm = True,
            towers = 4,
            pretrans_layers = 1,
            posttrans_layers = 1,
            divide_input = True,
            edge_features=True,
            edge_dim=1
             )
        self.wdt_layer_MLP = MLP(
            in_feature = 4 * 5632,
            hidden_size = 1024,
            num_layers = 3,
            output_size = 127,
            dropout = dropout
        )

    def forward(self, x):
        num_nodes = self.g.number_of_nodes()
        raw_feat = self.extractor(x)

        pred_h = self.pred_layer_1(self.g, raw_feat, self.g.edata, 0)
        pred_h = self.pred_layer_2(self.g, pred_h, self.g.edata, 0)
        pred_out = self.pred_layer_MLP(pred_h)

        ori_h = self.ori_layer_1(self.g, raw_feat, self.g.edata, 0)
        ori_h = self.ori_layer_2(self.g, ori_h, self.g.edata, 0)
        ori_out = self.ori_layer_MLP(ori_h)
        ori_out = F.log_softmax(ori_out, dim=1)

        spd_h = self.spd_layer_1(self.g, raw_feat, self.g.edata, 0)
        spd_h = self.spd_layer_2(self.g, spd_h, self.g.edata, 0)

        spd_h_reshaped = spd_h.view(spd_h.shape[0] // num_nodes, num_nodes, -1)
        spd_h_max = torch.max(spd_h_reshaped, dim=1, keep_dim=True)
        spd_h_min = torch.min(spd_h_reshaped, dim=1, keep_dim=True)
        spd_h_mean = torch.mean(spd_h_reshaped, dim=1, keep_dim=True)
        spd_h_std = torch.std(spd_h_reshaped, dim=1, keep_dim=True)

        spd_h = torch.cat([spd_h_max, spd_h_min, spd_h_mean, spd_h_std], dim=1)
        spd_out = self.spd_layer_MLP(spd_h)

        wdt_h = self.wdt_layer_1(self.g, raw_feat, self.g.edata, 0)
        wdt_h = self.wdt_layer_2(self.g, spd_h, self.g.edata, 0)

        wdt_h_reshaped = wdt_h.view(wdt_h.shape[0] // num_nodes, num_nodes, -1)
        wdt_h_max = torch.max(wdt_h_reshaped, dim=1, keep_dim=True)
        wdt_h_min = torch.min(wdt_h_reshaped, dim=1, keep_dim=True)
        wdt_h_mean = torch.mean(wdt_h_reshaped, dim=1, keep_dim=True)
        wdt_h_std = torch.std(wdt_h_reshaped, dim=1, keep_dim=True)

        wdt_h = torch.cat([wdt_h_max, wdt_h_min, wdt_h_mean, wdt_h_std], dim=1)
        wdt_out = self.wdt_layer_MLP(wdt_h)

        return pred_out, (ori_out, spd_out, wdt_out)


    def reset_parameters(self):
        self.extractor.reset_parameters()

        self.pred_layer_1.reset_parameters()
        self.pred_layer_2.reset_parameters()
        self.pred_layer_MLP.reset_parameters()

        self.ori_layer_1.reset_parameters()
        self.ori_layer_2.reset_parameters()
        self.ori_layer_MLP.reset_parameters()

        self.spd_layer_1.reset_parameters()
        self.spd_layer_2.reset_parameters()
        self.spd_layer_MLP.reset_parameters()

        self.wdt_layer_1.reset_parameters()
        self.wdt_layer_2.reset_parameters()
        self.wdt_layer_MLP.reset_parameters()