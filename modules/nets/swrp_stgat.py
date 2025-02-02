import math
import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
from dgl.nn.pytorch import GraphConv, GATConv
from dgl.nn.pytorch.conv import ChebConv
from modules.utils import stack_batch_graph
# from .linear import MLP


class GatedTemporalConvLayer(nn.Module):  
    ''' Gated Temporal Convolution layer.

    arguments
    ---------
    in_channels : int
        The number of input channels (features)
    out_channels : int
        The number of output channels (features)
    kernel_size : int (controlled in TimeBlock)
        The kernel size
    dilation : int (controlled in TimeBlock)
        The dilation size
    '''

    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        super(GatedTemporalConvLayer, self).__init__()
        self.dilation = dilation
        self.kernel_size = kernel_size

        self.tempconv = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=1, dilation=dilation, bias=True)
        self.gate = nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, stride=1, dilation=dilation, bias=True)
        self.downsample = nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=1, dilation=1, bias=True)      # additional kernel=1 conv to transform the channel of input for residual. stride & dilation must be 1 since only changing channel dimension by 1d conv
        # self.maxpool = nn.MaxPool1d(c_out, c_out, kernel_size=kernel_size, stride=2, dilation=dia, bias=True)

        self.bn = nn.BatchNorm1d(out_channels)
        # self.relu = nn.LeakyReLU(inplace=True)
        self.gelu = nn.GELU()

        self.sigmod = nn.Sigmoid()

    def forward(self, x):   # input shape: [batch * sensor, channel, window]
        ### print('in GatedTemporalConvLayer', x.shape)
        res = x
        gate = x

        x = nn.functional.pad(x, ((self.kernel_size - 1) * self.dilation, 0))

        out = self.tempconv(x)

        gate = nn.functional.pad(gate, ((self.kernel_size - 1) * self.dilation, 0))
        gate = self.gate(gate)
        gate = self.sigmod(gate)
        #print('gate', gate.shape)   # [2560, 128, 64]   # [2560, 128, 52]   # [2560, 64, 46]

        out = torch.mul(out, gate)
        ones = torch.ones_like(gate)
        if res.shape[1] != out.shape[1] or res.shape[2] != out.shape[2]:
            res = self.downsample(res)
            #print('res after downsample', res.shape)    # [2560, 128, 64]   # [2560, 128, 52]   # [2560, 64, 46]
        res = torch.mul(res, ones - gate)
        #print('res after multiplication', res.shape)    # [2560, 128, 64]   # [2560, 128, 52]
        out = out + res

        out = self.gelu(self.bn(out))
        #print('x_out', out.shape)   # [2560, 128, 64]   # [2560, 128, 52]

        ### print('out GatedTemporalConvLayer', out.shape)
        return out


class TimeBlock(nn.Module):    
    """
    Neural network block that applies a temporal convolution to each node of
    a graph.
    """

    def __init__(self, in_channels, out_channels, pool_kernel, kernel_size=2, nhid_channels=128, dropout=0.4, timeblock_layer=4, cuda=True):
        """
        :param in_channels: Number of input features at each node in each time
        step.
        :param out_channels: Desired number of output channels at each node in
        each time step.
        :param kernel_size: Size of the 1D temporal kernel.
        """
        super(TimeBlock, self).__init__()
        layers = []
        for i in range(timeblock_layer):
            # print('in_channels', in_channels)
            if i == 0:
                # first layer
                layers.append(GatedTemporalConvLayer(in_channels, nhid_channels, kernel_size=1, dilation=1))
            elif i == timeblock_layer-1:
                # last layer
                layers.append(GatedTemporalConvLayer(nhid_channels, out_channels, kernel_size=1, dilation=1))
            else:
                # hidden layers
                layers.append(GatedTemporalConvLayer(nhid_channels, nhid_channels, kernel_size=kernel_size, dilation=2**(i + 1)))
        # layers = [GatedLinearUnits(in_channels, out_channels, kernel_size=kernel_size, dilation=2**i, cuda=cuda) for i in range(layer)]
        self.units = nn.Sequential(*layers)

        # add pooling layer
        self.pool = nn.MaxPool1d(kernel_size=pool_kernel, stride=1, padding=0)
        # self.pool = nn.AvgPool1d(kernel_size=pool_kernel, stride=1, padding=0)

    def forward(self, x):
        #print('in Timeblock layer', x.shape)
        # X = X.permute(0, 3, 1, 2)

        out = self.units(x)
        #print('out Timeblock layer', out.shape)
        out = self.pool(out)
        # out = self.pool(out)
        #print('out Timeblock layer after avgpooling', out.shape)
        return out


class GATLayer(nn.Module):  # checked with original stgat
    def __init__(self, g, in_feat, out_feat, heads, feat_drop, attn_drop,
                 negative_slope, residual, activation, concat=True):
        # c : hidden dimension Lk: graph matrix
        # https://github.com/xyk0058/STGAT/blob/master/model/stgat.py
        # https://github.com/dmlc/dgl/blob/master/examples/pytorch/gat/gat.py#L38
        # https://docs.dgl.ai/en/0.8.x/generated/dgl.nn.pytorch.conv.GATConv.html
        # 32, 16, 32, 3
        super(GATLayer, self).__init__()
        self.g = g  # graph
        self.concat = concat
        self.out_feat = out_feat

        # with only one GAT layer
        self.gat_layer = GATConv(in_feat, out_feat, heads,
                                 feat_drop, attn_drop, negative_slope, residual, activation)

    def forward(self, h, g, *args, **kwargs):
        
        h = h.flatten(start_dim=1)  # [batch * node, window, channel] -> [batch * node, window * channel]
        if h.shape[0] != g.number_of_nodes():
            g = stack_batch_graph(h, g)

        g = g.to(h.device)
        h = self.gat_layer(g, h)
        #print('shape after gat, before mean or concatenation', h.shape)
        if self.concat:
            h = h.flatten(1)    # concatenate: [batch * node, head, window * channel] -> [batch * node, window * channel * head]
        else:
            # print('concat is false')
            h = h.mean(1)   # use mean in the last layer of GAT

        #x = x.view(x.shape[0], x.shape[1], -1, self.out_feat)

        # h = torch.reshape(h, (h.shape[0], self.out_feat, -1)) # [batch * node, window * channel * head] -> [batch, node, window, channel]
        #print('after GAT', x.shape)
        return h


class STGATBlock(nn.Module):
    def __init__(self, g, in_channels, spatial_channels, out_channels, pool_kernel, timeblock_layer,
                 num_nodes, num_timesteps_input=70, nheads=4, concat=True, lastlayer=False):

        super(STGATBlock, self).__init__()
        self.nheads = nheads
        self.concat = concat
        self.spatial_channels = spatial_channels
        self.g = g
        self.lastlayer = lastlayer


        self.temporal1 = nn.Sequential(TimeBlock(in_channels=in_channels, out_channels=out_channels, pool_kernel=pool_kernel, timeblock_layer=timeblock_layer))
        self.attentions = GATLayer(g, out_channels*1, spatial_channels, self.nheads, 0.5, 0.5, 0.01, True, F.elu, self.concat)

        self.batch_norm = nn.BatchNorm1d(spatial_channels)
        # self.batch_norm = nn.BatchNorm2d(num_nodes)
        # self.relu = nn.LeakyReLU(inplace=True)
        self.relu = nn.GELU()


    def forward(self, x):
        residual = x
        t = self.temporal1(x)

        t = t.flatten(start_dim=1)
        
        t2 = self.attentions(t, self.g.to(t.device), e=self.g.edata['weight'])

        t2 = t2.view(t2.shape[0], self.spatial_channels, -1)    # [batch * sensor, spatial_channels * nheads] -> [batch*sensor, spatial_channels, n_heads]

        t3 = t2
        if t3.shape[-2] == residual.shape[-2] and not self.lastlayer:  #todo
            # t3 = t3 + residual[:, :, -t3.shape[2]:, :]
            t3 = t3 + residual
            ### print('t3 size after STGAT block with residual', t3.shape)
        else:
            t3 = t3
            ### print('t3 size after STGAT block without residual', t3.shape)      # [2560, 64 (spatial_channels=nhid), 4 (nheads)]
        # return t2
        return self.relu(self.batch_norm(t3))
        #return self.relu(self.batch_norm(t3))


class STGAT(nn.Module):
    '''
    num_nodes = batch * sensors
    '''
    def __init__(self, g, num_nodes, num_timesteps_input, nheads=4, nhid=64, layers=4, timeblock_layer=4):
        super(STGAT, self).__init__()
        # self.cuda_device = cuda
        # self.num_timesteps_output = num_timesteps_output

        self.g=g
        self.conv1 = nn.Conv1d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)

        self.gelu = nn.GELU()
        # self.relu = nn.LeakyReLU(inplace=True)

        self.maxpool = nn.AdaptiveMaxPool1d(output_size=nheads)

        self.nheads = nheads
        self.layers = layers
        self.blocks = nn.ModuleList()
        for i in range(layers):
            in_channels = nhid
            n_input = nheads
            concat = True
            lastlayer = False

            # add pooling
            pool_kernel = nheads
            if i == 0:
                # in_channels = 1
                in_channels = 64
                # n_input = num_timesteps_input
                n_input = nheads

                # add pooling
                pool_kernel = nheads
                #print(i)
            if i == layers - 1:
                concat = False
                nheads += 4
                lastlayer = True
                #print(i)
            self.blocks.append(STGATBlock(g, in_channels=in_channels, out_channels=256, concat=concat,
                                          spatial_channels=nhid, num_nodes=num_nodes, num_timesteps_input=n_input,
                                          nheads=nheads, pool_kernel=pool_kernel, timeblock_layer=timeblock_layer, lastlayer=lastlayer)
                               )
            
    ############## todo note: seems like out_channel can be different from nhid

    def forward(self, x):
        x = x.unsqueeze(1)  # [batch*sensor, window] -> [batch*sensor, channel, window]

        x = self.conv1(x)
        # print('x shape after first conv1', x.shape) # ([2560, 64, 35])
        x = self.bn1(x)
        x = self.gelu(x)
        x = self.maxpool(x)
        # print('x shape after maxpool', x.shape)     # ([2560, 64, 18])
        for i in range(self.layers):
            self.g = self.g.to(x.device)
            x = self.blocks[i](x)
        x = x.flatten(start_dim=1)  # or  x = x.squeeze()  
        return x
