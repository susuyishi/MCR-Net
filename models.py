# models.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv


class BasicGCN(nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, 1)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        return self.conv2(x, edge_index)


class BasicGAT(nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=4, concat=False)
        self.conv2 = GATConv(hidden_channels, 1, heads=1, concat=False)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        return self.conv2(x, edge_index)


class MCRNet(nn.Module):
    def __init__(self, in_channels, hidden_channels, proj_channels, use_diffusion=True):
        super(MCRNet, self).__init__()
        self.use_diffusion = use_diffusion
        self.encoder = GATConv(in_channels, hidden_channels, heads=4, concat=False)
        self.proj_head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels), nn.ReLU(), nn.Linear(hidden_channels, proj_channels)
        )
        # 消融实验去掉扩散视图则拼接后的维度不需要乘 2
        fusion_dim = hidden_channels * 2 if use_diffusion else hidden_channels
        self.score_head = nn.Sequential(
            nn.Linear(fusion_dim, hidden_channels), nn.ReLU(), nn.Linear(hidden_channels, 1)
        )

    def forward(self, x, edge_index_topo, edge_index_diff=None):
        # Dropout 防止稀疏特征过拟合
        x = F.dropout(x, p=0.5, training=self.training)

        z_topo = self.encoder(x, edge_index_topo)
        z_topo = F.dropout(F.elu(z_topo), p=0.5, training=self.training)

        proj_topo = self.proj_head(z_topo)

        if self.use_diffusion and edge_index_diff is not None:
            z_diff = self.encoder(x, edge_index_diff)
            z_diff = F.dropout(F.elu(z_diff), p=0.5, training=self.training)

            proj_diff = self.proj_head(z_diff)
            z_fusion = torch.cat([z_topo, z_diff], dim=1)
        else:
            proj_diff = None
            z_fusion = z_topo  # 退化为单视图

        scores = self.score_head(z_fusion)
        return scores, proj_topo, proj_diff


def info_nce_loss(z1, z2, temperature=0.5):
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    sim_matrix = torch.mm(z1, z2.t()) / temperature
    labels = torch.arange(z1.size(0)).to(z1.device)
    return F.cross_entropy(sim_matrix, labels)