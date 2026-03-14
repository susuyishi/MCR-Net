import torch
import torch.nn as nn
from torch_geometric.nn import GATConv
from torch_geometric.datasets import Planetoid


# ==========================================
# 定义 MCR-Net (多视图对比排序网络)
# ==========================================
class MCRNet(nn.Module):
    def __init__(self, in_channels, hidden_channels, proj_channels):
        super(MCRNet, self).__init__()

        # 1. 骨干编码器：共享参数的 GAT (图注意力网络)
        self.encoder = GATConv(in_channels, hidden_channels, heads=4, concat=False)

        # 2. 对比学习投影头
        # 把 GAT 提取的特征映射到一个特定的空间，方便后面算 InfoNCE 损失做对比
        self.proj_head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, proj_channels)
        )

        # 3. 排序感知预测头
        # 把结构和扩散两个视图的特征拼接起来，最后预测出一个具体的影响力分数
        self.score_head = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 1)
        )

    def forward(self, x, edge_index_topo, edge_index_diff):
        """
        前向传播函数
        x: 节点的初始特征矩阵
        edge_index_topo: 结构视图的边 (原始邻接矩阵)
        edge_index_diff: 扩散视图的边 (PPR 矩阵)
        """
        # 通道 A：处理结构视图
        z_topo = self.encoder(x, edge_index_topo)

        # 通道 B：处理扩散视图 (复用同一个 encoder 实现参数共享)
        z_diff = self.encoder(x, edge_index_diff)

        # 将特征输入投影头，用于计算对比学习 Loss
        proj_topo = self.proj_head(z_topo)
        proj_diff = self.proj_head(z_diff)

        # 将两个视图的特征融合 (拼接 Concatenate)
        z_fusion = torch.cat([z_topo, z_diff], dim=1)

        # 计算最终的影响力打分，用于计算排序 Loss
        scores = self.score_head(z_fusion)

        # 返回：打分结果，以及两个视图的对比特征
        return scores, proj_topo, proj_diff


# ==========================================
# 测试模型结构
# ==========================================
if __name__ == '__main__':
    # 1. 原始特征
    dataset = Planetoid(root='./data/Cora', name='Cora')
    data = dataset[0]

    # 2. 扩散视图
    diffused_data = torch.load('../data/cora_diffused.pt', weights_only=False)

    print("数据加载成功！")


    # 初始化MCR-Net
    model = MCRNet(in_channels=data.num_features, hidden_channels=64, proj_channels=32)
    print(model)

    # 执行前向传播
    scores, proj_topo, proj_diff = model(
        x=data.x,
        edge_index_topo=data.edge_index,
        edge_index_diff=diffused_data.edge_index
    )

    print(f"最终输出的分数矩阵维度: {scores.shape} ")
    print(f"结构视图对比特征维度: {proj_topo.shape} ")
    print(f"扩散视图对比特征维度: {proj_diff.shape} ")