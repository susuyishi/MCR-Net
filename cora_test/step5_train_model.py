import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.datasets import Planetoid


# ==========================================
# 1. 复制过来的 MCR-Net 模型结构
# ==========================================
class MCRNet(nn.Module):
    def __init__(self, in_channels, hidden_channels, proj_channels):
        super(MCRNet, self).__init__()
        self.encoder = GATConv(in_channels, hidden_channels, heads=4, concat=False)
        self.proj_head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, proj_channels)
        )
        self.score_head = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, 1)
        )

    def forward(self, x, edge_index_topo, edge_index_diff):
        z_topo = self.encoder(x, edge_index_topo)
        z_diff = self.encoder(x, edge_index_diff)
        proj_topo = self.proj_head(z_topo)
        proj_diff = self.proj_head(z_diff)
        z_fusion = torch.cat([z_topo, z_diff], dim=1)
        scores = self.score_head(z_fusion)
        return scores, proj_topo, proj_diff


# ==========================================
# 2. 定义对比学习损失函数 (InfoNCE)
# ==========================================
def info_nce_loss(z1, z2, temperature=0.5):
    """
    计算两个视图特征之间的 InfoNCE 损失
    将同一个节点的两个视图特征拉近 (正样本)
    将不同节点的特征推远 (负样本)
    """
    # 归一化特征
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)

    # 计算余弦相似度矩阵
    sim_matrix = torch.mm(z1, z2.t()) / temperature

    # 对角线上的元素是同一个节点的正样本，其余是负样本
    labels = torch.arange(z1.size(0)).to(z1.device)

    # 转化为分类问题，拉近正样本，推远负样本
    loss = F.cross_entropy(sim_matrix, labels)
    return loss


# ==========================================
# 3. 主训练流程
# ==========================================
if __name__ == '__main__':
    # 自动检测 GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"====== 当前训练使用的设备: {device} ======")

    # 1. 加载所有数据
    print("正在加载数据与标签...")
    dataset = Planetoid(root='./data/Cora', name='Cora')
    data = dataset[0].to(device)
    diffused_data = torch.load('../data/cora_diffused.pt', weights_only=False).to(device)

    # 加载你的 IC 模型“真实影响力”标签，并从字典转换为 Tensor
    ic_labels_dict = torch.load('../data/cora_ic_labels.pt', weights_only=False)
    y_true = torch.zeros(data.num_nodes, 1).to(device)
    for i in range(data.num_nodes):
        # 如果某个节点没跑出来，默认算0
        y_true[i] = ic_labels_dict.get(i, 0.0)

        # 2. 初始化模型和优化器
    model = MCRNet(in_channels=data.num_features, hidden_channels=64, proj_channels=32).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005, weight_decay=5e-4)
    # 用均方误差(MSE)作为回归预测分数的基础损失，这能有效优化节点分数的绝对大小与相对排序
    criterion_score = nn.MSELoss()

    # 超参数：用来平衡两个损失的权重
    lambda_1 = 0.1  # 对比学习损失的权重
    lambda_2 = 1.0  # 预测排序损失的权重

    print("\n====== 开始联合训练 (Epoch: 200) ======")
    model.train()

    for epoch in range(1, 201):
        optimizer.zero_grad()  # 清空梯度

        # 前向传播：模型给出打分和对比特征
        scores_pred, proj_topo, proj_diff = model(data.x, data.edge_index, diffused_data.edge_index)

        # 计算 Loss 1：InfoNCE 对比损失
        loss_con = info_nce_loss(proj_topo, proj_diff)

        # 计算 Loss 2：预测打分损失
        loss_score = criterion_score(scores_pred, y_true)

        # 联合总 Loss
        loss_total = lambda_1 * loss_con + lambda_2 * loss_score

        # 反向传播，更新参数
        loss_total.backward()
        optimizer.step()

        # 每 20 轮打印一次训练进度
        if epoch % 20 == 0:
            print(
                f"Epoch {epoch:3d} | Total Loss: {loss_total.item():.4f} | Con_Loss: {loss_con.item():.4f} | Score_Loss: {loss_score.item():.4f}")

    print("\n====== 训练完成！模型已初具雏形 ======")

    # 训练完后，我们可以直接看一下模型预测的前 5 名是谁
    model.eval()
    with torch.no_grad():
        final_scores, _, _ = model(data.x, data.edge_index, diffused_data.edge_index)
        # 选出预测分数最高的 5 个节点
        _, top5_indices = torch.topk(final_scores.squeeze(), 5)
        print("\nAI 模型预测出的 Top-5 关键节点 ID:")
        print(top5_indices.tolist())