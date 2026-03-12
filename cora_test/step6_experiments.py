import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import to_networkx
from torch_geometric.nn import GATConv, GCNConv  # 新增了 GCNConv
import ndlib.models.epidemics as ep
import ndlib.models.ModelConfig as mc


# ==========================================
# 1. 基础模型定义 (GCN & GAT Baselines)
# ==========================================
class BasicGCN(nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, 1)  # 直接预测分数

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


# ==========================================
# 2. 本文模型定义 (MCR-Net)
# ==========================================
class MCRNet(nn.Module):
    def __init__(self, in_channels, hidden_channels, proj_channels):
        super(MCRNet, self).__init__()
        self.encoder = GATConv(in_channels, hidden_channels, heads=4, concat=False)
        self.proj_head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels), nn.ReLU(), nn.Linear(hidden_channels, proj_channels)
        )
        self.score_head = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels), nn.ReLU(), nn.Linear(hidden_channels, 1)
        )

    def forward(self, x, edge_index_topo, edge_index_diff):
        z_topo = self.encoder(x, edge_index_topo)
        z_diff = self.encoder(x, edge_index_diff)
        proj_topo = self.proj_head(z_topo)
        proj_diff = self.proj_head(z_diff)
        z_fusion = torch.cat([z_topo, z_diff], dim=1)
        scores = self.score_head(z_fusion)
        return scores, proj_topo, proj_diff


def info_nce_loss(z1, z2, temperature=0.5):
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    sim_matrix = torch.mm(z1, z2.t()) / temperature
    labels = torch.arange(z1.size(0)).to(z1.device)
    return F.cross_entropy(sim_matrix, labels)


# ==========================================
# 3. 评估函数：模拟给定种子节点集合的联合传播范围
# ==========================================
def evaluate_seed_set_spread(G, seed_nodes, num_simulations=50, fraction_infected=0.1):
    total_infected = 0
    for _ in range(num_simulations):
        model = ep.IndependentCascadesModel(G)
        config = mc.Configuration()
        config.add_model_parameter('fraction_infected', fraction_infected)
        config.add_model_initial_configuration("Infected", seed_nodes)
        model.set_initial_status(config)

        iterations = model.iteration_bunch(200)
        run_infected = sum([1 for it in iterations for s in it['status'].values() if s in [1, 2]])
        total_infected += run_infected
    return total_infected / num_simulations


# ==========================================
# 4. 主实验流程
# ==========================================
if __name__ == '__main__':
    # --- 准备数据 ---
    print("====== 1. 准备图数据与真实标签 ======")
    dataset = Planetoid(root='./data/Cora', name='Cora')
    data = dataset[0]
    diffused_data = torch.load('../data/cora_diffused.pt', weights_only=False)

    G = to_networkx(data, to_undirected=True)
    G.remove_nodes_from(list(nx.isolates(G)))

    ic_labels_dict = torch.load('../data/cora_ic_labels.pt', weights_only=False)
    y_true = torch.zeros(data.num_nodes, 1)
    for i in range(data.num_nodes):
        y_true[i] = ic_labels_dict.get(i, 0.0)

    K = 50
    EPOCHS = 200  # 统一训练轮数
    print(f"本次实验任务：选出最核心的 {K} 个节点。训练轮数: {EPOCHS}")

    # --- 基线选点：传统启发式 ---
    print("\n====== 2. 正在运行传统基线算法 (Degree, PageRank) ======")
    degree_dict = nx.degree_centrality(G)
    top_k_degree = sorted(degree_dict, key=degree_dict.get, reverse=True)[:K]

    pr_dict = nx.pagerank(G, alpha=0.85)
    top_k_pr = sorted(pr_dict, key=pr_dict.get, reverse=True)[:K]

    # --- 基线选点：GCN ---
    print("正在训练原始 GCN 模型...")
    gcn_model = BasicGCN(data.num_features, 64)
    optimizer_gcn = torch.optim.Adam(gcn_model.parameters(), lr=0.005)
    criterion = nn.MSELoss()
    for _ in range(EPOCHS):
        optimizer_gcn.zero_grad()
        loss = criterion(gcn_model(data.x, data.edge_index), y_true)
        loss.backward()
        optimizer_gcn.step()
    gcn_model.eval()
    with torch.no_grad():
        _, top_k_gcn = torch.topk(gcn_model(data.x, data.edge_index).squeeze(), K)
        top_k_gcn = top_k_gcn.tolist()

    # --- 基线选点：GAT ---
    print("正在训练原始 GAT 模型...")
    gat_model = BasicGAT(data.num_features, 64)
    optimizer_gat = torch.optim.Adam(gat_model.parameters(), lr=0.005)
    for _ in range(EPOCHS):
        optimizer_gat.zero_grad()
        loss = criterion(gat_model(data.x, data.edge_index), y_true)
        loss.backward()
        optimizer_gat.step()
    gat_model.eval()
    with torch.no_grad():
        _, top_k_gat = torch.topk(gat_model(data.x, data.edge_index).squeeze(), K)
        top_k_gat = top_k_gat.tolist()

    # --- 本文方法：MCR-Net ---
    print("正在训练本文 MCR-Net (带对比学习与双视图)...")
    mcr_model = MCRNet(in_channels=data.num_features, hidden_channels=64, proj_channels=32)
    optimizer_mcr = torch.optim.Adam(mcr_model.parameters(), lr=0.005)

    for _ in range(EPOCHS):
        optimizer_mcr.zero_grad()
        scores, proj_topo, proj_diff = mcr_model(data.x, data.edge_index, diffused_data.edge_index)
        loss_con = info_nce_loss(proj_topo, proj_diff)
        loss_score = criterion(scores, y_true)
        # 联合损失！
        loss = 0.1 * loss_con + 1.0 * loss_score
        loss.backward()
        optimizer_mcr.step()

    mcr_model.eval()
    with torch.no_grad():
        final_scores, _, _ = mcr_model(data.x, data.edge_index, diffused_data.edge_index)
        _, top_k_mcrnet = torch.topk(final_scores.squeeze(), K)
        top_k_mcrnet = top_k_mcrnet.tolist()

    # --- 终极对决 ---
    print("\n====== 3. 终极对决：五大模型上擂台进行联合传播测试 ======")
    print("正在运行 IC 动力学仿真评估 (约需1分钟)...\n")

    spread_degree = evaluate_seed_set_spread(G, top_k_degree)
    spread_pr = evaluate_seed_set_spread(G, top_k_pr)
    spread_gcn = evaluate_seed_set_spread(G, top_k_gcn)
    spread_gat = evaluate_seed_set_spread(G, top_k_gat)
    spread_mcrnet = evaluate_seed_set_spread(G, top_k_mcrnet)

    print("-" * 50)
    print(f"[传统基线] Degree Top-50，最终平均感染: {spread_degree:.2f} 人")
    print(f"[传统基线] PageRank Top-50，最终平均感染: {spread_pr:.2f} 人")
    print(f"[深度学习] 原始GCN Top-50，最终平均感染: {spread_gcn:.2f} 人")
    print(f"[深度学习] 原始GAT Top-50，最终平均感染: {spread_gat:.2f} 人")
    print(f"[本文方法] MCR-Net Top-50，最终平均感染: {spread_mcrnet:.2f} 人")
    print("-" * 50)