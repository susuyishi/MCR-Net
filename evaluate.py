# evaluate.py
import glob
import os

import torch
import networkx as nx
import numpy as np
from torch_geometric.datasets import Planetoid, Twitch
from torch_geometric.utils import to_networkx, coalesce, degree
import ndlib.models.epidemics as ep
import ndlib.models.ModelConfig as mc
from sklearn.metrics import ndcg_score
from scipy.stats import kendalltau
from models import BasicGCN, BasicGAT, MCRNet
from config import Config


def get_masks(num_nodes, train_ratio=0.6, seed=42):
    torch.manual_seed(seed)
    indices = torch.randperm(num_nodes)
    train_size = int(num_nodes * train_ratio)
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[indices[:train_size]] = True
    test_mask[indices[train_size:]] = True
    return train_mask, test_mask

def evaluate_seed_set_spread(G, seed_nodes, num_simulations=50, fraction_infected=0.1):
    total_infected = 0
    # 过滤掉不存在于 G 中的节点，做一层安全兜底防护
    valid_seed_nodes = [node for node in seed_nodes if node in G.nodes()]

    if not valid_seed_nodes:
        return 0.0

    for _ in range(num_simulations):
        model = ep.IndependentCascadesModel(G)
        config = mc.Configuration()
        config.add_model_parameter('fraction_infected', fraction_infected)
        config.add_model_initial_configuration("Infected", seed_nodes)
        model.set_initial_status(config)
        iterations = model.iteration_bunch(200)
        total_infected += sum([1 for it in iterations for s in it['status'].values() if s in [1, 2]])
    return total_infected / num_simulations


def print_metrics(model_name, y_true, y_pred, G, test_mask, K=50):
    # 1. 计算排序指标
    y_t_flat = y_true.flatten()
    y_p_flat = y_pred.flatten()

    y_t_test = y_t_flat[test_mask]
    y_p_test = y_p_flat[test_mask]
    # NDCG@50 衡量头部节点排得准不准
    ndcg = ndcg_score([y_t_test], [y_p_test], k=K)
    # Kendall Tau 衡量整体排序趋势的一致性
    tau, _ = kendalltau(y_t_test, y_p_test)

    # 2. 提取 Top-K 并计算真实传播范围
    top_k_indices = np.argsort(y_p_flat)[::-1][:K].tolist()
    spread = evaluate_seed_set_spread(G, top_k_indices, Config.NUM_SIMULATIONS, Config.INFECT_PROB)

    print(f"[{model_name.ljust(10)}] NDCG@{K}: {ndcg:.4f} | Kendall Tau: {tau:.4f} | 最终传播感染人数: {spread:.2f}")


if __name__ == '__main__':
    print(f"====== 加载 {Config.DATASET_NAME} 测试环境 ======")
    if Config.DATASET_NAME == 'Facebook':
        from torch_geometric.data import Data

        raw_dir = r"D:\MCR_Net_Project\data\Facebook\ego-facebook\raw\facebook"
        all_edges = []
        edge_files = glob.glob(os.path.join(raw_dir, "*.edges"))

        if not edge_files:
            raise FileNotFoundError(f"在 {raw_dir} 中没找到 .edges 文件，请确认路径！")

        for f_path in edge_files:
            with open(f_path, 'r') as f:
                for line in f:
                    u, v = map(int, line.split())
                    all_edges.append([u, v])
                    all_edges.append([v, u])

        edge_index = torch.tensor(all_edges, dtype=torch.long).t().contiguous()
        edge_index = coalesce(edge_index)

        num_nodes = edge_index.max().item() + 1
        # 生成度特征
        deg = degree(edge_index[0], num_nodes).view(-1, 1)
        x = deg.repeat(1, 128)

        data = Data(x=x, edge_index=edge_index)

    elif Config.DATASET_NAME == 'Cora':
        dataset = Planetoid(root=f'{Config.DATA_DIR}/Cora', name='Cora')
        data = dataset[0]
    elif Config.DATASET_NAME == 'Amazon':
        from torch_geometric.datasets import Amazon

        dataset = Amazon(root=f'{Config.DATA_DIR}/Amazon', name='Computers')
        data = dataset[0]
    else:
        raise ValueError("不支持的数据集")

    diffused_data = torch.load(f'{Config.DATA_DIR}/{Config.DATASET_NAME}_diffused.pt', weights_only=False)

    G = to_networkx(data, to_undirected=True)
    # 保证索引 100% 对齐 G.remove_nodes_from(list(nx.isolates(G)))

    # 加载真实标签，转为 Numpy 方便算指标
    ic_labels_dict = torch.load(f'{Config.DATA_DIR}/{Config.DATASET_NAME}_ic_labels.pt', weights_only=False)
    y_true = np.zeros(data.num_nodes)
    for i in range(data.num_nodes):
        y_true[i] = ic_labels_dict.get(i, 0.0)

    # === 获取与训练时完全一致的掩码 ===
    _, test_mask = get_masks(data.num_nodes, train_ratio=0.6)
    test_mask_np = test_mask.numpy()  # 转换成 numpy 格式给 sklearn 用

    print("\n====== 正在运行所有模型的全方位多维评测 ======")
    print("正在进行 IC 动力学仿真，请稍候...\n")

    # --- 1. 传统基线 ---
    deg_dict = nx.degree_centrality(G)
    y_pred_deg = np.array([deg_dict.get(i, 0) for i in range(data.num_nodes)])
    print_metrics("Degree", y_true, y_pred_deg, G, test_mask_np)

    pr_dict = nx.pagerank(G, alpha=0.85)
    y_pred_pr = np.array([pr_dict.get(i, 0) for i in range(data.num_nodes)])
    print_metrics("PageRank", y_true, y_pred_pr, G, test_mask_np)

    # --- 2. 深度学习基线与本文模型 ---
    with torch.no_grad():
        # [加载 GCN]
        if os.path.exists(Config.EVAL_GCN_PATH):
            print(f"\n--> GCN 正在加载模型: {Config.EVAL_GCN_PATH.split('/')[-1]}")
            gcn = BasicGCN(data.num_features, Config.HIDDEN_DIM).to(Config.DEVICE)
            checkpoint = torch.load(Config.EVAL_GCN_PATH, weights_only=False, map_location=Config.DEVICE)
            gcn.load_state_dict(checkpoint['model_state_dict'])
            gcn.eval()
            print_metrics("GCN", y_true, gcn(data.x.to(Config.DEVICE), data.edge_index.to(Config.DEVICE)).cpu().numpy(),
                          G, test_mask_np)
        else:
            print(f"\n[跳过] 未找到 GCN 指定模型: {Config.EVAL_GCN_PATH}")

        # [加载 GAT]
        if os.path.exists(Config.EVAL_GAT_PATH):
            print(f"\n--> GAT 正在加载模型: {Config.EVAL_GAT_PATH.split('/')[-1]}")
            gat = BasicGAT(data.num_features, Config.HIDDEN_DIM).to(Config.DEVICE)
            checkpoint = torch.load(Config.EVAL_GAT_PATH, weights_only=False, map_location=Config.DEVICE)
            gat.load_state_dict(checkpoint['model_state_dict'])
            gat.eval()
            print_metrics("GAT", y_true, gat(data.x.to(Config.DEVICE), data.edge_index.to(Config.DEVICE)).cpu().numpy(),
                          G, test_mask_np)
        else:
            print(f"\n[跳过] 未找到 GAT 指定模型: {Config.EVAL_GAT_PATH}")

        # [加载 MCR-Net]
        if os.path.exists(Config.EVAL_MCRNET_PATH):
            print(f"\n--> MCR-Net 正在加载模型: {Config.EVAL_MCRNET_PATH.split('/')[-1]}")
            mcr = MCRNet(data.num_features, Config.HIDDEN_DIM, Config.PROJ_DIM, Config.USE_DIFFUSION).to(Config.DEVICE)
            checkpoint = torch.load(Config.EVAL_MCRNET_PATH, weights_only=False, map_location=Config.DEVICE)
            mcr.load_state_dict(checkpoint['model_state_dict'])
            mcr.eval()
            scores_mcr, _, _ = mcr(data.x.to(Config.DEVICE), data.edge_index.to(Config.DEVICE),
                                   diffused_data.edge_index.to(Config.DEVICE))
            print_metrics("MCR-Net", y_true, scores_mcr.cpu().numpy(), G, test_mask_np)
        else:
            print(f"\n 未找到 MCR-Net 指定模型: {Config.EVAL_MCRNET_PATH}")