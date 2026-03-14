# data_builder.py
import glob
import os
import torch
import networkx as nx
from torch_geometric.datasets import Planetoid, Twitch, GitHub, SNAPDataset
import torch_geometric.transforms as T
from torch_geometric.utils import to_networkx, coalesce, degree
from torch_geometric.data import Data
import ndlib.models.epidemics as ep
import ndlib.models.ModelConfig as mc
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
from config import Config

import ssl
ssl._create_default_https_context = ssl._create_unverified_context

def simulate_single_node(args):
    node, G, num_simulations, fraction_infected = args
    total_infected = 0
    for _ in range(num_simulations):
        model = ep.IndependentCascadesModel(G)
        config = mc.Configuration()
        config.add_model_parameter('fraction_infected', fraction_infected)
        config.add_model_initial_configuration("Infected", [node])
        model.set_initial_status(config)

        iterations = model.iteration_bunch(200)
        run_infected = sum([1 for it in iterations for s in it['status'].values() if s in [1, 2]])
        total_infected += run_infected
    return node, total_infected / num_simulations

def load_facebook_with_features(raw_dir):
    """
    Facebook 数据集加载器
    解决 Facebook 原始属维度不齐的问题，构建科学的拓扑多维特征
    """
    print(f"--> 正在从目录提取边并计算复杂网络中心性: {raw_dir}")

    # ================= 1. 提取拓扑连边 =================
    all_edges = []
    edge_files = glob.glob(os.path.join(raw_dir, "*.edges"))
    if not edge_files:
        raise FileNotFoundError(f"在 {raw_dir} 中没找到 .edges 文件，请确认路径！")

    for f_path in edge_files:
        with open(f_path, 'r') as f:
            for line in f:
                u, v = map(int, line.split())
                all_edges.append([u, v])
                all_edges.append([v, u])  # 无向图

    edge_index = torch.tensor(all_edges, dtype=torch.long).t().contiguous()
    edge_index = coalesce(edge_index)
    num_nodes = edge_index.max().item() + 1

    # ================= 2. 计算高阶网络结构特征 (学术级处理) =================
    print("--> 正在计算节点的度中心性、PageRank、聚类系数与 K-Core...")
    # 构建 NetworkX 图以计算特征
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    edges_list = edge_index.t().tolist()
    G.add_edges_from(edges_list)

    # 提取网络特征
    deg_cent = nx.degree_centrality(G)      # 局部特征：度中心性
    pr_cent = nx.pagerank(G, alpha=0.85)    # 全局特征：PageRank 随机游走
    cc_cent = nx.clustering(G)              # 介观特征：聚类系数 (圈子紧密程度)
    core_cent = nx.core_number(G)           # 层次特征：K-Core 核心度

    # 初始化特征矩阵 (节点数 x 4维)
    x = torch.zeros((num_nodes, 4), dtype=torch.float)

    # 将特征填充入矩阵 (并对绝对数值进行标准化，有利于 GNN 收敛)
    for i in range(num_nodes):
        x[i, 0] = deg_cent.get(i, 0.0)
        x[i, 1] = pr_cent.get(i, 0.0)
        x[i, 2] = cc_cent.get(i, 0.0)
        x[i, 3] = float(core_cent.get(i, 0.0))

    # 特征级的 Z-Score 标准化 (将所有特征缩放到均值为0，方差为1)
    x_mean = x.mean(dim=0, keepdim=True)
    x_std = x.std(dim=0, keepdim=True)
    x = (x - x_mean) / (x_std + 1e-8)

    data = Data(x=x, edge_index=edge_index)

    print("=" * 50)
    print(f"规模: 节点数={data.num_nodes}, 边数={data.num_edges}")
    print(f"输入 GNN 的特征维数={data.num_features} (Degree, PageRank, Clustering, K-Core)")
    print("=" * 50)

    return data

def prepare_data():
    print(f"====== 1. 正在加载 {Config.DATASET_NAME} 数据集 ======")
    os.makedirs(Config.DATA_DIR, exist_ok=True)

    if Config.DATASET_NAME == 'Cora':
        dataset = Planetoid(root=f'{Config.DATA_DIR}/Cora', name='Cora')
    elif Config.DATASET_NAME == 'Amazon':
        # 加载 Amazon Computers (亚马逊购物共现网络) (13,752 个节点，491722 条边)
        from torch_geometric.datasets import Amazon
        dataset = Amazon(root=f'{Config.DATA_DIR}/Amazon', name='Computers')
    elif Config.DATASET_NAME == 'FacebookPagePage':
        from torch_geometric.datasets import FacebookPagePage
        dataset = FacebookPagePage(root=f'{Config.DATA_DIR}/FacebookPagePage')
    elif Config.DATASET_NAME == 'Facebook':
        # 定位到 raw/facebook 文件夹
        raw_dir = r"D:\MCR_Net_Project\data\Facebook\ego-facebook\raw\facebook"
        load_facebook_with_features(raw_dir)
    else:
        raise ValueError("不支持的数据集")

    if Config.DATASET_NAME != 'Facebook':
        data = dataset[0]

    print(f"节点数: {data.num_nodes}, 边数: {data.num_edges}, 特征维度: {data.num_features}")

    # ===== 计算并保存扩散视图 (PPR) =====
    diffused_path = f'{Config.DATA_DIR}/{Config.DATASET_NAME}_diffused.pt'
    if not os.path.exists(diffused_path):
        print("\n====== 2. 正在计算 PPR 扩散矩阵 ======")
        gdc = T.GDC(
            self_loop_weight=1, normalization_in='sym', normalization_out='col',
            diffusion_kwargs=dict(method='ppr', alpha=Config.PPR_ALPHA),
            sparsification_kwargs=dict(method='topk', k=Config.PPR_TOP_K, dim=0), exact=True
        )
        diffused_data = gdc(data.clone())
        torch.save(diffused_data, diffused_path)
        print(f"扩散视图保存成功，保留核心边数: {diffused_data.edge_index.shape[1]}")
    else:
        print("\n====== 2. 扩散视图已存在，直接跳过计算 ======")

    # ===== 运行 IC 模型仿真获取 Ground Truth =====
    labels_path = f'{Config.DATA_DIR}/{Config.DATASET_NAME}_ic_labels.pt'
    if os.path.exists(labels_path):
        print(f"\n====== 3. 真实影响力标签已存在，数据准备工作全部完成！ ======")
        return

    print("\n====== 3. 开启多进程 IC 仿真获取绝对影响力 (准备挂机) ======")
    # 转换为 NetworkX 进行动力学模拟
    G = to_networkx(data, to_undirected=True)
    # 移除孤立节点以保证仿真效率
    G.remove_nodes_from(list(nx.isolates(G)))
    nodes_list = list(G.nodes())

    # 断点续传机制：读取已经算好的结果
    influence_scores = {}
    temp_save_path = f'{labels_path}.temp'
    if os.path.exists(temp_save_path):
        influence_scores = torch.load(temp_save_path, weights_only=False)
        print(f"检测到历史进度！已恢复 {len(influence_scores)} 个节点的计算结果。")

    # 过滤掉已经算完的节点
    tasks = [
        (node, G, Config.NUM_SIMULATIONS, Config.INFECT_PROB)
        for node in nodes_list if node not in influence_scores
    ]

    if tasks:
        print(f"剩余需仿真节点数: {len(tasks)}，启用 CPU 核心数: {Config.MAX_WORKERS}")
        count = 0
        with ProcessPoolExecutor(max_workers=Config.MAX_WORKERS) as executor:
            futures = {executor.submit(simulate_single_node, task): task[0] for task in tasks}

            for future in tqdm(as_completed(futures), total=len(tasks), desc="IC 仿真进度"):
                try:
                    node, score = future.result()
                    influence_scores[node] = score
                    count += 1
                    # 每完成 100 个节点，自动存档一次，防止意外断电/死机！
                    if count % 100 == 0:
                        torch.save(influence_scores, temp_save_path)
                except Exception as e:
                    print(f"节点计算出错: {e}")

        # 全部完成后，保存最终版并删除临时文件
        torch.save(influence_scores, labels_path)
        if os.path.exists(temp_save_path):
            os.remove(temp_save_path)
        print(f"挂机任务圆满结束！所有标签已存入: {labels_path}")
    else:
        print("所有节点均已计算完毕。")


if __name__ == '__main__':
    prepare_data()