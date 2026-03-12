import torch
from torch_geometric.datasets import Planetoid
import networkx as nx
from torch_geometric.utils import to_networkx

print("====== 第一步：正在下载并加载 Cora 数据集 ======")
# 第一次运行会自动下载数据到 ./data/Cora 文件夹
dataset = Planetoid(root='./data/Cora', name='Cora')
data = dataset[0]  # Cora 数据集只有一张大图，所以取第0个元素

print("\n====== 第二步：查看数据集的基本信息 ======")
print(f"包含的节点数量 (用户数): {data.num_nodes}")
print(f"包含的边数量 (关注/好友关系数): {data.num_edges}")
print(f"每个节点的特征维度: {data.num_features}")
print(f"节点的类别总数: {dataset.num_classes}")

print("\n====== 第三步：转换为 NetworkX 格式（为后续IC传播模型做准备） ======")
# 转化为无向图
G = to_networkx(data, to_undirected=True)
# 清理掉没有朋友的孤立节点（保证传播的连贯性）
G.remove_nodes_from(list(nx.isolates(G)))

print(f"清洗孤立节点后，实际可用节点数: {G.number_of_nodes()}")
print(f"清洗孤立节点后，实际可用边数: {G.number_of_edges()}")

print("\n恭喜！你的环境配置完全成功，数据已就位！")