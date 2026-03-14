import torch
from torch_geometric.datasets import Planetoid
import networkx as nx
from torch_geometric.utils import to_networkx


dataset = Planetoid(root='./data/Cora', name='Cora')
data = dataset[0]

print(f"包含的节点数量 (用户数): {data.num_nodes}")
print(f"包含的边数量 (关注/好友关系数): {data.num_edges}")
print(f"每个节点的特征维度: {data.num_features}")
print(f"节点的类别总数: {dataset.num_classes}")

# 转化为无向图
G = to_networkx(data, to_undirected=True)
# 清理掉没有朋友的孤立节点
G.remove_nodes_from(list(nx.isolates(G)))

print(f"清洗孤立节点后，实际可用节点数: {G.number_of_nodes()}")
print(f"清洗孤立节点后，实际可用边数: {G.number_of_edges()}")
