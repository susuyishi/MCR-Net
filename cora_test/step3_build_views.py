import torch
from torch_geometric.datasets import Planetoid
import torch_geometric.transforms as T
import os

print("====== 第一步：加载原始图数据（结构视图） ======")
# 加载咱们的老熟人 Cora
dataset = Planetoid(root='./data/Cora', name='Cora')
data = dataset[0]
print(f"原始节点数: {data.num_nodes}")
print(f"原始边数 (结构视图): {data.edge_index.shape[1]}")

print("\n====== 第二步：计算 PPR 扩散矩阵（构建扩散视图） ======")
print("正在通过底层 C++ 模块计算个性化 PageRank 扩散...")

# 初始化 GDC (Graph Diffusion Convolution) 转换器
# 这是你开题报告里 "3.1 扩散视图" 和 "4.1 稀疏化策略" 的完美代码实现
gdc = T.GDC(
    self_loop_weight=1,
    normalization_in='sym',
    normalization_out='col',
    diffusion_kwargs=dict(method='ppr', alpha=0.15), # alpha=0.15 是学术界公认的 PPR 黄金传送概率
    sparsification_kwargs=dict(method='topk', k=64, dim=0), # 【核心操作】Top-k 稀疏化：每个节点只保留对它影响力最大的前 64 个远处节点
    exact=True
)

# 传入原始数据，生成带有扩散连边的新数据对象
diffused_data = gdc(data.clone())

print(f"扩散计算完成！")
print(f"扩散后保留的核心边数 (扩散视图): {diffused_data.edge_index.shape[1]}")

print("\n====== 第三步：保存双视图数据 ======")
save_path = '../data/cora_diffused.pt'
os.makedirs('../data', exist_ok=True)
# 将扩散后的图结构保存到本地
torch.save(diffused_data, save_path)

print(f"大功告成！扩散视图已成功保存至: {save_path}")
print("你可以注意到，扩散视图的边数比结构视图多了很多，这说明模型现在有了'千里眼'！")