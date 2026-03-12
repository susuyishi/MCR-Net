import torch
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import to_networkx
import networkx as nx
import ndlib.models.epidemics as ep
import ndlib.models.ModelConfig as mc
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm
import os


# ==========================================
# 1. 定义工作函数（必须写在最外面，Windows多进程才安全）
# ==========================================
def simulate_single_node(args):
    """
    计算单个节点在 IC 模型下的平均感染人数
    """
    node, G, num_simulations, fraction_infected = args
    total_infected = 0

    # 蒙特卡洛模拟：对同一个节点跑多次，取平均值
    for _ in range(num_simulations):
        model = ep.IndependentCascadesModel(G)
        config = mc.Configuration()
        # 设置每条边的传播概率 (比如 0.1 表示 10% 的概率感染邻居)
        config.add_model_parameter('fraction_infected', fraction_infected)
        # 将当前节点设为唯一的初始感染源（种子）
        config.add_model_initial_configuration("Infected", [node])
        model.set_initial_status(config)

        # 运行模拟，最多迭代 200 轮（通常几十轮就传播结束了）
        iterations = model.iteration_bunch(200)

        # 统计本次模拟中，所有变为 1 (Infected) 的节点数量
        run_infected = 0
        for it in iterations:
            for n, s in it['status'].items():
                if s == 1:
                    run_infected += 1
        total_infected += run_infected

    avg_infected = total_infected / num_simulations
    return node, avg_infected


# ==========================================
# 2. 主程序入口
# ==========================================
if __name__ == '__main__':
    # 自动获取你电脑的 CPU 核心数
    num_cores = multiprocessing.cpu_count()
    # 留出 2 个核心给操作系统和 PyCharm，防止电脑卡死  max(1, num_cores - 2)
    max_workers = 8 if num_cores >= 10 else max(1, num_cores - 2)

    print("====== 第一步：准备 Cora 图数据 ======")
    dataset = Planetoid(root='./data/Cora', name='Cora')
    data = dataset[0]
    G = to_networkx(data, to_undirected=True)
    G.remove_nodes_from(list(nx.isolates(G)))  # 清理孤立节点

    nodes_list = list(G.nodes())
    print(f"图加载完毕，实际参与仿真的节点数: {len(nodes_list)}")
    print(f"你的 CPU 总核心数为: {num_cores}，本次启用核心数: {max_workers}")

    # ================= 核心参数设置 =================
    num_simulations = 50  # 模拟次数：对每个节点模拟50次取平均（兼顾速度和准确性）
    fraction_infected = 0.1  # 传播概率：10%
    # ================================================

    influence_scores = {}

    # 将任务打包 (2700多个节点，就是2700多个任务)
    tasks = [(node, G, num_simulations, fraction_infected) for node in nodes_list]

    print("\n====== 第二步：开启多进程并发计算，进度条启动！ ======")
    # 开启多进程池
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        futures = {executor.submit(simulate_single_node, task): task[0] for task in tasks}

        # as_completed 会在某个进程计算完一个节点后立即返回结果，配合 tqdm 显示进度
        for future in tqdm(as_completed(futures), total=len(tasks), desc="IC 模型仿真进度"):
            try:
                node, score = future.result()
                influence_scores[node] = score
            except Exception as e:
                print(f"节点仿真出错: {e}")

    print("\n====== 第三步：保存 Ground Truth 标签 ======")
    save_path = '../data/cora_ic_labels.pt'
    os.makedirs('../data', exist_ok=True)
    # 将包含所有节点影响力的字典保存为 PyTorch 格式
    torch.save(influence_scores, save_path)

    print(f"大功告成！标签已成功保存至: {save_path}")

    # 顺便展示一下排名前 5 的“超级大V”节点
    sorted_nodes = sorted(influence_scores.items(), key=lambda x: x[1], reverse=True)
    print("\n[预览] 影响力排名前 5 的节点及其平均感染人数:")
    for node, score in sorted_nodes[:5]:
        print(f"节点 ID: {node}, 平均可感染人数: {score:.2f}")