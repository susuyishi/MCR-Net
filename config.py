# config.py
import torch
import multiprocessing
import time


class Config:
    # ================= 数据集与计算资源 =================
    # 可选 'Cora' , 'Amazon' , 'Facebook' , 'FacebookPagePage'
    DATASET_NAME = 'Amazon'
    DATA_DIR = './data'

    # 自动获取并保留核心真
    MAX_WORKERS = min(16, multiprocessing.cpu_count() - 16)
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ================= IC 仿真与 PPR 扩散设置 =================
    NUM_SIMULATIONS = 60  # 每个节点的蒙特卡洛模拟次数
    INFECT_PROB = 0.1  # 传播概率
    PPR_TOP_K = 64  # 扩散矩阵的稀疏化保留邻居数
    PPR_ALPHA = 0.15  # PageRank 传送概率

    # ================= 神经网络超参数 =================
    HIDDEN_DIM = 256
    PROJ_DIM = 128
    EPOCHS = 200
    LR = 0.005
    WEIGHT_DECAY = 5e-4

    # Loss 权重分配
    LAMBDA_CON = 0.5  # 对比学习的权重
    LAMBDA_SCORE = 1.0  # 排序打分的权重

    # ================= 消融实验开关 =================
    USE_DIFFUSION = True  # 设为 False 则去掉扩散视图 (测试 MCR-Net w/o Diff)
    USE_CONTRASTIVE = True  # 设为 False 则去掉对比学习 (测试 MCR-Net w/o Con)

    # ================= 模型版本与文件控制 (Version Control) =================
    # 时间戳版本号，防止覆盖历史优秀模型
    # v1.2
    RUN_VERSION = "v1.2_" + time.strftime("%Y%m%d_%H%M")


    # ================= 6. 断点续训与评估路径设置 =================
    # 在选定的模型的基础上继续训练。为空则重新训练。
    # 示例: RESUME_MCRNET_PATH = './checkpoints/best_mcrnet_Cora_v20260308_1530.pth'
    RESUME_GCN_PATH = ''
    RESUME_GAT_PATH = ''
    RESUME_MCRNET_PATH = ''

    # 选定的模型路径，用于评测阶段加载。
    EVAL_MCRNET_PATH = './checkpoints/mcrnet_Amazon_v1.2_20260315_0219.pth'
    EVAL_GCN_PATH = './checkpoints/gcn_Amazon_v1.2_20260315_0038.pth'
    EVAL_GAT_PATH = './checkpoints/gat_Amazon_v1.2_20260315_0038.pth'