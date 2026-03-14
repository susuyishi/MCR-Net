# train.py
import glob
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import os
from torch_geometric.datasets import Planetoid, Twitch
from models import BasicGCN, BasicGAT, MCRNet, info_nce_loss
from config import Config


def get_masks(num_nodes, train_ratio=0.6, seed=42):
    """固定随机种子，生成 60% 训练集和 40% 测试集的掩码"""
    torch.manual_seed(seed)
    indices = torch.randperm(num_nodes)
    train_size = int(num_nodes * train_ratio)

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)

    train_mask[indices[:train_size]] = True
    test_mask[indices[train_size:]] = True
    return train_mask, test_mask

def load_training_data():
    if Config.DATASET_NAME == 'Facebook':
        from data_builder import load_facebook_with_features
        raw_dir = r"D:\MCR_Net_Project\data\Facebook\ego-facebook\raw\facebook"
        data = load_facebook_with_features(raw_dir).to(Config.DEVICE)
    elif Config.DATASET_NAME == 'Cora':
        dataset = Planetoid(root=f'{Config.DATA_DIR}/Cora', name='Cora')
        data = dataset[0].to(Config.DEVICE)
    elif Config.DATASET_NAME == 'Amazon':
        from torch_geometric.datasets import Amazon
        dataset = Amazon(root=f'{Config.DATA_DIR}/Amazon', name='Computers')
        data = dataset[0].to(Config.DEVICE)
    else:
        raise ValueError("不支持的数据集")

    diffused_data = torch.load(f'{Config.DATA_DIR}/{Config.DATASET_NAME}_diffused.pt', weights_only=False).to(
        Config.DEVICE)

    ic_labels_dict = torch.load(f'{Config.DATA_DIR}/{Config.DATASET_NAME}_ic_labels.pt', weights_only=False)
    y_true = torch.zeros(data.num_nodes, 1).to(Config.DEVICE)
    for i in range(data.num_nodes):
        y_true[i] = ic_labels_dict.get(i, 0.0)

    # Min-Max 归一化：将影响力映射到 0~1 区间
    y_min = y_true.min()
    y_max = y_true.max()
    y_true = (y_true - y_min) / (y_max - y_min + 1e-8)

    print(f"数据加载完毕 -> 节点数: {data.num_nodes}, 边数: {data.edge_index.shape[1]}")
    return data, diffused_data, y_true


if __name__ == '__main__':
    data, diffused_data, y_true = load_training_data()

    criterion = nn.MSELoss()
    # criterion = nn.SmoothL1Loss()

    os.makedirs('./checkpoints', exist_ok=True)

    # === 获取全局统一的训练/测试掩码 ===
    train_mask, test_mask = get_masks(data.num_nodes, train_ratio=0.6)
    train_mask = train_mask.to(Config.DEVICE)
    test_mask = test_mask.to(Config.DEVICE)  # 测试掩码也放进GPU备用

    # ================= 控制台 =================
    # 设为 True 则进行训练，设为 False 则跳过
    TRAIN_GCN = False
    TRAIN_GAT = False
    TRAIN_MCRNET = True
    # ==============================================

    # 打印频率控制
    PRINT_FREQ = 20

    if TRAIN_GCN:
        print(f"\n====== 正在训练 GCN ({Config.DATASET_NAME} | 版本: {Config.RUN_VERSION}) ======")
        gcn = BasicGCN(data.num_features, Config.HIDDEN_DIM).to(Config.DEVICE)
        opt_gcn = torch.optim.Adam(gcn.parameters(), lr=Config.LR, weight_decay=Config.WEIGHT_DECAY)

        start_epoch_gcn = 0
        if Config.RESUME_GCN_PATH and os.path.exists(Config.RESUME_GCN_PATH):
            print(f"--> 正在加载 GCN 历史模型: {Config.RESUME_GCN_PATH}")
            checkpoint = torch.load(Config.RESUME_GCN_PATH, weights_only=False, map_location=Config.DEVICE)
            gcn.load_state_dict(checkpoint['model_state_dict'])
            print("--> GCN 历史模型加载完毕！")

        best_loss = float('inf')
        save_name_gcn = f'gcn_{Config.DATASET_NAME}_{Config.RUN_VERSION}.pth'

        for epoch in range(start_epoch_gcn, Config.EPOCHS):
            gcn.train()
            opt_gcn.zero_grad()
            out = gcn(data.x, data.edge_index)
            loss = criterion(out[train_mask], y_true[train_mask])
            loss.backward()
            opt_gcn.step()

            if (epoch + 1) % PRINT_FREQ == 0 or epoch == 0:
                print(f"GCN | Epoch [{epoch + 1}/{Config.EPOCHS}] | MSE Loss: {loss.item():.4f}")

            if loss.item() < best_loss:
                best_loss = loss.item()
                torch.save({
                    'model_state_dict': gcn.state_dict(),
                    'optimizer_state_dict': opt_gcn.state_dict(),
                    'loss': best_loss,
                    'config_version': Config.RUN_VERSION
                }, f'./checkpoints/{save_name_gcn}')
        print(f"GCN 训练完成！模型已封存为: {save_name_gcn}，最低 Loss: {best_loss:.4f}")

    if TRAIN_GAT:
        print(f"\n====== 正在训练 GAT ({Config.DATASET_NAME} | 版本: {Config.RUN_VERSION}) ======")
        gat = BasicGAT(data.num_features, Config.HIDDEN_DIM).to(Config.DEVICE)
        opt_gat = torch.optim.Adam(gat.parameters(), lr=Config.LR, weight_decay=Config.WEIGHT_DECAY)

        start_epoch_gat = 0
        if Config.RESUME_GAT_PATH and os.path.exists(Config.RESUME_GAT_PATH):
            print(f"--> 正在加载 GAT 历史模型: {Config.RESUME_GAT_PATH}")
            checkpoint = torch.load(Config.RESUME_GAT_PATH, weights_only=False, map_location=Config.DEVICE)
            gat.load_state_dict(checkpoint['model_state_dict'])
            print("--> GAT 历史记忆加载完毕！")

        best_loss = float('inf')
        save_name_gat = f'gat_{Config.DATASET_NAME}_{Config.RUN_VERSION}.pth'

        for epoch in range(start_epoch_gat, Config.EPOCHS):
            gat.train()
            opt_gat.zero_grad()
            out = gat(data.x, data.edge_index)
            loss = criterion(out[train_mask], y_true[train_mask])
            loss.backward()
            opt_gat.step()

            if (epoch + 1) % PRINT_FREQ == 0 or epoch == 0:
                print(f"GAT | Epoch [{epoch + 1}/{Config.EPOCHS}] | MSE Loss: {loss.item():.4f}")

            if loss.item() < best_loss:
                best_loss = loss.item()
                torch.save({
                    'model_state_dict': gat.state_dict(),
                    'optimizer_state_dict': opt_gat.state_dict(),
                    'loss': best_loss,
                    'config_version': Config.RUN_VERSION
                }, f'./checkpoints/{save_name_gat}')
        print(f"GAT 训练完成！模型已封存为: {save_name_gat}，最低 Loss: {best_loss:.4f}")

    if TRAIN_MCRNET:
        print(f"\n====== 正在训练 MCR-Net ({Config.DATASET_NAME} | 版本: {Config.RUN_VERSION}) ======")
        mcr = MCRNet(data.num_features, Config.HIDDEN_DIM, Config.PROJ_DIM, Config.USE_DIFFUSION).to(Config.DEVICE)
        opt_mcr = torch.optim.Adam(mcr.parameters(), lr=Config.LR, weight_decay=Config.WEIGHT_DECAY)

        history_total_loss = []
        history_reg_loss = []
        # === 核心逻辑：断点续训 (Resume) ===
        start_epoch = 0
        if Config.RESUME_MCRNET_PATH and os.path.exists(Config.RESUME_MCRNET_PATH):
            print(f"--> 正在加载MCR-Net历史模型: {Config.RESUME_MCRNET_PATH}")
            checkpoint = torch.load(Config.RESUME_MCRNET_PATH, weights_only=False, map_location=Config.DEVICE)
            mcr.load_state_dict(checkpoint['model_state_dict'])
            # 优化器的动量状态恢复
            # opt_mcr.load_state_dict(checkpoint['optimizer_state_dict'])
            print("--> 历史记忆加载完毕，开始继续深造！")

        best_loss = float('inf')
        save_name_mcrnet = f'mcrnet_{Config.DATASET_NAME}_{Config.RUN_VERSION}.pth'

        for epoch in range(start_epoch, Config.EPOCHS):
            mcr.train()
            opt_mcr.zero_grad()

            # 前向传播：传入原始拓扑图和扩散视图
            scores, proj_topo, proj_diff = mcr(data.x, data.edge_index, diffused_data.edge_index)

            # 1. 评分回归损失 (监督信号，基于 IC 标签)
            loss_score = criterion(scores[train_mask], y_true[train_mask])
            # 2. 对比损失 (自监督信号)
            loss_con = torch.tensor(0.0).to(Config.DEVICE)
            if Config.USE_CONTRASTIVE and Config.USE_DIFFUSION:
                # 对比学习利用全图所有节点，自监督学习
                loss_con = info_nce_loss(proj_topo, proj_diff)

            # 总损失
            loss = Config.LAMBDA_CON * loss_con + Config.LAMBDA_SCORE * loss_score
            loss.backward()
            opt_mcr.step()

            history_total_loss.append(loss.item())
            history_reg_loss.append(loss_score.item())

            if (epoch + 1) % PRINT_FREQ == 0 or epoch == 0:
                print(
                    f"MCR-Net | Epoch [{epoch + 1}/{Config.EPOCHS}] | Total: {loss.item():.4f} | Reg: {loss_score.item():.4f} | Con: {loss_con.item():.4f}")

            if loss.item() < best_loss:
                best_loss = loss.item()
                # 保存权重与超参数
                torch.save({
                    'model_state_dict': mcr.state_dict(),
                    'optimizer_state_dict': opt_mcr.state_dict(),
                    'loss': best_loss,
                    'config_version': Config.RUN_VERSION
                }, f'./checkpoints/{save_name_mcrnet}')

        print(f"MCR-Net 训练完成！模型已封存为: {save_name_mcrnet}，最低 Loss: {best_loss:.4f}")

        plt.figure(figsize=(10, 6))
        plt.plot(range(Config.EPOCHS), history_total_loss, label='Total Loss', color='red', linewidth=2)
        plt.plot(range(Config.EPOCHS), history_reg_loss, label='Regression Loss (MSE)', color='blue', linestyle='--')

        plt.title(f'MCR-Net Training Loss Curve ({Config.DATASET_NAME})', fontsize=14)
        plt.xlabel('Epochs', fontsize=12)
        plt.ylabel('Loss Value', fontsize=12)
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.legend(fontsize=12)

        # 自动将图片保存到项目目录下
        plot_name = f'loss_curve_mcrnet_{Config.RUN_VERSION}.png'
        plt.savefig(plot_name, dpi=300, bbox_inches='tight')
        print(f"--> 训练曲线已保存为: {plot_name}")
        # plt.show()