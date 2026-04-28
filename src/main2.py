import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
import time
import os
from data_loader import load_unsw_nb15, split_data_for_clients
from models import create_model
from spectral_clustering import spectral_cluster_with_S
from cka_similarity import compute_cka_matrix
from utils import evaluate_model, print_cluster_distribution, fedavg_aggregate


def local_train_optimized(model, train_loader, criterion, optimizer, epochs, device):
    """
    优化的本地训练函数 - 保守但有效的改进
    """
    model.train()
    total_loss = 0
    total_batches = 0

    for epoch in range(epochs):
        epoch_loss = 0
        batch_count = 0

        for X_batch, y_batch in train_loader:
            # 跳过单样本批次避免BatchNorm问题
            if X_batch.size(0) <= 1:
                continue

            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs.squeeze(), y_batch.float())
            loss.backward()

            # 温和的梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)

            optimizer.step()

            epoch_loss += loss.item()
            batch_count += 1

        total_loss += epoch_loss
        total_batches += batch_count

    avg_loss = total_loss / max(total_batches, 1)
    return avg_loss


def get_adaptive_lr(base_lr, round_num, total_rounds):
    """
    自适应学习率策略 - 温和的衰减
    """
    if round_num < total_rounds * 0.6:  # 前60%保持原学习率
        return base_lr
    elif round_num < total_rounds * 0.8:  # 60-80%轻微衰减
        return base_lr * 0.8
    else:  # 后20%进一步衰减
        return base_lr * 0.6


def run_clustered_federated_learning(
        train_path,
        test_path,
        num_clients=20,  # 🔥 适中的客户端数量
        num_rounds=60,  # 🔥 增加训练轮数确保收敛
        local_epochs=4,  # 🔥 减少本地轮数防止过拟合
        batch_size=64,  # 🔥 增大批次大小
        lr=0.001,  # 🔥 回到稳定的学习率
        hidden=(256, 128),  # 🔥 经典网络结构
        k_max=3,  # 🔥 固定3个簇避免过度分割
        knn_k=8,  # 🔥 增强连接性
        recluster_every=12,  # 🔥 降低重聚类频率
        alpha=0.2,  # 🔥 大幅降低数据异构性
        device='cpu',
        seed=42
):
    """
    完整的性能优化版本 - 平衡效果与稳定性
    """
    # 设置随机种子
    torch.manual_seed(seed)
    np.random.seed(seed)

    print("=" * 80)
    print("🚀 完整性能优化版 - CKA聚类联邦学习系统".center(80))
    print("=" * 80)
    print(f"配置: {num_clients}客户端, {num_rounds}轮次, alpha={alpha}")
    print(f"网络: {hidden}, 学习率: {lr}, 簇数: ≤{k_max}")

    # 1. 加载数据
    print("\n[步骤 1] 加载 UNSW-NB15 数据集...")
    (X_train, y_train), (X_test, y_test), feature_dim = load_unsw_nb15(
        train_path, test_path, task='binary'
    )

    # 2. 分割数据给客户端
    print(f"\n[步骤 2] 数据分割 ({num_clients} 客户端, Dirichlet alpha={alpha})...")
    clients_data = split_data_for_clients(X_train, y_train, num_clients, alpha=alpha, seed=seed)

    # 打印数据分布统计
    total_samples = sum(client['num_samples'] for client in clients_data)
    total_normal = sum(np.sum(client['y'] == 0) for client in clients_data)
    total_attack = sum(np.sum(client['y'] == 1) for client in clients_data)

    print(f"  总样本: {total_samples}")
    print(f"  标签分布: Normal={total_normal}, Attack={total_attack}")
    print(f"  攻击比例: {total_attack / total_samples:.1%}")

    # 3. 准备服务器公共数据集
    print("\n[步骤 3] 准备服务器公共数据集...")
    num_public_samples = min(1024, len(X_train))
    public_idx = np.random.choice(len(X_train), num_public_samples, replace=False)
    X_server_public = torch.from_numpy(X_train[public_idx]).float()
    server_public_loader = DataLoader(
        TensorDataset(X_server_public),
        batch_size=256,
        shuffle=False
    )
    print(f"  公共数据集: {num_public_samples} 样本")

    # 4. 初始化客户端数据加载器
    print("\n[步骤 4] 初始化数据加载器...")
    client_loaders = []
    for ci in range(num_clients):
        client_X = torch.from_numpy(clients_data[ci]['X']).float()
        client_y = torch.from_numpy(clients_data[ci]['y']).float()

        # 🔥 关键优化：确保批次大小合适
        effective_batch_size = min(batch_size, max(8, len(client_X) // 4))

        client_loader = DataLoader(
            TensorDataset(client_X, client_y),
            batch_size=effective_batch_size,
            shuffle=True,
            drop_last=True  # 丢弃不完整批次
        )
        client_loaders.append(client_loader)

        if ci < 3:  # 打印前3个客户端信息
            print(f"  客户端 {ci}: {len(client_X)} 样本, 批次大小: {effective_batch_size}")

    # 5. 初始化模型和簇
    print("\n[步骤 5] 初始化模型...")
    client_labels = np.zeros(num_clients, dtype=int)
    cluster_models = {0: create_model(feature_dim, hidden, n_classes=1).to(device)}

    print(f"  特征维度: {feature_dim}")
    print(f"  隐藏层: {hidden}")
    print(f"  初始簇数: 1")

    # 6. 准备测试集
    X_test_tensor = torch.from_numpy(X_test).float()
    y_test_tensor = torch.from_numpy(y_test).float()
    test_loader = DataLoader(
        TensorDataset(X_test_tensor, y_test_tensor),
        batch_size=512,
        shuffle=False
    )

    # 7. 训练循环
    print("\n[步骤 6] 开始联邦学习训练...")
    print("=" * 80)

    # 🔥 使用标准BCELoss，避免复杂的加权
    criterion = nn.BCEWithLogitsLoss()
    criterion = criterion.to(device)

    total_training_start_time = time.time()
    best_f1 = 0
    patience_counter = 0
    patience = 8  # 早停耐心值

    for round_idx in range(num_rounds):
        round_start_time = time.time()

        print(f"\n{'=' * 60}")
        print(f"轮次 {round_idx + 1}/{num_rounds}".center(60))
        print(f"{'=' * 60}")

        # 🔥 自适应学习率
        current_lr = get_adaptive_lr(lr, round_idx, num_rounds)
        if round_idx > 0 and round_idx % 15 == 0:
            print(f"[学习率更新] 当前学习率: {current_lr:.6f}")

        # 7.1 本地训练
        print(f"[本地训练] 开始训练 ({local_epochs} epochs)...")

        client_models_this_round = []
        round_losses = []

        for ci in range(num_clients):
            cluster_id = int(client_labels[ci])
            global_model = cluster_models[cluster_id]

            # 创建本地模型
            local_model = create_model(feature_dim, hidden, n_classes=1).to(device)
            local_model.load_state_dict(global_model.state_dict())

            # 🔥 使用自适应学习率的优化器
            optimizer = optim.Adam(
                local_model.parameters(),
                lr=current_lr,
                weight_decay=1e-5,
                eps=1e-8
            )

            # 优化的本地训练
            avg_loss = local_train_optimized(
                local_model,
                client_loaders[ci],
                criterion,
                optimizer,
                local_epochs,
                device
            )

            client_models_this_round.append(local_model)
            round_losses.append(avg_loss)

        avg_round_loss = np.mean(round_losses)
        print(f"  平均训练损失: {avg_round_loss:.4f}")

        # 7.2 簇内聚合
        print("[簇内聚合] FedAvg聚合...")
        unique_clusters = np.unique(client_labels)

        for cluster_id in unique_clusters:
            cluster_client_ids = np.where(client_labels == cluster_id)[0]
            cluster_client_models = [client_models_this_round[ci] for ci in cluster_client_ids]
            cluster_weights = [clients_data[ci]['num_samples'] for ci in cluster_client_ids]

            # FedAvg 聚合
            aggregated_state = fedavg_aggregate(cluster_client_models, cluster_weights)
            cluster_models[cluster_id].load_state_dict(aggregated_state)

        print(f"  完成 {len(unique_clusters)} 个簇的聚合")

        # 7.3 重聚类
        if (round_idx + 1) % recluster_every == 0 and round_idx > 0:
            print(f"\n[重聚类] 第 {round_idx + 1} 轮重聚类...")

            # 计算CKA相似度矩阵
            S_matrix = compute_cka_matrix(
                client_models_this_round,
                server_public_loader,
                device
            )

            # 谱聚类
            labels_new, k_best, gap = spectral_cluster_with_S(
                S_matrix,
                k_max=k_max,
                knn_k=knn_k,
                mutual=False,
                seed=seed
            )

            labels_old = client_labels.copy()
            client_labels = labels_new

            print(f"  簇数变化: {len(np.unique(labels_old))} → {len(np.unique(client_labels))}")

            # 为新簇初始化模型
            for new_cluster_id in np.unique(client_labels):
                if new_cluster_id not in cluster_models:
                    first_client = np.where(client_labels == new_cluster_id)[0][0]
                    cluster_models[new_cluster_id] = create_model(
                        feature_dim, hidden, n_classes=1
                    ).to(device)
                    cluster_models[new_cluster_id].load_state_dict(
                        client_models_this_round[first_client].state_dict()
                    )

            print_cluster_distribution(client_labels, clients_data)

        # 7.4 评估和早停
        if (round_idx + 1) % 6 == 0 or round_idx == num_rounds - 1:
            print(f"\n[评估] 第 {round_idx + 1} 轮性能评估...")

            current_round_metrics = {}
            total_f1_weighted = 0
            total_weight = 0

            for cluster_id in np.unique(client_labels):
                model = cluster_models[cluster_id]
                metrics = evaluate_model(model, test_loader, criterion, device)
                current_round_metrics[cluster_id] = metrics

                # 计算权重
                cluster_clients = np.sum(client_labels == cluster_id)
                weight = sum(clients_data[ci]['num_samples'] for ci in range(num_clients)
                             if client_labels[ci] == cluster_id) / sum(client['num_samples'] for client in clients_data)

                total_f1_weighted += metrics['f1_score'] * weight
                total_weight += weight

                print(f"  簇 {cluster_id} ({cluster_clients} 客户端):")
                print(f"    Acc={metrics['accuracy']:.4f}, F1={metrics['f1_score']:.4f}, "
                      f"Precision={metrics['precision']:.4f}, Recall={metrics['recall']:.4f}, FPR={metrics['fpr']:.4f}")

            # 🔥 早停逻辑
            current_f1 = total_f1_weighted / total_weight if total_weight > 0 else 0
            print(f"  🎯 加权平均F1: {current_f1:.4f}")

            if current_f1 > best_f1:
                best_f1 = current_f1
                patience_counter = 0
                print(f"  ✨ 新的最佳F1: {best_f1:.4f}")
            else:
                patience_counter += 1
                print(f"  📊 连续 {patience_counter} 次评估无改进")

                if patience_counter >= patience:
                    print(f"  🛑 触发早停 (最佳F1: {best_f1:.4f})")
                    break

        round_end_time = time.time()
        round_duration = round_end_time - round_start_time
        print(f"  ⏱️  本轮用时: {round_duration:.1f}秒")

    # 最终评估
    total_training_end_time = time.time()
    total_duration = total_training_end_time - total_training_start_time

    print("\n" + "=" * 80)
    print("🎉 完整优化版训练完成！".center(80))
    print(f"总耗时: {total_duration:.1f}秒 ({total_duration / 60:.1f}分钟)")
    print(f"最佳F1分数: {best_f1:.4f}")
    print("=" * 80)

    # 最终性能评估
    print("\n[最终评估] 各簇详细性能:")
    final_cluster_metrics = {}

    for cluster_id in np.unique(client_labels):
        model = cluster_models[cluster_id]
        metrics = evaluate_model(model, test_loader, criterion, device)
        final_cluster_metrics[cluster_id] = metrics

        cluster_clients = np.sum(client_labels == cluster_id)
        print(f"  簇 {cluster_id} ({cluster_clients} 客户端):")
        print(f"    Loss={metrics['loss']:.4f}, Acc={metrics['accuracy']:.4f}, "
              f"Precision={metrics['precision']:.4f}, Recall={metrics['recall']:.4f}, "
              f"F1={metrics['f1_score']:.4f}, FPR={metrics['fpr']:.4f}")

    # 最终簇分布
    print_cluster_distribution(client_labels, clients_data)
    overall_metrics = calculate_overall_metrics(client_labels, clients_data, final_cluster_metrics)

    return cluster_models, client_labels


def calculate_overall_metrics(client_labels, clients_data, final_cluster_metrics):
    """
    计算整个系统的总体加权平均指标。
    """
    total_samples = sum(c['num_samples'] for c in clients_data)
    if total_samples == 0:
        return {'accuracy': 0, 'precision': 0, 'recall': 0, 'f1_score': 0, 'fpr': 0}

    overall_metrics = {
        'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0,
        'f1_score': 0.0, 'fpr': 0.0, 'loss': 0.0
    }

    print("\n" + "=" * 80)
    print("最终总体性能指标 (加权平均)".center(80))
    print("=" * 80)

    for cluster_id, metrics in final_cluster_metrics.items():
        cluster_client_ids = np.where(client_labels == cluster_id)[0]
        cluster_samples = sum(clients_data[cid]['num_samples'] for cid in cluster_client_ids)

        weight = cluster_samples / total_samples

        print(f"簇 {cluster_id} (权重: {weight:.2f}):")
        for key, value in metrics.items():
            overall_metrics[key] += value * weight
            print(f"  - {key.capitalize()}: {value:.4f}")

    print("\n" + "-" * 80)
    print("总体加权平均结果:".center(80))
    print("-" * 80)
    for key, value in overall_metrics.items():
        print(f"  - {key.capitalize()}: {value:.4f}")
    print("=" * 80)

    return overall_metrics


if __name__ == '__main__':
    # 配置参数
    TRAIN_PATH = '../data/unsw/UNSW_NB15_training-set.csv'  # 修改为你的路径
    TEST_PATH = '../data/unsw/UNSW_NB15_testing-set.csv'  # 修改为你的路径

    # 检查数据文件是否存在
    if not os.path.exists(TRAIN_PATH):
        print(f"错误: 找不到训练集文件 {TRAIN_PATH}")
        print("请下载 UNSW-NB15 数据集并修改路径")
        exit(1)

    if not os.path.exists(TEST_PATH):
        print(f"错误: 找不到测试集文件 {TEST_PATH}")
        print("请下载 UNSW-NB15 数据集并修改路径")
        exit(1)

    # 运行实验
    cluster_models, final_labels = run_clustered_federated_learning(
        train_path=TRAIN_PATH,
        test_path=TEST_PATH,
        num_clients=30,  # 客户端数量
        num_rounds=50,  # 联邦学习轮数
        local_epochs=4,  # 本地训练轮数
        batch_size=32,  # 批次大小
        lr=0.0005,  # 学习率
        hidden=(384, 256),  # 隐藏层维度
        k_max=6,  # 最大簇数
        knn_k=6,  # KNN 邻居数
        recluster_every=10,  # 每 5 轮重聚类一次
        alpha=0.5,  # Dirichlet 参数（控制非IID程度）
        device='cuda' if torch.cuda.is_available() else 'cpu',
        seed=42
    )



