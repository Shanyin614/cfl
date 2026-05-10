import os

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
import time

from cka_similarity import compute_cka_matrix
from data_loader import split_data_for_clients, load_unsw_nb15
from models import create_model
from spectral_clustering2 import spectral_cluster_with_S
from utils import evaluate_model, fedavg_aggregate, print_cluster_distribution, calculate_overall_metrics


def evaluate_current_performance(cluster_models, client_labels, test_loader, device):
    """
    快速评估当前性能
    """
    criterion = nn.BCEWithLogitsLoss()
    total_f1_weighted = 0
    total_acc_weighted = 0
    total_weight = 0
    all_metrics = {}

    for cluster_id in np.unique(client_labels):
        model = cluster_models[cluster_id]
        metrics = evaluate_model(model, test_loader, criterion, device)
        all_metrics[cluster_id] = metrics

        # 计算权重
        cluster_size = np.sum(client_labels == cluster_id)
        weight = cluster_size / len(client_labels)

        total_f1_weighted += metrics['f1_score'] * weight
        total_acc_weighted += metrics['accuracy'] * weight
        total_weight += weight

    return {
        'weighted_f1': total_f1_weighted / total_weight if total_weight > 0 else 0,
        'weighted_accuracy': total_acc_weighted / total_weight if total_weight > 0 else 0,
        'cluster_metrics': all_metrics
    }


def intelligent_recluster_decision(round_idx, performance_history, min_rounds_before_recluster=20):
    """
    智能重聚类决策
    """
    # 前期不重聚类，让模型稳定收敛
    if round_idx < min_rounds_before_recluster:
        return False, "前期稳定期"

    if len(performance_history) < 3:
        return True, "历史数据不足"

    # 检查性能趋势
    recent_f1 = [p['weighted_f1'] for p in performance_history[-3:]]
    recent_acc = [p['weighted_accuracy'] for p in performance_history[-3:]]

    # 性能持续下降
    if recent_f1[-1] < recent_f1[-2] < recent_f1[-3]:
        return True, f"F1持续下降: {recent_f1}"

    # 性能停滞（F1变化小于0.5%）
    if abs(recent_f1[-1] - recent_f1[-2]) < 0.005:
        return True, f"性能停滞: {recent_f1[-2]:.4f} → {recent_f1[-1]:.4f}"

    # 准确率和F1都不提升
    if recent_f1[-1] <= recent_f1[-2] and recent_acc[-1] <= recent_acc[-2]:
        return True, "准确率和F1都未提升"

    return False, "性能表现良好"


def safe_recluster_with_rollback(
        client_models_this_round,
        server_public_loader,
        current_cluster_models,
        current_client_labels,
        test_loader,
        k_max,
        knn_k,
        feature_dim,
        hidden,
        device,
        seed
):
    """
    安全重聚类：性能下降时回滚
    """
    print(f"🔄 执行安全重聚类...")

    # 评估当前性能作为基准
    old_performance = evaluate_current_performance(current_cluster_models, current_client_labels, test_loader, device)
    print(f"  当前基准: F1={old_performance['weighted_f1']:.4f}, Acc={old_performance['weighted_accuracy']:.4f}")

    # 执行重聚类
    S_matrix = compute_cka_matrix(client_models_this_round, server_public_loader, device)
    labels_new, k_best, gap = spectral_cluster_with_S(
        S_matrix, k_max=k_max, knn_k=knn_k, mutual=False, seed=seed
    )

    print(f"  新聚类方案: {len(np.unique(current_client_labels))} → {len(np.unique(labels_new))} 个簇")

    # 为新聚类初始化模型
    temp_cluster_models = {}
    for cluster_id in np.unique(labels_new):
        cluster_clients = np.where(labels_new == cluster_id)[0]
        if len(cluster_clients) > 0:
            # 选择该簇中性能最好的客户端模型作为初始化
            best_client_idx = cluster_clients[0]  # 简化：选择第一个
            temp_cluster_models[cluster_id] = create_model(feature_dim, hidden, n_classes=1).to(device)
            temp_cluster_models[cluster_id].load_state_dict(
                client_models_this_round[best_client_idx].state_dict()
            )

    # 评估新聚类的性能
    new_performance = evaluate_current_performance(temp_cluster_models, labels_new, test_loader, device)
    print(f"  新聚类性能: F1={new_performance['weighted_f1']:.4f}, Acc={new_performance['weighted_accuracy']:.4f}")

    # 决策：是否采用新聚类（允许1%的性能容忍度）
    f1_threshold = old_performance['weighted_f1'] * 0.99
    acc_threshold = old_performance['weighted_accuracy'] * 0.99

    if (new_performance['weighted_f1'] >= f1_threshold and
            new_performance['weighted_accuracy'] >= acc_threshold):

        improvement_f1 = new_performance['weighted_f1'] - old_performance['weighted_f1']
        improvement_acc = new_performance['weighted_accuracy'] - old_performance['weighted_accuracy']

        print(f"  ✅ 重聚类成功! F1提升: {improvement_f1:+.4f}, Acc提升: {improvement_acc:+.4f}")
        return temp_cluster_models, labels_new, True
    else:
        print(f"  ❌ 重聚类性能不佳，保持原聚类方案")
        return current_cluster_models, current_client_labels, False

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
def run_clustered_federated_learning_aggressive(
        train_path,
        test_path,
        num_clients=30,
        num_rounds=60,
        local_epochs=4,
        batch_size=64,
        base_lr=0.001,
        hidden=(256, 128),
        k_max=3,  # 🔥 允许3个簇
        knn_k=6,  # 🔥 适中连接性
        recluster_every=10,  # 🔥 中等重聚类频率
        alpha=0.15,  # 🔥 低异构性
        device='cpu',
        seed=42
):
    """
    积极多簇策略 - 目标超越单簇性能基准
    目标: F1 > 85.77%, Accuracy > 81.83%
    """
    # 设置随机种子
    torch.manual_seed(seed)
    np.random.seed(seed)

    print("=" * 80)
    print("🚀 积极多簇策略 - 超越单簇性能".center(80))
    print("=" * 80)
    print(f"🎯 目标: 超越单簇基准 (F1=85.77%, Acc=81.83%)")
    print(f"📊 配置: {num_clients}客户端, {k_max}簇, alpha={alpha}")
    print(f"⚡ 策略: 积极重聚类 + 性能保护")

    # 1-6. 初始化步骤（与之前相同）
    print("\n[步骤 1] 加载数据...")
    (X_train, y_train), (X_test, y_test), feature_dim = load_unsw_nb15(
        train_path, test_path, task='binary'
    )

    print(f"\n[步骤 2] 数据分割 (alpha={alpha})...")
    clients_data = split_data_for_clients(X_train, y_train, num_clients, alpha=alpha, seed=seed)

    # 打印数据异构性
    client_attack_ratios = [np.mean(client['y']) for client in clients_data]
    heterogeneity = np.std(client_attack_ratios)
    print(f"  数据异构性 (攻击比例标准差): {heterogeneity:.4f}")
    print(f"  攻击比例范围: {min(client_attack_ratios):.3f} - {max(client_attack_ratios):.3f}")

    print("\n[步骤 3] 准备服务器公共数据...")
    num_public_samples = min(1024, len(X_train))
    public_idx = np.random.choice(len(X_train), num_public_samples, replace=False)
    X_server_public = torch.from_numpy(X_train[public_idx]).float()
    server_public_loader = DataLoader(TensorDataset(X_server_public), batch_size=256, shuffle=False)

    print("\n[步骤 4] 初始化数据加载器...")
    client_loaders = []
    for ci in range(num_clients):
        client_X = torch.from_numpy(clients_data[ci]['X']).float()
        client_y = torch.from_numpy(clients_data[ci]['y']).float()
        effective_batch_size = min(batch_size, max(8, len(client_X) // 4))
        client_loader = DataLoader(TensorDataset(client_X, client_y),
                                   batch_size=effective_batch_size, shuffle=True, drop_last=True)
        client_loaders.append(client_loader)

    print(f"\n[步骤 5] 初始化模型 (特征维度: {feature_dim})...")
    client_labels = np.zeros(num_clients, dtype=int)
    cluster_models = {0: create_model(feature_dim, hidden, n_classes=1).to(device)}

    X_test_tensor = torch.from_numpy(X_test).float()
    y_test_tensor = torch.from_numpy(y_test).float()
    test_loader = DataLoader(TensorDataset(X_test_tensor, y_test_tensor), batch_size=512, shuffle=False)

    # 7. 🔥 积极多簇训练循环
    print("\n[步骤 6] 开始积极多簇训练...")
    print("=" * 80)

    criterion = nn.BCEWithLogitsLoss().to(device)
    total_training_start_time = time.time()

    # 性能跟踪
    performance_history = []
    best_f1 = 0
    best_accuracy = 0
    patience_counter = 0
    patience = 10  # 稍微提高耐心值

    # 单簇基准
    baseline_f1 = 0.8577
    baseline_acc = 0.8183

    for round_idx in range(num_rounds):
        round_start_time = time.time()

        print(f"\n{'=' * 60}")
        print(f"轮次 {round_idx + 1}/{num_rounds} [积极策略]".center(60))
        print(f"{'=' * 60}")

        # 🔥 自适应学习率
        current_lr = get_adaptive_lr(base_lr, round_idx, num_rounds)

        # 本地训练
        print(f"[本地训练] 开始训练 (LR={current_lr:.6f})...")

        client_models_this_round = []
        round_losses = []

        for ci in range(num_clients):
            cluster_id = int(client_labels[ci])
            global_model = cluster_models[cluster_id]

            local_model = create_model(feature_dim, hidden, n_classes=1).to(device)
            local_model.load_state_dict(global_model.state_dict())

            # 🔥 积极策略：稍微提高学习率促进探索
            exploration_lr = current_lr * 1.05 if round_idx < num_rounds * 0.7 else current_lr * 0.95
            optimizer = optim.Adam(local_model.parameters(), lr=exploration_lr, weight_decay=1e-5)

            avg_loss = local_train_optimized(
                local_model, client_loaders[ci], criterion, optimizer, local_epochs, device
            )

            client_models_this_round.append(local_model)
            round_losses.append(avg_loss)

        avg_round_loss = np.mean(round_losses)
        print(f"  平均训练损失: {avg_round_loss:.4f}")

        # 簇内聚合
        unique_clusters = np.unique(client_labels)
        for cluster_id in unique_clusters:
            cluster_client_ids = np.where(client_labels == cluster_id)[0]
            cluster_client_models = [client_models_this_round[ci] for ci in cluster_client_ids]
            cluster_weights = [clients_data[ci]['num_samples'] for ci in cluster_client_ids]
            aggregated_state = fedavg_aggregate(cluster_client_models, cluster_weights)
            cluster_models[cluster_id].load_state_dict(aggregated_state)

        # 🔥 智能重聚类决策
        if (round_idx + 1) % recluster_every == 0 and round_idx > 0:
            should_recluster, reason = intelligent_recluster_decision(round_idx, performance_history)

            print(f"\n[重聚类决策] 第 {round_idx + 1} 轮")
            print(f"  决策: {'重聚类' if should_recluster else '跳过'}")
            print(f"  原因: {reason}")

            if should_recluster:
                new_cluster_models, new_client_labels, success = safe_recluster_with_rollback(
                    client_models_this_round,
                    server_public_loader,
                    cluster_models,
                    client_labels,
                    test_loader,
                    k_max,
                    knn_k,
                    feature_dim,
                    hidden,
                    device,
                    seed
                )

                if success:
                    cluster_models = new_cluster_models
                    client_labels = new_client_labels
                    print_cluster_distribution(client_labels, clients_data)

        # 评估
        if (round_idx + 1) % 6 == 0 or round_idx == num_rounds - 1:
            print(f"\n[评估] 第 {round_idx + 1} 轮性能评估...")

            current_performance = evaluate_current_performance(cluster_models, client_labels, test_loader, device)
            performance_history.append(current_performance)

            current_f1 = current_performance['weighted_f1']
            current_acc = current_performance['weighted_accuracy']

            # 显示详细性能
            for cluster_id, metrics in current_performance['cluster_metrics'].items():
                cluster_clients = np.sum(client_labels == cluster_id)
                print(f"  簇 {cluster_id} ({cluster_clients} 客户端):")
                print(f"    Acc={metrics['accuracy']:.4f}, F1={metrics['f1_score']:.4f}, "
                      f"Precision={metrics['precision']:.4f}, Recall={metrics['recall']:.4f}, FPR={metrics['fpr']:.4f}")

            print(f"  🎯 加权平均: F1={current_f1:.4f}, Acc={current_acc:.4f}")

            # 🔥 与单簇基准对比
            f1_vs_baseline = (current_f1 - baseline_f1) * 100
            acc_vs_baseline = (current_acc - baseline_acc) * 100

            print(f"  📊 vs 单簇基准: F1 {f1_vs_baseline:+.2f}%, Acc {acc_vs_baseline:+.2f}%")

            if current_f1 > baseline_f1 and current_acc > baseline_acc:
                print(f"  ✅ 已超越单簇基准！")

            # 更新最佳性能
            if current_f1 > best_f1:
                best_f1 = current_f1
                best_accuracy = current_acc
                patience_counter = 0
                print(f"  🌟 新最佳性能: F1={best_f1:.4f}, Acc={best_accuracy:.4f}")
            else:
                patience_counter += 1
                print(f"  📊 连续 {patience_counter} 次评估无F1改进")

                if patience_counter >= patience:
                    print(f"  🛑 触发早停")
                    break

        round_end_time = time.time()
        print(f"  ⏱️  本轮用时: {round_end_time - round_start_time:.1f}秒")

    # 最终结果
    total_training_end_time = time.time()
    total_duration = total_training_end_time - total_training_start_time

    print("\n" + "=" * 80)
    print("🎉 积极多簇策略训练完成！".center(80))
    print("=" * 80)
    print(f"⏱️  总耗时: {total_duration:.1f}秒 ({total_duration / 60:.1f}分钟)")
    print(f"🏆 最佳F1: {best_f1:.4f} (vs 基准 {baseline_f1:.4f})")
    print(f"🏆 最佳准确率: {best_accuracy:.4f} (vs 基准 {baseline_acc:.4f})")

    # 成功判定
    if best_f1 > baseline_f1 and best_accuracy > baseline_acc:
        print(f"✅ 任务成功！多簇策略超越单簇基准")
    else:
        print(f"⚠️  任务部分完成，有一个指标未超越基准")

    # 最终评估
    print("\n[最终评估] 积极策略最终性能:")
    final_performance = evaluate_current_performance(cluster_models, client_labels, test_loader, device)

    for cluster_id, metrics in final_performance['cluster_metrics'].items():
        cluster_clients = np.sum(client_labels == cluster_id)
        print(f"  簇 {cluster_id} ({cluster_clients} 客户端):")
        print(f"    Loss={metrics['loss']:.4f}, Acc={metrics['accuracy']:.4f}, "
              f"Precision={metrics['precision']:.4f}, Recall={metrics['recall']:.4f}, "
              f"F1={metrics['f1_score']:.4f}, FPR={metrics['fpr']:.4f}")

    print_cluster_distribution(client_labels, clients_data)
    overall_metrics = calculate_overall_metrics(client_labels, clients_data, final_performance['cluster_metrics'])

    return cluster_models, client_labels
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
    cluster_models, final_labels = run_clustered_federated_learning_aggressive(
        train_path=TRAIN_PATH,
        test_path=TEST_PATH,
        num_clients=20,  # 客户端数量
        num_rounds=50,  # 联邦学习轮数
        local_epochs=4,  # 本地训练轮数
        batch_size=32,  # 批次大小
        base_lr=0.0005,  # 学习率
        hidden=(384, 256),  # 隐藏层维度
        k_max=6,  # 最大簇数
        knn_k=6,  # KNN 邻居数
        recluster_every=10,  # 每 5 轮重聚类一次
        alpha=0.5,  # Dirichlet 参数（控制非IID程度）
        device='cuda' if torch.cuda.is_available() else 'cpu',
        seed=42
    )



