import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
import time
import os
import matplotlib.pyplot as plt
from data_loader import load_unsw_nb15, split_data_for_clients
from models import create_model
from spectral_clustering2 import spectral_cluster_with_S
from cka_similarity import compute_cka_matrix
from utils import evaluate_model, print_cluster_distribution, fedavg_aggregate

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def analyze_cluster_data_distribution(client_labels, clients_data):
    """
    分析每个簇的数据分布特征
    """
    cluster_stats = {}

    for cluster_id in np.unique(client_labels):
        cluster_client_indices = np.where(client_labels == cluster_id)[0]
        cluster_clients_data = [clients_data[i] for i in cluster_client_indices]

        # 统计标签分布
        normal_samples = sum(np.sum(client['y'] == 0) for client in cluster_clients_data)
        attack_samples = sum(np.sum(client['y'] == 1) for client in cluster_clients_data)
        total_samples = normal_samples + attack_samples

        # 计算不平衡比例
        if attack_samples > 0:
            imbalance_ratio = normal_samples / attack_samples
        else:
            imbalance_ratio = float('inf')

        # 计算攻击比例
        attack_ratio = attack_samples / total_samples if total_samples > 0 else 0

        cluster_stats[cluster_id] = {
            'normal_samples': normal_samples,
            'attack_samples': attack_samples,
            'total_samples': total_samples,
            'imbalance_ratio': imbalance_ratio,
            'attack_ratio': attack_ratio,
            'num_clients': len(cluster_client_indices)
        }

        print(f"簇 {cluster_id} 数据分析:")
        print(f"  正常样本: {normal_samples:,} ({(1 - attack_ratio) * 100:.1f}%)")
        print(f"  攻击样本: {attack_samples:,} ({attack_ratio * 100:.1f}%)")
        print(f"  不平衡比例: {imbalance_ratio:.2f}:1")
        print(f"  客户端数量: {len(cluster_client_indices)}")
        print()

    return cluster_stats


def get_cluster_specific_criterion(cluster_id, cluster_stats, device):
    """
    为每个簇定制损失函数
    """
    stats = cluster_stats[cluster_id]
    imbalance_ratio = stats['imbalance_ratio']
    attack_ratio = stats['attack_ratio']

    # 🔥 根据簇特征制定不同的损失策略
    if attack_ratio > 0.8:  # 高攻击比例簇 (如簇1、簇2)
        # 降低pos_weight，避免过度偏向攻击类导致高FPR
        pos_weight = min(imbalance_ratio, 2.0)
        strategy = "高攻击比例-降低偏向"

    elif attack_ratio < 0.2:  # 高正常比例簇 (如簇3)
        # 适度提高pos_weight，确保能检测到攻击
        pos_weight = min(imbalance_ratio, 8.0)
        strategy = "高正常比例-适度偏向"

    else:  # 相对均衡簇 (如簇0)
        # 使用适中的权重
        pos_weight = min(imbalance_ratio, 5.0)
        strategy = "相对均衡-适中权重"

    # 确保pos_weight在合理范围内
    pos_weight = np.clip(pos_weight, 0.1, 10.0)

    print(f"簇 {cluster_id} 损失函数配置:")
    print(f"  策略: {strategy}")
    print(f"  pos_weight: {pos_weight:.3f}")
    print(f"  攻击比例: {attack_ratio:.1%}")

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, dtype=torch.float32).to(device)
    )

    return criterion, pos_weight


def local_train_with_cluster_specific_loss(model, train_loader, cluster_id, optimizer, epochs, device,
                                           cluster_criteria):
    """
    使用簇特定损失函数的本地训练
    """
    model.train()

    # 获取该簇的专用损失函数
    criterion = cluster_criteria[cluster_id]

    # 🔥 根据簇特征调整训练策略
    if cluster_id in [1, 2]:  # 高FPR簇需要更保守的训练
        gradient_clip_norm = 1.5  # 更严格的梯度裁剪
        dropout_rate = 0.1  # 增加一些正则化
    else:
        gradient_clip_norm = 2.0  # 标准梯度裁剪
        dropout_rate = 0.0

    total_loss = 0
    total_batches = 0

    for epoch in range(epochs):
        epoch_loss = 0
        batch_count = 0

        for X_batch, y_batch in train_loader:
            if X_batch.size(0) <= 1:
                continue

            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            # 🔥 对高FPR簇添加轻微的dropout正则化
            if dropout_rate > 0 and model.training:
                # 在前向传播中随机置零一些特征
                if torch.rand(1).item() < dropout_rate:
                    mask = torch.rand_like(X_batch) > dropout_rate
                    X_batch = X_batch * mask

            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs.squeeze(), y_batch.float())
            loss.backward()

            # 使用簇特定的梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip_norm)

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


def get_cluster_specific_optimizer(model, cluster_id, base_lr, round_num, total_rounds):
    """
    为每个簇定制优化器策略
    """
    current_lr = get_adaptive_lr(base_lr, round_num, total_rounds)

    # 🔥 对不同簇使用不同的优化策略
    if cluster_id in [1, 2]:  # 高FPR簇：更保守的学习
        lr = current_lr * 0.8  # 降低学习率
        weight_decay = 2e-5  # 增加正则化
        optimizer_type = "保守型"

    elif cluster_id == 3:  # 低召回率簇：更积极的学习
        lr = current_lr * 1.1  # 稍微提高学习率
        weight_decay = 5e-6  # 降低正则化
        optimizer_type = "积极型"

    else:  # 均衡簇：标准策略
        lr = current_lr
        weight_decay = 1e-5
        optimizer_type = "标准型"

    optimizer = optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        eps=1e-8
    )

    print(f"  簇 {cluster_id} 优化器: {optimizer_type}, LR={lr:.6f}, WD={weight_decay:.1e}")

    return optimizer


def evaluate_all_rounds(cluster_models, client_labels, test_loader, device):
    """
    🔥 每轮都评估所有簇的性能
    """
    eval_criterion = nn.BCEWithLogitsLoss()
    round_metrics = {}

    total_f1_weighted = 0
    total_acc_weighted = 0
    total_precision_weighted = 0
    total_recall_weighted = 0
    total_fpr_weighted = 0
    total_loss_weighted = 0
    total_weight = 0

    for cluster_id in np.unique(client_labels):
        model = cluster_models[cluster_id]
        metrics = evaluate_model(model, test_loader, eval_criterion, device)
        round_metrics[cluster_id] = metrics

        # 计算权重
        cluster_size = np.sum(client_labels == cluster_id)
        weight = cluster_size / len(client_labels)

        total_f1_weighted += metrics['f1_score'] * weight
        total_acc_weighted += metrics['accuracy'] * weight
        total_precision_weighted += metrics['precision'] * weight
        total_recall_weighted += metrics['recall'] * weight
        total_fpr_weighted += metrics['fpr'] * weight
        total_loss_weighted += metrics['loss'] * weight
        total_weight += weight

    # 计算整体加权平均指标
    overall_metrics = {
        'f1_score': total_f1_weighted / total_weight if total_weight > 0 else 0,
        'accuracy': total_acc_weighted / total_weight if total_weight > 0 else 0,
        'precision': total_precision_weighted / total_weight if total_weight > 0 else 0,
        'recall': total_recall_weighted / total_weight if total_weight > 0 else 0,
        'fpr': total_fpr_weighted / total_weight if total_weight > 0 else 0,
        'loss': total_loss_weighted / total_weight if total_weight > 0 else 0,
        'num_clusters': len(np.unique(client_labels))
    }

    return overall_metrics, round_metrics


def plot_real_time_performance(performance_history, save_plots=True):
    """
    📊 绘制实时性能图表
    """
    rounds = performance_history['rounds']

    # 创建大图
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('联邦学习实时性能监控 (每轮统计)', fontsize=16, fontweight='bold')

    # 1. 准确率变化
    ax1 = axes[0, 0]
    ax1.plot(rounds, performance_history['overall_accuracy'], 'b-o', linewidth=2, markersize=4)
    ax1.set_title('整体准确率变化', fontsize=14)
    ax1.set_xlabel('训练轮次')
    ax1.set_ylabel('准确率')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0.7, 1.0])

    # 标注最佳点
    best_acc_idx = np.argmax(performance_history['overall_accuracy'])
    best_acc_value = performance_history['overall_accuracy'][best_acc_idx]
    best_acc_round = rounds[best_acc_idx]
    ax1.annotate(f'最佳: {best_acc_value:.4f}',
                 xy=(best_acc_round, best_acc_value),
                 xytext=(best_acc_round, best_acc_value + 0.02),
                 arrowprops=dict(arrowstyle='->', color='red'),
                 fontsize=10, ha='center', color='red')

    # 2. F1分数变化
    ax2 = axes[0, 1]
    ax2.plot(rounds, performance_history['overall_f1'], 'g-s', linewidth=2, markersize=4)
    ax2.set_title('整体F1分数变化', fontsize=14)
    ax2.set_xlabel('训练轮次')
    ax2.set_ylabel('F1分数')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0.7, 1.0])

    # 标注最佳F1
    best_f1_idx = np.argmax(performance_history['overall_f1'])
    best_f1_value = performance_history['overall_f1'][best_f1_idx]
    best_f1_round = rounds[best_f1_idx]
    ax2.annotate(f'最佳: {best_f1_value:.4f}',
                 xy=(best_f1_round, best_f1_value),
                 xytext=(best_f1_round, best_f1_value + 0.02),
                 arrowprops=dict(arrowstyle='->', color='red'),
                 fontsize=10, ha='center', color='red')

    # 3. Precision和Recall
    ax3 = axes[0, 2]
    ax3.plot(rounds, performance_history['overall_precision'], 'r-^', linewidth=2, markersize=4, label='Precision')
    ax3.plot(rounds, performance_history['overall_recall'], 'm-v', linewidth=2, markersize=4, label='Recall')
    ax3.set_title('Precision与Recall变化', fontsize=14)
    ax3.set_xlabel('训练轮次')
    ax3.set_ylabel('数值')
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    ax3.set_ylim([0.6, 1.0])

    # 4. FPR变化
    ax4 = axes[1, 0]
    ax4.plot(rounds, performance_history['overall_fpr'], 'orange', linewidth=2, marker='D', markersize=4)
    ax4.set_title('假阳率(FPR)变化', fontsize=14)
    ax4.set_xlabel('训练轮次')
    ax4.set_ylabel('FPR')
    ax4.grid(True, alpha=0.3)

    # 标注最低FPR
    min_fpr_idx = np.argmin(performance_history['overall_fpr'])
    min_fpr_value = performance_history['overall_fpr'][min_fpr_idx]
    min_fpr_round = rounds[min_fpr_idx]
    ax4.annotate(f'最低: {min_fpr_value:.4f}',
                 xy=(min_fpr_round, min_fpr_value),
                 xytext=(min_fpr_round, min_fpr_value + 0.03),
                 arrowprops=dict(arrowstyle='->', color='blue'),
                 fontsize=10, ha='center', color='blue')

    # 5. 训练损失
    ax5 = axes[1, 1]
    ax5.plot(rounds, performance_history['overall_loss'], 'purple', linewidth=2, marker='v', markersize=4)
    ax5.set_title('训练损失变化', fontsize=14)
    ax5.set_xlabel('训练轮次')
    ax5.set_ylabel('平均损失')
    ax5.grid(True, alpha=0.3)

    # 6. 簇数变化
    ax6 = axes[1, 2]
    ax6.plot(rounds, performance_history['num_clusters'], 'brown', linewidth=3, marker='o', markersize=6)
    ax6.set_title('簇数动态变化', fontsize=14)
    ax6.set_xlabel('训练轮次')
    ax6.set_ylabel('簇数')
    ax6.grid(True, alpha=0.3)
    ax6.set_ylim([0, max(performance_history['num_clusters']) + 1])

    # 标注簇数
    for i, (x, y) in enumerate(zip(rounds, performance_history['num_clusters'])):
        if i % max(1, len(rounds) // 10) == 0:  # 每隔几个点标注
            ax6.annotate(f'{int(y)}', (x, y), textcoords="offset points",
                         xytext=(0, 10), ha='center', fontsize=10)

    plt.tight_layout()

    if save_plots:
        plt.savefig('real_time_performance.png', dpi=300, bbox_inches='tight')
        print("📁 实时性能图已保存: real_time_performance.png")

    plt.show()


def run_clustered_federated_learning_with_every_round_stats(
        train_path,
        test_path,
        num_clients=30,
        num_rounds=50,
        local_epochs=4,
        batch_size=32,
        base_lr=0.0005,
        hidden=(384, 256),
        k_max=1,
        knn_k=6,
        recluster_every=10,
        alpha=0.5,
        device='cpu',
        seed=42
):
    """
    🔥 每轮都统计性能的簇特定损失函数优化版本
    """
    # 设置随机种子
    torch.manual_seed(seed)
    np.random.seed(seed)

    print("=" * 80)
    print("📊 每轮统计版 - 簇特定损失函数优化系统".center(80))
    print("=" * 80)
    print(f"配置: {num_clients}客户端, {num_rounds}轮次, alpha={alpha}")
    print(f"特色: 每轮性能统计 + 簇特定损失函数 + 实时可视化")

    # 🔥 初始化性能记录
    performance_history = {
        'rounds': [],
        'overall_accuracy': [],
        'overall_f1': [],
        'overall_precision': [],
        'overall_recall': [],
        'overall_fpr': [],
        'overall_loss': [],
        'num_clusters': [],
        'cluster_details': []  # 每轮每个簇的详细指标
    }

    # 1-5. 数据加载和初始化（保持不变）
    print("\n[步骤 1] 加载 UNSW-NB15 数据集...")
    (X_train, y_train), (X_test, y_test), feature_dim = load_unsw_nb15(
        train_path, test_path, task='binary'
    )

    print(f"\n[步骤 2] 数据分割 ({num_clients} 客户端, Dirichlet alpha={alpha})...")
    clients_data = split_data_for_clients(X_train, y_train, num_clients, alpha=alpha, seed=seed)

    print("\n[步骤 3] 准备服务器公共数据集...")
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

    print("\n[步骤 5] 初始化模型...")
    client_labels = np.zeros(num_clients, dtype=int)
    cluster_models = {0: create_model(feature_dim, hidden, n_classes=1).to(device)}

    X_test_tensor = torch.from_numpy(X_test).float()
    y_test_tensor = torch.from_numpy(y_test).float()
    test_loader = DataLoader(TensorDataset(X_test_tensor, y_test_tensor), batch_size=512, shuffle=False)

    # 7. 🔥 主训练循环 - 每轮统计
    print("\n[步骤 6] 开始每轮统计的训练...")
    print("=" * 80)

    total_training_start_time = time.time()
    best_f1 = 0
    patience_counter = 0
    patience = 8

    # 🔥 初始化簇特定损失函数
    cluster_criteria = {}

    for round_idx in range(num_rounds):
        round_start_time = time.time()

        print(f"\n{'=' * 60}")
        print(f"轮次 {round_idx + 1}/{num_rounds}".center(60))
        print(f"{'=' * 60}")

        # 🔥 在每轮开始时更新簇特定损失函数
        current_cluster_stats = analyze_cluster_data_distribution(client_labels, clients_data)

        # 更新簇特定损失函数
        for cluster_id in np.unique(client_labels):
            if cluster_id not in cluster_criteria or round_idx % 10 == 0:
                criterion, pos_weight = get_cluster_specific_criterion(cluster_id, current_cluster_stats, device)
                cluster_criteria[cluster_id] = criterion
                print(f"✅ 簇 {cluster_id} 损失函数已更新 (pos_weight={pos_weight:.3f})")

        # 本地训练
        print(f"\n[本地训练] 开始簇特定优化训练...")
        client_models_this_round = []
        round_losses = []

        for ci in range(num_clients):
            cluster_id = int(client_labels[ci])
            global_model = cluster_models[cluster_id]

            local_model = create_model(feature_dim, hidden, n_classes=1).to(device)
            local_model.load_state_dict(global_model.state_dict())

            optimizer = get_cluster_specific_optimizer(local_model, cluster_id, base_lr, round_idx, num_rounds)

            avg_loss = local_train_with_cluster_specific_loss(
                local_model, client_loaders[ci], cluster_id, optimizer, local_epochs, device, cluster_criteria
            )

            client_models_this_round.append(local_model)
            round_losses.append(avg_loss)

        # 簇内聚合
        print("[簇内聚合] FedAvg聚合...")
        unique_clusters = np.unique(client_labels)

        for cluster_id in unique_clusters:
            cluster_client_ids = np.where(client_labels == cluster_id)[0]
            cluster_client_models = [client_models_this_round[ci] for ci in cluster_client_ids]
            cluster_weights = [clients_data[ci]['num_samples'] for ci in cluster_client_ids]
            aggregated_state = fedavg_aggregate(cluster_client_models, cluster_weights)
            cluster_models[cluster_id].load_state_dict(aggregated_state)

        # 重聚类
        if (round_idx + 1) % recluster_every == 0 and round_idx > 0:
            print(f"\n[重聚类] 第 {round_idx + 1} 轮重聚类...")
            S_matrix = compute_cka_matrix(client_models_this_round, server_public_loader, device)
            labels_new, k_best, gap = spectral_cluster_with_S(S_matrix, k_max=k_max, knn_k=knn_k, mutual=False,
                                                              seed=seed)

            labels_old = client_labels.copy()
            client_labels = labels_new

            # 为新簇初始化模型
            for new_cluster_id in np.unique(client_labels):
                if new_cluster_id not in cluster_models:
                    first_client = np.where(client_labels == new_cluster_id)[0][0]
                    cluster_models[new_cluster_id] = create_model(feature_dim, hidden, n_classes=1).to(device)
                    cluster_models[new_cluster_id].load_state_dict(client_models_this_round[first_client].state_dict())

            cluster_criteria.clear()
            print_cluster_distribution(client_labels, clients_data)

        # 🔥 每轮都进行详细评估
        print(f"\n[评估] 第 {round_idx + 1} 轮性能评估...")
        overall_metrics, round_cluster_metrics = evaluate_all_rounds(cluster_models, client_labels, test_loader, device)

        # 记录性能
        performance_history['rounds'].append(round_idx + 1)
        performance_history['overall_accuracy'].append(overall_metrics['accuracy'])
        performance_history['overall_f1'].append(overall_metrics['f1_score'])
        performance_history['overall_precision'].append(overall_metrics['precision'])
        performance_history['overall_recall'].append(overall_metrics['recall'])
        performance_history['overall_fpr'].append(overall_metrics['fpr'])
        performance_history['overall_loss'].append(overall_metrics['loss'])
        performance_history['num_clusters'].append(overall_metrics['num_clusters'])
        performance_history['cluster_details'].append(round_cluster_metrics)

        # 显示本轮性能
        for cluster_id, metrics in round_cluster_metrics.items():
            cluster_clients = np.sum(client_labels == cluster_id)
            print(f"  簇 {cluster_id} ({cluster_clients} 客户端):")
            print(f"    Acc={metrics['accuracy']:.4f}, F1={metrics['f1_score']:.4f}, "
                  f"Precision={metrics['precision']:.4f}, Recall={metrics['recall']:.4f}, FPR={metrics['fpr']:.4f}")

        print(
            f"  🎯 整体性能: Acc={overall_metrics['accuracy']:.4f}, F1={overall_metrics['f1_score']:.4f}, FPR={overall_metrics['fpr']:.4f}")

        # 早停检查
        current_f1 = overall_metrics['f1_score']
        if current_f1 > best_f1:
            best_f1 = current_f1
            patience_counter = 0
            print(f"  ✨ 新的最佳F1: {best_f1:.4f}")
        else:
            patience_counter += 1
            print(f"  📊 连续 {patience_counter} 次无F1改进")

            if patience_counter >= patience:
                print(f"  🛑 触发早停 (最佳F1: {best_f1:.4f})")
                break

        round_end_time = time.time()
        print(f"  ⏱️  本轮用时: {round_end_time - round_start_time:.1f}秒")

        # 🔥 每10轮绘制一次实时图表（避免过于频繁）
        if (round_idx + 1) % 10 == 0 or round_idx == num_rounds - 1:
            print("📊 绘制实时性能图表...")
            plot_real_time_performance(performance_history, save_plots=True)

    # 最终结果
    total_training_end_time = time.time()
    total_duration = total_training_end_time - total_training_start_time

    print("\n" + "=" * 80)
    print("🎉 每轮统计版训练完成！".center(80))
    print("=" * 80)
    print(f"⏱️  总耗时: {total_duration:.1f}秒 ({total_duration / 60:.1f}分钟)")
    print(f"🏆 最佳F1: {best_f1:.4f}")
    print(f"📊 最佳准确率: {max(performance_history['overall_accuracy']):.4f}")
    print(f"📊 最低FPR: {min(performance_history['overall_fpr']):.4f}")
    print(f"📊 最终簇数: {performance_history['num_clusters'][-1]}")

    # 最终评估
    print("\n[最终评估] 各簇最终性能:")
    final_overall_metrics, final_cluster_metrics = evaluate_all_rounds(cluster_models, client_labels, test_loader,
                                                                       device)

    for cluster_id, metrics in final_cluster_metrics.items():
        cluster_clients = np.sum(client_labels == cluster_id)
        print(f"  簇 {cluster_id} ({cluster_clients} 客户端):")
        print(f"    Loss={metrics['loss']:.4f}, Acc={metrics['accuracy']:.4f}, "
              f"Precision={metrics['precision']:.4f}, Recall={metrics['recall']:.4f}, "
              f"F1={metrics['f1_score']:.4f}, FPR={metrics['fpr']:.4f}")

    print_cluster_distribution(client_labels, clients_data)
    overall_metrics = calculate_overall_metrics(client_labels, clients_data, final_cluster_metrics)

    return cluster_models, client_labels, performance_history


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
    TRAIN_PATH = '../data/unsw/UNSW_NB15_training-set.csv'
    TEST_PATH = '../data/unsw/UNSW_NB15_testing-set.csv'

    # 检查数据文件是否存在
    if not os.path.exists(TRAIN_PATH):
        print(f"错误: 找不到训练集文件 {TRAIN_PATH}")
        print("请下载 UNSW-NB15 数据集并修改路径")
        exit(1)

    if not os.path.exists(TEST_PATH):
        print(f"错误: 找不到测试集文件 {TEST_PATH}")
        print("请下载 UNSW-NB15 数据集并修改路径")
        exit(1)

    # 🔥 运行每轮统计版实验
    cluster_models, final_labels, performance_history = run_clustered_federated_learning_with_every_round_stats(
        train_path=TRAIN_PATH,
        test_path=TEST_PATH,
        num_clients=30,
        num_rounds=50,
        local_epochs=4,
        batch_size=32,
        base_lr=0.0005,
        hidden=(384, 256),
        k_max=6,
        knn_k=6,
        recluster_every=10,
        alpha=0.5,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        seed=42
    )

    # 🔥 最终统计报告
    print("\n📊 完整性能统计报告:")
    print("=" * 60)
    print(
        f"📈 准确率: 最佳={max(performance_history['overall_accuracy']):.4f}, 最终={performance_history['overall_accuracy'][-1]:.4f}")
    print(
        f"📈 F1分数: 最佳={max(performance_history['overall_f1']):.4f}, 最终={performance_history['overall_f1'][-1]:.4f}")
    print(
        f"📉 FPR: 最低={min(performance_history['overall_fpr']):.4f}, 最终={performance_history['overall_fpr'][-1]:.4f}")
    print(f"🔀 簇数变化: {performance_history['num_clusters'][0]} → {performance_history['num_clusters'][-1]}")
    print(f"📊 总轮次: {len(performance_history['rounds'])}")
    print("🖼️  所有图表已保存到当前目录")
