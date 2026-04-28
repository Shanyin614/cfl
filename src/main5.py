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


def plot_performance_visualization(performance_history, save_plots=True):
    """
    绘制性能可视化图表
    """
    # 设置中文字体和样式
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    plt.style.use('seaborn-v0_8')

    rounds = performance_history['rounds']

    # 🎨 创建综合性能图表
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle('联邦学习性能监控面板', fontsize=18, fontweight='bold', y=0.98)

    # 1. 整体准确率变化
    ax1 = axes[0, 0]
    ax1.plot(rounds, performance_history['overall_accuracy'], 'b-o',
             linewidth=3, markersize=8, alpha=0.8, label='准确率')
    ax1.set_title('整体准确率变化趋势', fontsize=14, fontweight='bold')
    ax1.set_xlabel('训练轮次', fontsize=12)
    ax1.set_ylabel('准确率', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0.7, 1.0])

    # 添加准确率数值标注
    for i, (x, y) in enumerate(zip(rounds, performance_history['overall_accuracy'])):
        if i % max(1, len(rounds) // 8) == 0:
            ax1.annotate(f'{y:.3f}', (x, y), textcoords="offset points",
                         xytext=(0, 12), ha='center', fontsize=10, fontweight='bold')

    # 添加最佳准确率标注
    best_acc_idx = np.argmax(performance_history['overall_accuracy'])
    best_acc_round = rounds[best_acc_idx]
    best_acc_value = performance_history['overall_accuracy'][best_acc_idx]
    ax1.annotate(f'最佳: {best_acc_value:.4f}',
                 xy=(best_acc_round, best_acc_value),
                 xytext=(best_acc_round, best_acc_value + 0.03),
                 arrowprops=dict(arrowstyle='->', color='red', lw=2),
                 fontsize=11, ha='center', color='red', fontweight='bold',
                 bbox=dict(boxstyle="round,pad=0.3", facecolor='yellow', alpha=0.7))

    # 2. F1分数变化
    ax2 = axes[0, 1]
    ax2.plot(rounds, performance_history['overall_f1'], 'g-s',
             linewidth=3, markersize=8, alpha=0.8, label='F1分数')
    ax2.set_title('整体F1分数变化趋势', fontsize=14, fontweight='bold')
    ax2.set_xlabel('训练轮次', fontsize=12)
    ax2.set_ylabel('F1分数', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0.7, 1.0])

    # 标注最佳F1
    best_f1_idx = np.argmax(performance_history['overall_f1'])
    best_f1_round = rounds[best_f1_idx]
    best_f1_value = performance_history['overall_f1'][best_f1_idx]
    ax2.annotate(f'最佳: {best_f1_value:.4f}',
                 xy=(best_f1_round, best_f1_value),
                 xytext=(best_f1_round, best_f1_value + 0.03),
                 arrowprops=dict(arrowstyle='->', color='red', lw=2),
                 fontsize=11, ha='center', color='red', fontweight='bold',
                 bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgreen', alpha=0.7))

    # 3. Precision和Recall变化
    ax3 = axes[0, 2]
    ax3.plot(rounds, performance_history['overall_precision'], 'r-^',
             linewidth=2, markersize=6, label='Precision', alpha=0.8)
    ax3.plot(rounds, performance_history['overall_recall'], 'm-v',
             linewidth=2, markersize=6, label='Recall', alpha=0.8)
    ax3.set_title('Precision与Recall变化', fontsize=14, fontweight='bold')
    ax3.set_xlabel('训练轮次', fontsize=12)
    ax3.set_ylabel('数值', fontsize=12)
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=11)
    ax3.set_ylim([0.6, 1.0])

    # 4. 假阳率(FPR)变化
    ax4 = axes[1, 0]
    ax4.plot(rounds, performance_history['overall_fpr'], 'orange',
             linewidth=3, marker='D', markersize=6, alpha=0.8, label='FPR')
    ax4.set_title('假阳率(FPR)变化趋势', fontsize=14, fontweight='bold')
    ax4.set_xlabel('训练轮次', fontsize=12)
    ax4.set_ylabel('FPR', fontsize=12)
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim([0, max(performance_history['overall_fpr']) * 1.1])

    # 标注最低FPR
    min_fpr_idx = np.argmin(performance_history['overall_fpr'])
    min_fpr_round = rounds[min_fpr_idx]
    min_fpr_value = performance_history['overall_fpr'][min_fpr_idx]
    ax4.annotate(f'最低: {min_fpr_value:.4f}',
                 xy=(min_fpr_round, min_fpr_value),
                 xytext=(min_fpr_round, min_fpr_value + max(performance_history['overall_fpr']) * 0.1),
                 arrowprops=dict(arrowstyle='->', color='blue', lw=2),
                 fontsize=11, ha='center', color='blue', fontweight='bold',
                 bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.7))

    # 5. 簇数动态变化
    ax5 = axes[1, 1]
    ax5.plot(rounds, performance_history['num_clusters'], 'purple',
             linewidth=4, marker='o', markersize=10, alpha=0.8)
    ax5.set_title('簇数动态变化', fontsize=14, fontweight='bold')
    ax5.set_xlabel('训练轮次', fontsize=12)
    ax5.set_ylabel('簇数', fontsize=12)
    ax5.grid(True, alpha=0.3)
    ax5.set_ylim([0, max(performance_history['num_clusters']) + 1])

    # 标注每个簇数变化点
    for i, (x, y) in enumerate(zip(rounds, performance_history['num_clusters'])):
        ax5.annotate(f'{int(y)}', (x, y), textcoords="offset points",
                     xytext=(0, 15), ha='center', fontsize=13, fontweight='bold',
                     bbox=dict(boxstyle="circle,pad=0.2", facecolor='white', alpha=0.8))

    # 6. 各簇准确率对比
    ax6 = axes[1, 2]
    colors = ['blue', 'green', 'red', 'orange', 'purple', 'brown', 'pink']

    for cluster_id in performance_history['cluster_accuracies'].keys():
        cluster_accs = performance_history['cluster_accuracies'][cluster_id]
        if len(cluster_accs) > 0:
            color = colors[cluster_id % len(colors)]
            cluster_rounds = rounds[:len(cluster_accs)]  # 适配不同簇的记录长度
            ax6.plot(cluster_rounds, cluster_accs, color=color, linewidth=2,
                     marker='o', markersize=5, alpha=0.8, label=f'簇 {cluster_id}')

    ax6.set_title('各簇准确率对比', fontsize=14, fontweight='bold')
    ax6.set_xlabel('训练轮次', fontsize=12)
    ax6.set_ylabel('准确率', fontsize=12)
    ax6.grid(True, alpha=0.3)
    ax6.legend(fontsize=10)
    ax6.set_ylim([0.6, 1.0])

    plt.tight_layout()

    if save_plots:
        plt.savefig('federated_learning_comprehensive.png', dpi=300, bbox_inches='tight')
        print("📁 综合性能图已保存为: federated_learning_comprehensive.png")

    plt.show()

    # 🎨 绘制单独的高清准确率图
    plt.figure(figsize=(14, 8))
    plt.plot(rounds, performance_history['overall_accuracy'], 'b-o',
             linewidth=4, markersize=10, alpha=0.8, markerfacecolor='lightblue',
             markeredgecolor='blue', markeredgewidth=2)

    plt.title('联邦学习整体准确率变化趋势', fontsize=18, fontweight='bold', pad=20)
    plt.xlabel('训练轮次', fontsize=14)
    plt.ylabel('准确率', fontsize=14)
    plt.grid(True, alpha=0.3, linestyle='--')

    # 添加详细数值标注
    for i, (x, y) in enumerate(zip(rounds, performance_history['overall_accuracy'])):
        plt.annotate(f'{y:.3f}', (x, y), textcoords="offset points",
                     xytext=(0, 20), ha='center', fontsize=11, fontweight='bold',
                     bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))

    # 添加趋势线
    if len(rounds) > 1:
        z = np.polyfit(rounds, performance_history['overall_accuracy'], 1)
        p = np.poly1d(z)
        plt.plot(rounds, p(rounds), "r--", alpha=0.8, linewidth=3,
                 label=f'趋势线 (斜率: {z[0]:.5f})')
        plt.legend(fontsize=12)

    # 设置y轴范围
    min_acc = min(performance_history['overall_accuracy'])
    max_acc = max(performance_history['overall_accuracy'])
    plt.ylim([max(0.7, min_acc - 0.02), min(1.0, max_acc + 0.02)])

    # 添加性能统计文本框
    stats_text = f'''性能统计:
最佳准确率: {max(performance_history['overall_accuracy']):.4f}
最终准确率: {performance_history['overall_accuracy'][-1]:.4f}
平均准确率: {np.mean(performance_history['overall_accuracy']):.4f}
标准差: {np.std(performance_history['overall_accuracy']):.4f}'''

    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, fontsize=11,
             verticalalignment='top', bbox=dict(boxstyle="round,pad=0.5",
                                                facecolor='lightyellow', alpha=0.8))

    plt.tight_layout()

    if save_plots:
        plt.savefig('accuracy_detailed_trend.png', dpi=300, bbox_inches='tight')
        print("📁 详细准确率趋势图已保存为: accuracy_detailed_trend.png")

    plt.show()


def run_clustered_federated_learning_with_visualization(
        train_path,
        test_path,
        num_clients=20,
        num_rounds=60,
        local_epochs=4,
        batch_size=64,
        lr=0.001,
        hidden=(256, 128),
        k_max=3,
        knn_k=8,
        recluster_every=12,
        alpha=0.2,
        device='cpu',
        seed=42,
        plot_interval=6  # 🎨 每6轮记录一次性能用于绘图
):
    """
    带可视化功能的联邦学习训练 - 基于您的优秀代码
    """
    # 🎨 初始化性能记录
    performance_history = {
        'rounds': [],
        'overall_accuracy': [],
        'overall_f1': [],
        'overall_precision': [],
        'overall_recall': [],
        'overall_fpr': [],
        'cluster_accuracies': {},  # 各簇准确率
        'cluster_f1s': {},  # 各簇F1
        'num_clusters': []
    }

    # 设置随机种子
    torch.manual_seed(seed)
    np.random.seed(seed)

    print("=" * 80)
    print("🎨 带可视化的CKA聚类联邦学习系统".center(80))
    print("=" * 80)
    print(f"配置: {num_clients}客户端, {num_rounds}轮次, alpha={alpha}")
    print(f"网络: {hidden}, 学习率: {lr}, 簇数: ≤{k_max}")
    print(f"📊 可视化: 每{plot_interval}轮记录性能")

    # 1-6. 数据加载和初始化（完全保持您的原始代码）
    print("\n[步骤 1] 加载 UNSW-NB15 数据集...")
    (X_train, y_train), (X_test, y_test), feature_dim = load_unsw_nb15(
        train_path, test_path, task='binary'
    )

    print(f"\n[步骤 2] 数据分割 ({num_clients} 客户端, Dirichlet alpha={alpha})...")
    clients_data = split_data_for_clients(X_train, y_train, num_clients, alpha=alpha, seed=seed)

    total_samples = sum(client['num_samples'] for client in clients_data)
    total_normal = sum(np.sum(client['y'] == 0) for client in clients_data)
    total_attack = sum(np.sum(client['y'] == 1) for client in clients_data)

    print(f"  总样本: {total_samples}")
    print(f"  标签分布: Normal={total_normal}, Attack={total_attack}")
    print(f"  攻击比例: {total_attack / total_samples:.1%}")

    print("\n[步骤 3] 准备服务器公共数据集...")
    num_public_samples = min(1024, len(X_train))
    public_idx = np.random.choice(len(X_train), num_public_samples, replace=False)
    X_server_public = torch.from_numpy(X_train[public_idx]).float()
    server_public_loader = DataLoader(
        TensorDataset(X_server_public), batch_size=256, shuffle=False
    )
    print(f"  公共数据集: {num_public_samples} 样本")

    print("\n[步骤 4] 初始化数据加载器...")
    client_loaders = []
    for ci in range(num_clients):
        client_X = torch.from_numpy(clients_data[ci]['X']).float()
        client_y = torch.from_numpy(clients_data[ci]['y']).float()

        effective_batch_size = min(batch_size, max(8, len(client_X) // 4))

        client_loader = DataLoader(
            TensorDataset(client_X, client_y),
            batch_size=effective_batch_size,
            shuffle=True,
            drop_last=True
        )
        client_loaders.append(client_loader)

        if ci < 3:
            print(f"  客户端 {ci}: {len(client_X)} 样本, 批次大小: {effective_batch_size}")

    print("\n[步骤 5] 初始化模型...")
    client_labels = np.zeros(num_clients, dtype=int)
    cluster_models = {0: create_model(feature_dim, hidden, n_classes=1).to(device)}

    print(f"  特征维度: {feature_dim}")
    print(f"  隐藏层: {hidden}")
    print(f"  初始簇数: 1")

    X_test_tensor = torch.from_numpy(X_test).float()
    y_test_tensor = torch.from_numpy(y_test).float()
    test_loader = DataLoader(
        TensorDataset(X_test_tensor, y_test_tensor), batch_size=512, shuffle=False
    )

    # 7. 🎨 训练循环 - 添加性能记录
    print("\n[步骤 6] 开始带可视化的联邦学习训练...")
    print("=" * 80)

    criterion = nn.BCEWithLogitsLoss().to(device)
    total_training_start_time = time.time()
    best_f1 = 0
    patience_counter = 0
    patience = 8

    for round_idx in range(num_rounds):
        round_start_time = time.time()

        print(f"\n{'=' * 60}")
        print(f"轮次 {round_idx + 1}/{num_rounds}".center(60))
        print(f"{'=' * 60}")

        current_lr = get_adaptive_lr(lr, round_idx, num_rounds)
        if round_idx > 0 and round_idx % 15 == 0:
            print(f"[学习率更新] 当前学习率: {current_lr:.6f}")

        # 7.1 本地训练（保持原始逻辑）
        print(f"[本地训练] 开始训练 ({local_epochs} epochs)...")

        client_models_this_round = []
        round_losses = []

        for ci in range(num_clients):
            cluster_id = int(client_labels[ci])
            global_model = cluster_models[cluster_id]

            local_model = create_model(feature_dim, hidden, n_classes=1).to(device)
            local_model.load_state_dict(global_model.state_dict())

            optimizer = optim.Adam(
                local_model.parameters(),
                lr=current_lr,
                weight_decay=1e-5,
                eps=1e-8
            )

            avg_loss = local_train_optimized(
                local_model, client_loaders[ci], criterion, optimizer, local_epochs, device
            )

            client_models_this_round.append(local_model)
            round_losses.append(avg_loss)

        avg_round_loss = np.mean(round_losses)
        print(f"  平均训练损失: {avg_round_loss:.4f}")

        # 7.2 簇内聚合（保持原始逻辑）
        print("[簇内聚合] FedAvg聚合...")
        unique_clusters = np.unique(client_labels)

        for cluster_id in unique_clusters:
            cluster_client_ids = np.where(client_labels == cluster_id)[0]
            cluster_client_models = [client_models_this_round[ci] for ci in cluster_client_ids]
            cluster_weights = [clients_data[ci]['num_samples'] for ci in cluster_client_ids]

            aggregated_state = fedavg_aggregate(cluster_client_models, cluster_weights)
            cluster_models[cluster_id].load_state_dict(aggregated_state)

        print(f"  完成 {len(unique_clusters)} 个簇的聚合")

        # 7.3 重聚类（保持原始逻辑）
        if (round_idx + 1) % recluster_every == 0 and round_idx > 0:
            print(f"\n[重聚类] 第 {round_idx + 1} 轮重聚类...")

            S_matrix = compute_cka_matrix(client_models_this_round, server_public_loader, device)

            labels_new, k_best, gap = spectral_cluster_with_S(
                S_matrix, k_max=k_max, knn_k=knn_k, mutual=False, seed=seed
            )

            labels_old = client_labels.copy()
            client_labels = labels_new

            print(f"  簇数变化: {len(np.unique(labels_old))} → {len(np.unique(client_labels))}")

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

        # 7.4 🎨 性能评估和记录
        if (round_idx + 1) % plot_interval == 0 or round_idx == num_rounds - 1:
            print(f"\n[评估+记录] 第 {round_idx + 1} 轮性能评估...")

            current_round_metrics = {}
            total_f1_weighted = 0
            total_acc_weighted = 0
            total_precision_weighted = 0
            total_recall_weighted = 0
            total_fpr_weighted = 0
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
                total_acc_weighted += metrics['accuracy'] * weight
                total_precision_weighted += metrics['precision'] * weight
                total_recall_weighted += metrics['recall'] * weight
                total_fpr_weighted += metrics['fpr'] * weight
                total_weight += weight

                # 🎨 记录各簇性能
                if cluster_id not in performance_history['cluster_accuracies']:
                    performance_history['cluster_accuracies'][cluster_id] = []
                    performance_history['cluster_f1s'][cluster_id] = []

                performance_history['cluster_accuracies'][cluster_id].append(metrics['accuracy'])
                performance_history['cluster_f1s'][cluster_id].append(metrics['f1_score'])

                print(f"  簇 {cluster_id} ({cluster_clients} 客户端):")
                print(f"    Acc={metrics['accuracy']:.4f}, F1={metrics['f1_score']:.4f}, "
                      f"Precision={metrics['precision']:.4f}, Recall={metrics['recall']:.4f}, FPR={metrics['fpr']:.4f}")

            # 🎨 记录整体性能
            current_f1 = total_f1_weighted / total_weight if total_weight > 0 else 0
            current_acc = total_acc_weighted / total_weight if total_weight > 0 else 0
            current_precision = total_precision_weighted / total_weight if total_weight > 0 else 0
            current_recall = total_recall_weighted / total_weight if total_weight > 0 else 0
            current_fpr = total_fpr_weighted / total_weight if total_weight > 0 else 0

            performance_history['rounds'].append(round_idx + 1)
            performance_history['overall_accuracy'].append(current_acc)
            performance_history['overall_f1'].append(current_f1)
            performance_history['overall_precision'].append(current_precision)
            performance_history['overall_recall'].append(current_recall)
            performance_history['overall_fpr'].append(current_fpr)
            performance_history['num_clusters'].append(len(np.unique(client_labels)))

            print(f"  🎯 加权平均F1: {current_f1:.4f}, Acc: {current_acc:.4f}")
            print(f"  📊 当前簇数: {len(np.unique(client_labels))}")

            # 早停检查（保持原始逻辑）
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

    # 🎨 训练完成，绘制可视化图表
    total_training_end_time = time.time()
    total_duration = total_training_end_time - total_training_start_time

    print("\n" + "=" * 80)
    print("🎉 带可视化的训练完成！".center(80))
    print("=" * 80)
    print(f"⏱️  总耗时: {total_duration:.1f}秒 ({total_duration / 60:.1f}分钟)")
    print(f"🏆 最佳F1分数: {best_f1:.4f}")
    print(f"📊 最佳准确率: {max(performance_history['overall_accuracy']):.4f}")
    print("🎨 正在生成性能可视化图表...")

    # 🎨 绘制性能图表
    plot_performance_visualization(performance_history, save_plots=True)

    # 最终性能评估（保持原始代码）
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

    # 🎨 运行带可视化的实验
    cluster_models, final_labels, performance_history = run_clustered_federated_learning_with_visualization(
        train_path=TRAIN_PATH,
        test_path=TEST_PATH,
        num_clients=30,
        num_rounds=50,
        local_epochs=4,
        batch_size=32,
        lr=0.0005,
        hidden=(384, 256),
        k_max=6,
        knn_k=6,
        recluster_every=10,
        alpha=0.5,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        seed=42,
        plot_interval=6  # 🎨 每6轮记录一次性能
    )

    # 🎨 打印性能摘要
    print("\n🎨 性能可视化摘要:")
    print(f"📊 最佳准确率: {max(performance_history['overall_accuracy']):.4f}")
    print(f"📊 最终准确率: {performance_history['overall_accuracy'][-1]:.4f}")
    print(f"📊 最佳F1分数: {max(performance_history['overall_f1']):.4f}")
    print(f"📊 最低FPR: {min(performance_history['overall_fpr']):.4f}")
    print(f"📊 最终簇数: {performance_history['num_clusters'][-1]}")
    print("🖼️  图像文件已保存到当前目录")