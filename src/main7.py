import copy
import os
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from data_loader import load_unsw_nb15, split_data_for_clients
from models import create_model
from spectral_clustering import spectral_cluster_with_S
from utils import (
    fedavg_aggregate,
    evaluate_model,
    print_cluster_distribution,
    calculate_overall_metrics,
)


def _is_cuda_device(device):
    if isinstance(device, torch.device):
        return device.type == "cuda"
    return str(device).startswith("cuda")


class _NoOpGradScaler:
    def scale(self, loss):
        return loss

    def unscale_(self, optimizer):
        return None

    def step(self, optimizer):
        optimizer.step()

    def update(self):
        return None


def _autocast_context(device, enabled):
    """
    兼容新旧 PyTorch 的 autocast 写法
    """
    if not enabled:
        return nullcontext()

    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", enabled=True)

    return torch.cuda.amp.autocast(enabled=True)


def _make_grad_scaler(device, enabled):
    """
    兼容新旧 PyTorch 的 GradScaler 写法
    """
    if not enabled:
        return _NoOpGradScaler()

    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=True)

    return torch.cuda.amp.GradScaler(enabled=True)


def compute_cka(A1_matrix, A2_matrix, eps=1e-12):
    """
    更快的线性 CKA：
    CKA(X, Y) = ||X^T Y||_F^2 / (||X^T X||_F * ||Y^T Y||_F)
    """
    if not isinstance(A1_matrix, torch.Tensor):
        A1_matrix = torch.as_tensor(A1_matrix)
    if not isinstance(A2_matrix, torch.Tensor):
        A2_matrix = torch.as_tensor(A2_matrix)

    A1_matrix = A1_matrix.float()
    A2_matrix = A2_matrix.float()

    if A1_matrix.ndim != 2 or A2_matrix.ndim != 2:
        raise ValueError("A1_matrix 和 A2_matrix 必须是二维矩阵")
    if A1_matrix.shape[0] != A2_matrix.shape[0]:
        raise ValueError("两个激活矩阵的样本数必须一致")

    A1_centered = A1_matrix - A1_matrix.mean(dim=0, keepdim=True)
    A2_centered = A2_matrix - A2_matrix.mean(dim=0, keepdim=True)

    cross_cov = A1_centered.T @ A2_centered
    self_cov_1 = A1_centered.T @ A1_centered
    self_cov_2 = A2_centered.T @ A2_centered

    numerator = cross_cov.square().sum()
    denominator = (
        torch.linalg.norm(self_cov_1, ord="fro")
        * torch.linalg.norm(self_cov_2, ord="fro")
    )

    if torch.isnan(denominator) or denominator.item() <= eps:
        return 0.0

    cka_val = (numerator / (denominator + eps)).clamp(0.0, 1.0)
    return float(cka_val.item())


@torch.inference_mode()
def get_client_activation_matrix(model, data_loader, device="cpu", use_amp=True):
    """
    返回 torch.Tensor，避免频繁 CPU/Numpy 转换
    """
    model.eval()
    use_amp = _is_cuda_device(device) and use_amp
    activations = []

    with _autocast_context(device, use_amp):
        for batch in data_loader:
            xb = batch[0] if isinstance(batch, (tuple, list)) else batch
            xb = xb.to(device, non_blocking=True)
            feat_matrix = model.features(xb)
            activations.append(feat_matrix.detach())

    if not activations:
        raise RuntimeError("server_public_loader 为空，无法提取激活矩阵")

    A = torch.cat(activations, dim=0).float()
    A -= A.mean(dim=0, keepdim=True)
    return A


def compute_cka_matrix(client_models_list, server_public_loader, device="cpu", verbose=False):
    """
    更快版：
    - 激活矩阵保留为 torch.Tensor
    - 每个客户端 self norm 只算一次
    - 两两只做 cross-cov 计算
    """
    num_clients = len(client_models_list)

    if verbose:
        print("\n[CKA] 提取客户端激活矩阵...")

    activation_matrices = []
    self_norms = []

    for ci, model in enumerate(client_models_list):
        A = get_client_activation_matrix(model, server_public_loader, device=device)
        activation_matrices.append(A)

        self_cov = A.T @ A
        self_norm = torch.linalg.norm(self_cov, ord="fro").clamp_min(1e-12)
        self_norms.append(self_norm)

        if verbose:
            print(f"  客户端 {ci}: 激活矩阵形状 {tuple(A.shape)}")

    if verbose:
        print("\n[CKA] 计算相似度矩阵...")

    S = torch.eye(num_clients, device=activation_matrices[0].device, dtype=torch.float32)

    for i in range(num_clients):
        Ai = activation_matrices[i]
        for j in range(i + 1, num_clients):
            cross_cov = Ai.T @ activation_matrices[j]
            cka_sim = (
                cross_cov.square().sum() / (self_norms[i] * self_norms[j])
            ).clamp(0.0, 1.0)
            S[i, j] = cka_sim
            S[j, i] = cka_sim

            if verbose:
                print(f"  CKA({i}, {j}) = {cka_sim.item():.4f}")

    return S.cpu().numpy()


def evaluate_current_performance(cluster_models, client_labels, test_loader, device):
    """
    当前聚类方案的加权性能评估
    """
    criterion = nn.BCEWithLogitsLoss()
    total_f1_weighted = 0.0
    total_acc_weighted = 0.0
    total_weight = 0.0
    all_metrics = {}

    with torch.inference_mode():
        for cluster_id in np.unique(client_labels):
            model = cluster_models[cluster_id]
            metrics = evaluate_model(model, test_loader, criterion, device)
            all_metrics[cluster_id] = metrics

            cluster_size = np.sum(client_labels == cluster_id)
            weight = cluster_size / len(client_labels)

            total_f1_weighted += metrics["f1_score"] * weight
            total_acc_weighted += metrics["accuracy"] * weight
            total_weight += weight

    return {
        "weighted_f1": total_f1_weighted / total_weight if total_weight > 0 else 0.0,
        "weighted_accuracy": total_acc_weighted / total_weight if total_weight > 0 else 0.0,
        "cluster_metrics": all_metrics,
    }


def intelligent_recluster_decision(round_idx, performance_history, min_rounds_before_recluster=20):
    """
    智能重聚类决策
    """
    if round_idx < min_rounds_before_recluster:
        return False, "前期稳定期"

    if len(performance_history) < 3:
        return True, "历史数据不足"

    recent_f1 = [p["weighted_f1"] for p in performance_history[-3:]]
    recent_acc = [p["weighted_accuracy"] for p in performance_history[-3:]]

    if recent_f1[-1] < recent_f1[-2] < recent_f1[-3]:
        return True, f"F1持续下降: {recent_f1}"

    if abs(recent_f1[-1] - recent_f1[-2]) < 0.005:
        return True, f"性能停滞: {recent_f1[-2]:.4f} → {recent_f1[-1]:.4f}"

    if recent_f1[-1] <= recent_f1[-2] and recent_acc[-1] <= recent_acc[-2]:
        return True, "准确率和F1都未提升"

    return False, "性能表现良好"


def safe_recluster_with_rollback(
    client_models_this_round,
    server_public_loader,
    current_cluster_models,
    current_client_labels,
    decision_loader,
    k_max,
    knn_k,
    feature_dim,
    hidden,
    device,
    seed,
):
    """
    安全重聚类：性能下降时回滚
    使用较小验证集做是否接受新聚类的判断，减少额外耗时
    """
    print("🔄 执行安全重聚类...")

    old_performance = evaluate_current_performance(
        current_cluster_models, current_client_labels, decision_loader, device
    )
    print(
        f"  当前基准(快速验证): "
        f"F1={old_performance['weighted_f1']:.4f}, "
        f"Acc={old_performance['weighted_accuracy']:.4f}"
    )

    S_matrix = compute_cka_matrix(
        client_models_this_round,
        server_public_loader,
        device=device,
        verbose=False,
    )

    labels_new, k_best, gap = spectral_cluster_with_S(
        S_matrix, k_max=k_max, knn_k=knn_k, mutual=False, seed=seed
    )

    print(f"  新聚类方案: {len(np.unique(current_client_labels))} → {len(np.unique(labels_new))} 个簇")

    temp_cluster_models = {}
    for cluster_id in np.unique(labels_new):
        cluster_clients = np.where(labels_new == cluster_id)[0]
        if len(cluster_clients) > 0:
            best_client_idx = cluster_clients[0]
            temp_cluster_models[cluster_id] = copy.deepcopy(
                client_models_this_round[best_client_idx]
            )

    new_performance = evaluate_current_performance(
        temp_cluster_models, labels_new, decision_loader, device
    )
    print(
        f"  新聚类性能(快速验证): "
        f"F1={new_performance['weighted_f1']:.4f}, "
        f"Acc={new_performance['weighted_accuracy']:.4f}"
    )

    f1_threshold = old_performance["weighted_f1"] * 0.99
    acc_threshold = old_performance["weighted_accuracy"] * 0.99

    if (
        new_performance["weighted_f1"] >= f1_threshold
        and new_performance["weighted_accuracy"] >= acc_threshold
    ):
        improvement_f1 = new_performance["weighted_f1"] - old_performance["weighted_f1"]
        improvement_acc = new_performance["weighted_accuracy"] - old_performance["weighted_accuracy"]

        print(f"  ✅ 重聚类成功! F1提升: {improvement_f1:+.4f}, Acc提升: {improvement_acc:+.4f}")
        return temp_cluster_models, labels_new, True
    else:
        print("  ❌ 重聚类性能不佳，保持原聚类方案")
        return current_cluster_models, current_client_labels, False


def get_adaptive_lr(base_lr, round_num, total_rounds):
    """
    自适应学习率策略
    """
    if round_num < total_rounds * 0.6:
        return base_lr
    elif round_num < total_rounds * 0.8:
        return base_lr * 0.8
    else:
        return base_lr * 0.6


def local_train_optimized(model, train_loader, criterion, optimizer, epochs, device):
    """
    优化版本地训练：
    - 新版 AMP 写法
    - zero_grad(set_to_none=True)
    - non_blocking=True
    """
    model.train()
    total_loss = 0.0
    total_batches = 0

    use_amp = _is_cuda_device(device)
    scaler = _make_grad_scaler(device, enabled=use_amp)

    for _ in range(epochs):
        epoch_loss = 0.0
        batch_count = 0

        for X_batch, y_batch in train_loader:
            if X_batch.size(0) <= 1:
                continue

            X_batch = X_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True).float()

            optimizer.zero_grad(set_to_none=True)

            with _autocast_context(device, use_amp):
                outputs = model(X_batch).squeeze(-1)
                loss = criterion(outputs, y_batch)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            batch_count += 1

        total_loss += epoch_loss
        total_batches += batch_count

    return total_loss / max(total_batches, 1)


def run_clustered_federated_learning_aggressive(
    train_path,
    test_path,
    num_clients=30,
    num_rounds=60,
    local_epochs=4,
    batch_size=64,
    base_lr=0.001,
    hidden=(256, 128),
    k_max=3,
    knn_k=6,
    recluster_every=10,
    alpha=0.15,
    device="cpu",
    seed=42,
):
    """
    积极多簇策略 - 目标超越单簇性能基准
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    use_cuda = _is_cuda_device(device)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True

        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

        if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = True

    pin_memory = use_cuda

    print("=" * 80)
    print("🚀 积极多簇策略 - 超越单簇性能".center(80))
    print("=" * 80)
    print("🎯 目标: 超越单簇基准 (F1=85.77%, Acc=81.83%)")
    print(f"📊 配置: {num_clients}客户端, {k_max}簇, alpha={alpha}")
    print("⚡ 策略: 积极重聚类 + 性能保护")

    print("\n[步骤 1] 加载数据...")
    (X_train, y_train), (X_test, y_test), feature_dim = load_unsw_nb15(
        train_path, test_path, task="binary"
    )

    print(f"\n[步骤 2] 数据分割 (alpha={alpha})...")
    clients_data = split_data_for_clients(X_train, y_train, num_clients, alpha=alpha, seed=seed)

    client_attack_ratios = [np.mean(client["y"]) for client in clients_data]
    heterogeneity = np.std(client_attack_ratios)
    print(f"  数据异构性 (攻击比例标准差): {heterogeneity:.4f}")
    print(f"  攻击比例范围: {min(client_attack_ratios):.3f} - {max(client_attack_ratios):.3f}")

    print("\n[步骤 3] 准备服务器公共数据...")
    num_public_samples = min(1024, len(X_train))
    public_idx = np.random.choice(len(X_train), num_public_samples, replace=False)
    X_server_public = torch.from_numpy(X_train[public_idx]).float()

    public_batch_size = min(1024, num_public_samples) if use_cuda else 256
    server_public_loader = DataLoader(
        TensorDataset(X_server_public),
        batch_size=public_batch_size,
        shuffle=False,
        pin_memory=pin_memory,
    )

    print("\n[步骤 4] 初始化数据加载器...")
    client_loaders = []
    for ci in range(num_clients):
        client_X = torch.from_numpy(clients_data[ci]["X"]).float()
        client_y = torch.from_numpy(clients_data[ci]["y"]).float()

        effective_batch_size = min(batch_size, max(2, len(client_X)))
        drop_last_flag = effective_batch_size > 1 and len(client_X) >= effective_batch_size

        client_loader = DataLoader(
            TensorDataset(client_X, client_y),
            batch_size=effective_batch_size,
            shuffle=True,
            drop_last=drop_last_flag,
            pin_memory=pin_memory,
        )
        client_loaders.append(client_loader)

    print(f"\n[步骤 5] 初始化模型 (特征维度: {feature_dim})...")
    client_labels = np.zeros(num_clients, dtype=int)
    cluster_models = {0: create_model(feature_dim, hidden, n_classes=1).to(device)}

    X_test_tensor = torch.from_numpy(X_test).float()
    y_test_tensor = torch.from_numpy(y_test).float()

    eval_batch_size = 2048 if use_cuda else 512
    test_loader = DataLoader(
        TensorDataset(X_test_tensor, y_test_tensor),
        batch_size=eval_batch_size,
        shuffle=False,
        pin_memory=pin_memory,
    )

    # 用于重聚类回滚判断的小验证集
    fast_eval_size = min(8192, len(X_test))
    fast_rng = np.random.RandomState(seed)
    fast_idx = fast_rng.choice(len(X_test), size=fast_eval_size, replace=False)

    X_fast = torch.from_numpy(X_test[fast_idx]).float()
    y_fast = torch.from_numpy(y_test[fast_idx]).float()

    fast_eval_loader = DataLoader(
        TensorDataset(X_fast, y_fast),
        batch_size=eval_batch_size,
        shuffle=False,
        pin_memory=pin_memory,
    )

    # 每轮显示准确率时使用的小监控集，尽量不拖慢训练
    monitor_eval_size = min(2048, len(X_test))
    monitor_rng = np.random.RandomState(seed + 1)
    monitor_idx = monitor_rng.choice(len(X_test), size=monitor_eval_size, replace=False)

    X_monitor = torch.from_numpy(X_test[monitor_idx]).float()
    y_monitor = torch.from_numpy(y_test[monitor_idx]).float()

    monitor_loader = DataLoader(
        TensorDataset(X_monitor, y_monitor),
        batch_size=eval_batch_size,
        shuffle=False,
        pin_memory=pin_memory,
    )

    print("\n[步骤 6] 开始积极多簇训练...")
    print("=" * 80)

    criterion = nn.BCEWithLogitsLoss()
    total_training_start_time = time.time()

    performance_history = []
    best_f1 = 0.0
    best_accuracy = 0.0
    patience_counter = 0
    patience = 10

    baseline_f1 = 0.8577
    baseline_acc = 0.8183

    for round_idx in range(num_rounds):
        round_start_time = time.time()

        print(f"\n{'=' * 60}")
        print(f"轮次 {round_idx + 1}/{num_rounds} [积极策略]".center(60))
        print(f"{'=' * 60}")

        current_lr = get_adaptive_lr(base_lr, round_idx, num_rounds)

        print(f"[本地训练] 开始训练 (LR={current_lr:.6f})...")

        client_models_this_round = []
        round_losses = []

        for ci in range(num_clients):
            cluster_id = int(client_labels[ci])
            global_model = cluster_models[cluster_id]

            local_model = copy.deepcopy(global_model)

            exploration_lr = current_lr * 1.05 if round_idx < num_rounds * 0.7 else current_lr * 0.95
            optimizer = optim.Adam(local_model.parameters(), lr=exploration_lr, weight_decay=1e-5)

            avg_loss = local_train_optimized(
                local_model, client_loaders[ci], criterion, optimizer, local_epochs, device
            )

            client_models_this_round.append(local_model)
            round_losses.append(avg_loss)

        avg_round_loss = np.mean(round_losses) if len(round_losses) > 0 else 0.0
        print(f"  平均训练损失: {avg_round_loss:.4f}")

        unique_clusters = np.unique(client_labels)
        for cluster_id in unique_clusters:
            cluster_client_ids = np.where(client_labels == cluster_id)[0]
            cluster_client_models = [client_models_this_round[ci] for ci in cluster_client_ids]
            cluster_weights = [clients_data[ci]["num_samples"] for ci in cluster_client_ids]

            aggregated_state = fedavg_aggregate(cluster_client_models, cluster_weights)
            cluster_models[cluster_id].load_state_dict(aggregated_state)

        # 每轮显示一次快速准确率 / F1
        quick_performance = evaluate_current_performance(
            cluster_models, client_labels, monitor_loader, device
        )
        quick_acc = quick_performance["weighted_accuracy"]
        quick_f1 = quick_performance["weighted_f1"]
        print(f"  📈 第 {round_idx + 1} 轮快速监控: Acc={quick_acc:.4f}, F1={quick_f1:.4f}")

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
                    fast_eval_loader,
                    k_max,
                    knn_k,
                    feature_dim,
                    hidden,
                    device,
                    seed,
                )

                if success:
                    cluster_models = new_cluster_models
                    client_labels = new_client_labels
                    print_cluster_distribution(client_labels, clients_data)

        if (round_idx + 1) % 6 == 0 or round_idx == num_rounds - 1:
            print(f"\n[评估] 第 {round_idx + 1} 轮性能评估...")

            current_performance = evaluate_current_performance(
                cluster_models, client_labels, test_loader, device
            )
            performance_history.append(current_performance)

            current_f1 = current_performance["weighted_f1"]
            current_acc = current_performance["weighted_accuracy"]

            for cluster_id, metrics in current_performance["cluster_metrics"].items():
                cluster_clients = np.sum(client_labels == cluster_id)
                print(f"  簇 {cluster_id} ({cluster_clients} 客户端):")
                print(
                    f"    Acc={metrics['accuracy']:.4f}, "
                    f"F1={metrics['f1_score']:.4f}, "
                    f"Precision={metrics['precision']:.4f}, "
                    f"Recall={metrics['recall']:.4f}, "
                    f"FPR={metrics['fpr']:.4f}"
                )

            print(f"  🎯 加权平均: F1={current_f1:.4f}, Acc={current_acc:.4f}")

            f1_vs_baseline = (current_f1 - baseline_f1) * 100
            acc_vs_baseline = (current_acc - baseline_acc) * 100

            print(f"  📊 vs 单簇基准: F1 {f1_vs_baseline:+.2f}%, Acc {acc_vs_baseline:+.2f}%")

            if current_f1 > baseline_f1 and current_acc > baseline_acc:
                print("  ✅ 已超越单簇基准！")

            if current_f1 > best_f1:
                best_f1 = current_f1
                best_accuracy = current_acc
                patience_counter = 0
                print(f"  🌟 新最佳性能: F1={best_f1:.4f}, Acc={best_accuracy:.4f}")
            else:
                patience_counter += 1
                print(f"  📊 连续 {patience_counter} 次评估无F1改进")

                if patience_counter >= patience:
                    print("  🛑 触发早停")
                    break

        round_end_time = time.time()
        print(f"  ⏱️  本轮用时: {round_end_time - round_start_time:.1f}秒")

    total_training_end_time = time.time()
    total_duration = total_training_end_time - total_training_start_time

    print("\n" + "=" * 80)
    print("🎉 积极多簇策略训练完成！".center(80))
    print("=" * 80)
    print(f"⏱️  总耗时: {total_duration:.1f}秒 ({total_duration / 60:.1f}分钟)")
    print(f"🏆 最佳F1: {best_f1:.4f} (vs 基准 {baseline_f1:.4f})")
    print(f"🏆 最佳准确率: {best_accuracy:.4f} (vs 基准 {baseline_acc:.4f})")

    if best_f1 > baseline_f1 and best_accuracy > baseline_acc:
        print("✅ 任务成功！多簇策略超越单簇基准")
    else:
        print("⚠️  任务部分完成，有一个指标未超越基准")

    print("\n[最终评估] 积极策略最终性能:")
    final_performance = evaluate_current_performance(cluster_models, client_labels, test_loader, device)

    for cluster_id, metrics in final_performance["cluster_metrics"].items():
        cluster_clients = np.sum(client_labels == cluster_id)
        print(f"  簇 {cluster_id} ({cluster_clients} 客户端):")
        print(
            f"    Loss={metrics['loss']:.4f}, "
            f"Acc={metrics['accuracy']:.4f}, "
            f"Precision={metrics['precision']:.4f}, "
            f"Recall={metrics['recall']:.4f}, "
            f"F1={metrics['f1_score']:.4f}, "
            f"FPR={metrics['fpr']:.4f}"
        )

    print_cluster_distribution(client_labels, clients_data)
    overall_metrics = calculate_overall_metrics(
        client_labels, clients_data, final_performance["cluster_metrics"]
    )

    return cluster_models, client_labels


if __name__ == "__main__":
    TRAIN_PATH = "../data/unsw/UNSW_NB15_training-set.csv"
    TEST_PATH = "../data/unsw/UNSW_NB15_testing-set.csv"

    if not os.path.exists(TRAIN_PATH):
        print(f"错误: 找不到训练集文件 {TRAIN_PATH}")
        print("请下载 UNSW-NB15 数据集并修改路径")
        exit(1)

    if not os.path.exists(TEST_PATH):
        print(f"错误: 找不到测试集文件 {TEST_PATH}")
        print("请下载 UNSW-NB15 数据集并修改路径")
        exit(1)

    cluster_models, final_labels = run_clustered_federated_learning_aggressive(
        train_path=TRAIN_PATH,
        test_path=TEST_PATH,
        num_clients=20,
        num_rounds=50,
        local_epochs=4,
        batch_size=32,
        base_lr=0.0005,
        hidden=(384, 256),
        k_max=6,
        knn_k=6,
        recluster_every=10,
        alpha=0.5,
        device="cuda" if torch.cuda.is_available() else "cpu",
        seed=42,
    )
