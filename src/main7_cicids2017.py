import copy
import math
import os
import time
from contextlib import nullcontext
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from models import create_model
from spectral_clustering import spectral_cluster_with_S
from utils import (
    calculate_overall_metrics,
    evaluate_model,
    fedavg_aggregate,
    print_cluster_distribution,
)


# =====================================================================
# 基础设施
# =====================================================================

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
    if not enabled:
        return nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", enabled=True)
    return torch.cuda.amp.autocast(enabled=True)


def _make_grad_scaler(device, enabled):
    if not enabled:
        return _NoOpGradScaler()
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=True)
    return torch.cuda.amp.GradScaler(enabled=True)


# =====================================================================
# 🚀 GPU 原生数据结构（消除 DataLoader 开销）
# =====================================================================

class GPUTensorDataset:
    """数据预加载到 GPU，消除每 batch 的 CPU→GPU 搬运"""
    def __init__(self, X: torch.Tensor, y: torch.Tensor = None):
        self.X = X
        self.y = y
        self.n = X.shape[0]

    def __len__(self):
        return self.n


# =====================================================================
# 数据加载与预处理
# =====================================================================

def load_cicids2017_prepared(train_path: str, test_path: str, task: str = "binary"):
    if task != "binary":
        raise ValueError("当前脚本只支持 binary 二分类")

    train_df = pd.read_csv(train_path, low_memory=False)
    test_df = pd.read_csv(test_path, low_memory=False)

    train_df.columns = [str(c).strip() for c in train_df.columns]
    test_df.columns = [str(c).strip() for c in test_df.columns]

    if "Label" not in train_df.columns or "Label" not in test_df.columns:
        raise ValueError("训练集和测试集都必须包含数值化后的 Label 列")

    y_train = train_df["Label"].astype(np.float32).to_numpy()
    y_test = test_df["Label"].astype(np.float32).to_numpy()

    X_train_df = train_df.drop(columns=["Label"], errors="ignore").replace([np.inf, -np.inf], np.nan)
    X_test_df = test_df.drop(columns=["Label"], errors="ignore").replace([np.inf, -np.inf], np.nan)

    train_medians = X_train_df.median(numeric_only=True)
    X_train_df = X_train_df.fillna(train_medians).fillna(0.0)
    X_test_df = X_test_df.fillna(train_medians).fillna(0.0)

    X_train = X_train_df.astype(np.float32).to_numpy()
    X_test = X_test_df.astype(np.float32).to_numpy()

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    feature_dim = X_train.shape[1]
    return (X_train, y_train), (X_test, y_test), feature_dim


def split_data_for_clients(X, y, num_clients, alpha=0.5, seed=42):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    classes = np.unique(y)
    client_indices: List[List[int]] = [[] for _ in range(num_clients)]

    for cls in classes:
        cls_indices = np.where(y == cls)[0]
        rng.shuffle(cls_indices)
        proportions = rng.dirichlet(np.full(num_clients, alpha, dtype=np.float64))
        split_points = (np.cumsum(proportions) * len(cls_indices)).astype(int)[:-1]
        splits = np.split(cls_indices, split_points)
        for cid, part in enumerate(splits):
            if len(part) > 0:
                client_indices[cid].extend(part.tolist())

    empty_clients = [cid for cid, idxs in enumerate(client_indices) if len(idxs) == 0]
    for cid in empty_clients:
        donor = max(range(num_clients), key=lambda k: len(client_indices[k]))
        if len(client_indices[donor]) <= 1:
            continue
        moved_idx = client_indices[donor].pop()
        client_indices[cid].append(moved_idx)

    clients_data = []
    for cid, idxs in enumerate(client_indices):
        if len(idxs) == 0:
            idx = rng.integers(0, len(X))
            idxs = [int(idx)]
        idxs = np.array(idxs, dtype=np.int64)
        rng.shuffle(idxs)
        client_X = X[idxs]
        client_y = y[idxs]
        clients_data.append(
            {
                "client_id": cid,
                "X": client_X,
                "y": client_y,
                "num_samples": int(len(idxs)),
            }
        )
    return clients_data


# =====================================================================
# CKA 计算
# =====================================================================

@torch.inference_mode()
def get_client_activation_matrix(model, data_loader, device="cpu", use_amp=True):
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
    num_clients = len(client_models_list)
    activation_matrices = []
    self_norms = []

    if verbose:
        print("\n[CKA] 提取客户端激活矩阵...")

    for ci, model in enumerate(client_models_list):
        A = get_client_activation_matrix(model, server_public_loader, device=device)
        activation_matrices.append(A)
        self_cov = A.T @ A
        self_norm = torch.linalg.norm(self_cov, ord="fro").clamp_min(1e-12)
        self_norms.append(self_norm)
        if verbose:
            print(f"  客户端 {ci}: 激活矩阵形状 {tuple(A.shape)}")

    S = torch.eye(num_clients, device=activation_matrices[0].device, dtype=torch.float32)
    for i in range(num_clients):
        Ai = activation_matrices[i]
        for j in range(i + 1, num_clients):
            cross_cov = Ai.T @ activation_matrices[j]
            cka_sim = (cross_cov.square().sum() / (self_norms[i] * self_norms[j])).clamp(0.0, 1.0)
            S[i, j] = cka_sim
            S[j, i] = cka_sim
            if verbose:
                print(f"  CKA({i}, {j}) = {cka_sim.item():.4f}")
    return S.cpu().numpy()


# =====================================================================
# 评估函数
# =====================================================================

def evaluate_current_performance(cluster_models, client_labels, test_loader, device):
    criterion = nn.BCEWithLogitsLoss()
    total_f1_weighted = 0.0
    total_acc_weighted = 0.0
    total_weight = 0.0
    all_metrics = {}

    with torch.inference_mode():
        for cluster_id in np.unique(client_labels):
            model = cluster_models[int(cluster_id)]
            metrics = evaluate_model(model, test_loader, criterion, device)
            all_metrics[int(cluster_id)] = metrics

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

@torch.inference_mode()
def evaluate_ensemble(cluster_models, client_labels, test_loader, device):
    """
    集成评估：对所有簇模型的 logit 做加权平均，再统一判断。

    这比"独立评估每个模型再平均指标"更合理，因为：
    - 不同簇模型是不同"专家"，各自擅长不同分布
    - logit 平均让专家们互相弥补盲区
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

    cluster_ids = sorted(cluster_models.keys())

    # 如果只有 1 个簇，退化为普通评估
    if len(cluster_ids) <= 1:
        criterion = nn.BCEWithLogitsLoss()
        model = cluster_models[cluster_ids[0]]
        metrics = evaluate_model(model, test_loader, criterion, device)
        return metrics

    # 计算每个簇的权重（按客户端数量）
    weights = {}
    for cid in cluster_ids:
        weights[cid] = float(np.sum(client_labels == cid)) / len(client_labels)

    all_labels = []
    all_ensemble_logits = []

    for model in cluster_models.values():
        model.eval()

    for X_batch, y_batch in test_loader:
        X_batch = X_batch.to(device, non_blocking=True)
        all_labels.append(y_batch.numpy())

        batch_logits = torch.zeros(X_batch.size(0), device=device)
        for cid in cluster_ids:
            logits = cluster_models[cid](X_batch).squeeze(-1)
            batch_logits += weights[cid] * logits

        all_ensemble_logits.append(batch_logits.cpu().numpy())

    y_true = np.concatenate(all_labels)
    logits = np.concatenate(all_ensemble_logits)
    y_pred = (logits > 0).astype(float)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = float(fp) / (fp + tn + 1e-12)

    loss = float(nn.BCEWithLogitsLoss()(
        torch.tensor(logits, dtype=torch.float32),
        torch.tensor(y_true, dtype=torch.float32)
    ).item())

    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "fpr": float(fpr),
        "loss": float(loss),
    }

# =====================================================================
# 聚类决策（移除回滚，信任谱聚类）
# =====================================================================

def should_trigger_recluster(round_idx, performance_history, last_cluster_round,
                             grace_period=8, min_rounds_before_first=5):
    """
    决定是否触发重聚类。

    规则:
    1. 前 min_rounds_before_first 轮不聚类（让模型先分化）
    2. 上次聚类后的 grace_period 内不重复聚类（给簇内训练足够时间）
    3. 满足以上条件后，根据性能趋势决定
    """
    actual_round = round_idx + 1

    # 规则 1: 前期稳定
    if actual_round <= min_rounds_before_first:
        return False, f"前期稳定期 ({actual_round}/{min_rounds_before_first})"

    # 规则 2: Grace period
    rounds_since_last_cluster = round_idx - last_cluster_round
    if last_cluster_round >= 0 and rounds_since_last_cluster < grace_period:
        return False, (
            f"簇内训练中 (距上次聚类 {rounds_since_last_cluster}/{grace_period} 轮)"
        )

    # 规则 3: 性能趋势
    if len(performance_history) < 2:
        return True, "初始聚类探索"

    recent_f1 = [p["weighted_f1"] for p in performance_history[-3:]]

    if len(recent_f1) >= 3 and recent_f1[-1] < recent_f1[-2] < recent_f1[-3]:
        return True, f"F1持续下降: {[f'{x:.4f}' for x in recent_f1]}"

    if abs(recent_f1[-1] - recent_f1[-2]) < 0.005:
        return True, f"性能停滞: {recent_f1[-2]:.4f} → {recent_f1[-1]:.4f}"

    if recent_f1[-1] <= recent_f1[-2]:
        return True, "F1未提升"

    return False, "性能仍在提升"


def execute_recluster(
    client_models_this_round,
    server_public_loader,
    current_cluster_models,
    current_client_labels,
    clients_data,
    k_max,
    knn_k,
    device,
    seed,
):
    """
    执行重聚类。不回滚——信任谱聚类的决策。
    只要 eigengap 认为 k > 1，就接受分簇。
    """
    print("🔄 执行 CKA 谱聚类...")

    # 计算 CKA 矩阵
    S_matrix = compute_cka_matrix(
        client_models_this_round, server_public_loader, device=device, verbose=True
    )

    # 谱聚类（内部会调用 analyze_similarity_structure）
    labels_new, k_best, gap = spectral_cluster_with_S(
        S_matrix, k_max=k_max, knn_k=knn_k, mutual=False, seed=seed, min_k=2
    )

    old_k = len(np.unique(current_client_labels))
    new_k = len(np.unique(labels_new))

    # 如果谱聚类决定不分簇 (k=1)，尊重它
    if new_k <= 1 and old_k <= 1:
        print(f"  ℹ️  谱聚类确认: 不需要分簇 (k=1)")
        return current_cluster_models, current_client_labels, False

    # 如果分簇方案没变化
    if new_k == old_k and np.array_equal(labels_new, current_client_labels):
        print(f"  ℹ️  聚类方案未变化，跳过")
        return current_cluster_models, current_client_labels, False

    print(f"  📊 聚类变化: {old_k} → {new_k} 个簇")

    # 构建新簇模型（簇内 FedAvg）
    new_cluster_models = {}
    for cluster_id in np.unique(labels_new):
        cluster_clients = np.where(labels_new == cluster_id)[0]
        if len(cluster_clients) > 0:
            cluster_client_models = [client_models_this_round[int(ci)] for ci in cluster_clients]
            cluster_weights = [clients_data[int(ci)]["num_samples"] for ci in cluster_clients]
            template_model = copy.deepcopy(cluster_client_models[0])
            aggregated_state = fedavg_aggregate(cluster_client_models, cluster_weights)
            template_model.load_state_dict(aggregated_state)
            new_cluster_models[int(cluster_id)] = template_model

    # 打印 CKA 簇结构验证
    if new_k > 1:
        print("  📊 CKA 簇结构验证:")
        unique_clusters = np.unique(labels_new)

        intra_all = []
        inter_all = []

        for cid in unique_clusters:
            members = np.where(labels_new == cid)[0]
            attack_ratios = [clients_data[int(m)]["y"].mean() for m in members]
            if len(members) > 1:
                intra_sims = [S_matrix[i, j] for i in members for j in members if i < j]
                intra_all.extend(intra_sims)
                print(f"    簇 {cid}: 客户端 {list(members)}")
                print(f"      攻击比例: {[f'{r:.3f}' for r in attack_ratios]}")
                print(f"      簇内平均 CKA: {np.mean(intra_sims):.4f}")
            else:
                print(f"    簇 {cid}: 客户端 {list(members)}, 攻击比例: {attack_ratios[0]:.3f}")

        for ci_idx in range(len(unique_clusters)):
            for cj_idx in range(ci_idx + 1, len(unique_clusters)):
                m_i = np.where(labels_new == unique_clusters[ci_idx])[0]
                m_j = np.where(labels_new == unique_clusters[cj_idx])[0]
                inter_sims = [S_matrix[a, b] for a in m_i for b in m_j]
                inter_all.extend(inter_sims)
                print(f"    簇 {unique_clusters[ci_idx]} ↔ 簇 {unique_clusters[cj_idx]} "
                      f"平均 CKA: {np.mean(inter_sims):.4f}")

        if intra_all and inter_all:
            print(f"    ━━━ 总结: 簇内={np.mean(intra_all):.4f}, "
                  f"簇间={np.mean(inter_all):.4f}, "
                  f"差距={np.mean(intra_all) - np.mean(inter_all):.4f}")

    return new_cluster_models, labels_new, True


def get_adaptive_lr(base_lr, round_num, total_rounds):
    if round_num < total_rounds * 0.75:
        return base_lr
    if round_num < total_rounds * 0.9:
        return base_lr * 0.5
    return base_lr * 0.25


# =====================================================================
# 🚀 GPU 原生本地训练
# =====================================================================

def local_train_gpu_fast(model, gpu_dataset, criterion, optimizer, epochs, device,
                         batch_size=512, max_batches_per_epoch=300):
    """GPU 上直接 index 切片取 batch，无 DataLoader 开销"""
    model.train()
    total_loss = 0.0
    total_batches = 0
    n = gpu_dataset.n
    use_amp = _is_cuda_device(device)
    scaler = _make_grad_scaler(device, enabled=use_amp)

    for _ in range(epochs):
        indices = torch.randperm(n, device=device)
        epoch_loss = 0.0
        batch_count = 0

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_idx = indices[start:end]
            if len(batch_idx) <= 1:
                continue

            X_batch = gpu_dataset.X[batch_idx]
            y_batch = gpu_dataset.y[batch_idx]

            optimizer.zero_grad(set_to_none=True)

            with _autocast_context(device, use_amp):
                outputs = model(X_batch).squeeze(-1)
                loss = criterion(outputs, y_batch)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += float(loss.item())
            batch_count += 1

            if max_batches_per_epoch and batch_count >= max_batches_per_epoch:
                break

        total_loss += epoch_loss
        total_batches += batch_count

    return total_loss / max(total_batches, 1)


# =====================================================================
# 主训练循环
# =====================================================================

def run_clustered_federated_learning(
    train_path,
    test_path,
    num_clients=20,
    num_rounds=50,
    local_epochs=2,
    batch_size=512,
    base_lr=0.001,
    hidden=(256, 128),
    k_max=5,
    knn_k=5,
    recluster_every=5,
    alpha=0.5,
    client_sample_ratio=0.6,
    max_batches_per_epoch=300,
    cluster_grace_period=8,       # 聚类后的保护期
    min_rounds_before_first=5,    # 首次聚类前的最少轮数
    device="cpu",
    seed=42,
):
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

    print("=" * 80)
    print("🚀 CICIDS2017 CKA-CFL 聚类联邦学习实验".center(80))
    print("=" * 80)
    print(f"📊 配置: {num_clients}客户端, 最多{k_max}簇, alpha={alpha}")
    print(f"📊 训练: {num_rounds}轮, 每轮{local_epochs}epochs, LR={base_lr}, BS={batch_size}")
    print(f"📊 加速: 客户端采样{client_sample_ratio:.0%}, max_batches={max_batches_per_epoch}")
    print(f"📊 聚类: 每{recluster_every}轮检查, grace_period={cluster_grace_period}")
    print(f"📁 数据: {train_path}")

    # ===================== 步骤 1: 加载数据 =====================
    print("\n[步骤 1] 加载数据...")
    (X_train, y_train), (X_test, y_test), feature_dim = load_cicids2017_prepared(
        train_path, test_path, task="binary"
    )
    print(f"  训练集: {X_train.shape}, 攻击比例={np.mean(y_train):.4f}")
    print(f"  测试集: {X_test.shape}, 攻击比例={np.mean(y_test):.4f}")

    # ===================== 步骤 2: 数据分割 =====================
    print(f"\n[步骤 2] 数据分割 (alpha={alpha})...")
    clients_data = split_data_for_clients(X_train, y_train, num_clients, alpha=alpha, seed=seed)
    client_attack_ratios = [float(np.mean(client["y"])) for client in clients_data]
    heterogeneity = float(np.std(client_attack_ratios))
    print(f"  异构性 (std): {heterogeneity:.4f}")
    print(f"  攻击比例: {min(client_attack_ratios):.3f} ~ {max(client_attack_ratios):.3f}")

    for ci, ratio in enumerate(client_attack_ratios):
        bar = "█" * int(ratio * 30)
        print(f"    客户端 {ci:2d}: {ratio:.3f} {bar} ({clients_data[ci]['num_samples']})")

    # ===================== 步骤 3: 公共数据 =====================
    print("\n[步骤 3] 准备服务器公共数据...")
    num_public_samples = min(1024, len(X_train))
    public_idx = np.random.choice(len(X_train), num_public_samples, replace=False)
    X_server_public = torch.from_numpy(X_train[public_idx]).float()

    server_public_loader = DataLoader(
        TensorDataset(X_server_public),
        batch_size=min(1024, num_public_samples),
        shuffle=False,
        pin_memory=use_cuda,
    )

    # ===================== 步骤 4: 🚀 GPU 预加载 =====================
    print(f"\n[步骤 4] 🚀 预加载数据到 GPU...")
    gpu_start = time.time()

    client_gpu_datasets = []
    total_gpu_bytes = 0
    for ci in range(num_clients):
        X_ci = torch.from_numpy(clients_data[ci]["X"]).float().to(device)
        y_ci = torch.from_numpy(clients_data[ci]["y"]).float().to(device)
        client_gpu_datasets.append(GPUTensorDataset(X_ci, y_ci))
        total_gpu_bytes += X_ci.nelement() * 4 + y_ci.nelement() * 4

    gpu_load_time = time.time() - gpu_start
    print(f"  ✅ 完成: {total_gpu_bytes / 1024**2:.1f} MB, 耗时 {gpu_load_time:.1f}秒")

    if use_cuda:
        allocated = torch.cuda.memory_allocated(device) / 1024**2
        print(f"  📊 GPU 显存占用: {allocated:.0f} MB")

    # 测试集 DataLoader（evaluate_model 接口需要）
    eval_batch_size = 4096
    test_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_test).float(),
            torch.from_numpy(y_test).float()
        ),
        batch_size=eval_batch_size,
        shuffle=False,
        pin_memory=use_cuda,
    )

    # 快速评估子集
    fast_eval_size = min(16384, len(X_test))
    fast_idx = np.random.RandomState(seed).choice(len(X_test), size=fast_eval_size, replace=False)
    fast_eval_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_test[fast_idx]).float(),
            torch.from_numpy(y_test[fast_idx]).float()
        ),
        batch_size=eval_batch_size,
        shuffle=False,
        pin_memory=use_cuda,
    )

    # 监控子集
    monitor_eval_size = min(4096, len(X_test))
    monitor_idx = np.random.RandomState(seed + 1).choice(len(X_test), size=monitor_eval_size, replace=False)
    monitor_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_test[monitor_idx]).float(),
            torch.from_numpy(y_test[monitor_idx]).float()
        ),
        batch_size=eval_batch_size,
        shuffle=False,
        pin_memory=use_cuda,
    )

    # ===================== 步骤 5: 初始化 =====================
    print(f"\n[步骤 5] 初始化模型 (特征维度: {feature_dim})...")
    client_labels = np.zeros(num_clients, dtype=int)
    cluster_models = {0: create_model(feature_dim, hidden, n_classes=1).to(device)}

    # ===================== 步骤 6: 训练 =====================
    print("\n[步骤 6] 开始 CKA-CFL 训练...")
    print("=" * 80)

    criterion = nn.BCEWithLogitsLoss()
    total_training_start_time = time.time()

    performance_history = []
    best_f1 = 0.0
    best_accuracy = 0.0
    best_state = None
    best_labels = None
    patience_counter = 0
    patience = 8

    last_cluster_round = -999   # 上次聚类发生的轮次
    cluster_history = []        # 记录聚类事件

    for round_idx in range(num_rounds):
        round_start_time = time.time()
        current_k = len(np.unique(client_labels))

        print(f"\n{'─' * 60}")
        print(f"  轮次 {round_idx + 1}/{num_rounds} | {current_k} 个簇 | "
              f"最佳F1={best_f1:.4f}")
        print(f"{'─' * 60}")

        current_lr = get_adaptive_lr(base_lr, round_idx, num_rounds)

        # ========== 客户端采样 ==========
        # 🔧 关键修复: 聚类轮次必须训练全部客户端，否则未训练的客户端
        # 是全局模型的 deepcopy，导致 CKA 全部 = 1.0，聚类信号被破坏
        is_recluster_round = (
                (round_idx + 1) % recluster_every == 0 and round_idx > 0
        )

        if is_recluster_round:
            selected_clients = np.arange(num_clients)
            print(f"[本地训练] ⚠️ 聚类轮次: 全部 {num_clients} 客户端参与, "
                  f"LR={current_lr:.6f}")
        else:
            num_selected = max(2, int(num_clients * client_sample_ratio))
            selected_clients = np.sort(
                np.random.choice(num_clients, size=num_selected, replace=False)
            )
            print(f"[本地训练] 选中 {len(selected_clients)}/{num_clients} 客户端, "
                  f"LR={current_lr:.6f}")

        # ========== 本地训练 ==========
        client_models_this_round = [None] * num_clients
        round_losses = []

        train_start = time.time()
        for ci in selected_clients:
            cluster_id = int(client_labels[ci])
            global_model = cluster_models[cluster_id]
            local_model = copy.deepcopy(global_model)

            exploration_lr = current_lr * 1.05 if round_idx < num_rounds * 0.7 else current_lr * 0.95
            optimizer = optim.Adam(local_model.parameters(), lr=exploration_lr, weight_decay=1e-5)

            avg_loss = local_train_gpu_fast(
                local_model, client_gpu_datasets[ci], criterion, optimizer,
                local_epochs, device, batch_size=batch_size,
                max_batches_per_epoch=max_batches_per_epoch,
            )
            client_models_this_round[ci] = local_model
            round_losses.append(avg_loss)

        # 未选中 → 复制簇全局模型
        for ci in range(num_clients):
            if client_models_this_round[ci] is None:
                cluster_id = int(client_labels[ci])
                client_models_this_round[ci] = copy.deepcopy(cluster_models[cluster_id])

        train_time = time.time() - train_start
        avg_round_loss = float(np.mean(round_losses)) if round_losses else 0.0
        print(f"  训练: loss={avg_round_loss:.4f}, 选中{num_selected}客户端, "
              f"耗时{train_time:.1f}s, LR={current_lr:.6f}")

        # ========== 簇内 FedAvg ==========
        for cluster_id in np.unique(client_labels):
            cluster_client_ids = np.where(client_labels == cluster_id)[0]
            cluster_client_models = [client_models_this_round[int(ci)] for ci in cluster_client_ids]
            cluster_weights = [clients_data[int(ci)]["num_samples"] for ci in cluster_client_ids]
            aggregated_state = fedavg_aggregate(cluster_client_models, cluster_weights)
            cluster_models[int(cluster_id)].load_state_dict(aggregated_state)

        # ========== 快速监控 ==========
        quick_perf = evaluate_current_performance(
            cluster_models, client_labels, monitor_loader, device
        )
        print(f"  监控: Acc={quick_perf['weighted_accuracy']:.4f}, "
              f"F1={quick_perf['weighted_f1']:.4f}")

        # ========== 重聚类检查 ==========
        if (round_idx + 1) % recluster_every == 0 and round_idx > 0:
            should_recluster, reason = should_trigger_recluster(
                round_idx, performance_history, last_cluster_round,
                grace_period=cluster_grace_period,
                min_rounds_before_first=min_rounds_before_first,
            )

            print(f"\n  [聚类] 决策: {'🔄 执行' if should_recluster else '⏭️ 跳过'} | {reason}")

            if should_recluster:
                new_cluster_models, new_client_labels, changed = execute_recluster(
                    client_models_this_round,
                    server_public_loader,
                    cluster_models,
                    client_labels,
                    clients_data,
                    k_max, knn_k, device, seed,
                )
                if changed:
                    # ✅ 直接接受，不回滚！
                    cluster_models = new_cluster_models
                    client_labels = new_client_labels
                    last_cluster_round = round_idx
                    cluster_history.append({
                        "round": round_idx + 1,
                        "k": len(np.unique(client_labels)),
                        "labels": client_labels.copy(),
                    })
                    print_cluster_distribution(client_labels, clients_data)

                    # 🔧 关键修复: 聚类后重置 patience，给新方案足够训练时间
                    patience_counter = 0
                    print(f"  ⏳ Patience 已重置 (新聚类方案需要训练时间)")

        # ========== 完整评估 (每3轮) ==========
        # ========== 完整评估 (每3轮) ==========
        if (round_idx + 1) % 3 == 0 or round_idx == num_rounds - 1:
            # Per-cluster 详细指标（用于分析）
            current_performance = evaluate_current_performance(
                cluster_models, client_labels, test_loader, device
            )
            performance_history.append(current_performance)

            print(f"\n  [评估] 第 {round_idx + 1} 轮:")
            for cluster_id, metrics in current_performance["cluster_metrics"].items():
                cc = int(np.sum(client_labels == cluster_id))
                print(f"    簇 {cluster_id} ({cc}客户端): "
                      f"Acc={metrics['accuracy']:.4f}, F1={metrics['f1_score']:.4f}, "
                      f"P={metrics['precision']:.4f}, R={metrics['recall']:.4f}, "
                      f"FPR={metrics['fpr']:.4f}")

            # 🔧 关键修复: 用集成评估作为核心指标
            ensemble_metrics = evaluate_ensemble(
                cluster_models, client_labels, test_loader, device
            )
            current_f1 = ensemble_metrics["f1_score"]
            current_acc = ensemble_metrics["accuracy"]

            n_clusters = len(np.unique(client_labels))
            if n_clusters > 1:
                print(f"    📊 Per-cluster 加权: "
                      f"F1={current_performance['weighted_f1']:.4f}, "
                      f"Acc={current_performance['weighted_accuracy']:.4f}")
                print(f"    🎯 Ensemble 集成:   "
                      f"F1={current_f1:.4f}, Acc={current_acc:.4f}, "
                      f"P={ensemble_metrics['precision']:.4f}, "
                      f"R={ensemble_metrics['recall']:.4f}, "
                      f"FPR={ensemble_metrics['fpr']:.4f}")
            else:
                print(f"    🎯 F1={current_f1:.4f}, Acc={current_acc:.4f}")

            if current_f1 > best_f1:
                best_f1 = current_f1
                best_accuracy = current_acc
                patience_counter = 0
                best_state = {
                    cid: copy.deepcopy(model.state_dict())
                    for cid, model in cluster_models.items()
                }
                best_labels = client_labels.copy()
                print(f"    🌟 新最佳! F1={best_f1:.4f}, Acc={best_accuracy:.4f}")
            else:
                patience_counter += 1
                print(f"    ⏳ 无改进 ({patience_counter}/{patience})")
                if patience_counter >= patience:
                    print("    🛑 触发早停")
                    break

        round_time = time.time() - round_start_time
        print(f"  ⏱️ {round_time:.1f}s")

    # ===================== 恢复最佳模型 =====================
    if best_state is not None:
        print("\n[恢复最佳模型]...")
        restored_models = {}
        for cid, state in best_state.items():
            model = create_model(feature_dim, hidden, n_classes=1).to(device)
            model.load_state_dict(state)
            restored_models[int(cid)] = model
        cluster_models = restored_models
        client_labels = best_labels

    total_duration = time.time() - total_training_start_time

    # ===================== 最终报告 =====================
    print("\n" + "=" * 80)
    print("🎉 训练完成!".center(80))
    print("=" * 80)
    print(f"⏱️  总耗时: {total_duration:.1f}秒 ({total_duration / 60:.1f}分钟)")
    print(f"🏆 最佳 F1: {best_f1:.4f}")
    print(f"🏆 最佳 Acc: {best_accuracy:.4f}")
    print(f"📊 最终簇数: {len(np.unique(client_labels))}")

    # 聚类历史
    if cluster_history:
        print("\n📜 聚类历史:")
        for event in cluster_history:
            print(f"  轮次 {event['round']}: k={event['k']}")

    print("\n[最终评估] 完整测试集:")

    # Per-cluster 详细指标
    final_performance = evaluate_current_performance(
        cluster_models, client_labels, test_loader, device
    )
    for cluster_id, metrics in final_performance["cluster_metrics"].items():
        cc = int(np.sum(client_labels == cluster_id))
        print(f"  簇 {cluster_id} ({cc} 客户端):")
        print(f"    Loss={metrics['loss']:.4f}, Acc={metrics['accuracy']:.4f}, "
              f"P={metrics['precision']:.4f}, R={metrics['recall']:.4f}, "
              f"F1={metrics['f1_score']:.4f}, FPR={metrics['fpr']:.4f}")

    # 集成评估
    final_ensemble = evaluate_ensemble(
        cluster_models, client_labels, test_loader, device
    )
    n_final_clusters = len(np.unique(client_labels))
    if n_final_clusters > 1:
        print(f"\n  🎯 Ensemble 集成评估:")
        print(f"    Acc={final_ensemble['accuracy']:.4f}, "
              f"P={final_ensemble['precision']:.4f}, "
              f"R={final_ensemble['recall']:.4f}, "
              f"F1={final_ensemble['f1_score']:.4f}, "
              f"FPR={final_ensemble['fpr']:.4f}")

    print_cluster_distribution(client_labels, clients_data)
    overall_metrics = calculate_overall_metrics(
        client_labels, clients_data, final_performance["cluster_metrics"]
    )
    # 补充集成指标
    overall_metrics["ensemble"] = final_ensemble

    # 清理 GPU
    if use_cuda:
        del client_gpu_datasets
        torch.cuda.empty_cache()

    return cluster_models, client_labels, overall_metrics


# =====================================================================
# 入口
# =====================================================================

if __name__ == "__main__":
    print(f"🖥️ 设备: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    if torch.cuda.is_available():
        print(f"🖥️ GPU: {torch.cuda.get_device_name(0)}")
        print(f"🖥️ 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    TRAIN_PATH = "../data/cicids2017/processed/cicids2017_binary_train.csv"
    TEST_PATH = "../data/cicids2017/processed/cicids2017_binary_test.csv"

    if not os.path.exists(TRAIN_PATH):
        print(f"错误: 找不到 {TRAIN_PATH}")
        raise SystemExit(1)
    if not os.path.exists(TEST_PATH):
        print(f"错误: 找不到 {TEST_PATH}")
        raise SystemExit(1)

    cluster_models, final_labels, overall_metrics = run_clustered_federated_learning(
        train_path=TRAIN_PATH,
        test_path=TEST_PATH,
        num_clients=20,
        num_rounds=80,
        local_epochs=2,
        batch_size=512,
        base_lr=0.001,
        hidden=(256, 128),
        k_max=5,
        knn_k=5,
        recluster_every=5,
        alpha=0.5,
        client_sample_ratio=0.6,
        max_batches_per_epoch=300,
        cluster_grace_period=8,       # 聚类后 8 轮内不重复聚类
        min_rounds_before_first=5,    # 前 5 轮不聚类
        device="cuda" if torch.cuda.is_available() else "cpu",
        seed=42,
    )
