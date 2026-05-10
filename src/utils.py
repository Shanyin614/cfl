import numpy as np
import torch
import copy


def fedavg_aggregate(client_models, client_weights=None):
    """
    FedAvg 聚合算法（完整修复版）

    参数:
        client_models: 客户端模型列表
        client_weights: 客户端权重（样本数比例）

    返回:
        global_state_dict: 聚合后的全局模型参数
    """
    if len(client_models) == 0:
        raise ValueError("客户端模型列表为空")

    # 归一化权重
    if client_weights is None:
        client_weights = [1.0 / len(client_models)] * len(client_models)
    else:
        total_weight = sum(client_weights)
        if total_weight == 0:
            client_weights = [1.0 / len(client_models)] * len(client_models)
        else:
            client_weights = [w / total_weight for w in client_weights]

    # 获取第一个模型的参数作为模板
    global_state_dict = {}
    first_state_dict = client_models[0].state_dict()

    # 分类参数：需要聚合的 vs 需要跳过的
    for key in first_state_dict.keys():
        param = first_state_dict[key]

        # 跳过 BatchNorm 的 num_batches_tracked（Long 类型）
        if 'num_batches_tracked' in key:
            global_state_dict[key] = param.clone()
            continue

        # 对其他参数进行加权平均
        # 初始化为零
        global_state_dict[key] = torch.zeros_like(param, dtype=torch.float32)

    # 加权平均聚合
    for client_model, weight in zip(client_models, client_weights):
        client_state_dict = client_model.state_dict()

        for key in global_state_dict.keys():
            # 跳过 num_batches_tracked
            if 'num_batches_tracked' in key:
                continue

            # 转换为 float 类型进行计算
            client_param = client_state_dict[key]
            global_state_dict[key] += weight * client_param.float()

    # 将参数转换回原始类型
    for key in global_state_dict.keys():
        if 'num_batches_tracked' not in key:
            original_dtype = first_state_dict[key].dtype
            global_state_dict[key] = global_state_dict[key].to(original_dtype)

    return global_state_dict


# def evaluate_model(model, data_loader, criterion, device='cpu'):
#     """
#     评估模型性能，返回一个包含所有关键指标的字典。
#     """
#     model.eval()
#     total_loss = 0.0
#
#     # 初始化 TP, FP, TN, FN 计数器
#     tp, fp, tn, fn = 0, 0, 0, 0
#     total_samples = 0
#
#     with torch.no_grad():
#         for X_batch, y_batch in data_loader:
#             X_batch, y_batch = X_batch.to(device), y_batch.to(device)
#
#             # 确保 y_batch 是正确的形状 [batch_size, 1]
#             y_batch = y_batch.view(-1, 1).float()
#
#             outputs = model(X_batch)
#             loss = criterion(outputs, y_batch)
#             total_loss += loss.item() * len(y_batch)
#
#             # 获取预测结果 (0 或 1)
#             predictions = (torch.sigmoid(outputs) > 0.5).float()
#
#             # 累积 TP, FP, TN, FN
#             # (pred == 1) & (true == 1) -> TP
#             tp += ((predictions == 1) & (y_batch == 1)).sum().item()
#             # (pred == 1) & (true == 0) -> FP
#             fp += ((predictions == 1) & (y_batch == 0)).sum().item()
#             # (pred == 0) & (true == 0) -> TN
#             tn += ((predictions == 0) & (y_batch == 0)).sum().item()
#             # (pred == 0) & (true == 1) -> FN
#             fn += ((predictions == 0) & (y_batch == 1)).sum().item()
#
#             total_samples += len(y_batch)
#
#     # 为避免除以零，加上一个极小值 epsilon
#     epsilon = 1e-12
#
#     # 计算各项指标
#     accuracy = (tp + tn) / (total_samples + epsilon)
#     precision = tp / (tp + fp + epsilon)
#     recall = tp / (tp + fn + epsilon)  # Recall is also True Positive Rate (TPR)
#     f1_score = 2 * (precision * recall) / (precision + recall + epsilon)
#     fpr = fp / (fp + tn + epsilon)  # False Positive Rate
#     avg_loss = total_loss / (total_samples + epsilon)
#
#     # 将所有结果打包成字典返回
#     metrics = {
#         'loss': avg_loss,
#         'accuracy': accuracy,
#         'precision': precision,
#         'recall': recall,
#         'f1_score': f1_score,
#         'fpr': fpr
#     }
#
#     return metrics
def evaluate_model(model, data_loader, criterion, device='cpu'):
    """
    评估模型性能

    改动:
    - y_batch 不再 view(-1, 1)，改为 .float() 保持 [batch_size]
    - outputs 统一 squeeze(-1) 为 [batch_size]
    - 与训练时的 shape 处理保持一致
    """
    model.eval()
    total_loss = 0.0
    tp, fp, tn, fn = 0, 0, 0, 0
    total_samples = 0

    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device).float()          # ← 原: y_batch.view(-1, 1).float()

            outputs = model(X_batch).squeeze(-1)           # ← 原: model(X_batch)，无 squeeze
            loss = criterion(outputs, y_batch)
            total_loss += loss.item() * len(y_batch)

            predictions = (torch.sigmoid(outputs) > 0.5).float()

            tp += ((predictions == 1) & (y_batch == 1)).sum().item()
            fp += ((predictions == 1) & (y_batch == 0)).sum().item()
            tn += ((predictions == 0) & (y_batch == 0)).sum().item()
            fn += ((predictions == 0) & (y_batch == 1)).sum().item()
            total_samples += len(y_batch)

    epsilon = 1e-12
    accuracy = (tp + tn) / (total_samples + epsilon)
    precision = tp / (tp + fp + epsilon)
    recall = tp / (tp + fn + epsilon)
    f1_score = 2 * (precision * recall) / (precision + recall + epsilon)
    fpr = fp / (fp + tn + epsilon)
    avg_loss = total_loss / (total_samples + epsilon)

    return {
        'loss': avg_loss,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'fpr': fpr
    }

def print_cluster_distribution(client_labels, clients_data):
    """
    打印簇分布情况
    """
    num_clusters = len(np.unique(client_labels))

    print("\n" + "=" * 60)
    print("簇分布情况".center(60))
    print("=" * 60)

    for cluster_id in sorted(np.unique(client_labels)):
        client_ids = np.where(client_labels == cluster_id)[0]
        num_clients = len(client_ids)

        # 统计簇内样本总数和标签分布
        total_samples = 0
        label_counts = {}

        for cid in client_ids:
            client_y = clients_data[cid]['y']
            total_samples += len(client_y)

            for label in np.unique(client_y):
                label_key = int(label)
                if label_key not in label_counts:
                    label_counts[label_key] = 0
                label_counts[label_key] += int(np.sum(client_y == label))

        print(f"\n簇 {cluster_id}:")
        print(f"  客户端数量: {num_clients}")
        print(f"  客户端ID: {list(client_ids)}")
        print(f"  总样本数: {total_samples}")
        print(f"  标签分布: {label_counts}")

        # 计算簇内数据的异质性（标签分布熵）
        if total_samples > 0:
            num_classes = max(label_counts.keys()) + 1
            label_probs = np.array([label_counts.get(i, 0) for i in range(num_classes)], dtype=float) / total_samples
            # 避免 log(0)
            label_probs = label_probs[label_probs > 0]
            if len(label_probs) > 0:
                entropy = -np.sum(label_probs * np.log(label_probs + 1e-12))
                print(f"  标签熵: {entropy:.4f} (越高越异构)")
            else:
                print(f"  标签熵: 0.0000")

    print("=" * 60 + "\n")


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