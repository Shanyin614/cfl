import numpy as np
import torch


def compute_cka(A1_matrix, A2_matrix):
    """
    计算两个激活矩阵之间的 CKA (Centered Kernel Alignment) 相似度

    参数:
        A1_matrix: [N_samples, D_features] - 客户端1的激活矩阵
        A2_matrix: [N_samples, D_features] - 客户端2的激活矩阵

    返回:
        cka_value: CKA 相似度 (0到1之间)

    公式:
        K1 = A1^T @ A1  (线性核)
        K2 = A2^T @ A2
        H = I - (1/n) * ones(n, n)  (中心化矩阵)
        HSIC(K1, K2) = (1/(n-1)^2) * trace(K1 @ H @ K2 @ H)
        CKA = HSIC(K1, K2) / sqrt(HSIC(K1, K1) * HSIC(K2, K2))
    """
    # 确保输入是 numpy 数组
    if isinstance(A1_matrix, torch.Tensor):
        A1_matrix = A1_matrix.cpu().numpy()
    if isinstance(A2_matrix, torch.Tensor):
        A2_matrix = A2_matrix.cpu().numpy()

    # 计算线性核矩阵 K = X^T @ X
    # K 的维度是 [D_features, D_features]
    K1 = A1_matrix.T @ A1_matrix
    K2 = A2_matrix.T @ A2_matrix

    # 获取维度 n (特征维度)
    n_cka = K1.shape[0]

    # 边缘情况处理
    if n_cka <= 1:
        return 0.0

    # 构建中心化矩阵 H = I - (1/n) * 1 * 1^T
    H = np.eye(n_cka) - (1.0 / n_cka) * np.ones((n_cka, n_cka))

    # 计算 HSIC
    divisor = (n_cka - 1) ** 2
    if divisor == 0:
        return 0.0

    # HSIC(K1, K2) = (1/(n-1)^2) * trace(K1 @ H @ K2 @ H)
    hsic_k1k2 = (1.0 / divisor) * np.trace(K1 @ H @ K2 @ H)
    hsic_k1k1 = (1.0 / divisor) * np.trace(K1 @ H @ K1 @ H)
    hsic_k2k2 = (1.0 / divisor) * np.trace(K2 @ H @ K2 @ H)

    # CKA 归一化
    denominator = np.sqrt(hsic_k1k1 * hsic_k2k2)
    if denominator == 0 or np.isnan(denominator):
        return 0.0

    cka_val = hsic_k1k2 / denominator

    # 确保 CKA 值在 [0, 1] 范围内
    cka_val = np.clip(cka_val, 0.0, 1.0)

    return float(cka_val)


@torch.no_grad()
def get_client_activation_matrix(model, data_loader, device='cpu'):
    """
    获取客户端模型在数据集上的激活矩阵

    参数:
        model: 客户端模型
        data_loader: 数据加载器
        device: 设备

    返回:
        A_i_l: [N_samples, D_features] - 激活矩阵
    """
    model.eval()
    activations_list = []

    for batch in data_loader:
        if isinstance(batch, (tuple, list)):
            xb = batch[0]
        else:
            xb = batch

        xb = xb.to(device)

        # 提取倒数第二层激活
        feat_matrix = model.features(xb)  # [batch_size, D_features]
        activations_list.append(feat_matrix.cpu().numpy())

    # 堆叠所有批次
    A_i_l = np.vstack(activations_list)  # [N_samples, D_features]

    return A_i_l


def compute_cka_matrix(client_models_list, server_public_loader, device='cpu'):
    """
    计算所有客户端之间的 CKA 相似度矩阵

    参数:
        cluster_models: 簇模型列表
        client_labels: 客户端当前的簇标签
        server_public_loader: 服务器公共数据加载器
        device: 设备

    返回:
        S_matrix: [num_clients, num_clients] - CKA 相似度矩阵
        activation_matrices: 所有客户端的激活矩阵列表
    """
    num_clients = len(client_models_list)

    print("\n[CKA] 提取客户端激活矩阵...")
    activation_matrices = []

    for ci in range(num_clients):
        model = client_models_list[ci]

        # 获取激活矩阵
        A_i_l = get_client_activation_matrix(model, server_public_loader, device)
        activation_matrices.append(A_i_l)

        print(f"  客户端 {ci} : 激活矩阵形状 {A_i_l.shape}")

    print("\n[CKA] 计算相似度矩阵...")
    S_matrix = np.zeros((num_clients, num_clients))

    for i in range(num_clients):
        for j in range(i, num_clients):
            cka_sim = compute_cka(activation_matrices[i], activation_matrices[j])
            S_matrix[i, j] = cka_sim
            S_matrix[j, i] = cka_sim  # 对称矩阵

            if i != j:
                print(f"  CKA({i}, {j}) = {cka_sim:.4f}")

    return S_matrix
