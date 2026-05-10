import numpy as np
from sklearn.cluster import KMeans


def knn_affinity(S, k=6, mutual=False):
    """
    从相似度矩阵构建 KNN 亲和图

    参数:
        S: [n, n] 相似度矩阵
        k: KNN 邻居数
        mutual: 是否使用互邻图

    返回:
        A: [n, n] 稀疏亲和矩阵
    """
    n = S.shape[0]
    A = np.zeros((n, n))

    for i in range(n):
        # 找到 k 个最相似的邻居（不包括自己）
        neighbors = np.argsort(S[i])[::-1][1:k + 1]
        A[i, neighbors] = S[i, neighbors]

    if mutual:
        # 互邻图：只有当 i 和 j 互为邻居时才连接
        A = np.minimum(A, A.T)
    else:
        # 对称化
        A = (A + A.T) / 2

    return A


def laplacian(A):
    """
    计算归一化拉普拉斯矩阵

    参数:
        A: [n, n] 亲和矩阵

    返回:
        L: [n, n] 归一化拉普拉斯矩阵
    """
    # 度矩阵
    D = np.diag(np.sum(A, axis=1))

    # 归一化拉普拉斯: L = I - D^(-1/2) @ A @ D^(-1/2)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(D) + 1e-12))
    L = np.eye(len(A)) - D_inv_sqrt @ A @ D_inv_sqrt

    return L


def choose_k_by_eigengap(L, k_max=6):
    """
    通过特征间隙选择最优簇数

    参数:
        L: 拉普拉斯矩阵
        k_max: 最大簇数

    返回:
        k_best: 最优簇数
        max_gap: 最大特征间隙
    """
    # 计算特征值
    eigenvalues = np.linalg.eigvalsh(L)
    eigenvalues = np.sort(eigenvalues)

    # 计算特征间隙
    gaps = np.diff(eigenvalues[:k_max + 1])

    # 选择最大间隙对应的 k
    k_best = np.argmax(gaps) + 1
    max_gap = gaps[k_best - 1]

    print(f"  特征值: {eigenvalues[:k_max + 1]}")
    print(f"  特征间隙: {gaps}")
    print(f"  最优簇数 k_best = {k_best}, 最大间隙 = {max_gap:.4f}")

    return k_best, max_gap


def spectral_cluster_with_S(S_matrix, k_max=6, knn_k=6, mutual=False, seed=42):
    """
    基于 CKA 相似度矩阵进行谱聚类

    参数:
        S_matrix: [n, n] CKA 相似度矩阵
        k_max: 最大簇数
        knn_k: KNN 邻居数
        mutual: 是否使用互邻图
        seed: 随机种子

    返回:
        labels: 客户端簇标签
        k_best: 最优簇数
        gap: 最大特征间隙
    """
    n_clients = S_matrix.shape[0]

    print(f"\n[谱聚类] 客户端数量: {n_clients}, k_max: {k_max}")

    # 边缘情况处理
    if n_clients <= 2:
        labels = np.zeros(n_clients, dtype=int)
        return labels, 1, 0.0

    # 1. 构建 KNN 亲和图
    print(f"[谱聚类] 构建 KNN 亲和图 (k={knn_k}, mutual={mutual})...")
    A = knn_affinity(S_matrix, k=knn_k, mutual=mutual)

    # 2. 计算拉普拉斯矩阵
    print("[谱聚类] 计算归一化拉普拉斯矩阵...")
    L = laplacian(A)

    # 3. 选择最优簇数
    print("[谱聚类] 通过特征间隙选择最优簇数...")
    k_best, gap = choose_k_by_eigengap(L, k_max=min(k_max, n_clients - 1))

    # 4. 特征值分解
    print(f"[谱聚类] 特征值分解，取前 {k_best} 个特征向量...")
    eigenvalues, eigenvectors = np.linalg.eigh(L)
    order = np.argsort(eigenvalues)
    U = eigenvectors[:, order[:k_best]]

    # 5. 归一化特征向量
    U = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-12)

    # 6. KMeans 聚类
    print(f"[谱聚类] 在嵌入空间进行 KMeans (k={k_best})...")
    kmeans = KMeans(n_clusters=k_best, n_init=10, random_state=seed)
    labels = kmeans.fit_predict(U)

    return labels, k_best, gap
