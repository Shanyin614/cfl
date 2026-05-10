import numpy as np
from sklearn.cluster import KMeans


def knn_affinity(S, k=6, mutual=False):
    n = S.shape[0]
    k = min(k, n - 1)
    A = np.zeros((n, n))

    for i in range(n):
        neighbors = np.argsort(S[i])[::-1][1:k + 1]
        A[i, neighbors] = S[i, neighbors]

    if mutual:
        A = np.minimum(A, A.T)
    else:
        A = (A + A.T) / 2

    np.fill_diagonal(A, 1.0)
    return A


def laplacian(A):
    D_vec = np.sum(A, axis=1)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(D_vec + 1e-12))
    L = np.eye(len(A)) - D_inv_sqrt @ A @ D_inv_sqrt
    return L


def analyze_similarity_structure(S_matrix, high_sim_threshold=0.85, variance_threshold=0.01):
    n = S_matrix.shape[0]
    triu_indices = np.triu_indices(n, k=1)
    pairwise_sims = S_matrix[triu_indices]

    if len(pairwise_sims) == 0:
        return False, "客户端数量不足", {}

    mean_sim = float(np.mean(pairwise_sims))
    std_sim = float(np.std(pairwise_sims))
    min_sim = float(np.min(pairwise_sims))
    max_sim = float(np.max(pairwise_sims))

    stats = {
        "mean": mean_sim, "std": std_sim,
        "min": min_sim, "max": max_sim,
        "range": max_sim - min_sim,
    }

    print(f"  📊 CKA 统计: mean={mean_sim:.4f}, std={std_sim:.4f}, "
          f"min={min_sim:.4f}, max={max_sim:.4f}, range={max_sim - min_sim:.4f}")

    if mean_sim > high_sim_threshold and std_sim < variance_threshold:
        return False, (
            f"模型高度一致 (mean={mean_sim:.4f}>{high_sim_threshold}, "
            f"std={std_sim:.4f}<{variance_threshold})"
        ), stats

    if (max_sim - min_sim) < 0.05:
        return False, (
            f"相似度无差异化 (range={max_sim - min_sim:.4f}<0.05)"
        ), stats

    return True, (
        f"检测到异质性 (std={std_sim:.4f}, range={max_sim - min_sim:.4f})"
    ), stats


def choose_k_by_eigengap(L, k_max=6, min_k=1):
    """
    通过特征间隙选择最优簇数。

    🔧 关键修复: 新增 min_k 参数。
    当 min_k=2 时，跳过 trivial 的 0→λ₂ gap（这个 gap 只代表"图是连通的"，
    不代表"不需要分簇"），从 λ₂→λ₃ 开始搜索最大 gap。
    """
    eigenvalues = np.linalg.eigvalsh(L)
    eigenvalues = np.sort(eigenvalues)

    effective_k_max = min(k_max, len(eigenvalues) - 1)
    if effective_k_max < min_k:
        return min_k, 0.0

    gaps = np.diff(eigenvalues[:effective_k_max + 1])

    print(f"  特征值: {np.round(eigenvalues[:effective_k_max + 1], 6)}")
    print(f"  特征间隙: {np.round(gaps, 6)}")

    # 🔧 从 min_k 对应的位置开始搜索（跳过 trivial gap）
    search_start = max(0, min_k - 1)  # min_k=2 → 从 gaps[1] 开始搜索
    if search_start >= len(gaps):
        print(f"  Eigengap → k = {min_k} (搜索范围不足，使用 min_k)")
        return min_k, 0.0

    # 在 [search_start:] 范围内找最大 gap
    best_offset = np.argmax(gaps[search_start:])
    k_best = search_start + best_offset + 1
    max_gap = gaps[search_start + best_offset]

    print(f"  Eigengap → k = {k_best} (搜索范围: gaps[{search_start}:], min_k={min_k}), gap = {max_gap:.6f}")

    return k_best, max_gap


def spectral_cluster_with_S(S_matrix, k_max=6, knn_k=6, mutual=False, seed=42, min_k=1):
    """
    基于 CKA 相似度矩阵进行谱聚类。

    🔧 新增 min_k 参数:
    - min_k=1 (默认): 允许返回 k=1，包含"是否值得分簇"的前置检查
    - min_k=2: 强制至少分 2 簇，跳过前置检查（调用方已决定要分簇）
    """
    n_clients = S_matrix.shape[0]
    print(f"\n[谱聚类] 客户端数量: {n_clients}, k_max: {k_max}, min_k: {min_k}")

    if n_clients <= 2:
        if min_k >= 2 and n_clients == 2:
            return np.array([0, 1]), 2, 0.0
        return np.zeros(n_clients, dtype=int), 1, 0.0

    # 前置检查：只在 min_k=1 时执行
    if min_k < 2:
        print("[谱聚类] 分析 CKA 相似度结构...")
        should_cluster, reason, stats = analyze_similarity_structure(S_matrix)
        if not should_cluster:
            print(f"  🟢 决策: 不分簇 → {reason}")
            return np.zeros(n_clients, dtype=int), 1, 0.0
        print(f"  🔶 决策: 尝试分簇 → {reason}")
    else:
        print("[谱聚类] 强制分簇模式 (min_k=2)，跳过前置检查")
        # 仍然打印统计信息供参考
        analyze_similarity_structure(S_matrix)

    # 构建 KNN 亲和图
    effective_knn_k = min(knn_k, n_clients - 1)
    print(f"[谱聚类] 构建 KNN 亲和图 (k={effective_knn_k}, mutual={mutual})...")
    A = knn_affinity(S_matrix, k=effective_knn_k, mutual=mutual)

    # 拉普拉斯矩阵
    print("[谱聚类] 计算归一化拉普拉斯矩阵...")
    L = laplacian(A)

    # Eigengap 选 k
    print("[谱聚类] 通过特征间隙选择最优簇数...")
    k_best, gap = choose_k_by_eigengap(
        L, k_max=min(k_max, n_clients - 1), min_k=min_k
    )

    if k_best <= 1:
        print(f"  🟢 Eigengap 确认: k=1，不需要分簇")
        return np.zeros(n_clients, dtype=int), 1, gap

    # 谱嵌入 + KMeans
    print(f"[谱聚类] 特征值分解，取前 {k_best} 个特征向量...")
    eigenvalues, eigenvectors = np.linalg.eigh(L)
    order = np.argsort(eigenvalues)
    U = eigenvectors[:, order[:k_best]]
    U = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-12)

    print(f"[谱聚类] KMeans (k={k_best})...")
    kmeans = KMeans(n_clusters=k_best, n_init=10, random_state=seed)
    labels = kmeans.fit_predict(U)

    for cid in range(k_best):
        members = np.where(labels == cid)[0]
        print(f"  簇 {cid}: 客户端 {list(members)}")

    return labels, k_best, gap
