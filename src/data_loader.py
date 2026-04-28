import pandas as pd
import numpy as np
from scipy.stats import zscore
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler, LabelEncoder, RobustScaler, PowerTransformer
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import TensorDataset



def load_unsw_nb15(train_path, test_path, task="binary"):
    import pandas as pd
    import numpy as np
    from sklearn.preprocessing import OrdinalEncoder, StandardScaler

    # 1) 读取
    train_df = pd.read_csv(train_path, low_memory=False)
    test_df  = pd.read_csv(test_path,  low_memory=False)

    # 2) 统一列名为小写，去空白
    train_df.columns = [c.strip().lower() for c in train_df.columns]
    test_df.columns  = [c.strip().lower()  for c in test_df.columns]

    # 3) 找到标签列/多分类列
    label_col  = "label" if "label" in train_df.columns else train_df.columns[-1]
    attack_col = "attack_cat" if "attack_cat" in train_df.columns else None

    # 4) 构造 y
    if task == "binary" or attack_col is None:
        y_train = train_df[label_col].astype(int).to_numpy()
        y_test  = test_df[label_col].astype(int).to_numpy()
    else:
        y_train_cat = train_df[attack_col].fillna("Normal").astype(str)
        y_test_cat  = test_df[attack_col].fillna("Normal").astype(str)
        # 用训练集类别映射；测试集未见类别 → 新编号
        train_cats = pd.Index(y_train_cat.unique())
        cat_to_id  = {c: i for i, c in enumerate(train_cats)}
        unk_id     = len(train_cats)
        y_train = y_train_cat.map(cat_to_id).to_numpy()
        y_test  = y_test_cat.map(lambda v: cat_to_id.get(v, unk_id)).to_numpy()

    # 5) X
    drop_cols = [c for c in [label_col, attack_col, "id"] if c in train_df.columns]
    X_train = train_df.drop(columns=drop_cols, errors="ignore").copy()
    X_test  = test_df.drop(columns=drop_cols,  errors="ignore").copy()

    # 6) 在编码前先记下“原始数值列/类别列”
    cat_cols = X_train.select_dtypes(include=["object"]).columns.tolist()
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    # 7) 编码类别列（测试集新类别 → -1）
    if cat_cols:
        oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X_train[cat_cols] = oe.fit_transform(X_train[cat_cols].astype(str))
        X_test[cat_cols]  = oe.transform(X_test[cat_cols].astype(str))

    # 8) 缺失值
    X_train = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
    X_test  = X_test.replace([np.inf, -np.inf], np.nan).fillna(0)

    # 9) 仅标准化原始数值列（类别列保持编码值）
    scaler = StandardScaler()
    if num_cols:
        X_train[num_cols] = scaler.fit_transform(X_train[num_cols].astype(float))
        X_test[num_cols]  = scaler.transform(X_test[num_cols].astype(float))

    feature_dim = X_train.shape[1]
    print(f"数据加载完成: 训练 {X_train.shape[0]}×{feature_dim}, 测试 {X_test.shape[0]}")
    return (X_train.to_numpy(dtype=np.float32), y_train), (X_test.to_numpy(dtype=np.float32), y_test), feature_dim



def split_data_for_clients(X, y, num_clients, alpha=0.1, seed=42):
    """
    将数据分割给多个客户端，使用 Dirichlet 分布模拟非IID

    参数:
        X: 特征矩阵
        y: 标签
        num_clients: 客户端数量
        alpha: Dirichlet 参数（越小越非IID）
        seed: 随机种子

    返回:
        clients_data: 列表，每个元素是 (client_X, client_y, client_idx)
    """
    np.random.seed(seed)

    num_samples = len(X)
    num_classes = len(np.unique(y))

    # 为每个类别分配样本到客户端
    clients_idx = [[] for _ in range(num_clients)]

    for k in range(num_classes):
        idx_k = np.where(y == k)[0]
        np.random.shuffle(idx_k)

        # 使用 Dirichlet 分布
        proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
        proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]

        # 分割索引
        idx_splits = np.split(idx_k, proportions)

        for client_id, idx_split in enumerate(idx_splits):
            clients_idx[client_id].extend(idx_split)

    # 为每个客户端创建数据集
    clients_data = []
    for client_id in range(num_clients):
        idx = clients_idx[client_id]
        np.random.shuffle(idx)

        client_X = X[idx]
        client_y = y[idx]

        clients_data.append({
            'X': client_X,
            'y': client_y,
            'idx': idx,
            'num_samples': len(idx)
        })

        print(f"客户端 {client_id}: {len(idx)} 样本, 标签分布: {np.bincount(client_y.astype(int))}")

    return clients_data
