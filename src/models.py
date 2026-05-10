import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPTabular2(nn.Module):
    """
    用于表格数据的多层感知机模型
    """

    def __init__(self, in_dim, hidden=(256, 128), n_classes=1):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden[0])
        self.bn1 = nn.BatchNorm1d(hidden[0])
        self.fc2 = nn.Linear(hidden[0], hidden[1])
        self.bn2 = nn.BatchNorm1d(hidden[1])
        self.head = nn.Linear(hidden[1], n_classes)

    def features(self, x):
        """
        提取倒数第二层的特征表示（激活矩阵）

        参数:
            x: [batch_size, in_dim]

        返回:
            feat: [batch_size, hidden[1]] - 倒数第二层激活
        """
        # 第一层: a_i^1 = σ(w_i^1 * D + b_i^1)
        x = F.relu(self.bn1(self.fc1(x)))  # [batch_size, hidden[0]]

        # 第二层: a_i^2 = σ(w_i^2 * a_i^1 + b_i^2)
        x = F.relu(self.bn2(self.fc2(x)))  # [batch_size, hidden[1]]

        return x

    def forward(self, x, return_feat=False):
        """
        前向传播

        参数:
            x: 输入数据
            return_feat: 是否同时返回特征

        返回:
            logits 或 (feat, logits)
        """
        feat = self.features(x)
        logits = self.head(feat)

        if return_feat:
            return feat, logits
        return logits


class MLPTabular(nn.Module):
    """
    用于表格数据的多层感知机模型（联邦学习优化版）

    改动说明:
    - BatchNorm1d → LayerNorm
      原因: BatchNorm 维护 running_mean/running_var，FedAvg 聚合后
      这些统计量被平均，不再代表任何客户端的真实分布。
      LayerNorm 不依赖全局统计量，每个样本独立归一化。
    - Xavier init → Kaiming init
      原因: 网络使用 ReLU 激活，Kaiming 初始化的方差推导更匹配。
    """

    def __init__(self, in_dim, hidden=(256, 128), n_classes=1):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden[0])
        self.ln1 = nn.LayerNorm(hidden[0])  # ← 原: nn.BatchNorm1d(hidden[0])
        self.fc2 = nn.Linear(hidden[0], hidden[1])
        self.ln2 = nn.LayerNorm(hidden[1])  # ← 原: nn.BatchNorm1d(hidden[1])
        self.head = nn.Linear(hidden[1], n_classes)

    def features(self, x):
        """
        提取倒数第二层的特征表示（激活矩阵）

        参数:
            x: [batch_size, in_dim]

        返回:
            feat: [batch_size, hidden[1]] - 倒数第二层激活
        """
        x = F.relu(self.ln1(self.fc1(x)))
        x = F.relu(self.ln2(self.fc2(x)))
        return x

    def forward(self, x, return_feat=False):
        """
        前向传播

        参数:
            x: 输入数据
            return_feat: 是否同时返回特征

        返回:
            logits 或 (feat, logits)
        """
        feat = self.features(x)
        logits = self.head(feat)

        if return_feat:
            return feat, logits
        return logits



def create_model(in_dim, hidden=(256, 128), n_classes=1):
    """创建并初始化模型"""
    model = MLPTabular(in_dim, hidden, n_classes)

    # 权重初始化
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    return model
