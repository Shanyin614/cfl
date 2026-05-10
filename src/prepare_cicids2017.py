import argparse
import json
import os
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DEFAULT_FILES = [
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
]

KNOWN_ID_COLS = {
    "Flow ID",
    "Source IP",
    "Source Port",
    "Destination IP",
    "Destination Port",
    "Timestamp",
}


def _strip_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _find_label_col(df: pd.DataFrame) -> str:
    for candidate in ["Label", "label", " Label"]:
        candidate = candidate.strip()
        if candidate in df.columns:
            return candidate
    raise ValueError("未找到标签列 Label")



def _coerce_feature_frame(df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    feat = df.drop(columns=[label_col], errors="ignore").copy()
    feat = feat.drop(columns=[c for c in feat.columns if str(c).strip() in KNOWN_ID_COLS], errors="ignore")

    renamed = {}
    for col in feat.columns:
        stripped = str(col).strip()
        renamed[col] = stripped
    feat = feat.rename(columns=renamed)

    for col in feat.columns:
        if feat[col].dtype == object:
            feat[col] = feat[col].astype(str).str.strip()
            feat[col] = pd.to_numeric(feat[col], errors="coerce")

    feat = feat.replace([np.inf, -np.inf], np.nan)
    feat = feat.dropna(axis=1, how="all")
    return feat



def _load_one_csv(path: str) -> Tuple[pd.DataFrame, np.ndarray]:
    print(f"[读取] {os.path.basename(path)}")
    df = pd.read_csv(path, low_memory=False)
    df = _strip_columns(df)
    label_col = _find_label_col(df)

    y_raw = df[label_col].astype(str).str.strip()
    y = (y_raw != "BENIGN").astype(np.int8).to_numpy()
    feat = _coerce_feature_frame(df, label_col)
    return feat, y



def _align_frames(frames: List[pd.DataFrame]) -> pd.DataFrame:
    union_cols = []
    seen = set()
    for frame in frames:
        for col in frame.columns:
            if col not in seen:
                union_cols.append(col)
                seen.add(col)

    aligned = [frame.reindex(columns=union_cols) for frame in frames]
    merged = pd.concat(aligned, axis=0, ignore_index=True)
    return merged



def _downcast_numeric(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], downcast="float")
        elif pd.api.types.is_integer_dtype(df[col]):
            df[col] = pd.to_numeric(df[col], downcast="integer")
    return df



def prepare_cicids2017(raw_dir: str, out_dir: str, test_size: float, seed: int) -> Tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)

    frames: List[pd.DataFrame] = []
    labels: List[np.ndarray] = []
    present_files = []
    for name in DEFAULT_FILES:
        path = os.path.join(raw_dir, name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"缺少原始文件: {path}")
        feat, y = _load_one_csv(path)
        frames.append(feat)
        labels.append(y)
        present_files.append(name)

    X_df = _align_frames(frames)
    y = np.concatenate(labels, axis=0)

    print(f"[合并] 总样本数: {len(y):,}")
    print(f"[合并] 特征列数: {X_df.shape[1]}")
    print(f"[标签] benign={(y == 0).sum():,}, attack={(y == 1).sum():,}")

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_df,
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y,
    )

    X_train_df = X_train_df.reset_index(drop=True)
    X_test_df = X_test_df.reset_index(drop=True)
    y_train = pd.Series(y_train, name="Label")
    y_test = pd.Series(y_test, name="Label")

    train_medians = X_train_df.median(numeric_only=True)
    X_train_df = X_train_df.fillna(train_medians)
    X_test_df = X_test_df.fillna(train_medians)
    X_train_df = X_train_df.fillna(0.0)
    X_test_df = X_test_df.fillna(0.0)

    X_train_df = _downcast_numeric(X_train_df)
    X_test_df = _downcast_numeric(X_test_df)

    train_df = X_train_df.copy()
    test_df = X_test_df.copy()
    train_df["Label"] = y_train.astype(np.int8)
    test_df["Label"] = y_test.astype(np.int8)

    train_path = os.path.join(out_dir, "cicids2017_binary_train.csv")
    test_path = os.path.join(out_dir, "cicids2017_binary_test.csv")
    meta_path = os.path.join(out_dir, "cicids2017_binary_meta.json")

    print(f"[保存] {train_path}")
    train_df.to_csv(train_path, index=False)
    print(f"[保存] {test_path}")
    test_df.to_csv(test_path, index=False)

    meta = {
        "raw_dir": os.path.abspath(raw_dir),
        "files": present_files,
        "num_rows_total": int(len(y)),
        "num_rows_train": int(len(train_df)),
        "num_rows_test": int(len(test_df)),
        "feature_dim": int(X_train_df.shape[1]),
        "label_mapping": {"BENIGN": 0, "ATTACK": 1},
        "test_size": float(test_size),
        "seed": int(seed),
        "train_label_distribution": {
            "benign": int((train_df["Label"] == 0).sum()),
            "attack": int((train_df["Label"] == 1).sum()),
        },
        "test_label_distribution": {
            "benign": int((test_df["Label"] == 0).sum()),
            "attack": int((test_df["Label"] == 1).sum()),
        },
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[保存] {meta_path}")

    return train_path, test_path



def main() -> None:
    parser = argparse.ArgumentParser(description="将 CICIDS2017 原始 8 个 CSV 生成可直接训练的二分类 train/test 文件")
    parser.add_argument("--raw_dir", required=True, help="8 个原始 CSV 所在目录",default='cka-cfl/data/cicids2017')
    parser.add_argument("--out_dir", required=True, help="输出目录",default='cka-cfl/data/cicids2017')
    parser.add_argument("--test_size", type=float, default=0.2, help="测试集比例，默认 0.2")
    parser.add_argument("--seed", type=int, default=42, help="随机种子，默认 42")
    args = parser.parse_args()

    prepare_cicids2017(args.raw_dir, args.out_dir, args.test_size, args.seed)


if __name__ == "__main__":
    main()
