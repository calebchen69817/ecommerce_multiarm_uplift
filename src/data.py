from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.model_selection import train_test_split

from .config import PipelineConfig


@dataclass
class PreparedData:
    raw_df: pd.DataFrame
    feature_names: List[str]
    treatment_groups: List[str]
    train_idx: np.ndarray
    test_idx: np.ndarray
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    t_train: np.ndarray
    t_test: np.ndarray


def resolve_data_path(cfg: PipelineConfig) -> Path:
    """Return a local CSV path. Prefer user-provided path, else download from Kaggle."""
    if cfg.local_data_path:
        local_path = Path(cfg.local_data_path).expanduser().resolve()
        if not local_path.exists():
            raise FileNotFoundError(f"local_data_path does not exist: {local_path}")
        return local_path

    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "kagglehub is required for automatic download. "
            "Install it or pass --data-path."
        ) from exc

    dataset_dir = Path(kagglehub.dataset_download(cfg.dataset_id))
    csv_path = dataset_dir / cfg.data_filename
    if csv_path.exists():
        return csv_path

    candidates = sorted(dataset_dir.glob("*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No CSV file found in downloaded dataset directory: {dataset_dir}"
        )
    return candidates[0]


def prepare_data(csv_path: Path, cfg: PipelineConfig) -> PreparedData:
    df = pd.read_csv(csv_path)
    required_cols = {cfg.treatment_col, cfg.outcome_col}
    missing = required_cols.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df.copy()
    df[cfg.treatment_col] = df[cfg.treatment_col].astype(str)
    df[cfg.outcome_col] = df[cfg.outcome_col].astype(int)
    df = df.dropna(subset=[cfg.treatment_col, cfg.outcome_col]).reset_index(drop=True)

    if cfg.control_name not in set(df[cfg.treatment_col]):
        raise ValueError(
            f"Control arm '{cfg.control_name}' is not found in column '{cfg.treatment_col}'."
        )

    feature_df = df.drop(columns=[cfg.treatment_col, cfg.outcome_col]).copy()
    for col in feature_df.columns:
        if is_numeric_dtype(feature_df[col]):
            feature_df[col] = feature_df[col].fillna(feature_df[col].median())
        else:
            feature_df[col] = feature_df[col].fillna("Unknown")
    feature_df = pd.get_dummies(feature_df, drop_first=False)

    y = df[cfg.outcome_col].to_numpy()
    t = df[cfg.treatment_col].to_numpy()
    all_idx = np.arange(len(df))

    stratify_key = (
        df[cfg.treatment_col].astype(str)
        + "__"
        + df[cfg.outcome_col].astype(str)
    )
    train_idx, test_idx = train_test_split(
        all_idx,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=stratify_key,
    )

    X_train = feature_df.iloc[train_idx].to_numpy(dtype=float)
    X_test = feature_df.iloc[test_idx].to_numpy(dtype=float)
    y_train = y[train_idx]
    y_test = y[test_idx]
    t_train = t[train_idx]
    t_test = t[test_idx]

    treatment_groups = [
        arm for arm in sorted(pd.unique(t)) if arm != cfg.control_name
    ]

    return PreparedData(
        raw_df=df,
        feature_names=list(feature_df.columns),
        treatment_groups=treatment_groups,
        train_idx=train_idx,
        test_idx=test_idx,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        t_train=t_train,
        t_test=t_test,
    )
