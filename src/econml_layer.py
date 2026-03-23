from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from econml.dml import CausalForestDML
from sklearn.linear_model import LogisticRegression

from .config import PipelineConfig
from .data import PreparedData


@dataclass
class EconMLResult:
    treatment_mapping: Dict[str, int]
    cate_scores: pd.DataFrame
    summary: pd.DataFrame
    model: CausalForestDML


def _make_treatment_mapping(control_name: str, treatment_groups: List[str]) -> Dict[str, int]:
    mapping = {control_name: 0}
    for idx, arm in enumerate(treatment_groups, start=1):
        mapping[arm] = idx
    return mapping


def fit_econml_layer(
    data: PreparedData,
    cfg: PipelineConfig,
    treatment_groups: List[str],
) -> EconMLResult:
    mapping = _make_treatment_mapping(cfg.control_name, treatment_groups)
    t_train_int = pd.Series(data.t_train).map(mapping).to_numpy()

    model = CausalForestDML(
        model_y=LogisticRegression(max_iter=5000),
        model_t=LogisticRegression(max_iter=5000),
        discrete_outcome=True,
        discrete_treatment=True,
        n_estimators=cfg.econml_n_estimators,
        min_samples_leaf=cfg.econml_min_samples_leaf,
        max_depth=cfg.econml_max_depth,
        random_state=cfg.random_state,
        n_jobs=-1,
    )
    model.fit(data.y_train, t_train_int, X=data.X_train)

    n_test = data.X_test.shape[0]
    zeros = np.zeros(n_test, dtype=int)
    cate_scores = {}
    summary_rows = []

    rng = np.random.default_rng(cfg.random_state)
    ci_sample_size = min(cfg.ci_sample_size, n_test)
    ci_idx = rng.choice(n_test, size=ci_sample_size, replace=False)
    x_ci = data.X_test[ci_idx]

    for arm in treatment_groups:
        code = mapping[arm]
        t_arm = np.full(n_test, code, dtype=int)
        effect = model.effect(data.X_test, T0=zeros, T1=t_arm).reshape(-1)
        cate_scores[f"econml_uplift_{arm}"] = effect

        t_arm_ci = np.full(ci_sample_size, code, dtype=int)
        ci_low, ci_high = model.effect_interval(
            x_ci,
            T0=np.zeros(ci_sample_size, dtype=int),
            T1=t_arm_ci,
            alpha=cfg.ci_alpha,
        )
        summary_rows.append(
            {
                "arm": arm,
                "mean_cate": float(effect.mean()),
                "std_cate": float(effect.std(ddof=1)),
                "ci_low_mean": float(np.mean(ci_low)),
                "ci_high_mean": float(np.mean(ci_high)),
                "ci_positive_share": float(np.mean(ci_low > 0)),
                "ci_sample_size": int(ci_sample_size),
            }
        )

    return EconMLResult(
        treatment_mapping=mapping,
        cate_scores=pd.DataFrame(cate_scores),
        summary=pd.DataFrame(summary_rows),
        model=model,
    )
