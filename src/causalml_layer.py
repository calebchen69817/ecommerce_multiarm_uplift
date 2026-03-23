from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
from causalml.inference.meta import BaseTClassifier
from xgboost import XGBClassifier

from .config import PipelineConfig
from .data import PreparedData


@dataclass
class CausalMLResult:
    treatment_groups: List[str]
    uplift_scores: pd.DataFrame
    model: BaseTClassifier


def _effective_scale_pos_weight(y_train: np.ndarray) -> float:
    """Use a moderate positive-class weight to avoid over-correction."""
    pos = float(np.sum(y_train == 1))
    neg = float(np.sum(y_train == 0))
    ratio = neg / max(pos, 1.0)
    return float(np.clip(np.sqrt(ratio), 1.0, 3.0))


def fit_causalml_layer(data: PreparedData, cfg: PipelineConfig) -> CausalMLResult:
    learner = XGBClassifier(
        n_estimators=280,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        max_delta_step=1,
        scale_pos_weight=_effective_scale_pos_weight(data.y_train),
        random_state=cfg.random_state,
        n_jobs=-1,
    )
    model = BaseTClassifier(learner=learner, control_name=cfg.control_name)
    model.fit(data.X_train, data.t_train, data.y_train)

    uplift = model.predict(data.X_test)
    treatment_groups = [str(arm) for arm in model.t_groups]
    score_cols = [f"uplift_{arm}" for arm in treatment_groups]
    uplift_scores = pd.DataFrame(uplift, columns=score_cols)

    return CausalMLResult(
        treatment_groups=treatment_groups,
        uplift_scores=uplift_scores,
        model=model,
    )
