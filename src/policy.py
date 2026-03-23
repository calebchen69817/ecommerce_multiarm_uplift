from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd


@dataclass
class PolicyResult:
    assignments: pd.DataFrame
    summary: Dict[str, object]


def _ips_value(y: np.ndarray, t_actual: np.ndarray, t_policy: np.ndarray) -> float:
    prop = pd.Series(t_actual).value_counts(normalize=True).to_dict()
    weights = np.array(
        [1.0 / prop[t] if t == a else 0.0 for t, a in zip(t_actual, t_policy)],
        dtype=float,
    )
    return float(np.mean(y * weights))


def build_budget_policy(
    treatment_groups: List[str],
    uplift_scores: pd.DataFrame,
    cost_by_arm: Dict[str, float],
    conversion_value: float,
    budget: float,
    control_name: str,
    t_test: np.ndarray,
    y_test: np.ndarray,
) -> PolicyResult:
    n = uplift_scores.shape[0]
    arms = np.array(treatment_groups)
    uplift_mat = np.column_stack(
        [uplift_scores[f"uplift_{arm}"].to_numpy() for arm in treatment_groups]
    )

    costs = np.array([float(cost_by_arm[arm]) for arm in treatment_groups], dtype=float)
    expected_profit_mat = uplift_mat * conversion_value - costs

    best_idx = np.argmax(expected_profit_mat, axis=1)
    best_arm = arms[best_idx]
    best_uplift = uplift_mat[np.arange(n), best_idx]
    best_profit = expected_profit_mat[np.arange(n), best_idx]
    best_cost = costs[best_idx]

    reco_unconstrained = np.where(best_profit > 0, best_arm, control_name)
    reco_uplift_unconstrained = np.where(best_profit > 0, best_uplift, 0.0)
    reco_profit_unconstrained = np.where(best_profit > 0, best_profit, 0.0)
    reco_cost_unconstrained = np.where(best_profit > 0, best_cost, 0.0)

    candidate_idx = np.where(reco_unconstrained != control_name)[0]
    sort_key = reco_profit_unconstrained[candidate_idx] / np.maximum(
        reco_cost_unconstrained[candidate_idx], 1e-12
    )
    sorted_candidates = candidate_idx[np.argsort(-sort_key)]

    selected = np.zeros(n, dtype=bool)
    spent = 0.0
    for idx in sorted_candidates:
        if spent + reco_cost_unconstrained[idx] <= budget:
            selected[idx] = True
            spent += reco_cost_unconstrained[idx]

    reco_budget = np.full(n, control_name, dtype=object)
    reco_budget[selected] = reco_unconstrained[selected]

    budget_uplift = np.where(selected, reco_uplift_unconstrained, 0.0)
    budget_profit = np.where(selected, reco_profit_unconstrained, 0.0)
    budget_cost = np.where(selected, reco_cost_unconstrained, 0.0)

    assignments = pd.DataFrame(
        {
            "recommended_unconstrained": reco_unconstrained,
            "recommended_budgeted": reco_budget,
            "expected_uplift_unconstrained": reco_uplift_unconstrained,
            "expected_profit_unconstrained": reco_profit_unconstrained,
            "expected_cost_unconstrained": reco_cost_unconstrained,
            "expected_uplift_budgeted": budget_uplift,
            "expected_profit_budgeted": budget_profit,
            "expected_cost_budgeted": budget_cost,
        }
    )

    baseline_control = np.full(n, control_name, dtype=object)
    ips_control = _ips_value(y_test, t_test, baseline_control)
    ips_unconstrained = _ips_value(y_test, t_test, reco_unconstrained)
    ips_budgeted = _ips_value(y_test, t_test, reco_budget)

    summary = {
        "budget": float(budget),
        "conversion_value": float(conversion_value),
        "predicted_unconstrained": {
            "selected_count": int(np.sum(reco_unconstrained != control_name)),
            "expected_total_uplift": float(np.sum(reco_uplift_unconstrained)),
            "expected_total_profit": float(np.sum(reco_profit_unconstrained)),
            "expected_total_cost": float(np.sum(reco_cost_unconstrained)),
            "arm_distribution": pd.Series(reco_unconstrained).value_counts().to_dict(),
        },
        "predicted_budgeted": {
            "selected_count": int(np.sum(reco_budget != control_name)),
            "expected_total_uplift": float(np.sum(budget_uplift)),
            "expected_total_profit": float(np.sum(budget_profit)),
            "expected_total_cost": float(np.sum(budget_cost)),
            "arm_distribution": pd.Series(reco_budget).value_counts().to_dict(),
        },
        "ips_estimates": {
            "policy_unconstrained": ips_unconstrained,
            "policy_budgeted": ips_budgeted,
            "all_control": ips_control,
            "uplift_unconstrained_vs_control": ips_unconstrained - ips_control,
            "uplift_budgeted_vs_control": ips_budgeted - ips_control,
        },
    }
    return PolicyResult(assignments=assignments, summary=summary)
