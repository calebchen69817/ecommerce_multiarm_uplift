from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict

import pandas as pd

from .causalml_layer import fit_causalml_layer
from .config import PipelineConfig
from .data import prepare_data, resolve_data_path
from .econml_layer import fit_econml_layer
from .evaluation import evaluate_uplift_by_arm, plot_qini_curves, summarize_model_alignment
from .policy import build_budget_policy


def _validate_cost_map(
    cost_by_arm: Dict[str, float],
    treatment_groups: list[str],
) -> Dict[str, float]:
    missing = [arm for arm in treatment_groups if arm not in cost_by_arm]
    if missing:
        raise ValueError(
            "treatment_cost is missing these arms: "
            + ", ".join(missing)
        )
    return {arm: float(cost_by_arm[arm]) for arm in treatment_groups}


def _build_data_description(df: pd.DataFrame, cfg: PipelineConfig) -> tuple[dict, pd.DataFrame]:
    treatment_dist = df[cfg.treatment_col].value_counts(dropna=False).sort_index()
    outcome_dist = df[cfg.outcome_col].value_counts(dropna=False).sort_index()

    by_arm = (
        df.groupby(cfg.treatment_col)[cfg.outcome_col]
        .agg(["count", "mean", "sum"])
        .rename(columns={"sum": "positive_count", "mean": "positive_rate"})
        .reset_index()
    )
    by_arm["negative_count"] = by_arm["count"] - by_arm["positive_count"]
    by_arm["neg_to_pos_ratio"] = by_arm["negative_count"] / by_arm["positive_count"].clip(
        lower=1
    )
    by_arm["is_outcome_imbalanced"] = by_arm["neg_to_pos_ratio"] > 3.0
    by_arm = by_arm.rename(columns={cfg.treatment_col: "arm"})

    desc = {
        "num_rows": int(df.shape[0]),
        "num_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "missing_by_column": df.isna().sum().to_dict(),
        "treatment_distribution": treatment_dist.to_dict(),
        "treatment_distribution_ratio": (treatment_dist / len(df)).to_dict(),
        "outcome_distribution": outcome_dist.to_dict(),
        "outcome_distribution_ratio": (outcome_dist / len(df)).to_dict(),
        "overall_conversion_rate": float(df[cfg.outcome_col].mean()),
    }
    return desc, by_arm


def run_pipeline(cfg: PipelineConfig) -> None:
    output_dir = Path(cfg.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    data_path = resolve_data_path(cfg)
    data = prepare_data(data_path, cfg)
    cost_by_arm = _validate_cost_map(cfg.treatment_cost, data.treatment_groups)
    data_desc, imbalance_df = _build_data_description(data.raw_df, cfg)

    causal_res = fit_causalml_layer(data, cfg)
    uplift_metrics, qini_curves = evaluate_uplift_by_arm(
        y_test=data.y_test,
        t_test=data.t_test,
        control_name=cfg.control_name,
        treatment_groups=causal_res.treatment_groups,
        uplift_scores=causal_res.uplift_scores,
    )

    econml_res = fit_econml_layer(data, cfg, causal_res.treatment_groups)
    alignment_df, best_arm_agreement = summarize_model_alignment(
        treatment_groups=causal_res.treatment_groups,
        causal_scores=causal_res.uplift_scores,
        econml_scores=econml_res.cate_scores,
    )

    policy_res = build_budget_policy(
        treatment_groups=causal_res.treatment_groups,
        uplift_scores=causal_res.uplift_scores,
        cost_by_arm=cost_by_arm,
        conversion_value=cfg.conversion_value,
        budget=cfg.budget,
        control_name=cfg.control_name,
        t_test=data.t_test,
        y_test=data.y_test,
    )

    test_base = (
        data.raw_df.iloc[data.test_idx]
        .reset_index()
        .rename(columns={"index": "row_id"})
    )
    scored = pd.concat(
        [
            test_base,
            causal_res.uplift_scores.reset_index(drop=True),
            econml_res.cate_scores.reset_index(drop=True),
            policy_res.assignments.reset_index(drop=True),
        ],
        axis=1,
    )

    uplift_metrics.to_csv(output_dir / "arm_uplift_metrics.csv", index=False)
    econml_res.summary.to_csv(output_dir / "econml_summary.csv", index=False)
    alignment_df.to_csv(output_dir / "model_alignment.csv", index=False)
    imbalance_df.to_csv(output_dir / "imbalance_report.csv", index=False)
    scored.to_csv(output_dir / "test_scored.csv", index=False)
    plot_qini_curves(qini_curves, output_dir / "qini_curves.png")
    with (output_dir / "data_description.json").open("w", encoding="utf-8") as f:
        json.dump(data_desc, f, ensure_ascii=False, indent=2)

    run_summary = {
        "config": asdict(cfg),
        "data_path": str(data_path),
        "num_rows": int(data.raw_df.shape[0]),
        "num_train": int(len(data.train_idx)),
        "num_test": int(len(data.test_idx)),
        "treatment_groups": causal_res.treatment_groups,
        "best_arm_agreement_causalml_vs_econml": best_arm_agreement,
        "data_description": data_desc,
        "imbalance_handling": {
            "split_stratification": "treatment + outcome joint strata",
            "causalml_outcome_model": "XGBoost cost-sensitive learner",
            "causalml_scale_pos_weight": "sqrt(neg/pos), clipped to [1, 3]",
            "note": "No over/under-sampling was used; treatment assignment distribution is preserved.",
        },
        "policy_summary": policy_res.summary,
    }
    with (output_dir / "run_summary.json").open("w", encoding="utf-8") as f:
        json.dump(run_summary, f, ensure_ascii=False, indent=2)

    print(f"Data source: {data_path}")
    print(f"Output directory: {output_dir}")
    print("Treatment groups:", ", ".join(causal_res.treatment_groups))
    print("Best-arm agreement (CausalML vs EconML):", round(best_arm_agreement, 4))
    print("Budgeted policy IPS uplift vs control:", round(
        policy_res.summary["ips_estimates"]["uplift_budgeted_vs_control"], 6
    ))
