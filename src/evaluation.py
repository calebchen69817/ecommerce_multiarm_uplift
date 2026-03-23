from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from causalml.metrics import auuc_score, get_qini, qini_score


def evaluate_uplift_by_arm(
    y_test: np.ndarray,
    t_test: np.ndarray,
    control_name: str,
    treatment_groups: List[str],
    uplift_scores: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    rows = []
    qini_curves: Dict[str, pd.DataFrame] = {}

    for arm in treatment_groups:
        score_col = f"uplift_{arm}"
        mask = np.logical_or(t_test == control_name, t_test == arm)

        eval_df = pd.DataFrame(
            {
                "y": y_test[mask],
                "w": (t_test[mask] == arm).astype(int),
                "model_score": uplift_scores.loc[mask, score_col].to_numpy(),
            }
        )

        qini_val = float(
            qini_score(
                eval_df,
                outcome_col="y",
                treatment_col="w",
                normalize=True,
            ).iloc[0]
        )
        auuc_val = float(
            auuc_score(
                eval_df,
                outcome_col="y",
                treatment_col="w",
                normalize=True,
            ).iloc[0]
        )

        tr_rate = float(eval_df.loc[eval_df["w"] == 1, "y"].mean())
        ct_rate = float(eval_df.loc[eval_df["w"] == 0, "y"].mean())
        obs_lift = tr_rate - ct_rate

        qini_curve = get_qini(
            eval_df,
            outcome_col="y",
            treatment_col="w",
            normalize=True,
        )
        qini_curves[arm] = qini_curve.rename(columns={"model_score": arm})

        rows.append(
            {
                "arm": arm,
                "qini_score": qini_val,
                "auuc_score": auuc_val,
                "observed_conversion_lift": obs_lift,
                "predicted_mean_uplift": float(eval_df["model_score"].mean()),
                "n_arm_or_control": int(mask.sum()),
            }
        )

    return pd.DataFrame(rows), qini_curves


def summarize_model_alignment(
    treatment_groups: List[str],
    causal_scores: pd.DataFrame,
    econml_scores: pd.DataFrame,
) -> Tuple[pd.DataFrame, float]:
    rows = []
    for arm in treatment_groups:
        c_col = f"uplift_{arm}"
        e_col = f"econml_uplift_{arm}"
        corr = float(np.corrcoef(causal_scores[c_col], econml_scores[e_col])[0, 1])
        rows.append(
            {
                "arm": arm,
                "pearson_corr_causalml_vs_econml": corr,
                "causalml_mean": float(causal_scores[c_col].mean()),
                "econml_mean": float(econml_scores[e_col].mean()),
            }
        )

    causal_best = np.array(treatment_groups)[
        np.argmax(causal_scores[[f"uplift_{a}" for a in treatment_groups]].to_numpy(), axis=1)
    ]
    econ_best = np.array(treatment_groups)[
        np.argmax(
            econml_scores[[f"econml_uplift_{a}" for a in treatment_groups]].to_numpy(),
            axis=1,
        )
    ]
    agreement = float(np.mean(causal_best == econ_best))

    return pd.DataFrame(rows), agreement


def plot_qini_curves(qini_curves: Dict[str, pd.DataFrame], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    for arm, curve in qini_curves.items():
        ax.plot(curve.index, curve.iloc[:, 0], label=arm)

    ax.set_title("Qini Curves by Treatment Arm")
    ax.set_xlabel("Population (Sorted by Predicted Uplift)")
    ax.set_ylabel("Normalized Qini")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

