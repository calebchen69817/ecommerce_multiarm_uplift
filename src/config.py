from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class PipelineConfig:
    dataset_id: str = "davinwijaya/customer-retention"
    data_filename: str = "data.csv"
    local_data_path: Optional[str] = None
    output_dir: str = "outputs/default_run"

    treatment_col: str = "offer"
    outcome_col: str = "conversion"
    control_name: str = "No Offer"

    test_size: float = 0.30
    random_state: int = 42

    conversion_value: float = 80.0
    budget: float = 20000.0
    treatment_cost: Dict[str, float] = field(
        default_factory=lambda: {
            "Discount": 1.5,
            "Buy One Get One": 2.5,
        }
    )

    econml_n_estimators: int = 120
    econml_min_samples_leaf: int = 30
    econml_max_depth: int = 10
    ci_alpha: float = 0.10
    ci_sample_size: int = 4000
