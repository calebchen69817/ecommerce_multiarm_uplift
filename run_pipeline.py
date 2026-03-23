from __future__ import annotations

import argparse
from pathlib import Path

from src.config import PipelineConfig
from src.pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-arm uplift for ecommerce growth and budget optimization."
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=None,
        help="Optional local CSV path. If omitted, download from Kaggle dataset_id.",
    )
    parser.add_argument(
        "--dataset-id",
        type=str,
        default="davinwijaya/customer-retention",
        help="Kaggle dataset id used when --data-path is not provided.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path("outputs") / "default_run"),
        help="Directory to save metrics, plots and scored test data.",
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=20000.0,
        help="Total budget for constrained policy optimization.",
    )
    parser.add_argument(
        "--conversion-value",
        type=float,
        default=80.0,
        help="Monetized value per incremental conversion.",
    )
    parser.add_argument(
        "--cost-discount",
        type=float,
        default=1.5,
        help="Unit contact cost for the Discount arm.",
    )
    parser.add_argument(
        "--cost-bogo",
        type=float,
        default=2.5,
        help="Unit contact cost for Buy One Get One arm.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PipelineConfig(
        dataset_id=args.dataset_id,
        local_data_path=args.data_path,
        output_dir=args.output_dir,
        conversion_value=args.conversion_value,
        budget=args.budget,
        random_state=args.seed,
        treatment_cost={
            "Discount": args.cost_discount,
            "Buy One Get One": args.cost_bogo,
        },
    )
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
