# Multi-Arm Uplift for Ecommerce Growth and Budget Optimization

Reproducible causal growth project built on Kaggle dataset:
`davinwijaya/customer-retention`

Modeling layers:
- Layer A (CausalML): multi-arm uplift scoring and policy generation
- Layer B (EconML): orthogonal CATE estimation with confidence intervals

## 1. Problem setup

- Dataset: <https://www.kaggle.com/datasets/davinwijaya/customer-retention>
- Treatment (`offer`): `No Offer` (control), `Discount`, `Buy One Get One`
- Outcome (`conversion`): binary conversion label
- Goal: maximize incremental growth/profit under budget constraints

## 2. Project structure

```text
ecommerce_multiarm_uplift/
  run_pipeline.py
  requirements.txt
  src/
    config.py
    data.py
    causalml_layer.py
    econml_layer.py
    evaluation.py
    policy.py
    pipeline.py
```

## 3. Quick start

```bash
cd ecommerce_multiarm_uplift
python -m pip install -r requirements.txt
python run_pipeline.py
```

Default behavior: auto-download data from Kaggle via `kagglehub`.

Use a local CSV path:

```bash
python run_pipeline.py --data-path "C:/path/to/data.csv"
```

## 4. Key output files

Outputs are written to `outputs/<run_name>/`:

- `data_description.json`: dataset profile and distributions
- `imbalance_report.csv`: per-arm class imbalance stats
- `arm_uplift_metrics.csv`: AUUC/Qini and observed lift by arm
- `econml_summary.csv`: CATE and confidence interval summary
- `model_alignment.csv`: alignment of CausalML vs EconML uplift signals
- `qini_curves.png`: Qini curve plot
- `test_scored.csv`: per-user uplift scores and policy decisions
- `run_summary.json`: run config + key policy/value metrics

## 5. Outcome imbalance handling

This project handles outcome imbalance with methods that preserve treatment randomization:

- Joint stratified split on `treatment + outcome`
- Cost-sensitive learning in Layer A:
  - `XGBClassifier` with moderate positive weighting
  - `scale_pos_weight = clip(sqrt(neg/pos), 1, 3)`
  - `max_delta_step=1` for stable updates on imbalanced binary labels
- No over/under-sampling in the default path to avoid distorting treatment assignment

## 6. Run with custom business assumptions

```bash
python run_pipeline.py \
  --budget 25000 \
  --conversion-value 100 \
  --cost-discount 1.2 \
  --cost-bogo 2.8 \
  --output-dir outputs/exp_budget_25k \
  --seed 42
```
