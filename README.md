# 电商多臂 Uplift：用户增长与预算优化

这是一个基于 Kaggle 数据集构建的、可复现的因果增长项目：
`davinwijaya/customer-retention`

项目采用双建模层：
- 建模层 A（CausalML）：多营销臂 uplift 打分与策略生成
- 建模层 B（EconML）：正交化 CATE 估计与置信区间评估

## 1. 问题定义

- 数据集：<https://www.kaggle.com/datasets/davinwijaya/customer-retention>
- 处理变量（`offer`）：`No Offer`（对照组）、`Discount`、`Buy One Get One`
- 结果变量（`conversion`）：二分类转化标签
- 目标：在预算约束下最大化增量增长/增量利润

## 2. 项目结构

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

## 3. 快速开始

```bash
cd ecommerce_multiarm_uplift
python -m pip install -r requirements.txt
python run_pipeline.py
```

默认行为：通过 `kagglehub` 自动从 Kaggle 下载数据。

如果你希望使用本地 CSV 路径：

```bash
python run_pipeline.py --data-path "C:/path/to/data.csv"
```

## 4. 关键输出文件

运行结果会写入 `outputs/<run_name>/`：

- `data_description.json`：数据概况与分布统计
- `imbalance_report.csv`：各 treatment 臂的类别不平衡统计
- `arm_uplift_metrics.csv`：各臂 AUUC/Qini 与观测 lift
- `econml_summary.csv`：CATE 与置信区间摘要
- `model_alignment.csv`：CausalML 与 EconML uplift 信号一致性
- `qini_curves.png`：Qini 曲线图
- `test_scored.csv`：用户级 uplift 分数与策略分配结果
- `run_summary.json`：运行配置与核心策略/价值指标

## 5. Outcome 不平衡处理

本项目在不破坏 treatment 随机分配结构的前提下，处理 outcome 不平衡：

- 对 `treatment + outcome` 做联合分层切分
- 在建模层 A 使用成本敏感学习：
  - 使用带适度正类加权的 `XGBClassifier`
  - `scale_pos_weight = clip(sqrt(neg/pos), 1, 3)`
  - `max_delta_step=1`，提升不平衡二分类下更新稳定性
- 默认不进行过采样/欠采样，避免扭曲 treatment 分配机制

## 6. 使用自定义业务假设运行

```bash
python run_pipeline.py \
  --budget 25000 \
  --conversion-value 100 \
  --cost-discount 1.2 \
  --cost-bogo 2.8 \
  --output-dir outputs/exp_budget_25k \
  --seed 42
```
