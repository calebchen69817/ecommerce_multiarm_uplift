from __future__ import annotations

from dataclasses import dataclass
from hashlib import md5
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction import FeatureHasher
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover - optional import guard
    XGBClassifier = None  # type: ignore[assignment]


@dataclass(frozen=True)
class SolutionReview:
    rank: str
    team: str
    core_method: str
    evidence: tuple[str, ...]
    unresolved_risks: tuple[str, ...]


TOP_SOLUTIONS: tuple[SolutionReview, ...] = (
    SolutionReview(
        rank="1st",
        team="DOG (Hu Zhixiang)",
        core_method=(
            "Transfer-learning style handling of train/test distribution shift plus light features: "
            "statistics, time-gap, rank-order, and representation features."
        ),
        evidence=(
            "Official recap and award list: https://developer.aliyun.com/article/601406",
            "The recap explicitly mentions transfer learning and a compact implementation.",
        ),
        unresolved_risks=(
            "A compact pipeline is robust, but low-coverage sparse IDs and tail cold-start still risk underfitting.",
            "Public recap does not show explicit calibration or personalized rerank modules.",
        ),
    ),
    SolutionReview(
        rank="2nd",
        team="Blue Whale Incense Team",
        core_method=(
            "Single LGB model + large hand-crafted feature set (repo states 857 features), "
            "with many count/cross/ratio features."
        ),
        evidence=(
            "Runner-up repo (697 stars): https://github.com/YouChouNoBB/ijcai-18-top2-single-mole-solution",
            "Repo description states: single LGB model, 857 features, no feature selection/tuning.",
            "count_feature.py includes day-6/day-7 CVR statistics and multiple crossed count features.",
            "cross_feature.py includes forced division crosses for top100 features.",
        ),
        unresolved_risks=(
            "Count features depend on historical frequency; long-tail IDs and rare crosses remain high variance.",
            "Pipeline uses predict_proba directly; post-hoc probability calibration is not shown.",
        ),
    ),
    SolutionReview(
        rank="Innovation Finalists",
        team="No-Intern Team / JD Team",
        core_method=(
            "Official recap notes one team with stronger sequence features and one team trying end-to-end deep model ideas (DIN-like attention)."
        ),
        evidence=(
            "Official recap innovation section: https://developer.aliyun.com/article/601406",
        ),
        unresolved_risks=(
            "Useful as supporting direction, but not top-3 ranking evidence.",
        ),
    ),
)


REFERENCE_LINKS: tuple[str, ...] = (
    "Competition page: https://tianchi.aliyun.com/competition/entrance/231647/information",
    "Official recap and ranking: https://developer.aliyun.com/article/601406",
    "Runner-up open-source solution: https://github.com/YouChouNoBB/ijcai-18-top2-single-mole-solution",
    "EGES (KDD 2018): https://arxiv.org/abs/1803.02349",
    "DIEN (AAAI 2019): https://cdn.aaai.org/ojs/4545/4545-13-7584-1-10-20190706.pdf",
    "MMoE (KDD 2018): https://www.kdd.org/kdd2018/accepted-papers/view/modeling-task-relationships-in-multi-task-learning-with-multi-gate-mixture-",
    "Personalized reranking with pDPP: https://arxiv.org/abs/2004.06390",
    "RAPID diversified reranking (ICDE 2023): https://www.ruizhang.info/publications/ICDE%202023%20Personalized%20Diversification%20for%20Neural%20Re-ranking%20in%20Recommendation.pdf",
    "Beta Calibration (AISTATS 2017): https://proceedings.mlr.press/v54/kull17a.html",
    "Temperature Scaling (ICML 2017): https://proceedings.mlr.press/v70/guo17a.html",
    "FuxiCTR model zoo (includes DIEN/MMoE): https://github.com/reczoo/FuxiCTR",
)


def render_solution_summary() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for sol in TOP_SOLUTIONS:
        rows.append(
            {
                "rank": sol.rank,
                "team": sol.team,
                "core_method": sol.core_method,
                "evidence_count": len(sol.evidence),
                "risk_count": len(sol.unresolved_risks),
            }
        )
    return pd.DataFrame(rows)


def _safe_div(a: float, b: float) -> float:
    if b == 0:
        return 0.0
    return a / b


def _seq_to_list(v: Any, sep: str = " ") -> list[str]:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return []
    if isinstance(v, list):
        return [str(x) for x in v if str(x)]
    text = str(v).strip()
    if not text:
        return []
    if sep in text:
        return [t for t in text.split(sep) if t]
    if ";" in text:
        return [t for t in text.split(";") if t]
    if "," in text:
        return [t for t in text.split(",") if t]
    return [text]


class HierarchicalCvrEncoder:
    """
    Hierarchical smoothed target encoding with backoff:
    1) item level
    2) shop level
    3) category level
    4) global fallback
    """

    def __init__(
        self,
        key_hierarchy: Sequence[Sequence[str]],
        target_col: str,
        min_count: int = 5,
        prior_weight: float = 20.0,
    ) -> None:
        self.key_hierarchy = [tuple(k) for k in key_hierarchy]
        self.target_col = target_col
        self.min_count = int(min_count)
        self.prior_weight = float(prior_weight)
        self.global_rate_: float = 0.0
        self.tables_: dict[tuple[str, ...], pd.DataFrame] = {}

    def fit(self, df: pd.DataFrame) -> "HierarchicalCvrEncoder":
        if self.target_col not in df.columns:
            raise ValueError(f"missing target column: {self.target_col}")
        y = df[self.target_col].astype(float)
        self.global_rate_ = float(y.mean())
        self.tables_.clear()

        for keys in self.key_hierarchy:
            g = (
                df.groupby(list(keys), dropna=False)[self.target_col]
                .agg(sum="sum", count="count")
                .reset_index()
            )
            g["te"] = (g["sum"] + self.prior_weight * self.global_rate_) / (
                g["count"] + self.prior_weight
            )
            g["usable"] = g["count"] >= self.min_count
            self.tables_[keys] = g[list(keys) + ["te", "count", "usable"]]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.tables_:
            raise RuntimeError("fit must be called before transform")
        out = pd.DataFrame(index=df.index)
        backoff = pd.Series(np.nan, index=df.index, dtype=float)
        hit_level = pd.Series(-1, index=df.index, dtype=int)

        for lvl, keys in enumerate(self.key_hierarchy):
            tab = self.tables_[keys]
            name = "te_" + "_".join(keys)
            merged = df[list(keys)].merge(tab, on=list(keys), how="left")
            te = merged["te"].where(merged["usable"].fillna(False), np.nan)
            out[name] = te.values
            missing = backoff.isna() & te.notna()
            backoff.loc[missing] = te.loc[missing]
            hit_level.loc[missing] = lvl

        out["te_backoff"] = backoff.fillna(self.global_rate_)
        out["te_hit_level"] = hit_level
        out["te_is_global_fallback"] = (hit_level < 0).astype(int)
        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


class PriorKnowledgeEmbedder:
    """
    Convert domain priors into dense features:
    sparse tokens -> FeatureHasher -> TruncatedSVD.
    """

    def __init__(
        self,
        base_fields: Sequence[str],
        prior_map: Mapping[str, Sequence[str]] | None = None,
        n_hash_features: int = 2**14,
        embedding_dim: int = 16,
    ) -> None:
        self.base_fields = list(base_fields)
        self.prior_map = dict(prior_map or {})
        self.n_hash_features = int(n_hash_features)
        self.embedding_dim = int(embedding_dim)
        self.hasher = FeatureHasher(
            n_features=self.n_hash_features,
            input_type="string",
            alternate_sign=False,
        )
        self.svd = TruncatedSVD(
            n_components=self.embedding_dim,
            random_state=2026,
        )
        self.is_fitted_ = False

    def _tokens_for_row(self, row: pd.Series) -> list[str]:
        tokens: list[str] = []
        for col in self.base_fields:
            if col not in row.index:
                continue
            val = row[col]
            if pd.isna(val):
                continue
            val_str = str(val)
            tokens.append(f"{col}={val_str}")
            if val_str in self.prior_map:
                for p in self.prior_map[val_str]:
                    tokens.append(f"prior={p}")
        if not tokens:
            tokens.append("prior=__empty__")
        return tokens

    def fit(self, df: pd.DataFrame) -> "PriorKnowledgeEmbedder":
        token_lists = [self._tokens_for_row(row) for _, row in df.iterrows()]
        sparse_x = self.hasher.transform(token_lists)
        self.svd.fit(sparse_x)
        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted_:
            raise RuntimeError("fit must be called before transform")
        token_lists = [self._tokens_for_row(row) for _, row in df.iterrows()]
        sparse_x = self.hasher.transform(token_lists)
        dense = self.svd.transform(sparse_x)
        cols = [f"prior_emb_{i}" for i in range(dense.shape[1])]
        return pd.DataFrame(dense, columns=cols, index=df.index)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


class BehaviorCrossFeatureBuilder:
    """
    For short cart sequence + highly related click sequence:
    use cross features instead of treating cart as an independent long sequence.
    """

    def __init__(
        self,
        click_col: str,
        cart_col: str,
        seq_sep: str = " ",
        embed_dim: int = 8,
    ) -> None:
        self.click_col = click_col
        self.cart_col = cart_col
        self.seq_sep = seq_sep
        self.embed_dim = int(embed_dim)
        self._vec_cache: dict[str, np.ndarray] = {}

    def _item_vec(self, item: str) -> np.ndarray:
        if item in self._vec_cache:
            return self._vec_cache[item]
        key = md5(item.encode("utf-8")).hexdigest()[:8]
        seed = int(key, 16)
        rng = np.random.default_rng(seed)
        vec = rng.standard_normal(self.embed_dim)
        norm = np.linalg.norm(vec) + 1e-9
        vec = vec / norm
        self._vec_cache[item] = vec
        return vec

    def _pair_features(self, clicks: list[str], carts: list[str]) -> dict[str, float]:
        click_set = set(clicks)
        cart_set = set(carts)
        overlap = click_set & cart_set
        union = click_set | cart_set

        click_len = len(clicks)
        cart_len = len(carts)
        overlap_cnt = len(overlap)
        jacc = _safe_div(float(overlap_cnt), float(len(union)))
        cart_in_click = _safe_div(float(overlap_cnt), float(cart_len))

        recent_score = 0.0
        if clicks and carts:
            pos_map = {it: idx for idx, it in enumerate(clicks)}
            for it in carts:
                if it in pos_map:
                    w = 1.0 / (1.0 + (click_len - 1 - pos_map[it]))
                    recent_score += w
            recent_score = _safe_div(recent_score, float(cart_len))

        semantic = 0.0
        if clicks and carts:
            click_vecs = [self._item_vec(it) for it in clicks]
            for cart_it in carts:
                cvec = self._item_vec(cart_it)
                best = max(float(np.dot(cvec, v)) for v in click_vecs)
                semantic += best
            semantic = _safe_div(semantic, float(cart_len))

        return {
            "click_len": float(click_len),
            "cart_len": float(cart_len),
            "cart_click_overlap_cnt": float(overlap_cnt),
            "cart_click_jaccard": jacc,
            "cart_in_click_ratio": cart_in_click,
            "recent_overlap_score": recent_score,
            "semantic_overlap_score": semantic,
        }

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        rows: list[dict[str, float]] = []
        for _, row in df.iterrows():
            clicks = _seq_to_list(row.get(self.click_col), self.seq_sep)
            carts = _seq_to_list(row.get(self.cart_col), self.seq_sep)
            rows.append(self._pair_features(clicks, carts))
        return pd.DataFrame(rows, index=df.index)


class BetaCalibrator:
    """Lightweight beta calibration (Kull et al., AISTATS 2017)."""

    def __init__(self) -> None:
        self.lr = LogisticRegression(solver="lbfgs", max_iter=200)

    def fit(self, proba: np.ndarray, y: np.ndarray) -> "BetaCalibrator":
        p = np.clip(proba, 1e-6, 1 - 1e-6)
        x = np.column_stack([np.log(p), np.log1p(-p)])
        self.lr.fit(x, y)
        return self

    def predict(self, proba: np.ndarray) -> np.ndarray:
        p = np.clip(proba, 1e-6, 1 - 1e-6)
        x = np.column_stack([np.log(p), np.log1p(-p)])
        return self.lr.predict_proba(x)[:, 1]


class BinaryRankerWithCalibration:
    """
    Binary ranker + probability calibration.
    Base ranker: XGBoost (binary:logistic)
    Calibrator: isotonic / beta
    """

    def __init__(
        self,
        calibrator: str = "beta",
        random_state: int = 2026,
    ) -> None:
        if XGBClassifier is None:
            raise ImportError("xgboost is required for BinaryRankerWithCalibration")
        if calibrator not in {"isotonic", "beta"}:
            raise ValueError("calibrator must be one of: isotonic, beta")
        self.calibrator_name = calibrator
        self.random_state = int(random_state)
        self.model = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            min_child_weight=5,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            random_state=self.random_state,
            n_jobs=4,
        )
        self.calibrator_: IsotonicRegression | BetaCalibrator | None = None

    def fit(self, x: pd.DataFrame, y: pd.Series, calibration_size: float = 0.2) -> None:
        x_train, x_cal, y_train, y_cal = train_test_split(
            x,
            y.astype(int),
            test_size=calibration_size,
            random_state=self.random_state,
            stratify=y.astype(int),
        )
        self.model.fit(x_train, y_train)
        p_cal = self.model.predict_proba(x_cal)[:, 1]

        if self.calibrator_name == "isotonic":
            cal = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            cal.fit(p_cal, y_cal.to_numpy())
        else:
            cal = BetaCalibrator().fit(p_cal, y_cal.to_numpy())
        self.calibrator_ = cal

    def predict_raw(self, x: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(x)[:, 1]

    def predict_calibrated(self, x: pd.DataFrame) -> np.ndarray:
        if self.calibrator_ is None:
            raise RuntimeError("model not fitted")
        p = self.predict_raw(x)
        if isinstance(self.calibrator_, IsotonicRegression):
            return self.calibrator_.predict(p)
        return self.calibrator_.predict(p)

    def evaluate(self, x: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        p_raw = self.predict_raw(x)
        p_cal = self.predict_calibrated(x)
        y_true = y.astype(int).to_numpy()
        rows = [
            {
                "variant": "raw",
                "auc": roc_auc_score(y_true, p_raw),
                "logloss": log_loss(y_true, p_raw, eps=1e-7),
                "brier": brier_score_loss(y_true, p_raw),
                "avg_pred": float(np.mean(p_raw)),
                "avg_label": float(np.mean(y_true)),
                "avg_ctr_gap": float(np.mean(p_raw) - np.mean(y_true)),
            },
            {
                "variant": f"calibrated_{self.calibrator_name}",
                "auc": roc_auc_score(y_true, p_cal),
                "logloss": log_loss(y_true, p_cal, eps=1e-7),
                "brier": brier_score_loss(y_true, p_cal),
                "avg_pred": float(np.mean(p_cal)),
                "avg_label": float(np.mean(y_true)),
                "avg_ctr_gap": float(np.mean(p_cal) - np.mean(y_true)),
            },
        ]
        return pd.DataFrame(rows)


class PersonalizedReranker:
    """
    Personalized rerank with auto-tuned diversification strength.
    - Learn repeat preference from user history.
    - Use MMR-like greedy rerank for relevance + diversity.
    """

    def __init__(
        self,
        user_col: str = "user_id",
        item_col: str = "item_id",
        category_col: str = "item_category_list",
        base_lambda: float = 0.15,
        lambda_min: float = 0.03,
        lambda_max: float = 0.35,
        top_k: int = 20,
    ) -> None:
        self.user_col = user_col
        self.item_col = item_col
        self.category_col = category_col
        self.base_lambda = float(base_lambda)
        self.lambda_min = float(lambda_min)
        self.lambda_max = float(lambda_max)
        self.top_k = int(top_k)
        self.user_lambda_: dict[Any, float] = {}

    def fit_user_profile(
        self,
        history_df: pd.DataFrame,
        time_col: str | None = None,
    ) -> "PersonalizedReranker":
        self.user_lambda_.clear()
        if time_col and time_col in history_df.columns:
            history_df = history_df.sort_values([self.user_col, time_col])

        for uid, g in history_df.groupby(self.user_col):
            cats = g[self.category_col].astype(str).tolist()
            if len(cats) < 2:
                self.user_lambda_[uid] = self.base_lambda
                continue
            repeat_ratio = np.mean([cats[i] == cats[i - 1] for i in range(1, len(cats))])
            novelty_pref = 1.0 - float(repeat_ratio)
            lam = self.lambda_min + (self.lambda_max - self.lambda_min) * novelty_pref
            self.user_lambda_[uid] = float(lam)
        return self

    def _item_similarity(
        self,
        cand: pd.Series,
        selected: pd.Series,
    ) -> float:
        same_item = float(str(cand[self.item_col]) == str(selected[self.item_col]))
        same_cat = float(str(cand[self.category_col]) == str(selected[self.category_col]))
        # same item is stronger than same category
        return max(same_item, 0.7 * same_cat)

    def rerank(
        self,
        candidates: pd.DataFrame,
        score_col: str = "calibrated_score",
        value_col: str | None = None,
        cross_col: str | None = None,
        cross_weight: float = 0.05,
    ) -> pd.DataFrame:
        keep_cols = [self.user_col, self.item_col, self.category_col, score_col]
        if value_col:
            keep_cols.append(value_col)
        if cross_col:
            keep_cols.append(cross_col)
        data = candidates[keep_cols].copy()

        all_rows: list[pd.DataFrame] = []
        for uid, group in data.groupby(self.user_col):
            lam = self.user_lambda_.get(uid, self.base_lambda)
            pool = group.sort_values(score_col, ascending=False).reset_index(drop=True)
            chosen_rows: list[pd.Series] = []
            used_idx: set[int] = set()

            for _ in range(min(self.top_k, len(pool))):
                best_idx = -1
                best_score = -1e18
                for idx, cand in pool.iterrows():
                    if idx in used_idx:
                        continue
                    relevance = float(cand[score_col])
                    if value_col:
                        relevance *= float(cand[value_col])
                    if cross_col:
                        relevance += float(cand[cross_col]) * float(cross_weight)
                    if not chosen_rows:
                        score = relevance
                    else:
                        sim = max(self._item_similarity(cand, s) for s in chosen_rows)
                        diversity_gain = 1.0 - sim
                        score = relevance + lam * diversity_gain
                    if score > best_score:
                        best_score = score
                        best_idx = idx
                if best_idx < 0:
                    break
                used_idx.add(best_idx)
                row = pool.loc[best_idx].copy()
                row["rerank_score"] = best_score
                row["diversity_lambda"] = lam
                chosen_rows.append(row)

            chosen = pd.DataFrame(chosen_rows).reset_index(drop=True)
            chosen["rerank_pos"] = np.arange(1, len(chosen) + 1)
            all_rows.append(chosen)
        return pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame()


@dataclass(frozen=True)
class MMOEFitDecision:
    recommended: bool
    reason: str


def assess_mmoe_fit(
    df: pd.DataFrame,
    task_cols: Sequence[str],
    min_positive_rate: float = 0.005,
) -> MMOEFitDecision:
    usable_tasks = [c for c in task_cols if c in df.columns]
    if len(usable_tasks) < 2:
        return MMOEFitDecision(
            recommended=False,
            reason=(
                "Only one effective task is available. MMoE is usually better with multi-task supervision; "
                "single-task ranker + rerank is more stable here."
            ),
        )
    bad = []
    for c in usable_tasks:
        rate = float(pd.Series(df[c]).astype(float).mean())
        if rate <= min_positive_rate or rate >= (1.0 - min_positive_rate):
            bad.append((c, rate))
    if bad:
        detail = ", ".join([f"{c}={r:.5f}" for c, r in bad])
        return MMOEFitDecision(
            recommended=False,
            reason=f"Auxiliary tasks are too sparse or too dense ({detail}); MMoE is not recommended yet.",
        )
    return MMOEFitDecision(
        recommended=True,
        reason="At least two learnable tasks exist; MMoE/PLE is worth trying.",
    )


def feature_coverage_report(
    df: pd.DataFrame,
    columns: Sequence[str],
    min_count: int = 5,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for col in columns:
        if col not in df.columns:
            continue
        vc = df[col].value_counts(dropna=False)
        freq = df[col].map(vc).fillna(0)
        coverage = float((freq >= min_count).mean())
        rows.append(
            {
                "feature": col,
                "min_count": min_count,
                "coverage_ratio": coverage,
                "unique_values": int(df[col].nunique(dropna=False)),
            }
        )
    return pd.DataFrame(rows).sort_values("coverage_ratio")


def build_upgrade_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
    hierarchy: Sequence[Sequence[str]],
    prior_fields: Sequence[str],
    prior_map: Mapping[str, Sequence[str]],
    click_col: str,
    cart_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # 1) Hierarchical smoothing for low-coverage sparse features.
    te = HierarchicalCvrEncoder(hierarchy, target_col=target_col)
    te_train = te.fit_transform(train_df)
    te_test = te.transform(test_df)

    # 2) Prior knowledge embedding as dense input features.
    emb = PriorKnowledgeEmbedder(
        base_fields=prior_fields,
        prior_map=prior_map,
        n_hash_features=2**14,
        embedding_dim=16,
    )
    emb_train = emb.fit_transform(train_df)
    emb_test = emb.transform(test_df)

    # 3) Cart-click crossed sequence features for short sequence signal.
    cross = BehaviorCrossFeatureBuilder(click_col=click_col, cart_col=cart_col, seq_sep=" ")
    cross_train = cross.transform(train_df)
    cross_test = cross.transform(test_df)

    x_train = pd.concat([te_train, emb_train, cross_train], axis=1)
    x_test = pd.concat([te_test, emb_test, cross_test], axis=1)
    return x_train, x_test


def demo_pipeline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str = "is_trade",
    user_col: str = "user_id",
    item_col: str = "item_id",
    category_col: str = "item_category_list",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Minimal runnable flow:
    1) binary rerank model (CVR)
    2) probability calibration
    3) personalized reranking with adaptive diversification
    """
    hierarchy = [
        [item_col],
        ["shop_id"] if "shop_id" in train_df.columns else [category_col],
        [category_col],
    ]
    prior_fields = [item_col, category_col, "shop_id"]
    prior_map = {
        # Replace with your own valuable business priors.
        "high_price": ["price_sensitive", "promo_friendly"],
        "luxury": ["brand_loyal", "low_coupon_response"],
    }

    x_train, x_test = build_upgrade_features(
        train_df=train_df,
        test_df=test_df,
        target_col=target_col,
        hierarchy=hierarchy,
        prior_fields=prior_fields,
        prior_map=prior_map,
        click_col="click_seq" if "click_seq" in train_df.columns else item_col,
        cart_col="cart_seq" if "cart_seq" in train_df.columns else item_col,
    )

    y_train = train_df[target_col].astype(int)
    model = BinaryRankerWithCalibration(calibrator="beta")
    model.fit(x_train, y_train)

    train_eval = model.evaluate(x_train, y_train)
    test_df = test_df.copy()
    test_df["raw_score"] = model.predict_raw(x_test)
    test_df["calibrated_score"] = model.predict_calibrated(x_test)

    reranker = PersonalizedReranker(
        user_col=user_col,
        item_col=item_col,
        category_col=category_col,
        top_k=20,
    )
    reranker.fit_user_profile(train_df[[user_col, category_col]].copy())
    reranked = reranker.rerank(
        candidates=test_df,
        score_col="calibrated_score",
        cross_col="cart_click_jaccard" if "cart_click_jaccard" in test_df.columns else None,
        cross_weight=0.05,
    )
    return train_eval, reranked
