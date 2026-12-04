from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity


RAW_COLUMNS = ["user_id", "game_title", "behavior", "value", "extra"]


def load_raw_steam_data(filepath: str) -> pd.DataFrame:
    """Load steam-200k.csv (or archive.zip containing it) and drop constant 'extra' if present."""
    df = pd.read_csv(filepath, names=RAW_COLUMNS, header=None)
    if "extra" in df.columns:
        unique_extra = df["extra"].dropna().unique()
        if len(unique_extra) <= 1:
            df = df.drop(columns=["extra"])
    return df


def build_interaction_table(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Clean exact duplicates and aggregate 'purchase' and 'play' records per (user_id, game_title).
    Composite score: log1p(hours_played) + 0.5 * purchased.
    """
    df_clean = raw_df.copy()
    if "extra" in df_clean.columns:
        df_clean = df_clean.drop(columns=["extra"])
    df_clean = df_clean.drop_duplicates().reset_index(drop=True)

    purchases = (
        df_clean[df_clean["behavior"] == "purchase"]
        .groupby(["user_id", "game_title"], as_index=False)["value"]
        .max()
        .rename(columns={"value": "purchased"})
    )
    purchases["purchased"] = (purchases["purchased"] > 0).astype(int)

    plays = (
        df_clean[df_clean["behavior"] == "play"]
        .groupby(["user_id", "game_title"], as_index=False)["value"]
        .sum()
        .rename(columns={"value": "hours_played"})
    )

    interactions = pd.merge(purchases, plays, on=["user_id", "game_title"], how="outer")
    interactions["purchased"] = interactions["purchased"].fillna(0).astype(int)
    interactions["hours_played"] = interactions["hours_played"].fillna(0.0)
    interactions["interaction_score"] = (
        np.log1p(interactions["hours_played"]) + 0.5 * interactions["purchased"]
    )

    n_users = int(interactions["user_id"].nunique())
    n_items = int(interactions["game_title"].nunique())
    n_interactions = int(len(interactions))
    sparsity = 1.0 - (n_interactions / max(n_users * n_items, 1))

    stats = {
        "n_users": float(n_users),
        "n_items": float(n_items),
        "n_interactions": float(n_interactions),
        "sparsity": float(sparsity),
    }
    return interactions, stats


def compute_popularity_table(interactions_df: pd.DataFrame) -> pd.DataFrame:
    """Rank games by unique user count and mean interaction score."""
    return (
        interactions_df.groupby("game_title", as_index=False)
        .agg(
            num_users=("user_id", "nunique"),
            total_hours=("hours_played", "sum"),
            avg_score=("interaction_score", "mean"),
        )
        .sort_values(by=["num_users", "avg_score"], ascending=[False, False])
        .reset_index(drop=True)
    )


def train_test_split_interactions(
    interactions_df: pd.DataFrame,
    min_user_interactions: int = 5,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out test_ratio of interactions per user with at least min_user_interactions."""
    rng = np.random.default_rng(seed)
    user_counts = interactions_df["user_id"].value_counts()
    eligible_users = set(user_counts[user_counts >= min_user_interactions].index)

    test_indices: List[int] = []
    for _, grp in interactions_df[interactions_df["user_id"].isin(eligible_users)].groupby("user_id"):
        n_test = max(1, int(np.floor(test_ratio * len(grp))))
        n_test = min(n_test, len(grp) - 1)
        chosen = rng.choice(grp.index.values, size=n_test, replace=False)
        test_indices.extend(chosen.tolist())

    test_mask = interactions_df.index.isin(set(test_indices))
    train_df = interactions_df[~test_mask].copy().reset_index(drop=True)
    test_df = interactions_df[test_mask].copy().reset_index(drop=True)
    return train_df, test_df


@dataclass
class GamingRecommenderSuite:
    """Fits and serves Popularity Baseline, Item-Based CF, and TruncatedSVD models."""

    interactions_df: pd.DataFrame
    n_components: int = 32

    def __post_init__(self) -> None:
        self.popularity_df = compute_popularity_table(self.interactions_df)
        self.seen_by_user: Dict[int, set] = (
            self.interactions_df.groupby("user_id")["game_title"].apply(set).to_dict()
        )
        n_users_total = max(int(self.interactions_df["user_id"].nunique()), 1)
        self.game_pop_prob: Dict[str, float] = (
            self.interactions_df.groupby("game_title")["user_id"].nunique() / n_users_total
        ).to_dict()

        self.users = np.sort(self.interactions_df["user_id"].unique())
        self.games = np.sort(self.interactions_df["game_title"].unique())
        self.user_to_idx = {u: i for i, u in enumerate(self.users)}
        self.game_to_idx = {g: i for i, g in enumerate(self.games)}
        self.idx_to_game = {i: g for g, i in self.game_to_idx.items()}

        rows = self.interactions_df["user_id"].map(self.user_to_idx).values
        cols = self.interactions_df["game_title"].map(self.game_to_idx).values
        vals = self.interactions_df["interaction_score"].values

        self.user_item_sparse = csr_matrix(
            (vals, (rows, cols)), shape=(len(self.users), len(self.games))
        )
        self.item_sim_matrix = cosine_similarity(self.user_item_sparse.T.tocsr(), dense_output=False)

        actual_k = min(self.n_components, max(min(self.user_item_sparse.shape) - 1, 1))
        self.svd = TruncatedSVD(n_components=actual_k, random_state=42)
        self.user_factors = self.svd.fit_transform(self.user_item_sparse)
        self.item_factors = self.svd.components_.T
        self.svd_pred_matrix = self.user_factors @ self.item_factors.T

    def recommend_popular(self, user_id: int, top_n: int = 10) -> List[str]:
        seen = self.seen_by_user.get(user_id, set())
        recs = self.popularity_df[~self.popularity_df["game_title"].isin(seen)]["game_title"]
        return recs.head(top_n).tolist()

    def recommend_item_cf(self, user_id: int, top_n: int = 10) -> List[str]:
        if user_id not in self.user_to_idx:
            return self.recommend_popular(user_id, top_n=top_n)

        u_idx = self.user_to_idx[user_id]
        u_vec = self.user_item_sparse[u_idx].toarray().ravel()
        seen_mask = u_vec > 0
        if seen_mask.sum() == 0:
            return self.recommend_popular(user_id, top_n=top_n)

        sim_seen = self.item_sim_matrix[:, seen_mask].toarray()
        weighted_scores = sim_seen @ u_vec[seen_mask]
        sim_sums = np.abs(sim_seen).sum(axis=1)

        pred_scores = np.zeros_like(weighted_scores, dtype=float)
        valid = sim_sums > 0
        pred_scores[valid] = weighted_scores[valid] / sim_sums[valid]
        pred_scores[seen_mask] = -np.inf

        top_idx = np.argsort(-pred_scores)[:top_n]
        recs = [self.idx_to_game[i] for i in top_idx if np.isfinite(pred_scores[i]) and pred_scores[i] > 0]
        if len(recs) < top_n:
            seen_or_rec = self.seen_by_user.get(user_id, set()) | set(recs)
            filler = self.popularity_df[~self.popularity_df["game_title"].isin(seen_or_rec)]["game_title"].tolist()
            recs.extend(filler[: top_n - len(recs)])
        return recs[:top_n]

    def recommend_svd(self, user_id: int, top_n: int = 10) -> List[str]:
        if user_id not in self.user_to_idx:
            return self.recommend_popular(user_id, top_n=top_n)

        u_idx = self.user_to_idx[user_id]
        seen_mask = self.user_item_sparse[u_idx].toarray().ravel() > 0
        scores = self.svd_pred_matrix[u_idx].copy()
        scores[seen_mask] = -np.inf

        top_idx = np.argsort(-scores)[:top_n]
        return [self.idx_to_game[i] for i in top_idx if np.isfinite(scores[i])]

    def recommend(self, user_id: int, model_name: str, top_n: int = 10) -> List[str]:
        if model_name == "Popularity Baseline":
            return self.recommend_popular(user_id, top_n=top_n)
        if model_name == "Item-Based CF":
            return self.recommend_item_cf(user_id, top_n=top_n)
        if model_name == "TruncatedSVD":
            return self.recommend_svd(user_id, top_n=top_n)
        raise ValueError(f"Unsupported model: {model_name}")

    def explain_recommendation(self, user_id: int, rec_game: str, model_name: str, top_drivers: int = 2) -> str:
        pop_series = self.popularity_df.loc[self.popularity_df["game_title"] == rec_game, "num_users"]
        pop_count = int(pop_series.iloc[0]) if not pop_series.empty else 0

        if model_name == "Popularity Baseline":
            return f"Top community title ({pop_count:,} Steam users)."
        if model_name == "Item-Based CF":
            return "Co-interacted by players with overlapping game libraries."

        if user_id not in self.user_to_idx or rec_game not in self.game_to_idx:
            return f"Fallback to community popularity ({pop_count:,} Steam users)."

        u_hist = self.interactions_df[self.interactions_df["user_id"] == user_id].sort_values(
            "interaction_score", ascending=False
        )
        if u_hist.empty:
            return f"Fallback to community popularity ({pop_count:,} Steam users)."

        rec_vec = self.item_factors[self.game_to_idx[rec_game]]
        rec_norm = np.linalg.norm(rec_vec) + 1e-12

        driver_sims: List[Tuple[float, str, float]] = []
        for _, row in u_hist.head(15).iterrows():
            g = row["game_title"]
            if g in self.game_to_idx:
                g_vec = self.item_factors[self.game_to_idx[g]]
                sim = float(np.dot(rec_vec, g_vec) / (rec_norm * (np.linalg.norm(g_vec) + 1e-12)))
                driver_sims.append((sim, g, float(row["hours_played"])))

        driver_sims.sort(reverse=True)
        matches = [
            f"{g} ({hrs:.0f}h)" if hrs > 0 else f"{g} (owned)"
            for _, g, hrs in driver_sims[:top_drivers]
        ]
        if matches:
            return f"Similar latent gameplay profile to: {', '.join(matches)}."
        return "Matches your overall Steam library latent preferences."


def evaluate_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    k: int = 10,
    max_users: Optional[int] = 1500,
    n_components: int = 32,
    seed: int = 42,
) -> pd.DataFrame:
    """Evaluate Popularity Baseline, Item-Based CF, and TruncatedSVD on Top-K, Coverage, and Novelty."""
    suite = GamingRecommenderSuite(interactions_df=train_df, n_components=n_components)
    truth_by_user = test_df.groupby("user_id")["game_title"].apply(set).to_dict()
    eval_users = list(truth_by_user.keys())

    if max_users is not None and len(eval_users) > max_users:
        rng = np.random.default_rng(seed)
        eval_users = rng.choice(eval_users, size=max_users, replace=False).tolist()

    n_train_users = max(int(train_df["user_id"].nunique()), 1)
    train_pop_prob = (train_df.groupby("game_title")["user_id"].nunique() / n_train_users).to_dict()
    catalog_size = max(len(suite.games), 1)

    rows = []
    for model_name in ["Popularity Baseline", "Item-Based CF", "TruncatedSVD"]:
        precisions, recalls, ndcgs, novelties = [], [], [], []
        recommended_items = set()

        for uid in eval_users:
            truth = truth_by_user.get(uid, set())
            if not truth:
                continue
            recs = suite.recommend(uid, model_name=model_name, top_n=k)
            if not recs:
                continue

            recommended_items.update(recs)
            hits = [1 if item in truth else 0 for item in recs]
            n_hits = sum(hits)

            precisions.append(n_hits / k)
            recalls.append(n_hits / len(truth))

            dcg = sum(rel / np.log2(rank + 2) for rank, rel in enumerate(hits) if rel > 0)
            ideal_hits = [1] * min(len(truth), k)
            idcg = sum(rel / np.log2(rank + 2) for rank, rel in enumerate(ideal_hits))
            ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

            item_novs = [
                -np.log2(max(train_pop_prob.get(item, 1.0 / n_train_users), 1e-12))
                for item in recs
            ]
            novelties.append(float(np.mean(item_novs)))

        rows.append(
            {
                "Model": model_name,
                f"Precision@{k}": round(float(np.mean(precisions)), 4),
                f"Recall@{k}": round(float(np.mean(recalls)), 4),
                f"NDCG@{k}": round(float(np.mean(ndcgs)), 4),
                "Catalog Coverage": round(len(recommended_items) / catalog_size, 4),
                "Novelty (bits)": round(float(np.mean(novelties)), 4),
            }
        )

    return pd.DataFrame(rows)
